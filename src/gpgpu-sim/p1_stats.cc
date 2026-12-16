// 計畫 2 Phase I 量測（instrumentation，只記錄、不影響模擬）。規格見 p1_stats.h 與研究倉庫 plan2/PROGRESS.md 第 9 節。
// 所有計數都是「這個 kernel 期間」發生的事件；line instance 的彙總算在它結束的那個 kernel。
#include "p1_stats.h"

#include <bitset>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "dram.h"
#include "gpu-cache.h"
#include "mem_fetch.h"

typedef unsigned long long u64;

void p1m_print_clear();
// P1M 的計數放在最前面，確保比程式結束時印最後一段的 g_final 晚解構
namespace {
struct p1m_t {
  unsigned long long sp_cyc, any, n[6], dram_cyc, fromdram;
  std::vector<unsigned char> in;
  void clear() {
    sp_cyc = any = dram_cyc = fromdram = 0;
    memset(n, 0, sizeof(n));
  }
} g_p1m = p1m_t();
}  // namespace

namespace {

// ===================== warp／CTA 身分 =====================
const unsigned P1_MAX_SID = 256, P1_MAX_WID = 256;
struct p1wslot_t {
  unsigned dyn;
  u64 cta;
  bool ok;
};
p1wslot_t g_wslot[P1_MAX_SID][P1_MAX_WID];  // 靜態配置，初值全為 0（ok=false）
u64 g_cta_serial = 0;

struct p1who_t {
  unsigned sm, dyn;
  u64 cta;
  bool ok;
};
inline u64 wkey(const p1who_t &w) { return ((u64)w.sm << 32) | w.dyn; }
p1who_t who_of(mem_fetch *mf) {
  p1who_t w;
  w.ok = false;
  w.sm = w.dyn = 0;
  w.cta = 0;
  if (mf && mf->m_p1_ok) {
    w.ok = true;
    w.sm = mf->get_sid();
    w.dyn = mf->m_p1_dwid;
    w.cta = mf->m_p1_cta;
  }
  return w;
}

// ===================== line instance =====================
const unsigned SET_CAP = 32;  // 每條 instance 最多記幾個不同的 warp／CTA
struct p1sset_t {
  std::vector<u64> v;
  u64 over;  // 已滿又遇到新成員的次數
  void clear() {
    v.clear();
    over = 0;
  }
  bool has(u64 k) const {
    for (size_t i = 0; i < v.size(); i++)
      if (v[i] == k) return true;
    return false;
  }
  void add(u64 k) {
    if (has(k)) return;
    if (v.size() < SET_CAP)
      v.push_back(k);
    else
      over++;
  }
};

// hit 分類：self、merged-waiter、同 CTA 其他 warp、同 SM 其他 CTA、其他 SM、host（命中 cudaMemcpy 填進 L2 的資料）、unattributed
enum { H_SELF = 0, H_WAITER, H_SAME_CTA, H_DIFF_CTA, H_DIFF_SM, H_HOST, H_UNATTR, N_HCAT };
// replacement 分類（換出者 vs fill owner）：self、同 CTA、同 SM 其他 CTA、其他 SM、host（被換出的是 memcpy 資料）、unattributed
enum { R_SELF = 0, R_SAME_CTA, R_DIFF_CTA, R_DIFF_SM, R_HOST, R_UNATTR, N_RCAT };
// 結束原因：被 warp 的配置換出、清空、write-evict、程式結束、被 memcpy 換出、其他
enum { E_REPL = 0, E_INVAL, E_WEVICT, E_ATEND, E_MEMCPY, E_OTHER, N_END };

struct p1inst_t {
  bool live, filled, write_alloc, orphan, memcpy;  // memcpy = cudaMemcpy 直接填進 L2 的 line
  u64 blk, t_alloc, t_fill;
  p1who_t owner;
  unsigned merges;  // fill 前被接受的讀取數（含第一次）
  p1sset_t waiters, uw, uc;  // 等待的 warp、post-fill hit 的 warp／CTA
  u64 hits, whits, hc[N_HCAT];
  mem_access_byte_mask_t bytes;  // 存活期間被存取過的 byte
  unsigned chunk[8];       // 每個 16B 區塊被存取的次數
  u64 byteacc, returned;
  p1inst_t() { reset(); }
  void reset() {
    live = filled = write_alloc = orphan = memcpy = false;
    blk = t_alloc = t_fill = 0;
    owner.ok = false;
    owner.sm = owner.dyn = 0;
    owner.cta = 0;
    merges = 0;
    waiters.clear();
    uw.clear();
    uc.clear();
    hits = whits = 0;
    memset(hc, 0, sizeof(hc));
    bytes.reset();
    memset(chunk, 0, sizeof(chunk));
    byteacc = returned = 0;
  }
};

struct p1cache_t {
  int lvl;      // 0 = L1D、1 = L2
  unsigned id;  // L1D：SM 編號；L2：1000 + bank 編號
  std::vector<p1inst_t> lines;
};
std::unordered_map<tag_array *, p1cache_t *> g_reg;
tag_array *g_last_ta = NULL;
p1cache_t *g_last_c = NULL;
u64 g_now = 0;  // 看過的最新時間（invalidate 沒有傳時間時使用）

// ===================== 彙總（每個 kernel 結束後清除）=====================
const int NMB = 34;  // 合併數 bucket：0 = 不明（orphan）、1..32、33 = 33 以上
struct p1mb_t {
  u64 n, life, hits, zero, uw, hc[N_HCAT], bytes, resid, hh[9], lh[6];
};
struct p1wstat_t {
  u64 ins, hits, own_repl, repl_by_others, caused;
};
struct p1lvl_t {
  u64 alloc, alloc_wr, alloc_memcpy, n_end, end[N_END], filled_end, unfilled_end, dead_repl,
      zero_reuse;
  u64 hits, whits, hc[N_HCAT], rc[N_RCAT], refill[4], secmiss;
  u64 sec[5], ch[9], pat[16], bytes, returned, byteacc, conc_n;
  double conc;
  u64 sum_uw, sum_uc, capped_uw, capped_uc;  // capped = 不同 warp／CTA 超過 SET_CAP 的 instance 數（unique 數只記到上限）
  u64 hit_no_inst, orphan_fill, stale_fill, repl_no_inst, set_over;
  p1mb_t mb[NMB];
  std::unordered_map<u64, p1wstat_t> warps;
  void clear() {
    std::unordered_map<u64, p1wstat_t> empty;
    warps.swap(empty);
    alloc = alloc_wr = alloc_memcpy = n_end = filled_end = unfilled_end = dead_repl =
        zero_reuse = 0;
    memset(end, 0, sizeof(end));
    hits = whits = secmiss = 0;
    memset(hc, 0, sizeof(hc));
    memset(rc, 0, sizeof(rc));
    memset(refill, 0, sizeof(refill));
    memset(sec, 0, sizeof(sec));
    memset(ch, 0, sizeof(ch));
    memset(pat, 0, sizeof(pat));
    bytes = returned = byteacc = conc_n = 0;
    conc = 0;
    sum_uw = sum_uc = capped_uw = capped_uc = 0;
    hit_no_inst = orphan_fill = stale_fill = repl_no_inst = set_over = 0;
    memset(mb, 0, sizeof(mb));
  }
  p1lvl_t() { clear(); }
};
p1lvl_t g_lvl[2];
// 被 replacement 換出的 block → 換出時間（跨 kernel 保留，用來算換出到再次配置的距離）
std::unordered_map<u64, u64> g_evict_t[2];
inline u64 ekey(const p1cache_t &c, u64 blk) {
  return ((u64)c.id << 48) | ((blk >> 5) & ((1ULL << 48) - 1));
}

// P0-b：延遲拆解（9 段）與封包
enum { S_L1Q = 0, S_UPNET, S_ROP, S_L2, S_DRAM, S_L2FILL, S_L2OUT, S_DOWNNET, S_CLUSTER, N_SEG };
struct p1net_t {
  u64 n[3], seg[3][N_SEG], bad;
  void clear() { memset(this, 0, sizeof(*this)); }
};
p1net_t g_net;
struct p1pkt_t {
  u64 n[2][4][2], bytes[2][4][2], flits[2][4][2], other;  // [方向][mf_type][是否指令讀取]
  void clear() { memset(this, 0, sizeof(*this)); }
};
p1pkt_t g_pkt;

// ===================== 工具 =====================
inline int hbucket(u64 h) {
  return h == 0 ? 0 : h == 1 ? 1 : h == 2 ? 2 : h <= 4 ? 3 : h <= 8 ? 4 : h <= 16 ? 5 : h <= 32 ? 6 : h <= 64 ? 7 : 8;
}
inline int lbucket(u64 l) {
  return l < 100 ? 0 : l < 200 ? 1 : l < 400 ? 2 : l < 800 ? 3 : l < 1600 ? 4 : 5;
}
int hit_cls(const p1inst_t &in, const p1who_t &w) {
  if (in.memcpy) return H_HOST;
  if (!w.ok || !in.owner.ok) return H_UNATTR;
  if (w.sm == in.owner.sm && w.dyn == in.owner.dyn) return H_SELF;
  if (in.waiters.has(wkey(w))) return H_WAITER;
  if (w.cta == in.owner.cta) return H_SAME_CTA;
  if (w.sm == in.owner.sm) return H_DIFF_CTA;
  return H_DIFF_SM;
}
int repl_cls(const p1inst_t &in, const p1who_t &w) {
  if (in.memcpy) return R_HOST;
  if (!w.ok || !in.owner.ok) return R_UNATTR;
  if (w.sm == in.owner.sm && w.dyn == in.owner.dyn) return R_SELF;
  if (w.cta == in.owner.cta) return R_SAME_CTA;
  if (w.sm == in.owner.sm) return R_DIFF_CTA;
  return R_DIFF_SM;
}
void add_bytes(p1inst_t &in, mem_fetch *mf) {
  const mem_access_byte_mask_t m = mf->get_access_byte_mask();  // 128 位元，第 i 位 = 這條 line 的第 i 個 byte
  in.bytes |= m;
  in.byteacc += m.count();
  static const mem_access_byte_mask_t low16(0xFFFFULL);
  for (int k = 0; k < 8; k++)
    if (((m >> (k * 16)) & low16).any()) in.chunk[k]++;
}
unsigned trailing_num(const std::string &n) {
  unsigned v = 0, mul = 1;
  for (int i = (int)n.size() - 1; i >= 0 && n[i] >= '0' && n[i] <= '9'; --i) {
    v += (n[i] - '0') * mul;
    mul *= 10;
  }
  return v;
}
p1cache_t *find_cache(tag_array *ta) {
  if (ta == g_last_ta) return g_last_c;
  std::unordered_map<tag_array *, p1cache_t *>::iterator it = g_reg.find(ta);
  if (it == g_reg.end()) return NULL;
  g_last_ta = ta;
  g_last_c = it->second;
  return it->second;
}
p1cache_t *get_cache(const std::string &name, tag_array *ta) {
  p1cache_t *c = find_cache(ta);
  if (c) return c;
  int lvl;
  if (name.compare(0, 3, "L1D") == 0)
    lvl = 0;
  else if (name.compare(0, 2, "L2") == 0)
    lvl = 1;
  else
    return NULL;
  c = new p1cache_t;
  c->lvl = lvl;
  c->id = (lvl == 0 ? 0 : 1000) + trailing_num(name);
  g_reg[ta] = c;
  g_last_ta = ta;
  g_last_c = c;
  return c;
}
p1inst_t &line_of(p1cache_t &c, unsigned idx) {
  if (idx >= c.lines.size()) c.lines.resize(idx + 1);
  return c.lines[idx];
}

void end_inst(p1cache_t &c, p1inst_t &in, int reason, const p1who_t *ev, u64 now) {
  if (!in.live) return;
  p1lvl_t &L = g_lvl[c.lvl];
  L.n_end++;
  L.end[reason]++;
  L.set_over += in.waiters.over + in.uw.over + in.uc.over;
  if (!in.filled) {
    L.unfilled_end++;
  } else {
    L.filled_end++;
    if (in.hits == 0) L.zero_reuse++;
    unsigned nb = (unsigned)in.bytes.count();
    L.bytes += nb;
    L.returned += in.returned;
    L.byteacc += in.byteacc;
    unsigned ns = 0, nc = 0, pat = 0, tot = 0, mx = 0;
    for (int s = 0; s < 4; s++) {
      bool used = false;
      for (int b = s * 32; b < s * 32 + 32 && !used; b++) used = in.bytes.test(b);
      if (used) {
        ns++;
        pat |= 1u << s;
      }
    }
    for (int k = 0; k < 8; k++) {
      bool used = false;
      for (int b = k * 16; b < k * 16 + 16 && !used; b++) used = in.bytes.test(b);
      if (used) nc++;
      tot += in.chunk[k];
      if (in.chunk[k] > mx) mx = in.chunk[k];
    }
    L.sec[ns]++;
    L.ch[nc]++;
    L.pat[pat]++;
    if (tot) {
      L.conc += (double)mx / tot;
      L.conc_n++;
    }
    L.sum_uw += in.uw.v.size();
    L.sum_uc += in.uc.v.size();
    if (in.uw.over) L.capped_uw++;
    if (in.uc.over) L.capped_uc++;
    if (c.lvl == 0) {
      int b = in.orphan ? 0 : (in.merges >= 33 ? 33 : (int)in.merges);
      p1mb_t &m = L.mb[b];
      u64 life = in.t_fill >= in.t_alloc ? in.t_fill - in.t_alloc : 0;
      m.n++;
      m.life += life;
      m.hits += in.hits;
      if (in.hits == 0) m.zero++;
      m.uw += in.uw.v.size();
      for (int j = 0; j < N_HCAT; j++) m.hc[j] += in.hc[j];
      m.bytes += nb;
      m.resid += now >= in.t_fill ? now - in.t_fill : 0;
      m.hh[hbucket(in.hits)]++;
      m.lh[lbucket(life)]++;
    }
  }
  if (reason == E_REPL) {
    if (in.filled && in.hits == 0) L.dead_repl++;
    p1who_t w;
    w.ok = false;
    w.sm = w.dyn = 0;
    w.cta = 0;
    if (ev) w = *ev;
    int k = repl_cls(in, w);
    L.rc[k]++;
    g_evict_t[c.lvl][ekey(c, in.blk)] = now;
    if (in.owner.ok) {
      p1wstat_t &o = L.warps[wkey(in.owner)];
      if (k == R_SELF)
        o.own_repl++;
      else
        o.repl_by_others++;
    }
    if (w.ok) L.warps[wkey(w)].caused++;
  }
  in.live = false;
}

void start_inst(p1cache_t &c, p1inst_t &in, u64 blk, mem_fetch *mf, bool wr, u64 now) {
  p1lvl_t &L = g_lvl[c.lvl];
  in.reset();
  in.live = true;
  in.blk = blk;
  in.t_alloc = now;
  in.owner = who_of(mf);
  in.write_alloc = wr;
  in.merges = wr ? 0 : 1;
  if (wr) {  // L2 寫入配置（lazy fetch）：寫入的資料已在 line 裡，視為配置當下就 fill
    in.filled = true;
    in.t_fill = now;
  }
  if (!wr && in.owner.ok) in.waiters.add(wkey(in.owner));
  add_bytes(in, mf);
  L.alloc++;
  if (wr) L.alloc_wr++;
  std::unordered_map<u64, u64>::iterator it = g_evict_t[c.lvl].find(ekey(c, blk));
  if (it != g_evict_t[c.lvl].end()) {
    u64 d = now >= it->second ? now - it->second : 0;
    L.refill[d <= 1000 ? 0 : d <= 10000 ? 1 : d <= 100000 ? 2 : 3]++;
    g_evict_t[c.lvl].erase(it);
  }
  if (in.owner.ok) L.warps[wkey(in.owner)].ins++;
}

// ===================== 輸出 =====================
const char *LV[2] = {"L1D", "L2"};
void print_lvl(int l, bool final_block) {
  p1lvl_t &L = g_lvl[l];
  const char *n = LV[l];
  printf("P1_%s_END alloc=%llu alloc_write=%llu alloc_memcpy=%llu ended=%llu repl=%llu inval=%llu write_evict=%llu at_end=%llu memcpy_repl=%llu other=%llu filled_end=%llu unfilled_end=%llu zero_reuse=%llu dead_repl=%llu\n",
         n, L.alloc, L.alloc_wr, L.alloc_memcpy, L.n_end, L.end[E_REPL], L.end[E_INVAL], L.end[E_WEVICT], L.end[E_ATEND], L.end[E_MEMCPY], L.end[E_OTHER],
         L.filled_end, L.unfilled_end, L.zero_reuse, L.dead_repl);
  printf("P1_%s_HIT total=%llu self=%llu waiter=%llu same_cta=%llu diff_cta=%llu diff_sm=%llu host=%llu unattr=%llu write_hits=%llu sector_miss=%llu\n",
         n, L.hits, L.hc[H_SELF], L.hc[H_WAITER], L.hc[H_SAME_CTA], L.hc[H_DIFF_CTA], L.hc[H_DIFF_SM], L.hc[H_HOST], L.hc[H_UNATTR], L.whits, L.secmiss);
  printf("P1_%s_REPL self=%llu same_cta=%llu diff_cta=%llu diff_sm=%llu host=%llu unattr=%llu\n",
         n, L.rc[R_SELF], L.rc[R_SAME_CTA], L.rc[R_DIFF_CTA], L.rc[R_DIFF_SM], L.rc[R_HOST], L.rc[R_UNATTR]);
  if (final_block)
    printf("P1_%s_REFILL le1k=%llu le10k=%llu le100k=%llu gt100k=%llu never=%llu\n", n,
           L.refill[0], L.refill[1], L.refill[2], L.refill[3], (u64)g_evict_t[l].size());
  else
    printf("P1_%s_REFILL le1k=%llu le10k=%llu le100k=%llu gt100k=%llu\n", n, L.refill[0], L.refill[1], L.refill[2], L.refill[3]);
  printf("P1_%s_SPACE n=%llu bytes=%llu returned=%llu byte_accesses=%llu conc_sum=%.3f conc_n=%llu sec=%llu,%llu,%llu,%llu,%llu chunk=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu users_warp=%llu users_cta=%llu capped_warp=%llu capped_cta=%llu\n",
         n, L.filled_end, L.bytes, L.returned, L.byteacc, L.conc, L.conc_n, L.sec[0], L.sec[1], L.sec[2], L.sec[3], L.sec[4],
         L.ch[0], L.ch[1], L.ch[2], L.ch[3], L.ch[4], L.ch[5], L.ch[6], L.ch[7], L.ch[8], L.sum_uw, L.sum_uc, L.capped_uw, L.capped_uc);
  printf("P1_%s_PATTERN", n);
  for (int p = 0; p < 16; p++) printf(" p%d%d%d%d=%llu", (p >> 3) & 1, (p >> 2) & 1, (p >> 1) & 1, p & 1, L.pat[p]);
  printf("\n");
  u64 ins = 0, hits = 0, own = 0, oth = 0, cau = 0, mx_oth = 0, w_oth = 0;
  for (std::unordered_map<u64, p1wstat_t>::iterator it = L.warps.begin(); it != L.warps.end(); ++it) {
    const p1wstat_t &w = it->second;
    ins += w.ins;
    hits += w.hits;
    own += w.own_repl;
    oth += w.repl_by_others;
    cau += w.caused;
    if (w.repl_by_others > mx_oth) mx_oth = w.repl_by_others;
    if (w.repl_by_others) w_oth++;
  }
  printf("P1_%s_WARP warps=%llu inserted=%llu hits=%llu own_repl=%llu repl_by_others=%llu caused=%llu max_repl_by_others=%llu warps_with_repl_by_others=%llu\n",
         n, (u64)L.warps.size(), ins, hits, own, oth, cau, mx_oth, w_oth);
  if (l == 0) {
    for (int b = 0; b < NMB; b++) {
      const p1mb_t &m = L.mb[b];
      if (!m.n) continue;
      printf("P1_L1D_MERGE m=%d n=%llu life=%llu hits=%llu zero=%llu uw=%llu self=%llu waiter=%llu same_cta=%llu diff_cta=%llu unattr=%llu bytes=%llu resid=%llu",
             b, m.n, m.life, m.hits, m.zero, m.uw, m.hc[H_SELF], m.hc[H_WAITER], m.hc[H_SAME_CTA], m.hc[H_DIFF_CTA], m.hc[H_UNATTR], m.bytes, m.resid);
      printf(" hh=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu", m.hh[0], m.hh[1], m.hh[2], m.hh[3], m.hh[4], m.hh[5], m.hh[6], m.hh[7], m.hh[8]);
      printf(" lh=%llu,%llu,%llu,%llu,%llu,%llu\n", m.lh[0], m.lh[1], m.lh[2], m.lh[3], m.lh[4], m.lh[5]);
    }
  }
  u64 hsum = 0, rsum = 0, esum = 0;
  for (int j = 0; j < N_HCAT; j++) hsum += L.hc[j];
  for (int j = 0; j < N_RCAT; j++) rsum += L.rc[j];
  for (int j = 0; j < N_END; j++) esum += L.end[j];
  printf("P1_%s_CHECK hit_cats_ok=%d repl_cats_ok=%d end_reasons_ok=%d bytes_le_returned=%d hit_no_inst=%llu orphan_fill=%llu stale_fill=%llu repl_no_inst=%llu set_over=%llu\n",
         n, hsum == L.hits, rsum == L.end[E_REPL], esum == L.n_end, l == 1 || L.bytes <= L.returned, L.hit_no_inst, L.orphan_fill,
         L.stale_fill, L.repl_no_inst, L.set_over);
}
void print_net() {
  static const char *cls[3] = {"l2hit", "l2pend", "dram"};
  for (int k = 0; k < 3; k++) {
    if (!g_net.n[k]) continue;
    const u64 *s = g_net.seg[k];
    printf("P1_NET class=%s n=%llu l1q=%llu up_net=%llu rop=%llu l2=%llu dram=%llu l2fill=%llu l2out=%llu down_net=%llu cluster=%llu\n",
           cls[k], g_net.n[k], s[S_L1Q], s[S_UPNET], s[S_ROP], s[S_L2], s[S_DRAM], s[S_L2FILL], s[S_L2OUT], s[S_DOWNNET], s[S_CLUSTER]);
  }
  printf("P1_NET_CHECK bad=%llu\n", g_net.bad);
  static const char *dir[2] = {"to_mem", "to_sm"};
  static const char *typ[4] = {"read_req", "write_req", "read_reply", "write_ack"};
  for (int d = 0; d < 2; d++)
    for (int t = 0; t < 4; t++)
      for (int i = 0; i < 2; i++)
        if (g_pkt.n[d][t][i])
          printf("P1_PKT dir=%s type=%s inst=%d n=%llu bytes=%llu flits=%llu\n", dir[d], typ[t], i, g_pkt.n[d][t][i],
                 g_pkt.bytes[d][t][i], g_pkt.flits[d][t][i]);
  if (g_pkt.other) printf("P1_PKT_CHECK unknown_type=%llu\n", g_pkt.other);
}
void clear_all() {
  g_lvl[0].clear();
  g_lvl[1].clear();
  g_net.clear();
  g_pkt.clear();
}


// ===================== Phase I-c：RF 當下情境（P1R_*；plan2/PROGRESS.md 第 11 節）=====================
// 事件（episode）= 同一個請求（同一個 mem_fetch，L1D 的 latency queue 與 L2 的 icnt→L2 queue 重試時都沿用同一個）
// 從第一次 RF 到被接受；嘗試次數（attempt）= 每次 RF 都算（= 舊的 RF_BREAKDOWN）。
// 當下狀態只在事件的第一次 RF 記錄，避免卡越久的請求權重越大（舊研究 13.1 第 2 點）。
const int NRF = NUM_CACHE_RESERVATION_FAIL_STATUS;
const char *RFN[NRF] = {"line_alloc", "miss_queue", "mshr_entry", "mshr_merge", "rw_pending"};
const int NDB = 12;  // 事件持續 cycles 的 bucket：0、1、2-3、4-7、…、512-1023、>=1024
inline int dbucket(u64 d) {
  int b = 0;
  while (d && b < NDB - 1) {
    d >>= 1;
    b++;
  }
  return b;
}
struct p1hist_t {  // 0..上限 的整數分布
  std::vector<u64> h;
  void add(unsigned v) {
    if (v >= h.size()) h.resize(v + 1, 0);
    h[v]++;
  }
  void clear() { h.clear(); }
  void print(const char *key) const {
    printf(" %s=", key);
    if (h.empty()) {
      printf("-");
      return;
    }
    for (size_t i = 0; i < h.size(); i++) printf(i ? ",%llu" : "%llu", h[i]);
  }
};
struct p1r_snap_t {
  u64 n, mshr_full, mq_full, set_allres, blocked, tgt_sum;
  p1hist_t mshr, mq, setres;
  void clear() {
    n = mshr_full = mq_full = set_allres = blocked = tgt_sum = 0;
    mshr.clear();
    mq.clear();
    setres.clear();
  }
};
struct p1r_laf_t {  // line 配置失敗：目標 set 的每一路為什麼不能用
  u64 n, oldest_sum, youngest_sum, lh[6], rel[N_RCAT], reserved, modified_block, no_inst;
  void clear() { memset(this, 0, sizeof(*this)); }
};
struct p1r_lvl_t {
  u64 accepted, attempts, unknown, started, closed, lost, changed;
  u64 att[NRF], ep[NRF], closed_r[NRF], dur_sum[NRF], att_sum[NRF], dur[NRF][NDB];
  p1r_snap_t snap[NRF];
  p1r_laf_t laf;
  u64 cycles, mq_nonempty, mq_full, blocked, mshr_full;
  p1hist_t mq_cyc, mshr_cyc;
  void clear() {
    accepted = attempts = unknown = started = closed = lost = changed = 0;
    memset(att, 0, sizeof(att));
    memset(ep, 0, sizeof(ep));
    memset(closed_r, 0, sizeof(closed_r));
    memset(dur_sum, 0, sizeof(dur_sum));
    memset(att_sum, 0, sizeof(att_sum));
    memset(dur, 0, sizeof(dur));
    for (int r = 0; r < NRF; r++) snap[r].clear();
    laf.clear();
    cycles = mq_nonempty = mq_full = blocked = mshr_full = 0;
    mq_cyc.clear();
    mshr_cyc.clear();
  }
  p1r_lvl_t() { clear(); }
};
p1r_lvl_t g_rl[2];
struct p1r_ep_t {
  u64 t0, id, blk;
  unsigned att;
  int r0;
  bool changed, traced;
};
struct p1r_cache_t {
  int lvl;
  unsigned id;
  bool blocked;  // 最近一個 cycle 下游是否擋住
  std::unordered_map<mem_fetch *, p1r_ep_t> open;
};
std::unordered_map<tag_array *, p1r_cache_t *> g_rreg;
tag_array *g_rlast_ta = NULL;
p1r_cache_t *g_rlast_c = NULL;
u64 g_ep_serial = 0;
p1r_cache_t *rcache(const std::string &name, tag_array *ta) {
  if (ta == g_rlast_ta) return g_rlast_c;
  std::unordered_map<tag_array *, p1r_cache_t *>::iterator it = g_rreg.find(ta);
  p1r_cache_t *c = NULL;
  if (it != g_rreg.end()) {
    c = it->second;
  } else {
    int lvl = -1;
    if (name.compare(0, 3, "L1D") == 0)
      lvl = 0;
    else if (name.compare(0, 2, "L2") == 0)
      lvl = 1;
    if (lvl >= 0) {
      c = new p1r_cache_t;
      c->lvl = lvl;
      c->id = (lvl == 0 ? 0 : 1000) + trailing_num(name);
      c->blocked = false;
    }
    g_rreg[ta] = c;  // 不追蹤的 cache 也記下（值為 NULL），下次不用再比對名稱
  }
  g_rlast_ta = ta;
  g_rlast_c = c;
  return c;
}
// 事件層級 trace（研究計畫的 reservation_fail.csv）：環境變數 P1R_TRACE=檔名 才輸出；
// P1R_TRACE_EVERY=k 每 k 個事件取 1 個（取到的事件記下每次嘗試與被接受），P1R_TRACE_MAX 為最多列數
FILE *g_tr = NULL;
bool g_tr_init = false;
u64 g_tr_every = 1, g_tr_max = 200000, g_tr_rows = 0;
void tr_open() {
  g_tr_init = true;
  const char *f = getenv("P1R_TRACE");
  if (!f || !*f) return;
  g_tr = fopen(f, "w");
  if (!g_tr) return;
  const char *e = getenv("P1R_TRACE_EVERY");
  const char *m = getenv("P1R_TRACE_MAX");
  if (e && atoll(e) > 0) g_tr_every = atoll(e);
  if (m && atoll(m) > 0) g_tr_max = atoll(m);
  fprintf(g_tr, "cycle,cache,event,episode,attempt,reason,sid,warp,cta,pc,block,set,mshr_used,mshr_cap,missq,missq_cap,set_reserved,downstream_blocked,target_merge\n");
}
void tr_row(const p1r_cache_t &c, const char *ev, const p1r_ep_t &e, int reason, mem_fetch *mf,
            const p1r_ctx_t *x, unsigned setres, u64 now) {
  if (!g_tr || g_tr_rows >= g_tr_max) return;
  g_tr_rows++;
  p1who_t w = who_of(mf);
  fprintf(g_tr, "%llu,%s%u,%s,%llu,%u,%s,%d,%d,%lld,%llu,0x%llx,", now, c.lvl ? "L2_" : "L1D_", c.lvl ? c.id - 1000 : c.id,
          ev, e.id, e.att, reason >= 0 && reason < NRF ? RFN[reason] : "-", w.ok ? (int)w.sm : -1,
          w.ok ? (int)w.dyn : -1, w.ok ? (long long)w.cta : -1LL, (u64)mf->get_pc(), (u64)mf->get_addr());
  if (x)
    fprintf(g_tr, "%u,%u,%u,%u,%u,%u,%d,%u\n", x->set, x->mshr_used, x->mshr_cap, x->mq, x->mq_cap, setres, c.blocked ? 1 : 0,
            x->tgt_merge);
  else
    fprintf(g_tr, ",,,,,,,\n");
}
// 事件第一次 RF：記下當下狀態；line 配置失敗時看目標 set 的每一路
void rf_snapshot(p1r_cache_t &rc, tag_array *ta, int r, mem_fetch *mf, const p1r_ctx_t &x, u64 now,
                 unsigned &setres_out) {
  p1r_lvl_t &L = g_rl[rc.lvl];
  p1r_snap_t &S = L.snap[r];
  unsigned setres = 0, modb = 0;
  u64 oldest = 0, youngest = (u64)-1;
  bool any = false;
  p1cache_t *pc = find_cache(ta);
  p1who_t req = who_of(mf);
  u64 rel[N_RCAT];
  memset(rel, 0, sizeof(rel));
  u64 noinst = 0;
  for (unsigned w = 0; w < x.assoc; w++) {
    unsigned idx = x.set * x.assoc + w;
    cache_block_t *b = ta->get_block(idx);
    if (b->is_reserved_line()) {
      setres++;
      const p1inst_t *in = (pc && idx < pc->lines.size() && pc->lines[idx].live) ? &pc->lines[idx] : NULL;
      if (in) {
        u64 age = now >= in->t_alloc ? now - in->t_alloc : 0;
        if (!any || age > oldest) oldest = age;
        if (!any || age < youngest) youngest = age;
        any = true;
        rel[repl_cls(*in, req)]++;
      } else {
        noinst++;
      }
    } else if (b->is_modified_line()) {
      modb++;
    }
  }
  S.n++;
  S.mshr.add(x.mshr_used);
  S.mq.add(x.mq);
  S.setres.add(setres);
  if (x.mshr_used >= x.mshr_cap) S.mshr_full++;
  if (x.mq >= x.mq_cap) S.mq_full++;
  if (setres >= x.assoc) S.set_allres++;
  if (rc.blocked) S.blocked++;
  S.tgt_sum += x.tgt_merge;
  if (r == LINE_ALLOC_FAIL) {
    p1r_laf_t &A = L.laf;
    A.n++;
    A.reserved += setres;
    A.modified_block += modb;
    A.no_inst += noinst;
    for (int k = 0; k < N_RCAT; k++) A.rel[k] += rel[k];
    if (any) {
      A.oldest_sum += oldest;
      A.youngest_sum += youngest;
      A.lh[lbucket(oldest)]++;
    }
  }
  setres_out = setres;
}
void print_p1r(int l, bool final_block) {
  p1r_lvl_t &L = g_rl[l];
  const char *n = LV[l];
  u64 open = 0;
  for (std::unordered_map<tag_array *, p1r_cache_t *>::iterator it = g_rreg.begin(); it != g_rreg.end(); ++it)
    if (it->second && it->second->lvl == l) open += it->second->open.size();
  printf("P1R_%s_ACC accepted=%llu rf_attempts=%llu unknown_reason=%llu episodes_started=%llu episodes_closed=%llu open_now=%llu lost=%llu reason_changed=%llu\n",
         n, L.accepted, L.attempts, L.unknown, L.started, L.closed, open, L.lost, L.changed);
  u64 sa = 0, se = 0, sc = 0;
  for (int r = 0; r < NRF; r++) {
    sa += L.att[r];
    se += L.ep[r];
    sc += L.closed_r[r];
    if (!L.att[r] && !L.ep[r] && !L.closed_r[r]) continue;
    printf("P1R_%s_RF reason=%s attempts=%llu episodes=%llu closed=%llu dur_sum=%llu att_sum=%llu dur=", n, RFN[r], L.att[r], L.ep[r],
           L.closed_r[r], L.dur_sum[r], L.att_sum[r]);
    for (int b = 0; b < NDB; b++) printf(b ? ",%llu" : "%llu", L.dur[r][b]);
    printf("\n");
    const p1r_snap_t &S = L.snap[r];
    if (!S.n) continue;
    printf("P1R_%s_SNAP reason=%s n=%llu mshr_full=%llu mq_full=%llu set_all_reserved=%llu blocked=%llu tgt_merge_sum=%llu", n, RFN[r],
           S.n, S.mshr_full, S.mq_full, S.set_allres, S.blocked, S.tgt_sum);
    S.mshr.print("mshr_h");
    S.mq.print("mq_h");
    S.setres.print("setres_h");
    printf("\n");
  }
  const p1r_laf_t &A = L.laf;
  if (A.n)
    printf("P1R_%s_LAF n=%llu reserved=%llu modified_block=%llu no_inst=%llu oldest_sum=%llu youngest_sum=%llu oldest_lh=%llu,%llu,%llu,%llu,%llu,%llu self=%llu same_cta=%llu diff_cta=%llu diff_sm=%llu host=%llu unattr=%llu\n",
           n, A.n, A.reserved, A.modified_block, A.no_inst, A.oldest_sum, A.youngest_sum, A.lh[0], A.lh[1], A.lh[2], A.lh[3], A.lh[4],
           A.lh[5], A.rel[R_SELF], A.rel[R_SAME_CTA], A.rel[R_DIFF_CTA], A.rel[R_DIFF_SM], A.rel[R_HOST], A.rel[R_UNATTR]);
  printf("P1R_%s_CYC cycles=%llu mq_nonempty=%llu mq_full=%llu blocked=%llu mshr_full=%llu", n, L.cycles, L.mq_nonempty, L.mq_full,
         L.blocked, L.mshr_full);
  L.mq_cyc.print("mq_h");
  L.mshr_cyc.print("mshr_h");
  printf("\n");
  printf("P1R_%s_CHECK attempts_ok=%d episodes_ok=%d closed_ok=%d unknown_reason=%llu%s\n", n, sa == L.attempts, se == L.started,
         sc == L.closed, L.unknown, final_block ? " final=1" : "");
}


// ===================== Phase I-d：DRAM trace（P1D_*；plan2/PROGRESS.md 11.5）=====================
// 時間一律用 core cycle。row 狀態在被排程挑中當下依 bank 的實際狀態分類：hit（開著同一個 row）、
// conflict（開著別的 row）、miss（沒有開著的 row）。
enum { D_HIT = 0, D_CONF, D_MISS, N_DST };
const char *DSTN[N_DST] = {"hit", "conflict", "miss"};
const int NLB = 24;  // log2 bucket：0、1、2-3、4-7、…、>= 2^22
inline int l2b(u64 v) {
  int b = 0;
  while (v && b < NLB - 1) {
    v >>= 1;
    b++;
  }
  return b;
}
struct p1lh_t {
  u64 h[NLB];
  void clear() { memset(h, 0, sizeof(h)); }
  void add(u64 v, u64 n = 1) { h[l2b(v)] += n; }
  void print(const char *key) const {
    int last = -1;
    for (int i = 0; i < NLB; i++)
      if (h[i]) last = i;
    printf(" %s=", key);
    if (last < 0) {
      printf("-");
      return;
    }
    for (int i = 0; i <= last; i++) printf(i ? ",%llu" : "%llu", h[i]);
  }
};
const int NLW = 5;
const unsigned LW[NLW] = {1, 8, 16, 32, 64};  // ideal lookahead 的 window
const int NBW = 3;
const u64 BW[NBW] = {100, 500, 1000};  // burstiness 的時間區間
struct p1d_look_t {
  std::deque<unsigned> q;
  long long open;
  p1d_look_t() : open(-1) {}
};
struct p1d_bank_t {
  long long arr_row, srv_row;
  u64 arr_run, srv_run, seq;
  std::unordered_map<unsigned, std::pair<u64, u64> > last;  // row → (上次到達時間, 到達序號)
  p1d_look_t look[NLW];
  u64 last_done;  // Phase I-h：這個 bank 上一個請求完成的 core cycle
  bool has_done;
  p1d_bank_t() : arr_row(-1), srv_row(-1), arr_run(0), srv_run(0), seq(0), last_done(0), has_done(false) {}
};
struct p1d_ch_t {
  std::vector<p1d_bank_t> bk;
  u64 bw_idx[NBW], bw_cnt[NBW];
  bool bw_on[NBW];
  p1d_ch_t() {
    memset(bw_idx, 0, sizeof(bw_idx));
    memset(bw_cnt, 0, sizeof(bw_cnt));
    memset(bw_on, 0, sizeof(bw_on));
  }
};
std::vector<p1d_ch_t> g_dch;
struct p1d_seg_t {
  u64 arrived, scheduled, done, rd, wr, wb, st[2][N_DST];
  u64 lat_n[N_DST], q_sum[N_DST], s_sum[N_DST];
  p1lh_t tot_h[N_DST];
  u64 bw_n[NBW], bw_sum[NBW], bw_sumsq[NBW], bw_max[NBW], bw_zero[NBW];
  p1lh_t bw_h[NBW], run_arr, run_srv, reuse_t, reuse_d;
  u64 first_touch, look_n[NLW], look_hits[NLW];
  std::vector<std::vector<u64> > bank_n;
  u64 q_cycles, q_full;
  std::vector<u64> q_h;
  // Phase I-f（P1DS）：6 個 channel 加總；ds_busy_sum／ds_busy_cyc 依 channel 分開，給 BLP 核對
  int ds_fifo;  // -1 = 還沒有資料
  u64 ds_cycles, ds_disp, ds_qne, ds_qne_nodisp, ds_hol, ds_headwait, ds_ri_sum, ds_ri_cyc, ds_ri_disp, ds_full, ds_bad;
  std::vector<u64> ds_busy_h, ds_busy_sum, ds_busy_cyc;
  // Phase I-h（P1DR）：[0] = row hit、[1] = 要切換（conflict 或 miss）
  u64 gap_n[2], gap_sum[2], max_wait, bk_cyc, bk_sw, bk_col, bk_wait, bk_idle, sort_n, sort_aged, sort_diff;
  p1lh_t gap_h[2];
  void clear() {
    memset(gap_n, 0, sizeof(gap_n));
    memset(gap_sum, 0, sizeof(gap_sum));
    gap_h[0].clear();
    gap_h[1].clear();
    max_wait = bk_cyc = bk_sw = bk_col = bk_wait = bk_idle = sort_n = sort_aged = sort_diff = 0;
    arrived = scheduled = done = rd = wr = wb = first_touch = q_cycles = q_full = 0;
    ds_fifo = -1;
    ds_cycles = ds_disp = ds_qne = ds_qne_nodisp = ds_hol = ds_headwait = ds_ri_sum = ds_ri_cyc = ds_ri_disp = ds_full =
        ds_bad = 0;
    ds_busy_h.clear();
    ds_busy_sum.clear();
    ds_busy_cyc.clear();
    memset(st, 0, sizeof(st));
    memset(lat_n, 0, sizeof(lat_n));
    memset(q_sum, 0, sizeof(q_sum));
    memset(s_sum, 0, sizeof(s_sum));
    for (int k = 0; k < N_DST; k++) tot_h[k].clear();
    memset(bw_n, 0, sizeof(bw_n));
    memset(bw_sum, 0, sizeof(bw_sum));
    memset(bw_sumsq, 0, sizeof(bw_sumsq));
    memset(bw_max, 0, sizeof(bw_max));
    memset(bw_zero, 0, sizeof(bw_zero));
    for (int k = 0; k < NBW; k++) bw_h[k].clear();
    run_arr.clear();
    run_srv.clear();
    reuse_t.clear();
    reuse_d.clear();
    memset(look_n, 0, sizeof(look_n));
    memset(look_hits, 0, sizeof(look_hits));
    bank_n.clear();
    q_h.clear();
  }
  p1d_seg_t() { clear(); }
};
p1d_seg_t g_dseg;
FILE *g_dtr = NULL;
bool g_dtr_init = false;
u64 g_dtr_every = 1, g_dtr_max = 500000, g_dtr_rows = 0, g_dtr_seen = 0;

p1d_bank_t &dbank(unsigned ch, unsigned nbk, unsigned b) {
  if (ch >= g_dch.size()) g_dch.resize(ch + 1);
  p1d_ch_t &c = g_dch[ch];
  if (c.bk.size() < nbk) c.bk.resize(nbk);
  if (g_dseg.bank_n.size() <= ch) g_dseg.bank_n.resize(ch + 1);
  if (g_dseg.bank_n[ch].size() < nbk) g_dseg.bank_n[ch].resize(nbk, 0);
  return c.bk[b];
}
void bw_close(int k, u64 cnt) {
  p1d_seg_t &S = g_dseg;
  S.bw_n[k]++;
  S.bw_sum[k] += cnt;
  S.bw_sumsq[k] += cnt * cnt;
  if (cnt > S.bw_max[k]) S.bw_max[k] = cnt;
  if (!cnt) S.bw_zero[k]++;
  S.bw_h[k].add(cnt);
}
void look_step(p1d_look_t &L, int k) {
  size_t pick = 0;
  bool hit = false;
  for (size_t i = 0; i < L.q.size(); i++)
    if ((long long)L.q[i] == L.open) {
      pick = i;
      hit = true;
      break;
    }
  L.open = L.q[pick];
  L.q.erase(L.q.begin() + pick);
  g_dseg.look_n[k]++;
  if (hit) g_dseg.look_hits[k]++;
}
// 每段（kernel）結束：把還在進行的 window、連續長度、lookahead 結算
void p1d_flush() {
  for (size_t ch = 0; ch < g_dch.size(); ch++) {
    p1d_ch_t &c = g_dch[ch];
    for (int k = 0; k < NBW; k++)
      if (c.bw_on[k]) {
        bw_close(k, c.bw_cnt[k]);
        c.bw_on[k] = false;
      }
    for (size_t b = 0; b < c.bk.size(); b++) {
      p1d_bank_t &B = c.bk[b];
      if (B.arr_run) g_dseg.run_arr.add(B.arr_run);
      if (B.srv_run) g_dseg.run_srv.add(B.srv_run);
      B.arr_run = B.srv_run = 0;
      B.arr_row = B.srv_row = -1;
      for (int k = 0; k < NLW; k++)
        while (!B.look[k].q.empty()) look_step(B.look[k], k);
    }
  }
}
void print_p1d(bool final_block) {
  p1d_seg_t &S = g_dseg;
  printf("P1D_REQ arrived=%llu scheduled=%llu done=%llu read=%llu write=%llu writeback=%llu\n", S.arrived, S.scheduled, S.done,
         S.rd, S.wr, S.wb);
  for (int w = 0; w < 2; w++)
    printf("P1D_ROW rw=%s hit=%llu conflict=%llu miss=%llu\n", w ? "write" : "read", S.st[w][D_HIT], S.st[w][D_CONF],
           S.st[w][D_MISS]);
  for (int k = 0; k < N_DST; k++) {
    if (!S.lat_n[k]) continue;
    printf("P1D_LAT status=%s n=%llu queue_sum=%llu service_sum=%llu", DSTN[k], S.lat_n[k], S.q_sum[k], S.s_sum[k]);
    S.tot_h[k].print("total_h");
    printf("\n");
  }
  for (int k = 0; k < NBW; k++) {
    if (!S.bw_n[k]) continue;
    printf("P1D_BURST w=%llu windows=%llu sum=%llu sumsq=%llu max=%llu zero=%llu", BW[k], S.bw_n[k], S.bw_sum[k], S.bw_sumsq[k],
           S.bw_max[k], S.bw_zero[k]);
    S.bw_h[k].print("h");
    printf("\n");
  }
  printf("P1D_RUN order=arrival");
  S.run_arr.print("h");
  printf("\nP1D_RUN order=service");
  S.run_srv.print("h");
  printf("\nP1D_REUSE first=%llu", S.first_touch);
  S.reuse_t.print("time_h");
  S.reuse_d.print("dist_h");
  printf("\n");
  for (int k = 0; k < NLW; k++) printf("P1D_LOOK w=%u n=%llu hits=%llu\n", LW[k], S.look_n[k], S.look_hits[k]);
  for (size_t ch = 0; ch < S.bank_n.size(); ch++) {
    u64 t = 0;
    for (size_t b = 0; b < S.bank_n[ch].size(); b++) t += S.bank_n[ch][b];
    if (!t) continue;
    printf("P1D_BANK ch=%u n=", (unsigned)ch);
    for (size_t b = 0; b < S.bank_n[ch].size(); b++) printf(b ? ",%llu" : "%llu", S.bank_n[ch][b]);
    printf("\n");
  }
  printf("P1D_QUEUE cycles=%llu full=%llu", S.q_cycles, S.q_full);
  printf(" h=");
  if (S.q_h.empty()) printf("-");
  for (size_t i = 0; i < S.q_h.size(); i++) printf(i ? ",%llu" : "%llu", S.q_h[i]);
  printf("\n");
  // Phase I-f
  if (S.ds_fifo >= 0) {
    printf("P1DS sched=%s cycles=%llu disp=%llu qne=%llu qne_nodisp=%llu hol=%llu headwait=%llu ri_sum=%llu ri_cyc=%llu "
           "ri_disp=%llu full=%llu bad=%llu busy_h=",
           S.ds_fifo ? "fifo" : "frfcfs", S.ds_cycles, S.ds_disp, S.ds_qne, S.ds_qne_nodisp, S.ds_hol, S.ds_headwait,
           S.ds_ri_sum, S.ds_ri_cyc, S.ds_ri_disp, S.ds_full, S.ds_bad);
    for (size_t i = 0; i < S.ds_busy_h.size(); i++) printf(i ? ",%llu" : "%llu", S.ds_busy_h[i]);
    printf("\n");
    for (size_t ch = 0; ch < S.ds_busy_sum.size(); ch++)
      printf("P1DS_CH ch=%u busy_sum=%llu busy_cyc=%llu\n", (unsigned)ch, S.ds_busy_sum[ch], S.ds_busy_cyc[ch]);
    // FR-FCFS：沒派又有閒著可派的 bank 應該不會發生；FCFS：沒派時一定分成 hol 或 headwait
    bool ok = S.ds_disp == S.scheduled && S.ds_bad == 0 &&
              (S.ds_fifo ? S.ds_hol + S.ds_headwait == S.ds_qne_nodisp : S.ds_hol == 0);
    printf("P1DS_CHECK disp_ok=%d ok=%d\n", S.ds_disp == S.scheduled, ok);
  }
  u64 sst = 0;
  for (int w = 0; w < 2; w++)
    for (int k = 0; k < N_DST; k++) sst += S.st[w][k];
  bool look_ok = true;
  for (int k = 0; k < NLW; k++) look_ok = look_ok && S.look_n[k] == S.arrived;
  printf("P1D_CHECK status_ok=%d look_ok=%d%s\n", sst == S.scheduled, look_ok, final_block ? " final=1" : "");
  // Phase I-h：gap 是 core cycle；bank 狀態是 bank × DRAM cycle（6 個 channel 加總）
  printf("P1DR gap_hit_n=%llu gap_hit_sum=%llu gap_sw_n=%llu gap_sw_sum=%llu max_wait=%llu bank_cycles=%llu sw=%llu col=%llu "
         "wait=%llu idle=%llu sort_n=%llu sort_aged=%llu sort_diff=%llu",
         S.gap_n[0], S.gap_sum[0], S.gap_n[1], S.gap_sum[1], S.max_wait, S.bk_cyc, S.bk_sw, S.bk_col, S.bk_wait, S.bk_idle,
         S.sort_n, S.sort_aged, S.sort_diff);
  S.gap_h[0].print("gap_hit_h");
  S.gap_h[1].print("gap_sw_h");
  printf("\n");
}

// 程式結束：仍存活的 instance 以 at_end 結束，印最後一段（uid=end），並印從未再配置的換出數
struct p1final_t {
  ~p1final_t() {
    if (g_reg.empty() && !g_net.n[0] && !g_net.n[1] && !g_net.n[2]) return;
    for (std::unordered_map<tag_array *, p1cache_t *>::iterator it = g_reg.begin(); it != g_reg.end(); ++it) {
      p1cache_t &c = *it->second;
      for (size_t i = 0; i < c.lines.size(); i++) end_inst(c, c.lines[i], E_ATEND, NULL, g_now);
    }
    printf("P1_KERNEL uid=end name=(program_end) kernel_cycles=0\n");
    print_lvl(0, true);
    print_lvl(1, true);
    print_net();
    print_p1r(0, true);
    print_p1r(1, true);
    p1d_flush();
    print_p1d(true);
    p1n_print(true);
    p1m_print_clear();
    if (g_tr) fclose(g_tr);
    if (g_dtr) fclose(g_dtr);
    fflush(stdout);
  }
};
p1final_t g_final;

}  // namespace

// ===================== 對外介面 =====================
unsigned long long p1_new_cta() { return ++g_cta_serial; }

void p1_warp_init(unsigned sid, unsigned wid, unsigned dyn_wid, unsigned long long cta_serial) {
  if (sid >= P1_MAX_SID || wid >= P1_MAX_WID) return;
  g_wslot[sid][wid].dyn = dyn_wid;
  g_wslot[sid][wid].cta = cta_serial;
  g_wslot[sid][wid].ok = true;
}

void p1_lookup_warp(unsigned sid, unsigned wid, unsigned &dyn, unsigned long long &cta, bool &ok) {
  ok = false;
  dyn = 0;
  cta = 0;
  if (sid >= P1_MAX_SID || wid >= P1_MAX_WID || !g_wslot[sid][wid].ok) return;
  dyn = g_wslot[sid][wid].dyn;
  cta = g_wslot[sid][wid].cta;
  ok = true;
}

void p1_access_before(const std::string &name, tag_array *ta, unsigned idx, p1_snap_t &s) {
  s.use = false;
  s.occ = false;
  s.blk = 0;
  if (idx == (unsigned)-1) return;
  if (!get_cache(name, ta)) return;
  cache_block_t *cb = ta->get_block(idx);
  s.use = true;
  s.occ = !cb->is_invalid_line();
  s.blk = cb->m_block_addr;
}

void p1_access_after(const std::string &name, tag_array *ta, unsigned idx, const p1_snap_t &s, mem_fetch *mf,
                     bool wr, int probe, int acc, unsigned long long blk, unsigned long long time) {
  if (!s.use || acc == RESERVATION_FAIL) return;
  p1cache_t *cp = find_cache(ta);
  if (!cp) return;
  p1cache_t &c = *cp;
  if (time > g_now) g_now = time;
  p1lvl_t &L = g_lvl[c.lvl];
  cache_block_t *cb = ta->get_block(idx);
  bool occ_a = !cb->is_invalid_line();
  u64 blk_a = cb->m_block_addr;
  p1inst_t &in = line_of(c, idx);
  p1who_t w = who_of(mf);

  // 1. 這次存取配置了新 line（可能換出舊的）
  if (occ_a && blk_a == blk && (!s.occ || s.blk != blk)) {
    if (in.live) {
      if (s.occ && in.blk == s.blk)
        end_inst(c, in, E_REPL, &w, time);
      else
        end_inst(c, in, E_OTHER, NULL, time);
    } else if (s.occ) {
      L.repl_no_inst++;
    }
    start_inst(c, in, blk, mf, wr, time);
    return;
  }
  // 2. 這次存取讓 line 失效（L1D global write 命中時的 write-evict）
  if (s.occ && s.blk == blk && !occ_a) {
    if (in.live && in.blk == blk) end_inst(c, in, E_WEVICT, &w, time);
    return;
  }
  // 3. 同一條 line 繼續存活
  if (!(s.occ && s.blk == blk && occ_a && blk_a == blk)) return;
  if (!in.live || in.blk != blk) {
    if (probe == HIT && !wr) L.hit_no_inst++;
    return;
  }
  const bool count_bytes = !(c.lvl == 0 && wr);  // L1D 的空間利用只算讀取（L1D 不做 write allocate）
  if (probe == HIT) {
    if (wr) {
      in.whits++;
      L.whits++;
    } else {
      int k = hit_cls(in, w);
      in.hits++;
      in.hc[k]++;
      L.hits++;
      L.hc[k]++;
      if (w.ok) {
        in.uw.add(wkey(w));
        in.uc.add(w.cta);
        L.warps[wkey(w)].hits++;
      }
    }
    if (count_bytes) add_bytes(in, mf);
  } else if (probe == HIT_RESERVED) {
    if (!wr) {
      if (!in.filled) in.merges++;
      if (w.ok) in.waiters.add(wkey(w));
    }
    if (count_bytes) add_bytes(in, mf);
  } else if (probe == SECTOR_MISS) {
    L.secmiss++;
    if (count_bytes) add_bytes(in, mf);
  }
}

void p1_fill(const std::string &name, tag_array *ta, unsigned idx, unsigned long long blk, unsigned long long time,
             unsigned bytes) {
  if (idx == (unsigned)-1) return;
  p1cache_t *cp = get_cache(name, ta);
  if (!cp) return;
  p1cache_t &c = *cp;
  if (time > g_now) g_now = time;
  p1inst_t &in = line_of(c, idx);
  if (ta->get_block(idx)->m_block_addr != blk) {  // line 已被重新配置給別的 block：過期的回填，不追蹤
    g_lvl[c.lvl].stale_fill++;
    return;
  }
  if (in.live && in.blk == blk) {
    if (!in.filled) {
      in.filled = true;
      in.t_fill = time;
    }
    in.returned += bytes;
    return;
  }
  // 配置後被清空（invalidate）、資料才回來：line 仍被填成有效，建一個身分不明的 orphan instance 繼續追蹤
  if (in.live) end_inst(c, in, E_OTHER, NULL, time);
  in.reset();
  in.live = in.filled = in.orphan = true;
  in.blk = blk;
  in.t_alloc = in.t_fill = time;
  in.returned = bytes;
  g_lvl[c.lvl].orphan_fill++;
}

void p1_memcpy_after(const std::string &name, tag_array *ta, unsigned idx, const p1_snap_t &s,
                     unsigned long long blk, unsigned long long time) {
  if (!s.use) return;
  p1cache_t *cp = find_cache(ta);
  if (!cp) return;
  p1cache_t &c = *cp;
  if (time > g_now) g_now = time;
  cache_block_t *cb = ta->get_block(idx);
  if (cb->is_invalid_line() || cb->m_block_addr != blk || (s.occ && s.blk == blk)) return;  // 沒有新配置（只補 sector）
  p1lvl_t &L = g_lvl[c.lvl];
  p1inst_t &in = line_of(c, idx);
  if (in.live)
    end_inst(c, in, E_MEMCPY, NULL, time);
  else if (s.occ)
    L.repl_no_inst++;
  in.reset();
  in.live = in.filled = in.memcpy = true;
  in.blk = blk;
  in.t_alloc = in.t_fill = time;
  L.alloc_memcpy++;
}

void p1_invalidate_all(tag_array *ta) {
  p1cache_t *cp = find_cache(ta);
  if (!cp) return;
  for (size_t i = 0; i < cp->lines.size(); i++) end_inst(*cp, cp->lines[i], E_INVAL, NULL, g_now);
}

void p1_invalidate_line(tag_array *ta, unsigned idx) {
  p1cache_t *cp = find_cache(ta);
  if (!cp || idx >= cp->lines.size()) return;
  end_inst(*cp, cp->lines[idx], E_INVAL, NULL, g_now);
}

void p1_lat(int cls, unsigned long long A, unsigned long long Q, unsigned long long P, unsigned long long I,
            unsigned long long D, unsigned long long R, unsigned long long H, unsigned long long S,
            unsigned long long C, unsigned long long T) {
  if (cls < 0 || cls > 2) return;
  bool ok = P && S && C && Q <= P && P <= I && H <= S && S <= C && C <= T;
  if (!ok) {
    g_net.bad++;
    return;
  }
  u64 *s = g_net.seg[cls];
  g_net.n[cls]++;
  s[S_L1Q] += Q - A;
  s[S_UPNET] += P - Q;
  s[S_ROP] += I - P;
  s[S_L2] += (D ? D : H) - I;
  s[S_DRAM] += D ? R - D : 0;
  s[S_L2FILL] += D ? H - R : 0;
  s[S_L2OUT] += S - H;
  s[S_DOWNNET] += C - S;
  s[S_CLUSTER] += T - C;
}

void p1_packet(int dir, mem_fetch *mf, unsigned bytes, unsigned flits) {
  int t = (int)mf->get_type();
  if (dir < 0 || dir > 1 || t < 0 || t > 3) {
    g_pkt.other++;
    return;
  }
  int i = mf->get_access_type() == INST_ACC_R ? 1 : 0;
  g_pkt.n[dir][t][i]++;
  g_pkt.bytes[dir][t][i] += bytes;
  g_pkt.flits[dir][t][i] += flits;
}

void p1_kernel_end(const std::string &names, const std::string &uids, unsigned long long kernel_cycles) {
  printf("P1_KERNEL uid=%s name=%s kernel_cycles=%llu\n", uids.c_str(), names.c_str(), kernel_cycles);
  print_lvl(0, false);
  print_lvl(1, false);
  print_net();
  print_p1r(0, false);
  print_p1r(1, false);
  p1d_flush();
  print_p1d(false);
  p1n_print(false);
  p1m_print_clear();
  fflush(stdout);
  clear_all();
  g_rl[0].clear();
  g_rl[1].clear();
  g_dseg.clear();
}

// ===================== Phase I-c 對外介面 =====================
void p1r_access(const std::string &name, tag_array *ta, mem_fetch *mf, bool rf, int rf_reason, const p1r_ctx_t &ctx,
                unsigned long long time) {
  p1r_cache_t *c = rcache(name, ta);
  if (!c || !mf) return;
  if (!g_tr_init) tr_open();
  p1r_lvl_t &L = g_rl[c->lvl];
  std::unordered_map<mem_fetch *, p1r_ep_t>::iterator it = c->open.find(mf);
  // 用 128B line 位址比對：L1D 的請求被接受（新 miss）時 send_read_request 會把 mf 的位址改成 MSHR 位址，
  // 所以接受那一次的位址可能和 RF 時不同（第一版用完整位址比對，L1D 有一半事件被誤判為 lost）
  u64 blk = (u64)mf->get_addr() & ~(u64)127;
  if (it != c->open.end() && it->second.blk != blk) {  // 同一個指標換成別的請求（不應發生）：舊事件作廢
    L.lost++;
    c->open.erase(it);
    it = c->open.end();
  }
  if (!rf) {
    L.accepted++;
    if (it != c->open.end()) {
      p1r_ep_t &e = it->second;
      u64 d = time >= e.t0 ? time - e.t0 : 0;
      L.closed++;
      L.closed_r[e.r0]++;
      L.dur_sum[e.r0] += d;
      L.att_sum[e.r0] += e.att;
      L.dur[e.r0][dbucket(d)]++;
      if (e.traced) tr_row(*c, "accept", e, -1, mf, NULL, 0, time);
      c->open.erase(it);
    }
    return;
  }
  L.attempts++;
  if (rf_reason < 0 || rf_reason >= NRF) {
    L.unknown++;
    return;
  }
  L.att[rf_reason]++;
  unsigned setres = 0;
  if (it == c->open.end()) {
    p1r_ep_t e;
    e.t0 = time;
    e.id = ++g_ep_serial;
    e.blk = blk;
    e.att = 1;
    e.r0 = rf_reason;
    e.changed = false;
    e.traced = g_tr && (e.id % g_tr_every == 0);
    L.started++;
    L.ep[rf_reason]++;
    rf_snapshot(*c, ta, rf_reason, mf, ctx, time, setres);
    c->open[mf] = e;
    if (e.traced) tr_row(*c, "rf", e, rf_reason, mf, &ctx, setres, time);
  } else {
    p1r_ep_t &e = it->second;
    e.att++;
    if (rf_reason != e.r0 && !e.changed) {
      e.changed = true;
      L.changed++;
    }
    if (e.traced) {
      for (unsigned w = 0; w < ctx.assoc; w++)
        if (ta->get_block(ctx.set * ctx.assoc + w)->is_reserved_line()) setres++;
      tr_row(*c, "rf", e, rf_reason, mf, &ctx, setres, time);
    }
  }
}

void p1r_cycle(const std::string &name, tag_array *ta, unsigned mq, unsigned mq_cap, bool blocked, unsigned mshr_used,
               unsigned mshr_cap) {
  p1r_cache_t *c = rcache(name, ta);
  if (!c) return;
  c->blocked = blocked;
  p1r_lvl_t &L = g_rl[c->lvl];
  L.cycles++;
  if (mq) L.mq_nonempty++;
  if (mq >= mq_cap) L.mq_full++;
  if (blocked) L.blocked++;
  if (mshr_used >= mshr_cap) L.mshr_full++;
  L.mq_cyc.add(mq);
  L.mshr_cyc.add(mshr_used);
}

// ===================== Phase I-d 對外介面 =====================
void p1d_arrive(unsigned ch, unsigned nbk, dram_req_t *r, unsigned long long now) {
  if (!r) return;
  if (!g_dtr_init) {
    g_dtr_init = true;
    const char *f = getenv("P1D_TRACE");
    if (f && *f && (g_dtr = fopen(f, "w"))) {
      const char *e = getenv("P1D_TRACE_EVERY");
      const char *m = getenv("P1D_TRACE_MAX");
      if (e && atoll(e) > 0) g_dtr_every = atoll(e);
      if (m && atoll(m) > 0) g_dtr_max = atoll(m);
      fprintf(g_dtr, "ch,bank,row,col,rw,access_type,sid,warp,cta,arrive,sched,done,status\n");
    }
  }
  r->p1_arr = now;
  p1d_seg_t &S = g_dseg;
  S.arrived++;
  if (r->rw == WRITE) {
    if (r->data && r->data->get_access_type() == L2_WRBK_ACC)
      S.wb++;
    else
      S.wr++;
  } else {
    S.rd++;
  }
  p1d_bank_t &B = dbank(ch, nbk, r->bk);
  S.bank_n[ch][r->bk]++;
  p1d_ch_t &C = g_dch[ch];
  for (int k = 0; k < NBW; k++) {
    u64 idx = now / BW[k];
    if (!C.bw_on[k]) {
      C.bw_on[k] = true;
      C.bw_idx[k] = idx;
      C.bw_cnt[k] = 1;
    } else if (idx == C.bw_idx[k]) {
      C.bw_cnt[k]++;
    } else {
      bw_close(k, C.bw_cnt[k]);
      u64 gap = idx > C.bw_idx[k] + 1 ? idx - C.bw_idx[k] - 1 : 0;  // 中間沒有請求的區間
      S.bw_n[k] += gap;
      S.bw_zero[k] += gap;
      S.bw_h[k].h[0] += gap;
      C.bw_idx[k] = idx;
      C.bw_cnt[k] = 1;
    }
  }
  if ((long long)r->row == B.arr_row) {
    B.arr_run++;
  } else {
    if (B.arr_run) S.run_arr.add(B.arr_run);
    B.arr_row = r->row;
    B.arr_run = 1;
  }
  B.seq++;
  std::unordered_map<unsigned, std::pair<u64, u64> >::iterator it = B.last.find(r->row);
  if (it == B.last.end()) {
    S.first_touch++;
    B.last[r->row] = std::make_pair((u64)now, B.seq);
  } else {
    S.reuse_t.add(now >= it->second.first ? now - it->second.first : 0);
    S.reuse_d.add(B.seq - it->second.second - 1);
    it->second = std::make_pair((u64)now, B.seq);
  }
  for (int k = 0; k < NLW; k++) {
    B.look[k].q.push_back(r->row);
    while (B.look[k].q.size() >= LW[k]) look_step(B.look[k], k);
  }
}

void p1d_sched(unsigned ch, unsigned nbk, dram_req_t *r, bool active, unsigned cur_row, unsigned long long now) {
  if (!r) return;
  int st = active ? (cur_row == r->row ? D_HIT : D_CONF) : D_MISS;
  r->p1_sch = now;
  r->p1_st = st;
  p1d_seg_t &S = g_dseg;
  S.scheduled++;
  if (now >= r->p1_arr && now - r->p1_arr > S.max_wait) S.max_wait = now - r->p1_arr;  // Phase I-h
  S.st[r->rw == WRITE ? 1 : 0][st]++;
  p1d_bank_t &B = dbank(ch, nbk, r->bk);
  if ((long long)r->row == B.srv_row) {
    B.srv_run++;
  } else {
    if (B.srv_run) S.run_srv.add(B.srv_run);
    B.srv_row = r->row;
    B.srv_run = 1;
  }
}

void p1d_done(unsigned ch, dram_req_t *r, unsigned long long now) {
  if (!r) return;
  p1d_seg_t &S = g_dseg;
  S.done++;
  if (r->p1_st < 0) return;
  int st = r->p1_st;
  // Phase I-h：同一個 bank 前後兩個請求完成的間隔；只算這個請求在上一個完成前就已到達的（bank 一直有事做）
  if (ch < g_dch.size() && r->bk < g_dch[ch].bk.size()) {
    p1d_bank_t &B = g_dch[ch].bk[r->bk];
    if (B.has_done && r->p1_arr <= B.last_done && now >= B.last_done) {
      int k = st == D_HIT ? 0 : 1;
      S.gap_n[k]++;
      S.gap_sum[k] += now - B.last_done;
      S.gap_h[k].add(now - B.last_done);
    }
    B.last_done = now;
    B.has_done = true;
  }
  S.lat_n[st]++;
  S.q_sum[st] += r->p1_sch >= r->p1_arr ? r->p1_sch - r->p1_arr : 0;
  S.s_sum[st] += now >= r->p1_sch ? now - r->p1_sch : 0;
  S.tot_h[st].add(now >= r->p1_arr ? now - r->p1_arr : 0);
  if (g_dtr && g_dtr_rows < g_dtr_max && (++g_dtr_seen % g_dtr_every) == 0) {
    g_dtr_rows++;
    p1who_t w = who_of(r->data);
    // sector L2 送到 DRAM 的是 L2 另外建立的請求，身分在原始請求上
    if (!w.ok && r->data && r->data->get_original_mf()) w = who_of(r->data->get_original_mf());
    fprintf(g_dtr, "%u,%u,%u,%u,%c,%d,%d,%d,%lld,%llu,%llu,%llu,%s\n", ch, r->bk, r->row, r->col, r->rw == WRITE ? 'W' : 'R',
            r->data ? (int)r->data->get_access_type() : -1, w.ok ? (int)w.sm : -1, w.ok ? (int)w.dyn : -1,
            w.ok ? (long long)w.cta : -1LL, r->p1_arr, r->p1_sch, (u64)now, DSTN[st]);
  }
}

void p1dr_bank_cycle(unsigned sw, unsigned col, unsigned wait, unsigned idle) {
  p1d_seg_t &S = g_dseg;
  S.bk_cyc += sw + col + wait + idle;
  S.bk_sw += sw;
  S.bk_col += col;
  S.bk_wait += wait;
  S.bk_idle += idle;
}

void p1dr_sort(bool aged, bool differs) {
  p1d_seg_t &S = g_dseg;
  S.sort_n++;
  if (aged) S.sort_aged++;
  if (differs) S.sort_diff++;
}

void p1d_cycle(unsigned ch, unsigned pending, unsigned cap) {
  p1d_seg_t &S = g_dseg;
  S.q_cycles++;
  if (cap && pending >= cap) S.q_full++;
  if (pending >= S.q_h.size()) S.q_h.resize(pending + 1, 0);
  S.q_h[pending]++;
}

// Phase I-f：DRAM 排程狀態（11.10 做法二）
void p1ds_cycle(unsigned ch, unsigned nbk, bool fifo, unsigned q, unsigned busy, int disp, unsigned ready_idle,
                bool full) {
  p1d_seg_t &S = g_dseg;
  S.ds_fifo = fifo ? 1 : 0;
  S.ds_cycles++;
  if (S.ds_busy_h.size() < nbk + 1) S.ds_busy_h.resize(nbk + 1, 0);
  if (busy <= nbk) S.ds_busy_h[busy]++;
  if (ch >= S.ds_busy_sum.size()) {
    S.ds_busy_sum.resize(ch + 1, 0);
    S.ds_busy_cyc.resize(ch + 1, 0);
  }
  S.ds_busy_sum[ch] += busy;
  if (busy) S.ds_busy_cyc[ch]++;
  if (disp < 0 || disp > 1) {
    S.ds_bad++;
    disp = disp < 0 ? 0 : 1;
  }
  S.ds_disp += disp;
  if (q) S.ds_qne++;
  if (q && !disp) {
    S.ds_qne_nodisp++;
    if (ready_idle) S.ds_hol++;  // FCFS：頭的 bank 忙、但後面有要去閒 bank 的請求；FR-FCFS 不應發生
    else if (fifo) S.ds_headwait++;
  }
  S.ds_ri_sum += ready_idle;
  if (ready_idle) S.ds_ri_cyc++;
  if (ready_idle && disp) S.ds_ri_disp++;  // 派了一個之後仍有可派的 bank（每 cycle 只派 1 個的限制）
  if (full) S.ds_full++;
}

// ===================== Phase I-g：memory partition 阻塞（P1M_）=====================
// 單位：sub-partition × L2 cycle（DRAM→L2 是 memory partition × DRAM cycle）。同一個 cycle 可以同時有多種阻塞，各自加 1；
// any_l2 = 至少一種 L2 domain 阻塞的 sub-partition cycle 數。主路徑（ICNT→L2 queue 的頭）依程式檢查順序只記第一個：
// L2→DRAM queue 滿 → L2→ICNT queue 滿 → data port 忙 → L2 reservation fail。

void p1m_in_blocked(unsigned sp) {
  if (sp >= g_p1m.in.size()) g_p1m.in.resize(sp + 1, 0);
  g_p1m.in[sp] = 1;
}

void p1m_sp_cycle(unsigned sp, unsigned flags) {
  if (sp < g_p1m.in.size() && g_p1m.in[sp]) {
    flags |= P1M_IN;
    g_p1m.in[sp] = 0;
  }
  g_p1m.sp_cyc++;
  for (int k = 0; k < 6; k++)
    if (flags & (1u << k)) g_p1m.n[k]++;
  if (flags) g_p1m.any++;
}

void p1m_dram_cycle(bool return_blocked) {
  g_p1m.dram_cyc++;
  if (return_blocked) g_p1m.fromdram++;
}

void p1m_print_clear() {
  printf("P1M_STALL sp_cycles=%llu any_l2=%llu icnt_to_l2_full=%llu l2_to_icnt_full=%llu l2_to_dram_full=%llu "
         "l2_port_busy=%llu l2_rf=%llu l2_fill_port_busy=%llu dram_cycles=%llu dram_to_l2_full=%llu\n",
         g_p1m.sp_cyc, g_p1m.any, g_p1m.n[0], g_p1m.n[1], g_p1m.n[2], g_p1m.n[3], g_p1m.n[4], g_p1m.n[5],
         g_p1m.dram_cyc, g_p1m.fromdram);
  g_p1m.clear();
}
