// Copyright (c) 2009-2021, Tor M. Aamodt, Tayler Hetherington,
// Vijay Kandiah, Nikos Hardavellas, Mahmoud Khairy, Junrui Pan,
// Timothy G. Rogers
// The University of British Columbia, Northwestern University, Purdue
// University All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
// this
//    list of conditions and the following disclaimer;
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution;
// 3. Neither the names of The University of British Columbia, Northwestern
//    University nor the names of their contributors may be used to
//    endorse or promote products derived from this software without specific
//    prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "gpu-cache.h"
#include <assert.h>
#include "gpu-sim.h"
#include "hashing.h"
#include "stat-tool.h"

// ===== RF breakdown counters (instrumentation) =====
#include <map>
#include <string>
#include <vector>
#include <cstdio>
#include <cctype>
#include <cstdlib>
// XSM3：這個 cycle 哪些 SM 的 L1D 發生過 RF（shader.cc 每個 cycle 讀取後清除）
unsigned char g_xrf_flag[256];
struct rf_counter_t {
  std::map<std::string, std::vector<unsigned long long> > by_cache;
  ~rf_counter_t() {
    std::map<std::string, std::vector<unsigned long long> > agg;
    for (std::map<std::string, std::vector<unsigned long long> >::iterator it = by_cache.begin(); it != by_cache.end(); ++it) {
      std::string k = it->first;
      while (!k.empty() && isdigit((unsigned char)k[k.size() - 1])) k.erase(k.size() - 1);
      std::vector<unsigned long long> &a = agg[k];
      if (a.empty()) a.assign(NUM_CACHE_RESERVATION_FAIL_STATUS, 0);
      for (size_t i = 0; i < it->second.size(); i++) a[i] += it->second[i];
    }
    for (std::map<std::string, std::vector<unsigned long long> >::iterator it = agg.begin(); it != agg.end(); ++it) {
      printf("RF_BREAKDOWN %s LINE_ALLOC_FAIL=%llu MISS_QUEUE_FULL=%llu MSHR_ENTRY_FAIL=%llu MSHR_MERGE_FAIL=%llu MSHR_RW_PENDING=%llu\n",
             it->first.c_str(), it->second[LINE_ALLOC_FAIL], it->second[MISS_QUEUE_FULL],
             it->second[MSHR_ENRTY_FAIL], it->second[MSHR_MERGE_ENRTY_FAIL], it->second[MSHR_RW_PENDING]);
    }
    fflush(stdout);
  }
};
static rf_counter_t g_rf_counter;
// ===== 計畫 2 M5 計數（只有 -gpgpu_l1d_m5 > 0 時才會累加、才會印）=====
struct m5_counter_t {
  unsigned mode;
  unsigned long long fresh[5], addon[5], sectors, addon_ready_rf, addon_full_rf;
  m5_counter_t() : mode(0), sectors(0), addon_ready_rf(0), addon_full_rf(0) {
    for (int i = 0; i < 5; i++) fresh[i] = addon[i] = 0;
  }
  ~m5_counter_t() {
    if (!mode) return;
    printf("M5_STATS mode=%u fresh=%llu,%llu,%llu,%llu addon=%llu,%llu,%llu,%llu sectors=%llu addon_ready_rf=%llu addon_full_rf=%llu\n",
           mode, fresh[1], fresh[2], fresh[3], fresh[4], addon[1], addon[2], addon[3], addon[4], sectors,
           addon_ready_rf, addon_full_rf);
    fflush(stdout);
  }
};
static m5_counter_t g_m5;
static inline int rf_count(const std::string &name, int reason) {
  std::vector<unsigned long long> &v = g_rf_counter.by_cache[name];
  if (v.empty()) v.assign(NUM_CACHE_RESERVATION_FAIL_STATUS, 0);
  v[reason]++;
  if (name.size() > 4 && name.compare(0, 4, "L1D_") == 0) {
    int id = atoi(name.c_str() + 4);
    if (id >= 0 && id < 256) g_xrf_flag[id] = 1;
  }
  return 0;
}
// ===== end instrumentation =====

// ===== MSHR usage / lifetime counters (instrumentation, L1D only) =====
#include <cstring>
struct mshr_acc_t {
  unsigned entries, max_merge;
  unsigned long long samples, sum_used, max_used, full, nonzero, sum_used_nz;
  unsigned long long occ_hist[6];
  unsigned long long n_new, n_merge, n_entries, sum_life, max_life;
  unsigned long long life_hist[6];
  unsigned long long sum_peak, at_max;
  unsigned long long peak_hist[7];
  mshr_acc_t() { memset(this, 0, sizeof(*this)); }
};
struct mshr_rec_t { unsigned long long t0; unsigned peak; };
typedef std::map<unsigned long long, mshr_rec_t> mshr_rec_map_t;
struct mshr_stat_t {
  std::map<std::string, mshr_acc_t> acc;
  std::map<std::string, mshr_rec_map_t> rec;
  ~mshr_stat_t() {
    std::map<std::string, mshr_acc_t> agg;
    for (std::map<std::string, mshr_acc_t>::iterator it = acc.begin(); it != acc.end(); ++it) {
      std::string k = it->first;
      while (!k.empty() && isdigit((unsigned char)k[k.size() - 1])) k.erase(k.size() - 1);
      mshr_acc_t &g = agg[k];
      const mshr_acc_t &a = it->second;
      g.entries = a.entries; g.max_merge = a.max_merge;
      g.samples += a.samples; g.sum_used += a.sum_used;
      if (a.max_used > g.max_used) g.max_used = a.max_used;
      g.full += a.full; g.nonzero += a.nonzero; g.sum_used_nz += a.sum_used_nz;
      for (int i = 0; i < 6; i++) { g.occ_hist[i] += a.occ_hist[i]; g.life_hist[i] += a.life_hist[i]; }
      for (int i = 0; i < 7; i++) g.peak_hist[i] += a.peak_hist[i];
      g.n_new += a.n_new; g.n_merge += a.n_merge; g.n_entries += a.n_entries;
      g.sum_life += a.sum_life;
      if (a.max_life > g.max_life) g.max_life = a.max_life;
      g.sum_peak += a.sum_peak; g.at_max += a.at_max;
    }
    for (std::map<std::string, mshr_acc_t>::iterator it = agg.begin(); it != agg.end(); ++it) {
      const mshr_acc_t &g = it->second;
      double avg_used = g.samples ? (double)g.sum_used / g.samples : 0.0;
      double avg_nz = g.nonzero ? (double)g.sum_used_nz / g.nonzero : 0.0;
      double avg_life = g.n_entries ? (double)g.sum_life / g.n_entries : 0.0;
      double avg_peak = g.n_entries ? (double)g.sum_peak / g.n_entries : 0.0;
      printf("MSHR_OCC %s capacity=%u samples=%llu avg_used=%.3f max_used=%llu full_cycles=%llu nonzero_cycles=%llu avg_used_nonzero=%.3f occ0=%llu occ_le25=%llu occ_le50=%llu occ_le75=%llu occ_lt100=%llu occ_full=%llu\n",
             it->first.c_str(), g.entries, g.samples, avg_used, g.max_used, g.full, g.nonzero, avg_nz,
             g.occ_hist[0], g.occ_hist[1], g.occ_hist[2], g.occ_hist[3], g.occ_hist[4], g.occ_hist[5]);
      printf("MSHR_LIFE %s entries=%llu avg_life=%.1f max_life=%llu life_lt100=%llu life_lt200=%llu life_lt400=%llu life_lt800=%llu life_lt1600=%llu life_ge1600=%llu\n",
             it->first.c_str(), g.n_entries, avg_life, g.max_life,
             g.life_hist[0], g.life_hist[1], g.life_hist[2], g.life_hist[3], g.life_hist[4], g.life_hist[5]);
      printf("MSHR_MERGE %s new_alloc=%llu merges=%llu avg_peak=%.3f at_max=%llu max_merge=%u peak1=%llu peak2=%llu peak3_4=%llu peak5_8=%llu peak9_16=%llu peak17_32=%llu peak_gt32=%llu\n",
             it->first.c_str(), g.n_new, g.n_merge, avg_peak, g.at_max, g.max_merge,
             g.peak_hist[0], g.peak_hist[1], g.peak_hist[2], g.peak_hist[3], g.peak_hist[4], g.peak_hist[5], g.peak_hist[6]);
    }
    fflush(stdout);
  }
};
static mshr_stat_t g_mshr_stat;
// ===== begin XSM: cross-SM request statistics (L1D only) =====
#include <unordered_map>
#include <cstring>
#include <cstdio>
struct xsm_line_t {
  unsigned tl[16];
  unsigned req, rf_mshr, rf_other;
  unsigned short mask;
  // XSM2: 依共用程度分析 MSHR RF 的成因
  unsigned short inflight;            // 目前哪些 SM 的 L1D MSHR 正在等這條 line
  unsigned rf_ent, rf_mrg;            // MSHR entry 不足 / slot 不足（分開計）
  unsigned n_fill;                    // 已回填的 entry 數
  unsigned long long sum_life, sum_peak;   // entry 占用時間與最大合併數的總和
  unsigned long long sum_conc_alloc;  // 配置 entry 時，其他 SM 同時在等的數量總和
  unsigned long long sum_conc_rf;     // 發生 MSHR RF 時，其他 SM 同時在等的數量總和
  // XSM3
  unsigned short evmask;              // 哪些 SM 的 L1D 把這條 line 逐出後還沒再請求
  unsigned n_occ90;                   // 配置 entry 時（加入前）MSHR 占用 >= 90% 的次數
  unsigned long long sum_occ;         // 配置 entry 時（加入前）MSHR 占用數的總和
  unsigned n_lat[3];                  // 延遲拆解筆數：0 L2 命中、1 併入 L2 未完成的 miss、2 自己送到 DRAM
  unsigned long long sum_seg[6];      // 各段時間總和：l1q、up、l2、dram、l2fill、ret
  unsigned long long sum_l2rf;        // 在 L2 被擋下的次數總和
  xsm_line_t() { memset(this, 0, sizeof(*this)); }
};
struct xsm_stat_t {
  std::unordered_map<unsigned long long, xsm_line_t> lines;
  unsigned long long n_req, n_first, n_cross, n_self, c100, c500, c2000, c10000, cgt;
  // XSM3：逐出與重抓
  unsigned long long n_evict, n_after_evict, n_after_evict_self, sum_reuse_evict, n_repeat_noevict;
  // XSM3：延遲拆解（依 L2 結果分 3 類 + 無法分類）
  unsigned long long lat_n[3], lat_sum[3][6], lat_l2rf[3], lat_bad;
  xsm_stat_t() : n_req(0), n_first(0), n_cross(0), n_self(0), c100(0), c500(0), c2000(0), c10000(0), cgt(0) {
    n_evict = n_after_evict = n_after_evict_self = sum_reuse_evict = n_repeat_noevict = lat_bad = 0;
    memset(lat_n, 0, sizeof(lat_n)); memset(lat_sum, 0, sizeof(lat_sum)); memset(lat_l2rf, 0, sizeof(lat_l2rf));
  }
  ~xsm_stat_t() {
    if (n_req == 0) return;
    unsigned long long dl[6] = {0,0,0,0,0,0}, dq[6] = {0,0,0,0,0,0}, dm[6] = {0,0,0,0,0,0}, dof[6] = {0,0,0,0,0,0};
    unsigned long long none_m = 0, none_o = 0;
    unsigned long long de[6] = {0,0,0,0,0,0}, dg[6] = {0,0,0,0,0,0}, dn[6] = {0,0,0,0,0,0}, dli[6] = {0,0,0,0,0,0},
                       dpk[6] = {0,0,0,0,0,0}, dca[6] = {0,0,0,0,0,0}, dcr[6] = {0,0,0,0,0,0};
    unsigned long long d3occ[6] = {0,0,0,0,0,0}, d3o90[6] = {0,0,0,0,0,0}, d3n[3][6], d3seg[6][6], d3rf[6] = {0,0,0,0,0,0};
    memset(d3n, 0, sizeof(d3n)); memset(d3seg, 0, sizeof(d3seg));
    std::unordered_map<unsigned long long, xsm_line_t>::iterator it;
    for (it = lines.begin(); it != lines.end(); ++it) {
      const xsm_line_t &li = it->second;
      int d = __builtin_popcount((unsigned)li.mask);
      if (d == 0) { none_m += li.rf_mshr; none_o += li.rf_other; continue; }
      int b = d == 1 ? 0 : d == 2 ? 1 : d <= 4 ? 2 : d <= 8 ? 3 : d <= 14 ? 4 : 5;
      dl[b]++; dq[b] += li.req; dm[b] += li.rf_mshr; dof[b] += li.rf_other;
      de[b] += li.rf_ent; dg[b] += li.rf_mrg; dn[b] += li.n_fill; dli[b] += li.sum_life;
      dpk[b] += li.sum_peak; dca[b] += li.sum_conc_alloc; dcr[b] += li.sum_conc_rf;
      d3occ[b] += li.sum_occ; d3o90[b] += li.n_occ90; d3rf[b] += li.sum_l2rf;
      for (int k = 0; k < 3; k++) d3n[k][b] += li.n_lat[k];
      for (int k = 0; k < 6; k++) d3seg[k][b] += li.sum_seg[k];
    }
    printf("XSM_REQ L1D n_req=%llu n_first=%llu n_cross=%llu n_self_only=%llu cross_le100=%llu cross_101_500=%llu cross_501_2000=%llu cross_2001_10000=%llu cross_gt10000=%llu lines=%llu\n", n_req, n_first, n_cross, n_self, c100, c500, c2000, c10000, cgt, (unsigned long long)lines.size());
    printf("XSM_DEG_LINES L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", dl[0], dl[1], dl[2], dl[3], dl[4], dl[5]);
    printf("XSM_DEG_REQ L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", dq[0], dq[1], dq[2], dq[3], dq[4], dq[5]);
    printf("XSM_DEG_RFM L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu none=%llu\n", dm[0], dm[1], dm[2], dm[3], dm[4], dm[5], none_m);
    printf("XSM_DEG_RFO L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu none=%llu\n", dof[0], dof[1], dof[2], dof[3], dof[4], dof[5], none_o);
    // XSM2 輸出：計數為整數；平均值 = 總和 / 次數
    printf("XSM2_RFE L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", de[0], de[1], de[2], de[3], de[4], de[5]);
    printf("XSM2_RFG L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", dg[0], dg[1], dg[2], dg[3], dg[4], dg[5]);
    printf("XSM2_FILL L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", dn[0], dn[1], dn[2], dn[3], dn[4], dn[5]);
#define XSM2_AVG(a, n, i) ((n)[i] ? (double)(a)[i] / (n)[i] : 0.0)
    printf("XSM2_LIFE L1D d1=%.1f d2=%.1f d3_4=%.1f d5_8=%.1f d9_14=%.1f d15=%.1f\n",
           XSM2_AVG(dli, dn, 0), XSM2_AVG(dli, dn, 1), XSM2_AVG(dli, dn, 2), XSM2_AVG(dli, dn, 3), XSM2_AVG(dli, dn, 4), XSM2_AVG(dli, dn, 5));
    printf("XSM2_PEAK L1D d1=%.3f d2=%.3f d3_4=%.3f d5_8=%.3f d9_14=%.3f d15=%.3f\n",
           XSM2_AVG(dpk, dn, 0), XSM2_AVG(dpk, dn, 1), XSM2_AVG(dpk, dn, 2), XSM2_AVG(dpk, dn, 3), XSM2_AVG(dpk, dn, 4), XSM2_AVG(dpk, dn, 5));
    printf("XSM2_CONC_ALLOC L1D d1=%.3f d2=%.3f d3_4=%.3f d5_8=%.3f d9_14=%.3f d15=%.3f\n",
           XSM2_AVG(dca, dq, 0), XSM2_AVG(dca, dq, 1), XSM2_AVG(dca, dq, 2), XSM2_AVG(dca, dq, 3), XSM2_AVG(dca, dq, 4), XSM2_AVG(dca, dq, 5));
    printf("XSM2_CONC_RF L1D d1=%.3f d2=%.3f d3_4=%.3f d5_8=%.3f d9_14=%.3f d15=%.3f\n",
           XSM2_AVG(dcr, dm, 0), XSM2_AVG(dcr, dm, 1), XSM2_AVG(dcr, dm, 2), XSM2_AVG(dcr, dm, 3), XSM2_AVG(dcr, dm, 4), XSM2_AVG(dcr, dm, 5));
    // XSM3 輸出
    {
      unsigned long long dlat[6];
      for (int b = 0; b < 6; b++) dlat[b] = d3n[0][b] + d3n[1][b] + d3n[2][b];
#define X3AVG(a, n, i) ((n)[i] ? (double)(a)[i] / (n)[i] : 0.0)
#define X3LINE(tag, a, n) printf(tag " L1D d1=%.2f d2=%.2f d3_4=%.2f d5_8=%.2f d9_14=%.2f d15=%.2f\n", \
        X3AVG(a, n, 0), X3AVG(a, n, 1), X3AVG(a, n, 2), X3AVG(a, n, 3), X3AVG(a, n, 4), X3AVG(a, n, 5))
      X3LINE("XSM3_OCC_ALLOC", d3occ, dq);
      X3LINE("XSM3_OCC90_FRAC", d3o90, dq);
      printf("XSM3_L2HIT L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", d3n[0][0], d3n[0][1], d3n[0][2], d3n[0][3], d3n[0][4], d3n[0][5]);
      printf("XSM3_L2PEND L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", d3n[1][0], d3n[1][1], d3n[1][2], d3n[1][3], d3n[1][4], d3n[1][5]);
      printf("XSM3_L2DRAM L1D d1=%llu d2=%llu d3_4=%llu d5_8=%llu d9_14=%llu d15=%llu\n", d3n[2][0], d3n[2][1], d3n[2][2], d3n[2][3], d3n[2][4], d3n[2][5]);
      X3LINE("XSM3_SEG_L1Q", d3seg[0], dlat);
      X3LINE("XSM3_SEG_UP", d3seg[1], dlat);
      X3LINE("XSM3_SEG_L2", d3seg[2], dlat);
      X3LINE("XSM3_SEG_DRAM", d3seg[3], d3n[2]);
      X3LINE("XSM3_SEG_L2FILL", d3seg[4], d3n[2]);
      X3LINE("XSM3_SEG_RET", d3seg[5], dlat);
      X3LINE("XSM3_L2RF", d3rf, dlat);
#undef X3LINE
#undef X3AVG
      static const char *cls[3] = {"l2hit", "l2pend", "dram"};
      unsigned long long tn = 0, ts[6] = {0,0,0,0,0,0}, tr = 0;
      for (int k = 0; k < 3; k++) {
        unsigned long long n = lat_n[k];
        double t = 0;
        for (int j = 0; j < 6; j++) { t += lat_sum[k][j]; ts[j] += lat_sum[k][j]; }
        tn += n; tr += lat_l2rf[k];
#define X3A(v) (n ? (double)(v) / n : 0.0)
        printf("LAT_SEG L1D class=%s n=%llu l1q=%.1f up=%.1f l2=%.1f dram=%.1f l2fill=%.1f ret=%.1f total=%.1f l2rf=%.3f\n", cls[k], n,
               X3A(lat_sum[k][0]), X3A(lat_sum[k][1]), X3A(lat_sum[k][2]), X3A(lat_sum[k][3]), X3A(lat_sum[k][4]), X3A(lat_sum[k][5]),
               X3A(t), X3A(lat_l2rf[k]));
#undef X3A
      }
      double tt = 0;
      for (int j = 0; j < 6; j++) tt += ts[j];
#define X3A(v) (tn ? (double)(v) / tn : 0.0)
      printf("LAT_SEG L1D class=all n=%llu l1q=%.1f up=%.1f l2=%.1f dram=%.1f l2fill=%.1f ret=%.1f total=%.1f l2rf=%.3f bad=%llu\n", tn,
             X3A(ts[0]), X3A(ts[1]), X3A(ts[2]), X3A(ts[3]), X3A(ts[4]), X3A(ts[5]), X3A(tt), X3A(tr), lat_bad);
#undef X3A
      printf("XSM3_REUSE L1D evictions=%llu req_after_evict=%llu after_evict_self_only=%llu avg_reuse_after_evict=%.1f repeat_without_evict=%llu\n",
             n_evict, n_after_evict, n_after_evict_self, n_after_evict ? (double)sum_reuse_evict / n_after_evict : 0.0, n_repeat_noevict);
    }
#undef XSM2_AVG
  }
};
static xsm_stat_t g_xsm;
static inline bool xsm_is_l1d(const std::string &n) { return n.size() >= 3 && n.compare(0, 3, "L1D") == 0; }
static inline int xsm_sm_id(const std::string &n) {
  int v = 0, mul = 1;
  for (int i = (int)n.size() - 1; i >= 0 && n[i] >= '0' && n[i] <= '9'; --i) { v += (n[i] - '0') * mul; mul *= 10; }
  return v > 15 ? 15 : v;
}
static inline int xsm_note_req(const std::string &name, unsigned long long addr, unsigned t, unsigned used_before, unsigned cap) {
  if (!xsm_is_l1d(name)) return 0;
  int sm = xsm_sm_id(name);
  xsm_line_t &li = g_xsm.lines[addr];
  g_xsm.n_req++;
  unsigned others = li.mask & ~(1u << sm);
  // XSM3：配置時的 MSHR 占用；這個 SM 之前要過這條 line 時，分成「被逐出後重抓」與「沒有逐出紀錄」
  li.sum_occ += used_before;
  if (cap && used_before * 10 >= cap * 9) li.n_occ90++;
  if (li.evmask & (1u << sm)) {
    g_xsm.n_after_evict++;
    if (!others) g_xsm.n_after_evict_self++;
    g_xsm.sum_reuse_evict += (unsigned)(t - li.tl[sm]);
    li.evmask &= (unsigned short)~(1u << sm);
  } else if (li.mask & (1u << sm)) g_xsm.n_repeat_noevict++;
  if (li.mask == 0) g_xsm.n_first++;
  else if (others) {
    g_xsm.n_cross++;
    unsigned best = 0xffffffffu;
    for (int o = 0; o < 16; o++) if (others & (1u << o)) { unsigned dt = t - li.tl[o]; if (dt < best) best = dt; }
    if (best <= 100) g_xsm.c100++; else if (best <= 500) g_xsm.c500++; else if (best <= 2000) g_xsm.c2000++; else if (best <= 10000) g_xsm.c10000++; else g_xsm.cgt++;
  } else g_xsm.n_self++;
  li.sum_conc_alloc += __builtin_popcount((unsigned)(li.inflight & ~(1u << sm)));
  li.inflight |= (unsigned short)(1u << sm);
  li.mask |= (unsigned short)(1u << sm);
  li.tl[sm] = t;
  li.req++;
  return 0;
}
static inline int xsm_note_rf(const std::string &name, unsigned long long addr, int reason) {
  if (!xsm_is_l1d(name)) return 0;
  xsm_line_t &li = g_xsm.lines[addr & ~127ULL];
  if (reason == MSHR_ENRTY_FAIL || reason == MSHR_MERGE_ENRTY_FAIL) {
    li.rf_mshr++;
    if (reason == MSHR_ENRTY_FAIL) li.rf_ent++; else li.rf_mrg++;
    int sm = xsm_sm_id(name);
    li.sum_conc_rf += __builtin_popcount((unsigned)(li.inflight & ~(1u << sm)));
  } else li.rf_other++;
  return 0;
}
// entry 回填（MSHR 釋放）時呼叫：記錄占用時間、最大合併數，並清掉 in-flight 標記
static inline void xsm_note_fill(const std::string &name, unsigned long long addr, unsigned long long life, unsigned peak) {
  if (!xsm_is_l1d(name)) return;
  std::unordered_map<unsigned long long, xsm_line_t>::iterator it = g_xsm.lines.find(addr);
  if (it == g_xsm.lines.end()) return;
  xsm_line_t &li = it->second;
  li.inflight &= (unsigned short)~(1u << xsm_sm_id(name));
  li.n_fill++; li.sum_life += life; li.sum_peak += peak;
}
// XSM3：L1D 配置新 line 時逐出了一條有效的 line
static inline void xsm_note_evict(const std::string &name, unsigned long long victim) {
  if (!xsm_is_l1d(name)) return;
  g_xsm.n_evict++;
  std::unordered_map<unsigned long long, xsm_line_t>::iterator it = g_xsm.lines.find(victim);
  if (it != g_xsm.lines.end()) it->second.evmask |= (unsigned short)(1u << xsm_sm_id(name));
}
// XSM4：每次 L1D 讀取（成功的那一次，RF 重試不重複計）分成本地命中、併入自己的 MSHR、新 miss。
// 新 miss 時，若把相鄰 2／4／8 個 SM（依 SM 編號）綁成一組，同組其他 SM 的 L1D 當下是否已有這條
// line（HIT，有效）、或正在等它回來（HIT_RESERVED，在途）。只查不改。
static tag_array *g_x4_tag[16];
struct x4_stat_t {
  unsigned long long n, c[4][3];  // [組大小 2/4/8/全部][0 有效、1 等待中、2 都沒有]
  unsigned long long hit_cnt[4];  // 「有效」時，同組中有幾個 SM 有這條 line 的總和
  unsigned long long reads, local_hit;  // 成功的 L1D 讀取次數、其中本地命中
  x4_stat_t() { memset(this, 0, sizeof(*this)); }
  ~x4_stat_t() {
    if (!reads) return;
    unsigned long long pend = reads - local_hit >= n ? reads - local_hit - n : 0;
    printf("XSM4_LOCAL L1D reads=%llu local_hit=%llu local_pending=%llu new_miss=%llu local_hit_pct=%.2f local_pending_pct=%.2f new_miss_pct=%.2f\n",
           reads, local_hit, pend, n, 100.0 * local_hit / reads, 100.0 * pend / reads, 100.0 * n / reads);
    static const char *gn[4] = {"2", "4", "8", "all"};
    for (int k = 0; k < 4; k++)
      printf("XSM4_GROUP L1D group=%s new_miss=%llu neighbor_valid=%llu neighbor_pending=%llu none=%llu valid_pct_of_miss=%.2f pending_pct_of_miss=%.2f valid_pct_of_reads=%.2f pending_pct_of_reads=%.2f avg_holders=%.3f\n",
             gn[k], n, c[k][0], c[k][1], c[k][2],
             n ? 100.0 * c[k][0] / n : 0.0, n ? 100.0 * c[k][1] / n : 0.0,
             100.0 * c[k][0] / reads, 100.0 * c[k][1] / reads,
             c[k][0] ? (double)hit_cnt[k] / c[k][0] : 0.0);
  }
};
static x4_stat_t g_x4;
// 每次 L1D 讀取的最終結果（RF 不計，等重試成功時才計）
static inline void x4_note_read(const std::string &name, bool wr, enum cache_request_status probe, enum cache_request_status acc) {
  if (wr || acc == RESERVATION_FAIL || !xsm_is_l1d(name)) return;
  g_x4.reads++;
  if (probe == HIT) g_x4.local_hit++;
}
static inline void x4_note_miss(const std::string &name, tag_array *self, new_addr_type blk, mem_fetch *mf) {
  if (mf->is_write() || !xsm_is_l1d(name)) return;
  int sm = xsm_sm_id(name);
  g_x4_tag[sm] = self;
  int st[16];  // 0 有效、1 等待中、2 沒有
  for (int o = 0; o < 16; o++) {
    st[o] = 2;
    if (o == sm || !g_x4_tag[o]) continue;
    unsigned idx;
    enum cache_request_status s = g_x4_tag[o]->probe(blk, idx, mf, false, true);
    if (s == HIT) st[o] = 0; else if (s == HIT_RESERVED) st[o] = 1;
  }
  static const int G[4] = {2, 4, 8, 16};
  g_x4.n++;
  for (int k = 0; k < 4; k++) {
    int best = 2; unsigned holders = 0;
    for (int o = 0; o < 16; o++) {
      if (o / G[k] != sm / G[k]) continue;
      if (st[o] == 0) holders++;
      if (st[o] < best) best = st[o];
    }
    g_x4.c[k][best]++;
    if (best == 0) g_x4.hit_cnt[k] += holders;
  }
}
// ===== end XSM =====

// ===== begin CCX：CC × Cross-core 觀察統計（只讀，不改模擬行為；ccx/CC_CrossCore_統計規格.md）=====
// 請求 = L1D 新配置 MSHR entry 的 global read（不含 atomic）。G = 4、8 各自分組（gid = sid / G）。
// 每組兩套影子結構：R（merge table G=4:40、G=8:80，CC 24）與 U（都無限），狀態分開。
// 環境變數 CCX_OFF 有設定時整段不做（驗證「開、關統計 cycles 逐位相同」用）。
#include <deque>
#include <list>
#include <unordered_set>
namespace {
const int CCX_NSM = 16;
const int CCX_NG = 2;                 // G 的種類：0 → 4，1 → 8
const int CCX_GSZ[CCX_NG] = {4, 8};
const int CCX_MAXGRP = 4;             // 16 / 4
const int CCX_NBIN = 11;              // LE50..LE50000、INF、FIRST
const int CCX_NGAP = 4;               // ANY、OTHER_DURING、OTHER_AFTER、FILL
typedef unsigned long long ccx_addr_t;
struct ccx_cc_t {                     // fully-associative、LRU；cap = 0 表示無限
  size_t cap;
  std::list<ccx_addr_t> lru;          // 前面是最近用過
  std::unordered_map<ccx_addr_t, std::list<ccx_addr_t>::iterator> pos;
  bool has(ccx_addr_t a) const { return pos.count(a) != 0; }
  void touch(ccx_addr_t a) { lru.splice(lru.begin(), lru, pos[a]); }
  void insert(ccx_addr_t a) {
    if (has(a)) { touch(a); return; }
    lru.push_front(a); pos[a] = lru.begin();
    if (cap && lru.size() > cap) { pos.erase(lru.back()); lru.pop_back(); }
  }
  bool remove(ccx_addr_t a) {
    std::unordered_map<ccx_addr_t, std::list<ccx_addr_t>::iterator>::iterator it = pos.find(a);
    if (it == pos.end()) return false;
    lru.erase(it->second); pos.erase(it); return true;
  }
  void clear() { lru.clear(); pos.clear(); }
};
struct ccx_mte_t { int leader; unsigned short sms; };
struct ccx_grp_t {
  size_t mt_cap;                      // 0 = 無限
  std::unordered_map<ccx_addr_t, ccx_mte_t> mt;
  ccx_cc_t cc;
};
struct ccx_hist_t {
  bool has_last, has_other, has_fill;
  int last_sid, other_sid;
  unsigned long long last_t, other_t, fill_t;
  ccx_hist_t() : has_last(false), has_other(false), has_fill(false), last_sid(-1), other_sid(-1), last_t(0), other_t(0), fill_t(0) {}
};
struct ccx_stat_t {
  bool off;
  ccx_grp_t grp[CCX_NG][2][CCX_MAXGRP];                  // [G][CFG 0=R 1=U][組]
  std::unordered_map<ccx_addr_t, ccx_hist_t> hist[CCX_NG][CCX_MAXGRP];
  unsigned long long total[CCX_NG][2], cls[CCX_NG][2][6], mt_full[CCX_NG][2], cc_winv[CCX_NG][2], bad[CCX_NG][2];
  unsigned long long gap[CCX_NG][CCX_NGAP][CCX_NBIN];
  unsigned long long local_r, atomic, write, flushes;
  int max_sid;
  ccx_stat_t() {
    off = getenv("CCX_OFF") != NULL;
    memset(total, 0, sizeof(total)); memset(cls, 0, sizeof(cls)); memset(mt_full, 0, sizeof(mt_full));
    memset(cc_winv, 0, sizeof(cc_winv)); memset(bad, 0, sizeof(bad)); memset(gap, 0, sizeof(gap));
    local_r = atomic = write = flushes = 0; max_sid = -1;
    for (int gi = 0; gi < CCX_NG; gi++)
      for (int g = 0; g < CCX_MAXGRP; g++) {
        grp[gi][0][g].mt_cap = CCX_GSZ[gi] == 4 ? 40 : 80; grp[gi][0][g].cc.cap = 24;
        grp[gi][1][g].mt_cap = 0;                          grp[gi][1][g].cc.cap = 0;
      }
  }
};
ccx_stat_t g_ccx;
inline int ccx_bin(unsigned long long d) {
  static const unsigned long long ub[9] = {50, 100, 200, 500, 1000, 2000, 5000, 10000, 50000};
  for (int i = 0; i < 9; i++) if (d <= ub[i]) return i;
  return 9;
}
inline int ccx_sid(const std::string &name) {
  int s = xsm_sm_id(name);
  if (s > g_ccx.max_sid) g_ccx.max_sid = s;
  return s;
}
}  // namespace

// L1D 接受一筆存取（RF 不算）：計 atomic、write；global write 時把同組 CC 裡的這條 line 移除
static inline void ccx_on_access(const std::string &name, mem_fetch *mf, bool wr, enum cache_request_status acc) {
  if (g_ccx.off || acc == RESERVATION_FAIL || !xsm_is_l1d(name)) return;
  if (mf->isatomic()) { g_ccx.atomic++; return; }
  if (!wr) return;
  g_ccx.write++;
  if (mf->get_access_type() != GLOBAL_ACC_W) return;
  int sid = ccx_sid(name);
  ccx_addr_t L = mf->get_addr() & ~127ULL;
  for (int gi = 0; gi < CCX_NG; gi++)
    for (int cfg = 0; cfg < 2; cfg++)
      if (g_ccx.grp[gi][cfg][sid / CCX_GSZ[gi]].cc.remove(L)) g_ccx.cc_winv[gi][cfg]++;
}

// 新配置 MSHR entry 時（在 x4_note_miss 之後呼叫，鄰居的 tag_array 指標已由 XSM4 記下）
static inline void ccx_on_miss(const std::string &name, new_addr_type blk, mem_fetch *mf, unsigned long long now) {
  if (g_ccx.off || mf->is_write() || !xsm_is_l1d(name)) return;
  if (mf->isatomic()) return;                       // atomic 在 ccx_on_access 計
  if (mf->get_access_type() == LOCAL_ACC_R) { g_ccx.local_r++; return; }
  if (mf->get_access_type() != GLOBAL_ACC_R) return;
  int sid = ccx_sid(name);
  ccx_addr_t L = (ccx_addr_t)blk & ~127ULL;
  // 同組其他 SM 的 L1D 是否有這條 line（VALID／MODIFIED；只讀，不更新 LRU）
  bool nb[CCX_NSM];
  for (int o = 0; o < CCX_NSM; o++) {
    nb[o] = false;
    if (o == sid || !g_x4_tag[o]) continue;
    unsigned idx;
    nb[o] = g_x4_tag[o]->probe(blk, idx, mf, false, true) == HIT;
  }
  for (int gi = 0; gi < CCX_NG; gi++) {
    int G = CCX_GSZ[gi], g = sid / G;
    bool N = false;
    for (int o = g * G; o < (g + 1) * G && o < CCX_NSM; o++) if (nb[o]) N = true;
    bool I_U = false;
    for (int cfg = 0; cfg < 2; cfg++) {
      ccx_grp_t &st = g_ccx.grp[gi][cfg][g];
      bool C = st.cc.has(L), I = st.mt.count(L) != 0;
      if (I && C) g_ccx.bad[gi][cfg]++;
      int k = I ? (N ? 4 : 1) : C ? (N ? 5 : 2) : (N ? 3 : 0);
      g_ccx.cls[gi][cfg][k]++;
      g_ccx.total[gi][cfg]++;
      if (cfg == 1) I_U = I;
    }
    // 時間差：先算，再更新
    ccx_hist_t &h = g_ccx.hist[gi][g][L];
    g_ccx.gap[gi][0][h.has_last ? ccx_bin(now - h.last_t) : 10]++;
    bool ho = false; unsigned long long ot = 0;
    if (h.has_last && h.last_sid != sid) { ho = true; ot = h.last_t; }
    else if (h.has_other) { ho = true; ot = h.other_t; }
    g_ccx.gap[gi][I_U ? 1 : 2][ho ? ccx_bin(now - ot) : 10]++;
    if (!I_U && h.has_fill) g_ccx.gap[gi][3][ccx_bin(now - h.fill_t)]++;
    if (!h.has_last || h.last_sid != sid) {
      h.has_other = h.has_last; h.other_sid = h.last_sid; h.other_t = h.last_t;
      h.last_sid = sid;
    }
    h.has_last = true; h.last_t = now;
    // 更新影子結構
    for (int cfg = 0; cfg < 2; cfg++) {
      ccx_grp_t &st = g_ccx.grp[gi][cfg][g];
      std::unordered_map<ccx_addr_t, ccx_mte_t>::iterator e;
      if (st.cc.has(L)) st.cc.touch(L);
      else if ((e = st.mt.find(L)) != st.mt.end()) e->second.sms |= (unsigned short)(1u << sid);
      else if (!st.mt_cap || st.mt.size() < st.mt_cap) { ccx_mte_t x; x.leader = sid; x.sms = (unsigned short)(1u << sid); st.mt[L] = x; }
      else g_ccx.mt_full[gi][cfg]++;
    }
  }
}

// 整條 line 填回 L1D（MSHR entry 標成 ready）時
static inline void ccx_on_fill(const std::string &name, new_addr_type blk, unsigned long long now) {
  if (g_ccx.off || !xsm_is_l1d(name)) return;
  int sid = ccx_sid(name);
  ccx_addr_t L = (ccx_addr_t)blk & ~127ULL;
  for (int gi = 0; gi < CCX_NG; gi++) {
    int g = sid / CCX_GSZ[gi];
    ccx_hist_t &h = g_ccx.hist[gi][g][L];
    h.has_fill = true; h.fill_t = now;
    for (int cfg = 0; cfg < 2; cfg++) {
      ccx_grp_t &st = g_ccx.grp[gi][cfg][g];
      std::unordered_map<ccx_addr_t, ccx_mte_t>::iterator e = st.mt.find(L);
      if (e != st.mt.end() && e->second.leader == sid) {
        if (__builtin_popcount((unsigned)e->second.sms) >= 2) st.cc.insert(L);
        st.mt.erase(e);
      }
    }
  }
}

// 每次印統計時（kernel 結束、L1D 已清空）：印累計值，再清空所有影子結構
void ccx_print_and_flush() {
  if (g_ccx.off || g_ccx.max_sid < 0) return;
  static const char *cn[2] = {"R", "U"};
  static const char *tn[CCX_NGAP] = {"ANY", "OTHER_DURING", "OTHER_AFTER", "FILL"};
  printf("CCX_META SMS=%d FLUSHES=%llu\n", g_ccx.max_sid + 1, g_ccx.flushes + 1);
  for (int gi = 0; gi < CCX_NG; gi++)
    for (int cfg = 0; cfg < 2; cfg++) {
      unsigned long long *c = g_ccx.cls[gi][cfg];
      printf("CCX_CLS G=%d CFG=%s TOTAL=%llu NONE=%llu I=%llu C=%llu N=%llu IN=%llu CN=%llu MT_FULL=%llu CC_WINV=%llu BAD_IC=%llu\n",
             CCX_GSZ[gi], cn[cfg], g_ccx.total[gi][cfg], c[0], c[1], c[2], c[3], c[4], c[5],
             g_ccx.mt_full[gi][cfg], g_ccx.cc_winv[gi][cfg], g_ccx.bad[gi][cfg]);
    }
  for (int gi = 0; gi < CCX_NG; gi++)
    for (int t = 0; t < CCX_NGAP; t++) {
      unsigned long long *b = g_ccx.gap[gi][t];
      printf("CCX_GAP G=%d TYPE=%s LE50=%llu LE100=%llu LE200=%llu LE500=%llu LE1000=%llu LE2000=%llu LE5000=%llu LE10000=%llu LE50000=%llu INF=%llu FIRST=%llu\n",
             CCX_GSZ[gi], tn[t], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10]);
    }
  printf("CCX_EXCL LOCAL_R=%llu ATOMIC=%llu WRITE=%llu\n", g_ccx.local_r, g_ccx.atomic, g_ccx.write);
  fflush(stdout);
  g_ccx.flushes++;
  for (int gi = 0; gi < CCX_NG; gi++)
    for (int g = 0; g < CCX_MAXGRP; g++) {
      g_ccx.hist[gi][g].clear();
      for (int cfg = 0; cfg < 2; cfg++) { g_ccx.grp[gi][cfg][g].mt.clear(); g_ccx.grp[gi][cfg][g].cc.clear(); }
    }
}
// ===== end CCX =====

// ===== begin CCSIM：真的 CC 時序模擬（預設關閉；-gpgpu_cc_sim 1 開啟）=====
// 每組（sid / group）一個 fully-associative、LRU 的 CC，只存 line 位址（資料由功能模擬負責）。
// L1D global read 新配置 MSHR entry 時先查 CC：
//   命中 → 不進 miss queue、不送 L2；在 max(now, 埠空閒) + latency 時放進該 SM cluster 的回應佇列，
//          之後照一般回覆走 ldst_unit → L1D fill（受 L1D fill port 限制）。
//   沒命中 → 照原本的路徑送 L2（查詢不另加延遲，視為和送出平行）。
// 放入：insert=0 每次 L1D 回填就放；insert=1 照 CCX 規格，在途期間同組 >= 2 個 SM 要過才放
//      （追蹤表每組 track 格，滿了就不追蹤；leader 自己回填時判斷）。命中時只更新 LRU，不建追蹤。
// 同組有 SM 寫入（global write）或 atomic 時移除那條 line；kernel 結束時清空。
// sector MSHR（S）的 L1D：CC 命中送回的是原請求本身（整條 line），fill 時不等 4 個 sector，直接算完成。
// 不支援計畫 2 M5（遇到時不查 CC，CCSIM_SKIP 計數）。
cc_sim_config g_cc_cfg;
namespace {
typedef unsigned long long ccs_addr_t;
struct ccs_cc_t {
  std::list<ccs_addr_t> lru;
  std::unordered_map<ccs_addr_t, std::list<ccs_addr_t>::iterator> pos;
  bool has(ccs_addr_t a) const { return pos.count(a) != 0; }
  void touch(ccs_addr_t a) { lru.splice(lru.begin(), lru, pos[a]); }
  bool insert(ccs_addr_t a, size_t cap) {  // 回傳是否擠掉一條
    if (has(a)) { touch(a); return false; }
    lru.push_front(a); pos[a] = lru.begin();
    if (cap && lru.size() > cap) { pos.erase(lru.back()); lru.pop_back(); return true; }
    return false;
  }
  bool remove(ccs_addr_t a) {
    std::unordered_map<ccs_addr_t, std::list<ccs_addr_t>::iterator>::iterator it = pos.find(a);
    if (it == pos.end()) return false;
    lru.erase(it->second); pos.erase(it); return true;
  }
  void clear() { lru.clear(); pos.clear(); }
};
struct ccs_trk_t { unsigned leader; unsigned long long sms; };
struct ccs_grp_t {
  ccs_cc_t cc;
  std::unordered_map<ccs_addr_t, ccs_trk_t> trk;
  unsigned long long port_free;  // CC 埠下一次空閒的 cycle
  ccs_grp_t() : port_free(0) {}
};
struct ccs_stat_t {
  std::vector<ccs_grp_t> grp;
  std::vector<std::deque<std::pair<unsigned long long, mem_fetch *> > > ready;  // [tpc]
  unsigned long long lookups, hits, inserts, evicts, winv, trk_full, skip, sum_lat, sum_port_wait, flushes, delivered;
  std::unordered_set<mem_fetch *> served;  // CC 命中、整條 line 由 CC 送回的請求
  bool warned;
  ccs_stat_t() : lookups(0), hits(0), inserts(0), evicts(0), winv(0), trk_full(0), skip(0), sum_lat(0),
                 sum_port_wait(0), flushes(0), delivered(0), warned(false) {}
  ccs_grp_t &g(unsigned sid) {
    unsigned k = sid / (g_cc_cfg.group ? g_cc_cfg.group : 1);
    if (k >= grp.size()) grp.resize(k + 1);
    return grp[k];
  }
  size_t track_cap() const { return g_cc_cfg.track ? g_cc_cfg.track : 10 * (g_cc_cfg.group ? g_cc_cfg.group : 1); }
};
ccs_stat_t g_ccs;
}  // namespace

// L1D 新 miss（新配置 MSHR entry 的 global read）。命中 CC 回傳 true（mf 已排進回覆佇列，呼叫者不要送 L2）
static bool cc_sim_try(const std::string &name, const cache_config &cfg, new_addr_type blk, mem_fetch *mf, unsigned long long now) {
  if (!g_cc_cfg.enable || !xsm_is_l1d(name) || mf->is_write() || mf->isatomic() ||
      mf->get_access_type() != GLOBAL_ACC_R)
    return false;
  if (cfg.m5_on()) {
    g_ccs.skip++;
    if (!g_ccs.warned) { g_ccs.warned = true; printf("CCSIM_WARN plan 2 M5: CC not used\n"); }
    return false;
  }
  unsigned sid = mf->get_sid();
  ccs_addr_t L = (ccs_addr_t)blk & ~127ULL;
  ccs_grp_t &G = g_ccs.g(sid);
  g_ccs.lookups++;
  if (G.cc.has(L)) {
    G.cc.touch(L);
    unsigned long long start = G.port_free > now ? G.port_free : now;
    G.port_free = start + g_cc_cfg.occ;
    unsigned long long t = start + g_cc_cfg.latency;
    g_ccs.hits++; g_ccs.sum_lat += t - now; g_ccs.sum_port_wait += start - now;
    mf->set_reply();
    g_ccs.served.insert(mf);
    unsigned tpc = mf->get_tpc();
    if (tpc >= g_ccs.ready.size()) g_ccs.ready.resize(tpc + 1);
    g_ccs.ready[tpc].push_back(std::make_pair(t, mf));
    return true;
  }
  if (g_cc_cfg.insert == 1) {  // 在途追蹤
    std::unordered_map<ccs_addr_t, ccs_trk_t>::iterator e = G.trk.find(L);
    if (e != G.trk.end()) e->second.sms |= 1ULL << (sid & 63);
    else if (G.trk.size() < g_ccs.track_cap()) { ccs_trk_t x; x.leader = sid; x.sms = 1ULL << (sid & 63); G.trk[L] = x; }
    else g_ccs.trk_full++;
  }
  return false;
}

// L1D 整條 line 回填（MSHR entry 標成 ready）
static void cc_sim_on_fill(const std::string &name, const cache_config &cfg, new_addr_type blk, mem_fetch *mf) {
  if (!g_cc_cfg.enable || !xsm_is_l1d(name) || cfg.m5_on()) return;
  if (mf->get_access_type() != GLOBAL_ACC_R || mf->isatomic()) return;
  unsigned sid = mf->get_sid();
  ccs_addr_t L = (ccs_addr_t)blk & ~127ULL;
  ccs_grp_t &G = g_ccs.g(sid);
  bool put = false;
  if (g_cc_cfg.insert == 0) put = true;
  else {
    std::unordered_map<ccs_addr_t, ccs_trk_t>::iterator e = G.trk.find(L);
    if (e != G.trk.end() && e->second.leader == sid) {
      put = __builtin_popcountll(e->second.sms) >= 2;
      G.trk.erase(e);
    }
  }
  if (put) { g_ccs.inserts++; if (G.cc.insert(L, g_cc_cfg.lines)) g_ccs.evicts++; }
}

// L1D 接受 global write 或 atomic：移除同組 CC 裡的那條 line
static void cc_sim_on_access(const std::string &name, mem_fetch *mf, bool wr, enum cache_request_status acc) {
  if (!g_cc_cfg.enable || acc == RESERVATION_FAIL || !xsm_is_l1d(name)) return;
  if (!(mf->isatomic() || (wr && mf->get_access_type() == GLOBAL_ACC_W))) return;
  if (g_ccs.g(mf->get_sid()).cc.remove(mf->get_addr() & ~127ULL)) g_ccs.winv++;
}

// fill 時問：這個 mf 是不是 CC 送回的整條 line（是的話順便從集合移除）
static bool cc_sim_served(mem_fetch *mf) {
  if (!g_cc_cfg.enable) return false;
  return g_ccs.served.erase(mf) != 0;
}

mem_fetch *cc_sim_pop_ready(unsigned tpc, unsigned long long now) {
  if (!g_cc_cfg.enable || tpc >= g_ccs.ready.size()) return NULL;
  std::deque<std::pair<unsigned long long, mem_fetch *> > &q = g_ccs.ready[tpc];
  if (q.empty() || q.front().first > now) return NULL;
  mem_fetch *mf = q.front().second;
  q.pop_front();
  g_ccs.delivered++;
  return mf;
}

void cc_sim_print_and_flush() {
  if (!g_cc_cfg.enable) return;
  unsigned long long pend = 0;
  for (size_t i = 0; i < g_ccs.ready.size(); i++) pend += g_ccs.ready[i].size();
  printf("CCSIM_CFG GROUP=%u LINES=%u LATENCY=%u OCC=%u INSERT=%u TRACK=%zu\n", g_cc_cfg.group, g_cc_cfg.lines,
         g_cc_cfg.latency, g_cc_cfg.occ, g_cc_cfg.insert, g_ccs.track_cap());
  printf("CCSIM LOOKUPS=%llu HITS=%llu INSERTS=%llu EVICTS=%llu WINV=%llu TRK_FULL=%llu SKIP=%llu "
         "SUM_LAT=%llu SUM_PORT_WAIT=%llu DELIVERED=%llu PENDING=%llu FLUSHES=%llu\n",
         g_ccs.lookups, g_ccs.hits, g_ccs.inserts, g_ccs.evicts, g_ccs.winv, g_ccs.trk_full, g_ccs.skip,
         g_ccs.sum_lat, g_ccs.sum_port_wait, g_ccs.delivered, pend, g_ccs.flushes + 1);
  fflush(stdout);
  g_ccs.flushes++;
  for (size_t i = 0; i < g_ccs.grp.size(); i++) { g_ccs.grp[i].cc.clear(); g_ccs.grp[i].trk.clear(); }
}
// ===== end CCSIM =====

static inline bool mshr_is_l1d(const std::string &n) { return n.size() >= 3 && n.compare(0, 3, "L1D") == 0; }
static inline int mshr_note_add(const std::string &name, unsigned long long addr, unsigned t, unsigned merged_now, unsigned max_merge, unsigned used_after, unsigned cap) {
  if (!mshr_is_l1d(name)) return 0;
  mshr_acc_t &a = g_mshr_stat.acc[name];
  a.max_merge = max_merge;
  mshr_rec_map_t &r = g_mshr_stat.rec[name];
  if (merged_now <= 1) {
    a.n_new++;
    xsm_note_req(name, addr, t, used_after ? used_after - 1 : 0, cap);
    mshr_rec_t x; x.t0 = t; x.peak = 1;
    r[addr] = x;
  } else {
    a.n_merge++;
    mshr_rec_map_t::iterator it = r.find(addr);
    if (it != r.end() && merged_now > it->second.peak) it->second.peak = merged_now;
  }
  return 0;
}
static inline int mshr_note_fill(const std::string &name, unsigned long long addr, unsigned t) {
  if (!mshr_is_l1d(name)) return 0;
  std::map<std::string, mshr_rec_map_t>::iterator rit = g_mshr_stat.rec.find(name);
  if (rit == g_mshr_stat.rec.end()) return 0;
  mshr_rec_map_t::iterator it = rit->second.find(addr);
  if (it == rit->second.end()) return 0;
  mshr_acc_t &a = g_mshr_stat.acc[name];
  unsigned long long life = (t >= it->second.t0) ? (t - it->second.t0) : 0;
  a.n_entries++; a.sum_life += life;
  if (life > a.max_life) a.max_life = life;
  int b = life < 100 ? 0 : life < 200 ? 1 : life < 400 ? 2 : life < 800 ? 3 : life < 1600 ? 4 : 5;
  a.life_hist[b]++;
  unsigned pk = it->second.peak;
  a.sum_peak += pk;
  if (a.max_merge && pk >= a.max_merge) a.at_max++;
  int pb = pk <= 1 ? 0 : pk == 2 ? 1 : pk <= 4 ? 2 : pk <= 8 ? 3 : pk <= 16 ? 4 : pk <= 32 ? 5 : 6;
  a.peak_hist[pb]++;
  xsm_note_fill(name, addr, life, pk);
  rit->second.erase(it);
  return 0;
}
// XSM3：entry 回填時，用「最後回來的 sector」（關鍵路徑）的時間戳拆解延遲；須在 mshr_note_fill 之前呼叫
static inline void lat_note(const std::string &name, unsigned long long blk, mem_fetch *orig, mem_fetch *crit, unsigned t) {
  if (!mshr_is_l1d(name)) return;
  std::map<std::string, mshr_rec_map_t>::iterator rit = g_mshr_stat.rec.find(name);
  if (rit == g_mshr_stat.rec.end()) return;
  mshr_rec_map_t::iterator it = rit->second.find(blk);
  if (it == rit->second.end()) return;
  unsigned long long A = it->second.t0, T = t;
  unsigned long long Q = orig->m_xt[IN_ICNT_TO_MEM];
  unsigned long long I = crit->m_xt[IN_PARTITION_ICNT_TO_L2_QUEUE];
  unsigned long long D = crit->m_xt[IN_PARTITION_DRAM_LATENCY_QUEUE];
  unsigned long long R = crit->m_xt[IN_PARTITION_DRAM_TO_L2_QUEUE];
  unsigned long long H = crit->m_xt[IN_PARTITION_L2_TO_ICNT_QUEUE];
  bool ok = Q && I && H && A <= Q && Q <= I && I <= H && H <= T;
  if (D) ok = ok && R && I <= D && D <= R && R <= H;
  if (!ok) { g_xsm.lat_bad++; return; }
  int k = D ? 2 : (crit->m_l2res == HIT ? 0 : 1);
  unsigned long long seg[6];
  seg[0] = Q - A;                 // L1 miss queue 等待
  seg[1] = I - Q;                 // 上游：網路 + ROP 延遲
  seg[2] = (D ? D : H) - I;       // L2：排隊與存取（L2 命中／等待未完成的 L2 miss 時算到回應為止）
  seg[3] = D ? R - D : 0;         // DRAM（含 DRAM 排隊）
  seg[4] = D ? H - R : 0;         // DRAM 回來後到 L2 送出回應
  seg[5] = T - H;                 // 回程：L2 到 SM
  g_xsm.lat_n[k]++; g_xsm.lat_l2rf[k] += crit->m_l2rf;
  for (int j = 0; j < 6; j++) g_xsm.lat_sum[k][j] += seg[j];
  std::unordered_map<unsigned long long, xsm_line_t>::iterator li = g_xsm.lines.find(blk);
  if (li != g_xsm.lines.end()) {
    li->second.n_lat[k]++; li->second.sum_l2rf += crit->m_l2rf;
    for (int j = 0; j < 6; j++) li->second.sum_seg[j] += seg[j];
  }
}
static inline int mshr_note_cycle(const std::string &name, unsigned used, unsigned cap) {
  if (!mshr_is_l1d(name)) return 0;
  mshr_acc_t &a = g_mshr_stat.acc[name];
  a.entries = cap;
  a.samples++; a.sum_used += used;
  if (used > a.max_used) a.max_used = used;
  if (cap && used >= cap) a.full++;
  if (used > 0) { a.nonzero++; a.sum_used_nz += used; }
  int b;
  if (used == 0) b = 0;
  else if (cap && used >= cap) b = 5;
  else {
    unsigned pct = cap ? (used * 100) / cap : 0;
    b = (pct <= 25) ? 1 : (pct <= 50) ? 2 : (pct <= 75) ? 3 : 4;
  }
  a.occ_hist[b]++;
  return 0;
}
// ===== end MSHR instrumentation =====



// used to allocate memory that is large enough to adapt the changes in cache
// size across kernels

const char *cache_request_status_str(enum cache_request_status status) {
  static const char *static_cache_request_status_str[] = {
      "HIT",         "HIT_RESERVED", "MISS", "RESERVATION_FAIL",
      "SECTOR_MISS", "MSHR_HIT"};

  assert(sizeof(static_cache_request_status_str) / sizeof(const char *) ==
         NUM_CACHE_REQUEST_STATUS);
  assert(status < NUM_CACHE_REQUEST_STATUS);

  return static_cache_request_status_str[status];
}

const char *cache_fail_status_str(enum cache_reservation_fail_reason status) {
  static const char *static_cache_reservation_fail_reason_str[] = {
      "LINE_ALLOC_FAIL", "MISS_QUEUE_FULL", "MSHR_ENRTY_FAIL",
      "MSHR_MERGE_ENRTY_FAIL", "MSHR_RW_PENDING"};

  assert(sizeof(static_cache_reservation_fail_reason_str) /
             sizeof(const char *) ==
         NUM_CACHE_RESERVATION_FAIL_STATUS);
  assert(status < NUM_CACHE_RESERVATION_FAIL_STATUS);

  return static_cache_reservation_fail_reason_str[status];
}

unsigned l1d_cache_config::set_bank(new_addr_type addr) const {
  // For sector cache, we select one sector per bank (sector interleaving)
  // This is what was found in Volta (one sector per bank, sector interleaving)
  // otherwise, line interleaving
  return cache_config::hash_function(addr, l1_banks,
                                     l1_banks_byte_interleaving_log2,
                                     l1_banks_log2, l1_banks_hashing_function);
}

unsigned cache_config::set_index(new_addr_type addr) const {
  return cache_config::hash_function(addr, m_nset, m_line_sz_log2, m_nset_log2,
                                     m_set_index_function);
}

unsigned cache_config::hash_function(new_addr_type addr, unsigned m_nset,
                                     unsigned m_line_sz_log2,
                                     unsigned m_nset_log2,
                                     unsigned m_index_function) const {
  unsigned set_index = 0;

  switch (m_index_function) {
    case FERMI_HASH_SET_FUNCTION: {
      /*
       * Set Indexing function from "A Detailed GPU Cache Model Based on Reuse
       * Distance Theory" Cedric Nugteren et al. HPCA 2014
       */
      unsigned lower_xor = 0;
      unsigned upper_xor = 0;

      if (m_nset == 32 || m_nset == 64) {
        // Lower xor value is bits 7-11
        lower_xor = (addr >> m_line_sz_log2) & 0x1F;

        // Upper xor value is bits 13, 14, 15, 17, and 19
        upper_xor = (addr & 0xE000) >> 13;    // Bits 13, 14, 15
        upper_xor |= (addr & 0x20000) >> 14;  // Bit 17
        upper_xor |= (addr & 0x80000) >> 15;  // Bit 19

        set_index = (lower_xor ^ upper_xor);

        // 48KB cache prepends the set_index with bit 12
        if (m_nset == 64) set_index |= (addr & 0x1000) >> 7;

      } else { /* Else incorrect number of sets for the hashing function */
        assert(
            "\nGPGPU-Sim cache configuration error: The number of sets should "
            "be "
            "32 or 64 for the hashing set index function.\n" &&
            0);
      }
      break;
    }

    case BITWISE_XORING_FUNCTION: {
      new_addr_type higher_bits = addr >> (m_line_sz_log2 + m_nset_log2);
      unsigned index = (addr >> m_line_sz_log2) & (m_nset - 1);
      set_index = bitwise_hash_function(higher_bits, index, m_nset);
      break;
    }
    case HASH_IPOLY_FUNCTION: {
      new_addr_type higher_bits = addr >> (m_line_sz_log2 + m_nset_log2);
      unsigned index = (addr >> m_line_sz_log2) & (m_nset - 1);
      set_index = ipoly_hash_function(higher_bits, index, m_nset);
      break;
    }
    case CUSTOM_SET_FUNCTION: {
      /* No custom set function implemented */
      break;
    }

    case LINEAR_SET_FUNCTION: {
      set_index = (addr >> m_line_sz_log2) & (m_nset - 1);
      break;
    }

    default: {
      assert("\nUndefined set index function.\n" && 0);
      break;
    }
  }

  // Linear function selected or custom set index function not implemented
  assert((set_index < m_nset) &&
         "\nError: Set index out of bounds. This is caused by "
         "an incorrect or unimplemented custom set index function.\n");

  return set_index;
}

void l2_cache_config::init(linear_to_raw_address_translation *address_mapping) {
  cache_config::init(m_config_string, FuncCachePreferNone);
  m_address_mapping = address_mapping;
}

unsigned l2_cache_config::set_index(new_addr_type addr) const {
  new_addr_type part_addr = addr;

  if (m_address_mapping) {
    // Calculate set index without memory partition bits to reduce set camping
    part_addr = m_address_mapping->partition_address(addr);
  }

  return cache_config::set_index(part_addr);
}

tag_array::~tag_array() {
  unsigned cache_lines_num = m_config.get_max_num_lines();
  for (unsigned i = 0; i < cache_lines_num; ++i) delete m_lines[i];
  delete[] m_lines;
}

tag_array::tag_array(cache_config &config, int core_id, int type_id,
                     cache_block_t **new_lines)
    : m_config(config), m_lines(new_lines) {
  init(core_id, type_id);
}

void tag_array::update_cache_parameters(cache_config &config) {
  m_config = config;
}

tag_array::tag_array(cache_config &config, int core_id, int type_id)
    : m_config(config) {
  // assert( m_config.m_write_policy == READ_ONLY ); Old assert
  unsigned cache_lines_num = config.get_max_num_lines();
  m_lines = new cache_block_t *[cache_lines_num];
  if (config.m_cache_type == NORMAL) {
    for (unsigned i = 0; i < cache_lines_num; ++i)
      m_lines[i] = new line_cache_block();
  } else if (config.m_cache_type == SECTOR) {
    for (unsigned i = 0; i < cache_lines_num; ++i)
      m_lines[i] = new sector_cache_block();
  } else
    assert(0);

  init(core_id, type_id);
}

void tag_array::init(int core_id, int type_id) {
  m_access = 0;
  m_miss = 0;
  m_pending_hit = 0;
  m_res_fail = 0;
  m_sector_miss = 0;
  // initialize snapshot counters for visualizer
  m_prev_snapshot_access = 0;
  m_prev_snapshot_miss = 0;
  m_prev_snapshot_pending_hit = 0;
  m_core_id = core_id;
  m_type_id = type_id;
  is_used = false;
  m_dirty = 0;
}

void tag_array::add_pending_line(mem_fetch *mf) {
  assert(mf);
  new_addr_type addr = m_config.block_addr(mf->get_addr());
  line_table::const_iterator i = pending_lines.find(addr);
  if (i == pending_lines.end()) {
    pending_lines[addr] = mf->get_inst().get_uid();
  }
}

void tag_array::remove_pending_line(mem_fetch *mf) {
  assert(mf);
  new_addr_type addr = m_config.block_addr(mf->get_addr());
  line_table::const_iterator i = pending_lines.find(addr);
  if (i != pending_lines.end()) {
    pending_lines.erase(addr);
  }
}

enum cache_request_status tag_array::probe(new_addr_type addr, unsigned &idx,
                                           mem_fetch *mf, bool is_write,
                                           bool probe_mode) const {
  mem_access_sector_mask_t mask = mf->get_access_sector_mask();
  return probe(addr, idx, mask, is_write, probe_mode, mf);
}

enum cache_request_status tag_array::probe(new_addr_type addr, unsigned &idx,
                                           mem_access_sector_mask_t mask,
                                           bool is_write, bool probe_mode,
                                           mem_fetch *mf) const {
  // assert( m_config.m_write_policy == READ_ONLY );
  unsigned set_index = m_config.set_index(addr);
  new_addr_type tag = m_config.tag(addr);

  unsigned invalid_line = (unsigned)-1;
  unsigned valid_line = (unsigned)-1;
  unsigned long long valid_timestamp = (unsigned)-1;

  bool all_reserved = true;
  // check for hit or pending hit
  for (unsigned way = 0; way < m_config.m_assoc; way++) {
    unsigned index = set_index * m_config.m_assoc + way;
    cache_block_t *line = m_lines[index];
    if (line->m_tag == tag) {
      // 計畫 2 M5：讀取時依 sector 判斷（line 的配置、替換照舊以 line 為單位）
      if (m_config.m5_on() && !is_write && line->get_status(mask) != INVALID) {
        idx = index;
        mem_access_sector_mask_t need = mask;
        if (need.none()) need.set();
        mem_access_sector_mask_t have = line->m5_valid, pend = line->m5_pending;
        if (line->is_reserved_line()) {
          // pending 為空的 RESERVED line（沒有請求在途）照原本的行為當成 HIT_RESERVED
          return ((need & ~(have | pend)).none() || pend.none()) ? HIT_RESERVED
                                                                  : SECTOR_MISS;
        }
        if ((need & ~have).none()) return HIT;  // N 型的 line 一律可讀
        return (need & ~(have | pend)).none() ? HIT_RESERVED : SECTOR_MISS;
      }
      if (line->get_status(mask) == RESERVED) {
        idx = index;
        return HIT_RESERVED;
      } else if (line->get_status(mask) == VALID) {
        idx = index;
        return HIT;
      } else if (line->get_status(mask) == MODIFIED) {
        if ((!is_write && line->is_readable(mask)) || is_write) {
          idx = index;
          return HIT;
        } else {
          idx = index;
          return SECTOR_MISS;
        }

      } else if (line->is_valid_line() && line->get_status(mask) == INVALID) {
        idx = index;
        return SECTOR_MISS;
      } else {
        assert(line->get_status(mask) == INVALID);
      }
    }
    // 計畫 2 M5：還有 sector 在途的 line 不能被替換（回覆會依 cache index 填回）
    if (!line->is_reserved_line() &&
        !(m_config.m5_on() && line->m5_pending.any())) {
      // percentage of dirty lines in the cache
      // number of dirty lines / total lines in the cache
      float dirty_line_percentage =
          ((float)m_dirty / (m_config.m_nset * m_config.m_assoc)) * 100;
      // If the cacheline is from a load op (not modified),
      // or the total dirty cacheline is above a specific value,
      // Then this cacheline is eligible to be considered for replacement
      // candidate i.e. Only evict clean cachelines until total dirty cachelines
      // reach the limit.
      if (!line->is_modified_line() ||
          dirty_line_percentage >= m_config.m_wr_percent) {
        all_reserved = false;
        if (line->is_invalid_line()) {
          invalid_line = index;
        } else {
          // valid line : keep track of most appropriate replacement candidate
          if (m_config.m_replacement_policy == LRU) {
            if (line->get_last_access_time() < valid_timestamp) {
              valid_timestamp = line->get_last_access_time();
              valid_line = index;
            }
          } else if (m_config.m_replacement_policy == FIFO) {
            if (line->get_alloc_time() < valid_timestamp) {
              valid_timestamp = line->get_alloc_time();
              valid_line = index;
            }
          }
        }
      }
    }
  }
  if (all_reserved) {
    assert(m_config.m_alloc_policy == ON_MISS);
    return RESERVATION_FAIL;  // miss and not enough space in cache to allocate
                              // on miss
  }

  if (invalid_line != (unsigned)-1) {
    idx = invalid_line;
  } else if (valid_line != (unsigned)-1) {
    idx = valid_line;
  } else
    abort();  // if an unreserved block exists, it is either invalid or
              // replaceable

  return MISS;
}

enum cache_request_status tag_array::access(new_addr_type addr, unsigned time,
                                            unsigned &idx, mem_fetch *mf) {
  bool wb = false;
  evicted_block_info evicted;
  enum cache_request_status result = access(addr, time, idx, wb, evicted, mf);
  assert(!wb);
  return result;
}

enum cache_request_status tag_array::access(new_addr_type addr, unsigned time,
                                            unsigned &idx, bool &wb,
                                            evicted_block_info &evicted,
                                            mem_fetch *mf) {
  m_access++;
  is_used = true;
  shader_cache_access_log(m_core_id, m_type_id, 0);  // log accesses to cache
  enum cache_request_status status = probe(addr, idx, mf, mf->is_write());
  switch (status) {
    case HIT_RESERVED:
      m_pending_hit++;
    case HIT:
      m_lines[idx]->set_last_access_time(time, mf->get_access_sector_mask());
      break;
    case MISS:
      m_miss++;
      shader_cache_access_log(m_core_id, m_type_id, 1);  // log cache misses
      if (m_config.m_alloc_policy == ON_MISS) {
        if (m_lines[idx]->is_modified_line()) {
          wb = true;
          // m_lines[idx]->set_byte_mask(mf);
          evicted.set_info(m_lines[idx]->m_block_addr,
                           m_lines[idx]->get_modified_size(),
                           m_lines[idx]->get_dirty_byte_mask(),
                           m_lines[idx]->get_dirty_sector_mask());
          m_dirty--;
        }
        m_lines[idx]->allocate(m_config.tag(addr), m_config.block_addr(addr),
                               time, mf->get_access_sector_mask());
      }
      break;
    case SECTOR_MISS:
      if (m_config.m5_on()) {  // 計畫 2 M5：line 在、缺 sector；不配置 line
        m_sector_miss++;
        shader_cache_access_log(m_core_id, m_type_id, 1);
        m_lines[idx]->set_last_access_time(time, mf->get_access_sector_mask());
        break;
      }
      assert(m_config.m_cache_type == SECTOR);
      m_sector_miss++;
      shader_cache_access_log(m_core_id, m_type_id, 1);  // log cache misses
      if (m_config.m_alloc_policy == ON_MISS) {
        bool before = m_lines[idx]->is_modified_line();
        ((sector_cache_block *)m_lines[idx])
            ->allocate_sector(time, mf->get_access_sector_mask());
        if (before && !m_lines[idx]->is_modified_line()) {
          m_dirty--;
        }
      }
      break;
    case RESERVATION_FAIL:
      m_res_fail++;
      shader_cache_access_log(m_core_id, m_type_id, 1);  // log cache misses
      break;
    default:
      fprintf(stderr,
              "tag_array::access - Error: Unknown"
              "cache_request_status %d\n",
              status);
      abort();
  }
  return status;
}

void tag_array::fill(new_addr_type addr, unsigned time, mem_fetch *mf,
                     bool is_write) {
  fill(addr, time, mf->get_access_sector_mask(), mf->get_access_byte_mask(),
       is_write);
}

void tag_array::fill(new_addr_type addr, unsigned time,
                     mem_access_sector_mask_t mask,
                     mem_access_byte_mask_t byte_mask, bool is_write) {
  // assert( m_config.m_alloc_policy == ON_FILL );
  unsigned idx;
  enum cache_request_status status = probe(addr, idx, mask, is_write);

  if (status == RESERVATION_FAIL) {
    return;
  }

  bool before = m_lines[idx]->is_modified_line();
  // assert(status==MISS||status==SECTOR_MISS); // MSHR should have prevented
  // redundant memory request
  if (status == MISS) {
    m_lines[idx]->allocate(m_config.tag(addr), m_config.block_addr(addr), time,
                           mask);
  } else if (status == SECTOR_MISS) {
    assert(m_config.m_cache_type == SECTOR);
    ((sector_cache_block *)m_lines[idx])->allocate_sector(time, mask);
  }
  if (before && !m_lines[idx]->is_modified_line()) {
    m_dirty--;
  }
  before = m_lines[idx]->is_modified_line();
  m_lines[idx]->fill(time, mask, byte_mask);
  if (m_lines[idx]->is_modified_line() && !before) {
    m_dirty++;
  }
}

void tag_array::fill(unsigned index, unsigned time, mem_fetch *mf) {
  assert(m_config.m_alloc_policy == ON_MISS);
  bool before = m_lines[index]->is_modified_line();
  m_lines[index]->fill(time, mf->get_access_sector_mask(),
                       mf->get_access_byte_mask());
  if (m_lines[index]->is_modified_line() && !before) {
    m_dirty++;
  }
}

// TODO: we need write back the flushed data to the upper level
void tag_array::flush() {
  if (!is_used) return;

  for (unsigned i = 0; i < m_config.get_num_lines(); i++)
    if (m_lines[i]->is_modified_line()) {
      for (unsigned j = 0; j < SECTOR_CHUNCK_SIZE; j++) {
        m_lines[i]->set_status(INVALID, mem_access_sector_mask_t().set(j));
      }
    }

  m_dirty = 0;
  is_used = false;
}

void tag_array::invalidate() {
  if (!is_used) return;

  for (unsigned i = 0; i < m_config.get_num_lines(); i++)
    for (unsigned j = 0; j < SECTOR_CHUNCK_SIZE; j++)
      m_lines[i]->set_status(INVALID, mem_access_sector_mask_t().set(j));

  m_dirty = 0;
  is_used = false;
}

float tag_array::windowed_miss_rate() const {
  unsigned n_access = m_access - m_prev_snapshot_access;
  unsigned n_miss = (m_miss + m_sector_miss) - m_prev_snapshot_miss;
  // unsigned n_pending_hit = m_pending_hit - m_prev_snapshot_pending_hit;

  float missrate = 0.0f;
  if (n_access != 0) missrate = (float)(n_miss + m_sector_miss) / n_access;
  return missrate;
}

void tag_array::new_window() {
  m_prev_snapshot_access = m_access;
  m_prev_snapshot_miss = m_miss;
  m_prev_snapshot_miss = m_miss + m_sector_miss;
  m_prev_snapshot_pending_hit = m_pending_hit;
}

void tag_array::print(FILE *stream, unsigned &total_access,
                      unsigned &total_misses) const {
  m_config.print(stream);
  fprintf(stream,
          "\t\tAccess = %d, Miss = %d, Sector_Miss = %d, Total_Miss = %d "
          "(%.3g), PendingHit = %d (%.3g)\n",
          m_access, m_miss, m_sector_miss, (m_miss + m_sector_miss),
          (float)(m_miss + m_sector_miss) / m_access, m_pending_hit,
          (float)m_pending_hit / m_access);
  total_misses += (m_miss + m_sector_miss);
  total_access += m_access;
}

void tag_array::get_stats(unsigned &total_access, unsigned &total_misses,
                          unsigned &total_hit_res,
                          unsigned &total_res_fail) const {
  // Update statistics from the tag array
  total_access = m_access;
  total_misses = (m_miss + m_sector_miss);
  total_hit_res = m_pending_hit;
  total_res_fail = m_res_fail;
}

bool was_write_sent(const std::list<cache_event> &events) {
  for (std::list<cache_event>::const_iterator e = events.begin();
       e != events.end(); e++) {
    if ((*e).m_cache_event_type == WRITE_REQUEST_SENT) return true;
  }
  return false;
}

bool was_writeback_sent(const std::list<cache_event> &events,
                        cache_event &wb_event) {
  for (std::list<cache_event>::const_iterator e = events.begin();
       e != events.end(); e++) {
    if ((*e).m_cache_event_type == WRITE_BACK_REQUEST_SENT) {
      wb_event = *e;
      return true;
    }
  }
  return false;
}

bool was_read_sent(const std::list<cache_event> &events) {
  for (std::list<cache_event>::const_iterator e = events.begin();
       e != events.end(); e++) {
    if ((*e).m_cache_event_type == READ_REQUEST_SENT) return true;
  }
  return false;
}

bool was_writeallocate_sent(const std::list<cache_event> &events) {
  for (std::list<cache_event>::const_iterator e = events.begin();
       e != events.end(); e++) {
    if ((*e).m_cache_event_type == WRITE_ALLOCATE_SENT) return true;
  }
  return false;
}
/****************************************************************** MSHR
 * ******************************************************************/

/// Checks if there is a pending request to the lower memory level already
bool mshr_table::probe(new_addr_type block_addr) const {
  table::const_iterator a = m_data.find(block_addr);
  return a != m_data.end();
}

/// Checks if there is space for tracking a new memory access
bool mshr_table::full(new_addr_type block_addr) const {
  table::const_iterator i = m_data.find(block_addr);
  if (i != m_data.end())
    return i->second.m_list.size() >= m_max_merged;
  else
    return m_data.size() >= m_num_entries;
}

/// Add or merge this access
void mshr_table::add(new_addr_type block_addr, mem_fetch *mf) {
  m_data[block_addr].m_list.push_back(mf);
  assert(m_data.size() <= m_num_entries);
  assert(m_data[block_addr].m_list.size() <= m_max_merged);
  // indicate that this MSHR entry contains an atomic operation
  if (mf->isatomic()) {
    m_data[block_addr].m_has_atomic = true;
  }
}

/// check is_read_after_write_pending
bool mshr_table::is_read_after_write_pending(new_addr_type block_addr) {
  std::list<mem_fetch *> my_list = m_data[block_addr].m_list;
  bool write_found = false;
  for (std::list<mem_fetch *>::iterator it = my_list.begin();
       it != my_list.end(); ++it) {
    if ((*it)->is_write())  // Pending Write Request
      write_found = true;
    else if (write_found)  // Pending Read Request and we found previous Write
      return true;
  }

  return false;
}

/// Accept a new cache fill response: mark entry ready for processing
void mshr_table::mark_ready(new_addr_type block_addr, bool &has_atomic) {
  assert(!busy());
  table::iterator a = m_data.find(block_addr);
  assert(a != m_data.end());
  m_current_response.push_back(block_addr);
  has_atomic = a->second.m_has_atomic;
  assert(m_current_response.size() <= m_data.size());
}

/// Returns next ready access
mem_fetch *mshr_table::next_access() {
  assert(access_ready());
  new_addr_type block_addr = m_current_response.front();
  assert(!m_data[block_addr].m_list.empty());
  mem_fetch *result = m_data[block_addr].m_list.front();
  m_data[block_addr].m_list.pop_front();
  if (m_data[block_addr].m_list.empty()) {
    // release entry
    m_data.erase(block_addr);
    m_current_response.pop_front();
  }
  return result;
}

void mshr_table::display(FILE *fp) const {
  fprintf(fp, "MSHR contents\n");
  for (table::const_iterator e = m_data.begin(); e != m_data.end(); ++e) {
    unsigned block_addr = e->first;
    fprintf(fp, "MSHR: tag=0x%06x, atomic=%d %zu entries : ", block_addr,
            e->second.m_has_atomic, e->second.m_list.size());
    if (!e->second.m_list.empty()) {
      mem_fetch *mf = e->second.m_list.front();
      fprintf(fp, "%p :", mf);
      mf->print(fp);
    } else {
      fprintf(fp, " no memory requests???\n");
    }
  }
}
/***************************************************************** Caches
 * *****************************************************************/
cache_stats::cache_stats() {
  m_cache_port_available_cycles = 0;
  m_cache_data_port_busy_cycles = 0;
  m_cache_fill_port_busy_cycles = 0;
}

void cache_stats::clear() {
  ///
  /// Zero out all current cache statistics
  ///
  m_stats.clear();
  m_stats_pw.clear();
  m_fail_stats.clear();

  m_cache_port_available_cycles = 0;
  m_cache_data_port_busy_cycles = 0;
  m_cache_fill_port_busy_cycles = 0;
}

void cache_stats::clear_pw() {
  ///
  /// Zero out per-window cache statistics
  ///
  m_stats_pw.clear();
}

void cache_stats::inc_stats(int access_type, int access_outcome,
                            unsigned long long streamID) {
  ///
  /// Increment the stat corresponding to (access_type, access_outcome) by 1.
  ///
  if (!check_valid(access_type, access_outcome))
    assert(0 && "Unknown cache access type or access outcome");

  if (m_stats.find(streamID) == m_stats.end()) {
    std::vector<std::vector<unsigned long long>> new_val;
    new_val.resize(NUM_MEM_ACCESS_TYPE);
    for (unsigned j = 0; j < NUM_MEM_ACCESS_TYPE; ++j) {
      new_val[j].resize(NUM_CACHE_REQUEST_STATUS, 0);
    }
    m_stats.insert(std::pair<unsigned long long,
                             std::vector<std::vector<unsigned long long>>>(
        streamID, new_val));
  }
  m_stats.at(streamID)[access_type][access_outcome]++;
}

void cache_stats::inc_stats_pw(int access_type, int access_outcome,
                               unsigned long long streamID) {
  ///
  /// Increment the corresponding per-window cache stat
  ///
  if (!check_valid(access_type, access_outcome))
    assert(0 && "Unknown cache access type or access outcome");

  if (m_stats_pw.find(streamID) == m_stats_pw.end()) {
    std::vector<std::vector<unsigned long long>> new_val;
    new_val.resize(NUM_MEM_ACCESS_TYPE);
    for (unsigned j = 0; j < NUM_MEM_ACCESS_TYPE; ++j) {
      new_val[j].resize(NUM_CACHE_REQUEST_STATUS, 0);
    }
    m_stats_pw.insert(std::pair<unsigned long long,
                                std::vector<std::vector<unsigned long long>>>(
        streamID, new_val));
  }
  m_stats_pw.at(streamID)[access_type][access_outcome]++;
}

void cache_stats::inc_fail_stats(int access_type, int fail_outcome,
                                 unsigned long long streamID) {
  if (!check_fail_valid(access_type, fail_outcome))
    assert(0 && "Unknown cache access type or access fail");

  if (m_fail_stats.find(streamID) == m_fail_stats.end()) {
    std::vector<std::vector<unsigned long long>> new_val;
    new_val.resize(NUM_MEM_ACCESS_TYPE);
    for (unsigned j = 0; j < NUM_MEM_ACCESS_TYPE; ++j) {
      new_val[j].resize(NUM_CACHE_RESERVATION_FAIL_STATUS, 0);
    }
    m_fail_stats.insert(std::pair<unsigned long long,
                                  std::vector<std::vector<unsigned long long>>>(
        streamID, new_val));
  }
  m_fail_stats.at(streamID)[access_type][fail_outcome]++;
}

enum cache_request_status cache_stats::select_stats_status(
    enum cache_request_status probe, enum cache_request_status access) const {
  ///
  /// This function selects how the cache access outcome should be counted.
  /// HIT_RESERVED is considered as a MISS in the cores, however, it should be
  /// counted as a HIT_RESERVED in the caches.
  ///
  if (probe == HIT_RESERVED && access != RESERVATION_FAIL)
    return probe;
  else if (probe == SECTOR_MISS && access == MISS)
    return probe;
  else
    return access;
}

unsigned long long &cache_stats::operator()(int access_type, int access_outcome,
                                            bool fail_outcome,
                                            unsigned long long streamID) {
  ///
  /// Simple method to read/modify the stat corresponding to (access_type,
  /// access_outcome) Used overloaded () to avoid the need for separate
  /// read/write member functions
  ///
  if (fail_outcome) {
    if (!check_fail_valid(access_type, access_outcome))
      assert(0 && "Unknown cache access type or fail outcome");

    return m_fail_stats.at(streamID)[access_type][access_outcome];
  } else {
    if (!check_valid(access_type, access_outcome))
      assert(0 && "Unknown cache access type or access outcome");

    return m_stats.at(streamID)[access_type][access_outcome];
  }
}

unsigned long long cache_stats::operator()(int access_type, int access_outcome,
                                           bool fail_outcome,
                                           unsigned long long streamID) const {
  ///
  /// Const accessor into m_stats.
  ///
  if (fail_outcome) {
    if (!check_fail_valid(access_type, access_outcome))
      assert(0 && "Unknown cache access type or fail outcome");

    return m_fail_stats.at(streamID)[access_type][access_outcome];
  } else {
    if (!check_valid(access_type, access_outcome))
      assert(0 && "Unknown cache access type or access outcome");

    return m_stats.at(streamID)[access_type][access_outcome];
  }
}

cache_stats cache_stats::operator+(const cache_stats &cs) {
  ///
  /// Overloaded + operator to allow for simple stat accumulation
  ///
  cache_stats ret;
  for (auto iter = m_stats.begin(); iter != m_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    ret.m_stats.insert(std::pair<unsigned long long,
                                 std::vector<std::vector<unsigned long long>>>(
        streamID, m_stats.at(streamID)));
  }
  for (auto iter = m_stats_pw.begin(); iter != m_stats_pw.end(); ++iter) {
    unsigned long long streamID = iter->first;
    ret.m_stats_pw.insert(
        std::pair<unsigned long long,
                  std::vector<std::vector<unsigned long long>>>(
            streamID, m_stats_pw.at(streamID)));
  }
  for (auto iter = m_fail_stats.begin(); iter != m_fail_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    ret.m_fail_stats.insert(
        std::pair<unsigned long long,
                  std::vector<std::vector<unsigned long long>>>(
            streamID, m_fail_stats.at(streamID)));
  }
  for (auto iter = cs.m_stats.begin(); iter != cs.m_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    if (ret.m_stats.find(streamID) == ret.m_stats.end()) {
      ret.m_stats.insert(
          std::pair<unsigned long long,
                    std::vector<std::vector<unsigned long long>>>(
              streamID, cs.m_stats.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
          ret.m_stats.at(streamID)[type][status] +=
              cs(type, status, false, streamID);
        }
      }
    }
  }
  for (auto iter = cs.m_stats_pw.begin(); iter != cs.m_stats_pw.end(); ++iter) {
    unsigned long long streamID = iter->first;
    if (ret.m_stats_pw.find(streamID) == ret.m_stats_pw.end()) {
      ret.m_stats_pw.insert(
          std::pair<unsigned long long,
                    std::vector<std::vector<unsigned long long>>>(
              streamID, cs.m_stats_pw.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
          ret.m_stats_pw.at(streamID)[type][status] +=
              cs(type, status, false, streamID);
        }
      }
    }
  }
  for (auto iter = cs.m_fail_stats.begin(); iter != cs.m_fail_stats.end();
       ++iter) {
    unsigned long long streamID = iter->first;
    if (ret.m_fail_stats.find(streamID) == ret.m_fail_stats.end()) {
      ret.m_fail_stats.insert(
          std::pair<unsigned long long,
                    std::vector<std::vector<unsigned long long>>>(
              streamID, cs.m_fail_stats.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_RESERVATION_FAIL_STATUS;
             ++status) {
          ret.m_fail_stats.at(streamID)[type][status] +=
              cs(type, status, true, streamID);
        }
      }
    }
  }
  ret.m_cache_port_available_cycles =
      m_cache_port_available_cycles + cs.m_cache_port_available_cycles;
  ret.m_cache_data_port_busy_cycles =
      m_cache_data_port_busy_cycles + cs.m_cache_data_port_busy_cycles;
  ret.m_cache_fill_port_busy_cycles =
      m_cache_fill_port_busy_cycles + cs.m_cache_fill_port_busy_cycles;
  return ret;
}

cache_stats &cache_stats::operator+=(const cache_stats &cs) {
  ///
  /// Overloaded += operator to allow for simple stat accumulation
  ///
  for (auto iter = cs.m_stats.begin(); iter != cs.m_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    if (m_stats.find(streamID) == m_stats.end()) {
      m_stats.insert(std::pair<unsigned long long,
                               std::vector<std::vector<unsigned long long>>>(
          streamID, cs.m_stats.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
          m_stats.at(streamID)[type][status] +=
              cs(type, status, false, streamID);
        }
      }
    }
  }
  for (auto iter = cs.m_stats_pw.begin(); iter != cs.m_stats_pw.end(); ++iter) {
    unsigned long long streamID = iter->first;
    if (m_stats_pw.find(streamID) == m_stats_pw.end()) {
      m_stats_pw.insert(std::pair<unsigned long long,
                                  std::vector<std::vector<unsigned long long>>>(
          streamID, cs.m_stats_pw.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
          m_stats_pw.at(streamID)[type][status] +=
              cs(type, status, false, streamID);
        }
      }
    }
  }
  for (auto iter = cs.m_fail_stats.begin(); iter != cs.m_fail_stats.end();
       ++iter) {
    unsigned long long streamID = iter->first;
    if (m_fail_stats.find(streamID) == m_fail_stats.end()) {
      m_fail_stats.insert(
          std::pair<unsigned long long,
                    std::vector<std::vector<unsigned long long>>>(
              streamID, cs.m_fail_stats.at(streamID)));
    } else {
      for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
        for (unsigned status = 0; status < NUM_CACHE_RESERVATION_FAIL_STATUS;
             ++status) {
          m_fail_stats.at(streamID)[type][status] +=
              cs(type, status, true, streamID);
        }
      }
    }
  }
  m_cache_port_available_cycles += cs.m_cache_port_available_cycles;
  m_cache_data_port_busy_cycles += cs.m_cache_data_port_busy_cycles;
  m_cache_fill_port_busy_cycles += cs.m_cache_fill_port_busy_cycles;
  return *this;
}

void cache_stats::print_stats(FILE *fout, unsigned long long streamID,
                              const char *cache_name) const {
  ///
  /// For a given CUDA stream, print out each non-zero cache statistic for every
  /// memory access type and status "cache_name" defaults to "Cache_stats" when
  /// no argument is provided, otherwise the provided name is used. The printed
  /// format is
  /// "<cache_name>[<request_type>][<request_status>] = <stat_value>"
  /// Specify streamID to be -1 to print every stream.

  std::vector<unsigned> total_access;
  std::string m_cache_name = cache_name;
  for (auto iter = m_stats.begin(); iter != m_stats.end(); ++iter) {
    unsigned long long streamid = iter->first;
    // when streamID is specified, skip stats for all other streams, otherwise,
    // print stats from all streams
    if ((streamID != -1) && (streamid != streamID)) continue;
    total_access.clear();
    total_access.resize(NUM_MEM_ACCESS_TYPE, 0);
    for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
      for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
        fprintf(fout, "\t%s[%s][%s] = %llu\n", m_cache_name.c_str(),
                mem_access_type_str((enum mem_access_type)type),
                cache_request_status_str((enum cache_request_status)status),
                m_stats.at(streamid)[type][status]);

        if (status != RESERVATION_FAIL && status != MSHR_HIT)
          // MSHR_HIT is a special type of SECTOR_MISS
          // so its already included in the SECTOR_MISS
          total_access[type] += m_stats.at(streamid)[type][status];
      }
    }
    for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
      if (total_access[type] > 0)
        fprintf(fout, "\t%s[%s][%s] = %u\n", m_cache_name.c_str(),
                mem_access_type_str((enum mem_access_type)type), "TOTAL_ACCESS",
                total_access[type]);
    }
  }
}

void cache_stats::print_fail_stats(FILE *fout, unsigned long long streamID,
                                   const char *cache_name) const {
  std::string m_cache_name = cache_name;
  for (auto iter = m_fail_stats.begin(); iter != m_fail_stats.end(); ++iter) {
    unsigned long long streamid = iter->first;
    // when streamID is specified, skip stats for all other streams, otherwise,
    // print stats from all streams
    if ((streamID != -1) && (streamid != streamID)) continue;
    for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
      for (unsigned fail = 0; fail < NUM_CACHE_RESERVATION_FAIL_STATUS;
           ++fail) {
        if (m_fail_stats.at(streamid)[type][fail] > 0) {
          fprintf(
              fout, "\t%s[%s][%s] = %llu\n", m_cache_name.c_str(),
              mem_access_type_str((enum mem_access_type)type),
              cache_fail_status_str((enum cache_reservation_fail_reason)fail),
              m_fail_stats.at(streamid)[type][fail]);
        }
      }
    }
  }
}

void cache_sub_stats::print_port_stats(FILE *fout,
                                       const char *cache_name) const {
  float data_port_util = 0.0f;
  if (port_available_cycles > 0) {
    data_port_util = (float)data_port_busy_cycles / port_available_cycles;
  }
  fprintf(fout, "%s_data_port_util = %.3f\n", cache_name, data_port_util);
  float fill_port_util = 0.0f;
  if (port_available_cycles > 0) {
    fill_port_util = (float)fill_port_busy_cycles / port_available_cycles;
  }
  fprintf(fout, "%s_fill_port_util = %.3f\n", cache_name, fill_port_util);
}

unsigned long long cache_stats::get_stats(
    enum mem_access_type *access_type, unsigned num_access_type,
    enum cache_request_status *access_status,
    unsigned num_access_status) const {
  ///
  /// Returns a sum of the stats corresponding to each "access_type" and
  /// "access_status" pair. "access_type" is an array of "num_access_type"
  /// mem_access_types. "access_status" is an array of "num_access_status"
  /// cache_request_statuses.
  ///
  unsigned long long total = 0;
  for (auto iter = m_stats.begin(); iter != m_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    for (unsigned type = 0; type < num_access_type; ++type) {
      for (unsigned status = 0; status < num_access_status; ++status) {
        if (!check_valid((int)access_type[type], (int)access_status[status]))
          assert(0 && "Unknown cache access type or access outcome");
        total += m_stats.at(streamID)[access_type[type]][access_status[status]];
      }
    }
  }
  return total;
}

void cache_stats::get_sub_stats(struct cache_sub_stats &css) const {
  ///
  /// Overwrites "css" with the appropriate statistics from this cache.
  ///
  struct cache_sub_stats t_css;
  t_css.clear();

  for (auto iter = m_stats.begin(); iter != m_stats.end(); ++iter) {
    unsigned long long streamID = iter->first;
    for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
      for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
        if (status == HIT || status == MISS || status == SECTOR_MISS ||
            status == HIT_RESERVED)
          t_css.accesses += m_stats.at(streamID)[type][status];

        if (status == MISS || status == SECTOR_MISS)
          t_css.misses += m_stats.at(streamID)[type][status];

        if (status == HIT_RESERVED)
          t_css.pending_hits += m_stats.at(streamID)[type][status];

        if (status == RESERVATION_FAIL)
          t_css.res_fails += m_stats.at(streamID)[type][status];
      }
    }
  }

  t_css.port_available_cycles = m_cache_port_available_cycles;
  t_css.data_port_busy_cycles = m_cache_data_port_busy_cycles;
  t_css.fill_port_busy_cycles = m_cache_fill_port_busy_cycles;

  css = t_css;
}

void cache_stats::get_sub_stats_pw(struct cache_sub_stats_pw &css) const {
  ///
  /// Overwrites "css" with the appropriate statistics from this cache.
  ///
  struct cache_sub_stats_pw t_css;
  t_css.clear();

  for (auto iter = m_stats_pw.begin(); iter != m_stats_pw.end(); ++iter) {
    unsigned long long streamID = iter->first;
    for (unsigned type = 0; type < NUM_MEM_ACCESS_TYPE; ++type) {
      for (unsigned status = 0; status < NUM_CACHE_REQUEST_STATUS; ++status) {
        if (status == HIT || status == MISS || status == SECTOR_MISS ||
            status == HIT_RESERVED)
          t_css.accesses += m_stats_pw.at(streamID)[type][status];

        if (status == HIT) {
          if (type == GLOBAL_ACC_R || type == CONST_ACC_R ||
              type == INST_ACC_R) {
            t_css.read_hits += m_stats_pw.at(streamID)[type][status];
          } else if (type == GLOBAL_ACC_W) {
            t_css.write_hits += m_stats_pw.at(streamID)[type][status];
          }
        }

        if (status == MISS || status == SECTOR_MISS) {
          if (type == GLOBAL_ACC_R || type == CONST_ACC_R ||
              type == INST_ACC_R) {
            t_css.read_misses += m_stats_pw.at(streamID)[type][status];
          } else if (type == GLOBAL_ACC_W) {
            t_css.write_misses += m_stats_pw.at(streamID)[type][status];
          }
        }

        if (status == HIT_RESERVED) {
          if (type == GLOBAL_ACC_R || type == CONST_ACC_R ||
              type == INST_ACC_R) {
            t_css.read_pending_hits += m_stats_pw.at(streamID)[type][status];
          } else if (type == GLOBAL_ACC_W) {
            t_css.write_pending_hits += m_stats_pw.at(streamID)[type][status];
          }
        }

        if (status == RESERVATION_FAIL) {
          if (type == GLOBAL_ACC_R || type == CONST_ACC_R ||
              type == INST_ACC_R) {
            t_css.read_res_fails += m_stats_pw.at(streamID)[type][status];
          } else if (type == GLOBAL_ACC_W) {
            t_css.write_res_fails += m_stats_pw.at(streamID)[type][status];
          }
        }
      }
    }
  }

  css = t_css;
}

bool cache_stats::check_valid(int type, int status) const {
  ///
  /// Verify a valid access_type/access_status
  ///
  if ((type >= 0) && (type < NUM_MEM_ACCESS_TYPE) && (status >= 0) &&
      (status < NUM_CACHE_REQUEST_STATUS))
    return true;
  else
    return false;
}

bool cache_stats::check_fail_valid(int type, int fail) const {
  ///
  /// Verify a valid access_type/access_status
  ///
  if ((type >= 0) && (type < NUM_MEM_ACCESS_TYPE) && (fail >= 0) &&
      (fail < NUM_CACHE_RESERVATION_FAIL_STATUS))
    return true;
  else
    return false;
}

void cache_stats::sample_cache_port_utility(bool data_port_busy,
                                            bool fill_port_busy) {
  m_cache_port_available_cycles += 1;
  if (data_port_busy) {
    m_cache_data_port_busy_cycles += 1;
  }
  if (fill_port_busy) {
    m_cache_fill_port_busy_cycles += 1;
  }
}

baseline_cache::bandwidth_management::bandwidth_management(cache_config &config)
    : m_config(config) {
  m_data_port_occupied_cycles = 0;
  m_fill_port_occupied_cycles = 0;
}

/// use the data port based on the outcome and events generated by the mem_fetch
/// request
void baseline_cache::bandwidth_management::use_data_port(
    mem_fetch *mf, enum cache_request_status outcome,
    const std::list<cache_event> &events) {
  unsigned data_size = mf->get_data_size();
  unsigned port_width = m_config.m_data_port_width;
  switch (outcome) {
    case HIT: {
      unsigned data_cycles =
          data_size / port_width + ((data_size % port_width > 0) ? 1 : 0);
      m_data_port_occupied_cycles += data_cycles;
    } break;
    case HIT_RESERVED:
    case MISS: {
      // the data array is accessed to read out the entire line for write-back
      // in case of sector cache we need to write bank only the modified sectors
      cache_event ev(WRITE_BACK_REQUEST_SENT);
      if (was_writeback_sent(events, ev)) {
        unsigned data_cycles = ev.m_evicted_block.m_modified_size / port_width;
        m_data_port_occupied_cycles += data_cycles;
      }
    } break;
    case SECTOR_MISS:
    case RESERVATION_FAIL:
      // Does not consume any port bandwidth
      break;
    default:
      assert(0);
      break;
  }
}

/// use the fill port
void baseline_cache::bandwidth_management::use_fill_port(mem_fetch *mf) {
  // assume filling the entire line with the returned request
  unsigned fill_cycles = m_config.get_atom_sz() / m_config.m_data_port_width;
  m_fill_port_occupied_cycles += fill_cycles;
}

/// called every cache cycle to free up the ports
void baseline_cache::bandwidth_management::replenish_port_bandwidth() {
  if (m_data_port_occupied_cycles > 0) {
    m_data_port_occupied_cycles -= 1;
  }
  assert(m_data_port_occupied_cycles >= 0);

  if (m_fill_port_occupied_cycles > 0) {
    m_fill_port_occupied_cycles -= 1;
  }
  assert(m_fill_port_occupied_cycles >= 0);
}

/// query for data port availability
bool baseline_cache::bandwidth_management::data_port_free() const {
  return (m_data_port_occupied_cycles == 0);
}

/// query for fill port availability
bool baseline_cache::bandwidth_management::fill_port_free() const {
  return (m_fill_port_occupied_cycles == 0);
}

/// Sends next request to lower level of memory
void baseline_cache::cycle() {
  mshr_note_cycle(m_name, m_mshrs.num_used(), m_config.m_mshr_entries);
  if (!m_miss_queue.empty()) {
    mem_fetch *mf = m_miss_queue.front();
    if (!m_memport->full(mf->size(), mf->get_is_write())) {
      m_miss_queue.pop_front();
      m_memport->push(mf);
    }
  }
  bool data_port_busy = !m_bandwidth_management.data_port_free();
  bool fill_port_busy = !m_bandwidth_management.fill_port_free();
  m_stats.sample_cache_port_utility(data_port_busy, fill_port_busy);
  m_bandwidth_management.replenish_port_bandwidth();
}

/// Interface for response from lower memory level (model bandwidth restictions
/// in caller)
void baseline_cache::fill(mem_fetch *mf, unsigned time) {
  if (m_config.m5_on()) {  // 計畫 2 M5
    m5_fill(mf, time);
    return;
  }
  mem_fetch *xcrit = mf;  // XSM3：最後回來的 sector（關鍵路徑），延後刪除
  if (m_config.m_mshr_type == SECTOR_ASSOC && cc_sim_served(mf)) {
    // CCSIM：CC 送回的是原請求本身（整條 line），不用等 4 個 sector
  } else if (m_config.m_mshr_type == SECTOR_ASSOC) {
    assert(mf->get_original_mf());
    extra_mf_fields_lookup::iterator e =
        m_extra_mf_fields.find(mf->get_original_mf());
    assert(e != m_extra_mf_fields.end());
    e->second.pending_read--;

    if (e->second.pending_read > 0) {
      // wait for the other requests to come back
      delete mf;
      return;
    } else {
      mf = mf->get_original_mf();
    }
  }

  extra_mf_fields_lookup::iterator e = m_extra_mf_fields.find(mf);
  assert(e != m_extra_mf_fields.end());
  assert(e->second.m_valid);
  mf->set_data_size(e->second.m_data_size);
  mf->set_addr(e->second.m_addr);
  if (m_config.m_alloc_policy == ON_MISS)
    m_tag_array->fill(e->second.m_cache_index, time, mf);
  else if (m_config.m_alloc_policy == ON_FILL) {
    m_tag_array->fill(e->second.m_block_addr, time, mf, mf->is_write());
  } else
    abort();
  bool has_atomic = false;
  lat_note(m_name, e->second.m_block_addr, mf, xcrit, time);
  m_mshrs.mark_ready(e->second.m_block_addr, has_atomic), mshr_note_fill(m_name, e->second.m_block_addr, time);
  ccx_on_fill(m_name, e->second.m_block_addr, time);  // CCX
  cc_sim_on_fill(m_name, m_config, e->second.m_block_addr, mf);  // CCSIM
  if (has_atomic) {
    assert(m_config.m_alloc_policy == ON_MISS);
    cache_block_t *block = m_tag_array->get_block(e->second.m_cache_index);
    if (!block->is_modified_line()) {
      m_tag_array->inc_dirty();
    }
    block->set_status(MODIFIED,
                      mf->get_access_sector_mask());  // mark line as dirty for
                                                      // atomic operation
    block->set_byte_mask(mf);
  }
  m_extra_mf_fields.erase(mf);
  m_bandwidth_management.use_fill_port(mf);
  if (xcrit != mf) delete xcrit;  // XSM3：原本在上面刪除，延後到這裡
}

// 計畫 2 M5：把 mf 改成只要 sectors 的請求送下去（原本的大小、位址、sector mask 存在 extra fields，fill 時還原）
void baseline_cache::m5_send(mem_fetch *mf, new_addr_type mshr_addr,
                             unsigned cache_index,
                             mem_access_sector_mask_t sectors, bool first,
                             unsigned time, std::list<cache_event> &events,
                             bool wa) {
  assert(sectors.any());
  extra_mf_fields x(mshr_addr, mf->get_addr(), cache_index,
                    mf->get_data_size(), m_config);
  x.pending_read = sectors.count();  // L2 會依 sector mask 拆成這麼多個回覆
  x.m5_sectors = sectors;
  x.m5_orig_mask = mf->get_access_sector_mask();
  x.m5_first = first;
  m_extra_mf_fields[mf] = x;
  m_mshrs.m5_inc(mshr_addr);
  g_m5.sectors += sectors.count();
  if (sectors.all()) {  // 和原本完全相同（sector mask 不動，L2 走 128B 的拆法）
    mf->set_data_size(m_config.get_atom_sz());
    mf->set_addr(mshr_addr);
  } else if (sectors.count() == 1) {
    // L2 的 breakdown 對「32B、1 個 sector」直接用原請求，所以位址要是那個 sector 的位址
    unsigned i = 0;
    while (!sectors.test(i)) i++;
    mf->set_data_size(SECTOR_SIZE);
    mf->set_addr(mshr_addr + SECTOR_SIZE * i);
    mf->set_access_sector_mask(sectors);
  } else {  // 2、3 個 sector：L2 依 sector mask 拆，位址是 line 起點
    mf->set_data_size(SECTOR_SIZE * sectors.count());
    mf->set_addr(mshr_addr);
    mf->set_access_sector_mask(sectors);
  }
  m_miss_queue.push_back(mf);
  mf->set_status(m_miss_queue_status, time);
  if (!wa) events.push_back(cache_event(READ_REQUEST_SENT));
}

// 計畫 2 M5：子請求的回覆。一個子請求的 sector 都回來後設 valid；同一個 MSHR entry 的子請求全部回來才放出等待者
void baseline_cache::m5_fill(mem_fetch *mf, unsigned time) {
  mem_fetch *orig = mf->get_original_mf() ? mf->get_original_mf() : mf;
  extra_mf_fields_lookup::iterator e = m_extra_mf_fields.find(orig);
  assert(e != m_extra_mf_fields.end());
  assert(e->second.m_valid && e->second.pending_read > 0);
  e->second.pending_read--;
  if (e->second.pending_read > 0) {
    if (mf != orig) delete mf;  // 等同一個子請求的其他 sector
    return;
  }
  mem_fetch *xcrit = mf;  // 最後回來的 sector（關鍵路徑）
  mf = orig;
  mf->set_data_size(e->second.m_data_size);
  mf->set_addr(e->second.m_addr);
  mf->set_access_sector_mask(e->second.m5_orig_mask);
  cache_block_t *b = m_tag_array->get_block(e->second.m_cache_index);
  if (e->second.m5_first) m_tag_array->fill(e->second.m_cache_index, time, mf);
  b->m5_valid |= e->second.m5_sectors;
  b->m5_pending &= ~e->second.m5_sectors;
  lat_note(m_name, e->second.m_block_addr, mf, xcrit, time);
  if (m_mshrs.m5_dec(e->second.m_block_addr) == 0) {
    bool has_atomic = false;
    m_mshrs.mark_ready(e->second.m_block_addr, has_atomic), mshr_note_fill(m_name, e->second.m_block_addr, time);
    ccx_on_fill(m_name, e->second.m_block_addr, time);  // CCX
    if (has_atomic) {
      if (!b->is_modified_line()) m_tag_array->inc_dirty();
      b->set_status(MODIFIED, mf->get_access_sector_mask());
      b->set_byte_mask(mf);
    }
  }
  m_extra_mf_fields.erase(mf);
  m_bandwidth_management.use_fill_port(mf);
  if (xcrit != mf) delete xcrit;
}

/// Checks if mf is waiting to be filled by lower memory level
bool baseline_cache::waiting_for_fill(mem_fetch *mf) {
  extra_mf_fields_lookup::iterator e = m_extra_mf_fields.find(mf);
  return e != m_extra_mf_fields.end();
}

void baseline_cache::print(FILE *fp, unsigned &accesses,
                           unsigned &misses) const {
  fprintf(fp, "Cache %s:\t", m_name.c_str());
  m_tag_array->print(fp, accesses, misses);
}

void baseline_cache::display_state(FILE *fp) const {
  fprintf(fp, "Cache %s:\n", m_name.c_str());
  m_mshrs.display(fp);
  fprintf(fp, "\n");
}

void baseline_cache::inc_aggregated_stats(cache_request_status status,
                                          cache_request_status cache_status,
                                          mem_fetch *mf,
                                          enum cache_gpu_level level) {
  if (level == L1_GPU_CACHE) {
    m_gpu->aggregated_l1_stats.inc_stats(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l1_stats.select_stats_status(status, cache_status));
  } else if (level == L2_GPU_CACHE) {
    m_gpu->aggregated_l2_stats.inc_stats(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l2_stats.select_stats_status(status, cache_status));
  }
}

void baseline_cache::inc_aggregated_fail_stats(
    cache_request_status status, cache_request_status cache_status,
    mem_fetch *mf, enum cache_gpu_level level) {
  if (level == L1_GPU_CACHE) {
    m_gpu->aggregated_l1_stats.inc_fail_stats(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l1_stats.select_stats_status(status, cache_status));
  } else if (level == L2_GPU_CACHE) {
    m_gpu->aggregated_l2_stats.inc_fail_stats(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l2_stats.select_stats_status(status, cache_status));
  }
}

void baseline_cache::inc_aggregated_stats_pw(cache_request_status status,
                                             cache_request_status cache_status,
                                             mem_fetch *mf,
                                             enum cache_gpu_level level) {
  if (level == L1_GPU_CACHE) {
    m_gpu->aggregated_l1_stats.inc_stats_pw(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l1_stats.select_stats_status(status, cache_status));
  } else if (level == L2_GPU_CACHE) {
    m_gpu->aggregated_l2_stats.inc_stats_pw(
        mf->get_streamID(), mf->get_access_type(),
        m_gpu->aggregated_l2_stats.select_stats_status(status, cache_status));
  }
}

/// Read miss handler without writeback
void baseline_cache::send_read_request(new_addr_type addr,
                                       new_addr_type block_addr,
                                       unsigned cache_index, mem_fetch *mf,
                                       unsigned time, bool &do_miss,
                                       std::list<cache_event> &events,
                                       bool read_only, bool wa) {
  bool wb = false;
  evicted_block_info e;
  send_read_request(addr, block_addr, cache_index, mf, time, do_miss, wb, e,
                    events, read_only, wa);
}

/// Read miss handler. Check MSHR hit or MSHR available
void baseline_cache::send_read_request(new_addr_type addr,
                                       new_addr_type block_addr,
                                       unsigned cache_index, mem_fetch *mf,
                                       unsigned time, bool &do_miss, bool &wb,
                                       evicted_block_info &evicted,
                                       std::list<cache_event> &events,
                                       bool read_only, bool wa) {
  new_addr_type mshr_addr = m_config.mshr_addr(mf->get_addr());
  bool mshr_hit = m_mshrs.probe(mshr_addr);
  bool mshr_avail = !m_mshrs.full(mshr_addr);
  // 計畫 2 M5：line 在（含在途）但缺 sector → 追加請求；line 不在 → 下面原本的新 miss 路徑只抓需要的 sector
  bool m5 = m_config.m5_on() && !mf->get_is_write();
  mem_access_sector_mask_t m5_fetch;
  if (m5) {
    assert(m_config.m_mshr_type == SECTOR_ASSOC &&
           m_config.m_alloc_policy == ON_MISS && !read_only);
    g_m5.mode = m_config.m_m5_mode;
    mem_access_sector_mask_t need = mf->get_access_sector_mask();
    m5_fetch = m_config.m5_fetch_mask(need);
    cache_block_t *b = m_tag_array->get_block(cache_index);
    bool present =
        !b->is_invalid_line() && b->m_tag == m_config.tag(block_addr);
    if (present) {
      bool orphan = b->is_reserved_line() && b->m5_pending.none();
      mem_access_sector_mask_t missing =
          orphan ? m5_fetch : (m5_fetch & ~(b->m5_valid | b->m5_pending));
      if (missing.any() && !(orphan && mshr_hit)) {
        if (mshr_hit && m_mshrs.m5_ready(mshr_addr)) {
          // entry 已回填、正在放出等待者，不能再追加：這次 RF，下個 cycle 重試
          g_m5.addon_ready_rf++;
          (rf_count(m_name, MSHR_MERGE_ENRTY_FAIL),
           xsm_note_rf(m_name, mf->get_addr(), MSHR_MERGE_ENRTY_FAIL)),
              m_stats.inc_fail_stats(mf->get_access_type(),
                                     MSHR_MERGE_ENRTY_FAIL, mf->get_streamID());
          return;
        }
        if (mshr_avail && m_miss_queue.size() < m_config.m_miss_queue_size) {
          m_tag_array->access(block_addr, time, cache_index, wb, evicted, mf);
          m_mshrs.add(mshr_addr, mf), mshr_note_add(m_name, mshr_addr, time, m_mshrs.merged_count(mshr_addr), m_config.m_mshr_max_merge, m_mshrs.num_used(), m_config.m_mshr_entries);
          b->m5_pending |= missing;
          g_m5.addon[missing.count()]++;
          m5_send(mf, mshr_addr, cache_index, missing, orphan, time, events, wa);
          do_miss = true;
        } else {
          g_m5.addon_full_rf++;
          if (!mshr_avail && mshr_hit)
            (rf_count(m_name, MSHR_MERGE_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_MERGE_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_MERGE_ENRTY_FAIL, mf->get_streamID());
          else if (!mshr_avail)
            (rf_count(m_name, MSHR_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_ENRTY_FAIL, mf->get_streamID());
          else
            (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL, mf->get_streamID());
        }
        return;
      }
      // 缺的 sector 都已在途：照原本的 MSHR 合併（下面第一個分支）
      if (!orphan) assert(mshr_hit);
    }
  }
  if (mshr_hit && mshr_avail) {
    if (read_only)
      m_tag_array->access(block_addr, time, cache_index, mf);
    else
      m_tag_array->access(block_addr, time, cache_index, wb, evicted, mf);

    m_mshrs.add(mshr_addr, mf), mshr_note_add(m_name, mshr_addr, time, m_mshrs.merged_count(mshr_addr), m_config.m_mshr_max_merge, m_mshrs.num_used(), m_config.m_mshr_entries);
    m_stats.inc_stats(mf->get_access_type(), MSHR_HIT, mf->get_streamID());
    do_miss = true;

  } else if (!mshr_hit && mshr_avail &&
             (m_miss_queue.size() < m_config.m_miss_queue_size)) {
    // XSM3：配置前看被選中的 line，若仍有效就是被逐出
    if (mshr_is_l1d(m_name) && m_config.m_alloc_policy == ON_MISS) {
      cache_block_t *vb = m_tag_array->get_block(cache_index);
      if (vb->is_valid_line() || vb->is_modified_line()) xsm_note_evict(m_name, vb->m_block_addr);
    }
    x4_note_miss(m_name, m_tag_array, block_addr, mf);  // XSM4
    ccx_on_miss(m_name, block_addr, mf, time);          // CCX
    if (read_only)
      m_tag_array->access(block_addr, time, cache_index, mf);
    else
      m_tag_array->access(block_addr, time, cache_index, wb, evicted, mf);

    m_mshrs.add(mshr_addr, mf), mshr_note_add(m_name, mshr_addr, time, m_mshrs.merged_count(mshr_addr), m_config.m_mshr_max_merge, m_mshrs.num_used(), m_config.m_mshr_entries);
    if (m5) {  // 計畫 2 M5：新配置的 line，只抓需要的 sector
      m_tag_array->get_block(cache_index)->m5_pending = m5_fetch;
      g_m5.fresh[m5_fetch.count()]++;
      m5_send(mf, mshr_addr, cache_index, m5_fetch, true, time, events, wa);
      do_miss = true;
      return;
    }
    m_extra_mf_fields[mf] = extra_mf_fields(
        mshr_addr, mf->get_addr(), cache_index, mf->get_data_size(), m_config);
    mf->set_data_size(m_config.get_atom_sz());
    mf->set_addr(mshr_addr);
    if (!cc_sim_try(m_name, m_config, block_addr, mf, time))  // CCSIM：命中 CC 就不送 L2
      m_miss_queue.push_back(mf);
    mf->set_status(m_miss_queue_status, time);
    if (!wa) events.push_back(cache_event(READ_REQUEST_SENT));

    do_miss = true;
  } else if (mshr_hit && !mshr_avail)
    (rf_count(m_name, MSHR_MERGE_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_MERGE_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_MERGE_ENRTY_FAIL,
                           mf->get_streamID());
  else if (!mshr_hit && !mshr_avail)
    (rf_count(m_name, MSHR_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_ENRTY_FAIL,
                           mf->get_streamID());
  else
    assert(0);
}

/// Sends write request to lower level memory (write or writeback)
void data_cache::send_write_request(mem_fetch *mf, cache_event request,
                                    unsigned time,
                                    std::list<cache_event> &events) {
  events.push_back(request);
  m_miss_queue.push_back(mf);
  mf->set_status(m_miss_queue_status, time);
}

void data_cache::update_m_readable(mem_fetch *mf, unsigned cache_index) {
  cache_block_t *block = m_tag_array->get_block(cache_index);
  for (unsigned i = 0; i < SECTOR_CHUNCK_SIZE; i++) {
    if (mf->get_access_sector_mask().test(i)) {
      bool all_set = true;
      for (unsigned k = i * SECTOR_SIZE; k < (i + 1) * SECTOR_SIZE; k++) {
        // If any bit in the byte mask (within the sector) is not set,
        // the sector is unreadble
        if (!block->get_dirty_byte_mask().test(k)) {
          all_set = false;
          break;
        }
      }
      if (all_set) block->set_m_readable(true, mf->get_access_sector_mask());
    }
  }
}

/****** Write-hit functions (Set by config file) ******/

/// Write-back hit: Mark block as modified
cache_request_status data_cache::wr_hit_wb(new_addr_type addr,
                                           unsigned cache_index, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events,
                                           enum cache_request_status status) {
  new_addr_type block_addr = m_config.block_addr(addr);
  m_tag_array->access(block_addr, time, cache_index, mf);  // update LRU state
  cache_block_t *block = m_tag_array->get_block(cache_index);
  if (!block->is_modified_line()) {
    m_tag_array->inc_dirty();
  }
  block->set_status(MODIFIED, mf->get_access_sector_mask());
  block->set_byte_mask(mf);
  update_m_readable(mf, cache_index);

  return HIT;
}

/// Write-through hit: Directly send request to lower level memory
cache_request_status data_cache::wr_hit_wt(new_addr_type addr,
                                           unsigned cache_index, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events,
                                           enum cache_request_status status) {
  if (miss_queue_full(0)) {
    (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                           mf->get_streamID());
    return RESERVATION_FAIL;  // cannot handle request this cycle
  }

  new_addr_type block_addr = m_config.block_addr(addr);
  m_tag_array->access(block_addr, time, cache_index, mf);  // update LRU state
  cache_block_t *block = m_tag_array->get_block(cache_index);
  if (!block->is_modified_line()) {
    m_tag_array->inc_dirty();
  }
  block->set_status(MODIFIED, mf->get_access_sector_mask());
  block->set_byte_mask(mf);
  update_m_readable(mf, cache_index);

  // generate a write-through
  send_write_request(mf, cache_event(WRITE_REQUEST_SENT), time, events);

  return HIT;
}

/// Write-evict hit: Send request to lower level memory and invalidate
/// corresponding block
cache_request_status data_cache::wr_hit_we(new_addr_type addr,
                                           unsigned cache_index, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events,
                                           enum cache_request_status status) {
  if (miss_queue_full(0)) {
    (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                           mf->get_streamID());
    return RESERVATION_FAIL;  // cannot handle request this cycle
  }

  // generate a write-through/evict
  cache_block_t *block = m_tag_array->get_block(cache_index);
  send_write_request(mf, cache_event(WRITE_REQUEST_SENT), time, events);

  // Invalidate block
  block->set_status(INVALID, mf->get_access_sector_mask());

  return HIT;
}

/// Global write-evict, local write-back: Useful for private caches
enum cache_request_status data_cache::wr_hit_global_we_local_wb(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  bool evict = (mf->get_access_type() ==
                GLOBAL_ACC_W);  // evict a line that hits on global memory write
  if (evict)
    return wr_hit_we(addr, cache_index, mf, time, events,
                     status);  // Write-evict
  else
    return wr_hit_wb(addr, cache_index, mf, time, events,
                     status);  // Write-back
}

/****** Write-miss functions (Set by config file) ******/

/// Write-allocate miss: Send write request to lower level memory
// and send a read request for the same block
enum cache_request_status data_cache::wr_miss_wa_naive(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  new_addr_type block_addr = m_config.block_addr(addr);
  new_addr_type mshr_addr = m_config.mshr_addr(mf->get_addr());

  // Write allocate, maximum 3 requests (write miss, read request, write back
  // request) Conservatively ensure the worst-case request can be handled this
  // cycle
  bool mshr_hit = m_mshrs.probe(mshr_addr);
  bool mshr_avail = !m_mshrs.full(mshr_addr);
  if (miss_queue_full(2) ||
      (!(mshr_hit && mshr_avail) &&
       !(!mshr_hit && mshr_avail &&
         (m_miss_queue.size() < m_config.m_miss_queue_size)))) {
    // check what is the exactly the failure reason
    if (miss_queue_full(2))
      (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                             mf->get_streamID());
    else if (mshr_hit && !mshr_avail)
      (rf_count(m_name, MSHR_MERGE_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_MERGE_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_MERGE_ENRTY_FAIL,
                             mf->get_streamID());
    else if (!mshr_hit && !mshr_avail)
      (rf_count(m_name, MSHR_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_ENRTY_FAIL,
                             mf->get_streamID());
    else
      assert(0);

    return RESERVATION_FAIL;
  }

  send_write_request(mf, cache_event(WRITE_REQUEST_SENT), time, events);
  // Tries to send write allocate request, returns true on success and false on
  // failure
  // if(!send_write_allocate(mf, addr, block_addr, cache_index, time, events))
  //    return RESERVATION_FAIL;

  const mem_access_t *ma =
      new mem_access_t(m_wr_alloc_type, mf->get_addr(), m_config.get_atom_sz(),
                       false,  // Now performing a read
                       mf->get_access_warp_mask(), mf->get_access_byte_mask(),
                       mf->get_access_sector_mask(), m_gpu->gpgpu_ctx);

  mem_fetch *n_mf = new mem_fetch(
      *ma, NULL, mf->get_streamID(), mf->get_ctrl_size(), mf->get_wid(),
      mf->get_sid(), mf->get_tpc(), mf->get_mem_config(),
      m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle);

  bool do_miss = false;
  bool wb = false;
  evicted_block_info evicted;

  // Send read request resulting from write miss
  send_read_request(addr, block_addr, cache_index, n_mf, time, do_miss, wb,
                    evicted, events, false, true);

  events.push_back(cache_event(WRITE_ALLOCATE_SENT));

  if (do_miss) {
    // If evicted block is modified and not a write-through
    // (already modified lower level)
    if (wb && (m_config.m_write_policy != WRITE_THROUGH)) {
      assert(status ==
             MISS);  // SECTOR_MISS and HIT_RESERVED should not send write back
      mem_fetch *wb = m_memfetch_creator->alloc(
          evicted.m_block_addr, m_wrbk_type, mf->get_access_warp_mask(),
          evicted.m_byte_mask, evicted.m_sector_mask, evicted.m_modified_size,
          true, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, -1, -1, -1,
          NULL, mf->get_streamID());
      // the evicted block may have wrong chip id when advanced L2 hashing  is
      // used, so set the right chip address from the original mf
      wb->set_chip(mf->get_tlx_addr().chip);
      wb->set_partition(mf->get_tlx_addr().sub_partition);
      send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, evicted),
                         time, events);
    }
    return MISS;
  }

  return RESERVATION_FAIL;
}

enum cache_request_status data_cache::wr_miss_wa_fetch_on_write(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  new_addr_type block_addr = m_config.block_addr(addr);
  new_addr_type mshr_addr = m_config.mshr_addr(mf->get_addr());

  if (mf->get_access_byte_mask().count() == m_config.get_atom_sz()) {
    // if the request writes to the whole cache line/sector, then, write and set
    // cache line Modified. and no need to send read request to memory or
    // reserve mshr

    if (miss_queue_full(0)) {
      (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                             mf->get_streamID());
      return RESERVATION_FAIL;  // cannot handle request this cycle
    }

    bool wb = false;
    evicted_block_info evicted;

    cache_request_status status =
        m_tag_array->access(block_addr, time, cache_index, wb, evicted, mf);
    assert(status != HIT);
    cache_block_t *block = m_tag_array->get_block(cache_index);
    if (!block->is_modified_line()) {
      m_tag_array->inc_dirty();
    }
    block->set_status(MODIFIED, mf->get_access_sector_mask());
    block->set_byte_mask(mf);
    if (status == HIT_RESERVED)
      block->set_ignore_on_fill(true, mf->get_access_sector_mask());

    if (status != RESERVATION_FAIL) {
      // If evicted block is modified and not a write-through
      // (already modified lower level)
      if (wb && (m_config.m_write_policy != WRITE_THROUGH)) {
        mem_fetch *wb = m_memfetch_creator->alloc(
            evicted.m_block_addr, m_wrbk_type, mf->get_access_warp_mask(),
            evicted.m_byte_mask, evicted.m_sector_mask, evicted.m_modified_size,
            true, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, -1, -1, -1,
            NULL, mf->get_streamID());
        // the evicted block may have wrong chip id when advanced L2 hashing  is
        // used, so set the right chip address from the original mf
        wb->set_chip(mf->get_tlx_addr().chip);
        wb->set_partition(mf->get_tlx_addr().sub_partition);
        send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, evicted),
                           time, events);
      }
      return MISS;
    }
    return RESERVATION_FAIL;
  } else {
    bool mshr_hit = m_mshrs.probe(mshr_addr);
    bool mshr_avail = !m_mshrs.full(mshr_addr);
    if (miss_queue_full(1) ||
        (!(mshr_hit && mshr_avail) &&
         !(!mshr_hit && mshr_avail &&
           (m_miss_queue.size() < m_config.m_miss_queue_size)))) {
      // check what is the exactly the failure reason
      if (miss_queue_full(1))
        (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                               mf->get_streamID());
      else if (mshr_hit && !mshr_avail)
        (rf_count(m_name, MSHR_MERGE_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_MERGE_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_MERGE_ENRTY_FAIL,
                               mf->get_streamID());
      else if (!mshr_hit && !mshr_avail)
        (rf_count(m_name, MSHR_ENRTY_FAIL), xsm_note_rf(m_name, mf->get_addr(), MSHR_ENRTY_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_ENRTY_FAIL,
                               mf->get_streamID());
      else
        assert(0);

      return RESERVATION_FAIL;
    }

    // prevent Write - Read - Write in pending mshr
    // allowing another write will override the value of the first write, and
    // the pending read request will read incorrect result from the second write
    if (m_mshrs.probe(mshr_addr) &&
        m_mshrs.is_read_after_write_pending(mshr_addr) && mf->is_write()) {
      // assert(0);
      (rf_count(m_name, MSHR_RW_PENDING), xsm_note_rf(m_name, mf->get_addr(), MSHR_RW_PENDING)), m_stats.inc_fail_stats(mf->get_access_type(), MSHR_RW_PENDING,
                             mf->get_streamID());
      return RESERVATION_FAIL;
    }

    const mem_access_t *ma = new mem_access_t(
        m_wr_alloc_type, mf->get_addr(), m_config.get_atom_sz(),
        false,  // Now performing a read
        mf->get_access_warp_mask(), mf->get_access_byte_mask(),
        mf->get_access_sector_mask(), m_gpu->gpgpu_ctx);

    mem_fetch *n_mf = new mem_fetch(
        *ma, NULL, mf->get_streamID(), mf->get_ctrl_size(), mf->get_wid(),
        mf->get_sid(), mf->get_tpc(), mf->get_mem_config(),
        m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, NULL, mf);

    new_addr_type block_addr = m_config.block_addr(addr);
    bool do_miss = false;
    bool wb = false;
    evicted_block_info evicted;
    send_read_request(addr, block_addr, cache_index, n_mf, time, do_miss, wb,
                      evicted, events, false, true);

    cache_block_t *block = m_tag_array->get_block(cache_index);
    block->set_modified_on_fill(true, mf->get_access_sector_mask());
    block->set_byte_mask_on_fill(true);

    events.push_back(cache_event(WRITE_ALLOCATE_SENT));

    if (do_miss) {
      // If evicted block is modified and not a write-through
      // (already modified lower level)
      if (wb && (m_config.m_write_policy != WRITE_THROUGH)) {
        mem_fetch *wb = m_memfetch_creator->alloc(
            evicted.m_block_addr, m_wrbk_type, mf->get_access_warp_mask(),
            evicted.m_byte_mask, evicted.m_sector_mask, evicted.m_modified_size,
            true, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, -1, -1, -1,
            NULL, mf->get_streamID());
        // the evicted block may have wrong chip id when advanced L2 hashing  is
        // used, so set the right chip address from the original mf
        wb->set_chip(mf->get_tlx_addr().chip);
        wb->set_partition(mf->get_tlx_addr().sub_partition);
        send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, evicted),
                           time, events);
      }
      return MISS;
    }
    return RESERVATION_FAIL;
  }
}

enum cache_request_status data_cache::wr_miss_wa_lazy_fetch_on_read(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  new_addr_type block_addr = m_config.block_addr(addr);

  // if the request writes to the whole cache line/sector, then, write and set
  // cache line Modified. and no need to send read request to memory or reserve
  // mshr

  if (miss_queue_full(0)) {
    (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                           mf->get_streamID());
    return RESERVATION_FAIL;  // cannot handle request this cycle
  }

  if (m_config.m_write_policy == WRITE_THROUGH) {
    send_write_request(mf, cache_event(WRITE_REQUEST_SENT), time, events);
  }

  bool wb = false;
  evicted_block_info evicted;

  cache_request_status m_status =
      m_tag_array->access(block_addr, time, cache_index, wb, evicted, mf);
  assert(m_status != HIT);
  cache_block_t *block = m_tag_array->get_block(cache_index);
  if (!block->is_modified_line()) {
    m_tag_array->inc_dirty();
  }
  block->set_status(MODIFIED, mf->get_access_sector_mask());
  block->set_byte_mask(mf);
  if (m_status == HIT_RESERVED) {
    block->set_ignore_on_fill(true, mf->get_access_sector_mask());
    block->set_modified_on_fill(true, mf->get_access_sector_mask());
    block->set_byte_mask_on_fill(true);
  }

  if (mf->get_access_byte_mask().count() == m_config.get_atom_sz()) {
    block->set_m_readable(true, mf->get_access_sector_mask());
  } else {
    block->set_m_readable(false, mf->get_access_sector_mask());
    if (m_status == HIT_RESERVED)
      block->set_readable_on_fill(true, mf->get_access_sector_mask());
  }
  update_m_readable(mf, cache_index);

  if (m_status != RESERVATION_FAIL) {
    // If evicted block is modified and not a write-through
    // (already modified lower level)
    if (wb && (m_config.m_write_policy != WRITE_THROUGH)) {
      mem_fetch *wb = m_memfetch_creator->alloc(
          evicted.m_block_addr, m_wrbk_type, mf->get_access_warp_mask(),
          evicted.m_byte_mask, evicted.m_sector_mask, evicted.m_modified_size,
          true, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, -1, -1, -1,
          NULL, mf->get_streamID());
      // the evicted block may have wrong chip id when advanced L2 hashing  is
      // used, so set the right chip address from the original mf
      wb->set_chip(mf->get_tlx_addr().chip);
      wb->set_partition(mf->get_tlx_addr().sub_partition);
      send_write_request(wb, cache_event(WRITE_BACK_REQUEST_SENT, evicted),
                         time, events);
    }
    return MISS;
  }
  return RESERVATION_FAIL;
}

/// No write-allocate miss: Simply send write request to lower level memory
enum cache_request_status data_cache::wr_miss_no_wa(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  if (miss_queue_full(0)) {
    (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                           mf->get_streamID());
    return RESERVATION_FAIL;  // cannot handle request this cycle
  }

  // on miss, generate write through (no write buffering -- too many threads for
  // that)
  send_write_request(mf, cache_event(WRITE_REQUEST_SENT), time, events);

  return MISS;
}

/****** Read hit functions (Set by config file) ******/

/// Baseline read hit: Update LRU status of block.
// Special case for atomic instructions -> Mark block as modified
enum cache_request_status data_cache::rd_hit_base(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  new_addr_type block_addr = m_config.block_addr(addr);
  m_tag_array->access(block_addr, time, cache_index, mf);
  // Atomics treated as global read/write requests - Perform read, mark line as
  // MODIFIED
  if (mf->isatomic()) {
    assert(mf->get_access_type() == GLOBAL_ACC_R);
    cache_block_t *block = m_tag_array->get_block(cache_index);
    if (!block->is_modified_line()) {
      m_tag_array->inc_dirty();
    }
    block->set_status(MODIFIED,
                      mf->get_access_sector_mask());  // mark line as
    block->set_byte_mask(mf);
  }
  return HIT;
}

/****** Read miss functions (Set by config file) ******/

/// Baseline read miss: Send read request to lower level memory,
// perform write-back as necessary
enum cache_request_status data_cache::rd_miss_base(
    new_addr_type addr, unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events, enum cache_request_status status) {
  if (miss_queue_full(1)) {
    // cannot handle request this cycle
    // (might need to generate two requests)
    (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                           mf->get_streamID());
    return RESERVATION_FAIL;
  }

  new_addr_type block_addr = m_config.block_addr(addr);
  bool do_miss = false;
  bool wb = false;
  evicted_block_info evicted;
  send_read_request(addr, block_addr, cache_index, mf, time, do_miss, wb,
                    evicted, events, false, false);

  if (do_miss) {
    // If evicted block is modified and not a write-through
    // (already modified lower level)
    if (wb && (m_config.m_write_policy != WRITE_THROUGH)) {
      mem_fetch *wb = m_memfetch_creator->alloc(
          evicted.m_block_addr, m_wrbk_type, mf->get_access_warp_mask(),
          evicted.m_byte_mask, evicted.m_sector_mask, evicted.m_modified_size,
          true, m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle, -1, -1, -1,
          NULL, mf->get_streamID());
      // the evicted block may have wrong chip id when advanced L2 hashing  is
      // used, so set the right chip address from the original mf
      wb->set_chip(mf->get_tlx_addr().chip);
      wb->set_partition(mf->get_tlx_addr().sub_partition);
      send_write_request(wb, WRITE_BACK_REQUEST_SENT, time, events);
    }
    return MISS;
  }
  return RESERVATION_FAIL;
}

/// Access cache for read_only_cache: returns RESERVATION_FAIL if
// request could not be accepted (for any reason)
enum cache_request_status read_only_cache::access(
    new_addr_type addr, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events) {
  assert(mf->get_data_size() <= m_config.get_atom_sz());
  assert(m_config.m_write_policy == READ_ONLY);
  assert(!mf->get_is_write());
  new_addr_type block_addr = m_config.block_addr(addr);
  unsigned cache_index = (unsigned)-1;
  enum cache_request_status status =
      m_tag_array->probe(block_addr, cache_index, mf, mf->is_write());
  enum cache_request_status cache_status = RESERVATION_FAIL;

  if (status == HIT) {
    cache_status = m_tag_array->access(block_addr, time, cache_index,
                                       mf);  // update LRU state
  } else if (status != RESERVATION_FAIL) {
    if (!miss_queue_full(0)) {
      bool do_miss = false;
      send_read_request(addr, block_addr, cache_index, mf, time, do_miss,
                        events, true, false);
      if (do_miss)
        cache_status = MISS;
      else
        cache_status = RESERVATION_FAIL;
    } else {
      cache_status = RESERVATION_FAIL;
      (rf_count(m_name, MISS_QUEUE_FULL), xsm_note_rf(m_name, mf->get_addr(), MISS_QUEUE_FULL)), m_stats.inc_fail_stats(mf->get_access_type(), MISS_QUEUE_FULL,
                             mf->get_streamID());
    }
  } else {
    (rf_count(m_name, LINE_ALLOC_FAIL), xsm_note_rf(m_name, mf->get_addr(), LINE_ALLOC_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), LINE_ALLOC_FAIL,
                           mf->get_streamID());
  }

  m_stats.inc_stats(mf->get_access_type(),
                    m_stats.select_stats_status(status, cache_status),
                    mf->get_streamID());
  m_stats.inc_stats_pw(mf->get_access_type(),
                       m_stats.select_stats_status(status, cache_status),
                       mf->get_streamID());
  return cache_status;
}

//! A general function that takes the result of a tag_array probe
//  and performs the correspding functions based on the cache configuration
//  The access fucntion calls this function
enum cache_request_status data_cache::process_tag_probe(
    bool wr, enum cache_request_status probe_status, new_addr_type addr,
    unsigned cache_index, mem_fetch *mf, unsigned time,
    std::list<cache_event> &events) {
  // Each function pointer ( m_[rd/wr]_[hit/miss] ) is set in the
  // data_cache constructor to reflect the corresponding cache configuration
  // options. Function pointers were used to avoid many long conditional
  // branches resulting from many cache configuration options.
  cache_request_status access_status = probe_status;
  if (wr) {  // Write
    if (probe_status == HIT) {
      access_status =
          (this->*m_wr_hit)(addr, cache_index, mf, time, events, probe_status);
    } else if ((probe_status != RESERVATION_FAIL) ||
               (probe_status == RESERVATION_FAIL &&
                m_config.m_write_alloc_policy == NO_WRITE_ALLOCATE)) {
      access_status =
          (this->*m_wr_miss)(addr, cache_index, mf, time, events, probe_status);
    } else {
      // the only reason for reservation fail here is LINE_ALLOC_FAIL (i.e all
      // lines are reserved)
      (rf_count(m_name, LINE_ALLOC_FAIL), xsm_note_rf(m_name, mf->get_addr(), LINE_ALLOC_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), LINE_ALLOC_FAIL,
                             mf->get_streamID());
    }
  } else {  // Read
    if (probe_status == HIT) {
      access_status =
          (this->*m_rd_hit)(addr, cache_index, mf, time, events, probe_status);
    } else if (probe_status != RESERVATION_FAIL) {
      access_status =
          (this->*m_rd_miss)(addr, cache_index, mf, time, events, probe_status);
    } else {
      // the only reason for reservation fail here is LINE_ALLOC_FAIL (i.e all
      // lines are reserved)
      (rf_count(m_name, LINE_ALLOC_FAIL), xsm_note_rf(m_name, mf->get_addr(), LINE_ALLOC_FAIL)), m_stats.inc_fail_stats(mf->get_access_type(), LINE_ALLOC_FAIL,
                             mf->get_streamID());
    }
  }

  m_bandwidth_management.use_data_port(mf, access_status, events);
  return access_status;
}

// Both the L1 and L2 currently use the same access function.
// Differentiation between the two caches is done through configuration
// of caching policies.
// Both the L1 and L2 override this function to provide a means of
// performing actions specific to each cache when such actions are implemnted.
enum cache_request_status data_cache::access(new_addr_type addr, mem_fetch *mf,
                                             unsigned time,
                                             std::list<cache_event> &events) {
  assert(mf->get_data_size() <= m_config.get_atom_sz());
  bool wr = mf->get_is_write();
  new_addr_type block_addr = m_config.block_addr(addr);
  unsigned cache_index = (unsigned)-1;
  enum cache_request_status probe_status =
      m_tag_array->probe(block_addr, cache_index, mf, mf->is_write(), true);
  enum cache_request_status access_status =
      process_tag_probe(wr, probe_status, addr, cache_index, mf, time, events);
  x4_note_read(m_name, wr, probe_status, access_status);  // XSM4
  ccx_on_access(m_name, mf, wr, access_status);           // CCX
  cc_sim_on_access(m_name, mf, wr, access_status);        // CCSIM
  m_stats.inc_stats(mf->get_access_type(),
                    m_stats.select_stats_status(probe_status, access_status),
                    mf->get_streamID());
  m_stats.inc_stats_pw(mf->get_access_type(),
                       m_stats.select_stats_status(probe_status, access_status),
                       mf->get_streamID());
  return access_status;
}

/// This is meant to model the first level data cache in Fermi.
/// It is write-evict (global) or write-back (local) at the
/// granularity of individual blocks (Set by GPGPU-Sim configuration file)
/// (the policy used in fermi according to the CUDA manual)
enum cache_request_status l1_cache::access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events) {
  return data_cache::access(addr, mf, time, events);
}

// The l2 cache access function calls the base data_cache access
// implementation.  When the L2 needs to diverge from L1, L2 specific
// changes should be made here.
enum cache_request_status l2_cache::access(new_addr_type addr, mem_fetch *mf,
                                           unsigned time,
                                           std::list<cache_event> &events) {
  return data_cache::access(addr, mf, time, events);
}

/// Access function for tex_cache
/// return values: RESERVATION_FAIL if request could not be accepted
/// otherwise returns HIT_RESERVED or MISS; NOTE: *never* returns HIT
/// since unlike a normal CPU cache, a "HIT" in texture cache does not
/// mean the data is ready (still need to get through fragment fifo)
enum cache_request_status tex_cache::access(new_addr_type addr, mem_fetch *mf,
                                            unsigned time,
                                            std::list<cache_event> &events) {
  if (m_fragment_fifo.full() || m_request_fifo.full() || m_rob.full())
    return RESERVATION_FAIL;

  assert(mf->get_data_size() <= m_config.get_line_sz());

  // at this point, we will accept the request : access tags and immediately
  // allocate line
  new_addr_type block_addr = m_config.block_addr(addr);
  unsigned cache_index = (unsigned)-1;
  enum cache_request_status status =
      m_tags.access(block_addr, time, cache_index, mf);
  enum cache_request_status cache_status = RESERVATION_FAIL;
  assert(status != RESERVATION_FAIL);
  assert(status != HIT_RESERVED);  // as far as tags are concerned: HIT or MISS
  m_fragment_fifo.push(
      fragment_entry(mf, cache_index, status == MISS, mf->get_data_size()));
  if (status == MISS) {
    // we need to send a memory request...
    unsigned rob_index = m_rob.push(rob_entry(cache_index, mf, block_addr));
    m_extra_mf_fields[mf] = extra_mf_fields(rob_index, m_config);
    mf->set_data_size(m_config.get_line_sz());
    m_tags.fill(cache_index, time, mf);  // mark block as valid
    m_request_fifo.push(mf);
    mf->set_status(m_request_queue_status, time);
    events.push_back(cache_event(READ_REQUEST_SENT));
    cache_status = MISS;
  } else {
    // the value *will* *be* in the cache already
    cache_status = HIT_RESERVED;
  }
  m_stats.inc_stats(mf->get_access_type(),
                    m_stats.select_stats_status(status, cache_status),
                    mf->get_streamID());
  m_stats.inc_stats_pw(mf->get_access_type(),
                       m_stats.select_stats_status(status, cache_status),
                       mf->get_streamID());
  return cache_status;
}

void tex_cache::cycle() {
  // send next request to lower level of memory
  // TODO: Use different full() for sst_mem_interface?
  if (!m_request_fifo.empty()) {
    mem_fetch *mf = m_request_fifo.peek();
    if (!m_memport->full(mf->get_ctrl_size(), false)) {
      m_request_fifo.pop();
      m_memport->push(mf);
    }
  }
  // read ready lines from cache
  if (!m_fragment_fifo.empty() && !m_result_fifo.full()) {
    const fragment_entry &e = m_fragment_fifo.peek();
    if (e.m_miss) {
      // check head of reorder buffer to see if data is back from memory
      unsigned rob_index = m_rob.next_pop_index();
      const rob_entry &r = m_rob.peek(rob_index);
      assert(r.m_request == e.m_request);
      // assert( r.m_block_addr == m_config.block_addr(e.m_request->get_addr())
      // );
      if (r.m_ready) {
        assert(r.m_index == e.m_cache_index);
        m_cache[r.m_index].m_valid = true;
        m_cache[r.m_index].m_block_addr = r.m_block_addr;
        m_result_fifo.push(e.m_request);
        m_rob.pop();
        m_fragment_fifo.pop();
      }
    } else {
      // hit:
      assert(m_cache[e.m_cache_index].m_valid);
      assert(m_cache[e.m_cache_index].m_block_addr ==
             m_config.block_addr(e.m_request->get_addr()));
      m_result_fifo.push(e.m_request);
      m_fragment_fifo.pop();
    }
  }
}

/// Place returning cache block into reorder buffer
void tex_cache::fill(mem_fetch *mf, unsigned time) {
  if (m_config.m_mshr_type == SECTOR_TEX_FIFO) {
    assert(mf->get_original_mf());
    extra_mf_fields_lookup::iterator e =
        m_extra_mf_fields.find(mf->get_original_mf());
    assert(e != m_extra_mf_fields.end());
    e->second.pending_read--;

    if (e->second.pending_read > 0) {
      // wait for the other requests to come back
      delete mf;
      return;
    } else {
      mem_fetch *temp = mf;
      mf = mf->get_original_mf();
      delete temp;
    }
  }

  extra_mf_fields_lookup::iterator e = m_extra_mf_fields.find(mf);
  assert(e != m_extra_mf_fields.end());
  assert(e->second.m_valid);
  assert(!m_rob.empty());
  mf->set_status(m_rob_status, time);

  unsigned rob_index = e->second.m_rob_index;
  rob_entry &r = m_rob.peek(rob_index);
  assert(!r.m_ready);
  r.m_ready = true;
  r.m_time = time;
  assert(r.m_block_addr == m_config.block_addr(mf->get_addr()));
}

void tex_cache::display_state(FILE *fp) const {
  fprintf(fp, "%s (texture cache) state:\n", m_name.c_str());
  fprintf(fp, "fragment fifo entries  = %u / %u\n", m_fragment_fifo.size(),
          m_fragment_fifo.capacity());
  fprintf(fp, "reorder buffer entries = %u / %u\n", m_rob.size(),
          m_rob.capacity());
  fprintf(fp, "request fifo entries   = %u / %u\n", m_request_fifo.size(),
          m_request_fifo.capacity());
  if (!m_rob.empty()) fprintf(fp, "reorder buffer contents:\n");
  for (int n = m_rob.size() - 1; n >= 0; n--) {
    unsigned index = (m_rob.next_pop_index() + n) % m_rob.capacity();
    const rob_entry &r = m_rob.peek(index);
    fprintf(fp, "tex rob[%3d] : %s ", index,
            (r.m_ready ? "ready  " : "pending"));
    if (r.m_ready)
      fprintf(fp, "@%6u", r.m_time);
    else
      fprintf(fp, "       ");
    fprintf(fp, "[idx=%4u]", r.m_index);
    r.m_request->print(fp, false);
  }
  if (!m_fragment_fifo.empty()) {
    fprintf(fp, "fragment fifo (oldest) :");
    fragment_entry &f = m_fragment_fifo.peek();
    fprintf(fp, "%s:          ", f.m_miss ? "miss" : "hit ");
    f.m_request->print(fp, false);
  }
}
/******************************************************************************************************************************************/
