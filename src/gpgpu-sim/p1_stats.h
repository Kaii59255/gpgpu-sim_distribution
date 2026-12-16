// 計畫 2 Phase I 量測（instrumentation，只記錄、不影響模擬）
// 規格：研究倉庫 plan2/PROGRESS.md 第 9 節。輸出：每個 kernel 結束時印 P1_* 行。
//   P0-a：L1D 與 L2 的 line instance（合併數與 fill 後再使用、空間利用、warp 歸屬）
//   P0-b：L1D miss 的延遲拆成網路／ROP／L2／DRAM／輸出等待／SM 端佇列，封包大小與 flit 數
#ifndef P1_STATS_H
#define P1_STATS_H

#include <string>

class mem_fetch;
class tag_array;
class dram_req_t;

// ---- warp／CTA 身分（shader.cc 的 init_warps 呼叫）----
unsigned long long p1_new_cta();  // 每次有 CTA 發到 SM 時取一個全域唯一的序號
void p1_warp_init(unsigned sid, unsigned wid, unsigned dyn_wid,
                  unsigned long long cta_serial);
// mem_fetch 建立時查目前這個 warp slot 的身分；ok=false 表示查不到
void p1_lookup_warp(unsigned sid, unsigned wid, unsigned &dyn,
                    unsigned long long &cta, bool &ok);

// ---- cache（gpu-cache.cc 呼叫；只處理名稱以 L1D、L2 開頭的 cache）----
struct p1_snap_t {
  bool use;               // 這個 cache 有沒有在追蹤、idx 是否有效
  bool occ;               // 存取前這條 line 是否被占用（不是全部 INVALID）
  unsigned long long blk;  // 存取前這條 line 的 block 位址
};
// data_cache::access 在 process_tag_probe 前後各呼叫一次
void p1_access_before(const std::string &name, tag_array *ta, unsigned idx,
                      p1_snap_t &s);
void p1_access_after(const std::string &name, tag_array *ta, unsigned idx,
                     const p1_snap_t &s, mem_fetch *mf, bool wr, int probe,
                     int acc, unsigned long long blk, unsigned long long time);
// baseline_cache::fill：資料回到 cache（bytes = 這次回來的 bytes）
void p1_fill(const std::string &name, tag_array *ta, unsigned idx,
             unsigned long long blk, unsigned long long time, unsigned bytes);
// baseline_cache::force_tag_access：cudaMemcpy 直接把資料填進 L2（表 4.1 開了 -gpgpu_perf_sim_memcpy）
void p1_memcpy_after(const std::string &name, tag_array *ta, unsigned idx,
                     const p1_snap_t &s, unsigned long long blk,
                     unsigned long long time);
// tag_array::invalidate（整個清空）與 tag_array::flush（只清 modified 的 line）
void p1_invalidate_all(tag_array *ta);
void p1_invalidate_line(tag_array *ta, unsigned idx);

// ---- P0-b ----
// gpu-cache.cc 的 lat_note：L1D entry 回填時，各狀態第一次進入的時間
//   cls：0 L2 命中、1 併入 L2 未完成的 miss、2 到 DRAM
void p1_lat(int cls, unsigned long long A, unsigned long long Q,
            unsigned long long P, unsigned long long I, unsigned long long D,
            unsigned long long R, unsigned long long H, unsigned long long S,
            unsigned long long C, unsigned long long T);
// 封包送進 ICNT 時：dir 0 = SM→L2（shader.cc），1 = L2→SM（gpu-sim.cc）
void p1_packet(int dir, mem_fetch *mf, unsigned bytes, unsigned flits);

// ---- Phase I-c：RF 當下情境（行首 P1R_；規格見研究倉庫 plan2/PROGRESS.md 第 11 節）----
// RF 當下 cache 的狀態（只有 RF 時才需要填）
struct p1r_ctx_t {
  unsigned mshr_used, mshr_cap;  // 使用中的 MSHR entry、上限
  unsigned mq, mq_cap;           // miss queue 長度、上限
  unsigned set, assoc;           // 目標 set、路數（line 配置失敗時看整個 set）
  unsigned tgt_merge;            // 目標 block 已有 MSHR entry 時，它已合併的請求數（沒有 = 0）
};
// data_cache::access 結束時呼叫（每次存取，含 RF）；rf_reason = 這次 RF 的原因（非 RF 為 -1）
void p1r_access(const std::string &name, tag_array *ta, mem_fetch *mf, bool rf,
                int rf_reason, const p1r_ctx_t &ctx, unsigned long long time);
// baseline_cache::cycle：這個 cycle 的 miss queue 長度、下游（memport）是否擋住、MSHR 占用
void p1r_cycle(const std::string &name, tag_array *ta, unsigned mq,
               unsigned mq_cap, bool blocked, unsigned mshr_used,
               unsigned mshr_cap);

// ---- Phase I-d：DRAM trace（行首 P1D_；規格見研究倉庫 plan2/PROGRESS.md 11.5）----
// 時間一律用 core cycle。ch = DRAM channel（dram_t::id），nbk = 每個 channel 的 bank 數
void p1d_arrive(unsigned ch, unsigned nbk, dram_req_t *r, unsigned long long now);  // dram_t::push
// 排程挑中（交給 bank）：active/cur_row = 當下 bank 的 row 狀態
void p1d_sched(unsigned ch, unsigned nbk, dram_req_t *r, bool active,
               unsigned cur_row, unsigned long long now);
void p1d_done(unsigned ch, dram_req_t *r, unsigned long long now);  // 資料傳完
void p1d_cycle(unsigned ch, unsigned pending, unsigned cap);  // 每個 DRAM cycle 的排程 queue 長度
// ---- Phase I-h：row 連續／切換的時間差（行首 P1DR；規格見研究倉庫 plan2/PROGRESS.md 11.13）----
// dram_t::cycle 發完命令後每個 DRAM cycle 呼叫：各狀態的 bank 數（切換中／發出 column 命令／row 對了在等時序／沒有請求）
void p1dr_bank_cycle(unsigned sw, unsigned col, unsigned wait, unsigned idle);
// FR-FCFS 換 row 時（只在 -p1_dram_rowsort 開啟時）：aged = 最舊的請求超過上限；differs = 挑的 row 不是最舊請求的
void p1dr_sort(bool aged, bool differs);

// ---- Phase I-f：DRAM 排程狀態（行首 P1DS；規格見研究倉庫 plan2/PROGRESS.md 11.10 做法二）----
// dram_t::cycle 排程後每個 DRAM cycle 呼叫：fifo = FCFS；q = queue 裡的請求數；busy = 有 mrq 的 bank 數；
// disp = 這個 cycle 派出的請求數（排程後 − 排程前忙的 bank 數，正常是 0 或 1）；
// ready_idle = 閒著、queue 裡有請求要去它的 bank 數；full = dram_t::full(false)
void p1ds_cycle(unsigned ch, unsigned nbk, bool fifo, unsigned q, unsigned busy,
                int disp, unsigned ready_idle, bool full);

// ---- Phase I-e：router buffer（行首 P1N_；實作在 intersim2/interconnect_interface.cpp，規格見 plan2/PROGRESS.md 11.7）----
void p1n_print(bool final_block);  // 印出這一段的 P1N_* 並清除

// ---- Phase I-g：memory partition 阻塞（行首 P1M_；六種阻塞依 Dublish et al. 的分類）----
// 每個 L2 sub-partition 每個 L2 cycle 呼叫 p1m_sp_cycle（cache_cycle 結尾），flags 是這個 cycle 發生的阻塞：
enum p1m_kind { P1M_IN = 1, P1M_OUT = 2, P1M_TODRAM = 4, P1M_PORT = 8, P1M_RF = 16, P1M_FILLPORT = 32 };
void p1m_in_blocked(unsigned sp);                  // gpu-sim.cc：icnt 有封包要進這個 sub-partition，但 ICNT→L2 queue 放不下
void p1m_sp_cycle(unsigned sp, unsigned flags);     // l2cache.cc memory_sub_partition::cache_cycle 結尾
void p1m_dram_cycle(bool return_blocked);           // l2cache.cc memory_partition_unit::dram_cycle：DRAM 回傳被 DRAM→L2 queue 擋住

// ---- 每個 kernel 結束（gpu-sim.cc 的 print_stats）----
void p1_kernel_end(const std::string &names, const std::string &uids,
                   unsigned long long kernel_cycles);

#endif
