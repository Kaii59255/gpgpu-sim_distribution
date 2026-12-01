// 計畫 2 Phase I 量測（instrumentation，只記錄、不影響模擬）
// 規格：研究倉庫 plan2/PROGRESS.md 第 9 節。輸出：每個 kernel 結束時印 P1_* 行。
//   P0-a：L1D 與 L2 的 line instance（合併數與 fill 後再使用、空間利用、warp 歸屬）
//   P0-b：L1D miss 的延遲拆成網路／ROP／L2／DRAM／輸出等待／SM 端佇列，封包大小與 flit 數
#ifndef P1_STATS_H
#define P1_STATS_H

#include <string>

class mem_fetch;
class tag_array;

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

// ---- 每個 kernel 結束（gpu-sim.cc 的 print_stats）----
void p1_kernel_end(const std::string &names, const std::string &uids,
                   unsigned long long kernel_cycles);

#endif
