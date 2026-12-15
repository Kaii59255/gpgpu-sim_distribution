// Copyright (c) 2009-2013, Tor M. Aamodt, Dongdong Li, Ali Bakhoda
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice, this
// list of conditions and the following disclaimer in the documentation and/or
// other materials provided with the distribution.
// Neither the name of The University of British Columbia nor the names of its
// contributors may be used to endorse or promote products derived from this
// software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <utility>
#include <algorithm>

#include "interconnect_interface.hpp"
#include "routefunc.hpp"
#include "globals.hpp"
#include "trafficmanager.hpp"
#include "power_module.hpp"
#include "mem_fetch.h"
#include "flit.hpp"
#include "gputrafficmanager.hpp"
#include "booksim.hpp"
#include "intersim_config.hpp"
#include "network.hpp"
#include "trace.h"
#include <set>
#include "iq_router.hpp"
#include "buffer.hpp"
#include "buffer_state.hpp"
#include "vc.hpp"
#include "p1_stats.h"

InterconnectInterface* InterconnectInterface::New(const char* const config_file)
{
  if (! config_file ) {
    cout << "Interconnect Requires a configfile" << endl;
    exit (-1);
  }
  InterconnectInterface* icnt_interface = new InterconnectInterface();
  icnt_interface->_icnt_config = new IntersimConfig();
  icnt_interface->_icnt_config->ParseFile(config_file);

  return icnt_interface;
}

InterconnectInterface::InterconnectInterface()
{

}

InterconnectInterface::~InterconnectInterface()
{
  for (int i=0; i<_subnets; ++i) {
    ///Power analysis
    if(_icnt_config->GetInt("sim_power") > 0){
      Power_Module pnet(_net[i], *_icnt_config);
      pnet.run();
    }
    delete _net[i];
  }

  delete _traffic_manager;
  _traffic_manager = NULL;
  delete _icnt_config;
}

void InterconnectInterface::CreateInterconnect(unsigned n_shader, unsigned n_mem)
{
  _n_shader = n_shader;
  _n_mem = n_mem;

  InitializeRoutingMap(*_icnt_config);

  gPrintActivity = (_icnt_config->GetInt("print_activity") > 0);
  gTrace = (_icnt_config->GetInt("viewer_trace") > 0);

  string watch_out_file = _icnt_config->GetStr( "watch_out" );
  if(watch_out_file == "") {
    gWatchOut = NULL;
  } else if(watch_out_file == "-") {
    gWatchOut = &cout;
  } else {
    gWatchOut = new ofstream(watch_out_file.c_str());
  }

  _subnets = _icnt_config->GetInt("subnets");
  assert(_subnets);

  /*To include a new network, must register the network here
   *add an else if statement with the name of the network
   */
  _net.resize(_subnets);
  for (int i = 0; i < _subnets; ++i) {
    ostringstream name;
    name << "network_" << i;
    _net[i] = Network::New( *_icnt_config, name.str() );
  }

  assert(_icnt_config->GetStr("sim_type") == "gpgpusim");
  _traffic_manager = static_cast<GPUTrafficManager*>(TrafficManager::New( *_icnt_config, _net )) ;

  _flit_size = _icnt_config->GetInt( "flit_size" );

  // Config for interface buffers
  if (_icnt_config->GetInt("ejection_buffer_size")) {
    _ejection_buffer_capacity = _icnt_config->GetInt( "ejection_buffer_size" ) ;
  } else {
    _ejection_buffer_capacity = _icnt_config->GetInt( "vc_buf_size" );
  }

  _boundary_buffer_capacity = _icnt_config->GetInt( "boundary_buffer_size" ) ;
  assert(_boundary_buffer_capacity);
  if (_icnt_config->GetInt("input_buffer_size")) {
    _input_buffer_capacity = _icnt_config->GetInt("input_buffer_size");
  } else {
    _input_buffer_capacity = 9;
  }
  _vcs = _icnt_config->GetInt("num_vcs");

  _CreateBuffer();
  _CreateNodeMap(_n_shader, _n_mem, _traffic_manager->_nodes, _icnt_config->GetInt("use_map"));
}

void InterconnectInterface::Init()
{
  _traffic_manager->Init();
  // TODO: Should we init _round_robin_turn?
  //       _boundary_buffer, _ejection_buffer and _ejected_flit_queue should be cleared
}

void InterconnectInterface::Push(unsigned input_deviceID, unsigned output_deviceID, void *data, unsigned int size)
{
  // it should have free buffer
  assert(HasBuffer(input_deviceID, size));

  DPRINTF(INTERCONNECT, "Sent %d bytes from %d to %d", size, input_deviceID, output_deviceID);
  
  int output_icntID = _node_map[output_deviceID];
  int input_icntID = _node_map[input_deviceID];

#if 0
  cout<<"Call interconnect push input: "<<input<<" output: "<<output<<endl;
#endif

  //TODO: move to _IssuePacket
  //TODO: create a Inject and wrap _IssuePacket and _GeneratePacket
  unsigned int n_flits = size / _flit_size + ((size % _flit_size)? 1:0);
  int subnet;
  if (_subnets == 1) {
    subnet = 0;
  } else {
    if (input_deviceID < _n_shader ) {
      subnet = 0;
    } else {
      subnet = 1;
    }
  }

  //TODO: Remove mem_fetch to reduce dependency
  Flit::FlitType packet_type;
  mem_fetch* mf = static_cast<mem_fetch*>(data);

  switch (mf->get_type()) {
    case READ_REQUEST:  packet_type = Flit::READ_REQUEST   ;break;
    case WRITE_REQUEST: packet_type = Flit::WRITE_REQUEST  ;break;
    case READ_REPLY:    packet_type = Flit::READ_REPLY     ;break;
    case WRITE_ACK:     packet_type = Flit::WRITE_REPLY    ;break;
    default:
    	{
    		cout<<"Type "<<mf->get_type()<<" is undefined!"<<endl;
    		assert (0 && "Type is undefined");
    	}
  }

  //TODO: _include_queuing ?
  _traffic_manager->_GeneratePacket( input_icntID, -1, 0 /*class*/, _traffic_manager->_time, subnet, n_flits, packet_type, data, output_icntID);

#if DOUB
  cout <<"Traffic[" << subnet << "] (mapped) sending form "<< input_icntID << " to " << output_icntID << endl;
#endif
//  }
}

// 計畫 2 P1M：只讀，不改 round-robin 狀態
bool InterconnectInterface::HasPacketFor(unsigned deviceID) const
{
  int icntID = _node_map.find(deviceID)->second;
  int subnet = deviceID < _n_shader ? 1 : 0;
  for (int vc = 0; vc < _vcs; vc++)
    if (_boundary_buffer[subnet][icntID][vc].HasPacket()) return true;
  return false;
}

void* InterconnectInterface::Pop(unsigned deviceID)
{
  int icntID = _node_map[deviceID];
#if 0
  cout<<"Call interconnect POP  " << output<<endl;
#endif

  void* data = NULL;

  // 0-_n_shader-1 indicates reply(network 1), otherwise request(network 0)
  int subnet = 0;
  if (deviceID < _n_shader)
    subnet = 1;

  int turn = _round_robin_turn[subnet][icntID];
  for (int vc=0;(vc<_vcs) && (data==NULL);vc++) {
    if (_boundary_buffer[subnet][icntID][turn].HasPacket()) {
      data = _boundary_buffer[subnet][icntID][turn].PopPacket();
    }
    turn++;
    if (turn == _vcs) turn = 0;
  }
  if (data) {
    _round_robin_turn[subnet][icntID] = turn;
  }

  return data;

}

void InterconnectInterface::Advance()
{
  _P1NBefore();  // 計畫 2 Phase I-e：只讀記錄，不影響模擬
  _traffic_manager->_Step();
  _P1NAfter();
}

bool InterconnectInterface::Busy() const
{
  bool busy = !_traffic_manager->_total_in_flight_flits[0].empty();
  if (!busy) {
    for (int s = 0; s < _subnets; ++s) {
      for (unsigned n = 0; n < _n_shader+_n_mem; ++n) {
        //FIXME: if this cannot make sure _partial_packets is empty
        assert(_traffic_manager->_input_queue[s][n][0].empty());
      }
    }
  }
  else
    return true;
  for (int s = 0; s < _subnets; ++s) {
    for (unsigned n=0; n < (_n_shader+_n_mem); ++n) {
      for (int vc=0; vc<_vcs; ++vc) {
        if (_boundary_buffer[s][n][vc].HasPacket() ) {
          return true;
        }
      }
    }
  }
  return false;
}

bool InterconnectInterface::HasBuffer(unsigned deviceID, unsigned int size) const
{
  bool has_buffer = false;
  unsigned int n_flits = size / _flit_size + ((size % _flit_size)? 1:0);
  int icntID = _node_map.find(deviceID)->second;

  has_buffer = _traffic_manager->_input_queue[0][icntID][0].size() +n_flits <= _input_buffer_capacity;

  if ((_subnets>1) && deviceID >= _n_shader) // deviceID is memory node
    has_buffer = _traffic_manager->_input_queue[1][icntID][0].size() +n_flits <= _input_buffer_capacity;

  return has_buffer;
}

void InterconnectInterface::DisplayStats() const
{
  _traffic_manager->UpdateStats();
  _traffic_manager->DisplayStats();
}

unsigned InterconnectInterface::GetFlitSize() const
{
  return _flit_size;
}

void InterconnectInterface::DisplayOverallStats() const
{
  // hack: booksim2 use _drain_time and calculate delta time based on it, but we don't, change this if you have a better idea
  _traffic_manager->_drain_time = _traffic_manager->_time;
  // hack: also _total_sims equals to number of kernel calls
  _traffic_manager->_total_sims += 1;

  _traffic_manager->_UpdateOverallStats();
  _traffic_manager->DisplayOverallStats();
  if(_traffic_manager->_print_csv_results) {
    _traffic_manager->DisplayOverallStatsCSV();
  }
}

void InterconnectInterface::DisplayState(FILE *fp) const
{
  fprintf(fp, "GPGPU-Sim uArch: ICNT:Display State: Under implementation\n");
//  fprintf(fp,"GPGPU-Sim uArch: interconnect busy state\n");

//  for (unsigned i=0; i<net_c;i++) {
//    if (traffic[i]->_measured_in_flight)
//      fprintf(fp,"   Network %u has %u _measured_in_flight\n", i, traffic[i]->_measured_in_flight );
//  }
//
//  for (unsigned i=0 ;i<(_n_shader+_n_mem);i++ ) {
//    if( !traffic[0]->_partial_packets[i] [0].empty() )
//      fprintf(fp,"   Network 0 has nonempty _partial_packets[%u][0]\n", i);
//    if ( doub_net && !traffic[1]->_partial_packets[i] [0].empty() )
//      fprintf(fp,"   Network 1 has nonempty _partial_packets[%u][0]\n", i);
//    for (unsigned j=0;j<g_num_vcs;j++ ) {
//      if( !ejection_buf[i][j].empty() )
//        fprintf(fp,"   ejection_buf[%u][%u] is non-empty\n", i, j);
//      if( clock_boundary_buf[i][j].has_packet() )
//        fprintf(fp,"   clock_boundary_buf[%u][%u] has packet\n", i, j );
//    }
//  }
}

void InterconnectInterface::Transfer2BoundaryBuffer(int subnet, int output)
{
  Flit* flit;
  int vc;
  for (vc=0; vc<_vcs;vc++) {

    if ( !_ejection_buffer[subnet][output][vc].empty() && _boundary_buffer[subnet][output][vc].Size() < _boundary_buffer_capacity ) {
      flit = _ejection_buffer[subnet][output][vc].front();
      assert(flit);

      _ejection_buffer[subnet][output][vc].pop();
      _boundary_buffer[subnet][output][vc].PushFlitData( flit->data, flit->tail);

      _ejected_flit_queue[subnet][output].push(flit); //indicate this flit is already popped from ejection buffer and ready for credit return

      if ( flit->head ) {
        assert (flit->dest == output);
      }
    }
  }
}

void InterconnectInterface::WriteOutBuffer(int subnet, int output_icntID, Flit*  flit )
{
  int vc = flit->vc;
  assert (_ejection_buffer[subnet][output_icntID][vc].size() < _ejection_buffer_capacity);
  _ejection_buffer[subnet][output_icntID][vc].push(flit);
}

int InterconnectInterface::GetIcntTime() const
{
  return _traffic_manager->getTime();
}

Stats* InterconnectInterface::GetIcntStats(const string &name) const
{
  return _traffic_manager->getStats(name);
}

Flit* InterconnectInterface::GetEjectedFlit(int subnet, int node)
{
  Flit* flit = NULL;
  if (!_ejected_flit_queue[subnet][node].empty()) {
    flit = _ejected_flit_queue[subnet][node].front();
    _ejected_flit_queue[subnet][node].pop();
  }
  return flit;
}

void InterconnectInterface::_CreateBuffer()
{
  unsigned nodes = _net[0]->NumNodes();

  _boundary_buffer.resize(_subnets);
  _ejection_buffer.resize(_subnets);
  _round_robin_turn.resize(_subnets);
  _ejected_flit_queue.resize(_subnets);

  for (int subnet = 0; subnet < _subnets; ++subnet) {
    _ejection_buffer[subnet].resize(nodes);
    _boundary_buffer[subnet].resize(nodes);
    _round_robin_turn[subnet].resize(nodes);
    _ejected_flit_queue[subnet].resize(nodes);

    for (unsigned node=0;node < nodes;++node){
      _ejection_buffer[subnet][node].resize(_vcs);
      _boundary_buffer[subnet][node].resize(_vcs);
    }
  }
}

void InterconnectInterface::_CreateNodeMap(unsigned n_shader, unsigned n_mem, unsigned n_node, int use_map)
{
  if (use_map) {
    // The (<SM, Memory>, Memory Location Vector) map
    map<pair<unsigned,unsigned>, vector<unsigned> > preset_memory_map;

    // preset memory and shader map, optimized for mesh
    // good for 8 SMs and 8 memory ports, the map is as follows:
    // +--+--+--+--+
    // |C0|M0|C1|M1|
    // +--+--+--+--+
    // |M2|C2|M3|C3|
    // +--+--+--+--+
    // |C4|M4|C5|M5|
    // +--+--+--+--+
    // |M6|C6|M7|C7|
    // +--+--+--+--+
    {
      unsigned memory_node[] = {1, 3, 4, 6, 9, 11, 12, 14};
      preset_memory_map[make_pair(8,8)] = vector<unsigned>(memory_node, memory_node+8);
    }

    // good for 28 SMs and 8 memory ports
    {
      unsigned memory_node[] = {3, 7, 10, 12, 23, 25, 28, 32};
      preset_memory_map[make_pair(28,8)] = vector<unsigned>(memory_node, memory_node+8);
    }

    // good for 56 SMs and 8 memory cores
    {
      unsigned memory_node[] = {3, 15, 17, 29, 36, 47, 49, 61};
      preset_memory_map[make_pair(56,8)] = vector<unsigned>(memory_node, memory_node+sizeof(memory_node)/sizeof(unsigned));
    }

    // good for 110 SMs and 11 memory cores
    {
      unsigned memory_node[] = {12, 20, 25, 28, 57, 60, 63, 92, 95,100,108};
      preset_memory_map[make_pair(110, 11)] = vector<unsigned>(memory_node, memory_node+sizeof(memory_node)/sizeof(unsigned));
    }
    const vector<int> config_memory_node(_icnt_config->GetIntArray("memory_node_map"));
    if (!config_memory_node.empty()) {
      if (config_memory_node.size() != _n_mem) {
        cerr << "Number of memory nodes in memory_node_map should equal to memory ports" << endl;
        assert( config_memory_node.size() == _n_mem);
      }
      vector<unsigned> t_memory_node(config_memory_node.size());
      copy(config_memory_node.begin(), config_memory_node.end(), t_memory_node.begin());
      preset_memory_map[make_pair(_n_shader, _n_mem)] = t_memory_node;
    }
    
    const vector<unsigned> &memory_node = preset_memory_map[make_pair(_n_shader, _n_mem)];
    if (memory_node.empty()) {
      cerr<<"ERROR!!! NO MAPPING IMPLEMENTED YET FOR THIS CONFIG"<<endl;
      assert(0);
    }

    // create node map
    unsigned next_node = 0;
    unsigned memory_node_index = 0;
    for (unsigned i = 0; i < n_shader; ++i) {
      while (next_node == memory_node[memory_node_index]) {
        next_node += 1;
        memory_node_index += 1;
      }
      _node_map[i] = next_node;
      next_node += 1;
    }
    for (unsigned i = n_shader; i < n_shader+n_mem; ++i) {
      _node_map[i] = memory_node[i-n_shader];
    }
  } else { //not use preset map
    for (unsigned i=0;i<n_node;i++) {
      _node_map[i]=i;
    }
  }

  for (unsigned i = 0; i < n_node ; i++) {
    for (unsigned j = 0; j< n_node ; j++) {
      if ( _node_map[j] == i ) {
        _reverse_node_map[i]=j;
        break;
      }
    }
  }

  //FIXME: should compatible with non-square number
  _DisplayMap((int) sqrt(n_node), n_node);

}

void InterconnectInterface::_DisplayMap(int dim,int count)
{
  cout << "GPGPU-Sim uArch: interconnect node map (shaderID+MemID to icntID)" << endl;
  cout << "GPGPU-Sim uArch: Memory nodes ID start from index: " << _n_shader << endl;
  cout << "GPGPU-Sim uArch: ";
  for (int i = 0;i < count; i++) {
    cout << setw(4) << _node_map[i];
    if ((i+1)%dim == 0 && i != count-1)
      cout << endl << "GPGPU-Sim uArch: ";
  }
  cout << endl;

  cout << "GPGPU-Sim uArch: interconnect node reverse map (icntID to shaderID+MemID)" << endl;
  cout << "GPGPU-Sim uArch: Memory nodes start from ID: " << _n_shader << endl;
  cout << "GPGPU-Sim uArch: ";
  for (int i = 0;i < count; i++) {
    cout << setw(4) << _reverse_node_map[i];
    if ((i+1)%dim == 0 && i != count-1)
      cout << endl << "GPGPU-Sim uArch: ";
  }
  cout << endl;
}

void* InterconnectInterface::_BoundaryBufferItem::PopPacket()
{
  assert (_packet_n);
  void * data = NULL;
  void * flit_data = _buffer.front();
  while (data == NULL) {
    assert(flit_data == _buffer.front()); //all flits must belong to the same packet
    if (_tail_flag.front()) {
      data = _buffer.front();
      _packet_n--;
    }
    _buffer.pop();
    _tail_flag.pop();
  }
  return data;
}

void* InterconnectInterface::_BoundaryBufferItem::TopPacket() const
{
  assert (_packet_n);
  void* data = NULL;
  void* temp_d = _buffer.front();
  while (data==NULL) {
    if (_tail_flag.front()) {
      data = _buffer.front();
    }
    assert(temp_d == _buffer.front()); //all flits must belong to the same packet
  }
  return data;

}

void InterconnectInterface::_BoundaryBufferItem::PushFlitData(void* data,bool is_tail)
{
  _buffer.push(data);
  _tail_flag.push(is_tail);
  if (is_tail) {
    _packet_n++;
  }
}

// ===================== 計畫 2 Phase I-e：router buffer（P1N_*；研究倉庫 plan2/PROGRESS.md 11.7）=====================
// 每個 ICNT cycle（Advance 一次）取樣。表 4.1 是 fly k=27 n=1：每個 subnet 一個 27×27 router，
// input／output port i 接節點 i（use_map=0 時節點編號 = device 編號：前 _n_shader 個是 SM，其後是 L2）。
// head flit 分類：step 前在 input buffer 最前面的 flit，step 後還在 = 沒前進，依序判斷：
//   同一個 output 這個 cycle 有別的 input 送出 → 仲裁輸了；下游（ejection buffer）滿 → 沒有 credit；
//   VC 還沒進 active → VC 分配；其他 → pipeline（分配延遲等）。
// HOL：head 沒前進，而 buffer 裡後面有一個要去「這個 cycle 沒人用的另一個 output」的封包 head。
namespace {
typedef unsigned long long u64;
struct p1n_hist_t {
  std::vector<u64> h;
  unsigned mx;
  p1n_hist_t() : mx(0) {}
  void add(unsigned v) {
    if (v >= h.size()) h.resize(v + 1, 0);
    h[v]++;
    if (v > mx) mx = v;
  }
  void clear() {
    h.clear();
    mx = 0;
  }
  void print(const char *key) const {
    printf(" %s=", key);
    if (h.empty()) {
      printf("-");
      return;
    }
    for (size_t i = 0; i < h.size(); i++) printf(i ? ",%llu" : "%llu", h[i]);
  }
};
struct p1n_grp_t {
  u64 ports;
  u64 in_full, in_empty;
  p1n_hist_t in_h, out_h, inj_h, ej_h, bd_h;
  u64 inj_nonempty, inj_full, inj_blocked, ej_nonempty, bd_full, dest_blocked;
  u64 heads, fwd, arb, nocredit, vcalloc, pipe, hol;
  u64 link_in, link_out;
  void clear() {
    in_full = in_empty = inj_nonempty = inj_full = inj_blocked = ej_nonempty = bd_full = dest_blocked = 0;
    heads = fwd = arb = nocredit = vcalloc = pipe = hol = link_in = link_out = 0;
    in_h.clear();
    out_h.clear();
    inj_h.clear();
    ej_h.clear();
    bd_h.clear();
  }
};
// 統計放在 heap 上、程式結束也不釋放：程式結束段由 p1_stats.cc 的全域物件解構時呼叫 p1n_print，
// 兩個檔案的全域物件解構順序不固定，放在全域變數可能已被解構
struct p1n_all_t {
  u64 cycles;
  p1n_grp_t g[2][2];  // [subnet][0 = SM 端 port、1 = L2 端 port]
  std::vector<std::vector<u64> > last_in, last_out;  // channel 累計 flit 數（上次輸出時）
  p1n_all_t() : cycles(0) {
    for (int s = 0; s < 2; ++s)
      for (int k = 0; k < 2; ++k) g[s][k].clear();
  }
};
p1n_all_t &P1N() {
  static p1n_all_t *p = new p1n_all_t;
  return *p;
}
InterconnectInterface *g_p1n_iface = NULL;
u64 chan_flits(FlitChannel *c) {
  u64 t = 0;
  if (!c) return 0;
  const vector<int> &a = c->GetActivity();
  for (size_t k = 0; k < a.size(); k++) t += a[k];
  return t;
}
}  // namespace

void InterconnectInterface::_P1NBefore()
{
  g_p1n_iface = this;
  int ns = _subnets < 2 ? _subnets : 2;
  if ((int)_p1n_hid.size() < ns) {
    _p1n_hid.resize(ns);
    _p1n_hdest.resize(ns);
  }
  for (int s = 0; s < ns; ++s) {
    const vector<Router *> &rs = _net[s]->GetRouters();
    _p1n_hid[s].resize(rs.size());
    _p1n_hdest[s].resize(rs.size());
    for (size_t r = 0; r < rs.size(); ++r) {
      IQRouter *ir = dynamic_cast<IQRouter *>(rs[r]);
      int nin = rs[r]->NumInputs();
      _p1n_hid[s][r].assign(nin, -1);
      _p1n_hdest[s][r].assign(nin, -1);
      if (!ir) continue;
      for (int i = 0; i < nin; ++i) {
        const Buffer *b = ir->P1NInputBuffer(i);
        if (b->Empty(0)) continue;
        Flit *f = b->FrontFlit(0);
        _p1n_hid[s][r][i] = (long long)f->id;
        _p1n_hdest[s][r][i] = f->dest;
      }
    }
  }
}

void InterconnectInterface::_P1NAfter()
{
  int ns = _subnets < 2 ? _subnets : 2;
  int cap = _icnt_config->GetInt("vc_buf_size");
  unsigned nodes = _n_shader + _n_mem;
  P1N().cycles++;
  for (int s = 0; s < ns; ++s) {
    std::vector<int> occ_in(nodes, 0);
    const vector<Router *> &rs = _net[s]->GetRouters();
    for (size_t r = 0; r < rs.size(); ++r) {
      IQRouter *ir = dynamic_cast<IQRouter *>(rs[r]);
      if (!ir) continue;
      int nin = rs[r]->NumInputs(), nout = rs[r]->NumOutputs();
      std::set<int> used;
      std::vector<char> stalled(nin, 0);
      for (int i = 0; i < nin; ++i) {
        if (_p1n_hid[s][r][i] < 0) continue;
        p1n_grp_t &G = P1N().g[s][(unsigned)i < _n_shader ? 0 : 1];
        G.heads++;
        const Buffer *b = ir->P1NInputBuffer(i);
        if (b->Empty(0) || (long long)b->FrontFlit(0)->id != _p1n_hid[s][r][i]) {
          G.fwd++;
          used.insert((int)_p1n_hdest[s][r][i]);
        } else {
          stalled[i] = 1;
        }
      }
      for (int i = 0; i < nin; ++i) {
        p1n_grp_t &G = P1N().g[s][(unsigned)i < _n_shader ? 0 : 1];
        const Buffer *b = ir->P1NInputBuffer(i);
        int occ = b->GetOccupancy();
        G.in_h.add(occ);
        if (occ >= cap) G.in_full++;
        if (!occ) G.in_empty++;
        if ((unsigned)i < nodes) occ_in[i] = occ;
        if (!stalled[i]) continue;
        Flit *f = b->FrontFlit(0);
        int out = f->dest;
        if (used.count(out))
          G.arb++;
        else if (out >= 0 && out < nout && ir->P1NNextBuf(out)->IsFullFor(0))
          G.nocredit++;
        else if (b->GetState(0) != VC::active)
          G.vcalloc++;
        else
          G.pipe++;
        const deque<Flit *> &q = b->P1NVC(0)->P1NContents();
        for (size_t k = 1; k < q.size(); ++k) {
          Flit *x = q[k];
          if (x->head && x->dest != out && !used.count(x->dest)) {
            G.hol++;
            break;
          }
        }
      }
      for (int o = 0; o < nout; ++o) P1N().g[s][(unsigned)o < _n_shader ? 0 : 1].out_h.add((unsigned)ir->P1NOutputQueue(o));
    }
    for (unsigned n = 0; n < nodes; ++n) {
      p1n_grp_t &G = P1N().g[s][n < _n_shader ? 0 : 1];
      unsigned inj = _traffic_manager->_input_queue[s][n][0].size();
      G.inj_h.add(inj);
      if (inj) G.inj_nonempty++;
      if (inj >= _input_buffer_capacity) G.inj_full++;
      if (inj && occ_in[n] >= cap) G.inj_blocked++;
      unsigned ej = _ejection_buffer[s][n][0].size(), bd = _boundary_buffer[s][n][0].Size();
      G.ej_h.add(ej);
      G.bd_h.add(bd);
      if (ej) G.ej_nonempty++;
      if (bd >= _boundary_buffer_capacity) G.bd_full++;
      if (ej && bd >= _boundary_buffer_capacity) G.dest_blocked++;
    }
  }
}

void InterconnectInterface::P1NPrint(bool final_block)
{
  int ns = _subnets < 2 ? _subnets : 2;
  unsigned nodes = _n_shader + _n_mem;
  if ((int)P1N().last_in.size() < ns) {
    P1N().last_in.resize(ns);
    P1N().last_out.resize(ns);
  }
  for (int s = 0; s < ns; ++s) {
    P1N().last_in[s].resize(nodes, 0);
    P1N().last_out[s].resize(nodes, 0);
    for (unsigned n = 0; n < nodes; ++n) {
      int g = n < _n_shader ? 0 : 1;
      u64 a = chan_flits(n < _net[s]->GetInject().size() ? _net[s]->GetInject(n) : NULL);
      u64 b = chan_flits(n < _net[s]->GetEject().size() ? _net[s]->GetEject(n) : NULL);
      P1N().g[s][g].link_in += a - P1N().last_in[s][n];
      P1N().g[s][g].link_out += b - P1N().last_out[s][n];
      P1N().last_in[s][n] = a;
      P1N().last_out[s][n] = b;
    }
  }
  int cap = _icnt_config->GetInt("vc_buf_size");
  static const char *SN[2] = {"req", "reply"}, *GN[2] = {"sm", "mem"};
  printf("P1N_CYC cycles=%llu nodes_sm=%u nodes_mem=%u vc_buf=%d inj_cap=%u ej_cap=%u bd_cap=%u\n", P1N().cycles, _n_shader, _n_mem,
         cap, _input_buffer_capacity, _ejection_buffer_capacity, _boundary_buffer_capacity);
  bool ok = true;
  for (int s = 0; s < ns; ++s)
    for (int g = 0; g < 2; ++g) {
      p1n_grp_t &G = P1N().g[s][g];
      printf("P1N_IN subnet=%s group=%s full=%llu empty=%llu max=%u", SN[s], GN[g], G.in_full, G.in_empty, G.in_h.mx);
      G.in_h.print("h");
      printf("\nP1N_OUT subnet=%s group=%s max=%u", SN[s], GN[g], G.out_h.mx);
      G.out_h.print("h");
      printf("\nP1N_INJ subnet=%s group=%s nonempty=%llu full=%llu blocked=%llu max=%u", SN[s], GN[g], G.inj_nonempty, G.inj_full,
             G.inj_blocked, G.inj_h.mx);
      G.inj_h.print("h");
      printf("\nP1N_EJ subnet=%s group=%s ej_nonempty=%llu bd_full=%llu dest_blocked=%llu ej_max=%u bd_max=%u", SN[s], GN[g],
             G.ej_nonempty, G.bd_full, G.dest_blocked, G.ej_h.mx, G.bd_h.mx);
      G.ej_h.print("ej_h");
      G.bd_h.print("bd_h");
      printf("\nP1N_HEAD subnet=%s group=%s heads=%llu forwarded=%llu arb_loss=%llu no_credit=%llu vc_alloc=%llu pipeline=%llu hol=%llu\n",
             SN[s], GN[g], G.heads, G.fwd, G.arb, G.nocredit, G.vcalloc, G.pipe, G.hol);
      printf("P1N_LINK subnet=%s group=%s inject_flits=%llu eject_flits=%llu\n", SN[s], GN[g], G.link_in, G.link_out);
      ok = ok && (G.fwd + G.arb + G.nocredit + G.vcalloc + G.pipe == G.heads) && G.in_h.mx <= (unsigned)cap;
    }
  printf("P1N_CHECK heads_ok=%d%s\n", ok ? 1 : 0, final_block ? " final=1" : "");
  P1N().cycles = 0;
  for (int s = 0; s < 2; ++s)
    for (int g = 0; g < 2; ++g) P1N().g[s][g].clear();
}

void p1n_print(bool final_block)
{
  if (g_p1n_iface) g_p1n_iface->P1NPrint(final_block);
}
