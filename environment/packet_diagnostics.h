// packet_diagnostics.h: optional per-packet logs for checking the simulator (off in the final runs).
#ifndef FYP_NR_PACKET_DIAGNOSTICS_H
#define FYP_NR_PACKET_DIAGNOSTICS_H
#include "ns3/nr-module.h"
#include <fstream>
#include <map>
#include <memory>
#include <iomanip>
#include <set>
#include "ns3/tag.h"

namespace fyp {
// Byte tags carry diagnostic identity through RLC fragmentation/concatenation;
// they add no serialized packet bytes and affect no scheduling decision.
class NrDiagnosticPacketTag : public ns3::Tag {
 uint32_t key=0;
public:
 static ns3::TypeId GetTypeId() { static ns3::TypeId t=ns3::TypeId("fyp::NrDiagnosticPacketTag").SetParent<ns3::Tag>().AddConstructor<NrDiagnosticPacketTag>(); return t; }
 ns3::TypeId GetInstanceTypeId() const override { return GetTypeId(); }
 uint32_t GetSerializedSize() const override { return 4; }
 void Serialize(ns3::TagBuffer b) const override { b.WriteU32(key); }
 void Deserialize(ns3::TagBuffer b) override { key=b.ReadU32(); }
 void Print(std::ostream& s) const override { s<<key; }
 void SetKey(uint32_t k) { key=k; }
 uint32_t GetKey() const { return key; }
};
// Passive observer: no scheduling, random draws, or protocol/state updates.
class NrPacketDiagnostics {
 struct PacketRecord { uint32_t sbs,ue; double arrival; };
 std::map<uint32_t,PacketRecord> archive;
 std::ofstream packets,sinrs,tbs,grants,radio,timeline;
 uint64_t frameId=0;
public:
 explicit NrPacketDiagnostics(const std::string& prefix) {
  packets.open(prefix+"-packets.csv"); sinrs.open(prefix+"-sinr.csv"); tbs.open(prefix+"-tb.csv");
  grants.open(prefix+"-grants.csv");
  radio.open(prefix+"-radio.csv"); timeline.open(prefix+"-timeline.csv");
  if(!packets||!sinrs||!tbs||!grants||!radio||!timeline)throw std::runtime_error("Cannot open NR diagnostic CSV files");
  radio<<std::setprecision(17)<<"time_s,event,sbs,frame_id,duration_s,available,tx_power_dbm,packet_id,packet_uid,tagged_bytes\n";
  timeline<<std::setprecision(17)<<"time_s,event,sbs,action,mode,phase,transition_s,dwell_remaining_s,transition_remaining_s,available,tx_power_dbm,interval_end_s\n";
  grants<<std::setprecision(17)<<"time_s,sbs,rnti,stream,mcs,rbg_units,tb_bytes,rejected\n";
  packets<<std::setprecision(17)<<"time_s,event,sbs,ue,packet_id,delay_s,result\n";
  sinrs<<std::setprecision(17)<<"time_s,sbs,ue,cell_id,rnti,bwp,stream,sinr_linear,sinr_db\n";
  tbs<<std::setprecision(17)<<"time_s,sbs,ue,cell_id,rnti,bwp,stream,tb_bytes,mcs,rv,sinr_linear,sinr_min_linear,tbler,corrupt,rb_count,symbols,cqi\n";
 }
 void Event(const char* event,uint32_t sbs,uint32_t ue,uint32_t key,double delay=0,int result=0) {
  packets<<ns3::Simulator::Now().GetSeconds()<<','<<event<<','<<sbs<<','<<ue<<','<<key<<','<<delay<<','<<result<<'\n';
 }
 void Admit(uint32_t sbs,uint32_t ue,uint32_t key) {
  archive.emplace(key,PacketRecord{sbs,ue,ns3::Simulator::Now().GetSeconds()}); Event("admitted",sbs,ue,key);
 }
 void Receive(uint32_t key,bool tracked,double deadline) {
  auto it=archive.find(key); if(it==archive.end())return;
  const auto& r=it->second; double delay=ns3::Simulator::Now().GetSeconds()-r.arrival;
  Event(delay<deadline?"rx_on_time":"rx_late",r.sbs,r.ue,key,delay,tracked?1:0);
 }
 void Sinr(uint32_t ue,uint32_t sbs,uint16_t cell,uint16_t rnti,double linear,uint16_t bwp,uint8_t stream) {
  sinrs<<ns3::Simulator::Now().GetSeconds()<<','<<sbs<<','<<ue<<','<<cell<<','<<rnti<<','<<bwp<<','<<unsigned(stream)<<','<<linear<<',';
  if(linear>0)sinrs<<10*std::log10(linear);
  sinrs<<'\n';
 }
 void Tb(uint32_t ue,uint32_t sbs,ns3::RxPacketTraceParams p) {
  tbs<<ns3::Simulator::Now().GetSeconds()<<','<<sbs<<','<<ue<<','<<p.m_cellId<<','<<p.m_rnti<<','<<p.m_bwpId<<','<<unsigned(p.m_streamId)<<','<<p.m_tbSize<<','<<unsigned(p.m_mcs)<<','<<unsigned(p.m_rv)<<','<<p.m_sinr<<','<<p.m_sinrMin<<','<<p.m_tbler<<','<<p.m_corrupt<<','<<p.m_rbAssignedNum<<','<<unsigned(p.m_numSym)<<','<<unsigned(p.m_cqi)<<'\n';
 }
 void Grant(uint32_t sbs,uint16_t rnti,uint8_t stream,uint8_t mcs,uint32_t rbg,uint32_t bytes,bool rejected) {
  grants<<ns3::Simulator::Now().GetSeconds()<<','<<sbs<<','<<rnti<<','<<unsigned(stream)<<','<<unsigned(mcs)<<','<<rbg<<','<<bytes<<','<<rejected<<'\n';
 }
 void Timeline(const char* event,uint32_t sbs,uint32_t action,uint32_t mode,uint32_t phase,double trans,double dwell,double remaining,bool available,double dbm,double intervalEnd) {
  timeline<<ns3::Simulator::Now().GetSeconds()<<','<<event<<','<<sbs<<','<<action<<','<<mode<<','<<phase<<','<<trans<<','<<dwell<<','<<remaining<<','<<available<<','<<dbm<<','<<intervalEnd<<'\n';
 }
 void Radio(uint32_t sbs,ns3::Ptr<const ns3::PacketBurst> burst,ns3::Time duration,bool available,double dbm) {
  uint64_t frame=frameId++;
  radio<<ns3::Simulator::Now().GetSeconds()<<",data_frame,"<<sbs<<','<<frame<<','<<duration.GetSeconds()<<','<<available<<','<<dbm<<",,,\n";
  if(!burst)return;
  for(auto p:burst->GetPackets()) {
   std::map<uint32_t,uint32_t> bytes;
   auto tags=p->GetByteTagIterator();
   while(tags.HasNext()) { auto item=tags.Next(); if(item.GetTypeId()!=NrDiagnosticPacketTag::GetTypeId())continue; NrDiagnosticPacketTag tag;item.GetTag(tag);bytes[tag.GetKey()]+=item.GetEnd()-item.GetStart(); }
   for(auto [key,count]:bytes)radio<<ns3::Simulator::Now().GetSeconds()<<",packet_fragment,"<<sbs<<','<<frame<<','<<duration.GetSeconds()<<','<<available<<','<<dbm<<','<<key<<','<<p->GetUid()<<','<<count<<'\n';
  }
 }
 void Control(uint32_t sbs,ns3::Time duration,bool available,double dbm) {
  radio<<ns3::Simulator::Now().GetSeconds()<<",control_frame,"<<sbs<<','<<frameId++<<','<<duration.GetSeconds()<<','<<available<<','<<dbm<<",,,\n";
 }
};
}
#endif
