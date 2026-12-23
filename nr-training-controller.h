#ifndef FYP_NR_TRAINING_CONTROLLER_H
#define FYP_NR_TRAINING_CONTROLLER_H
#include "asm-env-v2.h"
#include "nr-packet-diagnostics.h"
#include "mbs-admission-queue.h"
#include "ns3/nr-module.h"
#include "ns3/internet-module.h"
#include "ns3/applications-module.h"
#include "ns3/opengym-module.h"
#include <sstream>
#include <map>
#include <iostream>
#include <iomanip>
#include <array>
#include <algorithm>
namespace fyp {
// NrTrainingController: runs one episode inside ns-3. Each 1 ms step it applies the SBS modes chosen by the
// Python agents, generates and delivers packets, measures SINR and power, and returns the state and reward.
// Packets have a 50 ms deadline; a packet counts as delivered only when the UE receives it.
class NrTrainingController {
 // ====================================================================================================
 // 1. Episode state (packets, queues, SINR, power)
 // ====================================================================================================
 struct Record { uint32_t owner,ue; double arrival; bool sent=false,mbs=false; };
 struct Stats { uint32_t arrivals=0,delivered=0,sbsDelivered=0,mbsDelivered=0,overflow=0,expiry=0,start=0; double delaySum=0; };
 AsmEnvironment fsm;
 uint32_t n,limit,tick=0,id=0; double load;
 // UEs of SBS i are ueStart[i] .. ueStart[i]+ueCount[i]-1 (counts may differ per SBS); ueSbs[ue] = home SBS.
 std::vector<uint32_t> ueCount,ueStart,ueSbs; uint32_t totalUes=0;
 // Per-UE episode totals, reported once at the end of the episode on stderr (UE_SUMMARY lines); not part of the MDP.
 std::vector<double> ueEpSinrSum; std::vector<uint64_t> ueEpSinrCount,ueDelivered,ueDropped;
 // Optional per-SBS load factors (real-trace evaluation); empty = load*(0.7+0.1 i).
 std::vector<double> sbsLoads;
 // CP2 constants come from the shared environment configuration.
 const AsmEnvironment::Config& cfg=fsm.GetConfig();
 const double dt=cfg.stepSeconds,dmax=cfg.dMaxSeconds; const uint32_t qmax=cfg.qMax,bytes=cfg.packetSizeBytes;
 std::map<uint32_t,Record> pending;
 std::vector<Stats> stats;
 std::vector<uint64_t> originOffered;
 std::vector<double> ema,sinrLinear,power,switchingCost;
 std::vector<uint64_t> sinrSamples;
 // Per-UE linear SINR samples in the current interval, and the latest per-UE interval mean.
 std::vector<double> ueSinrSum,ueSinrLast;
 std::vector<uint32_t> ueSinrCount;

 // Served SINR (reporting only, not part of the CP2 state): the SINR of the link that actually serves each UE.
 // While its SBS can serve, that is the SBS link; while the SBS sleeps or switches, the UE is served by the MBS,
 // so the MBS-link SINR is used. Same bookkeeping as above: interval mean, the last mean is kept when no new sample.
 std::vector<double> ueMbsSinrSum,ueMbsSinrLast,ueEpMbsSinrSum;
 std::vector<uint32_t> ueMbsSinrCount; std::vector<uint64_t> ueEpMbsSinrCount;
 std::vector<double> servedSinrDb; std::vector<uint32_t> servedUes;
 std::vector<bool> radioAvailable;
 std::vector<ns3::Ptr<ns3::NrGnbPhy>> phy;
 std::vector<ns3::Ptr<ns3::NrMacSchedulerNs3>> schedulers;
 std::vector<ns3::Ptr<ns3::Socket>> senders,receivers,mbsSenders;
 std::unique_ptr<MbsAdmissionQueue> mbsQueue;
 // CP2 C_MBS^max is the MBS packet service budget per interval; C_MBS^used is the budget consumed.
 uint32_t mbsBudget=0,mbsIntervalUsed=0;
 bool enforceDataGate=true,verifyGymSerialization=false;
 double mbsPower=11.7,mbsEnergy=0;
 uint64_t mbsEligible=0,mbsAdmitted=0,mbsAttempts=0,mbsAccepted=0,mbsDelivered=0,mbsExpired=0,mbsRadioFrames=0;
 // ====================================================================================================
 // 2. MBS offloading queue
 // ====================================================================================================
 double MbsFree() const {return mbsQueue?formula::mbsFree(mbsBudget,mbsIntervalUsed):0.0;}
 void AdmitMbs() {
  if(!mbsQueue)return;
  for(auto& [key,r]:pending) if(!r.sent&&!r.mbs&&!radioAvailable[r.owner]) {
   if(mbsQueue->Admit(r.owner,key)) {r.mbs=true;++mbsAdmitted;if(diagnostics)diagnostics->Event("mbs_admitted",r.owner,r.ue,key);}
  }
 }
 void ServiceMbs() {
  AdmitMbs();
  if(!mbsQueue)return;
  mbsIntervalUsed=mbsQueue->Serve(mbsBudget,[this](uint32_t key) {
   auto it=pending.find(key);
   if(it==pending.end())return true;
   auto& r=it->second;
   NS_ABORT_MSG_IF(r.sent||!r.mbs,"MBS ownership violation");
   if(ns3::Simulator::Now().GetSeconds()-r.arrival>=dmax)return false;
   ns3::SeqTsHeader h;h.SetSeq(key);auto p=ns3::Create<ns3::Packet>(bytes-h.GetSerializedSize());p->AddHeader(h);
   if(diagnostics) {NrDiagnosticPacketTag tag;tag.SetKey(key);p->AddByteTag(tag);}
   ++mbsAttempts;int result=mbsSenders[r.ue]->Send(p);
   if(diagnostics)diagnostics->Event(result>=0?"mbs_send_accepted":"mbs_send_failed",r.owner,r.ue,key,0,result);
   if(result>=0) {r.sent=true;++mbsAccepted;return true;}
   return false;
  });
 }
 std::vector<ns3::Ptr<ns3::ExponentialRandomVariable>> rng;
 ns3::Ptr<ns3::OpenGymInterface> gym;
 std::vector<uint32_t> gymActions;
 std::string snapshot;
 uint64_t totalGenerated=0,totalDelivered=0,totalDropped=0,late=0;
 std::unique_ptr<NrPacketDiagnostics> diagnostics;
 // ====================================================================================================
 // 3. State and reward references
 // ====================================================================================================
 static AsmEnvironment::Config Config(uint32_t n,uint32_t u) {
  AsmEnvironment::Config c; c.numSbs=n; c.uesPerSbs=u; c.arrivalsPerSbsAtLoad1=0; c.sbsCapacityPerStep=0; c.mbsCapacityPerStep=0;
  const auto& r=References(); c.trafficReference=r.traffic; c.throughputReferenceMbps=r.throughputMbps; c.sinrMinDb=r.sinrMinDb; c.sinrMaxDb=r.sinrMaxDb; c.qMax=r.qMax;
  c.packetSizeBytes=r.packetBytes;
  return c;
 }
public:
 // Normalisation references of the CP2 state and reward (CP2 gives no values; calibrated from measurements of each
 // network layout). Set before constructing the controller.
 // qMax = CP2 Q_i^max (packets owned by an SBS, including those inside its NR stack).
 // packetBytes = CP2 B_pkt, the size of every application packet (the final runs pass 1500).
 struct Refs { double traffic=15.0,throughputMbps=75.0,sinrMinDb=40.0,sinrMaxDb=80.0; uint32_t qMax=100,packetBytes=1200; };
 static Refs& References() { static Refs r; return r; }
private:
 // ====================================================================================================
 // 4. Packets: arrive, send to UE, receive, expire
 // ====================================================================================================
 uint32_t Backlog(uint32_t i) const { uint32_t k=0; for(const auto& [key,r]:pending)if(r.owner==i)++k; return k; }
 double WaitingAge(uint32_t i) const { double age=0; for(const auto& [key,r]:pending)if(r.owner==i)age+=std::max(0.0,ns3::Simulator::Now().GetSeconds()-r.arrival);return age; }
 void Send(uint32_t key) {
  auto it=pending.find(key); if(it==pending.end()||it->second.sent||it->second.mbs||!radioAvailable[it->second.owner])return;
  ns3::SeqTsHeader h; h.SetSeq(key); auto p=ns3::Create<ns3::Packet>(bytes-h.GetSerializedSize()); p->AddHeader(h);
  if(diagnostics) { NrDiagnosticPacketTag tag;tag.SetKey(key);p->AddByteTag(tag); }
  int result=senders[it->second.ue]->Send(p);
  if(diagnostics)diagnostics->Event(result>=0?"send_accepted":"send_failed",it->second.owner,it->second.ue,key,0,result);
  if(result>=0) it->second.sent=true;
 }
 void SetAvailable(uint32_t i,bool active) {
  const bool changed=radioAvailable[i]!=active;
  radioAvailable[i]=active; phy[i]->SetTxPower(active?23.0:-20.0);
  // A sleeping SBS schedules no DL user data. Gating at the MAC scheduler (not by discarding
  // already-scheduled frames at the PHY) keeps HARQ consistent, so service resumes on wake-up.
  schedulers[i]->SetDlDataSchedulingEnabled(active||!enforceDataGate);
  if(!active)AdmitMbs();
  if(diagnostics&&changed) { const auto& s=fsm.GetSbs(i);diagnostics->Timeline("availability",i,0,uint32_t(s.Mode()),uint32_t(s.Phase()),0,fsm.RemainingDwellSeconds(i),fsm.RemainingTransitionSeconds(i),active,phy[i]->GetTxPower(),ns3::Simulator::Now().GetSeconds()); }
  if(active)for(const auto& [key,r]:pending)if(r.owner==i)Send(key);
 }
 void Receive(uint32_t target,ns3::Ptr<ns3::Socket> socket) {
  while(auto p=socket->Recv()) {
   ns3::SeqTsHeader h; if(p->GetSize()<h.GetSerializedSize())continue; p->RemoveHeader(h);
   auto it=pending.find(h.GetSeq());
   if(diagnostics)diagnostics->Receive(h.GetSeq(),it!=pending.end(),dmax);
   if(it==pending.end()) { ++late; continue; }
   const auto r=it->second;
   NS_ABORT_MSG_IF(r.ue!=target,"Packet reached wrong UE");
   if(r.mbs)mbsQueue->Complete(h.GetSeq());
   double delay=ns3::Simulator::Now().GetSeconds()-r.arrival;
   if(delay>=dmax) { if(diagnostics)diagnostics->Event("expiry",r.owner,r.ue,h.GetSeq(),delay); ++stats[r.owner].expiry; ++totalDropped; ++ueDropped[r.ue]; if(r.mbs)++mbsExpired; }
   else { ++stats[r.owner].delivered; ++ueDelivered[r.ue]; if(r.mbs) ++stats[r.owner].mbsDelivered; else ++stats[r.owner].sbsDelivered; stats[r.owner].delaySum+=delay; ++totalDelivered; if(r.mbs) {++mbsDelivered;if(diagnostics)diagnostics->Event("mbs_rx_on_time",r.owner,r.ue,h.GetSeq(),delay);} }
   pending.erase(it);
  }
 }
 void Arrive(uint32_t i) {
  ++stats[i].arrivals; ++totalGenerated;
  // Consume a unique offered ID even on overflow. Target selection depends on
  // this origin's offered arrivals, never on policy-dependent admissions.
  const uint32_t key=id++,ue=ueStart[i]+((originOffered[i]++)%ueCount[i]);
  if(diagnostics)diagnostics->Event("offered",i,ue,key);
  // CP2 Q_i^max limits the SBS's own buffer; packets admitted to the MBS no longer occupy it.
  if(SbsBuffer(i)>=qmax) { if(diagnostics)diagnostics->Event("overflow",i,ue,key); ++stats[i].overflow; ++totalDropped; ++ueDropped[ue]; }
  else {
   pending.emplace(key,Record{i,ue,ns3::Simulator::Now().GetSeconds(),false,false});
   if(diagnostics)diagnostics->Admit(i,ue,key);
   if(!radioAvailable[i]) {++mbsEligible;AdmitMbs();}
   Send(key);
  }
  ns3::Simulator::Schedule(ns3::Seconds(rng[i]->GetValue()),&NrTrainingController::Arrive,this,i);
 }
 void Expire() {
  double now=ns3::Simulator::Now().GetSeconds();
  for(auto it=pending.begin();it!=pending.end();) {
   if(now-it->second.arrival>=dmax) { if(diagnostics)diagnostics->Event("expiry",it->second.owner,it->second.ue,it->first,now-it->second.arrival); ++stats[it->second.owner].expiry; ++totalDropped; ++ueDropped[it->second.ue]; if(it->second.mbs) {mbsQueue->Complete(it->first);++mbsExpired;} it=pending.erase(it); }
   else ++it;
  }
 }
 // ====================================================================================================
 // 5. State of each agent (buffer, SINR, observation)
 // ====================================================================================================
 // Packets owned by SBS i that are not held by the MBS (unsent or in the SBS NR stack).
 uint32_t SbsBuffer(uint32_t i) const { uint32_t k=0; for(const auto& [key,r]:pending)if(r.owner==i&&!r.mbs)++k; return k; }
 // CP2 SINR: per-UE mean of this interval's linear samples (the last mean is kept when a UE
 // has no new sample), averaged over the SBS's measured UEs.
 void UpdateSinr() {
  for(uint32_t i=0;i<n;i++) {
   double sum=0; uint32_t measured=0;
   for(uint32_t ue=ueStart[i];ue<ueStart[i]+ueCount[i];ue++) {
    if(ueSinrCount[ue]) {ueSinrLast[ue]=ueSinrSum[ue]/ueSinrCount[ue];ueSinrSum[ue]=0;ueSinrCount[ue]=0;}
    if(ueSinrLast[ue]>0) {sum+=ueSinrLast[ue];++measured;}
   }
   sinrLinear[i]=measured?sum/measured:0;
  }
  UpdateServedSinr();
 }

 // Served SINR per SBS = mean over its UEs of each UE's serving-link SINR in dB (SBS link if the SBS can serve,
 // MBS link otherwise). UEs without any sample on their serving link yet are left out (servedUes counts the rest).
 // Network SINR = mean over all served UEs = sum(servedSinrDb * servedUes) / sum(servedUes), done in Python.
 void UpdateServedSinr() {
  for(uint32_t ue=0;ue<totalUes;ue++)
   if(ueMbsSinrCount[ue]) {ueMbsSinrLast[ue]=ueMbsSinrSum[ue]/ueMbsSinrCount[ue];ueMbsSinrSum[ue]=0;ueMbsSinrCount[ue]=0;}

  for(uint32_t i=0;i<n;i++) {
   double sumDb=0; uint32_t counted=0;
   for(uint32_t ue=ueStart[i];ue<ueStart[i]+ueCount[i];ue++) {
    const double linear=radioAvailable[i]?ueSinrLast[ue]:ueMbsSinrLast[ue];
    if(linear>0) {sumDb+=10*std::log10(linear);++counted;}
   }
   servedSinrDb[i]=counted?sumDb/counted:0; servedUes[i]=counted;
  }
 }
 // CP2 state, section 3.4.1. Mode, dwell and transition come from the ASM model.
 std::vector<float> AgentState(uint32_t i) const {
  auto s=fsm.State(i);
  s[STATE_TRAFFIC]=formula::traffic(ema[i],cfg.trafficReference);
  s[STATE_BUFFER]=formula::buffer(SbsBuffer(i),qmax);
  s[STATE_SINR]=formula::sinr(sinrLinear[i],cfg.sinrMinDb,cfg.sinrMaxDb);
  s[STATE_MBS_FREE]=MbsFree();return s;
 }
 // CP2 reward terms, Table 5. Delivered, dropped and waiting packets include SBS-owned packets at the MBS.
 std::array<double,5> Components(uint32_t i) const {
  const auto& st=stats[i];return {formula::energy(power[i],cfg.activeReferencePowerW),formula::throughput(st.delivered,bytes,dt,cfg.throughputReferenceMbps),
   formula::loss(st.overflow+st.expiry,st.delivered),formula::delay(st.delaySum,WaitingAge(i),st.delivered,Backlog(i),dmax),switchingCost[i]};
 }
 void Observation() {
  std::ostringstream output;
  if(verifyGymSerialization)VerifyGymSerialization();
  output<<std::setprecision(12)<<"@FYP {\"done\":"<<(tick==limit?"true":"false")<<",\"state\":[";
  for(uint32_t i=0;i<n;i++) {
   auto s=AgentState(i);
   for(uint32_t j=0;j<STATE_DIM;j++) { if(i||j)output<<','; output<<s[j]; }
  }
  output<<"],\"mask\":[";
  for(uint32_t i=0;i<n;i++)for(uint32_t j=0;j<4;j++) {if(i||j)output<<',';output<<fsm.ActionMask(i)[j];}
  output<<"],\"components\":[";
  for(uint32_t i=0;i<n;i++) {
   auto c=Components(i);for(uint32_t j=0;j<5;j++) {if(i||j)output<<',';output<<c[j];}
  }
  output<<"],\"metrics\":[";
  for(uint32_t i=0;i<n;i++) { if(i)output<<','; const auto& s=stats[i]; output<<"{\"sinr_db\":"<<(sinrLinear[i]>0?std::to_string(10*std::log10(sinrLinear[i])):"null")<<",\"sinr_samples\":"<<sinrSamples[i]<<",\"delivered_packets\":"<<s.delivered<<",\"sbs_delivered_packets\":"<<s.sbsDelivered<<",\"mbs_delivered_packets\":"<<s.mbsDelivered<<",\"radio_available\":"<<(radioAvailable[i]?1:0)<<",\"arrivals\":"<<s.arrivals<<",\"drops\":"<<s.overflow+s.expiry<<",\"overflow\":"<<s.overflow<<",\"expiry\":"<<s.expiry<<",\"waiting\":"<<Backlog(i)<<",\"sbs_buffer\":"<<SbsBuffer(i)<<",\"power_w\":"<<power[i]<<",\"queue_start\":"<<s.start<<",\"delivered_delay_sum_s\":"<<s.delaySum<<",\"waiting_age_sum_s\":"<<WaitingAge(i)<<",\"transition_s\":"<<fsm.GetSbs(i).transitionTimeThisStep<<",\"switch_initiated\":"<<switchingCost[i]<<",\"served_sinr_db\":"<<(servedUes[i]?std::to_string(servedSinrDb[i]):"null")<<",\"served_ues\":"<<servedUes[i]<<'}'; }
  output<<"],\"totals\":{\"generated\":"<<totalGenerated<<",\"delivered\":"<<totalDelivered<<",\"dropped\":"<<totalDropped<<",\"waiting\":"<<pending.size()<<",\"late_rx_ignored\":"<<late<<"},\"mbs\":{\"enabled\":"<<(mbsQueue?"true":"false")<<",\"admitted\":"<<mbsAdmitted<<",\"eligible_arrivals\":"<<mbsEligible<<",\"send_attempts\":"<<mbsAttempts<<",\"send_accepted\":"<<mbsAccepted<<",\"delivered\":"<<mbsDelivered<<",\"expired\":"<<mbsExpired<<",\"occupancy\":"<<(mbsQueue?mbsQueue->Occupancy():0)<<",\"queue_waiting\":"<<(mbsQueue?mbsQueue->Waiting():0)<<",\"free_fraction\":"<<MbsFree()<<",\"radio_frames\":"<<mbsRadioFrames<<",\"modeled_power_w\":"<<mbsPower<<",\"modeled_energy_j\":"<<mbsEnergy<<"}}";
  snapshot=output.str().substr(5);
  if(gym) gym->NotifyCurrentState(); else std::cout<<output.str()<<std::endl;
 }
 // ====================================================================================================
 // 6. One 1 ms decision step: apply the actions, update power and reward
 // ====================================================================================================
 void Tick() {
  Expire();
  UpdateSinr();
  for(uint32_t i=0;i<n;i++) {
   ema[i]=formula::ema(ema[i],stats[i].arrivals,cfg.emaAlpha);
   if(tick) {
    const auto& s=fsm.GetSbs(i); double fraction=s.transitionTimeThisStep/dt;
    double steady=s.Mode()==SbsMode::ACTIVE?11.7+11*Clamp01(formula::throughputMbps(stats[i].sbsDelivered,bytes,dt)/cfg.throughputReferenceMbps):POWER_MODE[uint32_t(s.Mode())];
    power[i]=11.7*fraction+steady*(1-fraction);
   }
  }
  // CP2 MBS model: P_MBS = P_idle + (P_max - P_idle) rho, rho = min(1, N_load / C_max).
  // CP2 gives no MBS wattage, so the SBS active idle/full values are kept as placeholders.
  if(tick) {mbsPower=11.7+11*(mbsBudget?std::min(1.0,double(mbsIntervalUsed)/mbsBudget):0.0);mbsEnergy+=mbsPower*dt;}
  Observation();
  if(tick==limit) { ReportUes(); ns3::Simulator::Stop(); return; }
  std::vector<SbsMode> actions; std::vector<double> remaining(n); std::vector<bool> wasTransition(n);
  for(uint32_t i=0;i<n;i++) {
   uint32_t a=0; bool received=gym ? (gymActions.size()==n) : bool(std::cin>>a); if(gym&&received)a=gymActions[i]; if(!received||a>3||!fsm.ActionMask(i)[a]) {ns3::Simulator::Stop();throw std::runtime_error("invalid action or closed input");}
   actions.push_back(SbsMode(a)); remaining[i]=fsm.RemainingTransitionSeconds(i); wasTransition[i]=fsm.GetSbs(i).IsTransitioning();
   stats[i]=Stats{}; stats[i].start=Backlog(i);
  }
  fsm.Step(actions);
  for(uint32_t i=0;i<n;i++) {
   const auto& s=fsm.GetSbs(i); switchingCost[i]=formula::switching(s.switchAcceptedThisStep);
   if(diagnostics) diagnostics->Timeline("interval_model",i,uint32_t(actions[i]),uint32_t(s.Mode()),uint32_t(s.Phase()),s.transitionTimeThisStep,fsm.RemainingDwellSeconds(i),fsm.RemainingTransitionSeconds(i),radioAvailable[i],phy[i]->GetTxPower(),ns3::Simulator::Now().GetSeconds()+dt);
   if(s.switchAcceptedThisStep||wasTransition[i]) {
    SetAvailable(i,false);
    // Exact physical wake-completion event, including a fractional final interval.
    if(s.Mode()==SbsMode::ACTIVE&&!s.IsTransitioning()) {
     const double completion=wasTransition[i]?remaining[i]:s.switchDuration;
     ns3::Simulator::Schedule(ns3::Seconds(completion),&NrTrainingController::SetAvailable,this,i,true);
    }
   } else SetAvailable(i,s.CanServeByItself());
  }
  ServiceMbs();
  ++tick; ns3::Simulator::Schedule(ns3::Seconds(dt),&NrTrainingController::Tick,this);
 }
public:
 // ====================================================================================================
 // 7. Setup called from fyp-nr-train.cc (traces, loads, sockets)
 // ====================================================================================================
 void SetDiagnosticUngatedSleep(bool ungated) {enforceDataGate=!ungated;}
 void ConfigureService(bool enabled,uint32_t capacity,uint32_t budget) {
  mbsBudget=budget;
  if(enabled)mbsQueue=std::make_unique<MbsAdmissionQueue>(n,capacity);
 }
 void MbsRadio(ns3::Ptr<const ns3::PacketBurst> burst,ns3::Time duration) {++mbsRadioFrames;if(diagnostics)diagnostics->Radio(n,burst,duration,true,23.0);}
 // MBS-to-UE data SINR. Not in the CP2 state (that is the SBS-to-UE SINR); it is used for the served SINR of UEs
 // whose SBS is asleep or switching (reporting only).
 void MbsSinr(uint32_t ue,uint16_t cell,uint16_t rnti,double linear,uint16_t bwp,uint8_t stream) {
  if(diagnostics)diagnostics->Sinr(ue,ueSbs[ue],cell,rnti,linear,bwp,stream);
  if(linear>0) {ueMbsSinrSum[ue]+=linear;++ueMbsSinrCount[ue];ueEpMbsSinrSum[ue]+=linear;++ueEpMbsSinrCount[ue];}
 }
 void ConfigureDiagnostics(const std::string& prefix) { diagnostics=std::make_unique<NrPacketDiagnostics>(prefix); }
 bool HasDiagnostics() const { return bool(diagnostics); }
 void Tb(uint32_t ue,ns3::RxPacketTraceParams p) { if(diagnostics)diagnostics->Tb(ue,ueSbs[ue],p); }
 void Grant(uint32_t sbs,uint16_t rnti,uint8_t stream,uint8_t mcs,uint32_t rbg,uint32_t bytes,bool rejected) { if(diagnostics)diagnostics->Grant(sbs,rnti,stream,mcs,rbg,bytes,rejected); }
 void Radio(uint32_t sbs,ns3::Ptr<const ns3::PacketBurst> burst,ns3::Time duration) { if(diagnostics)diagnostics->Radio(sbs,burst,duration,radioAvailable[sbs],phy[sbs]->GetTxPower()); }
 void Control(uint32_t sbs,ns3::Time duration) { if(diagnostics)diagnostics->Control(sbs,duration,radioAvailable[sbs],phy[sbs]->GetTxPower()); }
 NrTrainingController(uint32_t n,uint32_t u,uint32_t steps,double load):NrTrainingController(n,std::vector<uint32_t>(n,u),steps,load) {}
 // Per-SBS UE counts (may differ between SBSs); UE indices are grouped by SBS in this order.
 NrTrainingController(uint32_t n,const std::vector<uint32_t>& counts,uint32_t steps,double load)
  :fsm(Config(n,*std::max_element(counts.begin(),counts.end()))),n(n),limit(steps),load(load),ueCount(counts),stats(n),originOffered(n,0),
   ema(n,0),sinrLinear(n,0),power(n,11.7),switchingCost(n,0),sinrSamples(n,0),radioAvailable(n,true) {
  NS_ABORT_MSG_IF(counts.size()!=n,"one UE count per SBS");
  for(uint32_t i=0;i<n;i++) {NS_ABORT_MSG_IF(!counts[i],"every SBS needs a UE");ueStart.push_back(totalUes);totalUes+=counts[i];for(uint32_t k=0;k<counts[i];k++)ueSbs.push_back(i);}
  ueSinrSum.assign(totalUes,0);ueSinrLast.assign(totalUes,0);ueSinrCount.assign(totalUes,0);
  ueEpSinrSum.assign(totalUes,0);ueEpSinrCount.assign(totalUes,0);ueDelivered.assign(totalUes,0);ueDropped.assign(totalUes,0);
  ueMbsSinrSum.assign(totalUes,0);ueMbsSinrLast.assign(totalUes,0);ueMbsSinrCount.assign(totalUes,0);
  ueEpMbsSinrSum.assign(totalUes,0);ueEpMbsSinrCount.assign(totalUes,0);
  servedSinrDb.assign(n,0);servedUes.assign(n,0);
 }
 // One line per UE at the end of the episode: mean SINR (dB of the episode's linear mean), delivered and dropped packets.
 void ReportUes() const {
  for(uint32_t ue=0;ue<totalUes;ue++)
   std::cerr<<"UE_SUMMARY ue="<<ue<<" sbs="<<ueSbs[ue]<<" sinr_db="<<(ueEpSinrCount[ue]?10*std::log10(ueEpSinrSum[ue]/ueEpSinrCount[ue]):-999)
            <<" delivered="<<ueDelivered[ue]<<" dropped="<<ueDropped[ue]
            <<" mbs_sinr_db="<<(ueEpMbsSinrCount[ue]?10*std::log10(ueEpMbsSinrSum[ue]/ueEpMbsSinrCount[ue]):-999)<<'\n';
 }
 void SetSbsLoads(const std::vector<double>& loads) {
  NS_ABORT_MSG_IF(!loads.empty()&&loads.size()!=n,"sbsLoads needs one value per SBS");
  for(double l:loads) NS_ABORT_MSG_IF(!(l>0),"sbsLoads values must be positive");
  sbsLoads=loads;
 }
 // SBS-to-UE data SINR (linear), sampled only while the SBS is serving.
 void Sinr(uint32_t ue,uint16_t cellId,uint16_t rnti,double linear,uint16_t bwp,uint8_t stream) {
  if(diagnostics)diagnostics->Sinr(ue,ueSbs[ue],cellId,rnti,linear,bwp,stream);
  (void)cellId;(void)rnti;(void)bwp;(void)stream;
  if(linear>0&&radioAvailable[ueSbs[ue]]) {ueSinrSum[ue]+=linear;++ueSinrCount[ue];++sinrSamples[ueSbs[ue]];ueEpSinrSum[ue]+=linear;++ueEpSinrCount[ue];}
 }
 void Setup(ns3::Ptr<ns3::Node> remote,const ns3::NodeContainer& ueNodes,const ns3::Ipv4InterfaceContainer& ips,const ns3::NetDeviceContainer& gnbs,const ns3::Ipv4InterfaceContainer& mbsIps) {
  for(uint32_t i=0;i<n;i++) {
   phy.push_back(ns3::NrHelper::GetGnbPhy(gnbs.Get(i+1),0));
   schedulers.push_back(ns3::DynamicCast<ns3::NrMacSchedulerNs3>(ns3::NrHelper::GetScheduler(gnbs.Get(i+1),0)));
   NS_ABORT_MSG_IF(!schedulers.back(),"SBS scheduler is not an NrMacSchedulerNs3");
   const double factor=sbsLoads.empty()?load*(.7+.1*i):sbsLoads[i];
   auto r=ns3::CreateObject<ns3::ExponentialRandomVariable>(); r->SetAttribute("Mean",ns3::DoubleValue(1.0/(6000.0*factor))); r->SetStream(100+i);rng.push_back(r);
  }
  for(uint32_t ue=0;ue<totalUes;ue++) {
   auto rx=ns3::Socket::CreateSocket(ueNodes.Get(ue),ns3::UdpSocketFactory::GetTypeId()); int bound=rx->Bind(ns3::InetSocketAddress(ns3::Ipv4Address::GetAny(),1234)); rx->SetRecvCallback(ns3::MakeBoundCallback(+[](NrTrainingController* c,uint32_t u,ns3::Ptr<ns3::Socket> socket){c->Receive(u,socket);},this,ue)); receivers.push_back(rx);
   auto tx=ns3::Socket::CreateSocket(remote,ns3::UdpSocketFactory::GetTypeId()); int connected=tx->Connect(ns3::InetSocketAddress(ips.GetAddress(ue),1234)); senders.push_back(tx);
   if(mbsQueue) {auto mtx=ns3::Socket::CreateSocket(remote,ns3::UdpSocketFactory::GetTypeId());NS_ABORT_MSG_IF(mtx->Connect(ns3::InetSocketAddress(mbsIps.GetAddress(ue),1234))<0,"MBS socket connect");mbsSenders.push_back(mtx);}
   if(diagnostics) { diagnostics->Event("bind",ueSbs[ue],ue,0,0,bound); diagnostics->Event("connect",ueSbs[ue],ue,0,0,connected); }
  }
 }
 // ====================================================================================================
 // 8. Link to the Python agents (ns3-gym: state, action mask, reward terms)
 // ====================================================================================================
 ns3::Ptr<ns3::OpenGymSpace> GymActionSpace() {
  return ns3::CreateObject<ns3::OpenGymBoxSpace>(0,3,std::vector<uint32_t>{n},ns3::TypeNameGet<uint32_t>());
 }
 ns3::Ptr<ns3::OpenGymSpace> GymObservationSpace() {
  auto d=ns3::CreateObject<ns3::OpenGymDictSpace>();
  d->Add("state",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*STATE_DIM},ns3::TypeNameGet<float>()));
  d->Add("mask",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*4},ns3::TypeNameGet<float>()));
  d->Add("components",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*5},ns3::TypeNameGet<float>()));
  return d;
 }
 ns3::Ptr<ns3::OpenGymDataContainer> GymObservation() {
  auto d=ns3::CreateObject<ns3::OpenGymDictContainer>();
  auto state=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*STATE_DIM});
  auto mask=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*4});
  auto components=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*5});
  for(uint32_t i=0;i<n;i++) {
   auto s=AgentState(i);
   for(auto v:s)state->AddValue(v);
   for(auto v:fsm.ActionMask(i))mask->AddValue(float(v));
   for(auto v:Components(i))components->AddValue(float(v));
  }
  d->Add("state",state);d->Add("mask",mask);d->Add("components",components);return d;
 }
 void SetVerifyGymSerialization(bool enabled) {verifyGymSerialization=enabled;}
 void VerifyGymSerialization() {
  auto d=ns3::DynamicCast<ns3::OpenGymDictContainer>(GymObservation());
  auto state=ns3::DynamicCast<ns3::OpenGymBoxContainer<float>>(d->Get("state"))->GetData();
  auto mask=ns3::DynamicCast<ns3::OpenGymBoxContainer<float>>(d->Get("mask"))->GetData();
  auto components=ns3::DynamicCast<ns3::OpenGymBoxContainer<float>>(d->Get("components"))->GetData();
  NS_ABORT_MSG_IF(state.size()!=n*STATE_DIM||mask.size()!=n*4||components.size()!=n*5,"Gym dimensions");
  for(uint32_t i=0;i<n;i++) {
   auto s=AgentState(i);auto c=Components(i);auto m=fsm.ActionMask(i);
   for(uint32_t j=0;j<STATE_DIM;j++)NS_ABORT_MSG_IF(state[i*STATE_DIM+j]!=s[j],"Gym state differs");
   for(uint32_t j=0;j<4;j++)NS_ABORT_MSG_IF(mask[i*4+j]!=m[j],"Gym mask differs");
   for(uint32_t j=0;j<5;j++)NS_ABORT_MSG_IF(std::abs(components[i*5+j]-c[j])>1e-6,"Gym component differs");
  }
 }
 bool GymDone() {return tick==limit;}
 float GymReward() {return 0;} // per-agent components transported explicitly
 std::string GymInfo() {return snapshot;}
 bool GymActions(ns3::Ptr<ns3::OpenGymDataContainer> data) {
  auto box=ns3::DynamicCast<ns3::OpenGymBoxContainer<uint32_t>>(data); if(!box)return false;gymActions=box->GetData();return gymActions.size()==n;
 }
 void ConfigureGym(uint32_t port) {
  gym=ns3::CreateObject<ns3::OpenGymInterface>(port);
  gym->SetGetActionSpaceCb(ns3::MakeCallback(&NrTrainingController::GymActionSpace,this));
  gym->SetGetObservationSpaceCb(ns3::MakeCallback(&NrTrainingController::GymObservationSpace,this));
  gym->SetGetObservationCb(ns3::MakeCallback(&NrTrainingController::GymObservation,this));
  gym->SetGetRewardCb(ns3::MakeCallback(&NrTrainingController::GymReward,this));
  gym->SetGetGameOverCb(ns3::MakeCallback(&NrTrainingController::GymDone,this));
  gym->SetGetExtraInfoCb(ns3::MakeCallback(&NrTrainingController::GymInfo,this));
  gym->SetExecuteActionsCb(ns3::MakeCallback(&NrTrainingController::GymActions,this));
 }
 // ====================================================================================================
 // 9. Start the episode
 // ====================================================================================================
 void Start() { Tick(); for(uint32_t i=0;i<n;i++)ns3::Simulator::Schedule(ns3::Seconds(rng[i]->GetValue()),&NrTrainingController::Arrive,this,i); }
};
}
#endif
