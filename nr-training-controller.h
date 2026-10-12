#ifndef FYP_NR_TRAINING_CONTROLLER_H
#define FYP_NR_TRAINING_CONTROLLER_H
#include "asm-env-v2.h"
#include "nr-packet-diagnostics.h"
#include "ns3/nr-module.h"
#include "ns3/internet-module.h"
#include "ns3/applications-module.h"
#include "ns3/opengym-module.h"
#include <sstream>
#include <map>
#include <iostream>
#include <iomanip>
namespace fyp {
// Application-level queues and deadlines; delivery is only acknowledged by UE UDP Rx.
// No MBS reassociation or offloading is implemented in this runner.
class NrTrainingController {
 struct Record { uint32_t owner,ue; double arrival; bool sent=false; };
 struct Stats { uint32_t arrivals=0,delivered=0,overflow=0,expiry=0,start=0; double delaySum=0; };
 AsmEnvironment fsm;
 uint32_t n,ues,limit,tick=0,id=0; double load;
 const double dt=.001,dmax=.05,ref=96e6; const uint32_t qmax=50,bytes=1200;
 std::map<uint32_t,Record> pending;
 std::vector<Stats> stats;
 std::vector<double> ema,sinr,power,switchingCost;
 std::vector<uint64_t> sinrSamples;
 std::vector<bool> radioAvailable;
 std::vector<ns3::Ptr<ns3::NrGnbPhy>> phy;
 std::vector<ns3::Ptr<ns3::Socket>> senders,receivers;
 std::vector<ns3::Ptr<ns3::ExponentialRandomVariable>> rng;
 ns3::Ptr<ns3::OpenGymInterface> gym;
 std::vector<uint32_t> gymActions;
 std::string snapshot;
 uint64_t totalGenerated=0,totalDelivered=0,totalDropped=0,late=0;
 std::unique_ptr<NrPacketDiagnostics> diagnostics;
 static AsmEnvironment::Config Config(uint32_t n,uint32_t u) {
  AsmEnvironment::Config c; c.numSbs=n; c.uesPerSbs=u; c.arrivalsPerSbsAtLoad1=0; c.sbsCapacityPerStep=0; c.mbsCapacityPerStep=0; return c;
 }
 uint32_t Backlog(uint32_t i) const { uint32_t k=0; for(const auto& [key,r]:pending)if(r.owner==i)++k; return k; }
 double WaitingAge(uint32_t i) const { double age=0; for(const auto& [key,r]:pending)if(r.owner==i)age+=std::max(0.0,ns3::Simulator::Now().GetSeconds()-r.arrival);return age; }
 void Send(uint32_t key) {
  auto it=pending.find(key); if(it==pending.end()||it->second.sent||!radioAvailable[it->second.owner])return;
  ns3::SeqTsHeader h; h.SetSeq(key); auto p=ns3::Create<ns3::Packet>(bytes-h.GetSerializedSize()); p->AddHeader(h);
  if(diagnostics) { NrDiagnosticPacketTag tag;tag.SetKey(key);p->AddByteTag(tag); }
  int result=senders[it->second.ue]->Send(p);
  if(diagnostics)diagnostics->Event(result>=0?"send_accepted":"send_failed",it->second.owner,it->second.ue,key,0,result);
  if(result>=0) it->second.sent=true;
 }
 void SetAvailable(uint32_t i,bool active) {
  const bool changed=radioAvailable[i]!=active;
  radioAvailable[i]=active; phy[i]->SetTxPower(active?23.0:-20.0);
  if(diagnostics&&changed) { const auto& s=fsm.GetSbs(i);auto state=fsm.State(i);diagnostics->Timeline("availability",i,0,uint32_t(s.Mode()),uint32_t(s.Phase()),0,state[4]*.010,state[5]*.005,active,phy[i]->GetTxPower(),ns3::Simulator::Now().GetSeconds()); }
  if(active)for(const auto& [key,r]:pending)if(r.owner==i)Send(key);
 }
 void Receive(ns3::Ptr<ns3::Socket> socket) {
  while(auto p=socket->Recv()) {
   ns3::SeqTsHeader h; if(p->GetSize()<h.GetSerializedSize())continue; p->RemoveHeader(h);
   auto it=pending.find(h.GetSeq());
   if(diagnostics)diagnostics->Receive(h.GetSeq(),it!=pending.end(),dmax);
   if(it==pending.end()) { ++late; continue; }
   const auto r=it->second; double delay=ns3::Simulator::Now().GetSeconds()-r.arrival;
   if(delay>=dmax) { if(diagnostics)diagnostics->Event("expiry",r.owner,r.ue,h.GetSeq(),delay); ++stats[r.owner].expiry; ++totalDropped; }
   else { ++stats[r.owner].delivered; stats[r.owner].delaySum+=delay; ++totalDelivered; }
   pending.erase(it);
  }
 }
 void Arrive(uint32_t i) {
  ++stats[i].arrivals; ++totalGenerated;
  // For overflow, this is the candidate UE; no packet ID is consumed by the original policy.
  if(diagnostics)diagnostics->Event("offered",i,i*ues+(id%ues),id);
  if(Backlog(i)>=qmax) { if(diagnostics)diagnostics->Event("overflow",i,i*ues+(id%ues),id); ++stats[i].overflow; ++totalDropped; }
  else { uint32_t key=id++; uint32_t ue=i*ues+(key%ues); pending.emplace(key,Record{i,ue,ns3::Simulator::Now().GetSeconds(),false}); if(diagnostics)diagnostics->Admit(i,ue,key); Send(key); }
  ns3::Simulator::Schedule(ns3::Seconds(rng[i]->GetValue()),&NrTrainingController::Arrive,this,i);
 }
 void Expire() {
  double now=ns3::Simulator::Now().GetSeconds();
  for(auto it=pending.begin();it!=pending.end();) {
   if(now-it->second.arrival>=dmax) { if(diagnostics)diagnostics->Event("expiry",it->second.owner,it->second.ue,it->first,now-it->second.arrival); ++stats[it->second.owner].expiry; ++totalDropped; it=pending.erase(it); }
   else ++it;
  }
 }
 void Observation() {
  std::ostringstream output;
  const double now=ns3::Simulator::Now().GetSeconds();
  output<<std::setprecision(12)<<"@FYP {\"done\":"<<(tick==limit?"true":"false")<<",\"state\":[";
  for(uint32_t i=0;i<n;i++) {
   auto s=fsm.State(i); s[0]=Clamp01(ema[i]/15.0); s[1]=Clamp01(double(Backlog(i))/qmax); s[2]=Clamp01((sinr[i]+10)/40);
   // MBS serves no application traffic; no scheduler utilization measurement available.
   s[6]=1.0;
   for(uint32_t j=0;j<7;j++) { if(i||j)output<<','; output<<s[j]; }
  }
  output<<"],\"mask\":[";
  for(uint32_t i=0;i<n;i++)for(uint32_t j=0;j<4;j++) {if(i||j)output<<',';output<<fsm.ActionMask(i)[j];}
  output<<"],\"components\":[";
  for(uint32_t i=0;i<n;i++) {
   const auto& st=stats[i]; uint32_t waiting=0; double age=0;
   for(const auto& [key,r]:pending)if(r.owner==i) { ++waiting; age+=std::max(0.0,now-r.arrival); }
   if(i)output<<',';
   output<<formula::energy(power[i])<<','<<formula::throughput(st.delivered*bytes*8.0,dt,ref)<<','<<formula::loss(st.overflow+st.expiry,st.start,st.arrivals)<<','<<formula::delay(st.delaySum,age,st.delivered,waiting,dmax)<<','<<switchingCost[i];
  }
  output<<"],\"metrics\":[";
  for(uint32_t i=0;i<n;i++) { if(i)output<<','; const auto& s=stats[i]; output<<"{\"sinr_db\":"<<(sinrSamples[i]?std::to_string(sinr[i]):"null")<<",\"sinr_samples\":"<<sinrSamples[i]<<",\"delivered_packets\":"<<s.delivered<<",\"arrivals\":"<<s.arrivals<<",\"drops\":"<<s.overflow+s.expiry<<",\"waiting\":"<<Backlog(i)<<",\"power_w\":"<<power[i]<<",\"queue_start\":"<<s.start<<",\"delivered_delay_sum_s\":"<<s.delaySum<<",\"waiting_age_sum_s\":"<<WaitingAge(i)<<",\"transition_s\":"<<fsm.GetSbs(i).transitionTimeThisStep<<",\"mode_changed\":"<<(fsm.GetSbs(i).Mode()!=fsm.GetSbs(i).previousMode?1:0)<<",\"transition_duration_s\":"<<fsm.GetSbs(i).physicalTransitionDuration<<'}'; }
  output<<"],\"totals\":{\"generated\":"<<totalGenerated<<",\"delivered\":"<<totalDelivered<<",\"dropped\":"<<totalDropped<<",\"waiting\":"<<pending.size()<<",\"late_rx_ignored\":"<<late<<"}}";
  snapshot=output.str().substr(5);
  if(gym) gym->NotifyCurrentState(); else std::cout<<output.str()<<std::endl;
 }
 void Tick() {
  Expire();
  for(uint32_t i=0;i<n;i++) {
   ema[i]=.9*ema[i]+.1*stats[i].arrivals;
   if(tick) {
    const auto& s=fsm.GetSbs(i); double fraction=s.transitionTimeThisStep/dt;
    double steady=s.Mode()==SbsMode::ACTIVE?11.7+11*Clamp01(stats[i].delivered*bytes*8.0/dt/ref):POWER_MODE[uint32_t(s.Mode())];
    power[i]=11.7*fraction+steady*(1-fraction);
   }
  }
  Observation();
  if(tick==limit) { ns3::Simulator::Stop(); return; }
  std::vector<SbsMode> actions; std::vector<double> remaining(n); std::vector<bool> wasTransition(n);
  for(uint32_t i=0;i<n;i++) {
   uint32_t a=0; bool received=gym ? (gymActions.size()==n) : bool(std::cin>>a); if(gym&&received)a=gymActions[i]; if(!received||a>3||!fsm.ActionMask(i)[a]) {ns3::Simulator::Stop();throw std::runtime_error("invalid action or closed input");}
   actions.push_back(SbsMode(a)); auto s=fsm.State(i); remaining[i]=s[5]*.005; wasTransition[i]=fsm.GetSbs(i).IsTransitioning();
   stats[i]=Stats{}; stats[i].start=Backlog(i);
  }
  fsm.Step(actions);
  for(uint32_t i=0;i<n;i++) {
   const auto& s=fsm.GetSbs(i); switchingCost[i]=formula::switching(s.Mode()!=s.previousMode,s.physicalTransitionDuration);
   if(diagnostics) { auto state=fsm.State(i);diagnostics->Timeline("interval_model",i,uint32_t(actions[i]),uint32_t(s.Mode()),uint32_t(s.Phase()),s.transitionTimeThisStep,state[4]*.010,state[5]*.005,radioAvailable[i],phy[i]->GetTxPower(),ns3::Simulator::Now().GetSeconds()+dt); }
   if(s.switchAcceptedThisStep||wasTransition[i]) {
    SetAvailable(i,false);
    // Exact physical wake-completion event, including a fractional final interval.
    if(s.Mode()==SbsMode::ACTIVE&&!s.IsTransitioning()) {
     const double completion=wasTransition[i]?remaining[i]:s.switchDuration;
     ns3::Simulator::Schedule(ns3::Seconds(completion),&NrTrainingController::SetAvailable,this,i,true);
    }
   } else SetAvailable(i,s.CanServeByItself());
  }
  ++tick; ns3::Simulator::Schedule(ns3::Seconds(dt),&NrTrainingController::Tick,this);
 }
public:
 void ConfigureDiagnostics(const std::string& prefix) { diagnostics=std::make_unique<NrPacketDiagnostics>(prefix); }
 bool HasDiagnostics() const { return bool(diagnostics); }
 void Tb(uint32_t ue,ns3::RxPacketTraceParams p) { if(diagnostics)diagnostics->Tb(ue,ues,p); }
 void Grant(uint32_t sbs,uint16_t rnti,uint8_t stream,uint8_t mcs,uint32_t rbg,uint32_t bytes,bool rejected) { if(diagnostics)diagnostics->Grant(sbs,rnti,stream,mcs,rbg,bytes,rejected); }
 void Radio(uint32_t sbs,ns3::Ptr<const ns3::PacketBurst> burst,ns3::Time duration) { if(diagnostics)diagnostics->Radio(sbs,burst,duration,radioAvailable[sbs],phy[sbs]->GetTxPower()); }
 void Control(uint32_t sbs,ns3::Time duration) { if(diagnostics)diagnostics->Control(sbs,duration,radioAvailable[sbs],phy[sbs]->GetTxPower()); }
 NrTrainingController(uint32_t n,uint32_t u,uint32_t steps,double load):fsm(Config(n,u)),n(n),ues(u),limit(steps),load(load),stats(n),ema(n,0),sinr(n,-10),power(n,11.7),switchingCost(n,0),sinrSamples(n,0),radioAvailable(n,true) {}
 void Sinr(uint32_t ue,uint16_t cellId,uint16_t rnti,double linear,uint16_t bwp,uint8_t stream) {
  if(diagnostics)diagnostics->Sinr(ue,ues,cellId,rnti,linear,bwp,stream);
  (void)cellId;(void)rnti;(void)bwp;(void)stream;
  if(linear>0) {const uint32_t i=ue/ues;sinr[i]=10*std::log10(linear);++sinrSamples[i];}
 }
 void Setup(ns3::Ptr<ns3::Node> remote,const ns3::NodeContainer& ueNodes,const ns3::Ipv4InterfaceContainer& ips,const ns3::NetDeviceContainer& gnbs) {
  for(uint32_t i=0;i<n;i++) {
   phy.push_back(ns3::NrHelper::GetGnbPhy(gnbs.Get(i+1),0));
   auto r=ns3::CreateObject<ns3::ExponentialRandomVariable>(); r->SetAttribute("Mean",ns3::DoubleValue(1.0/(6000.0*load*(.7+.1*i)))); r->SetStream(100+i);rng.push_back(r);
  }
  for(uint32_t ue=0;ue<n*ues;ue++) {
   auto rx=ns3::Socket::CreateSocket(ueNodes.Get(ue),ns3::UdpSocketFactory::GetTypeId()); int bound=rx->Bind(ns3::InetSocketAddress(ns3::Ipv4Address::GetAny(),1234)); rx->SetRecvCallback(ns3::MakeCallback(&NrTrainingController::Receive,this)); receivers.push_back(rx);
   auto tx=ns3::Socket::CreateSocket(remote,ns3::UdpSocketFactory::GetTypeId()); int connected=tx->Connect(ns3::InetSocketAddress(ips.GetAddress(ue),1234)); senders.push_back(tx);
   if(diagnostics) { diagnostics->Event("bind",ue/ues,ue,0,0,bound); diagnostics->Event("connect",ue/ues,ue,0,0,connected); }
  }
 }
 ns3::Ptr<ns3::OpenGymSpace> GymActionSpace() {
  return ns3::CreateObject<ns3::OpenGymBoxSpace>(0,3,std::vector<uint32_t>{n},ns3::TypeNameGet<uint32_t>());
 }
 ns3::Ptr<ns3::OpenGymSpace> GymObservationSpace() {
  auto d=ns3::CreateObject<ns3::OpenGymDictSpace>();
  d->Add("state",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*7},ns3::TypeNameGet<float>()));
  d->Add("mask",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*4},ns3::TypeNameGet<float>()));
  d->Add("components",ns3::CreateObject<ns3::OpenGymBoxSpace>(0,1,std::vector<uint32_t>{n*5},ns3::TypeNameGet<float>()));
  return d;
 }
 ns3::Ptr<ns3::OpenGymDataContainer> GymObservation() {
  auto d=ns3::CreateObject<ns3::OpenGymDictContainer>();
  auto state=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*7});
  auto mask=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*4});
  auto components=ns3::CreateObject<ns3::OpenGymBoxContainer<float>>(std::vector<uint32_t>{n*5});
  for(uint32_t i=0;i<n;i++) {
   auto s=fsm.State(i);s[0]=Clamp01(ema[i]/15.0);s[1]=Clamp01(double(Backlog(i))/qmax);s[2]=Clamp01((sinr[i]+10)/40);s[6]=1;
   for(auto v:s)state->AddValue(v);for(auto v:fsm.ActionMask(i))mask->AddValue(float(v));
   const auto& st=stats[i];
   components->AddValue(formula::energy(power[i]));components->AddValue(formula::throughput(st.delivered*bytes*8.0,dt,ref));
   components->AddValue(formula::loss(st.overflow+st.expiry,st.start,st.arrivals));
   components->AddValue(formula::delay(st.delaySum,WaitingAge(i),st.delivered,Backlog(i),dmax));components->AddValue(switchingCost[i]);
  }
  d->Add("state",state);d->Add("mask",mask);d->Add("components",components);return d;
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
 void Start() { Tick(); for(uint32_t i=0;i<n;i++)ns3::Simulator::Schedule(ns3::Seconds(rng[i]->GetValue()),&NrTrainingController::Arrive,this,i); }
};
}
#endif
