#include "asm-env-v2.h"
#include <iostream>
#include <iomanip>
using namespace ns3;
int main(int argc,char** argv) {
 uint32_t numSbs=7,uesPerSbs=2,steps=1000,seed=13; double load=1;
 CommandLine c; c.AddValue("numSbs","SBSs",numSbs); c.AddValue("uesPerSbs","UEs",uesPerSbs); c.AddValue("steps","steps",steps); c.AddValue("seed","seed",seed); c.AddValue("load","load",load); c.Parse(argc,argv);
 RngSeedManager::SetSeed(seed); fyp::AsmEnvironment::Config cfg; cfg.numSbs=numSbs; cfg.uesPerSbs=uesPerSbs; cfg.loadScale=load; fyp::AsmEnvironment env(cfg);
 for(uint32_t k=0;k<=steps;k++) {
  std::cout<<std::setprecision(12)<<"@FYP {\"done\":"<<(k==steps?"true":"false")<<",\"state\":[";
  for(uint32_t i=0;i<numSbs;i++) for(uint32_t j=0;j<fyp::STATE_DIM;j++) { if(i||j)std::cout<<','; std::cout<<env.State(i)[j]; }
  std::cout<<"],\"mask\":[";
  for(uint32_t i=0;i<numSbs;i++) for(uint32_t j=0;j<4;j++) { if(i||j)std::cout<<','; std::cout<<env.ActionMask(i)[j]; }
  std::cout<<"],\"components\":[";
  for(uint32_t i=0;i<numSbs;i++) { if(i)std::cout<<','; auto r=env.RewardComponents(i); std::cout<<r.energy<<','<<r.throughput<<','<<r.loss<<','<<r.delay<<','<<r.switching; }
  std::cout<<"],\"metrics\":[";
  for(uint32_t i=0;i<numSbs;i++) { if(i)std::cout<<','; auto& s=env.GetSbs(i); std::cout<<"{\"sinr_db\":"<<s.sinrDb<<",\"sinr_samples\":0,\"delivered_packets\":"<<s.TotalServed()<<",\"arrivals\":"<<s.arrivals<<",\"drops\":"<<s.TotalDropped()<<",\"waiting\":"<<env.OwnedBacklog(i)<<",\"power_w\":"<<s.powerW<<'}'; }
  std::cout<<"]}"<<std::endl;
  if(k==steps)break;
  std::vector<fyp::SbsMode> actions; for(uint32_t i=0;i<numSbs;i++) { uint32_t a; if(!(std::cin>>a))return 2; if(a>3||!env.ActionMask(i)[a])return 3; actions.push_back(static_cast<fyp::SbsMode>(a)); } env.Step(actions);
 }
 Simulator::Destroy();
}
