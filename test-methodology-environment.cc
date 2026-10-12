#include "asm-env-v2.h"
#include <iostream>
#include <stdexcept>
using namespace fyp;
void check(bool pass,const char* name) {if(!pass)throw std::runtime_error(name);std::cout<<"PASS "<<name<<'\n';}
void near(double a,double b,const char* name) {check(std::abs(a-b)<1e-7,name);}
int main() {
 AsmEnvironment::Config c;c.numSbs=1;c.arrivalsPerSbsAtLoad1=0;c.mbsCapacityPerStep=0;AsmEnvironment env(c);
 check(env.State(0).size()==7,"seven state inputs"); check(env.ActionMask(0)==std::vector<uint32_t>({1,1,1,1}),"zero MBS capacity does not mask sleep");
 env.Step({SbsMode::SM3});near(env.State(0)[5],.8,"SM3 remaining transition 4ms");near(env.State(0)[3],0,"physical mode remains active during deactivation");near(env.RewardComponents(0).switching,0,"no switch cost before physical completion");
 check(env.ActionMask(0)==std::vector<uint32_t>({0,0,0,1}),"transition target mask");
 for(int k=0;k<4;k++)env.Step({SbsMode::SM3});
 near(env.State(0)[3],1,"SM3 scalar mode");near(env.State(0)[4],1,"SM3 dwell 10ms");near(env.RewardComponents(0).switching,1,"SM3 completion cost once");
 env.Step({SbsMode::ACTIVE}); check(env.GetSbs(0).Mode()==SbsMode::SM3,"wake blocked by dwell");near(env.RewardComponents(0).switching,0,"no repeated transition charge");
 for(int k=0;k<10;k++)env.Step({SbsMode::SM3});
 check(env.ActionMask(0)==std::vector<uint32_t>({1,0,0,1}),"no direct sleep-to-sleep");
 env.Step({SbsMode::ACTIVE});check(env.ActionMask(0)==std::vector<uint32_t>({1,0,0,0}),"wake transition mask");
 for(int k=0;k<4;k++)env.Step({SbsMode::ACTIVE});check(env.GetSbs(0).Mode()==SbsMode::ACTIVE,"wake completes exactly");near(env.RewardComponents(0).switching,1,"wake duration cost");
 AsmEnvironment fast(c);fast.Step({SbsMode::SM1});near(fast.GetSbs(0).transitionTimeThisStep,.0000355,"SM1 microsecond precision");near(fast.GetSbs(0).powerW,7.16685,"SM1 interval power integral");near(fast.State(0)[3],1.0/3,"SM1 scalar");near(fast.RewardComponents(0).switching,.0071,"SM1 physical switching cost");check(fast.ActionMask(0)[0]==1,"SM1 dwell elapsed at next decision");
 AsmEnvironment zero(c);zero.Step({SbsMode::ACTIVE});auto r=zero.RewardComponents(0);near(r.energy,11.0/21.6,"idle energy saving included");near(r.loss,0,"zero traffic loss");near(r.delay,0,"zero traffic delay");near(r.throughput,0,"zero traffic throughput");near(zero.Reward(0),r.energy,"exact overall weighted sum");
 for(float v:zero.State(0))check(v>=0&&v<=1,"bounded state");ns3::Simulator::Destroy();
}
