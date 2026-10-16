#include "asm-env-v2.h"
#include <iostream>
#include <stdexcept>
using namespace fyp;
void check(bool pass,const char* name) {if(!pass)throw std::runtime_error(name);std::cout<<"PASS "<<name<<'\n';}
void near(double a,double b,const char* name) {check(std::abs(a-b)<1e-7,name);}
void mode(const std::vector<float>& s,SbsMode m,const char* name) {
 for(uint32_t k=0;k<NUM_MODES;k++) if(s[STATE_MODE+k]!=(k==uint32_t(m)?1.0f:0.0f)) check(false,name);
 check(true,name);
}
int main() {
 AsmEnvironment::Config c;c.numSbs=1;c.arrivalsPerSbsAtLoad1=0;c.mbsCapacityPerStep=0;AsmEnvironment env(c);
 check(env.State(0).size()==10,"ten state inputs");mode(env.State(0),SbsMode::ACTIVE,"initial ACTIVE one-hot");
 check(env.ActionMask(0)==std::vector<uint32_t>({1,1,1,1}),"zero MBS capacity does not mask sleep");
 near(env.State(0)[STATE_MBS_FREE],0,"no MBS capacity gives zero free capacity");
 env.Step({SbsMode::SM3});near(env.State(0)[STATE_TRANSITION],.8,"SM3 remaining transition 4 of 5 ms");
 mode(env.State(0),SbsMode::ACTIVE,"physical mode remains ACTIVE during deactivation");near(env.RewardComponents(0).switching,1,"switch cost when transition is initiated");
 check(env.ActionMask(0)==std::vector<uint32_t>({0,0,0,1}),"transition target mask");
 env.Step({SbsMode::SM3});near(env.RewardComponents(0).switching,0,"no switch cost while transition continues");
 for(int k=0;k<3;k++)env.Step({SbsMode::SM3});
 mode(env.State(0),SbsMode::SM3,"SM3 one-hot");near(env.State(0)[STATE_DWELL],1,"SM3 dwell full 10 of 10 ms");
 near(env.State(0)[STATE_TRANSITION],0,"no transition after completion");near(env.RewardComponents(0).switching,0,"no switch cost at completion");
 env.Step({SbsMode::ACTIVE}); check(env.GetSbs(0).Mode()==SbsMode::SM3,"wake blocked by dwell");
 near(env.State(0)[STATE_DWELL],.9,"SM3 dwell normalized by its own minimum");near(env.RewardComponents(0).switching,0,"blocked request is not a switch");
 for(int k=0;k<10;k++)env.Step({SbsMode::SM3});
 check(env.ActionMask(0)==std::vector<uint32_t>({1,0,0,1}),"no direct sleep-to-sleep");near(env.State(0)[STATE_DWELL],0,"dwell complete");
 env.Step({SbsMode::ACTIVE});check(env.ActionMask(0)==std::vector<uint32_t>({1,0,0,0}),"wake transition mask");
 near(env.RewardComponents(0).switching,1,"wake initiation cost");near(env.State(0)[STATE_TRANSITION],.8,"SM3 wake remaining 4 of 5 ms");
 for(int k=0;k<4;k++)env.Step({SbsMode::ACTIVE});
 check(env.GetSbs(0).Mode()==SbsMode::ACTIVE,"wake completes exactly");
 mode(env.State(0),SbsMode::ACTIVE,"ACTIVE one-hot after wake");near(env.RewardComponents(0).switching,0,"wake completion not charged again");
 AsmEnvironment fast(c);fast.Step({SbsMode::SM1});near(fast.GetSbs(0).transitionTimeThisStep,.0000355,"SM1 microsecond precision");
 near(fast.GetSbs(0).powerW,7.16685,"SM1 interval power integral");near(fast.RewardComponents(0).energy,(22.7-7.16685)/22.7,"SM1 energy saving");
 mode(fast.State(0),SbsMode::SM1,"SM1 one-hot");near(fast.RewardComponents(0).switching,1,"SM1 switching cost");check(fast.ActionMask(0)[0]==1,"SM1 dwell elapsed at next decision");
 AsmEnvironment zero(c);zero.Step({SbsMode::ACTIVE});auto r=zero.RewardComponents(0);near(r.energy,11.0/22.7,"idle energy saving included");
 near(r.loss,0,"zero traffic loss");near(r.delay,0,"zero traffic delay");near(r.throughput,0,"zero traffic throughput");near(zero.Reward(0),r.energy,"exact overall weighted sum");
 for(float v:zero.State(0))check(v>=0&&v<=1,"bounded state");
 AsmEnvironment::Config m=c;m.mbsCapacityPerStep=4;AsmEnvironment mbs(m);near(mbs.State(0)[STATE_MBS_FREE],1,"MBS fully free before first step");
 AsmEnvironment::Config q=c;q.arrivalsPerSbsAtLoad1=6;q.sbsCapacityPerStep=0;q.dMaxSeconds=1;AsmEnvironment queue(q);
 for(int k=0;k<3;k++)queue.Step({SbsMode::ACTIVE});
 check(queue.GetSbs(0).QueueSize()>0,"unserved packets wait locally");near(queue.State(0)[STATE_BUFFER],queue.GetSbs(0).QueueSize()/100.0,"buffer is local queue over 100");
 queue.Step({SbsMode::SM2});check(queue.OwnedBacklog(0)>0&&queue.GetSbs(0).QueueSize()==0,"sleep moves packets to MBS queue");
 near(queue.State(0)[STATE_BUFFER],0,"MBS-held packets excluded from SBS buffer");
 ns3::Simulator::Destroy();
}
