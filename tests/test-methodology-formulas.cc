#include "methodology-formulas.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
void check(const char* name,double got,double expected) {
 if(std::abs(got-expected)>1e-12) throw std::runtime_error(name);
 std::cout<<"PASS "<<name<<" actual="<<got<<" expected="<<expected<<"\n";
}
template<class F> void rejects(const char* name,F f) {
 bool rejected=false; try { f(); } catch(const std::invalid_argument&) { rejected=true; }
 if(!rejected) throw std::runtime_error(name);
 std::cout<<"PASS "<<name<<"\n";
}
int main() { using namespace fyp::formula;
 // State, CP2 section 3.4.1.
 check("ema update",ema(0,10,.3),3); check("ema decay",ema(3,0,.3),2.1);
 check("traffic half",traffic(7.5,15),.5); check("traffic clipping",traffic(30,15),1);
 check("buffer half",buffer(50,100),.5); check("buffer clipping",buffer(150,100),1);
 check("sinr 10 dB",sinr(10,-10,30),.5); check("sinr upper clip",sinr(1e4,-10,30),1);
 check("sinr lower clip",sinr(.01,-10,30),0); check("sinr unmeasured",sinr(0,-10,30),0);
 check("sinr averages linear values",sinr((1+100)/2.0,-10,30),(10*std::log10(50.5)+10)/40);
 check("dwell half of own minimum",remaining(.005,.010),.5); check("dwell complete",remaining(0,.010),0);
 check("transition full",remaining(.0005,.0005),1); check("nothing required",remaining(.001,0),0);
 check("mbs free",mbsFree(10,4),.6); check("mbs overcommitted",mbsFree(10,12),0); check("mbs absent",mbsFree(0,0),0);
 // Reward terms, CP2 Table 5 (P_active = 22.7 W).
 check("full energy",energy(22.7,22.7),0); check("idle energy",energy(11.7,22.7),11.0/22.7);
 check("deep energy",energy(1.1,22.7),21.6/22.7); check("energy upper clip",energy(0,22.7),1);
 check("energy lower clip",energy(30,22.7),0);
 check("transition average energy",energy((11.7*.0005+1.95*.0005)/.001,22.7),15.875/22.7);
 check("throughput Mbps",throughputMbps(2,1200,.001),19.2);
 check("throughput normalized",throughput(2,1200,.001,96),.2);
 check("throughput zero",throughput(0,1200,.001,96),0); check("throughput clipping",throughput(100,1200,.001,96),1);
 check("loss served plus dropped",loss(3,7),.3); check("loss all dropped",loss(2,0),1);
 check("loss none",loss(0,5),0); check("loss no traffic",loss(0,0),0);
 check("delay served and waiting",delay(.010,.030,2,2,.050),.2);
 check("delay empty",delay(0,0,0,0,.05),0); check("delay clipping",delay(.2,0,1,0,.05),1);
 check("switch none",switching(false),0); check("switch initiated",switching(true),1);
 rejects("throughput reference",[]{throughput(1,1200,.001,0);});
 rejects("decision interval",[]{throughputMbps(1,1200,0);});
 rejects("active power reference",[]{energy(1,0);});
 rejects("sinr bounds",[]{sinr(1,30,-10);});
}
