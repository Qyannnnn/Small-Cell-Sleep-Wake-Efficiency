#include "methodology-formulas.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
void check(const char* name,double got,double expected) {
 if(std::abs(got-expected)>1e-12) throw std::runtime_error(name);
 std::cout<<"PASS "<<name<<" actual="<<got<<" expected="<<expected<<"\n";
}
int main() { using namespace fyp::formula;
 check("full energy",energy(22.7),0); check("idle energy",energy(11.7),11.0/21.6);
 check("deep energy",energy(1.1),1); check("energy upper clip",energy(0),1);
 check("energy lower clip",energy(30),0);
 check("transition average energy",energy((11.7*.0005+1.95*.0005)/.001),15.875/21.6);
 check("throughput measured bits",throughput(2400*8,.001,96e6),.2);
 check("throughput zero",throughput(0,.001,96e6),0); check("throughput clipping",throughput(1e6,.001,96e6),1);
 check("loss available denominator",loss(3,8,2),.3); check("loss no arrivals backlog",loss(2,4,0),.5);
 check("loss zero",loss(0,0,0),0); check("loss clipping",loss(8,1,1),1);
 check("delay served and waiting",delay(.010,.030,2,2,.050),.2);
 check("delay empty",delay(0,0,0,0,.05),0); check("delay clipping",delay(.2,0,1,0,.05),1);
 check("switch none",switching(false,.005),0); check("switch SM1",switching(true,.0000355),.0071);
 check("switch SM2",switching(true,.0005),.1); check("switch SM3",switching(true,.005),1);
 bool rejected=false; try { throughput(1,0,1); } catch(const std::invalid_argument&) { rejected=true; }
 if(!rejected) return 2;
}
