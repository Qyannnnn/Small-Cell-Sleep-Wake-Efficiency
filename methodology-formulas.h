#ifndef FYP_METHODOLOGY_FORMULAS_H
#define FYP_METHODOLOGY_FORMULAS_H
// State and reward equations from "CP2 proposal.docx", section 3.4.1 (state)
// and section 3.4.4 / Table 5 (reward). Shared by the logical and NR backends.
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace fyp::formula {
inline double clip(double x) { return std::clamp(x, 0.0, 1.0); }

// ---- State (section 3.4.1) ----
// Traffic: lambda(t)=(1-alpha)lambda(t-1)+alpha A(t); normalized min(lambda/lambda_max,1).
inline double ema(double previous, double arrivals, double alpha) { return (1-alpha)*previous+alpha*arrivals; }
inline double traffic(double estimate, double maxTraffic) {
 if(maxTraffic<=0) throw std::invalid_argument("traffic reference");
 return std::min(estimate/maxTraffic,1.0);
}
// Buffer: Q_i(t)/Q_i^max, Q_i = packets waiting in the SBS's own buffer (MBS-held packets excluded).
inline double buffer(double localQueue, double maxQueue) {
 if(maxQueue<=0) throw std::invalid_argument("buffer capacity");
 return clip(localQueue/maxQueue);
}
// SINR: linear average over the SBS's UEs, converted to dB, clip((dB-min)/(max-min),0,1).
inline double sinr(double meanLinear, double minDb, double maxDb) {
 if(maxDb<=minDb) throw std::invalid_argument("SINR reference bounds");
 if(meanLinear<=0) return 0;
 return clip((10*std::log10(meanLinear)-minDb)/(maxDb-minDb));
}
// Dwell and transition: min(1, max(0, T_required - T_elapsed)/T_required); 0 when nothing is required.
inline double remaining(double remainingSeconds, double requiredSeconds) {
 return requiredSeconds>0 ? std::min(1.0,std::max(0.0,remainingSeconds)/requiredSeconds) : 0;
}
// MBS capacity: max(0, C_max - C_used(t))/C_max; no MBS capacity gives 0.
inline double mbsFree(double maxCapacity, double usedCapacity) {
 return maxCapacity>0 ? std::max(0.0,maxCapacity-usedCapacity)/maxCapacity : 0;
}

// ---- Reward terms (Table 5) ----
// Energy: min(1, max(0, (P_active - P_avg)/P_active)).
inline double energy(double averageW, double activeW) {
 if(activeW<=0) throw std::invalid_argument("active reference power");
 return std::min(1.0,std::max(0.0,(activeW-averageW)/activeW));
}
// Throughput: R = N_served * B_pkt * 8 / (dt * 1e6) Mbps; normalized min(1, R/R_ref).
inline double throughputMbps(double servedPackets, double packetBytes, double interval) {
 if(interval<=0) throw std::invalid_argument("decision interval");
 return servedPackets*packetBytes*8/(interval*1e6);
}
inline double throughput(double servedPackets, double packetBytes, double interval, double referenceMbps) {
 if(referenceMbps<=0) throw std::invalid_argument("throughput reference");
 return std::min(1.0,throughputMbps(servedPackets,packetBytes,interval)/referenceMbps);
}
// Packet loss: N_drop / max(1, N_served + N_drop), drops counted at the SBS and at the MBS.
inline double loss(double drops, double served) { return drops/std::max(1.0,served+drops); }
// Delay: D = (sum of delivered delays + sum of waiting ages) / max(1, N_served + N_wait);
// normalized min(1, D/D_max).
inline double delay(double deliveredDelaySum, double waitingAgeSum, double served, double waiting, double maxDelay) {
 if(maxDelay<=0) throw std::invalid_argument("max delay");
 const double average=(deliveredDelaySum+waitingAgeSum)/std::max(1.0,served+waiting);
 return std::min(1.0,average/maxDelay);
}
// Switching: 1 if the SBS initiates a mode transition in this step, otherwise 0.
inline double switching(bool initiated) { return initiated?1:0; }
}
#endif
