#ifndef FYP_METHODOLOGY_FORMULAS_H
#define FYP_METHODOLOGY_FORMULAS_H
#include <algorithm>
#include <stdexcept>
namespace fyp::formula {
inline double clip(double x) { return std::clamp(x, 0.0, 1.0); }
inline double energy(double averageW) { return clip((22.7-averageW)/(22.7-1.1)); }
inline double throughput(double deliveredBits, double interval, double referenceBps) {
 if(interval<=0 || referenceBps<=0) throw std::invalid_argument("throughput reference");
 return clip(deliveredBits/interval/referenceBps);
}
inline double loss(double drops, double startQueue, double arrivals) {
 return clip(drops/std::max(1.0,startQueue+arrivals));
}
inline double delay(double deliveredDelaySum, double waitingAgeSum, double served, double waiting, double maxDelay) {
 if(maxDelay<=0) throw std::invalid_argument("max delay");
 return served+waiting>0 ? clip((deliveredDelaySum+waitingAgeSum)/(maxDelay*(served+waiting))) : 0;
}
inline double switching(bool changed, double duration) { return changed?clip(duration/.005):0; }
}
#endif
