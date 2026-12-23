// mbs_queue.h: the MBS offloading queue (packets of sleeping SBSs that the MBS serves, with a queue limit).
#ifndef FYP_MBS_ADMISSION_QUEUE_H
#define FYP_MBS_ADMISSION_QUEUE_H
#include <deque>
#include <map>
#include <vector>
#include <cstdint>
#include <stdexcept>
namespace fyp {
// Admission slots include queued AND in-flight packets. A successful send only
// removes the FIFO head; reception or deadline expiry releases its admission slot.
class MbsAdmissionQueue {
 std::vector<std::deque<uint32_t>> queues;
 std::map<uint32_t,uint32_t> admitted;
 uint32_t capacity, cursor=0;
public:
 MbsAdmissionQueue(uint32_t origins,uint32_t cap):queues(origins),capacity(cap) {
  if(!origins||!cap) throw std::invalid_argument("MBS queue dimensions");
 }
 bool Admit(uint32_t origin,uint32_t id) {
  if(admitted.count(id)||admitted.size()>=capacity)return false;
  queues.at(origin).push_back(id);admitted.emplace(id,origin);return true;
 }
 void Complete(uint32_t id) { admitted.erase(id); }
 uint32_t Occupancy() const {return admitted.size();}
 uint32_t Waiting() const {
  uint32_t count=0;for(const auto& q:queues)for(auto id:q)if(admitted.count(id))++count;return count;
 }
 double FreeFraction() const {return 1.0-double(Occupancy())/capacity;}
 template<class Send> uint32_t Serve(uint32_t budget,Send send) {
  uint32_t attempts=0,misses=0;
  while(attempts<budget&&misses<queues.size()) {
   auto origin=cursor;cursor=(cursor+1)%queues.size();auto& q=queues[origin];
   while(!q.empty()&&!admitted.count(q.front()))q.pop_front();
   if(q.empty()) {++misses;continue;}
   misses=0;++attempts;
   if(send(q.front())) q.pop_front(); // Failed sends keep their FIFO position.
  }
  return attempts;
 }
};
}
#endif
