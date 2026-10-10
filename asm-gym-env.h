/*
 * asm-gym-env.h
 *
 * OpenGym adapter for the verified ASM Environment V1.
 *
 * This class does NOT implement traffic, queues, power, ASM timing, reward,
 * or action feasibility. Those remain inside asm-env-v2.h.
 */

#ifndef ASM_GYM_ENV_H
#define ASM_GYM_ENV_H

#include "asm-env-v2.h"
#include "ns3/opengym-module.h"

namespace fyp
{

class AsmGymEnv : public ns3::OpenGymEnv
{
  public:
    static ns3::TypeId GetTypeId();

    AsmGymEnv();
    explicit AsmGymEnv(const AsmEnvironment::Config& config);
    ~AsmGymEnv() override;

    ns3::Ptr<ns3::OpenGymSpace> GetObservationSpace() override;
    ns3::Ptr<ns3::OpenGymSpace> GetActionSpace() override;

    bool GetGameOver() override;
    ns3::Ptr<ns3::OpenGymDataContainer> GetObservation() override;
    float GetReward() override;
    std::string GetExtraInfo() override;

    bool ExecuteActions(
        ns3::Ptr<ns3::OpenGymDataContainer> action) override;

    const AsmEnvironment& GetEnvironment() const;

  protected:
    void DoDispose() override;

  private:
    AsmEnvironment m_env;
};

} // namespace fyp

#endif // ASM_GYM_ENV_H
