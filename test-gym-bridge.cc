/*
 * test-gym-bridge.cc
 *
 * Runner for the ASM/OpenGym bridge.
 * Provides 100 environment steps for DDQN learning integration testing.
 * DDQN training itself runs on the Python side.
 */

#include "ns3/core-module.h"
#include "ns3/opengym-module.h"

#include "asm-gym-env.h"

using namespace ns3;
using namespace fyp;

NS_LOG_COMPONENT_DEFINE("AsmGymBridgeTest");

static void
NotifyGym(Ptr<AsmGymEnv> gymEnv, Time interval)
{
    // Notify() sends the current observation/reward to Python and waits for
    // Python's action. ExecuteActions() then advances AsmEnvironment by one step.
    gymEnv->Notify();

    Simulator::Schedule(interval, &NotifyGym, gymEnv, interval);
}

int
main(int argc, char* argv[])
{
    uint32_t openGymPort = 5555;
    uint32_t simSeed = 1;
    double simulationTime = 1.000; // 1 s = 1000 steps at 1 ms/step
    double envStepTime = 0.001;    // 1 ms FYP decision interval

    CommandLine cmd;
    cmd.AddValue("openGymPort",
                 "Port number for OpenGym. Default: 5555",
                 openGymPort);
    cmd.AddValue("simSeed",
                 "ns-3 RNG run number. Default: 1",
                 simSeed);
    cmd.AddValue("simTime",
                 "Simulation time in seconds. Default: 1.000",
                 simulationTime);
    cmd.AddValue("stepTime",
                 "OpenGym decision interval in seconds. Default: 0.001",
                 envStepTime);
    cmd.Parse(argc, argv);

    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(simSeed);

    AsmEnvironment::Config config;
    config.numSbs = 3;
    config.stepSeconds = envStepTime;

    Ptr<OpenGymInterface> openGymInterface =
        CreateObject<OpenGymInterface>(openGymPort);

    Ptr<AsmGymEnv> gymEnv =
        CreateObject<AsmGymEnv>(config);

    gymEnv->SetOpenGymInterface(openGymInterface);

    NS_LOG_UNCOND("=== ASM OpenGym bridge test ===");
    NS_LOG_UNCOND("OpenGym port : " << openGymPort);
    NS_LOG_UNCOND("Step time    : " << envStepTime << " s");
    NS_LOG_UNCOND("Sim time     : " << simulationTime << " s");
    NS_LOG_UNCOND("Number SBSs  : " << config.numSbs);
    NS_LOG_UNCOND("Control      : all SBSs Python controlled");

    // First notification at t=0 gives Python the initial state and mask.
    Simulator::Schedule(Seconds(0.0),
                        &NotifyGym,
                        gymEnv,
                        Seconds(envStepTime));

    Simulator::Stop(Seconds(simulationTime));
    Simulator::Run();

    openGymInterface->NotifySimulationEnd();
    Simulator::Destroy();

    NS_LOG_UNCOND("=== ASM OpenGym bridge test finished ===");

    return 0;
}
