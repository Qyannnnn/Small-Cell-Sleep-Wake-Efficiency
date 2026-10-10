/*
 * test-asm-env-v2.cc
 *
 * Output terminology:
 *   buffer       = packets still waiting in the SBS FIFO queue
 *   servedBySbs  = packets delivered by the SBS during this step
 *   servedByMbs  = packets delivered by the MBS during this step
 *   throughput   = temporary logical throughput, not radio throughput yet
 */

#include "asm-env-v2.h"

#include <set>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace fyp;

static const char* ModeName(SbsMode mode)
{
    switch (mode)
    {
        case SbsMode::ACTIVE: return "ACTIVE";
        case SbsMode::SM1: return "SM1";
        case SbsMode::SM2: return "SM2";
        case SbsMode::SM3: return "SM3";
    }
    return "UNKNOWN";
}

static void PrintStep(const AsmEnvironment& env)
{
    std::cout
        << "\nStep " << env.CurrentStep()
        << " time=" << std::fixed << std::setprecision(3)
        << env.CurrentTime() * 1000.0 << " ms"
        << " MBS-free=" << env.MbsFreeCapacity() << "\n";

    for (uint32_t i = 0; i < env.NumSbs(); ++i)
    {
        const SmallCell& sbs = env.GetSbs(i);
        const auto state = env.State(i);

        std::cout
            << "SBS" << i
            << " mode=" << ModeName(sbs.Mode())
            << " localQ=" << sbs.QueueSize()
            << " mbsQ=" << env.MbsQueueSize(i)
            << " totalQ=" << env.OwnedBacklog(i)
            << "/" << env.GetConfig().qMax
            << " arrivals=" << sbs.arrivals
            << " servedBySbs=" << sbs.servedBySbs
            << " servedByMbs=" << sbs.servedByMbs
            << " throughput=" << std::setprecision(3)
            << env.ThroughputMbps(i) << " Mbps"
            << " overflowDrop=" << sbs.dropOverflow
            << " delayDrop=" << sbs.dropDelay
            << " selfFrac=" << sbs.SelfServiceFraction()
            << " mbsFrac=" << sbs.MbsServiceFraction()
            << " power=" << std::setprecision(2)
            << sbs.powerW << " W"
            << " meanDelay=" << std::setprecision(3)
            << sbs.MeanDelay() * 1000.0 << " ms"
            << " reward=" << env.Reward(i)
            << " switch=" << (sbs.switchAcceptedThisStep ? 1 : 0)
            << "\n";

        std::cout << "  state=[";
        for (size_t k = 0; k < state.size(); ++k)
        {
            std::cout << std::setprecision(3) << state[k];
            if (k + 1 < state.size()) std::cout << ", ";
        }
        std::cout << "]\n";
    }
}

static void NormalTest()
{
    std::cout
        << "\n============================================================\n"
        << "TEST A: NORMAL LOAD + PARTIAL-STEP TRANSITION\n"
        << "============================================================\n";

    AsmEnvironment::Config cfg;
    cfg.sbsCapacityPerStep = 10;
    cfg.mbsCapacityPerStep = 20;
    cfg.arrivalsPerSbsAtLoad1 = 6.0;
    cfg.qMax = 50;
    cfg.dMaxSeconds = 50e-3;
    cfg.stepSeconds = 1e-3;
    cfg.packetSizeBytes = 1200;

    AsmEnvironment env(cfg);

    for (int i = 0; i < 3; ++i)
    {
        env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
        PrintStep(env);
    }

    std::cout << "\n>>> Request SBS0 -> SM2\n";
    env.Step({SbsMode::SM2, SbsMode::ACTIVE});
    PrintStep(env);

    for (int i = 0; i < 3; ++i)
    {
        env.Step({SbsMode::SM2, SbsMode::ACTIVE});
        PrintStep(env);
    }

    std::cout << "\n>>> Request SBS0 -> ACTIVE\n";
    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);
}

static void StressTest()
{
    std::cout
        << "\n============================================================\n"
        << "TEST B: BOTH SBSs SLEEP + CONGESTION + RR + DROPS\n"
        << "============================================================\n";

    AsmEnvironment::Config cfg;

    // Intentionally overloaded to prove queue/drop behaviour.
    cfg.sbsCapacityPerStep = 5;
    cfg.mbsCapacityPerStep = 5;
    cfg.arrivalsPerSbsAtLoad1 = 10.0;
    cfg.qMax = 12;
    cfg.dMaxSeconds = 3e-3;
    cfg.stepSeconds = 1e-3;
    cfg.packetSizeBytes = 1200;

    AsmEnvironment env(cfg);

    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);

    std::cout << "\n>>> Request BOTH SBSs -> SM2\n";

    for (int i = 0; i < 10; ++i)
    {
        env.Step({SbsMode::SM2, SbsMode::SM2});
        PrintStep(env);
    }

    std::cout
        << "\nWatch for:\n"
        << "  buffer growing when arrivals exceed service\n"
        << "  servedByMbs alternating fairly between SBS0/SBS1\n"
        << "  overflowDrop when buffer is full\n"
        << "  delayDrop when waiting time reaches Dmax\n";
}

static void PrintMask(const AsmEnvironment& env, uint32_t sbsId)
{
    const auto mask = env.ActionMask(sbsId);

    std::cout
        << "  mask SBS" << sbsId
        << " [ACTIVE, SM1, SM2, SM3] = [";

    for (size_t i = 0; i < mask.size(); ++i)
    {
        std::cout << mask[i];
        if (i + 1 < mask.size()) std::cout << ", ";
    }

    std::cout << "]   (1=feasible, 0=blocked)\n";
}

static void Sm3MaskTest()
{
    std::cout
        << "\n============================================================\n"
        << "TEST C: SM3 TRANSITION + DWELL + ACTION MASK\n"
        << "============================================================\n";

    AsmEnvironment::Config cfg;

    cfg.sbsCapacityPerStep = 10;
    cfg.mbsCapacityPerStep = 20;
    cfg.arrivalsPerSbsAtLoad1 = 2.0; // light traffic: focus on FSM/mask
    cfg.qMax = 50;
    cfg.dMaxSeconds = 50e-3;
    cfg.stepSeconds = 1e-3;
    cfg.packetSizeBytes = 1200;

    AsmEnvironment env(cfg);

    // Initial ACTIVE state.
    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);
    PrintMask(env, 0);

    std::cout
        << "\n>>> Request SBS0 -> SM3\n"
        << "SM3 deactivation time = 5 ms, so the transition should span\n"
        << "five 1-ms environment steps. During those steps other actions\n"
        << "must be blocked.\n";

    // First transition step.
    env.Step({SbsMode::SM3, SbsMode::ACTIVE});
    PrintStep(env);
    PrintMask(env, 0);

    // Continue the 5 ms transition.
    for (int i = 0; i < 4; ++i)
    {
        // Deliberately ask for SM1 once during transition.
        // It must be ignored because the transition is still in progress.
        const SbsMode requested =
            (i == 1) ? SbsMode::SM1 : SbsMode::SM3;

        if (i == 1)
        {
            std::cout
                << "\n>>> MASK TEST: request SBS0 -> SM1 while "
                << "transitioning to SM3 (must be blocked)\n";
        }

        env.Step({requested, SbsMode::ACTIVE});
        PrintStep(env);
        PrintMask(env, 0);
    }

    std::cout
        << "\n>>> SBS0 should now be steadily in SM3.\n"
        << "SM3 minimum dwell = 10 ms. During dwell, ACTIVE/SM1/SM2\n"
        << "must be blocked and only SM3 should be feasible.\n";

    // Hold through 10 ms minimum dwell.
    for (int i = 0; i < 10; ++i)
    {
        // Try ACTIVE early once; it must be ignored while dwell is unfinished.
        const SbsMode requested =
            (i == 2) ? SbsMode::ACTIVE : SbsMode::SM3;

        if (i == 2)
        {
            std::cout
                << "\n>>> MASK TEST: request SBS0 -> ACTIVE before "
                << "SM3 minimum dwell completes (must be blocked)\n";
        }

        env.Step({requested, SbsMode::ACTIVE});
        PrintStep(env);
        PrintMask(env, 0);
    }

    std::cout
        << "\n>>> Dwell should now be complete.\n"
        << "Direct SM3 -> SM1 must still be blocked because a sleeping SBS\n"
        << "must return to ACTIVE before entering another sleep mode.\n";

    PrintMask(env, 0);

    env.Step({SbsMode::SM1, SbsMode::ACTIVE});
    PrintStep(env);
    PrintMask(env, 0);

    std::cout
        << "\n>>> Now request SBS0 -> ACTIVE.\n"
        << "SM3 wake-up time = 5 ms, so waking should also span five\n"
        << "1-ms steps with no SBS self-service during transition.\n";

    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);
    PrintMask(env, 0);

    for (int i = 0; i < 4; ++i)
    {
        env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
        PrintStep(env);
        PrintMask(env, 0);
    }

    std::cout
        << "\n>>> SBS0 should now be ACTIVE again.\n";
    PrintMask(env, 0);
}

static void StickyOffloadTest()
{
    std::cout << "\n========================================\n";
    std::cout << "TEST D: STICKY MBS OFFLOADING\n";
    std::cout << "========================================\n";

    AsmEnvironment::Config cfg;
    cfg.numSbs = 2;
    cfg.sbsCapacityPerStep = 1;
    cfg.mbsCapacityPerStep = 1;
    cfg.arrivalsPerSbsAtLoad1 = 30.0;
    cfg.qMax = 1000;
    cfg.dMaxSeconds = 1.0;
    cfg.stepSeconds = 1e-3;
    cfg.packetSizeBytes = 1200;

    AsmEnvironment env(cfg);

    // Step 1: Build a local backlog.
    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);

    if (env.GetSbs(0).QueueSize() == 0)
    {
        throw std::runtime_error(
            "TEST D FAIL: No initial SBS backlog");
    }

    // Step 2: Offload local backlog by entering SM2.
    env.Step({SbsMode::SM2, SbsMode::ACTIVE});
    PrintStep(env);

    if (env.GetSbs(0).QueueSize() != 0)
    {
        throw std::runtime_error(
            "TEST D FAIL: Local backlog was not offloaded");
    }

    if (env.MbsQueueSize(0) == 0)
    {
        throw std::runtime_error(
            "TEST D FAIL: No MBS-owned backlog");
    }

    // Wait for SM2 dwell time, then request ACTIVE.
    // Keep checking that MBS-owned packets are not
    // transferred back to the SBS queue.
    bool fullyAwake = false;
    uint32_t checks = 0;

    for (uint32_t step = 0; step < 20; ++step)
    {
        const size_t mbsBefore = env.MbsQueueSize(0);

        env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
        PrintStep(env);

        const SmallCell& sbs = env.GetSbs(0);
        const size_t mbsAfter = env.MbsQueueSize(0);

        // MBS can serve at most one packet per step.
        // Additional new arrivals may increase its queue.
        if (mbsAfter + cfg.mbsCapacityPerStep < mbsBefore)
        {
            throw std::runtime_error(
                "TEST D FAIL: MBS backlog moved or disappeared");
        }

        // While SBS0 is unavailable, its local queue must stay empty.
        if (!sbs.CanServeByItself() && sbs.QueueSize() != 0)
        {
            throw std::runtime_error(
                "TEST D FAIL: Unavailable SBS has local packets");
        }

        if (env.OwnedBacklog(0) !=
            sbs.QueueSize() + env.MbsQueueSize(0))
        {
            throw std::runtime_error(
                "TEST D FAIL: Queue accounting mismatch");
        }

        ++checks;

        if (sbs.CanServeByItself())
        {
            fullyAwake = true;

            // Previously offloaded packets must still be
            // present in the MBS queue after full wake-up.
            if (env.MbsQueueSize(0) == 0)
            {
                throw std::runtime_error(
                    "TEST D FAIL: MBS backlog vanished after wake");
            }

            break;
        }
    }

    if (!fullyAwake)
    {
        throw std::runtime_error(
            "TEST D FAIL: SBS0 never reached fully ACTIVE");
    }

    // One more ACTIVE step: SBS0 should serve its new local
    // arrivals while the MBS continues serving old backlog.
    const size_t mbsBefore = env.MbsQueueSize(0);

    env.Step({SbsMode::ACTIVE, SbsMode::ACTIVE});
    PrintStep(env);

    if (!env.GetSbs(0).CanServeByItself())
    {
        throw std::runtime_error(
            "TEST D FAIL: SBS0 did not remain ACTIVE");
    }

    if (env.MbsQueueSize(0) + cfg.mbsCapacityPerStep < mbsBefore)
    {
        throw std::runtime_error(
            "TEST D FAIL: Sticky backlog disappeared after wake");
    }

    std::cout
        << "\nTEST D PASSED: Full wake-up and sticky offloading verified. "
        << checks << " wake-sequence checks.\n";
}

static void QueueInvariantTest()
{
    std::cout << "\n========================================\n";
    std::cout << "TEST E: AUTOMATED QUEUE INVARIANTS\n";
    std::cout << "========================================\n";

    AsmEnvironment::Config cfg;
    cfg.numSbs = 2;
    cfg.sbsCapacityPerStep = 5;
    cfg.mbsCapacityPerStep = 6;
    cfg.arrivalsPerSbsAtLoad1 = 12.0;
    cfg.qMax = 30;
    cfg.dMaxSeconds = 0.010;
    cfg.stepSeconds = 0.001;

    AsmEnvironment env(cfg);

    uint32_t checks = 0;

    for (uint32_t step = 0; step < 100; ++step)
    {
        // Alternate between ACTIVE and SM2 every 20 steps.
        const SbsMode mode =
            ((step / 20) % 2 == 0)
                ? SbsMode::ACTIVE
                : SbsMode::SM2;

        env.Step({mode, mode});

        uint32_t totalMbsServed = 0;

        for (uint32_t i = 0; i < env.NumSbs(); ++i)
        {
            const SmallCell& sbs = env.GetSbs(i);

            // Invariant 1: Combined queue never exceeds qMax.
            if (env.OwnedBacklog(i) > cfg.qMax)
            {
                throw std::runtime_error(
                    "TEST E FAIL: Queue exceeds qMax");
            }
            ++checks;

            // Invariant 2: Queue accounting is consistent.
            if (env.OwnedBacklog(i) !=
                sbs.QueueSize() + env.MbsQueueSize(i))
            {
                throw std::runtime_error(
                    "TEST E FAIL: Queue accounting mismatch");
            }
            ++checks;

            // Invariant 3: Sleeping SBS cannot serve packets.
            if (sbs.SelfServiceFraction() == 0.0 &&
                sbs.servedBySbs != 0)
            {
                throw std::runtime_error(
                    "TEST E FAIL: Unavailable SBS served packets");
            }
            ++checks;

            // Invariant 4: SBS service never exceeds capacity.
            if (sbs.servedBySbs > cfg.sbsCapacityPerStep)
            {
                throw std::runtime_error(
                    "TEST E FAIL: SBS capacity exceeded");
            }
            ++checks;

            totalMbsServed += sbs.servedByMbs;
        }

        // Invariant 5: Shared MBS service capacity is respected.
        if (totalMbsServed > cfg.mbsCapacityPerStep)
        {
            throw std::runtime_error(
                "TEST E FAIL: MBS capacity exceeded");
        }
        ++checks;
    }

    std::cout
        << "TEST E PASSED: "
        << checks
        << " invariant checks across 100 steps.\n";
}

static void PacketConservationTest()
{
    std::cout << "\n========================================\n";
    std::cout << "TEST F: PACKET CONSERVATION\n";
    std::cout << "========================================\n";

    AsmEnvironment::Config cfg;
    cfg.numSbs = 2;
    cfg.uesPerSbs = 2;
    cfg.sbsCapacityPerStep = 4;
    cfg.mbsCapacityPerStep = 3;
    cfg.arrivalsPerSbsAtLoad1 = 12.0;
    cfg.qMax = 25;
    cfg.dMaxSeconds = 0.005;
    cfg.stepSeconds = 0.001;

    AsmEnvironment env(cfg);

    uint32_t checks = 0;

    for (uint32_t step = 0; step < 200; ++step)
    {
        std::vector<size_t> before(env.NumSbs());

        for (uint32_t i = 0; i < env.NumSbs(); ++i)
        {
            before[i] = env.OwnedBacklog(i);
        }

        // Exercise ACTIVE, SM1, SM2, and SM3.
        // Different SBSs receive different action requests.
        const SbsMode actions[] = {
            SbsMode::ACTIVE,
            SbsMode::SM1,
            SbsMode::SM2,
            SbsMode::SM3
        };

        const SbsMode mode0 = actions[(step / 25) % 4];
        const SbsMode mode1 = actions[((step / 25) + 2) % 4];

        env.Step({mode0, mode1});

        for (uint32_t i = 0; i < env.NumSbs(); ++i)
        {
            const SmallCell& sbs = env.GetSbs(i);

            const uint64_t lhs =
                static_cast<uint64_t>(before[i]) +
                sbs.arrivals;

            const uint64_t rhs =
                static_cast<uint64_t>(env.OwnedBacklog(i)) +
                sbs.servedBySbs +
                sbs.servedByMbs +
                sbs.dropOverflow +
                sbs.dropDelay;

            if (lhs != rhs)
            {
                std::cerr
                    << "Conservation mismatch at step "
                    << env.CurrentStep()
                    << " SBS" << i
                    << ": before=" << before[i]
                    << " arrivals=" << sbs.arrivals
                    << " after=" << env.OwnedBacklog(i)
                    << " servedSbs=" << sbs.servedBySbs
                    << " servedMbs=" << sbs.servedByMbs
                    << " overflow=" << sbs.dropOverflow
                    << " delayDrop=" << sbs.dropDelay
                    << "\n";

                throw std::runtime_error(
                    "TEST F FAIL: Packet conservation violated");
            }

            ++checks;
        }
    }

    std::cout
        << "TEST F PASSED: "
        << checks
        << " packet conservation checks across 200 steps.\n";
}

static void FifoRoundRobinTest()
{
    std::cout << "\n========================================\n";
    std::cout << "TEST G: FIFO AND ROUND ROBIN\n";
    std::cout << "========================================\n";

    AsmEnvironment::Config cfg;
    cfg.numSbs = 2;
    cfg.uesPerSbs = 2;
    cfg.sbsCapacityPerStep = 2;
    cfg.mbsCapacityPerStep = 1;
    cfg.arrivalsPerSbsAtLoad1 = 30.0;
    cfg.qMax = 10000;
    cfg.dMaxSeconds = 1.0;
    cfg.stepSeconds = 0.001;

    AsmEnvironment env(cfg);

    std::set<uint64_t> servedIds;
    uint64_t lastSbsId[2] = {0, 0};
    uint64_t lastMbsId[2] = {0, 0};
    bool seenSbs[2] = {false, false};
    bool seenMbs[2] = {false, false};

    uint32_t sbsChecks = 0;
    uint32_t mbsChecks = 0;
    uint32_t rrChecks = 0;

    bool previousBothBacklogged = false;
    int previousMbsOrigin = -1;

    for (uint32_t step = 0; step < 80; ++step)
    {
        // ACTIVE first, then sleep, then wake up.
        const SbsMode mode =
            (step >= 10 && step < 50)
                ? SbsMode::SM2
                : SbsMode::ACTIVE;

        env.Step({mode, mode});

        int currentMbsOrigin = -1;
        uint32_t mbsServedThisStep = 0;

        for (const auto& record : env.GetLastServiceTrace())
        {
            const uint32_t home = record.packet.homeSbsId;
            const uint64_t id = record.packet.packetId;

            if (home >= 2)
                throw std::runtime_error(
                    "TEST G FAIL: Invalid packet origin");

            if (!servedIds.insert(id).second)
                throw std::runtime_error(
                    "TEST G FAIL: Packet served twice");

            if (record.servedByMbs)
            {
                if (seenMbs[home] && id <= lastMbsId[home])
                    throw std::runtime_error(
                        "TEST G FAIL: MBS FIFO order violated");

                lastMbsId[home] = id;
                seenMbs[home] = true;
                currentMbsOrigin = static_cast<int>(home);
                ++mbsServedThisStep;
                ++mbsChecks;
            }
            else
            {
                if (seenSbs[home] && id <= lastSbsId[home])
                    throw std::runtime_error(
                        "TEST G FAIL: SBS FIFO order violated");

                lastSbsId[home] = id;
                seenSbs[home] = true;
                ++sbsChecks;
            }
        }

        // Both MBS origin queues still contain packets
        // after service, so both were eligible for service.
        const bool bothBacklogged =
            env.MbsQueueSize(0) > 0 &&
            env.MbsQueueSize(1) > 0;

        if (bothBacklogged)
        {
            if (mbsServedThisStep != 1)
                throw std::runtime_error(
                    "TEST G FAIL: Expected one MBS delivery");

            if (previousBothBacklogged)
            {
                if (currentMbsOrigin == previousMbsOrigin)
                    throw std::runtime_error(
                        "TEST G FAIL: Round Robin did not alternate");

                ++rrChecks;
            }

            previousMbsOrigin = currentMbsOrigin;
            previousBothBacklogged = true;
        }
        else
        {
            previousBothBacklogged = false;
        }
    }

    if (!seenSbs[0] || !seenSbs[1] ||
        !seenMbs[0] || !seenMbs[1] ||
        rrChecks < 5)
    {
        throw std::runtime_error(
            "TEST G FAIL: Insufficient FIFO/RR coverage");
    }

    std::cout
        << "TEST G PASSED: "
        << sbsChecks << " SBS FIFO records, "
        << mbsChecks << " MBS FIFO records, "
        << rrChecks << " Round-Robin checks.\n";
} 

int main()
{
    std::cout << "=== V1 ASM Environment Verification ===\n";
    NormalTest();
    StressTest();
    Sm3MaskTest();
    StickyOffloadTest();
    QueueInvariantTest();
    PacketConservationTest();
    FifoRoundRobinTest();
    std::cout << "\n=== Verification complete ===\n";
    return 0;
}
