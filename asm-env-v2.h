/*
 * asm-env-v2.h
 * FYP: Energy-Efficient Sleep-Wake Scheduling for Small Cell Base Stations.
 *
 * Current scope: logical environment with per-SBS FIFO queues, sticky
 * MBS offload queues, packet ownership, sleep/wake FSM, and temporary
 * capacity-based delivery / placeholder SINR.
 *
 * The DDQN, FedAvg, ns3-gym bridge, and real 5G-LENA radio measurements
 * are integrated separately; this header does not implement them.
 * Defaults (2 SBS x 2 UE) are for smoke testing; final study uses 7 x 20.
 */

#ifndef ASM_ENV_H
#define ASM_ENV_H

#include "ns3/core-module.h"
#include "methodology-formulas.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

namespace fyp

{

// ============================================================================
// 1. BASIC CONSTANTS

// ============================================================================
enum class SbsMode : uint32_t
{
    ACTIVE = 0,
    SM1 = 1,
    SM2 = 2,
    SM3 = 3
};
enum class TransitionPhase : uint32_t
{
    STEADY = 0,
    DEACTIVATING = 1,
    WAKING = 2
};
static constexpr uint32_t NUM_MODES = 4;
static constexpr uint32_t STATE_DIM = 7;
// Power model from the current proposal.
static constexpr double POWER_ACTIVE_FULL = 22.70;
static constexpr double POWER_ACTIVE_IDLE = 11.70;
static constexpr double POWER_MODE[NUM_MODES] = {
    POWER_ACTIVE_FULL, // ACTIVE
    7.00,              // SM1
    1.95,              // SM2
    1.10               // SM3
};

// Timing values in seconds.
// Index order: ACTIVE, SM1, SM2, SM3.
static constexpr double DEACT_TIME[NUM_MODES] = {
    0.0,
    35.5e-6,
    0.5e-3,
    5.0e-3
};
static constexpr double MIN_DWELL_TIME[NUM_MODES] = {
    0.0,
    71.0e-6,
    1.0e-3,
    10.0e-3
};
// Common reference for the remaining dwell-time state.
// Preserves the relative durations of SM1, SM2 and SM3.
static constexpr double MAX_DWELL_TIME = 10.0e-3;
static constexpr double WAKE_TIME[NUM_MODES] = {
    0.0,
    35.5e-6,
    0.5e-3,
    5.0e-3
};

// CORRECTION 1
// Longest SINGLE transition in the model (SM3 deactivate = SM3 wake = 5 ms).
//
// An SBS is only ever inside one transition at a time: it is either
// deactivating or waking, never both. Normalising by DEACT + WAKE (10 ms)
// would mean the remaining-transition feature could never exceed 0.5, so half
// the range of state variable 6 would be unreachable.
static constexpr double MAX_SINGLE_TRANSITION =
    (DEACT_TIME[3] > WAKE_TIME[3]) ? DEACT_TIME[3] : WAKE_TIME[3];
inline double Clamp01(double value)
{
    return std::max(0.0, std::min(1.0, value));
}

// ============================================================================
// 2. PACKET

// ============================================================================
struct PacketInfo
{
    uint64_t packetId = 0;
    uint32_t homeSbsId = 0;
    uint32_t destinationUeId = 0;
    double arrivalTime = 0.0;
    uint32_t sizeBytes = 0;
};

// ============================================================================
// 3. SBS

// ============================================================================
class SmallCell
{
  public:
    explicit SmallCell(uint32_t id = 0)
        : m_id(id)
    {
    }
    uint32_t Id() const
    {
        return m_id;
    }
    SbsMode Mode() const
    {
        return m_mode;
    }
    TransitionPhase Phase() const
    {
        return m_phase;
    }
    bool IsTransitioning() const
    {
        return m_phase != TransitionPhase::STEADY;
    }
    bool CanServeByItself() const
    {
        return m_mode == SbsMode::ACTIVE &&
               m_phase == TransitionPhase::STEADY;
    }
    bool IsSleepingOrUnavailable() const
    {
        return !CanServeByItself();
    }
    size_t QueueSize() const
    {
        return m_queue.size();
    }
    bool QueueFull(uint32_t qMax) const
    {
        return m_queue.size() >= qMax;
    }
    double SelfServiceFraction() const
    {
        return m_selfServiceFraction;
    }
    double MbsServiceFraction() const
    {
        return m_mbsServiceFraction;
    }
    void PushPacket(const PacketInfo& packet)
    {
        m_queue.push_back(packet);
    }
    bool HasPacket() const
    {
        return !m_queue.empty();
    }
    PacketInfo PopOldestPacket()
    {
        PacketInfo packet = m_queue.front();
        m_queue.pop_front();
        return packet;
    }
    const PacketInfo& OldestPacket() const
    {
        return m_queue.front();
    }

    // Statistics for current step.
    void ResetStepStats()
    {
        arrivals = 0;
        servedBySbs = 0;
        servedByMbs = 0;
        dropOverflow = 0;
        dropDelay = 0;
        delaySum = 0.0;
        delayCount = 0;
        transitionTimeThisStep = 0.0;
        m_selfServiceFraction = 0.0;
        m_mbsServiceFraction = 0.0;
        previousMode = m_mode;
        switchAcceptedThisStep = false;
        switchDuration = 0.0;
    }
    double MeanDelay() const
    {
        return (delayCount > 0)
                   ? delaySum / static_cast<double>(delayCount)
                   : 0.0;
    }
    uint32_t TotalServed() const
    {
        return servedBySbs + servedByMbs;
    }
    uint32_t TotalDropped() const
    {
        return dropOverflow + dropDelay;
    }

    // Public step statistics for easy logging.
    uint32_t queueStart = 0;
    double switchDuration = 0.0;
    double physicalTransitionDuration = 0.0;
    uint32_t arrivals = 0;
    uint32_t servedBySbs = 0;
    uint32_t servedByMbs = 0;
    uint32_t dropOverflow = 0;
    uint32_t dropDelay = 0;
    double delaySum = 0.0;
    uint32_t delayCount = 0;
    double estimatedTraffic = 0.0;
    double sinrDb = 0.0;
    double powerW = POWER_ACTIVE_IDLE;
    SbsMode previousMode = SbsMode::ACTIVE;
    double transitionTimeThisStep = 0.0;
    bool switchAcceptedThisStep = false;
  private:
    friend class AsmEnvironment;
    uint32_t m_id = 0;
    SbsMode m_mode = SbsMode::ACTIVE;
    SbsMode m_targetMode = SbsMode::ACTIVE;
    TransitionPhase m_phase = TransitionPhase::STEADY;
    double m_transitionEnd = 0.0;
    double m_dwellEnd = 0.0;
    // Time fractions for the SBS operating state within this step.
    // MBS service uses its own independent queue and shared capacity.
    double m_selfServiceFraction = 0.0;
    double m_mbsServiceFraction = 0.0; // observed sleep-mode fraction; not MBS admission gate
    std::deque<PacketInfo> m_queue;
};

// ============================================================================
// 4. MBS

// ============================================================================
class MacroCell
{
  public:
    explicit MacroCell(uint32_t numOrigins = 0)
        : m_originQueues(numOrigins)
    {
    }
    void StartNewStep(uint32_t maxCapacity)
    {
        m_maxCapacity = maxCapacity;
        m_usedCapacity = 0;
    }
    bool HasFreeCapacity() const
    {
        return m_usedCapacity < m_maxCapacity;
    }
    void UseOneUnit()
    {
        if (HasFreeCapacity())
        {
            ++m_usedCapacity;
        }
    }
    uint32_t UsedCapacity() const
    {
        return m_usedCapacity;
    }
    uint32_t MaxCapacity() const
    {
        return m_maxCapacity;
    }
    double FreeCapacityNormalized() const
    {
        if (m_maxCapacity == 0)
        {
            return 0.0;
        }
        return Clamp01(
            static_cast<double>(m_maxCapacity - m_usedCapacity) /
            static_cast<double>(m_maxCapacity));
    }
    void PushPacket(
        uint32_t originSbsId,
        const PacketInfo& packet)
    {
        m_originQueues.at(originSbsId).push_back(packet);
    }
    bool HasPacket(uint32_t originSbsId) const
    {
        return !m_originQueues.at(originSbsId).empty();
    }
    size_t QueueSize(uint32_t originSbsId) const
    {
        return m_originQueues.at(originSbsId).size();
    }
    const std::deque<PacketInfo>& Queue(uint32_t id) const { return m_originQueues.at(id); }
    size_t TotalQueueSize() const
    {
        size_t total = 0;
        for (const auto& queue : m_originQueues)
        {
            total += queue.size();
        }
        return total;
    }
    const PacketInfo& OldestPacket(
        uint32_t originSbsId) const
    {
        return m_originQueues.at(originSbsId).front();
    }
    PacketInfo PopOldestPacket(
        uint32_t originSbsId)
    {
        auto& queue = m_originQueues.at(originSbsId);
        PacketInfo packet = queue.front();
        queue.pop_front();
        return packet;
    }
  private:
    std::vector<std::deque<PacketInfo>> m_originQueues;
    uint32_t m_maxCapacity = 0;
    uint32_t m_usedCapacity = 0;
};

// ============================================================================
// 5. WHOLE ENVIRONMENT

// ============================================================================
class AsmEnvironment
{
  public:
    struct Config
    {
        // Topology
        uint32_t numSbs = 2;
        uint32_t uesPerSbs = 2;
        // Temporary V1 service capacities
        uint32_t sbsCapacityPerStep = 10;
        uint32_t mbsCapacityPerStep = 20;
        // Traffic
        double arrivalsPerSbsAtLoad1 = 6.0;
        double loadScale = 1.0;
        // Queue / QoS
        uint32_t qMax = 50;
        double dMaxSeconds = 50e-3;
        uint32_t packetSizeBytes = 1200; // temporary V1 throughput conversion
        // Environment step
        double stepSeconds = 1e-3;
        // Reward weights
        double trafficReference = 15.0;
        double emaAlpha = 0.1;
        double throughputReferenceBps = 96e6; // explicit modeled reference
        double transitionPowerW = POWER_ACTIVE_IDLE; // DOCX unspecified
        double wEnergy = 1.0;
        double wService = 1.0;
        double wLoss = 3.0;
        double wDelay = 1.0;
        double wSwitch = 0.2;
    };
    explicit AsmEnvironment(const Config& config)
        : m_config(config),
          m_mbs(config.numSbs)
    {
        NS_ABORT_MSG_IF(m_config.trafficReference <= 0 || m_config.throughputReferenceBps <= 0, "references must be positive");
        NS_ABORT_MSG_IF(m_config.numSbs == 0, "numSbs must be positive");
        NS_ABORT_MSG_IF(m_config.uesPerSbs == 0, "uesPerSbs must be positive");
        NS_ABORT_MSG_IF(m_config.qMax == 0, "qMax must be positive");
        NS_ABORT_MSG_IF(m_config.stepSeconds <= 0.0, "stepSeconds must be positive");
        NS_ABORT_MSG_IF(m_config.dMaxSeconds <= 0.0, "dMaxSeconds must be positive");
        NS_ABORT_MSG_IF(m_config.packetSizeBytes == 0, "packetSizeBytes must be positive");

        for (uint32_t i = 0; i < m_config.numSbs; ++i)
        {
            m_sbs.emplace_back(i);
        }
        m_rng = ns3::CreateObject<ns3::UniformRandomVariable>();
        m_destinationRng = ns3::CreateObject<ns3::UniformRandomVariable>();
    }

    // ------------------------------------------------------------------------
    // MAIN STEP
    // ------------------------------------------------------------------------
    struct ServiceRecord
    {
        PacketInfo packet;
        bool servedByMbs;
    };

    const std::vector<ServiceRecord>& GetLastServiceTrace() const
    {
        return m_lastServiceTrace;
    }

    void Step(const std::vector<SbsMode>& actions)
    {
        m_lastServiceTrace.clear();
        // 1. Reset per-step statistics first.
        m_mbs.StartNewStep(m_config.mbsCapacityPerStep);
        for (auto& sbs : m_sbs)
        {
            sbs.ResetStepStats();
            sbs.queueStart = OwnedBacklog(sbs.Id());
        }

        // 2. Receive externally chosen action for each SBS.
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            if (i < actions.size())
            {
                RequestModeChange(i, actions[i]);
            }
        }
        const double startTime = m_now;
        const double endTime = m_now + m_config.stepSeconds;
        // 3. Route arrivals using the mode at the start of the step,
        //    then advance the SBS transition across the step.
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            GeneratePoissonArrivals(i, startTime);
            AdvanceTransition(i, startTime, endTime);
        }

        // CORRECTION 3
        // 4. Expire packets that have reached Dmax.
        //    This happens BEFORE any service, so an already-expired packet can
        //    never be served. Serving it first would let the environment report
        //    a delivery whose end-to-end delay already violated the QoS budget,
        //    which would flatter both the service term and the delay term of
        //    the reward.
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            DropExpiredPackets(i, endTime);
        }

        // 5. Active SBSs serve their own traffic.
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            UpdateTemporarySinr(i);
            ServeBySbs(i, endTime);
        }

        // 6. MBS serves its own sticky per-origin queues, regardless of
        //    whether the corresponding SBS has since woken up.
        ServeMbsQueues(endTime);
        // 7. Power accounting for this step.
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            UpdatePower(i);
        }
        m_now = endTime;
        ++m_step;
    }

    // ------------------------------------------------------------------------
    // ACTION MASK
    // 1 = feasible, 0 = infeasible
    // ------------------------------------------------------------------------
    std::vector<uint32_t> ActionMask(uint32_t sbsId) const
    {
        // Default: all actions are feasible.
        std::vector<uint32_t> mask(NUM_MODES, 1);
        const SmallCell& sbs = m_sbs.at(sbsId);
        // A transition is already running.
        // Only the current transition target remains feasible.
        if (sbs.m_phase != TransitionPhase::STEADY)
        {
            std::fill(mask.begin(), mask.end(), 0);
            mask[static_cast<uint32_t>(sbs.m_targetMode)] = 1;
            return mask;
        }

        // Minimum dwell time is not completed.
        // The SBS must remain in its current sleep mode.
        if (sbs.m_mode != SbsMode::ACTIVE &&
            m_now < sbs.m_dwellEnd)
        {
            std::fill(mask.begin(), mask.end(), 0);
            mask[static_cast<uint32_t>(sbs.m_mode)] = 1;
            return mask;
        }

        // A sleeping SBS cannot move directly to another sleep mode.
        // It may remain in its current sleep mode or return to ACTIVE.
        if (sbs.m_mode != SbsMode::ACTIVE)
        {
            for (uint32_t action = 1; action < NUM_MODES; ++action)
            {
                if (action != static_cast<uint32_t>(sbs.m_mode))
                {
                    mask[action] = 0;
                }
            }
        }

        // MBS capacity, traffic, buffer occupancy, and SINR are NOT hard masks.
        // They are state information used by the DDQN to learn action quality.
        return mask;
    }

    // ------------------------------------------------------------------------
    // 7-STATE OBSERVATION FOR ONE SBS
    // ------------------------------------------------------------------------
    std::vector<float> State(uint32_t sbsId) const
    {
        const SmallCell& sbs = m_sbs.at(sbsId);
        std::vector<float> state;
        state.reserve(STATE_DIM);
        // 1. Estimated traffic demand
        const double trafficNorm =
            Clamp01(sbs.estimatedTraffic / m_config.trafficReference);
        // 2. Buffer occupancy
        const double bufferNorm =
            Clamp01(
                static_cast<double>(OwnedBacklog(sbsId)) /
                static_cast<double>(m_config.qMax));
        // 3. SINR
        // Temporary V1 normalization. Later use radio-measured SINR.
        const double sinrMinDb = -10.0;
        const double sinrMaxDb = 30.0;
        const double sinrNorm =
            Clamp01(
                (sbs.sinrDb - sinrMinDb) /
                (sinrMaxDb - sinrMinDb));
        // 4-7. Current operating mode using one-hot encoding.
        // Example: SM2 = [0, 0, 1, 0].
        const uint32_t currentMode =
            static_cast<uint32_t>(sbs.m_mode);
        // 5. Remaining minimum dwell time
        double dwellNorm = 0.0;
        const uint32_t modeIndex =
            static_cast<uint32_t>(sbs.m_mode);
        if (sbs.m_mode != SbsMode::ACTIVE &&
            sbs.m_dwellEnd > m_now &&
            MIN_DWELL_TIME[modeIndex] > 0.0)
        {
            dwellNorm =
                (sbs.m_dwellEnd - m_now) /
                MAX_DWELL_TIME;
        }

        // 6. Remaining transition time
        //    CORRECTION 1: normalised by the longest SINGLE transition (5 ms),
        //    not by DEACT + WAKE.
        double transitionNorm = 0.0;
        if (sbs.m_phase != TransitionPhase::STEADY &&
            sbs.m_transitionEnd > m_now)
        {
            transitionNorm =
                (sbs.m_transitionEnd - m_now) /
                MAX_SINGLE_TRANSITION;
        }

        // 7. Available MBS service capacity
        const double mbsFree =
            m_mbs.FreeCapacityNormalized();
        // 1. Estimated traffic
        state.push_back(static_cast<float>(trafficNorm));

        // 2. Total owned backlog
        state.push_back(static_cast<float>(bufferNorm));

        // 3. Downlink SINR (temporary placeholder)
        state.push_back(static_cast<float>(sinrNorm));

        state.push_back(static_cast<float>(currentMode) / 3.0f);

        // 8. Remaining minimum dwell time
        state.push_back(static_cast<float>(Clamp01(dwellNorm)));

        // 9. Remaining transition time
        state.push_back(static_cast<float>(Clamp01(transitionNorm)));

        // 10. Available MBS service capacity
        state.push_back(static_cast<float>(mbsFree));

        return state;
    }

    // ------------------------------------------------------------------------
    // REWARD FOR ONE SBS
    // ------------------------------------------------------------------------
    struct RewardTerms { double energy, throughput, loss, delay, switching; };
    RewardTerms RewardComponents(uint32_t sbsId) const
    {
        const auto& sbs = m_sbs.at(sbsId);
        double waitingAge = 0.0;
        for (const auto& packet : sbs.m_queue)
            waitingAge += std::max(0.0, m_now - packet.arrivalTime);
        for (const auto& packet : m_mbs.Queue(sbsId))
            waitingAge += std::max(0.0, m_now - packet.arrivalTime);
        const double count = sbs.delayCount + OwnedBacklog(sbsId);
        return {
            formula::energy(sbs.powerW),
            formula::throughput(ThroughputMbps(sbsId) * 1e6 * m_config.stepSeconds, m_config.stepSeconds, m_config.throughputReferenceBps),
            formula::loss(sbs.TotalDropped(), sbs.queueStart, sbs.arrivals),
            formula::delay(sbs.delaySum, waitingAge, sbs.delayCount, count - sbs.delayCount, m_config.dMaxSeconds),
            formula::switching(sbs.m_mode != sbs.previousMode, sbs.physicalTransitionDuration)
        };
    }
    double Reward(uint32_t sbsId) const
    {
        const auto r = RewardComponents(sbsId);
        return m_config.wEnergy*r.energy + m_config.wService*r.throughput
             - m_config.wLoss*r.loss - m_config.wDelay*r.delay - m_config.wSwitch*r.switching;
    }

    // ------------------------------------------------------------------------
    // READ-ONLY HELPERS
    // ------------------------------------------------------------------------
    const SmallCell& GetSbs(uint32_t sbsId) const
    {
        return m_sbs.at(sbsId);
    }
    uint32_t NumSbs() const
    {
        return static_cast<uint32_t>(m_sbs.size());
    }
    uint32_t CurrentStep() const
    {
        return m_step;
    }
    double CurrentTime() const
    {
        return m_now;
    }
    double MbsFreeCapacity() const
    {
        return m_mbs.FreeCapacityNormalized();
    }

    // Temporary V1 logical throughput. Later replace with radio-delivered bits.
    double ThroughputMbps(uint32_t sbsId) const
    {
        const SmallCell& sbs = m_sbs.at(sbsId);
        const double deliveredBits =
            static_cast<double>(sbs.TotalServed()) *
            static_cast<double>(m_config.packetSizeBytes) * 8.0;
        return deliveredBits / m_config.stepSeconds / 1e6;
    }
    const Config& GetConfig() const
    {
        return m_config;
    }
    size_t MbsQueueSize(uint32_t sbsId) const
    {
        return m_mbs.QueueSize(sbsId);
    }
    size_t OwnedBacklog(uint32_t sbsId) const
    {
        return m_sbs.at(sbsId).QueueSize() +
            m_mbs.QueueSize(sbsId);
    }
  private:

    // ------------------------------------------------------------------------
    // MOVE LOCAL PACKETS TO MBS ON AN ACCEPTED SLEEP REQUEST
    // ------------------------------------------------------------------------
    void OffloadLocalQueueToMbs(uint32_t sbsId)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        while (sbs.HasPacket())
        {
            PacketInfo packet = sbs.PopOldestPacket();
            m_mbs.PushPacket(
                sbsId,
                packet);
        }
    }

    // ------------------------------------------------------------------------
    // MODE CHANGE REQUEST
    // ------------------------------------------------------------------------
    void RequestModeChange(uint32_t sbsId, SbsMode requestedMode)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        // Same mode: no switching event.
        if (requestedMode == sbs.m_mode)
        {
            return;
        }

        // Cannot interrupt an ongoing physical transition.
        if (sbs.m_phase != TransitionPhase::STEADY)
        {
            return;
        }
        const auto mask = ActionMask(sbsId);
        // Requested action is infeasible.
        if (mask.at(static_cast<uint32_t>(requestedMode)) == 0)
        {
            return;
        }

        // All validity checks passed.
        // One accepted mode-change request = one switching event.
        sbs.switchAcceptedThisStep = true;
        if (requestedMode == SbsMode::ACTIVE)
        {
            // Wake from current sleep mode.
            const uint32_t currentMode =
                static_cast<uint32_t>(sbs.m_mode);
            sbs.m_targetMode = SbsMode::ACTIVE;
            sbs.m_phase = TransitionPhase::WAKING;
            sbs.switchDuration = WAKE_TIME[currentMode];
            sbs.physicalTransitionDuration = sbs.switchDuration;
            sbs.m_transitionEnd =
                m_now + WAKE_TIME[currentMode];
        }
        else
        {
            // Deactivate into requested sleep mode.
            const uint32_t requestedIndex =
                static_cast<uint32_t>(requestedMode);
            sbs.m_targetMode = requestedMode;
            sbs.m_phase = TransitionPhase::DEACTIVATING;
            sbs.switchDuration = DEACT_TIME[requestedIndex];
            sbs.physicalTransitionDuration = sbs.switchDuration;
            sbs.m_transitionEnd =
                m_now + DEACT_TIME[requestedIndex];
            OffloadLocalQueueToMbs(sbsId);
        }
    }

    // ------------------------------------------------------------------------
    // ADVANCE SBS FSM
    // ------------------------------------------------------------------------
    void AdvanceTransition(
        uint32_t sbsId,
        double stepStart,
        double stepEnd)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        double cursor = stepStart;
        const double stepDuration = stepEnd - stepStart;
        while (cursor < stepEnd - 1e-15)
        {
            if (sbs.m_phase == TransitionPhase::STEADY)
            {
                const double steadyDuration = stepEnd - cursor;
                if (sbs.m_mode == SbsMode::ACTIVE)
                {
                    sbs.m_selfServiceFraction += steadyDuration / stepDuration;
                }
                else
                {
                    sbs.m_mbsServiceFraction += steadyDuration / stepDuration;
                }
                cursor = stepEnd;
                break;
            }
            const double transitionSegment =
                std::max(
                    0.0,
                    std::min(stepEnd, sbs.m_transitionEnd) - cursor);
            sbs.transitionTimeThisStep += transitionSegment;
            cursor += transitionSegment;
            if (cursor >= sbs.m_transitionEnd - 1e-15)
            {
                sbs.m_mode = sbs.m_targetMode;
                sbs.m_phase = TransitionPhase::STEADY;
                const uint32_t modeIndex =
                    static_cast<uint32_t>(sbs.m_mode);
                sbs.m_dwellEnd =
                    cursor + MIN_DWELL_TIME[modeIndex];
            }
            else
            {
                break;
            }
        }
        sbs.m_selfServiceFraction = Clamp01(sbs.m_selfServiceFraction);
        sbs.m_mbsServiceFraction = Clamp01(sbs.m_mbsServiceFraction);
    }

    // ------------------------------------------------------------------------
    // POISSON TRAFFIC
    // ------------------------------------------------------------------------
    void GeneratePoissonArrivals(uint32_t sbsId, double arrivalTime)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        const double mean =
            m_config.arrivalsPerSbsAtLoad1 *
            m_config.loadScale;
        const uint32_t numArrivals =
            SamplePoisson(mean);
        sbs.arrivals = numArrivals;
        for (uint32_t i = 0; i < numArrivals; ++i)
        {
            if (OwnedBacklog(sbsId) >= m_config.qMax)
            {
                ++sbs.dropOverflow;
                continue;
            }
            const uint32_t localUeId =
                m_destinationRng->GetInteger(
                    0,
                    m_config.uesPerSbs - 1);
            PacketInfo packet;
            packet.packetId = m_nextPacketId++;
            packet.homeSbsId = sbsId;
            packet.destinationUeId =
                sbsId * m_config.uesPerSbs + localUeId;
            packet.arrivalTime = arrivalTime;
            packet.sizeBytes = m_config.packetSizeBytes;
            if (sbs.CanServeByItself())
            {
                sbs.PushPacket(packet);
            }
            else
            {
                m_mbs.PushPacket(sbsId, packet);
            }
        }

        // Simple exponential traffic estimate.
        sbs.estimatedTraffic =
            (1.0 - m_config.emaAlpha) * sbs.estimatedTraffic +
            m_config.emaAlpha * static_cast<double>(numArrivals);
    }

    // ------------------------------------------------------------------------
    // ACTIVE SBS SERVICE
    // ------------------------------------------------------------------------
    void ServeBySbs(uint32_t sbsId, double serviceTime)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        if (!sbs.CanServeByItself())
        {
            return;
        }

        uint32_t remainingCapacity =
            static_cast<uint32_t>(
                std::floor(
                    static_cast<double>(m_config.sbsCapacityPerStep) *
                    sbs.SelfServiceFraction() + 1e-12));

        while (remainingCapacity > 0 && sbs.HasPacket())
        {
            const PacketInfo packet = sbs.PopOldestPacket();
            m_lastServiceTrace.push_back({packet, false});
            ++sbs.servedBySbs;
            sbs.delaySum += serviceTime - packet.arrivalTime;
            ++sbs.delayCount;
            --remainingCapacity;
        }
    }

    // ------------------------------------------------------------------------
    // MBS SERVICE: ROUND ROBIN ACROSS PER-ORIGIN FIFO QUEUES
    // ------------------------------------------------------------------------
    void ServeMbsQueues(double serviceTime)
    {
        const uint32_t n = static_cast<uint32_t>(m_sbs.size());
        if (n == 0)
        {
            return;
        }

        while (m_mbs.HasFreeCapacity())
        {
            bool found = false;
            for (uint32_t offset = 0; offset < n; ++offset)
            {
                const uint32_t sbsId = (m_rrCursor + offset) % n;
                if (!m_mbs.HasPacket(sbsId))
                {
                    continue;
                }

                const PacketInfo packet = m_mbs.PopOldestPacket(sbsId);
                m_lastServiceTrace.push_back({packet, true});
                m_mbs.UseOneUnit();

                SmallCell& owner = m_sbs.at(packet.homeSbsId);
                ++owner.servedByMbs;
                owner.delaySum += serviceTime - packet.arrivalTime;
                ++owner.delayCount;

                m_rrCursor = (sbsId + 1) % n;
                found = true;
                break;
            }
            if (!found)
            {
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // DELAY EXPIRY DROP
    // ------------------------------------------------------------------------
    void DropExpiredPackets(
        uint32_t sbsId,
        double currentTime)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        // Local SBS queue.
        while (sbs.HasPacket() &&
            currentTime -
                sbs.OldestPacket().arrivalTime >=
                m_config.dMaxSeconds)
        {
            sbs.PopOldestPacket();
            ++sbs.dropDelay;
        }

        // MBS queue belonging to this SBS.
        while (m_mbs.HasPacket(sbsId) &&
            currentTime -
                m_mbs.OldestPacket(sbsId).arrivalTime >=
                m_config.dMaxSeconds)
        {
            m_mbs.PopOldestPacket(sbsId);
            ++sbs.dropDelay;
        }
    }

    // ------------------------------------------------------------------------
    // TEMPORARY SINR FOR V1 LOGIC TEST
    // ------------------------------------------------------------------------
    void UpdateTemporarySinr(uint32_t sbsId)
    {
        bool anotherSbsActive = false;
        for (uint32_t i = 0; i < m_sbs.size(); ++i)
        {
            if (i == sbsId)
            {
                continue;
            }
            if (m_sbs[i].CanServeByItself())
            {
                anotherSbsActive = true;
                break;
            }
        }

        // Temporary placeholders.
        // Later replace with radio-measured SINR.
        m_sbs[sbsId].sinrDb =
            anotherSbsActive ? 12.0 : 22.0;
    }

    // ------------------------------------------------------------------------
    // POWER ACCOUNTING
    // ------------------------------------------------------------------------
    void UpdatePower(uint32_t sbsId)
    {
        SmallCell& sbs = m_sbs.at(sbsId);
        const double stepTime =
            m_config.stepSeconds;
        const double steadyTime =
            std::max(
                0.0,
                stepTime - sbs.transitionTimeThisStep);
        double steadyPower = POWER_ACTIVE_IDLE;
        if (sbs.m_mode == SbsMode::ACTIVE)
        {
            const double utilization =
                (m_config.sbsCapacityPerStep > 0)
                    ? Clamp01(static_cast<double>(sbs.servedBySbs) /
                              static_cast<double>(m_config.sbsCapacityPerStep))
                    : 0.0;
            steadyPower =
                POWER_ACTIVE_IDLE +
                (POWER_ACTIVE_FULL - POWER_ACTIVE_IDLE) *
                    utilization;
        }
        else
        {
            steadyPower =
                POWER_MODE[
                    static_cast<uint32_t>(sbs.m_mode)];
        }

        // For V1, transition time is charged at ACTIVE_IDLE power.
        sbs.powerW =
            (
                m_config.transitionPowerW *
                    sbs.transitionTimeThisStep +
                steadyPower *
                    steadyTime
            ) /
            stepTime;
    }

    // ------------------------------------------------------------------------
    // POISSON SAMPLER
    // ------------------------------------------------------------------------
    uint32_t SamplePoisson(double mean)
    {
        if (mean <= 0.0)
        {
            return 0;
        }
        const double limit =
            std::exp(-mean);
        double product = 1.0;
        uint32_t count = 0;
        do
        {
            ++count;
            product *=
                m_rng->GetValue(0.0, 1.0);
        }
        while (product > limit);
        return count - 1;
    }
  private:
    Config m_config;
    MacroCell m_mbs;
    std::vector<SmallCell> m_sbs;
    ns3::Ptr<ns3::UniformRandomVariable> m_rng;
    ns3::Ptr<ns3::UniformRandomVariable> m_destinationRng;
    double m_now = 0.0;
    uint32_t m_step = 0;
    uint32_t m_rrCursor = 0; // persistent MBS round-robin cursor
    uint64_t m_nextPacketId = 0;
    std::vector<ServiceRecord> m_lastServiceTrace;
};
} // namespace fyp
#endif // ASM_ENV_H
