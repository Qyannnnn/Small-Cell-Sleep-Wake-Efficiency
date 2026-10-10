/*
 * asm-gym-env.cc
 *
 * OpenGym adapter for the verified ASM Environment V1.
 *
 * Stage 3A multi-SBS bridge:
 *   - All SBSs are controlled by Python.
 *   - Each SBS keeps its own 7-dimensional local state.
 *   - Each SBS keeps its own 4-dimensional action mask.
 *   - Each SBS has its own local reward.
 *
 * Observation dictionary:
 *   "state"  : numSbs * STATE_DIM floats
 *   "mask"   : numSbs * NUM_MODES floats
 *   "reward" : numSbs floats
 *
 * Action:
 *   Box containing one integer action per SBS.
 *
 * Action meanings:
 *   0 = ACTIVE
 *   1 = SM1
 *   2 = SM2
 *   3 = SM3
 */

#include "asm-gym-env.h"

#include "ns3/core-module.h"

#include <sstream>
#include <vector>

namespace fyp
{
static constexpr uint32_t METRIC_DIM = 12;

NS_LOG_COMPONENT_DEFINE("AsmGymEnv");
NS_OBJECT_ENSURE_REGISTERED(AsmGymEnv);


// ============================================================
// TypeId
// ============================================================

ns3::TypeId
AsmGymEnv::GetTypeId()
{
    static ns3::TypeId tid =
        ns3::TypeId("fyp::AsmGymEnv")
            .SetParent<ns3::OpenGymEnv>()
            .SetGroupName("OpenGym")
            .AddConstructor<AsmGymEnv>();

    return tid;
}


// ============================================================
// Constructors / destructor
// ============================================================

AsmGymEnv::AsmGymEnv()
    : m_env(AsmEnvironment::Config{})
{
    NS_LOG_FUNCTION(this);
}

AsmGymEnv::AsmGymEnv(const AsmEnvironment::Config& config)
    : m_env(config)
{
    NS_LOG_FUNCTION(this);
}

AsmGymEnv::~AsmGymEnv()
{
    NS_LOG_FUNCTION(this);
}

void
AsmGymEnv::DoDispose()
{
    NS_LOG_FUNCTION(this);
    ns3::OpenGymEnv::DoDispose();
}


// ============================================================
// Observation space
// ============================================================

ns3::Ptr<ns3::OpenGymSpace>
AsmGymEnv::GetObservationSpace()
{
    const float low = 0.0f;
    const float high = 1.0f;
    const std::string dtype = ns3::TypeNameGet<float>();

    const uint32_t numSbs = m_env.NumSbs();

    // Example with 3 SBSs:
    //
    // state:
    // 3 SBS * 7 values = 21 values
    //
    // mask:
    // 3 SBS * 4 values = 12 values
    //
    // reward:
    // 3 SBS * 1 value = 3 values

    std::vector<uint32_t> stateShape = {
        numSbs * STATE_DIM
    };

    std::vector<uint32_t> maskShape = {
        numSbs * NUM_MODES
    };

    std::vector<uint32_t> rewardShape = {
        numSbs
    };

    std::vector<uint32_t> metricShape = {
        numSbs * METRIC_DIM
    };

    // --------------------------------------------------------
    // State space
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymBoxSpace> stateSpace =
        ns3::CreateObject<ns3::OpenGymBoxSpace>(
            low,
            high,
            stateShape,
            dtype);


    // --------------------------------------------------------
    // Mask space
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymBoxSpace> maskSpace =
        ns3::CreateObject<ns3::OpenGymBoxSpace>(
            low,
            high,
            maskShape,
            dtype);


    // --------------------------------------------------------
    // Local reward transport space
    //
    // Reward is not restricted to 0..1 because it may be
    // negative. This range is only for OpenGym transport.
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymBoxSpace> rewardSpace =
        ns3::CreateObject<ns3::OpenGymBoxSpace>(
            -1000.0f,
            1000.0f,
            rewardShape,
            dtype);

    ns3::Ptr<ns3::OpenGymBoxSpace> metricSpace =
        ns3::CreateObject<ns3::OpenGymBoxSpace>(
            -1.0e9f,
            1.0e9f,
            metricShape,
            dtype);


    // --------------------------------------------------------
    // Combine everything into one Dict observation
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymDictSpace> observationSpace =
        ns3::CreateObject<ns3::OpenGymDictSpace>();

    observationSpace->Add("state", stateSpace);
    observationSpace->Add("mask", maskSpace);
    observationSpace->Add("reward", rewardSpace);
    observationSpace->Add("metrics", metricSpace);

    return observationSpace;
}


// ============================================================
// Action space
// ============================================================

ns3::Ptr<ns3::OpenGymSpace>
AsmGymEnv::GetActionSpace()
{
    // Python sends one action for every SBS.
    //
    // Example with 3 SBSs:
    //
    // [2, 0, 1]
    //
    // SBS0 -> 2 -> SM2
    // SBS1 -> 0 -> ACTIVE
    // SBS2 -> 1 -> SM1

    const uint32_t low = 0;
    const uint32_t high = NUM_MODES - 1;

    const std::string dtype =
        ns3::TypeNameGet<uint32_t>();

    std::vector<uint32_t> actionShape = {
        m_env.NumSbs()
    };

    return ns3::CreateObject<ns3::OpenGymBoxSpace>(
        low,
        high,
        actionShape,
        dtype);
}


// ============================================================
// Game-over flag
// ============================================================

bool
AsmGymEnv::GetGameOver()
{
    // The ns-3 simulator controls the episode duration.
    return false;
}


// ============================================================
// Observation
// ============================================================

ns3::Ptr<ns3::OpenGymDataContainer>
AsmGymEnv::GetObservation()
{
    const uint32_t numSbs = m_env.NumSbs();


    // --------------------------------------------------------
    // Shapes
    // --------------------------------------------------------

    std::vector<uint32_t> stateShape = {
        numSbs * STATE_DIM
    };

    std::vector<uint32_t> maskShape = {
        numSbs * NUM_MODES
    };

    std::vector<uint32_t> rewardShape = {
        numSbs
    };

    std::vector<uint32_t> metricShape = {
        numSbs * METRIC_DIM
    };

    // --------------------------------------------------------
    // Containers
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymBoxContainer<float>> stateBox =
        ns3::CreateObject<
            ns3::OpenGymBoxContainer<float>>(
                stateShape);

    ns3::Ptr<ns3::OpenGymBoxContainer<float>> maskBox =
        ns3::CreateObject<
            ns3::OpenGymBoxContainer<float>>(
                maskShape);

    ns3::Ptr<ns3::OpenGymBoxContainer<float>> rewardBox =
        ns3::CreateObject<
            ns3::OpenGymBoxContainer<float>>(
                rewardShape);

    ns3::Ptr<ns3::OpenGymBoxContainer<float>> metricBox =
        ns3::CreateObject<
            ns3::OpenGymBoxContainer<float>>(
                metricShape);

    // --------------------------------------------------------
    // Collect information from every SBS
    // --------------------------------------------------------

    for (uint32_t sbsId = 0;
         sbsId < numSbs;
         ++sbsId)
    {
        // Get this SBS's local 7-D state.
        std::vector<float> state =
            m_env.State(sbsId);

        // Get this SBS's local 4-D action mask.
        const std::vector<uint32_t> mask =
            m_env.ActionMask(sbsId);


        // ----------------------------------------------------
        // Initial MBS-capacity correction
        //
        // Before the first environment Step(), MacroCell has
        // not yet initialized the current-step capacity.
        //
        // Logically the MBS is fully available at t = 0.
        // This keeps Environment V1 unchanged.
        // ----------------------------------------------------

        if (m_env.CurrentStep() == 0 &&
            state.size() == STATE_DIM)
        {
            state[6] = 1.0f;
        }


        // ----------------------------------------------------
        // Add this SBS's 7 state values
        // ----------------------------------------------------

        for (float value : state)
        {
            stateBox->AddValue(value);
        }


        // ----------------------------------------------------
        // Add this SBS's 4 mask values
        // ----------------------------------------------------

        for (uint32_t value : mask)
        {
            maskBox->AddValue(
                static_cast<float>(value));
        }


        // ----------------------------------------------------
        // Add this SBS's local reward
        // ----------------------------------------------------

        rewardBox->AddValue(
            static_cast<float>(
                m_env.Reward(sbsId)));

        const SmallCell& sbs =
            m_env.GetSbs(sbsId);

        metricBox->AddValue(
            static_cast<float>(sbs.powerW));

        metricBox->AddValue(
            static_cast<float>(
                static_cast<uint32_t>(sbs.Mode())));

        metricBox->AddValue(
            static_cast<float>(sbs.arrivals));

        metricBox->AddValue(
            static_cast<float>(sbs.servedBySbs));

        metricBox->AddValue(
            static_cast<float>(sbs.servedByMbs));

        metricBox->AddValue(
            static_cast<float>(sbs.dropOverflow));

        metricBox->AddValue(
            static_cast<float>(sbs.dropDelay));

        metricBox->AddValue(
            static_cast<float>(sbs.delaySum));

        metricBox->AddValue(
            static_cast<float>(sbs.delayCount));

        metricBox->AddValue(
            sbs.switchAcceptedThisStep ? 1.0f : 0.0f);

        metricBox->AddValue(
            static_cast<float>(sbs.QueueSize()));

        metricBox->AddValue(
            static_cast<float>(
                m_env.ThroughputMbps(sbsId)));
    }


    // --------------------------------------------------------
    // Build observation dictionary
    // --------------------------------------------------------

    ns3::Ptr<ns3::OpenGymDictContainer> observation =
        ns3::CreateObject<
            ns3::OpenGymDictContainer>();

    observation->Add("state", stateBox);
    observation->Add("mask", maskBox);
    observation->Add("reward", rewardBox);
    observation->Add("metrics", metricBox);

    return observation;
}


// ============================================================
// Standard Gym scalar reward
// ============================================================

float
AsmGymEnv::GetReward()
{
    // OpenGym's standard interface requires one scalar reward.
    //
    // The individual SBS rewards used by the multi-agent
    // DDQNs are transported separately in observation["reward"].
    //
    // Keep SBS0 here for compatibility with the Gym interface.

    return static_cast<float>(
        m_env.Reward(0));
}


// ============================================================
// Extra information
// ============================================================

std::string
AsmGymEnv::GetExtraInfo()
{
    std::ostringstream info;

    info << "step="
         << m_env.CurrentStep()
         << "|time="
         << m_env.CurrentTime();

    return info.str();
}


// ============================================================
// Execute actions
// ============================================================

bool
AsmGymEnv::ExecuteActions(
    ns3::Ptr<ns3::OpenGymDataContainer> action)
{
    // Python sends one action value for each SBS.
    //
    // Example:
    //
    // [2, 0, 1]
    //
    // becomes:
    //
    // SBS0 -> SM2
    // SBS1 -> ACTIVE
    // SBS2 -> SM1

    ns3::Ptr<
        ns3::OpenGymBoxContainer<uint32_t>>
        actionBox =
            ns3::DynamicCast<
                ns3::OpenGymBoxContainer<uint32_t>>(
                    action);


    // --------------------------------------------------------
    // Check container type
    // --------------------------------------------------------

    if (actionBox == nullptr)
    {
        NS_LOG_UNCOND(
            "AsmGymEnv ERROR: expected a Box action container.");

        return false;
    }


    // --------------------------------------------------------
    // Extract action vector
    // --------------------------------------------------------

    const std::vector<uint32_t> actionValues =
        actionBox->GetData();


    // --------------------------------------------------------
    // Must receive exactly one action per SBS
    // --------------------------------------------------------

    if (actionValues.size() != m_env.NumSbs())
    {
        NS_LOG_UNCOND(
            "AsmGymEnv ERROR: received "
            << actionValues.size()
            << " actions for "
            << m_env.NumSbs()
            << " SBSs.");

        return false;
    }


    // This vector will be passed directly to Environment V1.
    std::vector<SbsMode> actions;

    actions.reserve(
        m_env.NumSbs());


    // --------------------------------------------------------
    // Validate every SBS action
    // --------------------------------------------------------

    for (uint32_t sbsId = 0;
         sbsId < m_env.NumSbs();
         ++sbsId)
    {
        const uint32_t actionValue =
            actionValues.at(sbsId);


        // ----------------------------------------------------
        // Check that the action number exists
        // ----------------------------------------------------

        if (actionValue >= NUM_MODES)
        {
            NS_LOG_UNCOND(
                "AsmGymEnv ERROR: invalid action "
                << actionValue
                << " for SBS"
                << sbsId);

            return false;
        }


        // ----------------------------------------------------
        // Get this SBS's current feasibility mask
        // ----------------------------------------------------

        const std::vector<uint32_t> mask =
            m_env.ActionMask(sbsId);


        // ----------------------------------------------------
        // Check that the requested action is currently allowed
        // ----------------------------------------------------

        if (mask.at(actionValue) == 0)
        {
            NS_LOG_UNCOND(
                "AsmGymEnv ERROR: Python sent infeasible action "
                << actionValue
                << " for SBS"
                << sbsId);

            return false;
        }


        // ----------------------------------------------------
        // Convert integer action into SbsMode
        // ----------------------------------------------------

        actions.push_back(
            static_cast<SbsMode>(
                actionValue));
    }


    // --------------------------------------------------------
    // IMPORTANT:
    //
    // All SBS actions are applied together.
    //
    // For example:
    //
    // actions = [SM2, ACTIVE, SM1]
    //
    // produces ONE environment transition / ONE 1-ms step.
    // --------------------------------------------------------

    m_env.Step(actions);

    return true;
}


// ============================================================
// Environment access
// ============================================================

const AsmEnvironment&
AsmGymEnv::GetEnvironment() const
{
    return m_env;
}

} // namespace fyp