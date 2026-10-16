import gym
import numpy as np
import ns3gym
import torch
import csv

import importlib.util
import subprocess
import time
from pathlib import Path


# ============================================================
# Load DDQN agent from ddqn-agent.py
# ============================================================

ddqn_path = Path(__file__).resolve().parent.parent / "ddqn-agent.py"

spec = importlib.util.spec_from_file_location(
    "ddqn_agent",
    ddqn_path
)

ddqn_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ddqn_module)

DDQNAgent = ddqn_module.DDQNAgent


# ============================================================
# Full federated DDQN training configuration
# ============================================================

NUM_SBS = 3
STATE_DIM = 10
ACTION_DIM = 4
METRIC_DIM = 12

# Raw metric indexes from asm-gym-env.cc
METRIC_POWER = 0
METRIC_MODE = 1
METRIC_ARRIVALS = 2
METRIC_SERVED_SBS = 3
METRIC_SERVED_MBS = 4
METRIC_DROP_OVERFLOW = 5
METRIC_DROP_DELAY = 6
METRIC_DELAY_SUM = 7
METRIC_DELAY_COUNT = 8
METRIC_SWITCH = 9
METRIC_QUEUE = 10
METRIC_THROUGHPUT = 11

STEP_SECONDS = 0.001

NUM_EPISODES = 100
STEPS_PER_EPISODE = 1000

EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.99999001

OPEN_GYM_PORT = 5555

NS3_ROOT = Path.home() / "ns-allinone-3.40" / "ns-3.40"
NS3_PROGRAM = "scratch/fyp-gym-bridge/test-gym-bridge"
RESULTS_DIR = NS3_ROOT / "fyp-results"

EPISODE_RESULTS_FILE = (
    RESULTS_DIR / "episode_results.csv"
)

TRAINING_RESULTS_FILE = (
    RESULTS_DIR / "training_results.csv"
)

CHECKPOINT_FILE = (
    RESULTS_DIR / "checkpoint_latest.pt"
)

FINAL_MODEL_FILE = (
    RESULTS_DIR / "model_final.pt"
)

CHECKPOINT_EVERY = 1

EPISODE_FIELDNAMES = [
    "episode",
    "sbs_id",
    "reward",
    "energy_j",
    "average_power_w",
    "arrivals",
    "served_sbs",
    "served_mbs",
    "total_served",
    "mbs_offload_ratio",
    "drop_overflow",
    "drop_delay",
    "total_dropped",
    "packet_loss_rate",
    "mean_delay_ms",
    "average_throughput_mbps",
    "switches",
    "active_percent",
    "sm1_percent",
    "sm2_percent",
    "sm3_percent",
    "epsilon",
]

TRAINING_FIELDNAMES = [
    "episode",
    "sbs_id",
    "mean_loss",
    "training_updates_total",
    "training_updates_episode",
    "epsilon",
]

def append_rows_to_csv(file_path, fieldnames, rows):
    """
    Append completed rows to a CSV file immediately.
    Create the header if the file does not yet exist.
    """

    file_exists = file_path.exists()

    with file_path.open(
        "a",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)

        file.flush()

# ============================================================
# Model checkpoint helper
# ============================================================

def save_model_checkpoint(
    file_path,
    agents,
    episode
):
    """
    Save the current DDQN agent states.

    This protects the learned models and training metadata.
    It is not an exact replay-buffer resume checkpoint.
    """

    checkpoint = {
        "episode": episode,
        "num_sbs": NUM_SBS,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "agents": [],
    }

    for agent in agents:

        checkpoint["agents"].append({
            "online_network": (
                agent.online_network.state_dict()
            ),
            "target_network": (
                agent.target_network.state_dict()
            ),
            "optimizer": (
                agent.optimizer.state_dict()
            ),
            "epsilon": agent.epsilon,
            "training_steps": agent.training_steps,
        })

    torch.save(
        checkpoint,
        file_path
    )

# ============================================================
# Observation helper
# ============================================================

def split_observation(obs):
    """
    Split the packed OpenGym observation into local data
    for each SBS.
    """

    flat_state = np.asarray(
        obs["state"],
        dtype=np.float32
    )

    flat_mask = np.asarray(
        obs["mask"],
        dtype=np.float32
    )

    rewards = np.asarray(
        obs["reward"],
        dtype=np.float32
    )

    metrics = np.asarray(
        obs["metrics"],
        dtype=np.float32
    )
    
    expected_state_size = NUM_SBS * STATE_DIM
    expected_mask_size = NUM_SBS * ACTION_DIM
    expected_metric_size = NUM_SBS * METRIC_DIM

    if flat_state.size != expected_state_size:
        raise ValueError(
            f"Expected {expected_state_size} state values, "
            f"but received {flat_state.size}."
        )

    if flat_mask.size != expected_mask_size:
        raise ValueError(
            f"Expected {expected_mask_size} mask values, "
            f"but received {flat_mask.size}."
        )

    if rewards.size != NUM_SBS:
        raise ValueError(
            f"Expected {NUM_SBS} rewards, "
            f"but received {rewards.size}."
        )

    if metrics.size != expected_metric_size:
        raise ValueError(
            f"Expected {expected_metric_size} metric values, "
            f"but received {metrics.size}."
        )

    states = flat_state.reshape(
        NUM_SBS,
        STATE_DIM
    )

    masks = flat_mask.reshape(
        NUM_SBS,
        ACTION_DIM
    )

    metrics = metrics.reshape(
        NUM_SBS,
        METRIC_DIM
    )

    return states, masks, rewards, metrics

# ============================================================
# Stage 5C episode metric helpers
# ============================================================

def create_episode_metrics():
    """
    Create zeroed statistics for one episode.
    """

    return {
        "reward": np.zeros(NUM_SBS, dtype=np.float64),
        "energy_j": np.zeros(NUM_SBS, dtype=np.float64),
        "arrivals": np.zeros(NUM_SBS, dtype=np.float64),
        "served_sbs": np.zeros(NUM_SBS, dtype=np.float64),
        "served_mbs": np.zeros(NUM_SBS, dtype=np.float64),
        "drop_overflow": np.zeros(NUM_SBS, dtype=np.float64),
        "drop_delay": np.zeros(NUM_SBS, dtype=np.float64),
        "delay_sum_s": np.zeros(NUM_SBS, dtype=np.float64),
        "delay_count": np.zeros(NUM_SBS, dtype=np.float64),
        "switches": np.zeros(NUM_SBS, dtype=np.float64),
        "throughput_sum_mbps": np.zeros(
            NUM_SBS,
            dtype=np.float64
        ),
        "mode_steps": np.zeros(
            (NUM_SBS, ACTION_DIM),
            dtype=np.int64
        ),
    }


def accumulate_episode_metrics(
    episode_metrics,
    rewards,
    metrics
):
    """
    Add one environment step to the episode totals.
    """

    episode_metrics["reward"] += rewards

    episode_metrics["energy_j"] += (
        metrics[:, METRIC_POWER] * STEP_SECONDS
    )

    episode_metrics["arrivals"] += (
        metrics[:, METRIC_ARRIVALS]
    )

    episode_metrics["served_sbs"] += (
        metrics[:, METRIC_SERVED_SBS]
    )

    episode_metrics["served_mbs"] += (
        metrics[:, METRIC_SERVED_MBS]
    )

    episode_metrics["drop_overflow"] += (
        metrics[:, METRIC_DROP_OVERFLOW]
    )

    episode_metrics["drop_delay"] += (
        metrics[:, METRIC_DROP_DELAY]
    )

    episode_metrics["delay_sum_s"] += (
        metrics[:, METRIC_DELAY_SUM]
    )

    episode_metrics["delay_count"] += (
        metrics[:, METRIC_DELAY_COUNT]
    )

    episode_metrics["switches"] += (
        metrics[:, METRIC_SWITCH]
    )

    episode_metrics["throughput_sum_mbps"] += (
        metrics[:, METRIC_THROUGHPUT]
    )

    for sbs_id in range(NUM_SBS):

        mode = int(
            metrics[sbs_id, METRIC_MODE]
        )

        if 0 <= mode < ACTION_DIM:
            episode_metrics[
                "mode_steps"
            ][sbs_id, mode] += 1

# ============================================================
# FedAvg helpers
# ============================================================

def federated_average(agents):
    """
    Compute equal-weight FedAvg using the online networks.
    """

    if len(agents) == 0:
        raise ValueError(
            "FedAvg requires at least one agent."
        )

    averaged_weights = {
        name: param.detach().clone()
        for name, param
        in agents[0].online_network.state_dict().items()
    }

    for agent in agents[1:]:

        agent_weights = (
            agent.online_network.state_dict()
        )

        for name in averaged_weights:
            averaged_weights[name] += (
                agent_weights[name]
            )

    num_agents = len(agents)

    for name in averaged_weights:
        averaged_weights[name] /= num_agents

    return averaged_weights


def broadcast_global_weights(
    agents,
    global_weights
):
    """
    Broadcast the global model to every agent.

    Both online and target networks receive the
    federated global weights.
    """

    for agent in agents:

        agent.online_network.load_state_dict(
            global_weights
        )

        agent.target_network.load_state_dict(
            global_weights
        )


# ============================================================
# ns-3 episode launcher
# ============================================================

def launch_ns3_episode(episode_number):
    """
    Launch one fresh ns-3 process for one episode.

    The Python DDQN agents remain alive across episodes,
    but the C++ AsmEnvironment is reconstructed each time.
    """

    sim_seed = episode_number

    command = [
        str(NS3_ROOT / "ns3"),
        "run",
        (
            f"{NS3_PROGRAM} "
            f"--openGymPort={OPEN_GYM_PORT} "
            f"--simSeed={sim_seed} "
            f"--simTime=1.000 "
            f"--stepTime=0.001"
        ),
    ]

    print(
        f"Launching fresh ns-3 environment "
        f"for Episode {episode_number}..."
    )

    process = subprocess.Popen(
        command,
        cwd=NS3_ROOT,
    )

    return process


# ============================================================
# Create DDQN agents ONCE
# ============================================================

agents = [
    DDQNAgent()
    for _ in range(NUM_SBS)
]

# Full-training exploration schedule.
# The DDQN class keeps its validated standalone defaults;
# this experiment overrides only the epsilon configuration.
for agent in agents:
    agent.epsilon = EPSILON_START
    agent.epsilon_min = EPSILON_MIN
    agent.epsilon_decay = EPSILON_DECAY

# Save initial weights so we can prove that learning occurred.
initial_weights = []

for agent in agents:

    weights = {
        name: parameter.detach().clone()
        for name, parameter
        in agent.online_network.state_dict().items()
    }

    initial_weights.append(weights)


# ============================================================
# OpenGym environment
# ============================================================

print()
print("=" * 60)
print("FULL FEDERATED DDQN TRAINING")
print("=" * 60)
print("Number of SBSs       :", NUM_SBS)
print("Number of agents     :", len(agents))
print("Episodes             :", NUM_EPISODES)
print("Steps per episode    :", STEPS_PER_EPISODE)
print("FedAvg frequency     : once after each episode")
print("Epsilon start        :", EPSILON_START)
print("Epsilon minimum      :", EPSILON_MIN)
print("Epsilon decay/update :", EPSILON_DECAY)
print()

# ============================================================
# Verification data
# ============================================================

episode_replay_sizes = []
episode_training_steps = []
episode_result_rows = []
training_result_rows = []

all_actions_feasible = True
all_fedavg_rounds_passed = True
all_episodes_completed = True

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for result_file in [
    EPISODE_RESULTS_FILE,
    TRAINING_RESULTS_FILE,
    CHECKPOINT_FILE,
    FINAL_MODEL_FILE,
]:
    if result_file.exists():
        result_file.unlink()

env = None

try:

    # ========================================================
    # Episode loop
    # ========================================================

    for episode in range(1, NUM_EPISODES + 1):

        episode_metrics = create_episode_metrics()

        episode_losses = [
            []
            for _ in range(NUM_SBS)
        ]

        print()
        print("=" * 60)
        print(
            f"EPISODE {episode}/{NUM_EPISODES}"
        )
        print("=" * 60)

        # ----------------------------------------------------
        # Launch a FRESH C++ environment for this episode
        # ----------------------------------------------------

        # Create the Python OpenGym bridge first.
        #
        # gym.make() waits for the C++ side immediately, so we must
        # launch C++ concurrently just before constructing the Gym env.
        ns3_process = launch_ns3_episode(
            episode
        )

        time.sleep(0.2)

        env = gym.make(
            "ns3-v0",
            port=OPEN_GYM_PORT,
            startSim=False,
            disable_env_checker=True,
        )

        # The constructor already receives the first observation.
        # reset() returns that observation without restarting anything.
        obs = env.reset()

        print(
            f"Episode {episode}: "
            "connected to fresh C++ environment."
        )

        states, masks, rewards, metrics = (
            split_observation(obs)
        )

        steps_completed = 0

        # ----------------------------------------------------
        # 1000-step local DDQN training
        # ----------------------------------------------------

        for step in range(STEPS_PER_EPISODE):

            actions = []

            # Each SBS agent sees only its own
            # local state and action mask.
            for sbs_id in range(NUM_SBS):

                action = agents[
                    sbs_id
                ].select_action(
                    state=states[sbs_id],
                    action_mask=masks[sbs_id],
                    explore=True,
                )

                if (
                    masks[sbs_id, action]
                    <= 0.5
                ):
                    all_actions_feasible = False

                actions.append(action)

            action_vector = np.asarray(
                actions,
                dtype=np.uint32,
            )

            # One global environment transition.
            next_obs, scalar_reward, done, info = (
                env.step(action_vector)
            )

            (
                next_states,
                next_masks,
                next_rewards,
                next_metrics,
            ) = split_observation(next_obs)

            accumulate_episode_metrics(
                episode_metrics,
                next_rewards,
                next_metrics
            )

            # ----------------------------------------------
            # Local learning
            # ----------------------------------------------

            for sbs_id in range(NUM_SBS):

                agent = agents[sbs_id]

                agent.store_transition(
                    state=states[sbs_id],
                    action=actions[sbs_id],
                    reward=next_rewards[sbs_id],
                    next_state=next_states[sbs_id],
                    done=done,
                    action_mask=masks[sbs_id],
                    next_action_mask=next_masks[
                        sbs_id
                    ],
                )

                loss = agent.train_step()

                if loss is not None:

                    episode_losses[sbs_id].append(
                        float(loss)
                    )

                    agent.decay_epsilon()

            states = next_states
            masks = next_masks
            rewards = next_rewards
            metrics = next_metrics

            steps_completed += 1

            # Keep terminal output manageable.
            if (
                step == 0
                or (step + 1) % 500 == 0
            ):
                print(
                    f"Episode {episode} | "
                    f"Step {step + 1}/{STEPS_PER_EPISODE} | "
                    f"Replay "
                    f"{[len(a.replay_buffer) for a in agents]} | "
                    f"Updates "
                    f"{[a.training_steps for a in agents]} | "
                    f"Epsilon "
                    f"{[round(a.epsilon, 4) for a in agents]}"
                )

            if done:
                print(
                    f"Episode {episode}: "
                    "environment reported done."
                )
                break

        # ----------------------------------------------------
        # Wait for this episode's C++ process to finish
        # ----------------------------------------------------

        return_code = ns3_process.wait()

        if return_code != 0:
            raise RuntimeError(
                f"ns-3 failed during Episode {episode} "
                f"with return code {return_code}."
            )

        env.close()
        env = None

        if steps_completed != STEPS_PER_EPISODE:
            all_episodes_completed = False

        # ----------------------------------------------------
        # Stage 5C episode results
        # ----------------------------------------------------

        total_served = (
            episode_metrics["served_sbs"]
            + episode_metrics["served_mbs"]
        )

        total_dropped = (
            episode_metrics["drop_overflow"]
            + episode_metrics["drop_delay"]
        )

        total_arrivals = (
            episode_metrics["arrivals"]
        )

        packet_loss_rate = np.divide(
            total_dropped,
            total_arrivals,
            out=np.zeros(
                NUM_SBS,
                dtype=np.float64
            ),
            where=total_arrivals > 0
        )

        mbs_offload_ratio = np.divide(
            episode_metrics["served_mbs"],
            total_served,
            out=np.zeros(
                NUM_SBS,
                dtype=np.float64
            ),
            where=total_served > 0
        )

        mean_delay_ms = np.divide(
            episode_metrics["delay_sum_s"],
            episode_metrics["delay_count"],
            out=np.zeros(
                NUM_SBS,
                dtype=np.float64
            ),
            where=episode_metrics["delay_count"] > 0
        ) * 1000.0

        average_power_w = (
            episode_metrics["energy_j"]
            / (steps_completed * STEP_SECONDS)
        )

        average_throughput_mbps = (
            episode_metrics["throughput_sum_mbps"]
            / steps_completed
        )

        mode_percent = (
            episode_metrics["mode_steps"]
            / steps_completed
            * 100.0
        )

        for sbs_id in range(NUM_SBS):

            mean_loss = (
                float(
                    np.mean(
                        episode_losses[sbs_id]
                    )
                )
                if episode_losses[sbs_id]
                else np.nan
            )

            episode_result_rows.append({
                "episode": episode,
                "sbs_id": sbs_id,
                "reward": (
                    episode_metrics[
                        "reward"
                    ][sbs_id]
                ),
                "energy_j": (
                    episode_metrics[
                        "energy_j"
                    ][sbs_id]
                ),
                "average_power_w": (
                    average_power_w[sbs_id]
                ),
                "arrivals": int(
                    total_arrivals[sbs_id]
                ),
                "served_sbs": int(
                    episode_metrics[
                        "served_sbs"
                    ][sbs_id]
                ),
                "served_mbs": int(
                    episode_metrics[
                        "served_mbs"
                    ][sbs_id]
                ),
                "total_served": int(
                    total_served[sbs_id]
                ),
                "mbs_offload_ratio": (
                    mbs_offload_ratio[sbs_id]
                ),
                "drop_overflow": int(
                    episode_metrics[
                        "drop_overflow"
                    ][sbs_id]
                ),
                "drop_delay": int(
                    episode_metrics[
                        "drop_delay"
                    ][sbs_id]
                ),
                "total_dropped": int(
                    total_dropped[sbs_id]
                ),
                "packet_loss_rate": (
                    packet_loss_rate[sbs_id]
                ),
                "mean_delay_ms": (
                    mean_delay_ms[sbs_id]
                ),
                "average_throughput_mbps": (
                    average_throughput_mbps[
                        sbs_id
                    ]
                ),
                "switches": int(
                    episode_metrics[
                        "switches"
                    ][sbs_id]
                ),
                "active_percent": (
                    mode_percent[sbs_id, 0]
                ),
                "sm1_percent": (
                    mode_percent[sbs_id, 1]
                ),
                "sm2_percent": (
                    mode_percent[sbs_id, 2]
                ),
                "sm3_percent": (
                    mode_percent[sbs_id, 3]
                ),
                "epsilon": (
                    agents[sbs_id].epsilon
                ),
            })

            training_result_rows.append({
                "episode": episode,
                "sbs_id": sbs_id,
                "mean_loss": mean_loss,
                "training_updates_total": (
                    agents[
                        sbs_id
                    ].training_steps
                ),
                "training_updates_episode": (
                    len(
                        episode_losses[sbs_id]
                    )
                ),
                "epsilon": (
                    agents[sbs_id].epsilon
                ),
            })

        current_episode_rows = [
            row
            for row in episode_result_rows
            if row["episode"] == episode
        ]

        current_training_rows = [
            row
            for row in training_result_rows
            if row["episode"] == episode
        ]

        append_rows_to_csv(
            EPISODE_RESULTS_FILE,
            EPISODE_FIELDNAMES,
            current_episode_rows
        )

        append_rows_to_csv(
            TRAINING_RESULTS_FILE,
            TRAINING_FIELDNAMES,
            current_training_rows
        )

        print(
            f"Episode {episode}: "
            "results saved safely to CSV."
        )

        if (
            episode == 1
            or episode % 10 == 0
            or episode == NUM_EPISODES
        ):
            print()
            print("=" * 60)
            print(
                f"STAGE 5C METRICS - EPISODE {episode}"
            )
            print("=" * 60)

            for sbs_id in range(NUM_SBS):

                print()
                print(f"SBS{sbs_id}")
                print(
                    "  Reward              :",
                    round(
                        episode_metrics["reward"][sbs_id],
                        4
                    )
                )
                print(
                    "  Energy               :",
                    round(
                        episode_metrics["energy_j"][sbs_id],
                        6
                    ),
                    "J"
                )
                print(
                    "  Average power        :",
                    round(
                        average_power_w[sbs_id],
                        4
                    ),
                    "W"
                )
                print(
                    "  Arrivals             :",
                    int(total_arrivals[sbs_id])
                )
                print(
                    "  Served by SBS        :",
                    int(
                        episode_metrics[
                            "served_sbs"
                        ][sbs_id]
                    )
                )
                print(
                    "  Served by MBS        :",
                    int(
                        episode_metrics[
                            "served_mbs"
                        ][sbs_id]
                    )
                )
                print(
                    "  Total served         :",
                    int(total_served[sbs_id])
                )
                print(
                    "  Dropped              :",
                    int(total_dropped[sbs_id])
                )
                print(
                    "  Packet loss          :",
                    round(
                        packet_loss_rate[sbs_id] * 100.0,
                        4
                    ),
                    "%"
                )
                print(
                    "  Mean delay           :",
                    round(
                        mean_delay_ms[sbs_id],
                        4
                    ),
                    "ms"
                )
                print(
                    "  Average throughput   :",
                    round(
                        average_throughput_mbps[sbs_id],
                        4
                    ),
                    "Mbps"
                )
                print(
                    "  Switches             :",
                    int(
                        episode_metrics[
                            "switches"
                        ][sbs_id]
                    )
                )

                print(
                    "  Mode occupancy       : "
                    f"ACTIVE {mode_percent[sbs_id, 0]:.2f}% | "
                    f"SM1 {mode_percent[sbs_id, 1]:.2f}% | "
                    f"SM2 {mode_percent[sbs_id, 2]:.2f}% | "
                    f"SM3 {mode_percent[sbs_id, 3]:.2f}%"
                )

        # ----------------------------------------------------
        # FedAvg ONCE after the episode
        # ----------------------------------------------------

        print()
        print(
            f"Episode {episode}: "
            "performing FedAvg..."
        )

        global_weights = federated_average(
            agents
        )

        broadcast_global_weights(
            agents,
            global_weights
        )

        # Verify online and target networks received
        # exactly the global model.
        online_equal = True
        target_equal = True

        for agent in agents:

            for name, parameter in (
                agent.online_network
                .state_dict()
                .items()
            ):

                if not torch.equal(
                    parameter,
                    global_weights[name],
                ):
                    online_equal = False
                    break

            for name, parameter in (
                agent.target_network
                .state_dict()
                .items()
            ):

                if not torch.equal(
                    parameter,
                    global_weights[name],
                ):
                    target_equal = False
                    break

        fedavg_pass = (
            online_equal
            and target_equal
        )

        if not fedavg_pass:
            all_fedavg_rounds_passed = False

        if (
            episode % CHECKPOINT_EVERY == 0
            and fedavg_pass
        ):
            save_model_checkpoint(
                CHECKPOINT_FILE,
                agents,
                episode
            )

            print(
                f"Episode {episode}: "
                "latest model checkpoint saved."
            )

        replay_sizes = [
            len(agent.replay_buffer)
            for agent in agents
        ]

        training_steps = [
            agent.training_steps
            for agent in agents
        ]

        episode_replay_sizes.append(
            replay_sizes.copy()
        )

        episode_training_steps.append(
            training_steps.copy()
        )

        print()
        print(
            f"EPISODE {episode} COMPLETE"
        )
        print(
            "Steps completed  :",
            steps_completed
        )
        print(
            "Replay sizes     :",
            replay_sizes
        )
        print(
            "Training updates :",
            training_steps
        )
        print(
            "Epsilon          :",
            [
                round(agent.epsilon, 6)
                for agent in agents
            ]
        )
        print(
            "FedAvg online    :",
            online_equal
        )
        print(
            "FedAvg target    :",
            target_equal
        )

    save_model_checkpoint(
        FINAL_MODEL_FILE,
        agents,
        NUM_EPISODES
    )

    print()
    print(
        "Final trained model saved:",
        FINAL_MODEL_FILE
    )

    # ========================================================
    # Final Stage 5B verification
    # ========================================================

    expected_replay_sizes = [
        [
            min(
                episode * STEPS_PER_EPISODE,
                50000
            )
            for _ in range(NUM_SBS)
        ]
        for episode in range(
            1,
            NUM_EPISODES + 1
        )
    ]

    replay_persisted = (
        episode_replay_sizes
        == expected_replay_sizes
    )

    training_persisted = all(
        episode_training_steps[index][sbs_id]
        >
        episode_training_steps[index - 1][sbs_id]

        for index in range(
            1,
            NUM_EPISODES
        )

        for sbs_id in range(NUM_SBS)
    )

    weights_changed = []

    for sbs_id in range(NUM_SBS):

        changed = False

        current_weights = (
            agents[sbs_id]
            .online_network
            .state_dict()
        )

        for name, initial_parameter in (
            initial_weights[sbs_id].items()
        ):

            if not torch.equal(
                initial_parameter,
                current_weights[name],
            ):
                changed = True
                break

        weights_changed.append(changed)

    checkpoint_exists = CHECKPOINT_FILE.exists()
    final_model_exists = FINAL_MODEL_FILE.exists()

    stage5b_pass = (
        all_episodes_completed
        and all_actions_feasible
        and replay_persisted
        and training_persisted
        and all(weights_changed)
        and all_fedavg_rounds_passed
        and checkpoint_exists
        and final_model_exists
    )

    print()
    print("=" * 60)
    print("STAGE 5B RESULTS")
    print("=" * 60)

    print(
        "All episodes reached 1000 steps :",
        all_episodes_completed
    )

    print(
        "All actions feasible             :",
        all_actions_feasible
    )

    print(
        "Replay persisted across episodes :",
        replay_persisted
    )

    print(
        "Final replay sizes               :",
        episode_replay_sizes[-1]
    )

    print(
        "Training persisted               :",
        training_persisted
    )

    print(
        "Final training updates           :",
        episode_training_steps[-1]
    )

    print(
        "Agent weights changed            :",
        weights_changed
    )

    print(
        "FedAvg after every episode       :",
        all_fedavg_rounds_passed
    )

    print()

    print(
        "Latest checkpoint saved           :",
        checkpoint_exists
    )

    print(
        "Final model saved                 :",
        final_model_exists
    )

    print(
        "STAGE 5B MULTI-EPISODE TRAINING:",
        "PASS" if stage5b_pass else "FAIL"
    )

    # ========================================================
    # Stage 5C result saving
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("=" * 60)
    print("STAGE 5C RESULT SAVING")
    print("=" * 60)

    print(
        "Episode result rows  :",
        len(episode_result_rows)
    )

    print(
        "Training result rows :",
        len(training_result_rows)
    )

    print(
        "Episode CSV          :",
        EPISODE_RESULTS_FILE
    )

    print(
        "Training CSV         :",
        TRAINING_RESULTS_FILE
    )

    stage5c_pass = (
        len(episode_result_rows)
        == NUM_EPISODES * NUM_SBS
        and
        len(training_result_rows)
        == NUM_EPISODES * NUM_SBS
        and
        EPISODE_RESULTS_FILE.exists()
        and
        TRAINING_RESULTS_FILE.exists()
    )

    print()
    print(
        "STAGE 5C EXPERIMENT INSTRUMENTATION:",
        "PASS" if stage5c_pass else "FAIL"
    )

finally:

    if env is not None:
        env.close()

    print()
    print("Python client closed.")