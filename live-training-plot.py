import time
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


RESULTS_DIR = (
    Path.home()
    / "ns-allinone-3.40"
    / "ns-3.40"
    / "fyp-results"
)

EPISODE_FILE = RESULTS_DIR / "episode_results.csv"
TRAINING_FILE = RESULTS_DIR / "training_results.csv"

REFRESH_SECONDS = 2


plt.ion()

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

fig.suptitle(
    "Federated DDQN Live Training Monitor"
)


while True:

    try:

        if (
            not EPISODE_FILE.exists()
            or not TRAINING_FILE.exists()
        ):
            print(
                "Waiting for training CSV files..."
            )
            time.sleep(REFRESH_SECONDS)
            continue

        episode_df = pd.read_csv(
            EPISODE_FILE
        )

        training_df = pd.read_csv(
            TRAINING_FILE
        )

        if (
            episode_df.empty
            or training_df.empty
        ):
            time.sleep(REFRESH_SECONDS)
            continue

        # Average the 3 SBSs for each episode.
        episode_mean = (
            episode_df
            .groupby("episode")
            .mean(numeric_only=True)
        )

        training_mean = (
            training_df
            .groupby("episode")
            .mean(numeric_only=True)
        )

        # Clear previous plots.
        for ax in axes.flat:
            ax.clear()

        # ----------------------------------------
        # 1. Episode reward
        # ----------------------------------------

        # ----------------------------------------
        # Reward + 20-episode moving average
        # ----------------------------------------

        reward_moving_average = (
            episode_mean["reward"]
            .rolling(
                window=20,
                min_periods=1
            )
            .mean()
        )

        axes[0, 0].plot(
            episode_mean.index,
            episode_mean["reward"],
            alpha=0.35,
            label="Raw mean reward"
        )

        axes[0, 0].plot(
            episode_mean.index,
            reward_moving_average,
            linewidth=2.5,
            label="20-episode moving average"
        )

        axes[0, 0].set_title(
            "Mean Episode Reward"
        )

        axes[0, 0].set_xlabel(
            "Episode"
        )

        axes[0, 0].set_ylabel(
            "Reward"
        )

        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # ----------------------------------------
        # 2. Training loss
        # ----------------------------------------

        axes[0, 1].plot(
            training_mean.index,
            training_mean["mean_loss"]
        )

        axes[0, 1].set_title(
            "Mean DDQN Training Loss"
        )

        axes[0, 1].set_xlabel(
            "Episode"
        )

        axes[0, 1].set_ylabel(
            "Loss"
        )

        axes[0, 1].grid(True)

        # ----------------------------------------
        # 3. SBS energy
        # ----------------------------------------

        axes[1, 0].plot(
            episode_mean.index,
            episode_mean["energy_j"]
        )

        axes[1, 0].set_title(
            "Mean SBS Energy"
        )

        axes[1, 0].set_xlabel(
            "Episode"
        )

        axes[1, 0].set_ylabel(
            "Energy (J)"
        )

        axes[1, 0].grid(True)

        # ----------------------------------------
        # 4. Epsilon
        # ----------------------------------------

        axes[1, 1].plot(
            episode_mean.index,
            episode_mean["epsilon"]
        )

        axes[1, 1].set_title(
            "Exploration (Epsilon)"
        )

        axes[1, 1].set_xlabel(
            "Episode"
        )

        axes[1, 1].set_ylabel(
            "Epsilon"
        )

        axes[1, 1].grid(True)

        fig.tight_layout(
            rect=[0, 0, 1, 0.96]
        )

        plt.pause(REFRESH_SECONDS)

    except KeyboardInterrupt:

        print()
        print("Live plot closed.")
        break

    except Exception as error:

        print(
            "Plot update error:",
            error
        )

        time.sleep(REFRESH_SECONDS)


plt.ioff()
plt.close()