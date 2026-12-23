"""DF-DRL-ASM: distributed federated deep reinforcement learning for advanced sleep modes (ASM) of small cells.

Five small base stations (SBSs) under one macro base station (MBS) each run their own RL agent. Every 1 ms the
agent of an SBS chooses ACTIVE or one of three sleep modes (SM1-SM3). The MBS averages the agents' models every
2,000 training steps (FedAvg), so the agents learn together without sharing their traffic data.

The package has one class per part of the framework, so each part can be read and shown on its own:

    config.py        NetworkConfig, TrainConfig      every experiment value in one place, with its source
    simulator.py     Ns3Simulator, Observation       the ns-3 5G network, used as the RL environment
    reward.py        RewardFunction                  reward of one SBS from its five terms
    agents/          Agent (base class)              what every agent must be able to do
                     DDQNAgent, PPOAgent,            the three learners compared in the report
                     QLearningAgent
                     FixedActionAgent                the Always ACTIVE baseline
    federated.py     FedAvgServer                    federated averaging at the MBS
    schedules.py     LinearEpsilon                   exploration rate over training
    recorder.py      RunRecorder                     steps.csv, episodes.csv, fedavg.jsonl, summary.json
    runner.py        EpisodeRunner                   one episode: agents <-> simulator, shared by training and testing
    trainer.py       Trainer                         training loop, FedAvg, checkpoints, crash-safe resume
    evaluator.py     Evaluator                       testing of trained models and of the baseline

Command-line entry points (project folder): train.py (training), test.py (testing), run_experiment.py (both).
"""
