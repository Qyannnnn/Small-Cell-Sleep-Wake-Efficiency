"""Federated averaging at the MBS (report Section 3.6).

Every `interval` training steps (counted over the whole run, not per episode) the MBS collects the models of the five
SBS agents, averages them and sends the average back to every agent. Only model parameters are exchanged; the
agents' traffic and experience stay local. How a model is averaged depends on the agent kind:
neural agents average their network parameters, Q-learning averages its tables (agent class federated_average).
"""


class FedAvgServer:

    def __init__(self, interval):
        self.interval = int(interval)      # 0 = independent agents (no averaging)
        self.rounds = 0

    def due(self, global_step, n_agents):
        return bool(self.interval) and global_step % self.interval == 0 and n_agents > 1

    def aggregate(self, agents, global_step):
        """One FedAvg round; returns the record written to fedavg.jsonl."""
        counts = [a.sample_count() for a in agents]
        changes = type(agents[0]).federated_average(agents)
        self.rounds += 1
        return dict(step=global_step, counts=counts, parameter_l1_changes=changes)
