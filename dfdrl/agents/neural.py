"""Shared part of the two neural-network agents (DDQN and PPO): FedAvg of their network parameters and saving."""
from .base import Agent


class NeuralAgent(Agent):
    """An agent whose policy is the neural network self.online_network."""

    @classmethod
    def federated_average(cls, agents):
        """FedAvg (McMahan et al., 2017): every parameter becomes the average over the agents, weighted by each
        agent's amount of experience (sample_count). All agents then continue from the same averaged network."""
        counts = [a.sample_count() for a in agents]
        total = sum(counts)
        if total <= 0:
            raise ValueError('FedAvg needs positive sample count')
        states = [a.online_network.state_dict() for a in agents]
        avg = {k: sum(s[k] * (n / total) for s, n in zip(states, counts)) for k in states[0]}
        before = [{k: v.clone() for k, v in s.items()} for s in states]
        for a in agents:
            a.online_network.load_state_dict(avg, strict=False)
        return [sum((before[i][k] - avg[k]).abs().sum().item() for k in avg) for i in range(len(agents))]

    def model_state(self):
        return dict(online=self.online_network.state_dict(), target=self.target_network.state_dict(),
                    optimizer=self.optimizer.state_dict())

    def load_model_state(self, state):
        self.online_network.load_state_dict(state['online'])
        if self.target_network is not self.online_network:
            self.target_network.load_state_dict(state['target'])
