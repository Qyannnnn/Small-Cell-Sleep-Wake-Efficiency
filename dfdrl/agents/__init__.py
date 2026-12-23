"""The agents compared in the report and a factory to build or reload them by name."""
import torch

from .base import Agent, FixedActionAgent
from .ddqn import DDQNAgent
from .ppo import PPOAgent
from .qlearning import QLearningAgent

AGENTS = {'ddqn': DDQNAgent, 'ppo': PPOAgent, 'qlearning': QLearningAgent, 'fixed': FixedActionAgent}


def make_agent(algo, **hyper):
    """A new agent of this kind with these hyperparameters (constructor arguments)."""
    return AGENTS[algo](**hyper)


def load_agent(path):
    """Rebuild a trained agent from its checkpoint (agent-<i>.pt or agent-<i>-epNNNN.pt) for testing."""
    saved = torch.load(path, map_location='cpu', weights_only=False)
    agent = make_agent(saved['algo'], **saved['agent_config'])
    agent.load_model_state(saved)
    agent.epsilon = 0.0
    return agent


__all__ = ['Agent', 'FixedActionAgent', 'DDQNAgent', 'PPOAgent', 'QLearningAgent', 'AGENTS', 'make_agent',
           'load_agent']
