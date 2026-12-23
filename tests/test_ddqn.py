"""Unit tests of the DDQN agent used for the final runs (dfdrl/agents/ddqn.py): learning target, masking,
exploration, target-network copy, n-step returns and weighted FedAvg, each against a value worked out by hand.
Usage: PYTHONPATH=. .venv/bin/python tests/test-ddqn-methodology.py"""
import unittest

import numpy as np
import torch

from dfdrl.agents import DDQNAgent
from dfdrl.simulator import STATE_DIM as D


def agent(**kw):
    """n_step=1 and squared-error loss unless a test asks otherwise, so the expected losses are easy to check."""
    kw.setdefault('n_step', 1)
    kw.setdefault('loss', 'mse')
    return DDQNAgent(**kw)


def zero_networks(a):
    with torch.no_grad():
        for net in (a.online_network, a.target_network):
            for p in net.parameters():
                p.zero_()


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)

    def test_masked_double_target(self):
        a = agent(batch_size=1, learning_rate=0, gamma=.95)
        zero_networks(a)
        with torch.no_grad():
            a.online_network.network[-1].bias.copy_(torch.tensor([1., 4., 100., 3.]))
            a.target_network.network[-1].bias.copy_(torch.tensor([10., 20., 30., 90.]))
        # Infeasible action 2 has the highest online Q and the target prefers action 3. Correct DDQN lets the online
        # network choose among feasible actions (action 1) and takes its value from the target network (20).
        a.store_transition(np.zeros(D), 0, 2, np.zeros(D), False, [1, 1, 1, 1], [1, 1, 0, 1])
        self.assertAlmostEqual(a.train_step(), (2 + .95 * 20 - 1) ** 2, places=5)
        self.assertEqual(a.training_steps, 1)

    def test_terminal_no_bootstrap(self):
        a = agent(batch_size=1, learning_rate=0)
        zero_networks(a)
        with torch.no_grad():
            a.target_network.network[-1].bias.fill_(100)
        a.store_transition(np.zeros(D), 0, -3, np.zeros(D), True, [1] * 4, [1, 0, 0, 0])
        self.assertAlmostEqual(a.train_step(), 9, places=5)

    def test_exploration_and_greedy_mask(self):
        a = agent()
        for explore in [True, False]:
            for _ in range(30):
                self.assertEqual(a.select_action(np.zeros(D), [0, 0, 1, 0], explore), 2)

    def test_active_biased_exploration(self):
        a = agent(explore_active_prob=1.0)
        a.epsilon = 1.0
        for _ in range(30):
            self.assertEqual(a.select_action(np.zeros(D), [1, 1, 1, 1]), 0)
        # A masked ACTIVE falls back to a feasible action.
        for _ in range(30):
            self.assertEqual(a.select_action(np.zeros(D), [0, 0, 0, 1]), 3)

    def test_optimizer_and_target_sync(self):
        a = agent(batch_size=1, target_sync=2)
        before = [p.clone() for p in a.online_network.parameters()]
        a.store_transition(np.ones(D), 0, 5, np.ones(D), False, [1] * 4, [1] * 4)
        a.train_step()
        a.train_step()
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(before, a.online_network.parameters())))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.online_network.parameters(),
                                                              a.target_network.parameters())))

    def test_nstep_returns(self):
        # n=3, gamma=.9, rewards 1..5, episode ends at step 5: windows give 5.23, 7.94, 10.65; the tail gives 8.5 and 5.
        a = agent(gamma=.9, n_step=3)
        for t in range(5):
            a.store_transition(np.full(D, t), t % 4, t + 1., np.full(D, t + 1), t == 4, [1] * 4, [1] * 4)
        buf = list(a.replay_buffer.buffer)
        self.assertEqual(len(buf), 5)
        self.assertEqual(len(a.nstep_queue), 0)
        expected = [(0, 5.23, 3, False), (1, 7.94, 4, False), (2, 10.65, 5, True), (3, 8.5, 5, True), (4, 5., 5, True)]
        for (s0, act, r, ns, done, _, _), (t0, exp_r, exp_ns, exp_done) in zip(buf, expected):
            self.assertEqual(s0[0], t0)
            self.assertEqual(act, t0 % 4)
            self.assertAlmostEqual(r, exp_r, places=5)
            self.assertEqual(ns[0], exp_ns)
            self.assertEqual(done, exp_done)
        # A non-terminal n-step transition bootstraps with gamma**n from the state n steps ahead.
        b = agent(batch_size=1, learning_rate=0, gamma=.9, n_step=3)
        zero_networks(b)
        with torch.no_grad():
            b.target_network.network[-1].bias.fill_(10)
        b.replay_buffer.store(np.zeros(D), 0, 5.23, np.zeros(D), False, [1] * 4, [1] * 4)
        self.assertAlmostEqual(b.train_step(), (5.23 + .9 ** 3 * 10) ** 2, places=4)

    def test_nstep_one_is_plain_ddqn(self):
        a = agent(gamma=.9)
        for t in range(3):
            a.store_transition(np.full(D, t), 0, t + 1., np.full(D, t + 1), t == 2, [1] * 4, [1] * 4)
        self.assertEqual([x[2] for x in a.replay_buffer.buffer], [1., 2., 3.])

    def test_weighted_fedavg(self):
        # Agent 0 has 3 transitions and parameters 2, agent 1 has 1 transition and parameters 10:
        # the experience-weighted average is (3 x 2 + 1 x 10) / 4 = 4.
        agents = [agent(), agent()]
        with torch.no_grad():
            for a, v in zip(agents, [2., 10.]):
                for p in a.online_network.parameters():
                    p.fill_(v)
        for a, n in zip(agents, [3, 1]):
            for _ in range(n):
                a.replay_buffer.store(np.zeros(D), 0, 0., np.zeros(D), False, [1] * 4, [1] * 4)
        changes = DDQNAgent.federated_average(agents)
        self.assertTrue(all(x > 0 for x in changes))
        for a in agents:
            for p in a.online_network.parameters():
                self.assertTrue(torch.equal(p, torch.full_like(p, 4.)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
