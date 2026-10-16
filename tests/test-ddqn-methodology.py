import importlib.util,unittest
from pathlib import Path
import numpy as np
import torch
here=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('training',here/'train-ddqn.py'); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
D=m.ddqn.STATE_DIM
class Tests(unittest.TestCase):
 def setUp(self): torch.manual_seed(13);torch.set_num_threads(1)
 def test_masked_double_target(self):
  a=m.ddqn.DDQNAgent(batch_size=1,learning_rate=0,gamma=.95)
  with torch.no_grad():
   for net in (a.online_network,a.target_network):
    for p in net.parameters():p.zero_()
   a.online_network.network[-1].bias.copy_(torch.tensor([1.,4.,100.,3.]))
   a.target_network.network[-1].bias.copy_(torch.tensor([10.,20.,30.,90.]))
  # Invalid action 2 has highest online Q, while target prefers valid action 3.
  # Correct DDQN selects online action 1, evaluates target Q=20.
  a.store_transition(np.zeros(D),0,2,np.zeros(D),False,[1,1,1,1],[1,1,0,1])
  self.assertAlmostEqual(a.train_step(),(2+.95*20-1)**2,places=5)
  self.assertEqual(a.training_steps,1)
 def test_terminal_no_bootstrap(self):
  a=m.ddqn.DDQNAgent(batch_size=1,learning_rate=0)
  with torch.no_grad():
   for net in (a.online_network,a.target_network):
    for p in net.parameters():p.zero_()
   a.target_network.network[-1].bias.fill_(100)
  a.store_transition(np.zeros(D),0,-3,np.zeros(D),True,[1]*4,[1,0,0,0])
  self.assertAlmostEqual(a.train_step(),9,places=5)
 def test_exploration_and_greedy_mask(self):
  a=m.ddqn.DDQNAgent()
  for explore in [True,False]:
   for _ in range(30):self.assertEqual(a.select_action(np.zeros(D),[0,0,1,0],explore),2)
 def test_active_biased_exploration(self):
  a=m.ddqn.DDQNAgent(explore_active_prob=1.0);a.epsilon=1.0
  for _ in range(30):self.assertEqual(a.select_action(np.zeros(D),[1,1,1,1]),0)
  # A masked ACTIVE falls back to a uniform feasible action.
  for _ in range(30):self.assertEqual(a.select_action(np.zeros(D),[0,0,0,1]),3)
 def test_optimizer_and_target_sync(self):
  a=m.ddqn.DDQNAgent(batch_size=1,target_update_interval=2)
  before=[p.clone() for p in a.online_network.parameters()]
  a.store_transition(np.ones(D),0,5,np.ones(D),False,[1]*4,[1]*4)
  a.train_step();a.train_step()
  self.assertTrue(any(not torch.equal(x,y) for x,y in zip(before,a.online_network.parameters())))
  self.assertTrue(all(torch.equal(x,y) for x,y in zip(a.online_network.parameters(),a.target_network.parameters())))
 def test_weighted_fedavg(self):
  agents=[m.ddqn.DDQNAgent() for _ in range(2)]
  with torch.no_grad():
   for a,v in zip(agents,[2.,10.]):
    for p in a.online_network.parameters():p.fill_(v)
  changes=m.fedavg(agents,[3,1]);self.assertTrue(all(x>0 for x in changes))
  for a in agents:
   for p in a.online_network.parameters():self.assertTrue(torch.equal(p,torch.full_like(p,4.)))
if __name__=='__main__':unittest.main(verbosity=2)
