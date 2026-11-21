# v21 step 3 smoke test: env v21 (real-unit reward, agents learn from reward / 400), 4 training episodes per agent at
# load 0.5, seed 13: PPO with every new option on (LR anneal to 10%, KL stop 0.02, value normalisation + clipping),
# DDQN with Huber loss, Q-learning n-step 16. Checks the options run end to end in the simulator (not a result).
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=$(dirname $0)
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
.venv/bin/python train-ddqn-mbs-experiment.py $ARGS --algo ppo --ppo-rollout 256 --ppo-lr-final 0.1 --ppo-target-kl 0.02 \
  --ppo-value-norm --ppo-value-clip --episodes 4 --seed 13 --load 0.5 --output $OUT/ppo > $OUT/ppo.stdout 2>&1 &
.venv/bin/python train-ddqn-mbs-experiment.py $ARGS --algo ddqn --ddqn-loss huber --n-step 16 --episodes 4 --seed 13 --load 0.5 \
  --output $OUT/ddqn > $OUT/ddqn.stdout 2>&1 &
.venv/bin/python train-ddqn-mbs-experiment.py $ARGS --algo qlearning --n-step 16 --episodes 4 --seed 13 --load 0.5 \
  --output $OUT/qlearning > $OUT/qlearning.stdout 2>&1 &
wait
