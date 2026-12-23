# Check that the cleaned-up code (dfdrl/, train.py) trains EXACTLY like the old trainer (train-ddqn-mbs-experiment.py):
# same network (v21), same seed, same settings -> the logged steps, episodes and FedAvg rounds must be identical.
# Short runs (4 episodes x 64 steps, warm-up 1 episode, epsilon over 100 steps, FedAvg every 100 steps) so that
# warm-up, exploration, learning and FedAvg all happen. Then the same for testing (evaluate.py vs evaluate-ddqn.py).
# Usage: bash tests/check_equivalence.sh <output folder under results/>
set -e
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=$1
PY=.venv/bin/python
mkdir -p $OUT

OLD_NET="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 64 --mbs-offload
  --ue-positions layouts/v21-ue-positions-50m.csv --antenna-side 1 --indoor-share 1 --o2i-low-loss-share 1
  --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26 --sinr-min-db 10 --sinr-max-db 40
  --mbs-packets-per-step 2 --mbs-capacity 20 --mbs-tx-power-dbm 43
  --weights 1 2 3 2 0.2 --reward-mode real --learn-reward-scale 0.0025"
OLD_RUN="--episodes 4 --seed 13 --load 0 --fedavg-interval 100 --epsilon-horizon 100 --explore-active-prob 0.5
  --fed-same-init --gamma 0.99 --hidden 64 64 --max-wall-seconds 7200"
NEW_RUN="--network v21 --steps 64 --episodes 4 --seed 13 --load-low 0.3 --load-high 2.0 --fedavg-interval 100
  --epsilon-horizon 100 --explore-active-prob 0.5 --checkpoint-every 0"


# ---- training: the three agents, old and new ----

$PY train-ddqn-mbs-experiment.py $OLD_NET $OLD_RUN --warmup-active-episodes 1 --algo ddqn --lr 0.0005 --batch-size 64 \
  --replay-capacity 25000 --target-sync 500 --n-step 16 --ddqn-loss huber --output $OUT/old-ddqn > $OUT/old-ddqn.stdout 2>&1 &
$PY train.py $NEW_RUN --warmup-active-episodes 1 --algo ddqn --hyper learning_rate=0.0005 batch_size=64 \
  replay_capacity=25000 target_sync=500 n_step=16 loss=huber --output $OUT/new-ddqn > $OUT/new-ddqn.stdout 2>&1 &

$PY train-ddqn-mbs-experiment.py $OLD_NET $OLD_RUN --algo ppo --lr 0.001 --ppo-rollout 100 --ppo-epochs 4 \
  --ppo-entropy 0.01 --batch-size 64 --output $OUT/old-ppo > $OUT/old-ppo.stdout 2>&1 &
$PY train.py $NEW_RUN --warmup-active-episodes 0 --algo ppo --hyper learning_rate=0.001 rollout_length=100 epochs=4 \
  entropy_coef=0.01 batch_size=64 --output $OUT/new-ppo > $OUT/new-ppo.stdout 2>&1 &

$PY train-ddqn-mbs-experiment.py $OLD_NET $OLD_RUN --warmup-active-episodes 1 --algo qlearning --lr 0.05 --q-init 40 \
  --q-alpha-power 0.7 --n-step 1 --output $OUT/old-qlearning > $OUT/old-qlearning.stdout 2>&1 &
$PY train.py $NEW_RUN --warmup-active-episodes 1 --algo qlearning --hyper learning_rate=0.05 q_init=40 alpha_power=0.7 \
  n_step=1 --output $OUT/new-qlearning > $OUT/new-qlearning.stdout 2>&1 &
wait


# ---- testing: old greedy evaluation of the OLD models vs new evaluation of the NEW models (same weights if
# training matched), 3 episodes at load 0.5, and the Always ACTIVE baseline ----

for algo in ddqn ppo qlearning; do
  $PY evaluate-ddqn.py $OLD_NET --episodes 3 --load 0.5 --seed 91000 --checkpoint-dir $OUT/old-$algo \
    --output $OUT/old-test-$algo > $OUT/old-test-$algo.stdout 2>&1 &
  $PY evaluate.py --network v21 --steps 64 --models $OUT/new-$algo --load 0.5 --episodes 3 --seed 91000 \
    --output $OUT/new-test-$algo > $OUT/new-test-$algo.stdout 2>&1 &
done
$PY run-all-active-baseline.py $OLD_NET --fixed-action 0 --episodes 3 --load 0.5 --seed 91000 \
  --output $OUT/old-test-aa > $OUT/old-test-aa.stdout 2>&1 &
$PY evaluate.py --network v21 --steps 64 --baseline --load 0.5 --episodes 3 --seed 91000 \
  --output $OUT/new-test-aa > $OUT/new-test-aa.stdout 2>&1 &
wait
echo "runs done"
