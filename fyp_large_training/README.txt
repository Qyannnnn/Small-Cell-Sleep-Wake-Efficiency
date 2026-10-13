Put the folder fyp_large_training inside:
/home/saman/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge/

Run:
cd /home/saman/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
python3 fyp_large_training/prepare_and_train.py --episodes 200 --steps 128 --load 0.7

For a quick test first:
python3 fyp_large_training/prepare_and_train.py --episodes 3 --steps 128 --load 0.7

The script makes train-ddqn-mbs-experiment.py as a copy of your CURRENT train-ddqn.py, enabling --mbsOffload=1, and saves graphs and model checkpoints under overnight/mbs-training-<timestamp>/.
No existing source is overwritten except the experiment trainer copy on repeat.
IMPORTANT: This is actual training on your laptop, NOT a completed run. Graphs are only produced after running. 200 x 128 steps may take hours. 7 agents and FedAvg every 500 steps. If your trainer differs substantially, script will refuse to patch. Outputs are not necessarily publication-ready. Do not conflate modeled energy with measured energy.
