# What a batch leaves in Adam

Each intervention uses 256 replay slots. The docking environment has four hindsight labels. A 65:63 batch draws a fair sign, puts 65 cancelling pairs on that side and 63 on the other. It uses the same labels as the 128:0 batch. Each terminal number is the original-goal return change from initialization, multiplied by 100.

On an NVIDIA GPU with CUDA-enabled PyTorch, run the following from this directory. The files alongside these scripts contain the recorded outputs.

```sh
python run.py > results.json
python baselines.py > baselines.json
python two_axes.py > axes.json
python control.py > control.jsonl
python escape.py > escape.jsonl
python history.py > history.json
python summarize.py
```

The first three commands audit independent-label baselines, inherited Adam state, and policies over batch counts. The fourth compares one final-layer Adam step at 12 learned-critic checkpoints per continuous-control task. The fifth runs 128 updates from 512 paired starts for each of 27 docking settings. Original-goal orientation varies while the replay axes stay fixed. The last experiment holds the first position fixed and independently rescales the two Adam moments before 127 ordinary updates. All simulations require CUDA. The summary reads results without training.

At the exact aligned saddle with socket spacing 1.4, shrinking the first batch imbalance increased terminal gain from 5.518 to 6.111. A small isotropic kick matched in pre-Adam norm reached 6.108. At a right angle the structured kick cannot escape and the random kick still can. The 512 draws share a generator seed across settings. These comparisons characterize a specified simulator and optimizer trajectory.
