# Which differences between two replay histories are worth remembering?

This follow-up asks how much of a separately trained pair of policies can be reproduced by one policy that remembers selected parameter differences. The learning signal comes from two replay objectives. A bad difference to discard is one that would change where their next update takes the shared policy.

The original paper compared replacing tied rollout advantages with skipping the tied update. A fitted replacement reduced held-out success by 4.25 points on GSM8K and 2.90 on IFEval in its paired runs. *Walking With Others* instead fixed a single checkpoint and showed that the grouping of achieved goals can change the sign of a step on the original task. This study follows two update histories from the same checkpoint. It uses goal relabeling in continuous control and a tied-advantage intervention in a small language model. [When Does Hindsight Relabeling Help?](https://docs.google.com/document/d/1x90SDUFMMfHxSbdm_O0TF4TQYwFIFdmaoq49PzEadsc/edit?tab=t.38tgkqg7wopk) · [Walking With Others](https://www.overleaf.com/project/6b0df5ce654184de7ee2b41d)

[Download the source, per-seed records and reproduction files](branch_history_experiments.zip).

## Findings

At 128 steps the sparse rule closed 59% of the gate's parameter gap at a nominal 1% storage budget. The same rule closed 12% on the arm, 3% on digit copy and 9% on last-digit addition. Fractional coordinate counts round up (four of 320 adapter weights on the language tasks).

| Task | Random coordinates | Largest initial difference | Next-update influence | Influence in rotated coordinates | Original return change from influence in native coordinates |
|---|---:|---:|---:|---:|---:|
| Gated navigation | 2.5% | 59.2% | 58.9% | 35.3% | +0.059 points [−0.004, +0.138] |
| Two-link arm | 0.7% | 11.8% | 11.5% | 5.5% | +0.0001 points [−0.0002, +0.0005] |
| Digit copy | −3.6% | 1.7% | 3.5% | −0.5% | +0.0015 points [−0.0003, +0.0034] |
| Last-digit sum | 0.3% | 7.8% | 9.5% | 3.2% | +0.0002 points [−0.0005, +0.0010] |

The first four numeric columns report reduction in parameter error relative to the shared path. A negative value means remembering the selected differences moved the center farther from the full-branch reference. On gate the rotation reduced recovery by 23.7 percentage points [21.4, 25.8]. Changing only the storage basis leaves the policies in the two endpoint controls unchanged. On gate, the absolute Euclidean gap between those endpoint controls was 0.00970, and fully separate histories added 0.117 return points [0.054, 0.177] versus fixed equal-weight SGD. Native-coordinate magnitude selection performed about as well as the more expensive curvature calculation on both learned controllers. Across the four tasks the nominal 1% influence method gave no resolved original-return improvement. The intervals are pointwise, and precision varies by task.

In the full actor–critic budget comparison, validation-selected ordinary branches scored 5.65 points below validation-selected serial HER on gated navigation [−6.45, −4.81] and 0.72 below on arm [−1.17, −0.29]. On gate, ordinary serial replay itself was 4.98 points below serial HER [−5.84, −4.17]. Restricting the ordinary fork to the ten gate parents meeting the stall rule left a 5.79-point gap to serial HER [−6.69, −4.92]. These comparisons support an advantage for goal relabeling under this training budget. They do not estimate a converged online policy value.

![Recovery and original-task performance at 128 steps, with paired seed-bootstrap intervals](disagreement.png)

## Method and local guarantee

Let two replay objectives have ascent gradients g₁ and g₂. Two full SGD branches have center m and signed half-difference d. Their next center step is η[g₁(m+d)+g₂(m−d)]/2. The experiment retains d on a fixed set S, updates the center with these two gradients, and updates the retained components with half their difference times η. The center is deployed. With no retained components this is weighted SGD. Retaining every component exactly reproduces the average of two full branch endpoints in exact arithmetic. Both use two gradient evaluations per step.

Starting at the same policy, the first half-difference is η(g₁−g₂)/2. Write ΔH for the difference between the two objective Hessians on the next batch. Taylor expansion gives the following second-step endpoint error from omitting components outside S, up to sign depending on which endpoint is subtracted.

    full center − sparse center = η² ΔH (I−P_S)(g₁−g₂)/4 + O(η³).

Lipschitz Hessians on the step segments and bounded first gradients suffice for the remainder. For quadratic objectives the formula is exact. By the triangle inequality, summing |(g₁−g₂)ⱼ| ‖ΔH eⱼ‖ over omitted coordinates bounds the leading norm error after multiplication by η²/4. Keeping the largest scores minimizes that upper bound at a fixed storage budget. Cross-coordinate cancellation can make the bound loose. The guarantee concerns the local endpoint, and does not imply higher task return or an accurate 128-step approximation. The neural experiments use piecewise-smooth networks or clipped objectives, for which a step can cross a nonsmooth boundary.

We estimate squared Hessian-column norms with eight Rademacher Hessian-vector products on a separate replay calibration minibatch, then fix the coordinate set. Comparisons keep the largest absolute gradient differences, a random set, none, or every coordinate. HVPs add calibration cost. The sparse representation reduces persistent per-branch offsets. This research implementation materializes dense temporary gradients and has no demonstrated wall-clock or peak-memory advantage.

### A stationary example where weighted updates miss the higher-return endpoint

Use coordinates (z,y), training objectives ±F with F=cᵀz+(uᵀz)y and uᵀc=1, and start at zero. Two gradient steps of size η on each objective, followed by averaging, produce (0,η²). Any single learner allowed to change its convex mixture between the two steps ends at (η(a+b)c,η²ab) for a,b in [−1,1]. Achieving z=0 forces b=−a and hence y≤0.

For a smooth stationary original objective take J(z,y)=y³−‖z‖²/‖c‖². The full merge gains η⁶. Every such weighted two-step trajectory gives J≤0 for 0<η≤1. If ab≤0 this follows immediately. If ab>0, (a+b)²≥4ab and (ab)³≤ab. This is an existence result at a degenerate stationary point with nonzero Hessian, within the two-step update class above.

In the localized 128-parameter construction, 126 distracting coordinates receive four times the initial gradient disagreement of the useful coordinate. Their differences have zero downstream influence. Keeping the one coordinate identified by the score recovers the entire branch effect. Keeping the largest initial disagreement recovers zero. With the effect spread evenly over 127 coordinates, keeping one recovers at most 1/127. The exact guarantee illustrates the dependence on how the disagreement is distributed across coordinates. The CUDA implementation checks both cases in double precision.

## Experiments

The primary readouts are relative parameter error and original-task performance. A 60% recovery means that the sparse policy closes 60% of the Euclidean distance between weighted SGD and the full-branch center. It says nothing by itself about reward. The behavioral readout uses action RMSE on control probe states and correct-token probability RMSE on held-out language prompts. Intervals in summary.json are paired, pointwise 95% percentile bootstraps over 16 training seeds per task. The language intervals condition on the fixed prompt split. No multiple-testing correction was applied.

**Control.** The arm and gated-navigation environments, replay collector and TD3+BC learners come directly from *Walking With Others*. Each seed draws 384 noisy trajectories and trains one parent for 1,024 ordinary-replay critic updates. The sparse-path experiment freezes the learned critic and uses full-actor SGD with step size 0.01 for 128 updates. Both streams draw the same minibatch. The first uses original goals and the second relabels 80% with an achieved future goal. Actors are evaluated on 1,024 paired fresh original-goal episodes. Return points are 100 times expected discounted first-hit reward.

**Language.** The frozen SmolLM2-135M backbone has a 320-parameter output adapter and ten possible next tokens. A supervised 120-step warmup uses 640 training prompts. The original policy-gradient surrogate uses eight sampled digits per prompt, binary correctness, and standardized within-prompt advantages. In the second surrogate, naturally tied groups receive standardized partial credit for matching parity and residue modulo five. This is a specified weak verifier. Both streams use identical frozen-parent behavior samples and the same clipped importance ratios. A step uses 32 prompts and an SGD rate of 0.02. Held-out expected correctness is measured exactly over the ten digits on 512 disjoint prompts. The language experiment tests a mechanism related to the original paper. It does not reproduce its fitted scorer or free-form generation benchmarks.

**Coordinate test.** The same data and center updates are used after changing coordinates only for storing sparse differences. A seeded sign flip, permutation and orthogonal 32-coordinate Hadamard blocks mix the original coordinates. The final shorter block receives the signed permutation only. Every run checks that the full and shared original-task results agree across bases within numerical tolerance during analysis. The basis is one structured rotation per seed, rather than a survey of every possible parameterization.

**Parallel replay control.** In a separate full actor–critic continuation from the same parent, a serial run gets four successive blocks of 128 critic updates and a forked run gets four 128-update branches. Each branch's replay and optimizer-noise stream matches the corresponding serial block. All start with the appropriate inherited Adam states. Both methods choose among four candidates with the same 128 validation episodes. A further 1,024 fresh episodes determine the reported return. This matches total update and validation counts. The serial policy can build on earlier blocks. Secondary results include retaining the mean actor, imitating the best of three branches for one block, and forking only when discounted return gained at most two points between warmup updates 512 and 1,024. The imitation control uses cheaper supervised updates. The weighted-path control separately tests five constant weights at depths 1, 16 and 128. Searching five shared training paths costs more than interpolating two pre-trained endpoints.

## Reproduction

To reproduce from scratch, copy the Python sources into a fresh directory and run the commands there. To inspect the archived results alone, run only analyze.py alongside the supplied results directory. The shard writers append one complete JSON record per training seed. All training and mechanistic experiments require CUDA. The runs used four Hamachi RTX 2080 Ti cards, PyTorch 2.11.0+cu130, Transformers 4.57.3, and frozen SmolLM2 revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2. Analysis requires NumPy and Matplotlib 3.8 or newer. These commands reproduce the shard layout used by analyze.py.

```sh
mkdir -p results
python3 two_step.py > two_step.json
for task in gate arm; do
  for start in 0 8; do
    python3 branch_control.py --task "$task" --start "$start" --out "results/$task-$start.jsonl"
    python3 weight_paths.py --task "$task" --start "$start" --out "results/weight-$task-$start.jsonl"
    python3 sparse_path.py --task "$task" --start "$start" --out "results/sparse-$task-$start.jsonl"
    python3 sparse_path.py --rotated --task "$task" --start "$start" --out "results/basis-$task-$start.jsonl"
  done
done
for task in copy sum; do
  python3 sparse_lm.py --task "$task" --out "results/sparse-$task.jsonl"
  python3 sparse_lm.py --rotated --task "$task" --out "results/basis-$task.jsonl"
done
python3 analyze.py
```

## Closest prior work

ForkMerge periodically branches auxiliary-task training and uses validation to choose how to merge trained weights. Recon creates task-specific layers where it measures persistent gradient conflict. GraSP uses curvature to preserve gradient flow under pruning. Research on federated averaging studies how local updates accumulate drift before they are averaged. Lookaround averages multiple training trajectories. These cover much of the surrounding design. The narrower contribution tested here is the omission bound for a branch coordinate, using it to decide which replay histories to retain temporarily, and evaluating whether reproducing the endpoint buys original-task performance. [ForkMerge](https://proceedings.neurips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html) · [Recon](https://arxiv.org/abs/2302.11289) · [GraSP](https://openreview.net/forum?id=SkgsACVKPH) · [Wang et al. on average drift](https://arxiv.org/abs/2206.04723) · [Lookaround](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5b4b967d4222d87fa5b28b6ec7144058-Abstract-Conference.html)

The matched-compute comparison also draws on population-based training and divide-and-conquer RL. Curriculum-guided HER changes the distribution of achieved goals. USHER addresses selection bias in stochastic goal relabeling. These mechanisms give reasons to measure the effect of labeling separately from the effect of allocating more runs. [Population Based Training](https://arxiv.org/abs/1711.09846) · [Divide-and-Conquer RL](https://arxiv.org/abs/1711.09874) · [Curriculum-guided HER](https://proceedings.neurips.cc/paper/2019/hash/83715fd4755b33f9c3958e1a9ee221e1-Abstract.html) · [USHER](https://proceedings.mlr.press/v205/schramm23a.html)
