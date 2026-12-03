# Canonical replay for dialogue and language hints

Open question 3 asks whether a listener learns more from replay when its goal-dependent messages are regenerated without exploration noise. Both experiments extend commit `329819d` of the paper repository. Each compares three replay rules.

| Rule | Samples whose messages are regenerated | Generation policy |
|---|---|---|
| TCHR | Relabeled samples | Sample from the current policy |
| CHR, relabeled only (`canon_rel`) | Relabeled samples | Greedy |
| CHR, all samples (`canon`) | All replay samples | Greedy |

The first comparison isolates message noise on relabeled samples. Comparing the two CHR rules measures the additional effect of regenerating messages for the original goals.

## Three-turn dialogue

The experiment uses the paper's `ask_K3_R3` configuration. A learned speaker and a responsive listener exchange three turns about one of three goals. The listener asks its next question using the preceding answers. Its attention-based movement policy sees the full dialogue. Each method trains for 10 million environment steps per seed with relabeling probability 0.8. The three arms share 32 initialization keys from root seed 0.

CHR regenerates each turn from the replay reward goal and the history rebuilt so far. The primary outcome is final task success. The secondary outcome is the drop in success when dialogues are shuffled. Intervals for differences resample the 32 paired training seeds 20,000 times.

Run the following from `rewrite/jaxmarl_her` with the dialogue implementation supplied for this experiment. Set `output_dir` to an absolute output directory and `study_dir` to the directory containing this README.

```sh
for method in canon canon_rel tchr_full; do
  python3 her_dialogue.py --seed 0 --seeds 32 --k 3 --rounds 3 --lwords ask --lview all --listener attn --ratio 0.8 --timesteps 10000000 --methods "$method" --out "$output_dir/dialogue-$method.json"
done
python3 "$study_dir/summarize.py" dialogue "$output_dir"
```

The deterministic-oracle check passed. With a noiseless speaker and a deterministic question policy, sampled and greedy regeneration on relabeled samples gave identical output at every recorded evaluation.

```sh
python3 her_dialogue.py --seed 0 --k 3 --rounds 3 --oracle 1 --lwords ask --seeds 1 --timesteps 30000 --methods tchr_full,canon_rel --out /tmp/chr-dialogue-oracle.json
python3 -c 'import json; m=json.load(open("/tmp/chr-dialogue-oracle.json"))["methods"]; assert m["tchr_full"] == m["canon_rel"]'
```

## Arithmetic hints

SmolLM2-360M-Instruct is fine-tuned with LoRA to answer arithmetic questions from a programmatic teacher. Each of four natural-language hints specifies an operation. With probability 0.75 the teacher supplies the intended hint. Otherwise it samples uniformly from the four hints, yielding 81.25% expected correctness. Greedy regeneration selects the hint for the replay reward goal. Test hints retain the original noise. All arms and checkpoints use the same evaluation problems and hint noise.

This single-seed screen runs for 100 iterations with 64 collected answers and two updates of batch size 32 per iteration. Every 25 iterations it evaluates 128 problems. The outcomes are answer accuracy, the accuracy drop after shuffling hints, and the fraction of responses that follow a counterfactual hint. Replication across training seeds would be needed to estimate training variability.

The model revision is `a10cc1512eabd3dde888204e902eca88bddb4951`. The weight file was verified against its published SHA-256 digest. The runner uses PyTorch 2.6, Transformers 4.48.3, PEFT 0.14.0 and Accelerate 1.3.0. Use the study implementation of `rewrite/llm_pilot/lm_pilot.py`. Run the commands below from the directory containing that script.

```sh
for rule in tchr canon_rel canon; do
  python3 lm_pilot.py --model "$model_dir" --hints natural --rule "$rule" --seed 0 --rho 0.8 --q 0.75 --tau 1 --iters 100 --collect 64 --updates 2 --batch 32 --eval_n 128 --eval_every 25 --out "$output_dir/natural-q075-$rule-s0.json"
done
python3 "$study_dir/summarize.py" hints "$output_dir"
```
