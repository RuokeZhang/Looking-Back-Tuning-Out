# Random-landmark exploration during training

We assigned a fraction of training episodes to a scripted navigator. At reset it samples a landmark uniformly and independently of the task goal and speaker message. Each step it moves along the largest component of the relative displacement corrected for velocity. The environment, speaker, CHR targets and auxiliary losses (0.1 each) are unchanged. Evaluation uses the learned listener for every action.

For three landmarks we screened probabilities 0, 0.15, 0.30 and 0.60 on eight development seeds. We froze the best nonzero rate before comparing it against zero on 32 new paired seeds. The eight-landmark transfer uses the same selected rate without retuning and 32 additional paired seeds. Each arm trains for 10M steps per seed.

Prepare the auxiliary trainer with the parent directory's instructions, then apply `guided.patch` to it. Copy the patched trainer to both `her_slk.py` and `guided_trainer.py` beside these drivers. Run `python3 search.py --output-dir results` followed by `python3 transfer.py --k 8 --output-dir transfer`. Both drivers require CUDA. The transfer driver reads the selected probability from the three-landmark summary.

To isolate the roles of CHR and goal supervision at the selected exploration rate, run `python3 controls.py --output-dir controls` beside the same trainer. On the three-goal confirmation seeds this tests canonical, original-only and standard listener replay with both auxiliary weights set to zero. The speaker uses the same update in all conditions.
