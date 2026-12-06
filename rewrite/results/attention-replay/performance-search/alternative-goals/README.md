# Replaying a reached landmark against alternative goals

On a fraction of eligible CHR relabels, draw a goal uniformly from the landmarks other than the one reached. Recompute both the canonical message and the reward for that goal. A transition may still earn reward if it satisfies the alternative goal's radius. Each optimizer step uses the usual batch size and number of TD targets. Both arms include the same original-goal auxiliary supervision and use the ordinary exploration policy.

Eight development seeds compare replacement probabilities 0, 0.1, 0.3 and 0.5. The best nonzero rate and zero are compared on 32 new paired seeds. Prepare the auxiliary trainer from the parent directory, apply `alternate.patch` to it, and run `python3 search.py --output-dir alternatives` beside the patched trainer.

On the 32 fresh seeds, replacing the reached goal on 10% of eligible relabels reduced success from 86.5% to 74.3% (paired difference −12.2 percentage points, 95% interval −16.7 to −7.8). This result applies to this replacement rule and training budget. It does not evaluate adding extra TD targets while preserving every positive sample.
