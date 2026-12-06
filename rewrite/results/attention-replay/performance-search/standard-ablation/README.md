# Original-goal supervision with standard hindsight replay

This repeats the parent study's three confirmation arms and seeds with standard HER. Its TD samples retain their logged message even when the reward goal changes. The auxiliary targets use the original observation and message. The only experimental change from the parent confirmation is the TD replay rule.

Prepare the auxiliary trainer from the parent directory and place a copy named `aux_base.py` beside the driver. Run `python3 ablation.py --output-dir results`. Within-arm contrasts and paired seed-bootstrap intervals are in the summary. The two replay rules also share seed IDs and evaluation layouts, allowing paired cross-rule comparisons.
