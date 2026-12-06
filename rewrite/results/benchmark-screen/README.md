# Benchmark screening

Run `mini-env/bin/python3 -u baby_screen.py` with MiniGrid 3.0.0 or submit `sbatch baby_screen.sh` on Tillicum. The 64 paired BabyAI-GoTo-v0 layouts use a 96-action cap. A scripted BabyAIBot follows the real mission, the first sorted object description regardless of mission, or the first non-target description. The original simulator scores the same actions until either mission terminates or the cap is reached. The blind control uses privileged object inventory. The wrong control deliberately excludes the true goal.

Original mission successes were 50, 9 and 8 respectively. In 45 wrong-instruction episodes the alternate verifier succeeded while the original failed. This tests instruction dependence and potential hindsight examples. It does not measure learned policy performance, HER or full-episode replay validity.
