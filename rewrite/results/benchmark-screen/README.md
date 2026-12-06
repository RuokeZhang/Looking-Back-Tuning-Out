# Benchmark screening

Run `mini-env/bin/python3 -u baby_screen.py` with MiniGrid 3.0.0 or submit `sbatch baby_screen.sh` on Tillicum. The 64 paired BabyAI-GoTo-v0 layouts use a 96-action cap. A scripted BabyAIBot follows the real mission, the first sorted object description regardless of mission, or the first non-target description. The original simulator scores the same actions until either mission terminates or the cap is reached. The blind control uses privileged object inventory. The wrong control deliberately excludes the true goal.

Original mission successes were 50, 9 and 8 respectively. In 45 wrong-instruction episodes the alternate verifier succeeded while the original failed. This tests instruction dependence and potential hindsight examples. It does not measure learned policy performance, HER or full-episode replay validity.

## PARTNR-Dialog integration probe

Run `sbatch dialog_local.sh` from the prepared Tillicum PARTNR directory. This site-specific script requires the existing simulator and data, the staged Python dependency archive, LLawCo 0f08a41 and the upstream PARTNR environment package from ddfff19. The isolated import skips unrelated baseline trainer registration and loads only the RoCo speech parser to avoid a circular planner import. The probe pairs two no-op Habitat steps with manually encoded TalkSkill packets. It does not run an LLM, native dialogue transport, navigation, or a task-solving policy. Both decentralized planners receive the same task instruction in the inspected runner.

The MIG runs failed at EGL initialization even with rendering disabled in configuration. Use `sbatch dialog_full.sh` on a full H200. Job 571984 passed the two-way adapter check on one episode in 59 seconds including setup.
