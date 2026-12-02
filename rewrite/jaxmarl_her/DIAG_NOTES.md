# K-scaling diagnostics and intervention tests (Dec 2026)

Runner: `her_slk.py` (new flags `--listener attn`, `--batch`, `--ne`; final eval adds intervention tests).
Scripts: `run_diag.sh`, `run_diag2.sh`, `run_diag3.sh`. Results: `results/diag/*.json`. 16 seeds unless noted, rho=0.8,
sparse reward, 1e7 steps. Cells: success (message use).

## 1. The K>=5 failure is the listener's network, not communication
Perfect fixed speaker (q=1), default MLP listener (`oracle_K*.json`):
| K | none | standard | TCHR | 1/K |
|---|---|---|---|---|
| 3 | .230 (.152) | .343 (.005) | .641 (.429) | .333 |
| 5 | .008 | .030 | .176 (.138) | .200 |
| 8 | .005 | .011 | .010 | .125 |
| 12 | .005 | .009 | .006 | .083 |
With a perfect 3-bit channel, every method fails at K>=8; standard HER cannot even learn the 1/K message-blind policy.

16x samples (`--ne 5 --batch 128`, `pace_K*`): K=5 recovers (standard .192 ~ 1/5, trapped at I(K;M)=.39 bits;
TCHR .356, msg use .212). K=8: TCHR .038 (perfect speaker: .083, one seed reaches .56). K=12: all fail.

## 2. Attention listener (message-derived query over landmarks): the trap and TCHR's advantage scale
Perfect speaker (`attn_oracle_K*`, `swap_attn_oracle_K*`):
| K | none | standard | TCHR | standard I(K;M) |
|---|---|---|---|---|
| 3 | .903 (.576) | .322 (-.017) | .914 (.593) | 0.10 / 1.58 bits |
| 8 | .527 (.452) / .475 | .129 (.000) / .131 | .765 (.646) / .734 | 0.16 / 3.00 |
| 12 | .245 (.218) / .195 | .087 (.000) / .085 | .805 (.718) / .787 | 0.22 / 3.58 |
Learned speaker (`attn_K*`, `swap_attn_K*`, two seed sets):
| K | none | standard | TCHR |
|---|---|---|---|
| 3 | .820 / .834 | .355 / .335 | .871 / .802 |
| 8 | .401 / .388 | .126 / .129 | .393 / .378 |
| 12 | .239 / .243 | .087 / .086 | .349 / .246 |
Standard HER is trapped at exactly 1/K for every K. With a perfect speaker TCHR's lead over no relabeling grows with K.
With the learned speaker (2.4-2.7 bits of log2 K) TCHR matches no relabeling in final success at K=8/12 and wins on
AUC (K=8 .278 vs .104; K=12 .170 vs .065): the speaker becomes the limit.

## 3. Intervention tests: referential communication, not a handshake
cf = speaker's message for j != g for the whole episode; swap = true message, then j's message from t=T/2.
Reported: fraction ending at j (follow) / at g (stay).
| config | method | cf follow / stay | swap follow / stay |
|---|---|---|---|
| MLP K=3 (paper main, 32 seeds) | none | .256 / .006 | .132 / .016 |
| | standard | .328 / .328 | .321 / .326 |
| | TCHR | .509 / .048 | .364 / .077 |
| attn K=3 learned | TCHR | .800 / .084 | .569 / .091 |
| attn K=12 perfect | TCHR | .792 / .016 | .576 / .036 |
| attn K=12 perfect | standard | .086 / .089 | .085 / .088 |
Communicating listeners go where the message says, at about their true-message success, and change course mid-episode.
Trapped listeners give follow = stay = 1/K: they ignore the message.
