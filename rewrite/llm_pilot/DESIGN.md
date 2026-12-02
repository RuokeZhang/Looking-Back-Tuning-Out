# Pilot design: does the communication trap appear when a student learns from a teacher's hints?

**Question.** The paper (`../paper/main.tex`) shows that when a goal-blind listener learns by hindsight relabeling,
relabeled samples keep the message the speaker sent for the *original* goal. The listener's replay then pairs messages
with whatever it happened to reach, so ignoring messages becomes self-confirming. TCHR fixes this by asking the speaker
again for the relabeled goal. Does the same happen in language-model-style training, where a teacher writes a hint and
a student learns from its own sampled answers?

## Mapping

| Paper (speaker–listener) | Pilot (teacher–student) |
|---|---|
| goal $g$ (which landmark) | which of $K$ operations the problem asks for; reference answer $y^*=\mathrm{op}_g(x,y)$ |
| speaker sees $g$, sends word $m\sim\pi_s(\cdot\mid g)$ | teacher sees $g$ (equivalently the reference answer) and writes a hint $h\sim T(\cdot\mid g)$ |
| listener sees observation + message, not $g$ | student sees the problem $(x,y)$ + hint, not $g$, and answers one number $a$ |
| sparse reward: reach the goal | $r=[a=y^*]$ |
| on-target relabeling: $z$ = first task goal reached | $z$ = an operation $j$ with $\mathrm{op}_j(x,y)=a$ (random one if several); no relabel if $a$ matches no operation |
| standard relabeling: keep stored message | relabeled sample $(x,y,h_{\text{orig}},a)$ with $r=1$; $h_{\text{orig}}$ was written for $g$, not $z$ |
| TCHR: draw a new message for $z$ | relabeled sample $(x,y,h'\sim T(\cdot\mid z),a)$ with $r=1$ |

**The relabeled goal, precisely.** A goal is an *operation index*, not a free-form answer: the student's answer $a$
achieves goal $j$ iff $a=\mathrm{op}_j(x,y)$. This mirrors the paper's on-target relabeling, where an episode is relabeled
only with a task goal (a landmark) and not with an arbitrary achieved state, and it guarantees that the teacher can write
a hint for every relabeled goal. Relabeling "to the student's answer" with a free-form target would have no hint to
regenerate (the teacher's hint language only names operations), so it is not an analogue of TCHR.

## Task and learner (cheapest controllable version)

* Problems $(x,y)\in\mathbb Z_{23}^2$, $K=4$ operations $\{x,\ y,\ x+y,\ xy\} \bmod 23$. Two are easy (copy), two must be
  learned. The easy ones play the role of the paper's nearby landmarks: a student that ignores hints settles on them.
* Hint: two tokens, a codeword for $g$ (with probability $q$; otherwise a uniform codeword) and a filler token, in random
  order. Codewords are arbitrary tokens with a per-seed random goal→codeword map, so the hint has no prior meaning and
  the student must ground it. Without the hint the best achievable accuracy is $1/K$.
* Student: 2-layer causal transformer ($d=128$) trained from scratch, reading `x y | h1 h2 =` and predicting the answer.
* Training: iterated filtered self-training (sparse-reward supervised learning on the student's own samples, as in
  STaR/RAFT and hindsight instruction relabeling). Each iteration samples 512 problems, the student answers at
  temperature $\tau$, transitions go to a 20k FIFO replay buffer, then 2 gradient steps on minibatches of 512 with loss
  $-\frac1N\sum_i r_i\log\pi(a_i\mid x_i,y_i,h_i)$. Each minibatch sample is relabeled with probability $\rho$ if it
  achieved some goal. Rules: **none** ($\rho=0$), **standard**, **TCHR**. Only the rule changes within a comparison.

Why from scratch and not a pretrained LLM: a pretrained model already understands natural-language hints, which would
test *destroying* an existing protocol (the paper finds this slow: message use 0.148→0.097 over $10^7$ steps), not
*forming* one. Arbitrary codewords make the student start where the paper's listener starts. The shared GPU (24 GB used by
another job) also rules out a sizeable LoRA sweep for a pilot.

## Metrics (evaluated on 8192 fresh problems, greedy decoding unless noted)

* **Accuracy** with the true teacher hint.
* **Hint use** = accuracy with the true hint − accuracy with a hint the teacher wrote for another problem's goal
  (the paper's message use). Also reported under the sampling policy (probability mass on $y^*$).
* **Counterfactual hint following**: the teacher writes its hint for $j\neq g$. *Follow* = fraction answering
  $\mathrm{op}_j(x,y)$, *stay* = fraction answering $\mathrm{op}_g(x,y)$ (problems where the two coincide are excluded).
  A student that ignores hints follows and stays at the same rate.
* **Replay information** $\mathrm{I}(K;M)$: plug-in mutual information between the reward goal and the codeword over the
  positively weighted training samples, and $\mathrm{I}(G;M)$ for the teacher's channel.
* Hint-blind default: which operation the greedy answer matches under shuffled hints.

## Predictions

From the paper's Proposition 1 with equal "distances" (all operations are one answer away), argmax-level lock-in under
standard relabeling with a perfect teacher needs $\rho\ge 1/2$; TCHR never locks in with $q=1$. For a probability-matching
(cross-entropy) learner the argument is weaker: if the student ignores hints and answers $\mathrm{op}_k$ with
probability $p_k$, the training targets after hint $m_j$ are $\mathrm{op}_j$ with weight $p_j$ and $\mathrm{op}_k$ with weight
$\rho p_k$, so the odds of following grow by $1/\rho$ per generation of self-training: a slowdown rather than a strict
trap, unless sampling sharpens (temperature $<1$) or the student never learns to compute the named operation.
The pilot therefore tests (i) standard vs TCHR vs none at $\rho=0.8$, (ii) $\rho\in\{0.2,0.4,0.6,0.8\}$,
(iii) an unreliable teacher $q=0.75$, (iv) temperature $\tau\in\{0.5,1,2\}$; 8 seeds each, 3000 iterations (1.5M sampled
answers). Outcome counted as support if standard hint use stays near zero while TCHR and none reach clearly positive hint
use, across seeds.

## Pretrained-LM extension (added after the synthetic runs)

`lm_pilot.py` repeats the comparison with SmolLM2-360M-Instruct + LoRA (rank 16) generating free-text answers to
"x = 7, y = 12. <hint> Answer:" with $x,y\in\{2..12\}$ and the same four operations on plain integers. There are two hint
types: arbitrary codewords (a protocol must form) and natural-language instructions such as "multiply the two numbers"
(already grounded by pretraining). Same relabeling rules, ρ=0.8, τ=1, 400 iterations of 128 sampled answers, 3 seeds,
and evaluation on 512 problems with greedy decoding.
