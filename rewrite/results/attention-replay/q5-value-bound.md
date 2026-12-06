# M5. How much does a noisy word change a goal-value estimate?

## Quantity being compared

Fix a decision context \(x\), an action \(a\), and a word \(m\) present in both training distributions. Let \(g\) be the **reward goal** of the replay record. Compare two encodings of the *same* population of goal-labelled records. The noisy encoder samples a word; the canonical encoder emits the most probable word for each goal. For now assume each goal has a distinct canonical word and let \(g_m\) denote the goal named by \(m\).

Let \(Y\) be a square-integrable return or a frozen-target TD label. Assume its within-goal conditional mean, evaluated at the same \(x,a,m\), is \(v_g\) under either encoding wherever defined. For example, freeze the critic, transitions and goal-conditioned reward in a batch and compare independent message draws at the same goal; the bootstrap must evaluate the same continuation at the same word. The assumption can fail if goal selection depends on future states and the two rules select different physical records within a goal, or if the target networks or continuation policies change. Below we give the extra term for that case.

Write \(b_g=P_\mathrm{noisy}(G=g\mid x,a,M=m)\). The posterior matters: even a reliable speaker can produce an ambiguous word for a rarely encountered goal. All definitions and claims below are population statements on common support.

## Proposition 1. A sharp bound for a frozen target

The population squared-loss fits at this input obey
\[
 f_\mathrm{noisy}=\sum_g b_g v_g,\qquad f_\mathrm{canon}=v_{g_m}.
\]
Consequently, with \(\epsilon_m=1-b_{g_m}\) and \(D_m=\max_{g\ne g_m}|v_g-v_{g_m}|\),
\[
 f_\mathrm{noisy}-f_\mathrm{canon}
 =\sum_{g\ne g_m} b_g(v_g-v_{g_m}),\qquad
 |f_\mathrm{noisy}-f_\mathrm{canon}|\le \epsilon_m D_m .
\]
The coefficient one is sharp. It is attained when all competing goals with positive posterior have value \(v_{g_m}+D_m\). The signed difference can also be zero because competing goals may have the same value or may cancel.

**Proof.** Conditional expectation minimizes squared loss. Condition first on the word, then on the goal. Under the canonical encoder the goal given its word is deterministic. Subtract the two conditional means and use the triangle inequality. For learned approximations, add their respective absolute fitting errors at the input to the bound.

There are two natural error criteria. Relative to the pure goal target, the population noisy fit can deviate by \(\epsilon_m D_m\). If the target population at test time is instead the same noisy distribution used for the noisy fit, the **excess conditional squared loss** of directly using the canonical fit is exactly \((f_\mathrm{canon}-f_\mathrm{noisy})^2\), at most \(\epsilon_m^2D_m^2\). Expand the squared residual around the conditional mean; its cross term has zero expectation. This explains why sharper goal estimates alone give no guarantee of higher noisy-test success.

**If canonical words collide or targets drift.** Let \(b^n,b^c\) denote the two goal posteriors. If a common target-value vector \(v\) exists, the general bound is \(\mathrm{TV}(b^n,b^c)(\max v-\min v)\), where TV is half the sum of the absolute probability differences. To see it, the positive and negative parts of \(b^n-b^c\) each have mass TV. If each encoding instead has its own value vector \(v^e\), take any common reference vector \(v\) and add \(\sum_{e\in\{n,c\}}\sum_g b^e_g |v^e_g-v_g|\). This follows by adding and subtracting the two expectations of the reference vector. Only observed within-encoding conditionals enter the residual. Distinct canonical words remove mixing on the canonical side; concentrating replay changes the posterior on the noisy side.

## The fixed speaker used in question 4

With \(L\) goals the channel is \(C(m\mid g)=q\,\mathbf 1_{m=g}+(1-q)/L\). For a pre-message goal prior \(p_g\) at the query, assuming this likelihood still applies within that stratum, Bayes' rule gives
\[
 b_m=\frac{[q+(1-q)/L]p_m}{q p_m+(1-q)/L}.
\]
With a uniform prior, \(b_g=q\,\mathbf 1_{g=m}+(1-q)/L\). Hence \(f_\mathrm{noisy}=qv_m+(1-q)\bar v\), where \(\bar v=L^{-1}\sum_g v_g\). At \(q=0.75,\ L=3\) the posterior is \(5/6,1/12,1/12\), up to permutation. The absolute gap is at most \(D_m/6\). If \(p_m=0.05\), the same channel gives \(b_m=10/29\), so the factor becomes \(19/29\). The uniform-prior coefficient should not be plugged into a hindsight replay buffer without checking its conditional goal frequencies. A listener's selected action or trajectory can also convey information about the message.

On a terminal sparse-reward query with \(v=(1,0,0)\), hearing word 1 yields a noisy value of \(5/6\) and a canonical value of 1, attaining the bound. This is a **value** difference. The same action can still be optimal for both word encodings. Conversely, add an action worth 0.9 for all goals. A canonical greedy listener prefers the first action; on hearing the noisy word at deployment the goal-blind Bayes decision prefers the safe action, gaining \(0.9-5/6=1/15\). Estimating pure goal values and making decisions with the deployment posterior are separate operations. A controller could combine estimated goal values using its test-time posterior before choosing an action.

## Extension to discounted policy evaluation

For a stationary Markov representation \(z\) including the word and any necessary history, fix one continuation policy \(\pi\). Let the two induced evaluation operators satisfy \(T_e^\pi Q=r_e+\gamma P_e^\pi Q\), \(0\le\gamma<1\), on common support with bounded rewards. \(P_e^\pi\) is the next state–action kernel including the policy. Define \(Q_c=T_c^\pi Q_c\) and the one-step residual \(\delta=(T_n^\pi-T_c^\pi)Q_c\). Then
\[
 Q_n-Q_c=\sum_{t\ge0}\gamma^t(P_n^\pi)^t\delta,\qquad
 \|Q_n-Q_c\|_\infty\le \frac{\|\delta\|_\infty}{1-\gamma}.
\]
**Proof.** Subtract the fixed-point equations and iterate the resulting recursion. The Markov kernel has sup norm at most one, so the remainder vanishes. If the one-step label at \(Q_c\) meets Proposition 1's within-goal condition, its mixture bound applies to \(\delta\) at each query. More generally
\[
 |\delta(z,a)|\le |r_n(z,a)-r_c(z,a)|
 +\gamma\,\mathrm{TV}\!\left(P_n^\pi(\cdot\mid z,a),P_c^\pi(\cdot\mid z,a)\right)\operatorname{span}(Q_c).
\]
Time can be included in the state for the 25-step task; the geometric sum then stops at the remaining horizon. This extension compares fixed-policy population operators. Finite replay coverage, fitted-network error, different learned policies and on-target selection all affect the training experiment.

## What can be checked against the logs

The replay goal-by-word count matrices give the observed posterior contamination pooled over states and actions. Its frequency-weighted average is the off-diagonal mass divided by all counts for the identity-code speaker. Canonicalising every sampled record forces that diagnostic to zero even if the deployed speaker remains noisy. To estimate the value gap itself, hold a critic and physical sample bank fixed, stratify by the decision context and action, and evaluate per-goal targets on the same physical queries. Training return and the pooled diagonal alone cannot identify \(D_m\).

The posterior-weighted evaluation of a fixed conditional plan is standard in partially observable control. The derivation here specializes this idea to paired noisy and modal replay and makes the conditional-target assumption explicit. [Kaelbling, Littman and Cassandra (1998)](https://www.cassandra.org/arc/papers/aij98.pdf)
