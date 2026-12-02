# Status at usage cutoff (reviewer round 2)

Done, results in results/ (her_slk.py; 32 seeds unless noted):
- Staleness baselines (K=3 sparse): none .253, A&D regen .191, standard .330, standard+A&D .330, TCHR .508.
  I(K;M) at end: 1.34 / 1.34 / 0.17 / 0.16 / 1.29 bits. Staleness correction does not explain TCHR.
- Dense K=3: none -17.27, standard -38.17, TCHR -19.81, A&D -19.26, std+A&D -39.49. I(Z;M): .92/.06/.83/.75/.04.
- Scaling sparse: K=5 TCHR .126 (msg use .095) vs standard .045, none .007; K=8 and K=12 all methods fail at 1e7.
  Dense K=5: none -19.3, std -47.4, TCHR -22.2. Dense K=8: none -28.2, std -52.7, TCHR -38.1.
- Fine rho sweep (16 seeds): standard msg use .139 .082 .041 .012 .003 .005 .002 -.001 -.001 for rho=.1..9
  (no sharp threshold; gone by rho~.4); TCHR msg use .19-.35 throughout, best success .536 at rho=.6.
- Phase diagram (fixed speaker q x rho, 16 seeds): q<=.5 nobody communicates; q=.75 TCHR keeps msg use
  (.09/.09/.075 at rho .2/.4/.6) where standard loses it, both fail at rho=.8; q=1 TCHR msg use .27/.34/.40,
  success up to .605, standard collapses from rho=.4. TCHR enlarges the communicating region, does not remove it.

Still running when cut off (will land in results/ on their own):
- trap/phase_q1.0_r0.8, trap/switch_* (destroy vs prevent, 2e7 steps), K3_sparse_mech.json (I(Z;M) curves,
  per-seed dictionaries), K8_sparse_long.json (3e7 steps).
Then: python make_trap_figures.py ../paper/figures

Paper: Props 2/3 revised (channel consistency, stated assumptions), title changed, length ~9 pp.
Not yet done: rewrite Sec. 3 around the trap results above, add the new figures/tables, move material to the
appendix to stay at 9 pages, final AI-writing pass (triads, negative parallelisms, colons), commit + bundle.

## Results that landed after the cutoff (32 seeds, 2e7 steps, switch at 1e7)
- none -> none: success .221, msg use .148, I(K;M) 1.34
- none -> standard HER: success .236, msg use .097, I(K;M) .85  (an existing protocol erodes, slowly and partly)
- none -> TCHR: success .235, msg use .128, I(K;M) 1.30        (protocol preserved)
- standard HER -> TCHR: success .351, msg use .127, I(K;M) 1.08 (communication recovers from ~0)
- Phase cell q=1, rho=.8: standard .343 (msg use .005), TCHR .641 (msg use .429)
Still pending: K3_sparse_mech.json (I(Z;M) curves, per-seed dictionaries), K8_sparse_long.json.
