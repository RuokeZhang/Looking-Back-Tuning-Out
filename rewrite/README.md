# Rewrite: Looking Back, Tuning Out: How Hindsight Relabeling Suppresses Emergent Communication

| Path | Contents |
|---|---|
| `literature_review.md`, `literature_update_2023_2026.md` | Literature review (56 + 21 papers) and where the original draft overlapped prior work |
| `proposal.md` | First proposal (population-level relabeling teacher); superseded |
| `proposal_v2.md` | Interacting-agents claim adopted for the paper |
| `pilots/` | Fast PyTorch pilots: relabel-ratio headroom, signal/ceiling studies, reach–avoid defender (negative), grid speaker–listener |
| `jaxmarl_her/` | JAX experiments on JaxMARL MPE: official-baseline reproduction (`official/`, `run_official.py`), speaker–listener (`her_sl.py`), continuous (`her_sl_cont.py`), two-way reference (`her_ref.py`), hold-the-door (`her_door.py`), sweeps (`scale_up.sh`), figures (`make_figures.py`), per-seed results (`results/`), running log (`RESULTS.md`) |
| `paper/` | LaTeX source of the paper (ICML 2026 preprint style) and the built PDF |

Environment: JAX 0.12 (CUDA 12) + JaxMARL 0.2.0, e.g.

    python -m venv venv && venv/bin/pip install "jax[cuda12]" jaxmarl hydra-core flashbax six

`collab.py` is an abandoned custom environment (see RESULTS.md); it is kept for the record and not used in the paper.
