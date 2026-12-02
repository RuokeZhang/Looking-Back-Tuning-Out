# Walking With Others

Research code for *Walking With Others: Hindsight Relabeling When Your Teammates Know the Goal*.

| Folder | Contents |
|---|---|
| [`rewrite/`](rewrite/README.md) | **Current paper.** Literature review, proposals, pilots, JaxMARL experiments (`rewrite/jaxmarl_her/`), and the LaTeX paper (`rewrite/paper/`). |
| [`legacy/`](legacy/README.md) | The earlier version of the project (*Choosing Which Hindsight Goals to Learn From Together*): docking, pendulum, learned-critic, meta-pairing and Adam experiments with their recorded results. Each script's paths are relative to its own location, so run them from inside `legacy/`. |

Main result (32 seeds, JaxMARL MPE): standard hindsight relabeling makes listeners ignore a teammate who knows the goal; regenerating the teammate's message under the relabeled goal fixes it, e.g. continuous speaker–listener success 0.356 (naive) and 0.850 (no relabeling) → 0.989. See [`rewrite/jaxmarl_her/RESULTS.md`](rewrite/jaxmarl_her/RESULTS.md).
