# Looking Back, Tuning Out

Research code for *Looking Back, Tuning Out: How Hindsight Relabeling Suppresses Emergent Communication*. The code of the project's earlier version (*Walking With Others*) is in the git history before the commit that removed `legacy/`.

| Folder | Contents |
|---|---|
| [`rewrite/`](rewrite/README.md) | **Current paper.** Literature review, proposals, pilots, JaxMARL experiments (`rewrite/jaxmarl_her/`), and the LaTeX paper (`rewrite/paper/`). |

Main result (32 seeds, JaxMARL MPE): standard hindsight relabeling drains what replay says messages mean and keeps listeners from learning to listen; regenerating the teammate's message under the relabeled goal (TCHR) keeps the channel, e.g. continuous speaker–listener success 0.356 (standard HER) and 0.850 (no relabeling) → 0.989 (TCHR). See [`rewrite/jaxmarl_her/RESULTS.md`](rewrite/jaxmarl_her/RESULTS.md).
