# Paper: Looking Back, Tuning Out: How Hindsight Relabeling Suppresses Emergent Communication

Build: `latexmk -pdf main.tex` (ICML 2026 style files and the `forloop`/`cleveref` packages that the local TeX
Live lacks are vendored in this folder).

All numbers in the text come from `figures/numbers.tex`; tables and figures come from `figures/`. Regenerate both
from the experiment outputs with:

    cd ../jaxmarl_her && python make_figures.py ../paper/figures

## Uploading to Overleaf
Upload this whole folder (main.tex, refs.bib, figures/, *.sty, icml2026.bst). Overleaf has the packages, so the
vendored `forloop.sty`/`cleveref.sty` are harmless there.

## Bibliography notes
- CPPO (arXiv:2605.13554) has 16 authors; the entry lists the five confirmed first authors followed by "and others".
- JaxMARL lists its first ten authors followed by "and others" (rendered as et al.).
