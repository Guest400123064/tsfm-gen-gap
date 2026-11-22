# Paper source

`AnonymousSubmission2027.tex` is the current paper source. It uses the figures in
`Figures/` and citations from `aaai2027.bib`; the compiled PDF is
`AnonymousSubmission2027.pdf`. The Markdown version under `../blog/` may lag behind the
LaTeX source.

Build the PDF from this directory with:

```bash
export TEXMFHOME="$PWD/../../.texmf" TEXMFVAR="$PWD/../../.texmf"
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
bibtex AnonymousSubmission2027
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
```

The local `.texmf` directory supplies TeX packages absent from the system installation.
`CameraReady2027.*` and the reproducibility checklist are earlier template versions.
