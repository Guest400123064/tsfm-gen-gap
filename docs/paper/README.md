# Paper source

`AnonymousSubmission2027.tex` tracks the current draft in `../blog/README.md` and uses
the existing experiment figures. Build the PDF from this directory with:

```bash
export TEXMFHOME="$PWD/../../.texmf" TEXMFVAR="$PWD/../../.texmf"
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
bibtex AnonymousSubmission2027
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
pdflatex -interaction=nonstopmode -halt-on-error AnonymousSubmission2027.tex
```

The local `.texmf` directory supplies TeX packages absent from the system installation.
`CameraReady2027.*` and the reproducibility checklist are archived earlier versions.
