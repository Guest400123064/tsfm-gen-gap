# Paper source

`CameraReady2027.tex` is the current camera-ready source and compiles to
`CameraReady2027.pdf` (9 pages). `AnonymousSubmission2027.tex` is the anonymous review
submission. Both use the figures in `Figures/` and citations from `aaai2027.bib`;
`ReproducibilityChecklist.tex` is the submission checklist.

Build the camera-ready PDF from this directory with:

```bash
export TEXMFHOME="$PWD/../../.texmf" TEXMFVAR="$PWD/../../.texmf"
pdflatex -interaction=nonstopmode -halt-on-error CameraReady2027.tex
bibtex CameraReady2027
pdflatex -interaction=nonstopmode -halt-on-error CameraReady2027.tex
pdflatex -interaction=nonstopmode -halt-on-error CameraReady2027.tex
```

The local `.texmf` directory supplies TeX packages absent from the system installation
(`newtx`, `placeins`, `algorithms`). Replace `CameraReady2027` with
`AnonymousSubmission2027` to build the submission version.
