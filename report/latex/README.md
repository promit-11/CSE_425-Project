# Building the IEEE conference paper

Open [main.tex](main.tex) in a LaTeX editor and select pdfLaTeX with BibTeX. To use Overleaf, compress the contents of this directory into a ZIP, upload it as a project and set the main document to `main.tex`.

From this directory, a local build takes four commands.

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The build creates `main.pdf`. The compiled [team paper](../report.pdf) uses Grad-CAM maps without the underlying face crops. The five other figures are vector PDFs. The two Grad-CAM panels follow the case order in Table IX and the [case measurements](../../results/example_notes.csv).

The manuscript describes the saved experiment in [results](../../results/). Typesetting uses the included figures and requires no dataset, model or GPU. A new training run creates a separate summary. It does not automatically update the paper's reported measurements.

The unmodified IEEEtran class v1.8b and bibliography style v1.14 retain their original copyright and [LaTeX Project Public License](https://www.latex-project.org/lppl/) notices. See [IEEEtran on CTAN](https://ctan.org/pkg/ieeetran).
