# Build the LaTeX manuscript. Requires a TeX Live install with elsarticle and
# bibtex (or biber). Run `make` for a single rebuild, `make watch` for a loop
# using latexmk if installed, `make clean` to remove build artifacts.

MAIN = main
LATEX = pdflatex -interaction=nonstopmode -halt-on-error
BIB = bibtex

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib figures/reliability_diagram.png
	$(LATEX) $(MAIN).tex
	$(BIB) $(MAIN)
	$(LATEX) $(MAIN).tex
	$(LATEX) $(MAIN).tex

watch: $(MAIN).tex references.bib
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).fdb_latexmk $(MAIN).fls $(MAIN).synctex.gz $(MAIN).toc

distclean: clean
	rm -f $(MAIN).pdf

.PHONY: all watch clean distclean
