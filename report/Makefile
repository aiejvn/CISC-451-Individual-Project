# Build the Milestone report. Uses Tectonic if installed, else latexmk.
#   make        -> build/main.pdf
#   make watch  -> rebuild on save (latexmk only; in VS Code use LaTeX Workshop)
#   make clean
BUILD := build

ifneq ($(shell command -v tectonic),)
pdf:
	tectonic -X compile main.tex --outdir $(BUILD) --keep-logs
else
pdf:
	latexmk -pdf -bibtex -interaction=nonstopmode -outdir=$(BUILD) main.tex
endif

watch:
	latexmk -pdf -bibtex -pvc -view=none -interaction=nonstopmode -outdir=$(BUILD) main.tex

clean:
	rm -rf $(BUILD)

.PHONY: pdf watch clean
