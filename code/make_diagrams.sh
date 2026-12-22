#!/usr/bin/env bash
# Renders the two TikZ diagrams to 600-dpi PNG files in ../figures.
# Needs pdflatex (TeX Live) and pdftoppm (Poppler).
set -e
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
for name in framework war_architecture; do
  cat > "$tmp/$name.tex" <<TEX
\documentclass[border=4pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
\usepackage{amsmath,amssymb}
\usepackage{mathptmx}
\begin{document}
\input{$(pwd)/diagrams/$name}
\end{document}
TEX
  (cd "$tmp" && pdflatex -interaction=batchmode "$name.tex" >/dev/null)
  pdftoppm -png -r 600 -singlefile "$tmp/$name.pdf" "figures/f1_$name"
done
rm -rf "$tmp"
ls figures/f1_*
