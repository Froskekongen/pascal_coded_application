#!/bin/sh
set -eu

cd "$(dirname "$0")"
paper_dir=$PWD
work_dir=$(mktemp -d "${TMPDIR:-/tmp}/pascal-arxiv.XXXXXXXX")
trap 'rm -rf "$work_dir"' EXIT

# Compile the actual upload bundle in isolation from the other manuscripts.
cd arxiv
zip -q -X "$work_dir/source.zip" ./*.tex sections/*.tex figures/*.pdf
cd "$work_dir"
unzip -q source.zip
unset TEXINPUTS
latexmk -norc -pdf -halt-on-error -interaction=nonstopmode arxiv.tex

cp arxiv.pdf "$paper_dir/pascal_coded_signatures_arxiv.pdf"
cp source.zip "$paper_dir/pascal_coded_signatures_arxiv.zip"
