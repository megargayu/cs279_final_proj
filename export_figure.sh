#!/usr/bin/env bash
# Export one slide of an Impress file as a cropped SVG (and a cropped PDF) for LaTeX.
#
#   ./export_figure.sh [input.odp] [slide] [output-basename]
#
# Defaults: figures.odp, slide 1, output next to the input (figures.svg, figures.pdf).
# Goes through PDF rather than LibreOffice's own SVG export, which wraps the slide in
# slideshow scaffolding: soffice -> PDF, pdfcrop to the drawing, pdftocairo -> SVG.
# Needs LibreOffice, pdfcrop (TeX Live) and pdftocairo (poppler-utils).
set -euo pipefail

input=${1:-figures.odp}
slide=${2:-1}
output=${3:-${input%.*}}

for tool in soffice pdfcrop pdftocairo pdfseparate; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
[[ -f $input ]] || { echo "no such file: $input" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A throwaway profile, so the export works even while the file is open in Impress.
soffice -env:UserInstallation="file://$work/profile" --headless \
    --convert-to pdf --outdir "$work" "$input" >/dev/null
pdf="$work/$(basename "${input%.*}").pdf"
[[ -f $pdf ]] || { echo "LibreOffice did not produce a PDF" >&2; exit 1; }

pdfseparate -f "$slide" -l "$slide" "$pdf" "$work/slide.pdf"
pdfcrop --margins 4 "$work/slide.pdf" "$output.pdf" >/dev/null
pdftocairo -svg "$output.pdf" "$output.svg"

echo "wrote $output.svg and $output.pdf"
