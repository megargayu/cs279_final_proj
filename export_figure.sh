#!/usr/bin/env bash
# Export every slide of an Impress file as its own cropped SVG and PDF for LaTeX.
#
#   ./export_figure.sh [input.odp] [output-dir]
#
# Slide n becomes figure_<n>.svg and figure_<n>.pdf. Defaults: figures.odp, output
# next to the input.
# Goes through PDF rather than LibreOffice's own SVG export, which wraps the slide in
# slideshow scaffolding: soffice -> PDF, pdfcrop to the drawing, pdftocairo -> SVG.
# Needs LibreOffice, pdfcrop (TeX Live) and pdftocairo/pdfseparate (poppler-utils).
set -euo pipefail

input=${1:-figures.odp}
[[ -f $input ]] || { echo "no such file: $input" >&2; exit 1; }
out_dir=${2:-$(dirname "$input")}
mkdir -p "$out_dir"

for tool in soffice pdfcrop pdftocairo pdfseparate; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A throwaway profile, so the export works even while the file is open in Impress.
soffice -env:UserInstallation="file://$work/profile" --headless \
    --convert-to pdf --outdir "$work" "$input" >/dev/null 2>&1
pdf="$work/$(basename "${input%.*}").pdf"
[[ -f $pdf ]] || { echo "LibreOffice did not produce a PDF" >&2; exit 1; }

# One PDF per slide (slide-1.pdf, slide-2.pdf, ...), then crop and convert each.
pdfseparate "$pdf" "$work/slide-%d.pdf"
n_slides=$(find "$work" -maxdepth 1 -name 'slide-*.pdf' | wc -l)
for ((n = 1; n <= n_slides; n++)); do
    output="$out_dir/figure_$n"
    pdfcrop --margins 4 "$work/slide-$n.pdf" "$output.pdf" >/dev/null
    pdftocairo -svg "$output.pdf" "$output.svg"
    echo "wrote $output.svg and $output.pdf"
done
