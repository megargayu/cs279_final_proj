#!/usr/bin/env bash
# Export every slide of an Impress file as its own cropped SVG and PDF for LaTeX.
#
#   ./export_figure.sh [input.odp] [output-dir]
#
# Slide n becomes figure_<n>.svg and figure_<n>.pdf. Defaults: figures.odp, output
# next to the input.
# Goes through PDF rather than LibreOffice's own SVG export, which wraps the slide in
# slideshow scaffolding: soffice -> PDF, pdfcrop to the drawing, pdftocairo -> SVG.
# Needs LibreOffice, pdfcrop (TeX Live) and pdfinfo/pdftocairo (poppler-utils).
set -euo pipefail

input=${1:-figures.odp}
[[ -f $input ]] || { echo "no such file: $input" >&2; exit 1; }
out_dir=${2:-$(dirname "$input")}
mkdir -p "$out_dir"

for tool in soffice pdfcrop pdfinfo pdftocairo; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
pdf="$work/$(basename "${input%.*}").pdf"

# Export to $pdf with extra filter options (JSON members). Keeps images at full
# resolution and lossless; the defaults downsample to 300 DPI JPEG.
# A throwaway profile, so the export works even while the file is open in Impress.
export_pdf() {
    local options='"ReduceImageResolution":{"type":"boolean","value":"false"},"UseLosslessCompression":{"type":"boolean","value":"true"}'
    rm -f "$pdf"
    soffice -env:UserInstallation="file://$work/profile" --headless \
        --convert-to "pdf:impress_pdf_Export:{$options${1:+,$1}}" \
        --outdir "$work" "$input" >/dev/null 2>&1
    [[ -f $pdf ]] || { echo "LibreOffice did not produce a PDF" >&2; exit 1; }
}

# Export the whole deck once to count slides, then each slide on its own: splitting
# the full PDF would give every slide's file the images of all slides.
export_pdf
n_slides=$(pdfinfo "$pdf" | awk '/^Pages:/ {print $2}')
for ((n = 1; n <= n_slides; n++)); do
    export_pdf "\"PageRange\":{\"type\":\"string\",\"value\":\"$n\"}"
    output="$out_dir/figure_$n"
    pdfcrop --margins 4 "$pdf" "$output.pdf" >/dev/null
    pdftocairo -svg "$output.pdf" "$output.svg"
    echo "wrote $output.svg and $output.pdf"
done
