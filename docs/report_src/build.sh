#!/usr/bin/env bash
# Build docs/PINN_파동방정식_오차분석_보고서.docx from report.md.
# Needs pandoc (3.1 or later) and python3. Equations become Word equations (OMML);
# styles come from refdoc.docx (taken from the previous version of the report).
set -euo pipefail
cd "$(dirname "$0")"
python3 cite.py report.md _build.md
pandoc _build.md -f markdown -o "../PINN_파동방정식_오차분석_보고서.docx" \
  --reference-doc refdoc.docx --resource-path=. --lua-filter=widths.lua
rm -f _build.md
echo "wrote docs/PINN_파동방정식_오차분석_보고서.docx"
