#!/usr/bin/env bash
# src/*.md 를 이어 붙여 연구보고서.docx 와 연구보고서.md 를 만든다.
# 필요: pandoc 3.1 이상, python3 와 python-docx. 글꼴과 제목 모양은 지난 보고서의 refdoc.docx 를 읽기만 한다.
set -euo pipefail
cd "$(dirname "$0")"
SRC=../../report_src
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for f in src/0[0-9]_*.md; do cat "$f"; echo; done > "$TMP/all.md"
python3 -B src/refs.py "$TMP/all.md" "$TMP/numbered.md"
pandoc "$TMP/numbered.md" -f markdown -o 연구보고서.docx \
  --reference-doc "$SRC/refdoc.docx" --resource-path=. --lua-filter=src/docx.lua
python3 -B src/polish_docx.py 연구보고서.docx
python3 -B src/github_md.py "$TMP/numbered.md" 연구보고서.md
echo "만든 파일: docs/ic_layout/report/연구보고서.docx, docs/ic_layout/report/연구보고서.md"
