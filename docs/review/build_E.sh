#!/usr/bin/env bash
# Build E_연구요약_대학원지원용.docx from E_연구요약_대학원지원용.md.
# The styles come from the report's reference doc (../report_src/refdoc.docx), with a smaller
# font, tighter spacing and 2 cm margins so that the summary fits on two A4 pages.
# Needs pandoc (3.1 or later) and python3.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 - "$tmp/ref.docx" <<'EOF'
import re
import sys
import zipfile

SRC = "../report_src/refdoc.docx"


def restyle(styles, style_id, size=None, spacing=None):
    """Change the font size and paragraph spacing of one style in styles.xml."""
    pat = re.compile(r'(<w:style [^>]*w:styleId="%s"[^>]*>)(.*?)(</w:style>)' % re.escape(style_id), re.S)
    m = pat.search(styles)
    if m is None:
        raise SystemExit(f"style {style_id} not found")
    body = m.group(2)
    if size is not None:
        body, n = re.subn(r'<w:sz w:val="\d+"/>', f'<w:sz w:val="{size}"/>', body)
        if n == 0:
            raise SystemExit(f"style {style_id} has no font size")
    if spacing is not None:
        body, n = re.subn(r"<w:spacing [^>]*/>", f"<w:spacing {spacing}/>", body)
        if n == 0:
            raise SystemExit(f"style {style_id} has no spacing")
    return styles[: m.start(2)] + body + styles[m.end(2):]


with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "word/styles.xml":
            s = data.decode("utf-8")
            s = s.replace('<w:spacing w:after="200"/></w:pPr></w:pPrDefault>',
                          '<w:spacing w:after="60"/></w:pPr></w:pPrDefault>')
            s = restyle(s, "a", size=20)                                           # Normal: 10 pt
            s = restyle(s, "a0", spacing='w:after="60" w:line="276" w:lineRule="auto"')  # Body Text
            s = restyle(s, "Compact", spacing='w:before="0" w:after="30" w:line="264" w:lineRule="auto"')
            s = restyle(s, "a4", size=28, spacing='w:after="40" w:line="276" w:lineRule="auto"')  # Title
            s = restyle(s, "a5", size=20, spacing='w:before="0" w:after="120"')              # Subtitle
            s = restyle(s, "2", size=22, spacing='w:before="140" w:after="40"')              # Heading 2
            data = s.encode("utf-8")
        elif item.filename == "word/document.xml":
            d = data.decode("utf-8")
            d, n = re.subn(r'<w:pgMar [^>]*/>',
                           '<w:pgMar w:top="1077" w:right="1134" w:bottom="1077" w:left="1134" '
                           'w:header="567" w:footer="567" w:gutter="0"/>', d)
            if n == 0:
                raise SystemExit("no page margins in document.xml")
            data = d.encode("utf-8")
        zout.writestr(item, data)
EOF
pandoc E_연구요약_대학원지원용.md -f markdown -o E_연구요약_대학원지원용.docx --reference-doc "$tmp/ref.docx"
echo "wrote docs/review/E_연구요약_대학원지원용.docx"
