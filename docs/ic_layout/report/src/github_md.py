"""번호를 매긴 원고를 GitHub 에서 읽을 수 있는 마크다운으로 바꾼다 (내용은 그대로, 문법만 바꾼다).

  - 머리의 YAML 은 제목 줄로 바꾼다
  - 그림의 pandoc 너비 표시를 지우고, 설명을 그림 아래에 적는다
  - pandoc 의 표 제목 줄(': 표 ...')을 표 아래의 기울임 글로 바꾼다
사용: python3 github_md.py 입력.md 출력.md
"""
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
m = re.match(r"---\n(.*?)\n---\n", text, re.S)
meta = dict(line.split(": ", 1) for line in m.group(1).splitlines())
head = (f"# {meta['title']}\n\n**{meta['subtitle']}**\n\n{meta['date']}\n\n"
        "> 이 파일은 `src/`의 원고에서 `build.sh`로 만든다. 고칠 때는 원고를 고친다. 같은 내용의 Word 파일은 `연구보고서.docx`이다.\n")
text = head + text[m.end():]
text = re.sub(r"!\[(그림 [^\]]+)\]\(([^)]+)\)\{[^}]*\}", r"![\1](\2)\n\n*\1*", text)
text = re.sub(r"^: (표 .+)$", r"*\1*", text, flags=re.M)
text = re.sub(r"\n{3,}", "\n\n", text)
left = re.findall(r"\{width=|\[@|\{\{", text)
if left:
    raise SystemExit(f"바꾸지 못한 표시가 남았다: {left[:5]}")
open(sys.argv[2], "w", encoding="utf-8").write(text)
