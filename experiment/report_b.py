"""logs/FINAL.md (the B experiments of feedback.md on the final engine) -> an HTML fragment for report/report.html.

  .venv\\Scripts\\python report_b.py            writes report/report_b.html (a page of its own, same style)

report.py puts the same fragment after its own chapters (fragment()). The markdown is the source: headings (#..####),
paragraphs, "-" / "1." lists (one level of nesting by two spaces), pipe tables, **bold**, `code`, > notes.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "logs" / "FINAL.md"
OUT = HERE / "report" / "report_b.html"


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return s


def table(lines):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    head, body = rows[0], rows[2:]

    def num(c):
        return bool(re.fullmatch(r"[-−–+]?[\d.,]+%?( \(.*\))?|[\d.]+ → [\d.]+|–|< 0\.001", c))
    out = ["<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"]
    for r in body:
        out.append("<tr>" + "".join(f'<td class="num">{inline(c)}</td>' if num(c) else f"<td>{inline(c)}</td>"
                                    for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def convert(md, shift=1):
    """markdown -> html; headings go `shift` levels down (# -> h2 inside report.html)"""
    lines = md.splitlines()
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"(#+) (.*)", ln)
        if m:
            lv = min(len(m.group(1)) + shift, 6)
            out.append(f"<h{lv}>{inline(m.group(2))}</h{lv}>")
            i += 1
            continue
        if ln.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i]); i += 1
            out.append(table(block))
            continue
        if ln.startswith(">"):
            block = []
            while i < len(lines) and lines[i].startswith(">"):
                block.append(lines[i][1:].strip()); i += 1
            out.append(f'<div class="note">{inline(" ".join(block))}</div>')
            continue
        if re.match(r"\s*(-|\d+\.) ", ln):
            out.append(listing(lines, i))
            while i < len(lines) and (re.match(r"\s*(-|\d+\.) ", lines[i]) or (lines[i].startswith("  ") and lines[i].strip())):
                i += 1
            continue
        block = []
        while i < len(lines) and lines[i].strip() and not re.match(r"(#+ |\s*\||>|\s*(-|\d+\.) )", lines[i]):
            block.append(lines[i].strip()); i += 1
        out.append(f"<p>{inline(' '.join(block))}</p>")
    return "\n".join(out)


def listing(lines, i):
    """a list starting at line i; items indented by 2+ spaces under an item are its sub-list / continuation"""
    items, cur = [], None
    ordered = bool(re.match(r"\d+\.", lines[i].strip()))
    while i < len(lines):
        ln = lines[i]
        top = re.match(r"(-|\d+\.) (.*)", ln)
        if top:
            cur = [top.group(2), []]
            items.append(cur)
        elif ln.startswith("  ") and ln.strip() and cur is not None:
            sub = re.match(r"\s+(-|\d+\.) (.*)", ln)
            if sub:
                cur[1].append(sub.group(2))
            elif cur[1]:
                cur[1][-1] += " " + ln.strip()
            else:
                cur[0] += " " + ln.strip()
        else:
            break
        i += 1
    tag = "ol" if ordered else "ul"
    parts = []
    for text, subs in items:
        sub = "<ul>" + "".join(f"<li>{inline(s)}</li>" for s in subs) + "</ul>" if subs else ""
        parts.append(f"<li>{inline(text)}{sub}</li>")
    return f"<{tag}>" + "".join(parts) + f"</{tag}>"


def fragment():
    return convert(SRC.read_text(encoding="utf-8")) if SRC.exists() else ""


if __name__ == "__main__":
    import report_style
    page = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
            f'initial-scale=1"><title>CP-DTW 검증 보완 실험 (B1–B7)</title><style>{report_style.CSS}</style></head>'
            f"<body><main>{convert(SRC.read_text(encoding='utf-8'), shift=0)}</main></body></html>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}")
