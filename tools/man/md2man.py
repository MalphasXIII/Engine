"""Builds man/man*/ from docs/man/*.md.  python tools/man/md2man.py [--check]

Small Markdown: "# name(section) - summary", "## SECTION", "### Part", paragraphs, "- " lists, ``` blocks,
and definitions: a line of terms followed by ": text". Inline: `code`, **bold**, *italic*, [text](url).
"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
INLINE = re.compile(r"`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*|\[([^\]]+)\]\(([^)]+)\)")


def esc(s, code=False):
    s = s.replace("\\", "\\e")
    return s.replace("-", "\\-") if code else s


def inline(s):
    out, at = "", 0
    for m in INLINE.finditer(s):
        out += esc(s[at:m.start()])
        code, bold, italic, text, url = m.groups()
        if code or bold:
            out += "\\fB" + esc(code or bold, bool(code)) + "\\fR"
        elif italic:
            out += "\\fI" + esc(italic) + "\\fR"
        else:
            out += inline(text) + (f" ({esc(url, True)})" if url.startswith("http") else "")
        at = m.end()
    return out + esc(s[at:])


def line(s):
    return "\\&" + s if s[:1] in (".", "'") else s


def page(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    name, section, summary = re.fullmatch(r"# ([\w.-]+)\((\d)\) - (.+)", lines[0]).groups()
    out = ['.\\" -*- coding: utf-8 -*-', f'.\\" Generated from docs/man/{path.name} by tools/man/md2man.py. Do not edit.',
           f'.TH "{name.upper()}" "{section}" "2027-01-01" "Kroll Engine" "Manuel de Kroll Engine"',
           ".SH NOM", f"{esc(name, True)} \\- {inline(summary)}"]
    code = False
    for i, s in enumerate(lines[1:], 1):
        after = lines[i + 1] if i + 1 < len(lines) else ""
        if s.startswith("```"):
            out += [".EE", ".RE"] if code else [".PP", ".RS 4", ".EX"]
            code = not code
        elif code:
            out.append(line(esc(s, True)))
        elif s.startswith("### "):
            out.append(f'.SS "{inline(s[4:])}"')
        elif s.startswith("## "):
            out.append(f'.SH "{s[3:].upper()}"')
        elif s.startswith("- "):
            out += [".IP \\(bu 2", line(inline(s[2:]))]
        elif s.startswith(": "):
            out.append(line(inline(s[2:])))
        elif after.startswith(": "):
            out += [".TP", line(inline(s))]
        elif s:
            out += ([".PP"] if not lines[i - 1] else []) + [line(inline(s))]
    assert not code, path
    return ROOT / "man" / f"man{section}" / f"{name}.{section}", "\n".join(out) + "\n"


stale = 0
for source in sorted((ROOT / "docs" / "man").glob("*.md")):
    if source.name == "README.md":
        continue
    target, text = page(source)
    if "--check" in sys.argv:
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            stale += 1
            print("stale:", target.relative_to(ROOT))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        print(target.relative_to(ROOT))
sys.exit(stale > 0)
