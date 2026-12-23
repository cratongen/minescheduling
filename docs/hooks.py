"""Build hooks for the minescheduling docs site.

Before the build, the example pages (examples/NN-topic/README.md) are copied into docs/examples/
with their scripts and committed figures; the build never runs a script. On files, the hook
generates guide/glossary.md from docs/snippets/glossary/*.md. On markdown, it boosts learn/ and
guide/ search, injects the Learn chapter trail, attaches "Used in" example chips to API pages,
and appends capitalized glossary entries. After the build, any em dash in bundled JS becomes the
escape \\u2014 so the built site holds no em dash.
"""

from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"

LEARN_CHAPTERS = [
    ("01-scheduling-as-optimization", "Scheduling as optimization"),
    ("02-openpit-dbs-and-phases", "Open-pit DBS and phases"),
    ("03-cutoffs-stockpiles-and-blending", "Cut-offs, stockpiles and blending"),
    ("04-underground-scheduling", "Underground scheduling"),
    ("05-uncertainty-and-short-term", "Uncertainty and short-term"),
]
LEARN_PAGE = re.compile(r"^learn/(\d\d)-[\w-]+\.md$")
API_PAGE = re.compile(r"^api/[\w-]+\.md$")
HEADING = re.compile(r"^# .*$", re.MULTILINE)
TERM = re.compile(r"^\*\[(.+?)\]:\s*(.+?)\s*$", re.MULTILINE)
CODE = re.compile(r"`([^`]+)`")
CODE_HTML = r"<code>\1</code>"
API_SYMBOL = re.compile(r"^::: minescheduling\.(\w+)\s*$", re.MULTILINE)
TITLE_LINE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def on_pre_build(config):
    target = ROOT / "docs" / "examples"
    shutil.rmtree(target, ignore_errors=True)
    for page in sorted((ROOT / "examples").glob("[0-9][0-9]-*/README.md")):
        out = target / page.parent.name
        out.mkdir(parents=True, exist_ok=True)
        for f in page.parent.iterdir():
            if f.suffix in {".md", ".png", ".py"}:
                shutil.copy2(f, out / f.name)


def _glossary_terms() -> list[tuple[str, str]]:
    glossary_dir = ROOT / "docs" / "snippets" / "glossary"
    if not glossary_dir.is_dir():
        return []
    return [
        t
        for path in sorted(glossary_dir.glob("*.md"))
        for t in TERM.findall(path.read_text(encoding="utf-8"))
    ]


def _glossary_page(terms: list[tuple[str, str]]) -> str:
    unique = {term.casefold(): (term, text) for term, text in reversed(terms)}
    rows = "".join(
        f'<dt id="{re.sub(r"[^a-z0-9]+", "-", key).strip("-")}">{html.escape(term)}</dt>'
        f"<dd>{CODE.sub(CODE_HTML, html.escape(text))}</dd>\n"
        for key, (term, text) in sorted(unique.items())
    )
    intro = (
        "Short definitions of the scheduling and optimization terms these pages use. "
        "Elsewhere on the site, hover a dotted term to read its definition."
    )
    return f"# Glossary\n\n{intro}\n\n<dl>\n{rows}</dl>\n"


def on_files(files, config, **kwargs):
    from mkdocs.structure.files import File

    terms = _glossary_terms()
    if terms:
        files.append(File.generated(config, "guide/glossary.md", content=_glossary_page(terms)))
    return files


def _learn_trail(current_num: str) -> str:
    items = []
    for slug, title in LEARN_CHAPTERS:
        num = slug[:2]
        state = ' class="done"' if num < current_num else ' class="here"' if num == current_num else ""
        label = html.escape(f"{int(num)}. {title}")
        link = f"[{label}]({slug}.md)" if num != current_num else f"<span>{label}</span>"
        items.append(f'<li{state} markdown="span">{link}</li>')
    return '<ol class="bt-trail" markdown="1">\n' + "\n".join(items) + "\n</ol>\n"


def _example_and_case_sources() -> list[tuple[str, str, str]]:
    pages: list[tuple[str, str, str]] = []
    for readme in sorted((ROOT / "examples").glob("[0-9][0-9]-*/README.md")):
        title_match = TITLE_LINE.search(readme.read_text(encoding="utf-8"))
        title = title_match.group(1).strip() if title_match else readme.parent.name
        scripts = sorted(readme.parent.glob("*.py"))
        code = "\n".join(s.read_text(encoding="utf-8") for s in scripts)
        uri = f"examples/{readme.parent.name}/README.md"
        pages.append((uri, title, code))
    cases_dir = ROOT / "docs" / "case-studies"
    if cases_dir.is_dir():
        for case_md in sorted(cases_dir.glob("[0-9][0-9]-*.md")):
            text = case_md.read_text(encoding="utf-8")
            title_match = TITLE_LINE.search(text)
            title = title_match.group(1).strip() if title_match else case_md.stem
            uri = f"case-studies/{case_md.name}"
            pages.append((uri, f"Case study: {title}", text))
    return pages


def _used_in_for_api(markdown: str) -> str:
    symbols = API_SYMBOL.findall(markdown)
    if not symbols:
        return ""
    pages = _example_and_case_sources()
    matched: list[tuple[str, str]] = []
    seen: set[str] = set()
    for uri, title, text in pages:
        for sym in symbols:
            if sym == "__version__":
                continue
            pattern = rf"\b(?:ms|minescheduling)\.{re.escape(sym)}\b|\b{re.escape(sym)}\("
            if re.search(pattern, text):
                if uri not in seen:
                    seen.add(uri)
                    matched.append((uri, title))
                break
    if not matched:
        return ""
    chips = "\n".join(
        f'<li markdown="span">[{html.escape(title)}](../{uri})</li>' for uri, title in matched[:10]
    )
    return f'**Used in**\n\n<ul class="bt-used-in" markdown="1">\n{chips}\n</ul>\n'


def _capitalized_terms() -> str:
    lines = []
    for term, text in _glossary_terms():
        if term[0].islower():
            lines.append(f"*[{term[0].upper()}{term[1:]}]: {text}")
    return "\n\n" + "\n".join(lines) + "\n" if lines else ""


def on_page_markdown(markdown, page, **kwargs):
    uri = page.file.src_uri
    if uri.startswith(("learn/", "guide/", "case-studies/")):
        page.meta["search"] = {"boost": 2}
    if match := LEARN_PAGE.match(uri):
        markdown = HEADING.sub(
            lambda h: f"{h.group(0)}\n\n{_learn_trail(match.group(1))}",
            markdown,
            count=1,
        )
    elif API_PAGE.match(uri):
        chips = _used_in_for_api(markdown)
        if chips:
            markdown = HEADING.sub(lambda h: f"{h.group(0)}\n\n{chips}", markdown, count=1)
    if uri != "guide/glossary.md":
        markdown = markdown + _capitalized_terms()
    return markdown


def on_post_build(config):
    for js in Path(config["site_dir"]).rglob("*.js"):
        text = js.read_text(encoding="utf-8")
        if EM_DASH in text:
            js.write_text(text.replace(EM_DASH, "\\u2014"), encoding="utf-8")
