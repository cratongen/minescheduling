"""Build hooks for the docs site.

Before the build, the example pages (examples/NN-topic/README.md) are copied into docs/examples/
with their scripts and committed figures; the build never runs a script. After the build, any
em dash in the theme's bundled JavaScript (a comment in the lunr Thai word splitter) becomes
the escape \\u2014, which means the same character in a JavaScript string and leaves comments
readable, so the built site holds no em dash.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"


def on_pre_build(config):
    target = ROOT / "docs" / "examples"
    shutil.rmtree(target, ignore_errors=True)
    for page in sorted((ROOT / "examples").glob("[0-9][0-9]-*/README.md")):
        out = target / page.parent.name
        out.mkdir(parents=True, exist_ok=True)
        for f in page.parent.iterdir():
            if f.suffix in {".md", ".png", ".py"}:
                shutil.copy2(f, out / f.name)


def on_post_build(config):
    for js in Path(config["site_dir"]).rglob("*.js"):
        text = js.read_text(encoding="utf-8")
        if EM_DASH in text:
            js.write_text(text.replace(EM_DASH, "\\u2014"), encoding="utf-8")
