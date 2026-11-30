# Brand

minescheduling uses the cratongen family look: black, white and the greys between them, two
typefaces, heavy horizontal rules, square flat blocks, numbered sections and underlined links.
The name is set as a plain typographic wordmark, and the mark is an open pit drawn as a schedule.

## Wordmark, mark and favicon

![minescheduling wordmark](brand/wordmark-black.svg#only-light){ width="372" }
![minescheduling wordmark](brand/wordmark-white.svg#only-dark){ width="372" }

| File | Use |
| --- | --- |
| [`brand/wordmark-black.svg`](brand/wordmark-black.svg) | The mark and the name in black ink, for a light background. The docs home uses it. |
| [`brand/wordmark-white.svg`](brand/wordmark-white.svg) | The same in white ink, for a dark background. |
| [`brand/mark-black.svg`](brand/mark-black.svg) | An open pit in section, cut into four benches over a time axis, black ink. Each bench is a period bar: a deeper bench starts later and ends sooner, so the pit reads as a Gantt chart. The docs header uses it. |
| [`brand/mark-white.svg`](brand/mark-white.svg) | The same in white ink; the header swaps to it in dark mode. |
| [`brand/favicon.svg`](brand/favicon.svg) | The mark in white on a black square, with taller bars and a thicker axis so it reads at 16 px. |

Every file is hand-written SVG with no gradient, no filter and no embedded font. The letters are
monoline paths on a 20-unit x-height with a 3.5-unit stroke, built the same way as the other
cratongen wordmarks, so the name renders the same on GitHub, in a browser and in a slide deck.

The name is always lowercase: `minescheduling`. Set it in code font when you mean the package
(`import minescheduling as ms`) and in the text face when you mean the project.

Keep clear space around the wordmark equal to half its x-height on every side. Draw it no
smaller than 160 px wide; below that, use the favicon.

## Palette

The interface uses black, white and seven greys. No hue appears in the interface: not in links,
admonitions, code highlighting, tables, search, tabs or the footer.

| Token | Hex | Role |
| --- | --- | --- |
| `--ms-black` | `#000000` | Ink in light mode, page in dark mode |
| `--ms-grey-900` | `#171717` | Code and note blocks in dark mode |
| `--ms-grey-800` | `#262626` | Hairlines in dark mode |
| `--ms-grey-600` | `#525252` | Muted text and code comments in light mode |
| `--ms-grey-500` | `#737373` | Link underlines only: it is below 4.5:1 on black, so never text |
| `--ms-grey-400` | `#a3a3a3` | Muted text and code comments in dark mode |
| `--ms-grey-200` | `#e5e5e5` | Hairlines in light mode |
| `--ms-grey-100` | `#f5f5f5` | Code and note blocks in light mode, ink in dark mode |
| `--ms-white` | `#ffffff` | Page in light mode, and the mat behind figures in dark mode |

The tokens live in `docs/brand/tokens.css`. The theme in `docs/stylesheets/minescheduling.css`
maps them onto both colour schemes and sets every colour variable of Material for MkDocs and of
mkdocstrings, so no Material hue reaches a page. Text and muted text meet 4.5:1 contrast on the
page and on code and note blocks in both modes.

## Type

| Role | Face | Fallback |
| --- | --- | --- |
| Text and headings | [Geist](https://fonts.google.com/specimen/Geist), weights 400 to 800 | `system-ui`, Helvetica, Arial |
| Code, figures, section numbers | [Geist Mono](https://fonts.google.com/specimen/Geist+Mono), weights 400 to 700 | `ui-monospace`, Menlo, Consolas |

Both are variable fonts served with the site from `docs/brand/fonts/` (by Vercel, SIL Open Font
License 1.1, text in `docs/brand/fonts/OFL.txt`), so the theme makes no request to another
server. The maths on the guide pages is the one exception: KaTeX loads from jsDelivr to render it.

## Rules and blocks

A 6 px rule sits under the page title, a 3 px rule over each numbered section, and 1 px
hairlines between table rows. Blocks are square, filled and flat, with no shadow and no radius.
Links are underlined instead of coloured.

## Figures

Figures are the one place hue appears, and only where it encodes data: the destination bars and
the Gantt kinds of `minescheduling.plot` take matplotlib's default cycle, and lines that are not
categories are black or grey. In dark mode the stylesheet puts each figure on a white mat, so the
axes keep their contrast. Change a figure by changing its example script and rerunning it,
never by editing the image.

## The check

`python/tests/test_docs_theme.py` checks the theme: grey tokens only, no colour literal in the
theme, every Material and mkdocstrings colour variable set, admonition rules that outrank
Material's coloured ones, the fonts and their licence present, 4.5:1 for text, and brand SVGs in
black or white with no font. `mise run docs-build` runs it against the built site.

## Do not

- Recolour the wordmark, add a gradient, or put it on a photograph.
- Redraw the wordmark in another typeface, or set "minescheduling" with a capital letter.
- Add a hue to the interface to signal state. Use weight, a rule, or a word.
- Stretch the wordmark, or add an outline or a drop shadow.
