#!/usr/bin/env python3
"""Build docs/OpenONDA_manual.pdf from the user guides and the theory pages.

Each page becomes a chapter. Links between pages become links inside the PDF; links to tutorials
and source files point to the GitHub repository. Requires pandoc, XeLaTeX and the fonts TeX Gyre
Pagella, Noto Sans and DejaVu Sans Mono.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
REPOSITORY = "https://github.com/EngFlavioMartins/OpenONDA/blob/main/"

CHAPTERS = (
    "introduction",
    "user_guide/installation",
    "user_guide/tutorials",
    "user_guide/fvm_cases",
    "user_guide/vpm_cases",
    "user_guide/coupling",
    "user_guide/continuation",
    "user_guide/solution_layout",
    "user_guide/visualization",
    "theory/fvm",
    "theory/vpm",
    "theory/coupling",
    "theory/terminology",
)
"""Pages in reading order."""


def introduction() -> str:
    """Return the overview of the README without its images and examples."""
    text = (ROOT / "README.md").read_text()
    overview = text[: text.index("## Installation")]
    overview = re.sub(r"<p[\s\S]*?</p>\n?", "", overview)
    overview = overview.replace("# OpenONDA", "# Introduction", 1)
    return overview + (
        "\nThis manual collects the user guides and the theory pages. Each chapter links to the tutorial cases "
        "that demonstrate it; the tutorials themselves live in the `tutorials/` directory "
        "of the repository.\n"
    )


MATH_SYMBOLS = {
    "\u2113": r"\ell ",
    "\U0001d4ab": r"\mathcal{P}",
    "\u2131": r"\mathcal{F}",
    "\U0001d49c": r"\mathcal{A}",
    "\u212c": r"\mathcal{B}",
    "\U0001d4af": r"\mathcal{T}",
    "\U0001d49e": r"\mathcal{C}",
    "\U0001d4ae": r"\mathcal{S}",
    "\U0001d7d9": r"\mathbf{1}",
}
"""LaTeX math for the symbols that the fonts of the manual lack."""


def typeset_symbols(text: str) -> str:
    """Write inline code holding script letters, and superscripts the font lacks, as math."""

    def code(match: re.Match[str]) -> str:
        body = match.group(1)
        if not any(symbol in body for symbol in MATH_SYMBOLS):
            return match.group(0)
        for symbol, latex in MATH_SYMBOLS.items():
            body = body.replace(symbol, latex)
        body = re.sub(r"_([A-Za-z]{2,})", r"_{\\mathrm{\1}}", body)
        return f"${body.strip()}$"

    text = re.sub(r"`([^`\n]+)`", code, text)
    return text.replace("\u207b\u00b9", "$^{-1}$").replace("\u2075", "$^{5}$")


def slug(text: str) -> str:
    """Return the identifier that pandoc gives a heading."""
    text = re.sub(r"[`*$\\{}]", "", text).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def chapter(name: str) -> str:
    """Return a page with heading identifiers unique to its chapter and resolved links."""
    text = introduction() if name == "introduction" else (DOCS / f"{name}.md").read_text()
    source = ROOT if name == "introduction" else (DOCS / name).parent
    key = name.replace("/", "-")

    def identify(match: re.Match[str]) -> str:
        hashes, title = match.group(1), match.group(2)
        identifier = key if len(hashes) == 1 else f"{key}-{slug(title)}"
        return f"{hashes} {title} {{#{identifier}}}"

    text = re.sub(r"^(#+)\s+(.*)$", identify, text, flags=re.MULTILINE)

    def link(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http", "mailto")):
            return match.group(0)
        path, _, anchor = target.partition("#")
        if not path:
            return f"[{label}](#{key}-{anchor})"
        resolved = (source / path).resolve()
        inside = (
            resolved.with_suffix("").relative_to(DOCS).as_posix()
            if resolved.is_relative_to(DOCS)
            else ""
        )
        if inside in CHAPTERS:
            other = inside.replace("/", "-")
            return f"[{label}](#{other}-{anchor})" if anchor else f"[{label}](#{other})"
        relative = resolved.relative_to(ROOT).as_posix()
        return f"[{label}]({REPOSITORY}{relative}{'#' + anchor if anchor else ''})"

    return typeset_symbols(re.sub(r"\[([^\]]*)\]\(([^)\s]+)\)", link, text))


def main() -> None:
    """Join the chapters and typeset them with pandoc."""
    manual = "\n\n".join(chapter(name) for name in CHAPTERS)
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "manual.md"
        source.write_text(manual)
        logos = Path(scratch) / "logos.tex"
        logos.write_text(f"\\graphicspath{{{{{(DOCS / 'logos').as_posix()}/}}}}\n")
        subprocess.run(
            [
                "pandoc",
                str(source),
                "--from=markdown+tex_math_dollars+pipe_tables",
                "--pdf-engine=xelatex",
                "--top-level-division=chapter",
                "--number-sections",
                "--toc",
                "--toc-depth=2",
                "--highlight-style=tango",
                f"--lua-filter={DOCS / 'manual' / 'breakable_code.lua'}",
                f"--include-in-header={DOCS / 'manual' / 'header.tex'}",
                f"--include-in-header={logos}",
                f"--include-before-body={DOCS / 'manual' / 'title.tex'}",
                f"--resource-path={DOCS / 'logos'}",
                "--variable=documentclass:report",
                "--variable=classoption:openany",
                "--variable=papersize:a4",
                "--variable=fontsize:11pt",
                "--variable=geometry:margin=2.4cm",
                "--variable=mainfont:TeX Gyre Pagella",
                "--variable=mathfont:TeX Gyre Pagella Math",
                "--variable=sansfont:Noto Sans",
                "--variable=monofont:DejaVu Sans Mono",
                "--variable=monofontoptions:Scale=0.82",
                "--variable=linkcolor:[HTML]{1F5F99}",
                "--variable=urlcolor:[HTML]{1F5F99}",
                "--variable=toccolor:black",
                "--output",
                str(DOCS / "OpenONDA_manual.pdf"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
