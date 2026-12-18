"""Export documentation/research_paper_draft.md to a formatted academic PDF."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import markdown

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page {
  size: letter;
  margin: 0.75in 0.75in 0.8in 0.75in;
}
body {
  font-family: "Times New Roman", Times, Georgia, serif;
  font-size: 10.5pt;
  line-height: 1.48;
  color: #1a202c;
  max-width: 100%;
}
h1 {
  font-size: 16.5pt;
  line-height: 1.25;
  text-align: center;
  margin-bottom: 10px;
  color: #111827;
}
h2 {
  font-size: 12.5pt;
  margin-top: 18px;
  margin-bottom: 6px;
  border-bottom: 1px solid #cbd5e0;
  padding-bottom: 3px;
  color: #1a365d;
  page-break-after: avoid;
}
h3 {
  font-size: 11pt;
  margin-top: 12px;
  margin-bottom: 4px;
  color: #2d3748;
  page-break-after: avoid;
}
p {
  text-align: justify;
  margin: 6px 0;
}
blockquote {
  background: #f7fafc;
  border-left: 3px solid #2b6cb0;
  padding: 8px 12px;
  margin: 10px 0;
  font-size: 9.5pt;
}
code {
  font-family: Menlo, Monaco, Consolas, monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  padding: 1px 3px;
  border-radius: 2px;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 6px 0 14px 0;
  font-size: 7.4pt;
  line-height: 1.3;
  border: 1px solid #4a5568;
  page-break-inside: avoid;
  break-inside: avoid;
}
thead {
  display: table-header-group;
}
tr {
  page-break-inside: avoid;
  break-inside: avoid;
}
th, td {
  border: 1px solid #718096;
  padding: 3.5px 4.5px;
  text-align: left;
  vertical-align: top;
  word-wrap: break-word;
}
th {
  background-color: #edf2f7;
  font-weight: bold;
  border-bottom: 1.5px solid #4a5568;
}
tr:nth-child(even) td {
  background-color: #f8fafc;
}
ul, ol {
  margin: 6px 0 6px 20px;
}
li {
  margin-bottom: 3px;
}
hr {
  border: none;
  border-top: 1px solid #e2e8f0;
  margin: 14px 0;
}
"""


def clean_inline_latex(md_text: str) -> str:
    """Replace simple inline LaTeX expressions with crisp HTML/Unicode for offline PDF rendering."""
    replacements = {
        r"$\gamma = 2.0$": "<i>&gamma;</i> = 2.0",
        r"$\alpha = 0.05$": "<i>&alpha;</i> = 0.05",
        r"$\Delta = +0.0432$": "&Delta; = +0.0432",
        r"$\Delta = +0.0215$": "&Delta; = +0.0215",
        r"$p = 0.0626$": "<i>p</i> = 0.0626",
        r"$p = 0.5007$": "<i>p</i> = 0.5007",
        r"$\text{confidence} \ge 0.90$": "confidence &ge; 0.90",
        r"$\ge 0.99$": "&ge; 0.99",
        r"$1 / n_c$": "1 / <i>n</i><sub>c</sub>",
        r"$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$": (
            "FL(<i>p</i><sub>t</sub>) = &minus;<i>&alpha;</i><sub>t</sub>"
            "(1 &minus; <i>p</i><sub>t</sub>)<sup><i>&gamma;</i></sup> log(<i>p</i><sub>t</sub>)"
        ),
        r"$\alpha_t$": "<i>&alpha;</i><sub>t</sub>",
        r"$7 \times 7$": "7 &times; 7",
        r"$p = (\text{count}(|\Delta_{\text{perm}}| \ge |\Delta_{\text{obs}}|) + 1) / 5001$": (
            "<i>p</i> = (count(|&Delta;<sub>perm</sub>| &ge; |&Delta;<sub>obs</sub>|) + 1) / 5001"
        ),
    }
    for src, dst in replacements.items():
        md_text = md_text.replace(src, dst)
    md_text = re.sub(r"\$([^$]+)\$", r"<i>\1</i>", md_text)
    return md_text


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    md_path = project_root / "documentation" / "research_paper_draft.md"
    pdf_path = project_root / "documentation" / "research_paper_draft.pdf"

    md_text = clean_inline_latex(md_path.read_text(encoding="utf-8"))
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html_doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{html_body}</body></html>"
    )

    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tmp:
        tmp.write(html_doc)
        tmp_html = Path(tmp.name)

    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_html.unlink(missing_ok=True)

    print(f"Generated PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
