"""Dịch kien-truc-module.md thành PDF dung Edge khong dau.

Chay:  .venv/Scripts/python.exe docs/build_pdf.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOC = "kien-truc-module"
docs_dir = Path(__file__).resolve().parent

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Tahoma, sans-serif; font-size: 10pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 17pt; border-bottom: 2px solid #2b5797; padding-bottom: 4px;
     page-break-before: always; margin-top: 0; color: #1f3864; }
h1:first-of-type { page-break-before: avoid; }
h2 { font-size: 13pt; color: #2b5797; margin-top: 20px; page-break-after: avoid; }
h3 { font-size: 11pt; color: #333; page-break-after: avoid; }
p, li { text-align: justify; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f4f8; padding: 0 2px; }
pre { background: #f6f7f9; border-left: 3px solid #c9d3e4; padding: 7px 9px;
      white-space: pre-wrap; word-break: break-word; page-break-inside: avoid; }
pre code { background: none; font-size: 8.4pt; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 8.8pt; }
th { background: #eaeff7; text-align: left; }
th, td { border: 1px solid #b9c2d0; padding: 4px 6px; vertical-align: top; }
tr { page-break-inside: avoid; }
blockquote { border-left: 3px solid #e0a800; background: #fffbea; margin: 10px 0;
             padding: 6px 10px; }
a { color: inherit; text-decoration: none; }
"""


def build_html():
    text = (docs_dir / f"{DOC}.md").read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["toc", "tables", "fenced_code", "sane_lists"])
    html = (f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
            f'<title>Kien truc module - Countdown RLVR lab</title>'
            f'<style>{CSS}</style></head><body>{body}</body></html>')
    out = docs_dir / f"{DOC}.html"
    out.write_text(html, encoding="utf-8")
    return out


def build_pdf(html_path):
    edge = next((p for p in (
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if Path(p).exists()), None)
    if edge is None:
        sys.exit("Khong tim thay Edge; hay mo " + str(html_path) + " roi in thu cong.")
    pdf = docs_dir / f"{DOC}.pdf"
    if pdf.exists():
        pdf.unlink()
    # Profile Edge o ngoai repo, de lan chay sau khoi phinh countdown-lab/docs/
    profile = Path(tempfile.gettempdir()) / "edge-pdf-profile"
    subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--user-data-dir=" + str(profile),
                    "--virtual-time-budget=10000",
                    "--print-to-pdf=" + str(pdf), html_path.as_uri()],
                   check=False, capture_output=True, timeout=300)
    if not pdf.exists():
        sys.exit("Edge khong sinh ra PDF; kiem tra bang lenh tren.")
    return pdf


if __name__ == "__main__":
    pdf = build_pdf(build_html())
    print(f"{pdf.name}: {pdf.stat().st_size/1024:.0f} KB")
