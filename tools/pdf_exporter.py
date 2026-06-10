from pathlib import Path
import markdown
try:
    from weasyprint import HTML
except Exception:
    HTML = None


def markdown_to_pdf(markdown_path: Path, pdf_path: Path) -> Path:
    """
    Converts a Markdown report to PDF using WeasyPrint.
    """
    if HTML is None:
        raise RuntimeError("WeasyPrint is not available")

    md_text = markdown_path.read_text(encoding="utf-8")

    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc"],
        output_format="html5",
    )

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
body {{
    font-family: Arial, sans-serif;
    line-height: 1.55;
    margin: 35px;
    color: #222;
}}
h1 {{
    color: #1f2937;
    border-bottom: 2px solid #ddd;
    padding-bottom: 8px;
}}
h2 {{
    color: #111827;
    margin-top: 28px;
}}
h3 {{
    color: #374151;
}}
img {{
    max-width: 100%;
    display: block;
    margin: 18px auto;
}}
table {{
    border-collapse: collapse;
    width: 100%;
    margin: 16px 0;
}}
th, td {{
    border: 1px solid #ddd;
    padding: 8px;
}}
th {{
    background: #f3f4f6;
}}
code {{
    background: #f3f4f6;
    padding: 2px 4px;
}}
pre {{
    background: #f3f4f6;
    padding: 10px;
    overflow-x: auto;
}}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""

    HTML(string=html, base_url=str(markdown_path.parent)).write_pdf(str(pdf_path))
    return pdf_path
