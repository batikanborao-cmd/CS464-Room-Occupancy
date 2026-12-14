"""Builds dist/20_project_final.zip: report, presentation and source code (no dataset, no large files)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist" / "20_project_final.zip"
OUT.parent.mkdir(exist_ok=True)

items = [
    ("report/20_Final_Report.pdf", "final_report/20_Final_Report.pdf"),
    ("report/20_Final_Report.docx", "final_report/20_Final_Report.docx"),
    ("report/20_Final_Report.tex", "final_report/main.tex"),
    ("presentation/20_Final_Presentation.pdf", "presentation/20_Final_Presentation.pdf"),
    ("source_code/README.md", "README.md"),
    ("source_code/requirements.txt", "requirements.txt"),
]
items += [(f"report/figures/{p.name}", f"final_report/figures/{p.name}") for p in (ROOT / "final_report/figures").glob("*.png")]
for folder in ("src", "final_report", "presentation"):
    items += [(f"source_code/{folder}/{p.name}", f"{folder}/{p.name}") for p in (ROOT / folder).glob("*.py")]
items += [(f"source_code/results/{p.name}", f"results/{p.name}") for p in (ROOT / "results").glob("*")
          if p.suffix in (".json", ".txt")]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, src in items:
        z.write(ROOT / src, f"20_project_final/{arc}")
print(OUT, len(items), "files", round(OUT.stat().st_size / 1024), "KB")
