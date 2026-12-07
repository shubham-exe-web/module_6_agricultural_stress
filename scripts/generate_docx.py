"""
Converts Markdown documents to professionally formatted Microsoft Word (.docx) documents
with native Word Office Math Markup Language (OMML) equations via Pandoc (+superscript)
and fixed-grid table/layout post-processing via scripts/fix_pandoc_docx.py.
"""

import os
import re
import shutil
import subprocess
import sys
from docx import Document
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fix_pandoc_docx import process_docx


RAW_LATEX_PATTERNS = [
    r'\\frac\b',
    r'\\Delta\b',
    r'\\gamma\b',
    r'\\begin\{',
    r'\$\$',
    r'\\theta\b',
    r'\\sigma\b',
    r'\\text\{',
    r'\\mathbf\{',
    r'±od',
]


def _find_pandoc() -> str | None:
    """Locate the pandoc executable on PATH or standard Homebrew/local locations."""
    found = shutil.which("pandoc")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/pandoc", "/usr/local/bin/pandoc", "/usr/bin/pandoc"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def ensure_reference_style_docx(ref_path: str) -> str:
    """
    Create a clean academic reference_style.docx starting from Pandoc's own
    built-in reference.docx (preserving Pandoc's Table/Compact/Math styles)
    and customizing only margins, Times New Roman body font, and navy headings.
    """
    pandoc_bin = _find_pandoc()
    os.makedirs(os.path.dirname(ref_path), exist_ok=True)
    if pandoc_bin:
        proc = subprocess.run(
            [pandoc_bin, "--print-default-data-file", "reference.docx"],
            capture_output=True,
            check=True,
        )
        with open(ref_path, "wb") as f:
            f.write(proc.stdout)
        doc = Document(ref_path)
    else:
        doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    for style_name in ("Normal", "Body Text", "First Paragraph", "Compact"):
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(11)
            st.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)

    heading_specs = [
        ("Heading 1", 15, RGBColor(0x1B, 0x36, 0x5D), 14, 6),
        ("Heading 2", 13, RGBColor(0x1B, 0x36, 0x5D), 12, 5),
        ("Heading 3", 11.5, RGBColor(0x2B, 0x4C, 0x7E), 10, 4),
        ("Heading 4", 11, RGBColor(0x2B, 0x4C, 0x7E), 8, 3),
    ]
    for style_name, size_pt, color, sb, sa in heading_specs:
        if style_name in doc.styles:
            st = doc.styles[style_name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(size_pt)
            st.font.bold = True
            st.font.color.rgb = color
            st.paragraph_format.space_before = Pt(sb)
            st.paragraph_format.space_after = Pt(sa)
            st.paragraph_format.keep_with_next = True

    doc.save(ref_path)
    return ref_path


def verify_omml_and_tables(docx_path: str, strict: bool = True) -> dict:
    """
    Audit a generated DOCX to confirm:
      - Native Word OMML equations present
      - Zero raw LaTeX tokens in paragraphs or tables
      - 100% of tables use w:tblLayout="fixed" with explicit w:tblGrid
      - Zero VML o:hr="t" horizontal-rule boxes
    """
    doc = Document(docx_path)
    xml_str = doc.element.xml
    n_omath = xml_str.count("<m:oMath")
    n_omath_para = xml_str.count("<m:oMathPara")
    n_fixed_tables = xml_str.count('w:type="fixed"')
    n_vml_hr = xml_str.count('o:hr="t"')
    hits = []

    for i, p in enumerate(doc.paragraphs):
        t = p.text
        for pat in RAW_LATEX_PATTERNS:
            if re.search(pat, t):
                hits.append((f"P{i}", pat, t[:120]))
                break
    for ti, tbl in enumerate(doc.tables):
        for ri, row in enumerate(tbl.rows):
            for ci, cell in enumerate(row.cells):
                t = cell.text
                for pat in RAW_LATEX_PATTERNS:
                    if re.search(pat, t):
                        hits.append((f"T{ti}R{ri}C{ci}", pat, t[:100]))
                        break

    if strict and hits:
        raise RuntimeError(f"Raw LaTeX detected in {docx_path} ({len(hits)} hits): {hits[:5]}")
    if n_fixed_tables != len(doc.tables):
        raise RuntimeError(f"Expected {len(doc.tables)} fixed tables in {docx_path}, found {n_fixed_tables}")
    if n_vml_hr != 0:
        raise RuntimeError(f"Found {n_vml_hr} unreplaced VML horizontal rules in {docx_path}")

    return {
        "path": docx_path,
        "omath_count": n_omath,
        "omath_para_count": n_omath_para,
        "table_count": len(doc.tables),
        "fixed_tables": n_fixed_tables,
        "vml_hr": n_vml_hr,
        "raw_latex_hits": len(hits),
    }


def markdown_to_docx(md_path: str, docx_path: str, strict_math_check: bool = True) -> dict:
    """Convert Markdown to DOCX with native Word OMML equations + fixed-grid tables."""
    pandoc_bin = _find_pandoc()
    if not pandoc_bin:
        raise RuntimeError(
            "Pandoc is required to compile native Word OMML equations. "
            "Install via `brew install pandoc` or ensure `pandoc` is on PATH."
        )

    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    manuscript_dir = os.path.dirname(os.path.abspath(md_path))
    ref_docx = os.path.join(base_dir, "manuscript", "reference_style.docx")
    ensure_reference_style_docx(ref_docx)

    os.makedirs(os.path.dirname(os.path.abspath(docx_path)), exist_ok=True)
    cmd = [
        pandoc_bin,
        md_path,
        "--from", "markdown+tex_math_dollars+pipe_tables+superscript",
        "--to", "docx",
        f"--reference-doc={ref_docx}",
        f"--resource-path={manuscript_dir}:{base_dir}",
        "-o", docx_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Pandoc failed ({proc.returncode}): {proc.stderr}")
    if proc.stderr.strip():
        print(f"[!] Pandoc stderr for {os.path.basename(md_path)}: {proc.stderr.strip()}")

    process_docx(docx_path, docx_path)
    stats = verify_omml_and_tables(docx_path, strict=strict_math_check)
    print(
        f"[✓] Generated OMML DOCX: {docx_path} "
        f"(oMath={stats['omath_count']}, display={stats['omath_para_count']}, "
        f"fixed_tables={stats['fixed_tables']}/{stats['table_count']}, "
        f"vml_hr={stats['vml_hr']}, raw_latex={stats['raw_latex_hits']})"
    )
    return stats


def generate_all() -> None:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    manuscript_dir = os.path.join(base_dir, "manuscript")

    # 1. Main article manuscript
    md_main = os.path.join(manuscript_dir, "Nature_Climate_Change_Manuscript.md")
    docx_main = os.path.join(manuscript_dir, "Nature_Climate_Change_Manuscript.docx")
    markdown_to_docx(md_main, docx_main, strict_math_check=True)

    # 2. Supplementary Information
    md_supp = os.path.join(manuscript_dir, "Supplementary_Information.md")
    docx_supp = os.path.join(manuscript_dir, "Supplementary_Information.docx")
    markdown_to_docx(md_supp, docx_supp, strict_math_check=True)

    # 3. Editorial rebuttal cover letter
    md_resp = os.path.join(manuscript_dir, "Response_to_Editor_Nature_Climate_Change.md")
    docx_resp = os.path.join(manuscript_dir, "Response_to_Editor_Nature_Climate_Change.docx")
    markdown_to_docx(md_resp, docx_resp, strict_math_check=False)

    # 4. Nature Portfolio Reporting Summary
    md_rep = os.path.join(manuscript_dir, "Nature_Portfolio_Reporting_Summary.md")
    docx_rep = os.path.join(manuscript_dir, "Nature_Portfolio_Reporting_Summary.docx")
    markdown_to_docx(md_rep, docx_rep, strict_math_check=True)

    # 5. Master consolidated dossier
    master_md = os.path.join(manuscript_dir, "Earth_One_Module_6_Complete_Dossier.tmp.md")
    with open(master_md, "w", encoding="utf-8") as out_f:
        out_f.write("# Earth One Module 6: Complete Nature Climate Change Submission Dossier\n\n")
        out_f.write("**Status:** Accept for Peer Review — Ready for Submission  \n")
        out_f.write("**Authors:** Earth One Planetary Intelligence Consortium  \n")
        out_f.write("**Repository:** https://github.com/shubham-exe-web/module_6_agricultural_stress (release `v1.2.0`, commit `8c030ab779e143c07126f36c11ed5e25a41d89b6`)  \n\n")
        out_f.write("---\n\n")
        out_f.write("## PART I: MAIN ARTICLE MANUSCRIPT\n\n")
        with open(md_main, "r", encoding="utf-8") as in_f:
            out_f.write(in_f.read())
        out_f.write("\n\n---\n\n")
        out_f.write("## PART II: SUPPLEMENTARY INFORMATION (NOTES 1-6 & TABLES S1-S9)\n\n")
        with open(md_supp, "r", encoding="utf-8") as in_f:
            out_f.write(in_f.read())
        out_f.write("\n\n---\n\n")
        out_f.write("## PART III: RESPONSE TO EDITORIAL DECISION & COVER LETTER\n\n")
        with open(md_resp, "r", encoding="utf-8") as in_f:
            out_f.write(in_f.read())
        out_f.write("\n\n---\n\n")
        out_f.write("## PART IV: NATURE PORTFOLIO REPORTING SUMMARY\n\n")
        with open(md_rep, "r", encoding="utf-8") as in_f:
            out_f.write(in_f.read())

    docx_master = os.path.join(manuscript_dir, "Earth_One_Module_6_Complete_Submission_Package.docx")
    markdown_to_docx(master_md, docx_master, strict_math_check=False)
    if os.path.exists(master_md):
        os.remove(master_md)


if __name__ == "__main__":
    generate_all()
