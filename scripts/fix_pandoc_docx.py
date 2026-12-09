"""
Post-processor for Pandoc-generated DOCX files that repairs table layouts:
  1. Enforces strict OOXML element ordering inside <w:tblPr> and <w:tcPr>
     (tblStyle -> tblW -> jc -> tblBorders -> tblLayout -> tblLook;
      tcW -> shd -> tcMar -> vAlign) so both Microsoft Word and LibreOffice
     honor w:tblLayout="fixed" and exact twip (dxa) column widths.
  2. Wraps wide tables (>= 7 columns) — together with their preceding caption
     and immediately following italic Note — in Word Landscape sections
     (11.0 in x 8.5 in, 0.75 in margins => 9.50 in = 13,680 dxa usable width)
     so 7-10 column scientific tables never collapse into vertical stacks.
  3. Replaces Pandoc's zero-width VML <w:pict><v:rect o:hr="t"/></w:pict>
     horizontal rules with native OOXML paragraph bottom borders.
  4. Preserves 100% of native Word OMML (<m:oMath> / <m:oMathPara>) equations.

Usage:
    python3 scripts/fix_pandoc_docx.py input.docx output.docx
"""

import sys
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


# Strict ECMA-376 OOXML child order for <w:tblPr> and <w:tcPr>
TBLPR_ORDER = [
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual",
    "tblStyleRowBandSize", "tblStyleColBandSize",
    "tblW", "jc", "tblCellSpacing", "tblInd",
    "tblBorders", "shd", "tblLayout", "tblCellMar", "tblLook",
]

TCPR_ORDER = [
    "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge",
    "tcBorders", "shd", "noWrap", "tcMar", "textDirection",
    "tcFitText", "vAlign", "hideMark",
]


def _reorder_children(parent, order_local_names: list[str]) -> None:
    """Sort child elements of an OOXML container to strictly match ECMA-376 schema order."""
    rank = {name: idx for idx, name in enumerate(order_local_names)}
    children = list(parent)
    children.sort(key=lambda el: rank.get(el.tag.split("}")[-1], 999))
    for el in list(parent):
        parent.remove(el)
    for el in children:
        parent.append(el)


def _make_sectPr(landscape: bool) -> OxmlElement:
    """Build a valid OOXML <w:sectPr> for Portrait (8.5x11 in) or Landscape (11x8.5 in)."""
    if landscape:
        w, h, orient = 15840, 12240, ' w:orient="landscape"'
    else:
        w, h, orient = 12240, 15840, ""
    return parse_xml(
        f'<w:sectPr {nsdecls("w")}>'
        f'  <w:type w:val="nextPage"/>'
        f'  <w:pgSz w:w="{w}" w:h="{h}"{orient}/>'
        f'  <w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" '
        f'           w:header="720" w:footer="720" w:gutter="0"/>'
        f'</w:sectPr>'
    )


def _insert_section_break_paragraph(body, insert_idx: int, landscape_prev: bool) -> None:
    """
    Insert a paragraph carrying a <w:pPr><w:sectPr> that ends the *preceding* section
    with the requested orientation (Portrait if landscape_prev=False, Landscape if True).
    """
    p = OxmlElement("w:p")
    pPr = OxmlElement("w:pPr")
    pPr.append(_make_sectPr(landscape=landscape_prev))
    p.append(pPr)
    body.insert(insert_idx, p)


def _attach_sectPr_to_paragraph(p_el: OxmlElement, landscape_prev: bool) -> None:
    """Attach <w:sectPr> directly to an existing paragraph's <w:pPr> (zero blank pages)."""
    pPr = p_el.find(qn("w:pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr")
        p_el.insert(0, pPr)
    for old in pPr.findall(qn("w:sectPr")):
        pPr.remove(old)
    pPr.append(_make_sectPr(landscape=landscape_prev))


def wrap_wide_tables_in_landscape(doc: Document, min_cols: int = 7) -> int:
    """
    Wrap every table with >= min_cols columns (along with its preceding caption
    and immediately following Note) in a Word Landscape section by attaching
    <w:sectPr> directly to existing paragraphs — preventing blank separator pages
    in LibreOffice and Microsoft Word.
    """
    body = doc.element.body
    wide_tbls = []
    for tbl in doc.tables:
        n_cols = len(tbl.columns) if tbl.rows else 0
        if n_cols >= min_cols:
            wide_tbls.append(tbl._tbl)

    if not wide_tbls:
        return 0

    wrapped = 0
    for tbl_el in reversed(wide_tbls):
        children = list(body)
        if tbl_el not in children:
            continue
        t_idx = children.index(tbl_el)

        start_idx = t_idx
        if t_idx > 0 and children[t_idx - 1].tag == qn("w:p"):
            prev_txt = "".join(children[t_idx - 1].itertext()).strip()
            if prev_txt.startswith("Table ") or prev_txt.startswith("Supplementary Table"):
                start_idx = t_idx - 1

        end_idx = t_idx
        if t_idx + 1 < len(children) and children[t_idx + 1].tag == qn("w:p"):
            next_txt = "".join(children[t_idx + 1].itertext()).strip()
            if next_txt.startswith("Note:") or next_txt.startswith("*Note:"):
                end_idx = t_idx + 1

        # Closing break (ends Landscape section): attach to Note paragraph if present, else insert minimal break
        if children[end_idx].tag == qn("w:p"):
            _attach_sectPr_to_paragraph(children[end_idx], landscape_prev=True)
        else:
            _insert_section_break_paragraph(body, end_idx + 1, landscape_prev=True)

        # Opening break (ends preceding Portrait section): attach to preceding content paragraph
        if start_idx > 0 and children[start_idx - 1].tag == qn("w:p"):
            # Only attach if preceding paragraph doesn't already carry a landscape closing break
            prev_pPr = children[start_idx - 1].find(qn("w:pPr"))
            prev_sect = prev_pPr.find(qn("w:sectPr")) if prev_pPr is not None else None
            if prev_sect is None:
                _attach_sectPr_to_paragraph(children[start_idx - 1], landscape_prev=False)
        else:
            _insert_section_break_paragraph(body, start_idx, landscape_prev=False)

        wrapped += 1

    final_sect = body.find(qn("w:sectPr"))
    if final_sect is not None:
        body.remove(final_sect)
    body.append(_make_sectPr(landscape=False))
    return wrapped


def set_cell_background(cell, hex_color: str) -> None:
    """Set solid shading fill on a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:shd")):
        tcPr.remove(existing)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 80, right: int = 80) -> None:
    """Set compact table cell margins in twips (dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    for existing in tcPr.findall(qn("w:tcMar")):
        tcPr.remove(existing)
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = "D0D7DE", sz: str = "4") -> None:
    """Apply clean publication-grade horizontal borders to a Word table."""
    tblPr = table._tbl.tblPr
    for existing in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def replace_vml_horizontal_rules(doc: Document) -> int:
    """
    Replace Pandoc's zero-width VML <w:pict><v:rect o:hr="t"/></w:pict> horizontal rules
    with clean native OOXML paragraph bottom borders so LibreOffice never renders stray
    missing-object 'X' glyphs.
    """
    replaced = 0
    for p in doc.paragraphs:
        p_xml = p._p.xml
        if "o:hr=" in p_xml and "<w:pict>" in p_xml:
            for r in list(p._p.findall(qn("w:r"))):
                p._p.remove(r)
            pPr = p._p.get_or_add_pPr()
            for existing in pPr.findall(qn("w:pBdr")):
                pPr.remove(existing)
            pBdr = parse_xml(
                f'<w:pBdr {nsdecls("w")}>'
                f'  <w:bottom w:val="single" w:sz="4" w:space="1" w:color="D0D7DE"/>'
                f'</w:pBdr>'
            )
            pPr.append(pBdr)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            replaced += 1
    return replaced


def fix_table(table, usable_width_in: float = 7.0) -> None:
    """Enforce strict OOXML fixed-grid table layout, proportional widths, cantSplit, and tblHeader."""
    tbl = table._tbl
    tblPr = tbl.tblPr
    set_table_borders(table)

    n_rows = len(table.rows)
    n_cols = len(table.columns) if n_rows else 0
    if n_cols == 0:
        return

    # 1. Force fixed layout, centered alignment & 100% usable width in strict OOXML order
    total_dxa = int(usable_width_in * 1440)
    for tag in ("w:tblW", "w:tblLayout", "w:jc", "w:tblInd"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:jc {nsdecls("w")} w:val="center"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    _reorder_children(tblPr, TBLPR_ORDER)

    # 2. Compute proportional column widths from text length (clamped, with wider Col 0 floor)
    max_lens = [8] * n_cols
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            if i < n_cols:
                max_lens[i] = max(max_lens[i], min(len(cell.text.strip()), 42))
    if n_cols >= 6:
        max_lens[0] = max(max_lens[0], 20)

    total_weight = sum(max_lens)
    min_col_dxa = 800 if usable_width_in >= 9.0 else 650
    col_dxa = [max(int(total_dxa * w / total_weight), min_col_dxa) for w in max_lens]
    scale = total_dxa / sum(col_dxa)
    col_dxa = [int(w * scale) for w in col_dxa]
    col_dxa[0] += total_dxa - sum(col_dxa)

    # 3. Rebuild w:tblGrid immediately after w:tblPr
    for old_grid in tbl.findall(qn("w:tblGrid")):
        tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w in col_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        new_grid.append(gc)
    tbl.insert(1, new_grid)

    # 4. Font size & cell padding scaled to column count & orientation
    if n_cols >= 9:
        font_pt = 8.0 if usable_width_in >= 9.0 else 7.5
        pad_lr = 65 if usable_width_in >= 9.0 else 50
    elif n_cols >= 7:
        font_pt = 8.5 if usable_width_in >= 9.0 else 8.0
        pad_lr = 75 if usable_width_in >= 9.0 else 65
    else:
        font_pt = 8.5
        pad_lr = 85

    # 5. Apply explicit w:tcW, cantSplit, tblHeader, shading, margins, and strict tcPr order
    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(OxmlElement("w:tblHeader"))

        is_header = (r_idx == 0)
        keep_next = is_header or (n_rows >= 3 and r_idx >= n_rows - 2)

        for c_idx, cell in enumerate(row.cells):
            if c_idx >= n_cols:
                continue
            tcPr = cell._tc.get_or_add_tcPr()
            for old_w in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old_w)
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{col_dxa[c_idx]}" w:type="dxa"/>'))
            set_cell_margins(cell, top=55, bottom=55, left=pad_lr, right=pad_lr)

            if is_header:
                set_cell_background(cell, "1B365D")
            elif r_idx % 2 == 0:
                set_cell_background(cell, "F4F7FA")

            _reorder_children(tcPr, TCPR_ORDER)

            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.05
                if keep_next:
                    p.paragraph_format.keep_with_next = True
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(font_pt)
                    if is_header:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                if is_header:
                    for rpr in p._p.findall(".//" + qn("w:rPr")):
                        for existing_color in rpr.findall(qn("w:color")):
                            rpr.remove(existing_color)
                        c_elm = OxmlElement("w:color")
                        c_elm.set(qn("w:val"), "FFFFFF")
                        rpr.append(c_elm)


def format_references_hanging_indent(doc: Document) -> int:
    """Apply journal-style 0.35 in hanging indents and compact spacing to all References entries."""
    in_refs = False
    styled = 0
    for p in doc.paragraphs:
        txt = p.text.strip()
        style_name = p.style.name if p.style else ""
        if style_name.startswith("Heading") and txt.lower() == "references":
            in_refs = True
            continue
        if in_refs:
            if style_name.startswith("Heading"):
                break
            if txt:
                p.paragraph_format.left_indent = Inches(0.35)
                p.paragraph_format.first_line_indent = Inches(-0.35)
                p.paragraph_format.space_before = Pt(0.5)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.size = Pt(9.5)
                styled += 1
    return styled


def process_docx(in_path: str, out_path: str, landscape_min_cols: int = 7) -> dict:
    """Repair all tables (with landscape sections for wide tables), VML HRs, and References."""
    doc = Document(in_path)
    for sec in doc.sections:
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.top_margin = Inches(0.75)
        sec.bottom_margin = Inches(0.75)

    vml_replaced = replace_vml_horizontal_rules(doc)
    refs_styled = format_references_hanging_indent(doc)
    landscape_wrapped = wrap_wide_tables_in_landscape(doc, min_cols=landscape_min_cols)

    for table in doc.tables:
        n_cols = len(table.columns) if table.rows else 0
        usable_in = 9.5 if n_cols >= landscape_min_cols else 7.0
        fix_table(table, usable_width_in=usable_in)

    doc.save(out_path)
    return {
        "tables_fixed": len(doc.tables),
        "landscape_tables": landscape_wrapped,
        "vml_hr_replaced": vml_replaced,
        "refs_styled": refs_styled,
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 scripts/fix_pandoc_docx.py <input.docx> <output.docx>")
        sys.exit(1)
    stats = process_docx(sys.argv[1], sys.argv[2])
    print(f"[✓] Fixed DOCX saved to {sys.argv[2]} ({stats})")
