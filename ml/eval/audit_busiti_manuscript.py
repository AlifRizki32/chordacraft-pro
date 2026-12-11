"""Automated BUSITI SINTA 2 Manuscript Compliance, Claim-Evidence & Layer A Hygiene Auditor."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
from lxml import etree as LET

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "docs" / "paper"

OOXML_NS_MAP = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "mc": "http://schemas.openxmlformats.org/markup-compatibility/2006",
    "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
    "w15": "http://schemas.microsoft.com/office/word/2012/wordml",
    "wp14": "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing",
    "o": "urn:schemas-microsoft-com:office:office",
    "v": "urn:schemas-microsoft-com:vml",
}

PPR_ORDER = [
    "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl",
    "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens",
    "kinsoku", "wordWrap", "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
    "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing",
    "mirrorIndents", "suppressOverlap", "jc", "textDirection", "textAlignment",
    "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr",
]
TBLPR_ORDER = [
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
    "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
    "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription",
]
TCPR_ORDER = [
    "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd",
    "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark",
]
RPR_ORDER = [
    "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike",
    "dstrike", "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid",
    "vanish", "webHidden", "color", "spacing", "w", "kern", "position", "sz", "szCs",
]


def _insert_ordered(parent: LET._Element, child: LET._Element, order: list[str]) -> None:
    """Insert `child` into `parent` respecting strict OOXML XSD child sequence order."""
    local = child.tag.split("}")[-1]
    target_rank = order.index(local) if local in order else len(order)
    insert_idx = len(parent)
    for idx, existing in enumerate(parent):
        ex_local = existing.tag.split("}")[-1]
        ex_rank = order.index(ex_local) if ex_local in order else len(order)
        if ex_rank > target_rank:
            insert_idx = idx
            break
    parent.insert(insert_idx, child)


def _parse_ooxml_document(doc_xml: str) -> LET._Element:
    """Parse word/document.xml via lxml and guarantee all mc:Ignorable prefixes are properly declared."""
    parser = LET.XMLParser(remove_blank_text=False)
    old_root = LET.fromstring(doc_xml.encode("utf-8"), parser=parser)
    merged_ns = dict(OOXML_NS_MAP)
    for k, v in (old_root.nsmap or {}).items():
        if k and not k.startswith("ns"):
            merged_ns[k] = v
    new_root = LET.Element(old_root.tag, nsmap=merged_ns)
    for k, v in old_root.attrib.items():
        new_root.set(k, v)
    for child in list(old_root):
        new_root.append(child)
    return new_root


def _serialize_ooxml(root: LET._Element) -> str:
    return LET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True).decode("utf-8")

SUSPECT_UNICODE_RANGES = [
    (0x00AD, 0x00AD, "SOFT HYPHEN"),
    (0x2000, 0x200A, "EXOTIC SPACE"),
    (0x200B, 0x200F, "ZERO-WIDTH / BIDI MARK"),
    (0x202A, 0x202E, "BIDI OVERRIDE"),
    (0x202F, 0x202F, "NARROW NBSP"),
    (0x205F, 0x205F, "MEDIUM MATH SPACE"),
    (0x2060, 0x2060, "WORD JOINER"),
    (0x2066, 0x2069, "BIDI ISOLATE"),
    (0x3000, 0x3000, "IDEOGRAPHIC SPACE"),
    (0xFE00, 0xFE0F, "VARIATION SELECTOR"),
    (0xFEFF, 0xFEFF, "BOM / ZWNBSP"),
    (0xE0000, 0xE007F, "UNICODE TAG"),
]

ABSTRACT_FORBIDDEN_SYMBOLS = set("+<>±×÷=^%λρταδε∞∑∫√")


def find_suspect_unicode(text: str) -> list[dict[str, str]]:
    hits: list[dict[str, str]] = []
    for idx, ch in enumerate(text):
        cp = ord(ch)
        for lo, hi, label in SUSPECT_UNICODE_RANGES:
            if lo <= cp <= hi:
                hits.append({"pos": str(idx), "codepoint": f"U+{cp:04X}", "kind": label})
                break
    return hits


def strip_suspect_unicode(text: str) -> tuple[str, int]:
    out = []
    removed = 0
    for ch in text:
        cp = ord(ch)
        is_exotic_space = (0x2000 <= cp <= 0x200A) or cp in (0x202F, 0x205F, 0x3000)
        is_hidden = any(lo <= cp <= hi for lo, hi, _ in SUSPECT_UNICODE_RANGES)
        if is_exotic_space:
            out.append(" ")
            removed += 1
        elif is_hidden:
            removed += 1
        else:
            out.append(ch)
    return "".join(out), removed


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def polish_busiti_data_tables(doc_xml: str) -> tuple[str, int]:
    """Apply official BUSITI borders, #B4C6E7 blue headers, TNR 8.5pt, cantSplit & balanced widths using strict OOXML order."""
    root = _parse_ooxml_document(doc_xml)
    body = root.find(_w("body"))
    if body is None:
        return doc_xml, 0

    tables = [el for el in list(body) if el.tag == _w("tbl")]
    # Table 0 is Table1 (Informasi Artikel + Abstrak) — keep untouched!
    # Tables 1..4 are Tabel 1..4 (total printable width = 8789 dxa)
    col_widths_map = {
        3: [2600, 3100, 3089],                           # Tabel 1 (3 cols)
        5: [2489, 1300, 1500, 1700, 1800],               # Tabel 2 (5 cols)
        7: [1950, 960, 1280, 1180, 1339, 1040, 1040],    # Tabel 3 & Tabel 4 (7 cols)
    }

    styled = 0
    for tbl_idx, tbl in enumerate(tables):
        if tbl_idx == 0:
            continue
        rows = tbl.findall(_w("tr"))
        if not rows:
            continue
        ncols = len(rows[0].findall(_w("tc")))
        if tbl_idx == 4 and ncols == 7:
            widths = [2550, 1180, 1020, 880, 1059, 1050, 1050]  # Tabel 4 wider scenario col
        else:
            widths = col_widths_map.get(ncols, [8789 // max(1, ncols)] * ncols)

        # Configure tblPr in strict OOXML XSD order
        tblPr = tbl.find(_w("tblPr"))
        if tblPr is None:
            tblPr = LET.Element(_w("tblPr"))
            tbl.insert(0, tblPr)
        for rm_tag in ("tblW", "jc", "tblBorders", "tblCellMar", "tblLayout"):
            existing = tblPr.find(_w(rm_tag))
            if existing is not None:
                tblPr.remove(existing)
        _insert_ordered(tblPr, LET.Element(_w("tblW"), {_w("w"): str(sum(widths)), _w("type"): "dxa"}), TBLPR_ORDER)
        _insert_ordered(tblPr, LET.Element(_w("jc"), {_w("val"): "center"}), TBLPR_ORDER)
        bdr = LET.Element(_w("tblBorders"))
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            LET.SubElement(bdr, _w(side), {_w("val"): "single", _w("sz"): "4", _w("space"): "0", _w("color"): "000000"})
        _insert_ordered(tblPr, bdr, TBLPR_ORDER)
        _insert_ordered(tblPr, LET.Element(_w("tblLayout"), {_w("type"): "fixed"}), TBLPR_ORDER)
        mar = LET.Element(_w("tblCellMar"))
        for side, val in (("top", "42"), ("left", "72"), ("bottom", "42"), ("right", "72")):
            LET.SubElement(mar, _w(side), {_w("w"): val, _w("type"): "dxa"})
        _insert_ordered(tblPr, mar, TBLPR_ORDER)

        # Replace tblGrid right after tblPr
        old_grid = tbl.find(_w("tblGrid"))
        if old_grid is not None:
            tbl.remove(old_grid)
        grid = LET.Element(_w("tblGrid"))
        for w_val in widths:
            LET.SubElement(grid, _w("gridCol"), {_w("w"): str(w_val)})
        tbl.insert(1, grid)

        # Style rows and cells in strict OOXML XSD order
        for r_idx, tr in enumerate(rows):
            trPr = tr.find(_w("trPr"))
            if trPr is None:
                trPr = LET.Element(_w("trPr"))
                tr.insert(0, trPr)
            if trPr.find(_w("cantSplit")) is None:
                LET.SubElement(trPr, _w("cantSplit"))
            if r_idx == 0 and trPr.find(_w("tblHeader")) is None:
                LET.SubElement(trPr, _w("tblHeader"))

            for c_idx, tc in enumerate(tr.findall(_w("tc"))):
                tcPr = tc.find(_w("tcPr"))
                if tcPr is None:
                    tcPr = LET.Element(_w("tcPr"))
                    tc.insert(0, tcPr)
                for rm_tag in ("tcW", "shd", "vAlign"):
                    ex = tcPr.find(_w(rm_tag))
                    if ex is not None:
                        tcPr.remove(ex)
                w_cell = widths[c_idx] if c_idx < len(widths) else 1200
                _insert_ordered(tcPr, LET.Element(_w("tcW"), {_w("w"): str(w_cell), _w("type"): "dxa"}), TCPR_ORDER)
                if r_idx == 0:
                    _insert_ordered(tcPr, LET.Element(_w("shd"), {_w("val"): "clear", _w("color"): "auto", _w("fill"): "B4C6E7"}), TCPR_ORDER)
                elif r_idx % 2 == 0:
                    _insert_ordered(tcPr, LET.Element(_w("shd"), {_w("val"): "clear", _w("color"): "auto", _w("fill"): "F4F7FC"}), TCPR_ORDER)
                _insert_ordered(tcPr, LET.Element(_w("vAlign"), {_w("val"): "center"}), TCPR_ORDER)

                for p in tc.findall(_w("p")):
                    pPr = p.find(_w("pPr"))
                    if pPr is None:
                        pPr = LET.Element(_w("pPr"))
                        p.insert(0, pPr)
                    for rm_tag in ("spacing", "ind", "jc"):
                        ex = pPr.find(_w(rm_tag))
                        if ex is not None:
                            pPr.remove(ex)
                    _insert_ordered(pPr, LET.Element(_w("spacing"), {_w("before"): "0", _w("after"): "0", _w("line"): "220", _w("lineRule"): "auto"}), PPR_ORDER)
                    _insert_ordered(pPr, LET.Element(_w("ind"), {_w("left"): "0", _w("right"): "0", _w("firstLine"): "0"}), PPR_ORDER)
                    align = "center" if (r_idx == 0 or c_idx > 0) else "left"
                    _insert_ordered(pPr, LET.Element(_w("jc"), {_w("val"): align}), PPR_ORDER)

                    for r in p.findall(_w("r")):
                        rPr = r.find(_w("rPr"))
                        if rPr is None:
                            rPr = LET.Element(_w("rPr"))
                            r.insert(0, rPr)
                        for rm_tag in ("rFonts", "sz", "szCs", "b", "bCs", "color"):
                            ex = rPr.find(_w(rm_tag))
                            if ex is not None:
                                rPr.remove(ex)
                        _insert_ordered(
                            rPr,
                            LET.Element(
                                _w("rFonts"),
                                {
                                    _w("ascii"): "Times New Roman",
                                    _w("hAnsi"): "Times New Roman",
                                    _w("cs"): "Times New Roman",
                                    _w("eastAsia"): "Times New Roman",
                                },
                            ),
                            RPR_ORDER,
                        )
                        if r_idx == 0:
                            _insert_ordered(rPr, LET.Element(_w("b")), RPR_ORDER)
                            _insert_ordered(rPr, LET.Element(_w("bCs")), RPR_ORDER)
                        _insert_ordered(rPr, LET.Element(_w("color"), {_w("val"): "000000"}), RPR_ORDER)
                        _insert_ordered(rPr, LET.Element(_w("sz"), {_w("val"): "17"}), RPR_ORDER)
                        _insert_ordered(rPr, LET.Element(_w("szCs"), {_w("val"): "17"}), RPR_ORDER)
        styled += 1

    return _serialize_ooxml(root), styled


def sync_busiti_headings(doc_xml: str) -> tuple[str, int]:
    """Bind Heading1/Heading2 natively to BUSITI template numId=6, strip stray ind/jc overrides, and keep figures with captions."""
    root = _parse_ooxml_document(doc_xml)
    body = root.find(_w("body"))
    if body is None:
        return doc_xml, 0

    synced = 0
    children = list(body)
    for idx, p in enumerate(children):
        if p.tag != _w("p"):
            continue
        pPr = p.find(_w("pPr"))
        # 1. Sync Heading1 and Heading2 cleanly to BUSITI template numId=6 with zero stray ind/jc/tabs overrides
        if pPr is not None:
            pStyle = pPr.find(_w("pStyle"))
            if pStyle is not None:
                style_val = pStyle.attrib.get(_w("val"))
                if style_val in ("Heading1", "Heading2"):
                    ilvl_val = "0" if style_val == "Heading1" else "1"
                    for rm_tag in ("numPr", "ind", "jc", "tabs"):
                        old_el = pPr.find(_w(rm_tag))
                        if old_el is not None:
                            pPr.remove(old_el)
                    np = LET.Element(_w("numPr"))
                    LET.SubElement(np, _w("ilvl"), {_w("val"): ilvl_val})
                    LET.SubElement(np, _w("numId"), {_w("val"): "6"})
                    _insert_ordered(pPr, np, PPR_ORDER)
                    synced += 1
                    continue

        # 2. Keep every figure image glued to its caption below (<w:keepNext/>) + slightly compact Fig 6 & Fig 7
        #    so both Fig 6 + caption and Fig 7 + caption stay together cleanly on Page 9 without orphan captions.
        if p.find(f".//{{{OOXML_NS_MAP['wp']}}}extent") is not None and idx + 1 < len(children):
            next_el = children[idx + 1]
            next_txt = "".join(next_el.itertext()).strip()
            if next_txt.startswith("Gambar "):
                if pPr is None:
                    pPr = LET.Element(_w("pPr"))
                    p.insert(0, pPr)
                if pPr.find(_w("keepNext")) is None:
                    _insert_ordered(pPr, LET.Element(_w("keepNext")), PPR_ORDER)
                if next_txt.startswith("Gambar 6.") or next_txt.startswith("Gambar 7."):
                    target_cx = 4_300_000
                    for ext in p.findall(f".//{{{OOXML_NS_MAP['wp']}}}extent") + p.findall(f".//{{{OOXML_NS_MAP['a']}}}ext"):
                        cx = ext.attrib.get("cx")
                        cy = ext.attrib.get("cy")
                        if cx and cy and int(cx) > target_cx:
                            scale = target_cx / float(int(cx))
                            ext.set("cx", str(target_cx))
                            ext.set("cy", str(int(round(int(cy) * scale))))

    return _serialize_ooxml(root), synced


def normalize_eqarr_ampersands_to_matrix(doc_xml: str) -> tuple[str, int]:
    """Convert any <m:eqArr> containing literal '&' alignment markers into a clean 2-column left-aligned <m:m> OMML matrix."""
    m_ns = OOXML_NS_MAP["m"]
    w_ns = OOXML_NS_MAP["w"]

    def _m(tag: str) -> str:
        return f"{{{m_ns}}}{tag}"

    root = _parse_ooxml_document(doc_xml)
    converted = 0
    for eq_arr in root.findall(f".//{_m('eqArr')}"):
        rows_e = eq_arr.findall(_m("e"))
        if not rows_e or not any("&" in "".join(r.itertext()) for r in rows_e):
            continue
        parent = eq_arr.getparent()
        if parent is None:
            continue

        mat = LET.Element(_m("m"))
        mPr = LET.SubElement(mat, _m("mPr"))
        LET.SubElement(mPr, _m("plcHide"), {_m("val"): "1"})
        mcs = LET.SubElement(mPr, _m("mcs"))
        mc = LET.SubElement(mcs, _m("mc"))
        mcPr = LET.SubElement(mc, _m("mcPr"))
        LET.SubElement(mcPr, _m("count"), {_m("val"): "2"})
        LET.SubElement(mcPr, _m("mcJc"), {_m("val"): "left"})
        ctrlPr = LET.SubElement(mPr, _m("ctrlPr"))
        rPr = LET.SubElement(ctrlPr, f"{{{w_ns}}}rPr")
        LET.SubElement(rPr, f"{{{w_ns}}}rFonts", {f"{{{w_ns}}}ascii": "Cambria Math", f"{{{w_ns}}}hAnsi": "Cambria Math"})
        LET.SubElement(rPr, f"{{{w_ns}}}i")

        for row_e in rows_e:
            mr = LET.SubElement(mat, _m("mr"))
            col1 = LET.SubElement(mr, _m("e"))
            col2 = LET.SubElement(mr, _m("e"))
            in_col2 = False
            for child in list(row_e):
                row_e.remove(child)
                if not in_col2 and child.tag == _m("r"):
                    t_el = child.find(_m("t"))
                    if t_el is not None and t_el.text and "&" in t_el.text:
                        before, after = t_el.text.split("&", 1)
                        converted += 1
                        in_col2 = True
                        if before:
                            c1_run = LET.fromstring(LET.tostring(child))
                            c1_t = c1_run.find(_m("t"))
                            assert c1_t is not None
                            c1_t.text = before.rstrip() + "   "
                            col1.append(c1_run)
                        after_clean = after.lstrip()
                        if after_clean:
                            c2_run = LET.fromstring(LET.tostring(child))
                            c2_t = c2_run.find(_m("t"))
                            assert c2_t is not None
                            c2_t.text = after_clean
                            col2.append(c2_run)
                        continue
                if not in_col2:
                    col1.append(child)
                else:
                    col2.append(child)

        eq_idx = list(parent).index(eq_arr)
        parent.remove(eq_arr)
        parent.insert(eq_idx, mat)

    return _serialize_ooxml(root), converted


def clean_docx_layer_a(
    docx_path: Path,
    short_running_title: str | None = None,
    polish_tables: bool = False,
    sync_headings: bool = False,
) -> dict[str, object]:
    """Deterministically clean hidden Unicode characters, AI generator metadata, running footer, headings, and BUSITI tables."""
    tmp_path = docx_path.with_suffix(".clean.tmp.docx")
    unicode_removed = 0
    metadata_cleaned = False
    footer_updated = False
    tables_styled = 0
    headings_synced = 0
    omml_ampersands_converted = 0

    with zipfile.ZipFile(docx_path, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".xml") and (
                item.filename.startswith("word/") or item.filename.startswith("docProps/")
            ):
                xml_str = data.decode("utf-8")
                if item.filename == "word/document.xml":
                    xml_str, omml_ampersands_converted = normalize_eqarr_ampersands_to_matrix(xml_str)
                    if sync_headings:
                        xml_str, headings_synced = sync_busiti_headings(xml_str)
                    if polish_tables:
                        xml_str, tables_styled = polish_busiti_data_tables(xml_str)
                cleaned_str, rem = strip_suspect_unicode(xml_str)
                unicode_removed += rem

                # Clean generator fingerprints in docProps/core.xml and docProps/app.xml
                if item.filename == "docProps/core.xml":
                    cleaned_str = re.sub(r"<dc:creator>.*?</dc:creator>", "<dc:creator>Author</dc:creator>", cleaned_str, flags=re.S)
                    cleaned_str = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>", "<cp:lastModifiedBy>Author</cp:lastModifiedBy>", cleaned_str, flags=re.S)
                    metadata_cleaned = True
                elif item.filename == "docProps/app.xml":
                    cleaned_str = re.sub(r"<Application>.*?</Application>", "<Application>Microsoft Office Word</Application>", cleaned_str, flags=re.S)
                    metadata_cleaned = True
                elif short_running_title and item.filename.startswith("word/footer") and ">Judul<" in cleaned_str:
                    cleaned_str = cleaned_str.replace(">Judul<", f">{short_running_title}<")
                    footer_updated = True

                data = cleaned_str.encode("utf-8")
            zout.writestr(item, data)

    shutil.move(str(tmp_path), str(docx_path))
    return {
        "unicode_chars_cleaned": unicode_removed,
        "metadata_cleaned": metadata_cleaned,
        "footer_updated": footer_updated,
        "tables_styled": tables_styled,
        "headings_synced": headings_synced,
        "omml_ampersands_converted": omml_ampersands_converted,
    }


def audit_manuscript(docx_path: Path, bib_path: Path, wordcraft_pages: int | None = None) -> dict[str, object]:
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    }
    with zipfile.ZipFile(docx_path, "r") as z:
        doc_xml = z.read("word/document.xml").decode("utf-8")
        all_xml_hits: list[dict[str, str]] = []
        for name in z.namelist():
            if name.endswith(".xml") and (name.startswith("word/") or name.startswith("docProps/")):
                hits = find_suspect_unicode(z.read(name).decode("utf-8"))
                for h in hits:
                    h["file"] = name
                    all_xml_hits.append(h)
        core_xml = z.read("docProps/core.xml").decode("utf-8") if "docProps/core.xml" in z.namelist() else ""
        app_xml = z.read("docProps/app.xml").decode("utf-8") if "docProps/app.xml" in z.namelist() else ""
        media_files = [n for n in z.namelist() if n.startswith("word/media/")]

    root = ET.fromstring(doc_xml)
    body = root.find("w:body", ns)
    assert body is not None

    # Extract paragraphs and tables
    blocks = list(body)
    paragraphs_text: list[str] = []
    omath_nodes = root.findall(".//m:oMath", ns)
    omath_count = len(omath_nodes)
    omml_literal_ampersand_count = sum("".join(om.itertext()).count("&") for om in omath_nodes)

    # Extract Abstract ID & EN from Table1 (first table in body)
    tables = [el for el in blocks if el.tag.endswith("}tbl")]
    tbl1 = tables[0]
    t1_rows = tbl1.findall("w:tr", ns)
    abs_id_text = "".join(t1_rows[1].findall("w:tc", ns)[1].itertext()).strip()
    abs_en_text = "".join(t1_rows[3].findall("w:tc", ns)[1].itertext()).strip()
    info_col_paras = ["".join(p.itertext()).strip() for p in t1_rows[1].findall("w:tc", ns)[0].findall("w:p", ns)]

    # Extract keywords ID & EN
    kw_id, kw_en = [], []
    mode_kw = None
    for line in info_col_paras:
        if line == "Kata Kunci:":
            mode_kw = "id"
            continue
        if line == "Keywords:":
            mode_kw = "en"
            continue
        if line.startswith("This is an open access"):
            mode_kw = None
            continue
        if line and mode_kw == "id":
            kw_id.append(line)
        elif line and mode_kw == "en":
            kw_en.append(line)

    for el in blocks:
        if el.tag.endswith("}p"):
            txt = "".join(el.itertext()).strip()
            if txt:
                paragraphs_text.append(txt)

    full_body_text = "\n".join("".join(el.itertext()) for el in blocks)

    # Conclusion paragraph check (between IV. Kesimpulan and Ucapan Terima Kasih)
    conc_paras: list[str] = []
    in_conc = False
    conc_has_numpr = False
    for el in blocks:
        if not el.tag.endswith("}p"):
            continue
        txt = "".join(el.itertext()).strip()
        if txt.startswith("IV. Kesimpulan") or txt == "Kesimpulan dan Saran":
            in_conc = True
            continue
        if in_conc and (txt.startswith("Ucapan Terima Kasih") or txt.startswith("Daftar Pustaka")):
            break
        if in_conc and txt:
            conc_paras.append(txt)
            if el.find(".//w:numPr", ns) is not None:
                conc_has_numpr = True

    # Citations check [1]..[22]
    ref_start_idx = next((i for i, p in enumerate(paragraphs_text) if p == "Daftar Pustaka"), len(paragraphs_text))
    body_only = "\n".join(paragraphs_text[:ref_start_idx])
    refs_list = [p for p in paragraphs_text[ref_start_idx + 1 :] if re.match(r"^\[\d+\]", p)]
    cited_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", body_only)})
    ref_nums = [int(re.match(r"^\[(\d+)\]", r).group(1)) for r in refs_list]

    # Recency check (2021-2026)
    recent_2021_plus = 0
    for r in refs_list:
        yrs = [int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", r)]
        if yrs and max(yrs) >= 2021:
            recent_2021_plus += 1

    # BibTeX entry count
    bib_entries = len(re.findall(r"^@\w+\{", bib_path.read_text(encoding="utf-8"), flags=re.M))

    # Cross-check Figures 1-7, Tables 1-4, Equations (1)-(4)
    fig_cited = [i for i in range(1, 8) if f"Gambar {i}" in body_only]
    fig_captions = [i for i in range(1, 8) if any(p.startswith(f"Gambar {i}.") for p in paragraphs_text)]
    tbl_cited = [i for i in range(1, 5) if f"Tabel {i}" in body_only]
    tbl_captions = [i for i in range(1, 5) if any(p.startswith(f"Tabel {i}.") for p in paragraphs_text)]
    eq_cited = [i for i in range(1, 5) if f"Persamaan ({i})" in body_only]

    # Claim-Evidence JSON numeric verification
    expected_tokens = [
        "254.077", "56.745", "59.655.764", "1.150", "1.022.809",
        "25.894.912", "3.263.744", "771.111.086", "4,63", "5,93",
        "1,4023", "1,3921", "4,9814", "5,0652", "1,3873", "1,3895", "7,3502", "7,2369", "4,9583", "14,5844",
        "88,75", "91,25", "0,02227", "0,03042", "0,9320", "0,9001",
        "0,4211", "0,1475", "65,0", "0,00",
        "27,14", "4,01", "31,16", "94,40", "96,33", "97,66", "103,86", "338,45",
        "15,01", "3,39", "2.107", "47", "265", "28,15", "55,3", "59,31", "155,3", "0,377",
    ]
    missing_numbers = [tok for tok in expected_tokens if tok not in full_body_text]

    abs_id_symbols = sorted({c for c in abs_id_text if c in ABSTRACT_FORBIDDEN_SYMBOLS})
    abs_en_symbols = sorted({c for c in abs_en_text if c in ABSTRACT_FORBIDDEN_SYMBOLS})

    return {
        "docx_path": str(docx_path),
        "wordcraft_pages": wordcraft_pages,
        "pages_in_busiti_range_6_12": (6 <= wordcraft_pages <= 12) if wordcraft_pages else None,
        "abstract_id_words": len(abs_id_text.split()),
        "abstract_en_words": len(abs_en_text.split()),
        "abstract_id_forbidden_symbols": abs_id_symbols,
        "abstract_en_forbidden_symbols": abs_en_symbols,
        "keywords_id_count": len(kw_id),
        "keywords_en_count": len(kw_en),
        "conclusion_paragraphs": len(conc_paras),
        "conclusion_has_bullets_or_numbering": conc_has_numpr,
        "native_omml_equations": omath_count,
        "omml_literal_ampersand_count": omml_literal_ampersand_count,
        "equations_cited": eq_cited,
        "figures_captions": fig_captions,
        "figures_cited": fig_cited,
        "embedded_media_files": len(media_files),
        "data_tables_count": len(tables) - 1,
        "tables_captions": tbl_captions,
        "tables_cited": tbl_cited,
        "references_count": len(refs_list),
        "bibtex_entries_count": bib_entries,
        "citations_in_body_match_refs": cited_nums == ref_nums == list(range(1, len(refs_list) + 1)),
        "references_2021_plus_count": recent_2021_plus,
        "references_2021_plus_pct": round(100.0 * recent_2021_plus / max(1, len(refs_list)), 1),
        "missing_expected_json_numbers": missing_numbers,
        "layer_a_suspect_unicode_count": len(all_xml_hits),
        "layer_a_suspect_unicode_sample": all_xml_hits[:10],
        "core_xml_snippet": core_xml[:350],
        "app_xml_snippet": app_xml[:350],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docx", type=Path, default=PAPER_DIR / "manuscript" / "ChordaCraft_BUSITI_v1.docx")
    parser.add_argument("--bib", type=Path, default=PAPER_DIR / "manuscript" / "references.bib")
    parser.add_argument("--pages", type=int, default=None)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--polish-tables", action="store_true")
    parser.add_argument("--sync-headings", action="store_true")
    parser.add_argument("--running-title", type=str, default=None)
    args = parser.parse_args()

    out: dict[str, object] = {}
    if args.clean or args.polish_tables or args.sync_headings:
        out["layer_a_clean"] = clean_docx_layer_a(args.docx, args.running_title, args.polish_tables, args.sync_headings)
    out["audit"] = audit_manuscript(args.docx, args.bib, args.pages)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
