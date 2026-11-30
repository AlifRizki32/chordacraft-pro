---
name: academic-paper-wordcraft
description: End-to-end academic journal manuscript authoring, verification, and OOXML/WordCraft MCP production workflow. Enforces Claim-Evidence Alignment, 2-Stage Scientific Prose Drafting, 6-Pass Scientific Prose Audit, IEEE/BibTeX citation verification, and Layer A/B Document Hygiene (invisible Unicode & AI metadata cleaning plus editorial prose variation) on Indonesian/English SINTA 2 templates such as BUSITI.
---

# Academic Paper Writing & WordCraft MCP Production Skill

Use this skill whenever drafting, editing, auditing, or formatting a peer-reviewed journal manuscript (e.g., SINTA 2 / BUSITI / IEEE-style `.docx` template) from verified experimental outputs using the **WordCraft MCP** server.

---

## Pillar 1 — Claim-Evidence Alignment & Anti-Hallucination

1. **Single Source of Truth for Metrics:**
   - Every quantitative figure (dataset counts, split totals, parameter counts, GPU hours, throughput, perplexity, ablation deltas, quantization parity, file sizes, browser latency, heap usage) MUST be read directly from immutable/archived experiment reports in `docs/paper/` (JSON, CSV, and `EXPERIMENT_LOG.md`).
   - Before writing any section, build an internal **Evidence Table** mapping each planned claim to its exact file path and JSON key.
   - Never round inconsistently across prose, tables, and figures. Match decimal precision consistently (e.g., 4 decimals for Perplexity, 2 decimals for percentages and MB, integers for ms/counts).
2. **Zero Fabricated Human Evaluations:**
   - NEVER invent Mean Opinion Score (MOS), listening-test participant counts, Likert scores, or survey statistics when no real human study has been executed.
   - Focus the Results section strictly on objective quantitative metrics, controlled ablations, numerical parity, and real system benchmarks; place subjective human listening evaluation honestly under **Limitations** and **Future Work / Saran**.
3. **Zero Fabricated Citations or DOIs:**
   - Every reference MUST be a real, published work verified via web/academic search (exact authors, title, venue/journal, year, pages/article ID, and real DOI or canonical URL).
   - Maintain a synchronized BibTeX file (`docs/paper/manuscript/references.bib`) matching every IEEE citation `[1]`–`[N]` in exact citation order so the author can re-link seamlessly in Zotero or Mendeley.
   - Respect journal recency targets (for BUSITI: minimum 15 references, at least **50% published within the last 5 years**, and self-citation <= 10%).

---

## Pillar 2 — Two-Stage Scientific Prose Drafting

1. **Stage 1 — Evidence-Anchored Structural Outline:**
   - Anchor every subsection to its exact visual/tabular artifact (`Gambar 1`–`Gambar N`, `Tabel 1`–`Tabel M`, `Persamaan (1)`–`(K)`).
   - Map the logical arc: *Problem Gap → Proposed Architecture → Controlled Verification → Honest Trade-offs*.
2. **Stage 2 — Cohesive Flowing Academic Prose:**
   - Convert all bullet points in the body text (`Pendahuluan`, `Metode`, `Hasil dan Pembahasan`, `Kesimpulan dan Saran`) into **cohesive, well-connected academic paragraphs**.
   - Avoid bullet lists inside the main body unless explicitly mandated by the journal template.
   - **Strict Separation of Result vs. Interpretation:** In *Hasil dan Pembahasan*, present exact empirical observations first (referencing the Table/Figure), followed by analytical explanation of *why* the result occurred, architectural trade-offs, and honest system limitations.

---

## Pillar 3 — Six-Pass Scientific Prose Audit

Execute all six sequential passes before finalizing the `.docx`:

1. **Pass 1 — Clutter Removal:** Strip hollow throat-clearing openers (*"Di era digital yang semakin berkembang pesat..."*, *"Seperti yang kita ketahui bersama..."*), filler adverbs, and redundant restatements. Start paragraphs directly with technical substance.
2. **Pass 2 — Academic Voice & Verbs (EYD V):** Use precise, natural formal Indonesian (EYD V) or formal academic English. Prefer active, concrete analytical verbs (*menurunkan*, *menunjukkan*, *mempertahankan*, *mengonfirmasi*) over stiff passive chains; italicize unassimilated foreign terms (*perplexity*, *quantization*, *throughput*, *infill*, *deadlock*).
3. **Pass 3 — Paragraph Architecture:** Ensure every paragraph opens with a clear *topic sentence*, develops one cohesive argument supported by evidence, and closes with a logical bridge to the next paragraph.
4. **Pass 4 — Terminology & Abbreviation Discipline (BUSITI Rule):**
   - Never put abbreviations in the manuscript title.
   - On the **first occurrence in the main body** (even if already introduced in the Abstract), write `Kepanjangan Lengkap (Singkatan)` — e.g., *Recurrent/Transformer*, *Fill-in-the-Middle (FIM)*, *WebAssembly (WASM)*, *Time-To-First-Token (TTFT)* — never reversed.
   - Keep unit notation consistent (`ms`, `MB`, `MiB`, `GB`, `tok/s`, `0.25` / `0,25` consistent with locale convention).
5. **Pass 5 — 100% Numbers, Figures, Tables & Citation Cross-Audit:**
   - Programmatically verify every key number in the `.docx` matches `docs/paper/*.json`.
   - Verify every `Gambar 1..N`, `Tabel 1..M`, and `Persamaan (1)..(K)` is explicitly cited in body prose BEFORE or alongside its appearance.
   - Verify every citation `[1]..[N]` in body text appears in sequential order and matches 1-to-1 with `Daftar Pustaka` and `references.bib`.
6. **Pass 6 — Reviewer Mindset & Desk-Reject Prevention:**
   - Check page count strictly within template bounds (BUSITI: **6–12 pages**, ideal **9–11 pages**).
   - Check Abstract word counts (BUSITI: **150–250 words** ID & EN, target **180–230 words**, **zero mathematical symbols**).
   - Check Conclusion constraints (BUSITI: **at most 2 paragraphs, zero bullet/numbered lists**).
   - Inspect rendered PNGs of every page via WordCraft `render_page` to catch orphan headings, clipped images, broken table borders, or equation misalignment.

---

## Pillar 4 — Document Hygiene & Anti-AI-Marks (Layer A + Layer B)

### Layer A — Deterministic Unicode & OOXML Metadata Cleaning (Mandatory Pre-Finalization)
1. **Service Probe (Optional Local API):** Check if a local watermark-cleaning service is active at `http://127.0.0.1:8765/health`. If reachable, call `/inspect` followed by `/clean`.
2. **Local Deterministic OOXML/Unicode Audit & Cleaner (Always Executed if Service Offline):**
   - Scan every XML text node inside `word/document.xml`, `word/header*.xml`, `word/footer*.xml`, and `docProps/*.xml` of the `.docx` archive for invisible/suspect Unicode characters:
     - Zero-width & joiner characters: `U+200B`, `U+200C`, `U+200D`, `U+2060`, `U+FEFF`
     - Soft hyphen & bidi control marks: `U+00AD`, `U+200E`, `U+200F`, `U+202A`–`U+202E`, `U+2066`–`U+2069`
     - Exotic/non-standard spaces: `U+00A0` (outside deliberate non-breaking contexts), `U+2000`–`U+200A`, `U+202F`, `U+205F`, `U+3000`
     - Variation selectors & tag characters: `U+FE00`–`U+FE0F`, `U+E0000`–`U+E007F`
   - Strip AI/tool generator fingerprints from `docProps/core.xml` and `docProps/app.xml` (`creator`, `lastModifiedBy`, `Application`, custom properties) while preserving valid OOXML schema and document formatting.
   - Verify `0` hidden Unicode characters remain across the entire cleaned `.docx` archive.

### Layer B — Human Editorial Prose Variation Pass
- Perform a dedicated stylistic pass on the completed prose to break repetitive AI discourse markers (*"Selain itu,"*, *"Lebih lanjut,"*, *"Secara keseluruhan,"*, *"Hal ini menunjukkan bahwa..."* repeated back-to-back).
- Vary sentence length, clause ordering, and natural Indonesian scholarly transitions while keeping **100% of numerical values, equations, tables, and citations unchanged**.

---

## Pillar 5 — WordCraft MCP Production Workflow

1. **Preserve the Original Template:** Never overwrite the source journal template. Copy or save into `docs/paper/manuscript/<Title>_v1.docx`.
2. **Leverage Native WordCraft Primitives:**
   - Open the working copy via `wordcraft.open_document`.
   - Preserve header/footer graphics, page margins, CC-BY-SA metadata table (`Table1`), and built-in styles (`Heading1`, `Heading2`, `Heading5`, `Table2`).
   - Insert native **OMML equations** using `insert.equation` (`{"latex": "...", "display": false}`) placed between BUSITI's center and right tab stops (`\t<equation>\t(1)`) — never pasted equation screenshots.
   - Insert 300 DPI `.png` figures via `insert.picture` with explicit printable width (`380–430 pt` for A4 BUSITI) followed by centered `Gambar N.` captions.
   - Insert structured tables via `insert_table` styled to match the template (`Table2` / blue header shading, 8.5–9pt Times New Roman).
3. **Visual Proofreading Loop:**
   - Call `wordcraft.inspect_document` to verify exact page count, word count, block styles, and zero broken elements.
   - Render key/all pages with `wordcraft.render_page` and inspect them visually before final save and Layer A cleaning.
