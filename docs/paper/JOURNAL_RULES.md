# ChordaCraft v1 — Protokol Penulisan Jurnal SINTA 2 (Ringkasan `academic-paper-wordcraft`)

Ringkasan aturan operasional penulisan naskah ilmiah pada template **BUSITI (Buletin Sistem Informasi dan Teknologi Islam)**, merujuk penuh ke skill [SKILL.md](../../.agent/skills/academic-paper-wordcraft/SKILL.md).

## 1. Pilar Integritas Bukti & Anti-Halusinasi
- Seluruh angka wajib bersumber langsung dari berkas terverifikasi di `docs/paper/`:
  - `01_dataset/stage02_summary.json` (PDMX `254.077 -> 56.745`, GMD `1.150`, `overlap = 0`, `200` golden vectors)
  - `02_training_logs/training_convergence_summary.json` & `03_eval_reports/harmonia_stage_reports.json`
  - `03_eval_reports/markov_4gram_baselines.json` (Markov Harmonia `val_ppl 7.3502 / test_ppl 7.2369`; Groove `14.5844 / 13.4941`)
  - `03_eval_reports/groove_v1_audit_report.json` (`val_ppl 4.9583`, `syntax 100%`, `Bar_FILL 100%`)
  - `03_eval_reports/harmonia_ablation_decoding.json` (Mode A vs Mode B, `test_ppl 1.3895`, `chord_adherence 91.25%`, `rep -65%`, `mem 0%`)
  - `04_ablation_and_onnx/onnx_parity_benchmark.json` (INT8 `27.14 MB` + `4.01 MB` = `31.16 MB`, `Top-1 96.33%` / `97.66%`)
  - `06_web_benchmark/browser_benchmark.json` (Cold `14.07s` -> Warm `2.44s`, TTFT `37–226 ms`, `0` error konsol)
- **Larangan Mutlak:** Dilarang mengarang skor survei pendengaran manusia (MOS) atau sitasi/DOI fiktif. Setiap referensi tercatat sinkron di `docs/paper/manuscript/references.bib`.

## 2. Kepatuhan Format Template BUSITI
- **Kertas & Tipografi:** A4 1 kolom, margin `3–2,5–2,5–2,5 cm`, Times New Roman `10pt` spasi tunggal, panjang **6–12 halaman** (target **9–11 halaman**).
- **Judul:** Indonesia `17pt` (tanpa singkatan, tanpa sub-judul, tanpa kata *"studi kasus"*), Inggris `14pt` *italic*.
- **Abstrak (`9pt` TNR):** Indonesia (tegak) & Inggris (*italic*) masing-masing **180–230 kata**, memuat angka kunci tanpa simbol matematika, disertai tepat **5 Kata Kunci** (ID & EN).
- **Singkatan:** Ditulis `Kepanjangan (Singkatan)` pada kemunculan pertama di tubuh naskah meskipun sudah muncul di Abstrak.
- **Persamaan, Gambar & Tabel:** Persamaan native OMML bernomor `(1)`–`(4)` rata kanan via *tab stop*; Gambar 300 DPI (`fig1`–`fig7`) dengan judul di bawah; Tabel dengan judul di atas; seluruhnya dirujuk eksplisit di teks.
- **Kesimpulan dan Saran:** **Maksimal 2 paragraf utuh, tanpa bullet/penomoran**.
- **Daftar Pustaka:** IEEE Style urut nomor sitasi `[1]`–`[N]`, minimal 18–22 referensi nyata dengan **>= 50% terbitan 2021–2026**.

## 3. Audit 6-Pass & Kebersihan Dokumen (Layer A + Layer B)
1. **6-Pass Audit:** (1) Clutter, (2) Voice & EYD V, (3) Paragraph Architecture, (4) Terminology & Abbreviations, (5) 100% Numbers & Citations Cross-Check, (6) Reviewer Desk-Reject Check.
2. **Layer A (Deterministik):** Pindai & bersihkan seluruh karakter Unicode tersembunyi (`U+200B/200C/200D/FEFF/00AD`, *bidi control*, *exotic spaces*) serta metadata generator AI pada `.docx` akhir.
3. **Layer B (Editorial):** Variasikan panjang kalimat, struktur klausa, dan transisi paragraf agar prosa akademik alami tanpa mengubah fakta, angka, rumus, atau sitasi.
