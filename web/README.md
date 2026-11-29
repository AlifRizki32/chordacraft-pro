# ChordaCraft v1 Web Shell

100% Static Serverless SPA untuk Cloudflare Pages (`*.pages.dev`).
- `_headers` menyetel `Cross-Origin-Opener-Policy: same-origin` dan `Cross-Origin-Embedder-Policy: credentialless` untuk mengaktifkan `SharedArrayBuffer` dan multi-thread WASM.
- Bobot ONNX (`harmonia-int8.onnx`, `harmonia-fp16.onnx`, `groove-int8.onnx`, `groove-fp16.onnx`, `models.json`) diambil dari Hugging Face Hub Public Repo (`Jamaludinnnnm/chordacraft-onnx`) dan di-cache secara lokal via Browser Cache API.
- Proyek pengguna disimpan 100% lokal di `IndexedDB` dengan dukungan Export/Import berkas `.json`.
- Batas keamanan hardware mobile: maksimal 8 bar, 1 take, INT8, dan *sliding window* bila melebihi 2.048 token.

*(Implementasi UI penuh akan dibangun pada tahap berikutnya setelah Tahap O1–O5).*
