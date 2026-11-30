export type Lang = 'id' | 'en';

const STORAGE_KEY = 'chordacraft-lang';

export function getInitialLang(): Lang {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'id' || saved === 'en') return saved;
  } catch {
    // ignore
  }
  return 'id';
}

export function persistLang(lang: Lang): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // ignore
  }
}

export const TRANSLATIONS = {
  id: {
    localBadge: 'v1 · 100% Lokal',
    loadPreset: 'Pilih Preset Awal…',
    play: 'Putar',
    pause: 'Jeda',
    stopTitle: 'Berhenti & Kembali ke Awal',
    loopTitle: 'Ulangi Putaran (Loop)',
    clickLabel: 'Metronom',
    undoTitle: 'Urungkan (Ctrl+Z)',
    redoTitle: 'Ulangi (Ctrl+Y)',
    importMidi: 'Impor MIDI',
    exportMid: '.MID',
    exportWav: '.WAV',
    saveJson: 'Simpan',
    loadJson: 'Buka',
    creditsBtn: 'Kredit & Lisensi',
    togglePanelShow: 'Buka Panel AI',
    togglePanelHide: 'Tutup Panel AI',

    runtimeTitle: 'Runtime AI & Cache',
    cachedBadge: 'Tersimpan di Cache',
    cdnBadge: 'Siap Unduh CDN',
    int8Title: 'INT8 Cepat',
    int8Sub: '31.2 MB · Semua Perangkat',
    fp16Title: 'FP16 Presisi Tinggi',
    fp16WebGpu: '54.4 MB · WebGPU Aktif',
    fp16Wasm: '54.4 MB · WASM RAM Besar',
    readyOffline: 'Siap Offline (Cache Hit)',
    downloadAndCache: 'Unduh & Simpan Cache',
    clearCacheTitle: 'Hapus Cache Model ONNX & Runtime',
    cacheUsedLabel: 'Cache Terpakai',
    loadModeCold: 'Unduh Dingin CDN',
    loadModeWarm: 'Muat Instan Cache',
    loadModeMemory: 'Sesi Memori Aktif',

    aiModeHeader: 'Mode Generasi AI',
    modes: {
      chords_to_piano: {
        label: 'Chords → Piano',
        desc: 'Susun iringan & melodi piano polifonik dari jalur akor',
      },
      continue: {
        label: 'Lanjutkan',
        desc: 'Teruskan permainan piano 4–8 bar ke depan secara musikal',
      },
      infill: {
        label: 'Infill (FIM)',
        desc: 'Tambal bar tengah terpilih agar menyambung mulus kiri-kanan',
      },
      add_groove: {
        label: 'Tambah Drum',
        desc: 'Buat pola drum 9 instrumen + variasi fill sinkron BPM',
      },
    },
    barsToAppend: 'Bar Ditambahkan',
    targetLength: 'Panjang Target',
    barsUnit: 'Bar',
    infillSpan: 'Rentang Bar Infill',
    startBar: 'Bar Awal',
    endBar: 'Bar Akhir',
    noteDensity: 'Kerapatan Not (Density)',
    densityLevels: ['Jarang', 'Seimbang', 'Kaya', 'Padat'],
    densityTooltip: 'Mengatur jumlah rata-rata not per bar (Density_1 s/d Density_4)',
    chordGuidance: 'Panduan Akor (λ)',
    chordGuidanceTooltip: 'Penalti logit lembut terhadap nada di luar akor aktif (default Mode B = 1.8)',
    grooveStyle: 'Gaya Drum (Groove Style)',
    grooveFillBar: 'Posisi Bar Fill (Bar_FILL)',
    grooveFillTooltip: 'Menentukan bar mana yang memainkan variasi transisi drum fill',
    noFillBar: 'Tanpa Fill Bar',
    finalFillSuffix: '(Fill Akhir)',
    temperature: 'Temperatur Sampling',
    temperatureTooltip: 'Kreativitas variasi nada (0.70–0.80 paling stabil secara harmonik)',
    generateBtn: 'Generate',
    cancelBtn: 'Batalkan Generasi',
    autoDetectChords: 'Deteksi Akor Otomatis (Rust WASM)',

    telemetryTitle: 'Telemetri KV-Cache',
    ttft: 'TTFT',
    speed: 'Kecepatan',
    tokens: 'Token',
    barsDone: 'Bar Selesai',
    sessionLoad: 'Muat Sesi',

    phases: {
      checking_cache: 'Memeriksa Cache API…',
      downloading: 'Mengunduh dari CDN…',
      verifying_sha256: 'Memverifikasi SHA-256…',
      compiling_session: 'Kompilasi Sesi WASM…',
      ready: 'Siap',
    },

    pianoTrack: 'PIANO',
    drumsTrack: 'DRUM',
    clearPianoTitle: 'Bersihkan Not Piano',
    clearDrumsTitle: 'Bersihkan Ketukan Drum',
    canvasHint:
      'Klik grid untuk tambah not · Geser untuk pindah · Tarik tepi kanan untuk durasi · Klik-kanan/Del hapus · Space Putar · Ctrl+Z/Y Undo/Redo',
    editChordTitle: 'Ubah Akor — Bar',
    setNoChord: 'Tanpa Akor (Chord_N)',
    noChord: 'Tanpa Akor',
    pickInfill: 'Pilih',
    normalBar: 'Normal',

    creditsModalTitle: 'Kredit, Dataset Terbuka & Lisensi Legal',
    creditsSubtitle:
      'ChordaCraft Studio v1 berjalan 100% gratis di sisi klien (browser WASM + Cache API) tanpa server inferensi berbayar.',
    closeBtn: 'Tutup (Esc)',
  },
  en: {
    localBadge: 'v1 · 100% Local',
    loadPreset: 'Load Starter Preset…',
    play: 'Play',
    pause: 'Pause',
    stopTitle: 'Stop & Rewind',
    loopTitle: 'Toggle Loop',
    clickLabel: 'Click',
    undoTitle: 'Undo (Ctrl+Z)',
    redoTitle: 'Redo (Ctrl+Y)',
    importMidi: 'Import MIDI',
    exportMid: '.MID',
    exportWav: '.WAV',
    saveJson: 'Save',
    loadJson: 'Load',
    creditsBtn: 'Credits & Licenses',
    togglePanelShow: 'Show AI Panel',
    togglePanelHide: 'Hide AI Panel',

    runtimeTitle: 'AI Runtime & Cache',
    cachedBadge: 'Cached Locally',
    cdnBadge: 'CDN Ready',
    int8Title: 'INT8 Fast',
    int8Sub: '31.2 MB · All Devices',
    fp16Title: 'FP16 High',
    fp16WebGpu: '54.4 MB · WebGPU OK',
    fp16Wasm: '54.4 MB · High-RAM WASM',
    readyOffline: 'Ready Offline (Cache Hit)',
    downloadAndCache: 'Download & Cache',
    clearCacheTitle: 'Clear Cached ONNX Models & Runtime',
    cacheUsedLabel: 'Cache Used',
    loadModeCold: 'Cold CDN Download',
    loadModeWarm: 'Instant Cache Hit',
    loadModeMemory: 'In-Memory Session',

    aiModeHeader: 'AI Generation Mode',
    modes: {
      chords_to_piano: {
        label: 'Chords → Piano',
        desc: 'Compose polyphonic piano voicings from the chord track',
      },
      continue: {
        label: 'Continue',
        desc: 'Extend existing piano performance 4–8 bars forward',
      },
      infill: {
        label: 'Infill (FIM)',
        desc: 'Seamlessly bridge selected middle bars between prefix & suffix',
      },
      add_groove: {
        label: 'Add Groove',
        desc: 'Generate synced 9-piece drums + Bar_FILL transitions',
      },
    },
    barsToAppend: 'Bars to Append',
    targetLength: 'Target Length',
    barsUnit: 'Bars',
    infillSpan: 'Selected Infill Span',
    startBar: 'Start Bar',
    endBar: 'End Bar',
    noteDensity: 'Note Density',
    densityLevels: ['Sparse', 'Balanced', 'Rich', 'Dense'],
    densityTooltip: 'Controls target notes per bar (Density_1 through Density_4)',
    chordGuidance: 'Chord Guidance (λ)',
    chordGuidanceTooltip: 'Soft logit penalty against non-chord tones (Mode B default = 1.8)',
    grooveStyle: 'Groove Drum Style',
    grooveFillBar: 'Drum Fill Bar (Bar_FILL)',
    grooveFillTooltip: 'Selects which bar triggers a drum fill transition',
    noFillBar: 'No Fill Bar',
    finalFillSuffix: '(Final Fill)',
    temperature: 'Sampling Temperature',
    temperatureTooltip: 'Controls harmonic & rhythmic variation (0.70–0.80 recommended)',
    generateBtn: 'Generate',
    cancelBtn: 'Cancel Generation',
    autoDetectChords: 'Auto-Detect Chords (Rust WASM)',

    telemetryTitle: 'KV-Cache Telemetry',
    ttft: 'TTFT',
    speed: 'Speed',
    tokens: 'Tokens',
    barsDone: 'Bars Done',
    sessionLoad: 'Session Load',

    phases: {
      checking_cache: 'Checking Cache API…',
      downloading: 'Downloading from CDN…',
      verifying_sha256: 'Verifying SHA-256…',
      compiling_session: 'Compiling WASM Session…',
      ready: 'Ready',
    },

    pianoTrack: 'PIANO',
    drumsTrack: 'DRUMS',
    clearPianoTitle: 'Clear Piano Notes',
    clearDrumsTitle: 'Clear Drum Hits',
    canvasHint:
      'Click grid to add · Drag to move · Drag right edge to resize · Right-click/Del erase · Space Play · Ctrl+Z/Y Undo/Redo',
    editChordTitle: 'Edit Chord — Bar',
    setNoChord: 'Set No Chord (Chord_N)',
    noChord: 'No Chord',
    pickInfill: 'Pick',
    normalBar: 'Normal',

    creditsModalTitle: 'Credits, Open Datasets & Legal Licenses',
    creditsSubtitle:
      'ChordaCraft Studio v1 runs 100% free client-side in your browser (Rust WASM + ONNX Runtime Web + Cache API) with zero server inference fees.',
    closeBtn: 'Close (Esc)',
  },
};

export type TranslationDict = (typeof TRANSLATIONS)['id'];
