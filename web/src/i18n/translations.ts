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
    brandSubtitle: 'Studio Musik Interaktif',
    eyebrow: 'RUST WASM / ONNX EDGE STUDIO',
    chordStripLabel: 'PROGRESI AKOR (KLIK UBIN UNTUK UBAH)',
    plateTempo: 'TEMPO & BIRAMA',
    plateKey: 'KUNCI / KEY',
    changeKey: 'Ganti Mode',
    deckTitle: 'PIANO ROLL & DEK DRUM 9-JALUR',
    sideALabel: 'CHORDACRAFT · SIDE A',
    cacheVerified: 'SHA-256 Terverifikasi',
    presetVibe: 'Preset Vibe…',
    projectMenu: 'Proyek & Ekspor',
    importMidi: 'Impor MIDI (.mid)',
    exportMid: 'Ekspor MIDI (.mid)',
    exportWav: 'Ekspor Audio (.wav)',
    exportWavBusy: 'Merender WAV…',
    saveJson: 'Simpan Proyek (.json)',
    loadJson: 'Buka Proyek (.json)',
    play: 'Putar',
    pause: 'Jeda',
    stopTitle: 'Berhenti & Kembali ke Awal',
    loopTitle: 'Ulangi Putaran (Loop)',
    clickLabel: 'Metronom',
    undoTitle: 'Urungkan (Ctrl+Z)',
    redoTitle: 'Ulangi (Ctrl+Y)',
    creditsBtn: 'Kredit',
    creditsFullTitle: 'Kredit & Lisensi',
    togglePanelShow: 'Buka Panel Kreasi',
    togglePanelHide: 'Tutup Panel Kreasi',

    statusOfflineReady: 'AI Siap Offline',
    statusCdnReady: 'AI Siap Unduh',
    statusDownloading: 'Mengunduh',
    statusProcessing: 'Memproses…',

    enginePopoverTitle: 'Mesin AI & Cache Lokal',
    enginePopoverSub: 'Model berjalan 100% langsung di browser Anda',
    int8Title: 'INT8 Cepat',
    int8Sub: '31,2 MiB · Ringan & Cepat',
    fp16Title: 'FP16 Presisi Tinggi',
    fp16WebGpu: '57,1 MiB · WebGPU Aktif',
    fp16Wasm: '57,1 MiB · RAM Lebih Besar',
    readyOffline: 'Tersimpan Offline',
    downloadAndCache: 'Unduh & Simpan Cache',
    clearCacheBtn: 'Bersihkan Cache',
    cacheUsedLabel: 'Cache Terpakai',
    loadModeCold: 'Unduh CDN',
    loadModeWarm: 'Muat Instan Cache',
    loadModeMemory: 'Sesi Memori Aktif',

    step1Title: '1. Pilih Aksi',
    step2Title: '2. Atur Rasa Musik',
    modes: {
      chords_to_piano: {
        label: 'Buat Piano',
        cta: 'Buat Piano',
        desc: 'Susun iringan dan melodi piano yang mengikuti jalur akor di atas piano roll.',
        tooltip: 'Menyusun iringan piano polifonik dari jalur akor per bar',
      },
      continue: {
        label: 'Lanjutkan',
        cta: 'Lanjutkan Melodi',
        desc: 'Teruskan permainan piano yang sudah ada beberapa bar ke depan secara alami.',
        tooltip: 'Melanjutkan motif piano saat ini 4 hingga 8 bar ke depan',
      },
      infill: {
        label: 'Isi Celah',
        cta: 'Isi Bagian Kosong',
        desc: 'Isi ulang bar tengah yang dipilih agar tersambung mulus dengan bagian kiri dan kanan.',
        tooltip: 'Fill-in-the-Middle (FIM): menambal rentang bar terpilih secara mulus',
      },
      add_groove: {
        label: 'Tambah Drum',
        cta: 'Tambah Drum',
        desc: 'Buat ketukan drum 9 instrumen yang selaras dengan tempo dan transisi fill akhir.',
        tooltip: 'Menghasilkan pola groove drum sinkron BPM beserta variasi fill',
      },
    },
    barsToAppend: 'Tambahan Panjang',
    targetLength: 'Panjang Target',
    barsUnit: 'Bar',
    infillSpan: 'Rentang Bar Terpilih',
    startBar: 'Dari Bar',
    endBar: 'Sampai Bar',
    noteDensity: 'Keramaian Not',
    densityLevels: ['Sederhana', 'Seimbang', 'Kaya', 'Padat'],
    densityTooltip: 'Mengatur seberapa rapat dan penuh permainan not piano di setiap bar',
    grooveStyle: 'Gaya Drum',
    grooveFillToggle: 'Tambahkan Drum Fill',
    grooveFillTooltip: 'Menambahkan variasi ketukan transisi di bar terakhir',
    advancedSettings: 'Pengaturan Lanjutan',
    chordGuidance: 'Panduan Akor (λ)',
    chordGuidanceHint: 'Semakin tinggi, not semakin ketat mengikuti akor aktif.',
    temperature: 'Temperatur Kreativitas',
    temperatureHint: 'Nilai 0,70–0,80 terasa paling seimbang dan musikal.',
    cancelBtn: 'Batalkan',
    autoDetectChords: 'Deteksi Akor dari Not',

    mixerTitle: 'Mixer Instrumen',
    pianoTrack: 'Piano',
    drumsTrack: 'Drum',
    voiceGrand: 'Grand Piano',
    voiceSynth: 'Warm Synth',
    clearPianoTitle: 'Bersihkan Semua Not Piano',
    clearDrumsTitle: 'Bersihkan Semua Ketukan Drum',

    quickStartText:
      'Cara cepat: 1. Klik ubin akor → 2. Klik Buat Piano → 3. Tekan Spasi untuk memutar',
    dismissHint: 'Tutup panduan',
    pianoRollTitle: 'Piano Roll',
    drumDeckTitle: 'Groove Drum Deck',
    zoomIn: 'Perbesar Tampilan',
    zoomOut: 'Perkecil Tampilan',
    editChordTitle: 'Pilih Akor — Bar',
    setNoChord: 'Tanpa Akor',
    noChord: '—',
    pickInfill: 'Pilih',
    fillBadge: 'FILL',
    normalBar: 'Normal',
    canvasHint:
      'Klik grid untuk tambah not · Geser untuk pindah · Tarik ujung kanan untuk durasi · Klik-kanan/Del hapus',

    telemetryTitle: 'Info Performa Terakhir',
    ttft: 'Respon Awal',
    speed: 'Kecepatan',
    tokens: 'Token',
    barsDone: 'Bar',
    sessionLoad: 'Muat Sesi',

    phases: {
      checking_cache: 'Memeriksa penyimpanan lokal…',
      downloading: 'Mengunduh model…',
      verifying_sha256: 'Memverifikasi integritas…',
      compiling_session: 'Menyiapkan mesin audio AI…',
      ready: 'Siap digunakan',
    },

    creditsModalTitle: 'Kredit, Dataset Terbuka & Lisensi',
    creditsSubtitle:
      'ChordaCraft berjalan sepenuhnya di browser Anda tanpa biaya server, didukung oleh riset terbuka dan pustaka sumber terbuka.',
    creditsFooterNote: 'Proyek disimpan lokal di browser (IndexedDB) · Privasi terjaga',
    closeBtn: 'Tutup (Esc)',
  },
  en: {
    brandSubtitle: 'Interactive Music Studio',
    eyebrow: 'RUST WASM / ONNX EDGE STUDIO',
    chordStripLabel: 'CHORD PROGRESSION (CLICK KEYCAP TO EDIT)',
    plateTempo: 'TEMPO & METER',
    plateKey: 'KEY SIGNATURE',
    changeKey: 'Toggle Mode',
    deckTitle: 'PIANO ROLL & 9-LANE DRUM DECK',
    sideALabel: 'CHORDACRAFT · SIDE A',
    cacheVerified: 'SHA-256 Verified',
    presetVibe: 'Preset Vibe…',
    projectMenu: 'Project & Export',
    importMidi: 'Import MIDI (.mid)',
    exportMid: 'Export MIDI (.mid)',
    exportWav: 'Export Audio (.wav)',
    exportWavBusy: 'Rendering WAV…',
    saveJson: 'Save Project (.json)',
    loadJson: 'Open Project (.json)',
    play: 'Play',
    pause: 'Pause',
    stopTitle: 'Stop & Rewind',
    loopTitle: 'Toggle Loop',
    clickLabel: 'Metronome',
    undoTitle: 'Undo (Ctrl+Z)',
    redoTitle: 'Redo (Ctrl+Y)',
    creditsBtn: 'Credits',
    creditsFullTitle: 'Credits & Licenses',
    togglePanelShow: 'Show Creation Panel',
    togglePanelHide: 'Hide Creation Panel',

    statusOfflineReady: 'AI Ready Offline',
    statusCdnReady: 'AI Ready to Fetch',
    statusDownloading: 'Downloading',
    statusProcessing: 'Composing…',

    enginePopoverTitle: 'AI Engine & Local Cache',
    enginePopoverSub: 'Models run 100% locally inside your browser',
    int8Title: 'INT8 Fast',
    int8Sub: '31.2 MiB · Fast & Light',
    fp16Title: 'FP16 High Precision',
    fp16WebGpu: '57.1 MiB · WebGPU Active',
    fp16Wasm: '57.1 MiB · Higher RAM',
    readyOffline: 'Saved Offline',
    downloadAndCache: 'Download & Cache',
    clearCacheBtn: 'Clear Cache',
    cacheUsedLabel: 'Cache Used',
    loadModeCold: 'CDN Fetch',
    loadModeWarm: 'Instant Cache Hit',
    loadModeMemory: 'Active Memory Session',

    step1Title: '1. Choose Action',
    step2Title: '2. Shape the Feel',
    modes: {
      chords_to_piano: {
        label: 'Chords → Piano',
        cta: 'Create Piano',
        desc: 'Compose expressive piano chords and melody following the chord tiles above.',
        tooltip: 'Generate polyphonic piano accompaniment from the bar chord track',
      },
      continue: {
        label: 'Continue',
        cta: 'Continue Melody',
        desc: 'Extend your current piano arrangement smoothly for 4 or 8 new bars.',
        tooltip: 'Continue the existing piano motif forward naturally',
      },
      infill: {
        label: 'Fill Gap',
        cta: 'Fill Selected Gap',
        desc: 'Rewrite selected middle bars so they bridge seamlessly between left and right.',
        tooltip: 'Fill-in-the-Middle (FIM): seamlessly regenerate selected bars',
      },
      add_groove: {
        label: 'Add Groove',
        cta: 'Add Groove',
        desc: 'Generate a tight 9-piece drum groove locked to your tempo with an ending fill.',
        tooltip: 'Generate synced 9-piece drum pattern with optional ending fill',
      },
    },
    barsToAppend: 'Bars to Add',
    targetLength: 'Target Length',
    barsUnit: 'Bars',
    infillSpan: 'Selected Bar Range',
    startBar: 'Start Bar',
    endBar: 'End Bar',
    noteDensity: 'Note Activity',
    densityLevels: ['Sparse', 'Balanced', 'Rich', 'Dense'],
    densityTooltip: 'Controls how busy and layered the piano playing feels per bar',
    grooveStyle: 'Drum Style',
    grooveFillToggle: 'Add Drum Fill',
    grooveFillTooltip: 'Adds an expressive drum fill transition on the final bar',
    advancedSettings: 'Advanced Settings',
    chordGuidance: 'Chord Guidance (λ)',
    chordGuidanceHint: 'Higher values keep notes closer to the active chord.',
    temperature: 'Creativity Temperature',
    temperatureHint: 'Values between 0.70–0.80 feel most balanced and musical.',
    cancelBtn: 'Cancel',
    autoDetectChords: 'Detect Chords from Notes',

    mixerTitle: 'Instrument Mixer',
    pianoTrack: 'Piano',
    drumsTrack: 'Drums',
    voiceGrand: 'Grand Piano',
    voiceSynth: 'Warm Synth',
    clearPianoTitle: 'Clear All Piano Notes',
    clearDrumsTitle: 'Clear All Drum Hits',

    quickStartText:
      'Quick start: 1. Click a chord tile → 2. Click Chords → Piano → 3. Press Space to play',
    dismissHint: 'Dismiss guide',
    pianoRollTitle: 'Piano Roll',
    drumDeckTitle: 'Drum Groove Deck',
    zoomIn: 'Zoom In',
    zoomOut: 'Zoom Out',
    editChordTitle: 'Pick Chord — Bar',
    setNoChord: 'No Chord',
    noChord: '—',
    pickInfill: 'Pick',
    fillBadge: 'FILL',
    normalBar: 'Normal',
    canvasHint:
      'Click grid to add · Drag to move · Drag right edge to resize · Right-click/Del to erase',

    telemetryTitle: 'Last Run Performance',
    ttft: 'First Note',
    speed: 'Speed',
    tokens: 'Tokens',
    barsDone: 'Bars',
    sessionLoad: 'Session Load',

    phases: {
      checking_cache: 'Checking local cache…',
      downloading: 'Downloading model…',
      verifying_sha256: 'Verifying integrity…',
      compiling_session: 'Preparing AI engine…',
      ready: 'Ready',
    },

    creditsModalTitle: 'Credits, Open Datasets & Licenses',
    creditsSubtitle:
      'ChordaCraft runs 100% locally in your browser at zero server cost, powered by open datasets and open-source software.',
    creditsFooterNote: 'Projects auto-saved locally in IndexedDB · Zero tracking',
    closeBtn: 'Close (Esc)',
  },
};

export type TranslationDict = (typeof TRANSLATIONS)['id'];
