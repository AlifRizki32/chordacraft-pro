import React from 'react';
import { ExternalLink, Scale, ShieldCheck, X } from 'lucide-react';
import { TranslationDict } from '../i18n/translations';

interface CreditsModalProps {
  open: boolean;
  t: TranslationDict;
  onClose: () => void;
}

const ATTRIBUTIONS = [
  {
    name: 'PDMX — Public Domain MusicXML Dataset',
    license: 'CC0 / Public Domain Dedication',
    role: 'Training corpus for Harmonia (~25.9M params, 56,745 deduplicated piano scores with zero split leakage and <1% 4-bar memorization guard).',
    url: 'https://zenodo.org/records/14648209',
  },
  {
    name: 'Google Magenta — Groove MIDI Dataset (GMD)',
    license: 'Creative Commons Attribution 4.0 (CC-BY 4.0)',
    role: 'Training corpus for Groove v1 (~3.3M params, 1,150 human drummer performances mapped to 9 canonical GM drum classes).',
    url: 'https://magenta.tensorflow.org/datasets/groove',
  },
  {
    name: 'Salamander Grand Piano Samples (Alexander Holm)',
    license: 'Creative Commons Attribution 3.0 (CC-BY 3.0)',
    role: 'Acoustic grand piano velocity samples streamed via Tone.js CDN with offline warm PolySynth fallback.',
    url: 'https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html',
  },
  {
    name: 'ChordaCraft Rust Core (`chordacraft-core` WASM & PyO3)',
    license: 'MIT OR Apache-2.0',
    role: 'Deterministic REMI+ codec, constrained grammar engine (`WasmGrammarSampler` & `WasmGrooveSampler`), chord detector, and expressive MIDI humanizer.',
    url: 'https://github.com/AlifRizki32/chordacraft-pro',
  },
  {
    name: 'ONNX Runtime Web, Tone.js, React & Vite',
    license: 'MIT License',
    role: 'Client-side KV-cache neural inference (`int8` / `fp16`), Web Audio transport & offline 16-bit WAV bounce, and 60 FPS studio interface.',
    url: 'https://huggingface.co/Jamaludinnnnm/chordacraft-onnx',
  },
];

export const CreditsModal: React.FC<CreditsModalProps> = ({ open, t, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="max-h-[88vh] w-full max-w-2xl overflow-y-auto rounded-xl border border-slate-700 bg-[#131926] p-5 text-xs text-slate-200 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-start justify-between gap-3 border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400">
              <Scale className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white">{t.creditsModalTitle}</h2>
              <p className="mt-0.5 text-[11px] text-slate-400">{t.creditsSubtitle}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md border border-slate-700 bg-[#192132] p-1.5 text-slate-300 hover:border-slate-500 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-col gap-2.5">
          {ATTRIBUTIONS.map((item) => (
            <div
              key={item.name}
              className="rounded-lg border border-slate-800 bg-[#0d121d] p-3 transition hover:border-slate-700"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-slate-100">{item.name}</span>
                <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                  {item.license}
                </span>
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{item.role}</p>
              <a
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-sky-400 hover:text-sky-300"
              >
                <span>{item.url}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          ))}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-3">
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>Zero server telemetry · Projects stored locally in IndexedDB</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-sky-500 px-4 py-1.5 text-xs font-bold text-slate-950 hover:bg-sky-400"
          >
            {t.closeBtn}
          </button>
        </div>
      </div>
    </div>
  );
};
