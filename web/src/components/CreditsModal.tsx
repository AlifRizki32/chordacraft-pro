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
    license: 'CC0 / Public Domain',
    role: 'Training corpus for Harmonia (~25.9M params, 56,745 deduplicated piano scores with zero split leakage and <1% 4-bar memorization guard).',
    url: 'https://zenodo.org/records/14648209',
  },
  {
    name: 'Google Magenta — Groove MIDI Dataset (GMD)',
    license: 'CC-BY 4.0',
    role: 'Training corpus for Groove v1 (~3.3M params, 1,150 human drummer performances mapped to 9 canonical GM drum classes).',
    url: 'https://magenta.tensorflow.org/datasets/groove',
  },
  {
    name: 'Salamander Grand Piano Samples (Alexander Holm)',
    license: 'CC-BY 3.0',
    role: 'Acoustic grand piano velocity samples streamed via Tone.js CDN with offline warm PolySynth fallback.',
    url: 'https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html',
  },
  {
    name: 'ChordaCraft Rust Core (WASM & PyO3)',
    license: 'MIT / Apache-2.0',
    role: 'Deterministic REMI+ codec, constrained grammar engine, chord detector, and expressive MIDI humanizer.',
    url: 'https://github.com/AlifRizki32/chordacraft-pro',
  },
  {
    name: 'ONNX Runtime Web, Tone.js, React & Vite',
    license: 'MIT License',
    role: 'Client-side KV-cache neural inference (INT8 / FP16), Web Audio transport & offline 16-bit WAV export, and 60 FPS studio interface.',
    url: 'https://huggingface.co/Jamaludinnnnm/chordacraft-onnx',
  },
];

export const CreditsModal: React.FC<CreditsModalProps> = ({ open, t, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/35 p-4 backdrop-blur-md"
      onClick={onClose}
    >
      <div
        className="card-3d max-h-[88vh] w-full max-w-2xl overflow-y-auto p-6 text-xs text-slate-700"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-3 border-b border-slate-200/80 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-[#5B5CE6] to-[#8B5CF6] text-white shadow-md">
              <Scale className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-extrabold tracking-tight text-slate-800">
                {t.creditsModalTitle}
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">{t.creditsSubtitle}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-3d-soft rounded-xl p-2 text-slate-500 hover:text-slate-800"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-col gap-2.5">
          {ATTRIBUTIONS.map((item) => (
            <div
              key={item.name}
              className="rounded-2xl border border-slate-200/80 bg-white/90 p-3.5 shadow-xs transition hover:border-indigo-200"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-bold text-slate-800">{item.name}</span>
                <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[10px] font-bold text-emerald-700 ring-1 ring-emerald-200/80">
                  {item.license}
                </span>
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-600">{item.role}</p>
              <a
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-600 hover:text-indigo-800 hover:underline"
              >
                <span>{item.url}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200/80 pt-4">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <ShieldCheck className="h-4 w-4 text-emerald-500" />
            <span>{t.creditsFooterNote}</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn-3d-piano rounded-xl px-5 py-2 text-xs font-bold"
          >
            {t.closeBtn}
          </button>
        </div>
      </div>
    </div>
  );
};
