import React from 'react';
import { ExternalLink, ShieldCheck } from 'lucide-react';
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
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={t.creditsModalTitle} onClick={onClose}>
      <div className="modal-brass-card" onClick={(e) => e.stopPropagation()}>
        <span className="screw tl" />
        <span className="screw tr" />
        <span className="screw bl" />
        <span className="screw br" />

        <div className="mb-3 flex items-start justify-between gap-3 border-b border-[#4a3312]/25 pb-3 pl-2 pr-2">
          <div>
            <h2
              style={{ fontFamily: "'Playfair Display', Georgia, serif" }}
              className="m-0 text-xl font-black text-[#1b1104]"
            >
              {t.creditsModalTitle}
            </h2>
            <p className="mt-1 text-xs font-medium text-[#3f2b0d]">{t.creditsSubtitle}</p>
          </div>
          <button type="button" onClick={onClose} aria-label={t.closeBtn} className="stepper-btn shrink-0">
            ×
          </button>
        </div>

        <div className="flex flex-col gap-2 px-1">
          {ATTRIBUTIONS.map((item) => (
            <div
              key={item.name}
              className="rounded-lg border border-[#4a3312]/30 bg-[#1a1004]/10 p-3 text-xs text-[#211505]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-extrabold">{item.name}</span>
                <span className="rounded bg-[#221606]/90 px-2 py-0.5 font-mono-num text-[10px] font-bold text-[#f5de93]">
                  {item.license}
                </span>
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-[#38250b]">{item.role}</p>
              <a
                href={item.url}
                target="_blank"
                rel="noreferrer"
                className="mt-1 inline-flex items-center gap-1 text-[11px] font-bold text-[#1b1104] underline decoration-[#5c3f16]/60 hover:decoration-[#1b1104]"
              >
                <span>{item.url}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          ))}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#4a3312]/25 px-1 pt-3">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#3f2b0d]">
            <ShieldCheck className="h-4 w-4 shrink-0" />
            <span>{t.creditsFooterNote}</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="pearl-mini-btn active px-4 py-2 text-xs"
          >
            {t.closeBtn}
          </button>
        </div>
      </div>
    </div>
  );
};

export default CreditsModal;
