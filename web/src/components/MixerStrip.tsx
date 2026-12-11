import React from 'react';
import { Trash2 } from 'lucide-react';
import { PianoVoicePreference } from '../audio/audioEngine';
import { TranslationDict } from '../i18n/translations';
import { MixerState } from '../types/music';

interface MixerStripProps {
  t: TranslationDict;
  mixer: MixerState;
  pianoVoicePref: PianoVoicePreference;
  onChangeMixer: (mixer: MixerState) => void;
  onChangePianoVoice: (pref: PianoVoicePreference) => void;
  onClearPiano: () => void;
  onClearDrums: () => void;
}

function dbToSliderPct(db: number): string {
  const pct = Math.max(0, Math.min(100, ((db + 24) / 30) * 100));
  return `${pct.toFixed(1)}%`;
}

function formatDb(db: number): string {
  if (db <= -24) return '-∞ dB';
  return `${db > 0 ? `+${db}` : db} dB`;
}

export const MixerStrip: React.FC<MixerStripProps> = React.memo(
  ({ t, mixer, pianoVoicePref, onChangeMixer, onChangePianoVoice, onClearPiano, onClearDrums }) => {
    return (
      <aside className="mixer-strip">
        <div className="mixer-heading">{t.mixerTitle}</div>

        {/* Piano Channel */}
        <div className="mixer-channel">
          <div className="channel-top">
            <span className="channel-name">{t.pianoTrack}</span>
            <div className="ms-btns">
              <button
                type="button"
                aria-label="Mute Piano"
                onClick={() => onChangeMixer({ ...mixer, pianoMuted: !mixer.pianoMuted })}
                className={`ms-btn ${mixer.pianoMuted ? 'active-mute' : ''}`}
              >
                M
              </button>
              <button
                type="button"
                aria-label="Solo Piano"
                onClick={() => onChangeMixer({ ...mixer, pianoSolo: !mixer.pianoSolo })}
                className={`ms-btn ${mixer.pianoSolo ? 'active-solo' : ''}`}
              >
                S
              </button>
              <button
                type="button"
                onClick={onClearPiano}
                title={t.clearPianoTitle}
                aria-label={t.clearPianoTitle}
                className="ms-btn hover:text-[#f87171]"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          </div>

          <div className="fader-box">
            <input
              type="range"
              aria-label="Piano Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.pianoVolumeDb}
              style={{ '--val': dbToSliderPct(mixer.pianoVolumeDb) } as React.CSSProperties}
              onChange={(e) => onChangeMixer({ ...mixer, pianoVolumeDb: Number(e.target.value) })}
              className="brass-fader"
            />
            <div className="fader-ticks">
              <span>-∞</span>
              <span>-12</span>
              <span>-6</span>
              <span>0 dB</span>
            </div>
          </div>

          <div className="channel-foot">
            <div className="inline-flex overflow-hidden rounded border border-[#6b4822] bg-[#0e0603]">
              <button
                type="button"
                onClick={() => onChangePianoVoice('grand')}
                className={`px-1.5 py-0.5 text-[9.5px] font-bold transition ${
                  pianoVoicePref === 'grand' ? 'bg-[#c9a043] text-[#1c1204]' : 'text-[#b7a180]'
                }`}
              >
                {t.voiceGrand}
              </button>
              <button
                type="button"
                onClick={() => onChangePianoVoice('synth')}
                className={`px-1.5 py-0.5 text-[9.5px] font-bold transition ${
                  pianoVoicePref === 'synth' ? 'bg-[#c9a043] text-[#1c1204]' : 'text-[#b7a180]'
                }`}
              >
                {t.voiceSynth}
              </button>
            </div>
            <span>{formatDb(mixer.pianoVolumeDb)}</span>
          </div>
        </div>

        {/* Drum Channel */}
        <div className="mixer-channel">
          <div className="channel-top">
            <span className="channel-name">{t.drumsTrack}</span>
            <div className="ms-btns">
              <button
                type="button"
                aria-label="Mute Drums"
                onClick={() => onChangeMixer({ ...mixer, drumsMuted: !mixer.drumsMuted })}
                className={`ms-btn ${mixer.drumsMuted ? 'active-mute' : ''}`}
              >
                M
              </button>
              <button
                type="button"
                aria-label="Solo Drums"
                onClick={() => onChangeMixer({ ...mixer, drumsSolo: !mixer.drumsSolo })}
                className={`ms-btn ${mixer.drumsSolo ? 'active-solo' : ''}`}
              >
                S
              </button>
              <button
                type="button"
                onClick={onClearDrums}
                title={t.clearDrumsTitle}
                aria-label={t.clearDrumsTitle}
                className="ms-btn hover:text-[#f87171]"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          </div>

          <div className="fader-box">
            <input
              type="range"
              aria-label="Drums Volume"
              min={-24}
              max={6}
              step={1}
              value={mixer.drumsVolumeDb}
              style={{ '--val': dbToSliderPct(mixer.drumsVolumeDb) } as React.CSSProperties}
              onChange={(e) => onChangeMixer({ ...mixer, drumsVolumeDb: Number(e.target.value) })}
              className="brass-fader"
            />
            <div className="fader-ticks">
              <span>-∞</span>
              <span>-12</span>
              <span>-6</span>
              <span>0 dB</span>
            </div>
          </div>

          <div className="channel-foot">
            <span>GM 9-Kit</span>
            <span>{formatDb(mixer.drumsVolumeDb)}</span>
          </div>
        </div>
      </aside>
    );
  },
);

MixerStrip.displayName = 'MixerStrip';
