import * as Tone from 'tone';
import { groovePositionsPerBar, harmoniaPositionsPerBar } from '../data/presets';
import { DrumPiece, MixerState, PianoPiece } from '../types/music';

export type PianoSourceKind = 'loading' | 'Salamander Grand' | 'Warm Synth';
export type PianoVoicePreference = 'grand' | 'synth';

const SALAMANDER_BASE = 'https://tonejs.github.io/audio/salamander/';
const SALAMANDER_URLS: Record<string, string> = {
  A0: 'A0.mp3',
  C1: 'C1.mp3',
  'F#1': 'Fs1.mp3',
  C2: 'C2.mp3',
  'F#2': 'Fs2.mp3',
  C3: 'C3.mp3',
  'F#3': 'Fs3.mp3',
  C4: 'C4.mp3',
  'F#4': 'Fs4.mp3',
  C5: 'C5.mp3',
  'F#5': 'Fs5.mp3',
  C6: 'C6.mp3',
  C7: 'C7.mp3',
};

function midiToNoteName(midi: number): string {
  return Tone.Frequency(midi, 'midi').toNote();
}

export function barDurationSeconds(timeSigStr: string, bpm: number): number {
  const safeBpm = Math.max(40, Math.min(220, bpm || 120));
  const beatsPerBar = timeSigStr === '3/4' || timeSigStr === '6/8' ? 3 : 4;
  return beatsPerBar * (60 / safeBpm);
}

interface DrumVoices {
  kick: Tone.MembraneSynth;
  snare: Tone.NoiseSynth;
  snareBody: Tone.MembraneSynth;
  chh: Tone.MetalSynth;
  ohh: Tone.MetalSynth;
  hiTom: Tone.MembraneSynth;
  midTom: Tone.MembraneSynth;
  lowTom: Tone.MembraneSynth;
  crash: Tone.MetalSynth;
  ride: Tone.MetalSynth;
  dispose: () => void;
}

function createDrumKit(dest: Tone.ToneAudioNode): DrumVoices {
  const kick = new Tone.MembraneSynth({
    pitchDecay: 0.045,
    octaves: 6,
    oscillator: { type: 'sine' },
    envelope: { attack: 0.002, decay: 0.28, sustain: 0.01, release: 0.2 },
  }).connect(dest);

  const snareFilter = new Tone.Filter(1800, 'highpass').connect(dest);
  const snare = new Tone.NoiseSynth({
    noise: { type: 'white' },
    envelope: { attack: 0.002, decay: 0.14, sustain: 0, release: 0.06 },
  }).connect(snareFilter);
  const snareBody = new Tone.MembraneSynth({
    pitchDecay: 0.02,
    octaves: 3,
    envelope: { attack: 0.002, decay: 0.1, sustain: 0, release: 0.05 },
  }).connect(dest);

  const chh = new Tone.MetalSynth({
    harmonicity: 5.1,
    modulationIndex: 32,
    resonance: 4000,
    octaves: 1.5,
    envelope: { attack: 0.001, decay: 0.06, release: 0.02 },
  }).connect(dest);
  chh.volume.value = -10;

  const ohh = new Tone.MetalSynth({
    harmonicity: 5.1,
    modulationIndex: 32,
    resonance: 3800,
    octaves: 1.5,
    envelope: { attack: 0.001, decay: 0.34, release: 0.08 },
  }).connect(dest);
  ohh.volume.value = -9;

  const hiTom = new Tone.MembraneSynth({
    pitchDecay: 0.04,
    octaves: 3,
    envelope: { attack: 0.003, decay: 0.18, sustain: 0, release: 0.08 },
  }).connect(dest);

  const midTom = new Tone.MembraneSynth({
    pitchDecay: 0.045,
    octaves: 3,
    envelope: { attack: 0.003, decay: 0.2, sustain: 0, release: 0.09 },
  }).connect(dest);

  const lowTom = new Tone.MembraneSynth({
    pitchDecay: 0.05,
    octaves: 3.5,
    envelope: { attack: 0.003, decay: 0.24, sustain: 0, release: 0.1 },
  }).connect(dest);

  const crash = new Tone.MetalSynth({
    harmonicity: 5.8,
    modulationIndex: 42,
    resonance: 4600,
    octaves: 1.8,
    envelope: { attack: 0.002, decay: 0.85, release: 0.35 },
  }).connect(dest);
  crash.volume.value = -11;

  const ride = new Tone.MetalSynth({
    harmonicity: 4.5,
    modulationIndex: 22,
    resonance: 5200,
    octaves: 1.2,
    envelope: { attack: 0.002, decay: 0.42, release: 0.18 },
  }).connect(dest);
  ride.volume.value = -11;

  return {
    kick,
    snare,
    snareBody,
    chh,
    ohh,
    hiTom,
    midTom,
    lowTom,
    crash,
    ride,
    dispose: () => {
      kick.dispose();
      snare.dispose();
      snareFilter.dispose();
      snareBody.dispose();
      chh.dispose();
      ohh.dispose();
      hiTom.dispose();
      midTom.dispose();
      lowTom.dispose();
      crash.dispose();
      ride.dispose();
    },
  };
}

function triggerDrum(kit: DrumVoices, gmPitch: number, time: number, velNorm: number): void {
  const v = Math.max(0.05, Math.min(1, velNorm));
  switch (gmPitch) {
    case 36:
      kit.kick.triggerAttackRelease('C1', '8n', time, v);
      break;
    case 38:
      kit.snare.triggerAttackRelease('16n', time, v);
      kit.snareBody.triggerAttackRelease('D2', '16n', time, v * 0.65);
      break;
    case 42:
      kit.chh.triggerAttackRelease(340, '32n', time, v * 0.65);
      break;
    case 46:
      kit.ohh.triggerAttackRelease(320, '8n', time, v * 0.7);
      break;
    case 50:
      kit.hiTom.triggerAttackRelease('D3', '8n', time, v);
      break;
    case 47:
      kit.midTom.triggerAttackRelease('A2', '8n', time, v);
      break;
    case 43:
      kit.lowTom.triggerAttackRelease('F2', '8n', time, v);
      break;
    case 49:
      kit.crash.triggerAttackRelease(420, '2n', time, v * 0.75);
      break;
    case 51:
      kit.ride.triggerAttackRelease(520, '4n', time, v * 0.65);
      break;
    default:
      kit.snare.triggerAttackRelease('16n', time, v * 0.5);
  }
}

function createWarmPianoPoly(dest: Tone.ToneAudioNode): Tone.PolySynth {
  const filter = new Tone.Filter(3400, 'lowpass').connect(dest);
  return new Tone.PolySynth(Tone.Synth, {
    oscillator: { type: 'triangle8' },
    envelope: { attack: 0.008, decay: 0.55, sustain: 0.25, release: 0.65 },
  })
    .set({ maxPolyphony: 18 } as unknown as Partial<Tone.SynthOptions>)
    .connect(filter);
}

export class StudioAudioEngine {
  private pianoGain: Tone.Volume | null = null;
  private drumsGain: Tone.Volume | null = null;
  private metroGain: Tone.Volume | null = null;
  private warmPiano: Tone.PolySynth | null = null;
  private salamander: Tone.Sampler | null = null;
  private drumKit: DrumVoices | null = null;
  private metroSynth: Tone.MembraneSynth | null = null;
  private scheduledEventIds: number[] = [];
  private graphReady = false;
  private initStarted = false;
  private loopTotalSec = 8.0;
  private lastProject: { piano: PianoPiece; drums: DrumPiece; mixer: MixerState; loop: boolean } | null = null;
  private lastMixer: MixerState | null = null;
  public pianoSource: PianoSourceKind = 'Warm Synth';
  public pianoVoicePref: PianoVoicePreference = 'grand';
  public onPianoSourceChange?: (src: PianoSourceKind) => void;

  private ensureGraph(): void {
    if (this.graphReady) return;
    this.pianoGain = new Tone.Volume(-2).toDestination();
    this.drumsGain = new Tone.Volume(-5).toDestination();
    this.metroGain = new Tone.Volume(-10).toDestination();
    this.warmPiano = createWarmPianoPoly(this.pianoGain);
    this.drumKit = createDrumKit(this.drumsGain);
    this.metroSynth = new Tone.MembraneSynth({
      pitchDecay: 0.01,
      octaves: 2,
      envelope: { attack: 0.001, decay: 0.05, sustain: 0, release: 0.02 },
    }).connect(this.metroGain);
    this.graphReady = true;

    if (this.lastProject) {
      this.syncProject(
        this.lastProject.piano,
        this.lastProject.drums,
        this.lastProject.mixer,
        this.lastProject.loop,
      );
    } else if (this.lastMixer) {
      this.applyMixer(this.lastMixer);
    }
  }

  setPianoVoicePreference(pref: PianoVoicePreference): void {
    this.pianoVoicePref = pref;
    if (pref === 'synth') {
      this.pianoSource = 'Warm Synth';
      this.onPianoSourceChange?.('Warm Synth');
    } else if (this.salamander) {
      this.pianoSource = 'Salamander Grand';
      this.onPianoSourceChange?.('Salamander Grand');
    } else if (this.initStarted) {
      void this.loadSalamanderPiano();
    }
  }

  private getActivePianoInstrument(): Tone.Sampler | Tone.PolySynth {
    this.ensureGraph();
    if (this.pianoVoicePref === 'synth') return this.warmPiano!;
    return this.salamander ?? this.warmPiano!;
  }

  async ensureStarted(): Promise<void> {
    this.ensureGraph();
    await Tone.start();
    if (!this.initStarted) {
      this.initStarted = true;
      void this.loadSalamanderPiano();
    }
  }

  private async loadSalamanderPiano(): Promise<void> {
    this.ensureGraph();
    if (!this.pianoGain) return;
    this.pianoSource = 'loading';
    this.onPianoSourceChange?.('loading');
    try {
      let loadedSampler: Tone.Sampler | null = null;
      await Promise.race([
        new Promise<void>((resolve, reject) => {
          loadedSampler = new Tone.Sampler({
            urls: SALAMANDER_URLS,
            baseUrl: SALAMANDER_BASE,
            release: 0.85,
            onload: () => resolve(),
            onerror: (err) => reject(err),
          }).connect(this.pianoGain!);
        }),
        new Promise<void>((_, reject) => setTimeout(() => reject(new Error('Salamander timeout')), 4500)),
      ]);
      if (loadedSampler) {
        this.salamander = loadedSampler;
        this.pianoSource = 'Salamander Grand';
        this.onPianoSourceChange?.('Salamander Grand');
      }
    } catch {
      this.pianoSource = 'Warm Synth';
      this.onPianoSourceChange?.('Warm Synth');
    }
  }

  applyMixer(mixer: MixerState): void {
    this.lastMixer = mixer;
    if (this.lastProject) {
      this.lastProject = { ...this.lastProject, mixer };
    }
    if (!this.graphReady || !this.pianoGain || !this.drumsGain || !this.metroGain) return;
    const anySolo = mixer.pianoSolo || mixer.drumsSolo;
    const pianoOn = !mixer.pianoMuted && (!anySolo || mixer.pianoSolo);
    const drumsOn = !mixer.drumsMuted && (!anySolo || mixer.drumsSolo);
    this.pianoGain.mute = !pianoOn;
    this.drumsGain.mute = !drumsOn;
    this.pianoGain.volume.value = mixer.pianoVolumeDb;
    this.drumsGain.volume.value = mixer.drumsVolumeDb;
    this.metroGain.mute = !mixer.metronomeEnabled;
  }

  private clearScheduled(): void {
    if (!this.graphReady || this.scheduledEventIds.length === 0) return;
    for (const id of this.scheduledEventIds) {
      Tone.getTransport().clear(id);
    }
    this.scheduledEventIds = [];
  }

  syncProject(piano: PianoPiece, drums: DrumPiece, mixer: MixerState, loop: boolean): number {
    this.lastProject = { piano, drums, mixer, loop };
    this.lastMixer = mixer;

    const bpm = Math.max(40, Math.min(220, piano.header.tempo_bpm || 120));
    const tsStr = piano.header.time_sig_str || '4/4';
    const barSec = barDurationSeconds(tsStr, bpm);
    const totalBars = Math.max(1, piano.bars.length, drums.bars.length);
    const totalSec = totalBars * barSec;
    this.loopTotalSec = totalSec;

    // Defer building Tone.js nodes & scheduling until user interacts with audio
    if (!this.graphReady) {
      return totalSec;
    }

    this.clearScheduled();
    this.applyMixer(mixer);

    const transport = Tone.getTransport();
    transport.bpm.value = bpm;

    const hPosPerBar = harmoniaPositionsPerBar(tsStr);
    const gPosPerBar = groovePositionsPerBar(tsStr);

    transport.loop = loop;
    transport.loopStart = 0;
    transport.loopEnd = totalSec;

    // Schedule Piano notes
    piano.bars.forEach((bar, barIdx) => {
      const barStart = barIdx * barSec;
      for (const note of bar.notes) {
        const onsetSec = barStart + (note.pos / hPosPerBar) * barSec;
        const durSec = Math.max(0.05, (Math.max(1, note.duration_ticks) / hPosPerBar) * barSec);
        const velNorm = Math.max(0.08, Math.min(1, note.velocity / 127));
        const noteName = midiToNoteName(note.pitch);
        const evId = transport.schedule((time) => {
          const inst = this.getActivePianoInstrument();
          inst.triggerAttackRelease(noteName, durSec, time, velNorm);
        }, onsetSec);
        this.scheduledEventIds.push(evId);
      }
    });

    // Schedule Drum hits
    drums.bars.forEach((bar, barIdx) => {
      const barStart = barIdx * barSec;
      for (const hit of bar.hits) {
        const onsetSec = barStart + (hit.pos / gPosPerBar) * barSec;
        const velNorm = Math.max(0.08, Math.min(1, hit.velocity / 127));
        const evId = transport.schedule((time) => {
          if (this.drumKit) {
            triggerDrum(this.drumKit, hit.gm_pitch, time, velNorm);
          }
        }, onsetSec);
        this.scheduledEventIds.push(evId);
      }
    });

    // Schedule Metronome clicks on quarter beats
    const beatsPerBar = tsStr === '3/4' || tsStr === '6/8' ? 3 : 4;
    const beatSec = barSec / beatsPerBar;
    for (let b = 0; b < totalBars; b += 1) {
      for (let beat = 0; beat < beatsPerBar; beat += 1) {
        const t = b * barSec + beat * beatSec;
        const freq = beat === 0 ? 'G5' : 'C5';
        const evId = transport.schedule((time) => {
          this.metroSynth?.triggerAttackRelease(freq, '32n', time, beat === 0 ? 0.55 : 0.3);
        }, t);
        this.scheduledEventIds.push(evId);
      }
    }

    return totalSec;
  }

  async play(): Promise<void> {
    await this.ensureStarted();
    const transport = Tone.getTransport();
    if (transport.state !== 'started') {
      transport.start();
    }
  }

  pause(): void {
    if (!this.graphReady) return;
    const transport = Tone.getTransport();
    if (transport.state === 'started') {
      transport.pause();
    }
  }

  stop(): void {
    if (!this.graphReady) return;
    const transport = Tone.getTransport();
    transport.stop();
    transport.seconds = 0;
  }

  seekSeconds(sec: number): void {
    this.ensureGraph();
    Tone.getTransport().seconds = Math.max(0, Math.min(this.loopTotalSec, sec));
  }

  getTransportSeconds(): number {
    if (!this.graphReady) return 0;
    return Tone.getTransport().seconds;
  }

  async previewPianoNote(pitch: number, velocity = 92): Promise<void> {
    await this.ensureStarted();
    const inst = this.getActivePianoInstrument();
    inst.triggerAttackRelease(midiToNoteName(pitch), 0.35, undefined, Math.max(0.1, velocity / 127));
  }

  async previewChord(rootPc: number, quality: string, velocity = 82): Promise<void> {
    await this.ensureStarted();
    const intervals =
      quality === 'min'
        ? [0, 3, 7]
        : quality === '7'
          ? [0, 4, 7, 10]
          : quality === 'maj7'
            ? [0, 4, 7, 11]
            : quality === 'min7'
              ? [0, 3, 7, 10]
              : quality === 'dim'
                ? [0, 3, 6]
                : quality === 'sus4'
                  ? [0, 5, 7]
                  : [0, 4, 7];
    const pitches = [48 + (rootPc % 12), ...intervals.map((iv) => 60 + (rootPc % 12) + iv)];
    const inst = this.getActivePianoInstrument();
    const now = Tone.now();
    const velNorm = Math.max(0.12, Math.min(0.95, velocity / 127));
    pitches.forEach((p, idx) => {
      inst.triggerAttackRelease(midiToNoteName(p), 0.65, now + idx * 0.018, velNorm);
    });
  }

  async previewDrumHit(gmPitch: number, velocity = 100): Promise<void> {
    await this.ensureStarted();
    if (this.drumKit) {
      triggerDrum(this.drumKit, gmPitch, Tone.now(), Math.max(0.1, velocity / 127));
    }
  }

  dispose(): void {
    if (!this.graphReady) return;
    this.clearScheduled();
    this.warmPiano?.dispose();
    this.salamander?.dispose();
    this.drumKit?.dispose();
    this.metroSynth?.dispose();
    this.pianoGain?.dispose();
    this.drumsGain?.dispose();
    this.metroGain?.dispose();
    this.graphReady = false;
  }
}

export async function renderProjectToWavBlob(
  piano: PianoPiece,
  drums: DrumPiece,
  mixer: MixerState,
): Promise<Blob> {
  const bpm = Math.max(40, Math.min(220, piano.header.tempo_bpm || 120));
  const tsStr = piano.header.time_sig_str || '4/4';
  const barSec = barDurationSeconds(tsStr, bpm);
  const hPosPerBar = harmoniaPositionsPerBar(tsStr);
  const gPosPerBar = groovePositionsPerBar(tsStr);
  const totalBars = Math.max(1, piano.bars.length, drums.bars.length);
  const renderDuration = totalBars * barSec + 1.0;

  const anySolo = mixer.pianoSolo || mixer.drumsSolo;
  const pianoOn = !mixer.pianoMuted && (!anySolo || mixer.pianoSolo);
  const drumsOn = !mixer.drumsMuted && (!anySolo || mixer.drumsSolo);

  const rendered = await Tone.Offline(() => {
    const pGain = new Tone.Volume(mixer.pianoVolumeDb).toDestination();
    const dGain = new Tone.Volume(mixer.drumsVolumeDb).toDestination();
    pGain.mute = !pianoOn;
    dGain.mute = !drumsOn;

    const poly = createWarmPianoPoly(pGain);
    const kit = createDrumKit(dGain);

    if (pianoOn) {
      piano.bars.forEach((bar, barIdx) => {
        const barStart = barIdx * barSec;
        for (const note of bar.notes) {
          const onset = barStart + (note.pos / hPosPerBar) * barSec;
          const dur = Math.max(0.05, (Math.max(1, note.duration_ticks) / hPosPerBar) * barSec);
          const vel = Math.max(0.08, Math.min(1, note.velocity / 127));
          poly.triggerAttackRelease(midiToNoteName(note.pitch), dur, onset + 0.02, vel);
        }
      });
    }

    if (drumsOn) {
      drums.bars.forEach((bar, barIdx) => {
        const barStart = barIdx * barSec;
        for (const hit of bar.hits) {
          const onset = barStart + (hit.pos / gPosPerBar) * barSec;
          const vel = Math.max(0.08, Math.min(1, hit.velocity / 127));
          triggerDrum(kit, hit.gm_pitch, onset + 0.02, vel);
        }
      });
    }
  }, renderDuration);

  return encodeToneBufferToWavBlob(rendered);
}

function encodeToneBufferToWavBlob(buffer: Tone.ToneAudioBuffer): Blob {
  const numChannels = Math.min(2, buffer.numberOfChannels);
  const sampleRate = buffer.sampleRate;
  const numFrames = buffer.length;
  const channels: Float32Array[] = [];
  for (let c = 0; c < numChannels; c += 1) {
    channels.push(buffer.getChannelData(c));
  }

  const dataBytes = numFrames * numChannels * 2;
  const wavBuf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(wavBuf);

  const writeStr = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * 2, true);
  view.setUint16(32, numChannels * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numFrames; i += 1) {
    for (let c = 0; c < numChannels; c += 1) {
      const s = Math.max(-1, Math.min(1, channels[c][i] ?? 0));
      view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
      offset += 2;
    }
  }

  return new Blob([wavBuf], { type: 'audio/wav' });
}
