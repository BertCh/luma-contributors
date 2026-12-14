// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import {
  clearExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {
  SYNTHESIS_BLOCK_FRAMES,
  SYNTHESIS_SAMPLE_RATE
} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {
  resolveModalExcitationVertex,
  type ModalBankElement
} from '../../src/gpu-synthesis/modal-bank-parameters';
import type {
  SynthesisElement,
  SynthesisEngine,
  SynthesisEngineProps,
  SynthesisScheduledExcitation
} from '../../src/gpu-synthesis/synthesis-engine-types';
import {solveBarLengthForFrequency} from '../../src/modal-analysis/bar-modes';
import {MATERIALS} from '../../src/modal-analysis/materials';
import {createBachInvention8Arrangement} from '../../src/performance/bach-invention-8';
import {INSTRUMENT_PROFILES} from '../../src/performance/performance-scheduler';
import {planPerformanceGestures} from '../../src/performance/gesture-planner';
import {ElementStemRenderer} from '../../src/physical-synthesis/element-stem-renderer';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {createHarpSoundboardModel} from '../../src/physical-synthesis/modal-body';
import {
  findNearestVertex,
  ModalResonatorBank,
  solveTubeLength
} from '../../src/physical-synthesis/modal-resonator-bank';
import {
  createTimpani,
  createTubularBell
} from '../../src/physical-synthesis/percussion-instruments';
import {createUndercutBarModel} from '../../src/physical-synthesis/percussion-models';
import {createHarpString} from '../../src/physical-synthesis/string-instruments';
import {
  computeStiffStringInharmonicity,
  computeStringFundamental,
  computeStringPartialFrequency
} from '../../src/physical-synthesis/string-physics';
import {
  computeCentsDifference,
  computeMidiNoteFrequency,
  SPEED_OF_SOUND_IN_AIR
} from '../../src/physical-synthesis/tuning';
import {estimatePartialFrequency} from '../../src/signal-processing/peak-picking';

// digi-orc/src/synthesis/element-model.ts supplies the reference section and fixed pitches.
const MARIMBA_UNDERCUT_FRACTION = 0.440771484375;
const MARIMBA_REFERENCE_BAR = {
  length: 0.4,
  width: 0.055,
  thickness: 0.02,
  material: MATERIALS['wood-rosewood'],
  undercut: {
    length: 0.4 * MARIMBA_UNDERCUT_FRACTION,
    depth: 0.011161800384521484,
    profile: 'polynomial' as const
  }
};
const BELL_NOTE = 86;
const TIMPANI_NOTE = 41;
const TIMPANI_MODEL_SECTORS = 48;
// digi-orc/src/scene/instrument-layout.ts supplies the bell and drum strike fractions.
const BELL_STRIKE_FRACTION = 54 / 64;
const TIMPANI_STRIKE_FRACTION = 14 / 24;
const SAMPLE_RATE = SYNTHESIS_SAMPLE_RATE;
const BLOCK_FRAMES = SYNTHESIS_BLOCK_FRAMES;
// digi-orc/src/synthesis/element-jobs.ts supplies the finger gesture's pull time.
const HARP_PULL_SECONDS = 0.04;
const HARP_CLIP_FRAMES = SAMPLE_RATE;
const HARP_BODY_ID = 'harp-soundboard';
const HARP_STRING_ID = 'harp-string';
const RADIATION_LAWS = ['velocity', 'acceleration'] as const;
let marimbaLengthAtOneHertz: number | undefined;

/** Samples in each clip, including the decaying tail after the last score strike. */
export const CLIP_FRAMES = 48 * BLOCK_FRAMES;

/** One solo or score for a single instrument, with event times in local seconds. */
export type ClipParityCase = {
  instrument: 'marimba' | 'bell' | 'timpani';
  clip: 'solo' | 'score';
  pitch: number;
  malletName: keyof typeof MALLETS;
  element: ModalBankElement & {radiationLaw: (typeof RADIATION_LAWS)[number]};
  events: readonly ExcitationEvent[];
  /** Distinguishes alternative models of one instrument. */
  variant?: string;
};

type ClipParityLimits = Record<ClipParityCase['instrument'], number> & {
  marimbaAccelerationScore: number;
  marimbaTwoWay: number;
};

/** Peak-relative float32 twin limits against the float64 offline voice. */
export const TWIN_CLIP_PARITY_LIMITS: ClipParityLimits = {
  // Constant-loss bars (the default since 2026-12-08) sustain longer, so float32 error accumulates
  // further: MIDI 74 rubber-soft solo with acceleration radiation measured 4.60e-5.
  marimba: 5e-5,
  bell: 3e-5,
  timpani: 1e-5,
  // The overlapping yarn strikes measured 5.012e-5 with acceleration radiation.
  marimbaAccelerationScore: 5.2e-5,
  // MIDI 53 yarn acceleration reached 4.042e-5 through the coupled contact.
  marimbaTwoWay: 4.2e-5
};

/** Creates the app-style rosewood bar and quarter-wave tube for a MIDI pitch. */
export function createMarimbaElement(pitch: number, materialDamping?: 'constant-loss') {
  const targetFrequency = computeMidiNoteFrequency(pitch);
  marimbaLengthAtOneHertz ??= solveBarLengthForFrequency({...MARIMBA_REFERENCE_BAR, frequency: 1});
  const length = marimbaLengthAtOneHertz / Math.sqrt(targetFrequency);
  const model = createUndercutBarModel({
    ...MARIMBA_REFERENCE_BAR,
    length,
    materialDamping,
    undercut: {...MARIMBA_REFERENCE_BAR.undercut, length: length * MARIMBA_UNDERCUT_FRACTION}
  });
  const radius = Math.min(0.025, (0.15 * SPEED_OF_SOUND_IN_AIR) / (2 * Math.PI * targetFrequency));
  return {model, tubeResonator: {radius, length: solveTubeLength(targetFrequency, radius)}};
}

/** App mallet selection at the library marimba factory's 200 and 400 Hz thresholds. */
export function getMarimbaMalletName(pitch: number): 'yarn' | 'rubber-soft' | 'rubber-hard' {
  const frequency = computeMidiNoteFrequency(pitch);
  return frequency < 200 ? 'yarn' : frequency < 400 ? 'rubber-soft' : 'rubber-hard';
}

/** Pitches used for the two-way tube listening and backend comparisons. */
export const COUPLED_MARIMBA_PITCHES = [53, 63, 72, 82, 84] as const;

function describeCase({
  instrument,
  clip,
  pitch,
  malletName,
  element,
  variant
}: ClipParityCase): string {
  const model = variant ? `-${variant}` : '';
  return `${instrument}${model}-${pitch}-${malletName}-${clip}-${element.radiationLaw}`;
}

/**
 * Builds 48 kHz app voices under both radiation laws. The scores strike at frames 511 and 512.
 * The optional marimba sweep uses two rubber mallets and solo strikes at 40% of the bar length.
 */
export function createClipParityCases(
  includeMarimbaMallets = false,
  includeTwoWayTubes = false
): ClipParityCase[] {
  const marimbaPitch = 60;
  const bell = createTubularBell(BELL_NOTE, {sampleRate: SAMPLE_RATE}).model;
  // The far-field bell radiation that the app may adopt; covered explicitly whatever the default.
  const farFieldBell = createTubularBell(BELL_NOTE, {
    sampleRate: SAMPLE_RATE,
    radiationModel: 'transverse-dipole',
    radiationDamping: 'far-field-power'
  }).model;
  const timpani = createTimpani(TIMPANI_NOTE, {sampleRate: SAMPLE_RATE}).model;
  const rings = (timpani.vertexCount - 1) / TIMPANI_MODEL_SECTORS;
  const drumVertex = 1 + (Math.round(TIMPANI_STRIKE_FRACTION * rings) - 1) * TIMPANI_MODEL_SECTORS;

  // digi-orc/src/synthesis/element-jobs.ts supplies the mallets, positions and solo velocities.
  const cases: ClipParityCase[] = [
    {
      instrument: 'marimba' as const,
      ...createMarimbaElement(marimbaPitch),
      malletName: 'yarn' as const,
      pitch: marimbaPitch,
      position: INSTRUMENT_PROFILES['marimba'].position!,
      velocity: 0.9
    },
    {
      instrument: 'bell' as const,
      model: bell,
      malletName: 'brass-hammer' as const,
      pitch: BELL_NOTE,
      position: BELL_STRIKE_FRACTION,
      velocity: 0.55
    },
    {
      instrument: 'bell' as const,
      model: farFieldBell,
      variant: 'far-field',
      malletName: 'brass-hammer' as const,
      pitch: BELL_NOTE,
      position: BELL_STRIKE_FRACTION,
      velocity: 0.55
    },
    {
      instrument: 'timpani' as const,
      model: timpani,
      malletName: 'felt-timpani' as const,
      pitch: TIMPANI_NOTE,
      position: -1,
      velocity: 0.9,
      excitationVertexIndex: drumVertex
    }
  ].flatMap(({instrument, position, pitch, velocity, malletName, variant, ...settings}) => {
    const element = {...settings, mallet: MALLETS[malletName], outputGain: 1};
    const solo = {kind: 'strike', time: 0, position, velocity} as const;
    const {model, mallet, excitationVertexIndex} = element;
    const vertex = resolveModalExcitationVertex(model, solo, excitationVertexIndex);
    const {vertexPositions} = model;
    const score = planPerformanceGestures(
      [BLOCK_FRAMES - 1, BLOCK_FRAMES, 1317.25, 2670.75].map((frame, noteIndex) => {
        const time = frame / SAMPLE_RATE;
        return {
          time,
          partId: instrument,
          pitch,
          noteIndex,
          event: {...solo, time, velocity: [0.8, 0.55, 0.9, 1.1][noteIndex] * velocity}
        };
      }),
      {
        elements: [
          {
            elementId: instrument,
            contactPoint: [
              vertexPositions[3 * vertex],
              vertexPositions[3 * vertex + 1],
              vertexPositions[3 * vertex + 2]
            ]
          }
        ],
        resolveElementId: () => instrument,
        parts: {
          [instrument]: {exciter: 'mallet', exciterCount: instrument === 'bell' ? 1 : 2, mallet}
        }
      }
    );
    return RADIATION_LAWS.flatMap(radiationLaw => {
      const parityElement = {
        instrument,
        pitch,
        malletName,
        variant,
        element: {...element, radiationLaw}
      };
      return [
        {...parityElement, clip: 'solo' as const, events: [solo]},
        {...parityElement, clip: 'score' as const, events: score.actions.map(({event}) => event)}
      ];
    });
  });
  if (includeMarimbaMallets) {
    for (const pitch of [53, 63, 74, 82, 84]) {
      const marimba = createMarimbaElement(pitch);
      for (const malletName of ['rubber-soft', 'rubber-hard'] as const) {
        for (const radiationLaw of RADIATION_LAWS) {
          cases.push({
            instrument: 'marimba',
            clip: 'solo',
            pitch,
            malletName,
            element: {...marimba, mallet: MALLETS[malletName], outputGain: 1, radiationLaw},
            events: [{kind: 'strike', time: 0, position: 0.4, velocity: 0.9}]
          });
        }
      }
    }
  }
  if (includeTwoWayTubes) {
    for (const pitch of COUPLED_MARIMBA_PITCHES) {
      const {model, tubeResonator} = createMarimbaElement(pitch, 'constant-loss');
      const malletName = getMarimbaMalletName(pitch);
      for (const radiationLaw of RADIATION_LAWS) {
        cases.push({
          instrument: 'marimba',
          clip: 'solo',
          variant: 'two-way',
          pitch,
          malletName,
          element: {
            model,
            tubeResonator: {...tubeResonator, twoWayCoupling: true},
            mallet: MALLETS[malletName],
            outputGain: 1,
            radiationLaw
          },
          events: [{kind: 'strike', time: 0, position: 0.4, velocity: 0.9}]
        });
      }
    }
  }
  return cases;
}

/** Renders pre-calibration stem pressure using the app's 128-frame capture cadence and chunk size. */
export function renderClipReferences(cases: readonly ClipParityCase[]): Float32Array[] {
  const renderer = new ElementStemRenderer(
    cases.map(parityCase => ({
      elementId: describeCase(parityCase),
      voice: new ModalResonatorBank(parityCase.element.model, {
        ...parityCase.element,
        sampleRate: SAMPLE_RATE,
        contactModel: 'dynamic'
      }),
      events: parityCase.events.map(event => ({
        ...event,
        time: Math.round(event.time * SAMPLE_RATE) / SAMPLE_RATE
      }))
    })),
    {
      sampleRate: SAMPLE_RATE,
      durationSeconds: CLIP_FRAMES / SAMPLE_RATE,
      framePeriodFrames: 128,
      chunkSeconds: 0.125
    }
  );
  const output = cases.map(() => new Float32Array(CLIP_FRAMES));
  for (let chunk = renderer.renderNextChunk(); chunk; chunk = renderer.renderNextChunk()) {
    const start = Math.round(chunk.startTime * SAMPLE_RATE);
    for (const [index, stem] of chunk.stems.entries()) output[index].set(stem.audio, start);
  }
  return output;
}

/** Populates one 512-frame bank block, preserving chronological and same-frame strike order. */
export function packClipBlock(
  cases: readonly ClipParityCase[],
  start: number,
  records: Float32Array
): void {
  clearExcitationRecords(records);
  let recordIndex = 0;
  for (const [elementIndex, {element, events}] of cases.entries()) {
    for (const event of events) {
      const frameOffset = Math.round(event.time * SAMPLE_RATE) - start;
      if (frameOffset < 0 || frameOffset >= BLOCK_FRAMES) continue;
      writeExcitationRecord(records, recordIndex++, {
        elementIndex,
        frameOffset,
        kind: 'strike',
        positionX:
          event.position === -1 && event.vertexIndex === undefined
            ? -1
            : resolveModalExcitationVertex(element.model, event, element.excitationVertexIndex),
        amplitude: event.velocity!
      });
    }
  }
}

/** Copies element-major bank pressure from one block into the consecutive per-clip samples. */
export function appendClipBlock(output: Float32Array[], block: Float32Array, start: number): void {
  for (const [index, clip] of output.entries()) {
    clip.set(block.subarray(index * BLOCK_FRAMES, (index + 1) * BLOCK_FRAMES), start);
  }
}

function findThresholdFrame(
  audio: Float32Array,
  onset: number,
  end: number,
  threshold: number
): number {
  for (let frame = onset; frame < end; frame++) {
    if (Math.abs(audio[frame]) > threshold) return frame;
  }
  return -1;
}

function findCorrelationLag(actual: Float32Array, reference: Float32Array): number {
  const frameCount = 2048;
  const maximumLag = 32;
  let bestLag = NaN;
  let bestCorrelation = -Infinity;
  for (let lag = -maximumLag; lag <= maximumLag; lag++) {
    let product = 0;
    let actualEnergy = 0;
    let referenceEnergy = 0;
    for (let frame = Math.max(0, -lag); frame < Math.min(frameCount, frameCount - lag); frame++) {
      const expected = reference[frame];
      const sample = actual[frame + lag];
      product += expected * sample;
      actualEnergy += sample ** 2;
      referenceEnergy += expected ** 2;
    }
    const correlation = product / Math.sqrt(actualEnergy * referenceEnergy);
    if (correlation > bestCorrelation) {
      bestLag = lag;
      bestCorrelation = correlation;
    }
  }
  return bestLag;
}

/** Reports and asserts each clip's peak-normalized error, onset offsets and first-2048-frame lag. */
export function expectClipParity(
  backend: string,
  cases: readonly ClipParityCase[],
  actual: readonly Float32Array[],
  reference: readonly Float32Array[],
  maximumError: number | ClipParityLimits
): void {
  const comparisons = measurePercussionClips(cases, actual, reference);

  console.log(
    [
      `${backend} percussion clip parity`,
      '| Instrument | MIDI | Mallet | Clip | Radiation | Peak error / ref peak | Onset offsets ref/actual (frames) | Lag (frames) |',
      '| --- | ---: | --- | --- | --- | ---: | --- | ---: |',
      ...comparisons.map(
        ({parityCase, relativeError, offsets, lag}) =>
          `| ${parityCase.instrument}${parityCase.variant ? ` (${parityCase.variant})` : ''} | ${parityCase.pitch} | ${parityCase.malletName} | ${parityCase.clip} | ${parityCase.element.radiationLaw} | ${relativeError.toExponential(3)} | ${offsets.map(pair => pair.join('/')).join(', ')} | ${lag} |`
      )
    ].join('\n')
  );
  assertPercussionClips(backend, comparisons, maximumError);
}

function measurePeakError(output: Float32Array, reference: Float32Array) {
  let peak = 0;
  let error = 0;
  for (let frame = 0; frame < reference.length; frame++) {
    if (!Number.isFinite(reference[frame]) || !Number.isFinite(output[frame])) {
      throw new Error(`clip parity: non-finite sample at frame ${frame}`);
    }
    peak = Math.max(peak, Math.abs(reference[frame]));
    error = Math.max(error, Math.abs(reference[frame] - output[frame]));
  }
  return {peak, relativeError: error / peak};
}

function measurePercussionClips(
  cases: readonly ClipParityCase[],
  actual: readonly Float32Array[],
  reference: readonly Float32Array[]
) {
  return cases.map((parityCase, index) => {
    const expected = reference[index];
    const output = actual[index];
    const {peak, relativeError} = measurePeakError(output, expected);
    const onsets = parityCase.events.map(event => Math.round(event.time * SAMPLE_RATE));
    // Search to the clip end. The gesture planner gives the single bell hammer's strikes at
    // frames 511 and 512 only about 2 mm/s, so they can stay below the threshold until the
    // next strike. The offset then names the next crossing, for both signals.
    const offsets = onsets.map(onset =>
      [expected, output].map(
        audio => findThresholdFrame(audio, onset, output.length, 1e-6 * peak) - onset
      )
    );
    return {
      parityCase,
      peak,
      relativeError,
      lag: findCorrelationLag(output, expected),
      offsets
    };
  });
}

function assertPercussionClips(
  backend: string,
  comparisons: ReturnType<typeof measurePercussionClips>,
  maximumError: number | ClipParityLimits
): void {
  for (const {parityCase, peak, relativeError, lag, offsets} of comparisons) {
    const label = `${backend} ${describeCase(parityCase)}`;
    expect(peak, label).toBeGreaterThan(0);
    const {instrument, clip, element} = parityCase;
    const limit =
      typeof maximumError === 'number'
        ? maximumError
        : element.tubeResonator?.twoWayCoupling
          ? maximumError.marimbaTwoWay
          : instrument === 'marimba' && clip === 'score' && element.radiationLaw === 'acceleration'
            ? maximumError.marimbaAccelerationScore
            : maximumError[instrument];
    expect(relativeError, label).toBeLessThanOrEqual(limit);
    expect(lag, label).toBe(0);
    for (const [referenceOffset, actualOffset] of offsets) {
      expect(referenceOffset, label).toBeGreaterThanOrEqual(0);
      expect(actualOffset, label).toBe(referenceOffset);
    }
  }
}

function createHarpClipCase() {
  // Match the solo pitch and bridge location from the app's default Invention No. 8 scene.
  // See digi-orc/src/score/performance.ts and src/scene/instrument-layout.ts.
  const pitches = createBachInvention8Arrangement('harpAndMarimba')
    .parts.find(part => part.instrument === 'harp')!
    .notes.map(note => note.pitch);
  const minimum = Math.min(...pitches);
  const maximum = Math.max(...pitches);
  const middle = (minimum + maximum) / 2;
  const pitch = pitches.reduce(
    (nearest, note) => (Math.abs(note - middle) < Math.abs(nearest - middle) ? note : nearest),
    minimum
  );
  const pitchFraction = (pitch - minimum) / (maximum - minimum);
  const bridgeFraction = (0.58 - (0.51 - pitchFraction * 1.14)) / (0.58 - -0.72);
  const lengthX = 1.4;
  const lengthY = 0.3;
  const model = createHarpSoundboardModel({lengthX, lengthY});
  const bridgePoint: [number, number, number] = [bridgeFraction * lengthX, lengthY / 2, 0];
  const {voice, properties} = createHarpString(pitch, {
    sampleRate: SAMPLE_RATE,
    bodyModel: {model, bridgePoint}
  });
  const elements: SynthesisElement[] = [
    {
      id: HARP_BODY_ID,
      kind: 'modal',
      model,
      driveVertex: findNearestVertex(model, ...bridgePoint),
      outputGain: 1
    },
    {id: HARP_STRING_ID, kind: 'string', bodyId: HARP_BODY_ID, ...properties}
  ];
  const event = {kind: 'pluck', time: 0, position: 0.28, force: 1} as const;
  const renderer = new ElementStemRenderer([{elementId: HARP_BODY_ID, voice, events: [event]}], {
    sampleRate: SAMPLE_RATE,
    durationSeconds: HARP_CLIP_FRAMES / SAMPLE_RATE,
    framePeriodFrames: 4,
    chunkSeconds: 0.125
  });
  const reference = new Float32Array(HARP_CLIP_FRAMES);
  for (let chunk = renderer.renderNextChunk(); chunk; chunk = renderer.renderNextChunk()) {
    reference.set(chunk.stems[0].audio, Math.round(chunk.startTime * SAMPLE_RATE));
  }

  const fundamental = computeStringFundamental(
    properties.length,
    properties.tension,
    properties.linearDensity
  );
  const inharmonicity = computeStiffStringInharmonicity(properties);
  const partials = [1, 2, 3, 4, 5].map(partial =>
    computeStringPartialFrequency(fundamental, inharmonicity, partial)
  );
  // The waveguide releases a static shape under a 1 N load with zero initial velocity. The FD
  // excitation starts a ramp at the scheduled frame and releases after the app's finger pull
  // time. This gives a near-static load without fitting gain. The first radiated sample can
  // occur during the ramp, before release.
  return {pitch, elements, reference, partials, event: {...event, duration: HARP_PULL_SECONDS}};
}

function measureFundamentalDecay(audio: Float32Array, frequency: number): number {
  // Fit the log amplitude of the isolated fundamental using eight non-overlapping Hann windows.
  // Start after the pull and early soundboard transients. Extrapolate the slope to a 60 dB decay.
  const windowSeconds = 0.1;
  const windowCount = 8;
  const windowFrames = windowSeconds * SAMPLE_RATE;
  const firstFrame = 0.15 * SAMPLE_RATE;
  let weightedAmplitude = 0;
  let timeVariance = 0;
  for (let index = 0; index < windowCount; index++) {
    const start = firstFrame + index * windowFrames;
    const window = audio.subarray(start, start + windowFrames);
    const {magnitude} = estimatePartialFrequency(window, SAMPLE_RATE, frequency, {searchCents: 0});
    const centeredTime = (index - (windowCount - 1) / 2) * windowSeconds;
    weightedAmplitude += centeredTime * Math.log(magnitude);
    timeVariance += centeredTime ** 2;
  }
  return (-Math.log(1000) * timeVariance) / weightedAmplitude;
}

function measureHarpClip(
  output: Float32Array,
  {reference, partials}: ReturnType<typeof createHarpClipCase>
) {
  const {peak, relativeError} = measurePeakError(output, reference);
  const onsets = [reference, output].map(audio =>
    findThresholdFrame(audio, 0, reference.length, 1e-6 * peak)
  );
  const spectra = [reference, output].map(audio =>
    partials.map(
      predicted =>
        estimatePartialFrequency(
          audio.subarray(0.12 * SAMPLE_RATE, HARP_CLIP_FRAMES),
          SAMPLE_RATE,
          predicted,
          {searchCents: 50}
        ).frequency
    )
  );
  const [referenceDecay, actualDecay] = [reference, output].map((audio, index) =>
    measureFundamentalDecay(audio, spectra[index][0])
  );
  let referenceEnergy = 0;
  let actualEnergy = 0;
  for (let frame = 0; frame < reference.length; frame++) {
    referenceEnergy += reference[frame] ** 2;
    actualEnergy += output[frame] ** 2;
  }
  return {
    relativeError,
    onsets,
    onsetLag: onsets[1] - onsets[0],
    cents: spectra[1].map((frequency, index) =>
      computeCentsDifference(frequency, spectra[0][index])
    ),
    referenceDecay,
    actualDecay,
    decayPercent: (actualDecay / referenceDecay - 1) * 100,
    levelDecibels: 10 * Math.log10(actualEnergy / referenceEnergy)
  };
}

/** Renders app clips through the full engine and reports pressure, timing and harp partials. */
export async function expectEngineClipParity(
  backend: string,
  createEngine: (props: SynthesisEngineProps) => SynthesisEngine,
  maximumPercussionError: number | ClipParityLimits
): Promise<void> {
  const cases = createClipParityCases();
  const harp = createHarpClipCase();
  const percussion: SynthesisElement[] = cases.map(parityCase => ({
    id: describeCase(parityCase),
    kind: 'modal',
    ...parityCase.element
  }));
  // A nonzero origin that wraps during the first block exercises the app's absolute frame mapping.
  const startFrame = 0x7fffff00;
  const engine = createEngine({elements: [...percussion, ...harp.elements], startFrame});
  const emitters = [...percussion.map(({id}) => id), HARP_BODY_ID];
  const output = cases.map(() => new Float32Array(CLIP_FRAMES));
  const harpOutput = new Float32Array(HARP_CLIP_FRAMES);
  const events: SynthesisScheduledExcitation[] = cases.flatMap(({events}, index) =>
    events.map(event => ({
      elementId: percussion[index].id,
      frame: (startFrame + Math.round(event.time * SAMPLE_RATE)) | 0,
      event
    }))
  );
  events.push({elementId: HARP_STRING_ID, frame: startFrame, event: harp.event});
  try {
    expect(engine.sampleRate).toBe(SAMPLE_RATE);
    expect(engine.blockFrames).toBe(BLOCK_FRAMES);
    expect(engine.emitterIds).toEqual(emitters);
    expect(engine.scheduleExcitations(events)).toEqual(
      events.map(({frame}) => ({status: 'scheduled', frame}))
    );
    const blockSamples = new Float32Array(emitters.length * BLOCK_FRAMES);
    for (let start = 0; start < HARP_CLIP_FRAMES; start += BLOCK_FRAMES) {
      const block = await engine.renderBlockInto(blockSamples);
      expect(block.startFrame).toBe((startFrame + start) | 0);
      if (start < CLIP_FRAMES) appendClipBlock(output, blockSamples, start);
      const count = Math.min(BLOCK_FRAMES, HARP_CLIP_FRAMES - start);
      const harpOffset = percussion.length * BLOCK_FRAMES;
      harpOutput.set(blockSamples.subarray(harpOffset, harpOffset + count), start);
    }
  } finally {
    engine.destroy();
  }

  const comparisons = measurePercussionClips(cases, output, renderClipReferences(cases));
  const harpMetrics = measureHarpClip(harpOutput, harp);
  const rows = comparisons.map(
    ({parityCase, relativeError, offsets, lag}) =>
      `| ${parityCase.instrument} | ${relativeError.toExponential(3)} | ${offsets.map(pair => pair.join('/')).join(', ')} | ${lag} | ${parityCase.clip}, ${parityCase.element.radiationLaw} |`
  );
  const {
    relativeError,
    onsets,
    onsetLag,
    cents,
    referenceDecay,
    actualDecay,
    decayPercent,
    levelDecibels
  } = harpMetrics;
  const harpNotes = `MIDI ${harp.pitch}. Partials 1–5 ${cents.map(value => value.toFixed(2)).join(', ')} cents. T60 ${referenceDecay.toFixed(3)}/${actualDecay.toFixed(3)} s (${decayPercent.toFixed(1)}%). First-second RMS ${levelDecibels.toFixed(2)} dB. Lag is the threshold difference.`;
  rows.push(
    `| harp | ${relativeError.toExponential(3)} | ${onsets.join('/')} | ${onsetLag} | ${harpNotes} |`
  );
  console.log(
    [
      `${backend} app clip comparison`,
      '| Instrument | Peak error / ref peak | Onset offsets ref/engine (frames) | Lag (frames) | Notes |',
      '| --- | ---: | --- | ---: | --- |',
      ...rows
    ].join('\n')
  );

  assertPercussionClips(backend, comparisons, maximumPercussionError);
  // The pinned bridge lacks the waveguide's feedback. Compare pitch, decay, level and timing
  // with margins over the CPU measurements (2.47 cents, 7.5%, 1.94 dB and 28 frames).
  expect(Math.max(...cents.map(Math.abs)), 'harp partials 1–5 (cents)').toBeLessThanOrEqual(5);
  expect(referenceDecay, 'harp reference T60 (s)').toBeGreaterThan(0);
  expect(Math.abs(decayPercent), 'harp fundamental T60 difference (%)').toBeLessThanOrEqual(15);
  expect(Math.abs(levelDecibels), 'harp first-second RMS difference (dB)').toBeLessThanOrEqual(3);
  expect(Math.min(...onsets), 'harp threshold crossings (frames)').toBeGreaterThanOrEqual(0);
  expect(Math.abs(onsetLag), 'harp threshold lag (frames)').toBeLessThanOrEqual(48);
}
