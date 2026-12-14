// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PianoString, type PianoHammerProperties, type PianoStringOptions} from './piano-string';
import {
  STRING_MATERIALS,
  computeLinearDensity,
  computeStiffStringInharmonicity,
  solveStringTension,
  type StringPhysicalProperties
} from './string-physics';
import {computeMidiNoteFrequency} from './tuning';

const LOWEST_PIANO_NOTE = 21;
const HIGHEST_PIANO_NOTE = 108;
const C4_FREQUENCY = computeMidiNoteFrequency(60);
const C4_SCALE_LENGTH = 0.62;
const MAXIMUM_SPEAKING_LENGTH = 1.95;
const MEZZO_FORTE_VELOCITY = 3;

/** Options for a physically tuned piano key, with acoustic quantities in SI units. */
export interface PianoNoteOptions
  extends Omit<PianoStringOptions, 'sampleRate' | 'detuneCents' | 'hammer'> {
  /** Render rate in samples per second. Defaults to 48000. */
  sampleRate?: number;
  /** Overrides the default register-dependent unison string count, from 1 to 3. */
  stringCount?: number;
  /** Maximum absolute detuning in cents, symmetric about the target. Defaults to 0.65 cents. */
  detuneCents?: number;
  /** Optional felt hammer override, in SI units. */
  hammer?: PianoHammerProperties;
}

/** A voiced piano note and its nominal physical scale, before symmetric detuning. */
export interface PianoNote {
  /** Renderable instrument voice. */
  voice: PianoString;
  /** Equal-tempered first-partial target in hertz. */
  targetFrequency: number;
  /** String lengths, tensions, and core gauges in SI units, in string order. */
  strings: StringPhysicalProperties[];
  /** Dimensionless stiffness B, computed from the physical string scale. */
  inharmonicity: number;
  /** Effective felt hammer properties in SI units. */
  hammer: PianoHammerProperties;
}

/**
 * Creates a grand-piano note (MIDI 21–108). Speaking length follows f⁻⁰·⁸⁷ from the nominal
 * C4 scale of 0.62 m to about 0.056 m at C8, with a smooth bass limit of 1.95 m. The steel
 * core diameter tapers from 1.18 mm to 0.80 mm. Copper winding below MIDI 48 adds effective
 * linear mass without increasing bending stiffness. The default stringing is one string
 * through MIDI 28, two through 48, and three above. Tunings are symmetric in cents.
 */
export function createPianoNote(midiNote: number, options: PianoNoteOptions = {}): PianoNote {
  const {
    sampleRate = 48000,
    stringCount = midiNote <= 28 ? 1 : midiNote <= 48 ? 2 : 3,
    detuneCents = 0.65,
    hammer: hammerOverride,
    ...voiceOptions
  } = options;
  if (
    !(
      Number.isInteger(midiNote) &&
      midiNote >= LOWEST_PIANO_NOTE &&
      midiNote <= HIGHEST_PIANO_NOTE &&
      Number.isInteger(stringCount) &&
      stringCount >= 1 &&
      stringCount <= 3 &&
      Number.isFinite(detuneCents) &&
      detuneCents >= 0
    )
  ) {
    throw new RangeError(
      'createPianoNote requires MIDI 21–108, one to three strings, and nonnegative finite detuneCents'
    );
  }
  const scalePosition = (midiNote - LOWEST_PIANO_NOTE) / (HIGHEST_PIANO_NOTE - LOWEST_PIANO_NOTE);
  const targetFrequency = computeMidiNoteFrequency(midiNote);
  const idealLength = C4_SCALE_LENGTH * (targetFrequency / C4_FREQUENCY) ** -0.87;
  const length = idealLength / Math.cbrt(1 + (idealLength / MAXIMUM_SPEAKING_LENGTH) ** 3);
  const diameter = 0.00118 - scalePosition * 0.00038;
  const {density, youngsModulus} = STRING_MATERIALS.steel;
  // A rounded piano winding scale: multiply the core's mass by 1 + 1.8 w^0.85, where
  // w is the fraction of the winding register from MIDI 48 down to A0. The multiplier
  // subsumes the winding wire area and copper density, and reaches 2.8 at A0.
  const windingPosition = Math.max(0, (48 - midiNote) / (48 - LOWEST_PIANO_NOTE));
  const windingMassFactor = 1 + 1.8 * windingPosition ** 0.85;
  const linearDensity = computeLinearDensity(diameter, density) * windingMassFactor;

  // Fletcher's pinned-string B = c/T gives f₁² = (T + c)/(4L²μ). Subtract the bending
  // stiffness contribution c from the ideal flexible-string tension for the target pitch.
  const stiffnessTension = (Math.PI ** 3 * youngsModulus * diameter ** 4) / (64 * length ** 2);
  const tension = solveStringTension(targetFrequency, length, linearDensity) - stiffnessTension;
  if (!(tension > 0)) {
    throw new RangeError('createPianoNote scale must produce positive string tension');
  }
  const properties: StringPhysicalProperties = {
    length,
    tension,
    linearDensity,
    diameter,
    youngsModulus,
    // Piano-specific amplitude decay in 1/s and quadratic coefficient in seconds.
    // Bridge loading supplies additional loss, leaving these as internal string damping.
    frequencyIndependentDecayRate: 0.65,
    frequencyDependentDecayCoefficient: 4e-9
  };
  const inharmonicity = computeStiffStringInharmonicity(properties);
  if (!(inharmonicity >= 5e-5 && inharmonicity <= 5e-2)) {
    throw new RangeError('createPianoNote scale stiffness must lie within [5e-5, 5e-2]');
  }
  const strings = Array.from({length: stringCount}, () => ({...properties}));
  const tuningOffsets = Array.from({length: stringCount}, (_, stringIndex) =>
    stringCount === 1 ? 0 : detuneCents * ((2 * stringIndex) / (stringCount - 1) - 1)
  );
  const hammer = hammerOverride ?? createPianoHammer(scalePosition, stringCount);
  const voice = new PianoString(strings, {
    ...voiceOptions,
    sampleRate,
    detuneCents: tuningOffsets,
    hammer
  });
  return {voice, targetFrequency, strings, inharmonicity, hammer};
}

function createPianoHammer(scalePosition: number, stringCount: number): PianoHammerProperties {
  // Approximate full voiced hammer masses and effective exponents (Hall & Askenfelt;
  // Russell's "The piano hammer as a nonlinear spring"). The mass, reference contact
  // duration, and power-law exponent interpolate log-linearly in MIDI note number.
  const mass = 0.0118 * (0.0065 / 0.0118) ** scalePosition;
  const exponent = 2 * (3.7 / 2) ** scalePosition;
  const contactDuration = 0.004 * (0.001 / 0.004) ** scalePosition;
  const power = exponent + 1;
  // Generalize the Hertz energy integral to F = K δᵖ. On a rigid target,
  // δmax = (m v²(p+1)/(2 N K))^(1/(p+1)) for N identical contacts in parallel, and
  // τ = 2 δmax/v times ∫₀¹ du/sqrt(1−u^(p+1)). Integrate with u = 1−t² to remove
  // the endpoint singularity, then invert for K. Live string motion changes the duration.
  const integrationSteps = 64;
  let integral = 0;
  for (let step = 0; step < integrationSteps; step++) {
    const coordinate = (step + 0.5) / integrationSteps;
    const compressionFraction = 1 - coordinate ** 2;
    integral += (2 * coordinate) / Math.sqrt(1 - compressionFraction ** power);
  }
  integral /= integrationSteps;
  const maximumCompression = (contactDuration * MEZZO_FORTE_VELOCITY) / (2 * integral);
  const stiffness =
    (mass * MEZZO_FORTE_VELOCITY ** 2 * power) / (2 * stringCount * maximumCompression ** power);
  return {mass, stiffness, exponent};
}
