// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHarpSoundboardModel, type ModalBodyOptions} from './modal-body';
import {
  computeLinearDensity,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  solveStringTension,
  STRING_MATERIALS,
  type StringPhysicalProperties
} from './string-physics';
import {computeMidiNoteFrequency} from './tuning';
import {WaveguideString, type WaveguideStringOptions} from './waveguide-string';

const BASS_REFERENCE_FREQUENCY = computeMidiNoteFrequency(24);
const TREBLE_REFERENCE_FREQUENCY = computeMidiNoteFrequency(103);
const BASS_REFERENCE_LENGTH = 1.5;
const TREBLE_REFERENCE_LENGTH = 0.07;
const LENGTH_EXPONENT =
  Math.log(TREBLE_REFERENCE_LENGTH / BASS_REFERENCE_LENGTH) /
  Math.log(TREBLE_REFERENCE_FREQUENCY / BASS_REFERENCE_FREQUENCY);
const COPPER_DENSITY = 8960;

/** Harp voice controls with an optional equivalent spruce soundboard in metres. */
export interface HarpStringOptions extends WaveguideStringOptions {
  /** Selects the default soundboard or overrides its plate dimensions and modal settings. */
  body?: 'harp-soundboard' | ModalBodyOptions;
  /**
   * Outer diameter of a copper-wound bass string over its steel core diameter. Defaults to 1.8.
   * Heavier winding raises linear density and tension at a fixed core, which lowers the
   * inharmonicity coefficient B ∝ d⁴/(T L²) roughly in proportion to the added mass.
   */
  woundOuterDiameterRatio?: number;
}

/**
 * Creates a plucked concert-harp string from a MIDI note or a physical specification with length
 * in metres. The MIDI scale fits a power law through the approximate speaking lengths 1.50 m at
 * C1 and 0.07 m at G7. Gut covers the middle, nylon the treble, and copper-wound steel the bass.
 * Physical inputs override the scale defaults, including tension in newtons and mass in kg/m.
 * Returns physical properties and the predicted or solved first-partial frequency in Hz.
 */
export function createHarpString(
  noteOrPhysical: number | (Partial<StringPhysicalProperties> & {length: number}),
  options: HarpStringOptions = {}
): {voice: WaveguideString; properties: StringPhysicalProperties; targetFrequency: number} {
  const physical = typeof noteOrPhysical === 'number' ? undefined : noteOrPhysical;
  const scaleFrequency =
    typeof noteOrPhysical === 'number'
      ? computeMidiNoteFrequency(noteOrPhysical)
      : BASS_REFERENCE_FREQUENCY *
        (noteOrPhysical.length / BASS_REFERENCE_LENGTH) ** (1 / LENGTH_EXPONENT);
  const length =
    physical?.length ??
    BASS_REFERENCE_LENGTH * (scaleFrequency / BASS_REFERENCE_FREQUENCY) ** LENGTH_EXPONENT;
  const wound = scaleFrequency < computeMidiNoteFrequency(45);
  const material =
    STRING_MATERIALS[
      wound ? 'steel' : scaleFrequency < computeMidiNoteFrequency(79) ? 'gut' : 'nylon'
    ];

  // Model close-packed round copper winding as an annulus around a steel core. With outer
  // diameter woundOuterDiameterRatio × the core, round wire fills about π/4 of the annulus.
  // Winding contributes mass; the steel core alone provides the bending stiffness.
  const woundOuterDiameterRatio = options.woundOuterDiameterRatio ?? 1.8;
  if (!(woundOuterDiameterRatio >= 1 && Number.isFinite(woundOuterDiameterRatio))) {
    throw new RangeError('createHarpString woundOuterDiameterRatio must be finite and at least 1');
  }
  const effectiveDensity =
    material.density +
    (wound ? (Math.PI / 4) * (woundOuterDiameterRatio ** 2 - 1) * COPPER_DENSITY : 0);
  const scaleDiameter =
    (wound ? 0.00024 : 0.0004) * (scaleFrequency / computeMidiNoteFrequency(96)) ** -0.3;
  const diameter =
    physical?.diameter ??
    (physical?.linearDensity === undefined
      ? scaleDiameter
      : Math.sqrt((4 * physical.linearDensity) / (Math.PI * effectiveDensity)));
  const linearDensity = physical?.linearDensity ?? computeLinearDensity(diameter, effectiveDensity);
  const flexibleTension = solveStringTension(scaleFrequency, length, linearDensity);
  const properties: StringPhysicalProperties = {
    length,
    tension: physical?.tension ?? flexibleTension,
    diameter,
    linearDensity,
    youngsModulus: physical?.youngsModulus ?? material.youngsModulus,
    frequencyIndependentDecayRate:
      physical?.frequencyIndependentDecayRate ?? material.frequencyIndependentDecayRate,
    frequencyDependentDecayCoefficient:
      physical?.frequencyDependentDecayCoefficient ?? material.frequencyDependentDecayCoefficient
  };
  if (physical?.tension === undefined) {
    // f₁² = (T + π³Ed⁴/(64L²))/(4μL²), so subtract the equivalent stiffness tension.
    properties.tension = flexibleTension * (1 - computeStiffStringInharmonicity(properties));
  }
  const targetFrequency = computeStringPartialFrequency(
    computeStringFundamental(length, properties.tension, linearDensity),
    computeStiffStringInharmonicity(properties),
    1
  );
  const soundboard = options.body === 'harp-soundboard' ? {} : options.body;
  const voice =
    !options.bodyModel && soundboard
      ? new WaveguideString(properties, {
          ...options,
          bodyModel: {
            model: createHarpSoundboardModel(soundboard),
            // A single representative string attachment on the board's central strip.
            bridgePoint: [0.46 * (soundboard.lengthX ?? 1.4), 0.5 * (soundboard.lengthY ?? 0.3), 0]
          }
        })
      : new WaveguideString(properties, options);
  return {voice, properties, targetFrequency};
}
