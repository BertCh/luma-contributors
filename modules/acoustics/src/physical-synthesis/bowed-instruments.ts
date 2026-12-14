// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {BowedString, type BowedStringOptions} from './bowed-string';
import {createViolinBodyModel, type ModalBodyCouplingOptions} from './modal-body';
import {
  computeLinearDensity,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  solveStringTension,
  STRING_MATERIALS,
  type StringMaterialName,
  type StringPhysicalProperties
} from './string-physics';
import {computeMidiNoteFrequency} from './tuning';

/** Standard violin string names, from G3 to E5. */
export type ViolinStringName = 'G' | 'D' | 'A' | 'E';

/** Standard cello string names, from C2 to A3. */
export type CelloStringName = 'C' | 'G' | 'D' | 'A';

/** Factory options for the same controls as BowedString, with an instrument-specific body. */
export interface BowedInstrumentOptions extends Omit<BowedStringOptions, 'body'> {
  /** Enables the factory's violin or cello body filter. Defaults to true. */
  body?: boolean;
}

/** Violin factory controls with a preset or custom modal bridge load. */
export interface ViolinStringOptions extends Omit<BowedInstrumentOptions, 'bodyModel'> {
  /** Selects the equivalent spruce violin plate or supplies custom modes (Hz) and bridge point (m). */
  bodyModel?: 'violin-body' | ModalBodyCouplingOptions;
}

/** Tuned bowed voice and its stopped-string parameters. */
export interface BowedInstrument<StringName extends string> {
  /** Waveguide voice for the stopped string. */
  voice: BowedString;
  /** Physical properties at the stopped length in metres. */
  properties: StringPhysicalProperties;
  /** Open string used to finger the note. */
  stringName: StringName;
  /** Target first-partial frequency in Hz. */
  targetFrequency: number;
  /** Speaking length in metres, from finger or nut to bridge. */
  stoppedLength: number;
  /** Default normal bow force in newtons. */
  defaultBowForce: number;
}

interface StringPreset {
  openNote: number;
  diameter: number;
  material: StringMaterialName;
  linearDensity?: number;
  youngsModulus?: number;
}

// Rounded effective masses (kg/m) for wound strings and bending-equivalent core diameters (m).
// Thomastik-Infeld, Dominant Technical Details, describes the synthetic-core violin A/D/G
// and plain steel E constructions. The wound presets target light tensions of about
// 44/42/46 N; the 0.25 mm steel E is about 72 N. Cello wound/stranded steel uses effective
// masses within the physical modelling ranges of Percival (2013), Physical Modelling meets
// Machine Learning, Table 3.6. The bending-equivalent diameters and reduced moduli are
// approximations for flexible cores. The windings contribute mass with little bending stiffness.
const VIOLIN_STRINGS: Readonly<Record<ViolinStringName, StringPreset>> = {
  G: {openNote: 55, diameter: 0.00066, material: 'nylon', linearDensity: 0.00278},
  D: {openNote: 62, diameter: 0.00058, material: 'nylon', linearDensity: 0.00113},
  A: {openNote: 69, diameter: 0.00048, material: 'nylon', linearDensity: 0.000528},
  E: {openNote: 76, diameter: 0.00025, material: 'steel'}
};
const CELLO_STRINGS: Readonly<Record<CelloStringName, StringPreset>> = {
  C: {
    openNote: 36,
    diameter: 0.00095,
    material: 'steel',
    linearDensity: 0.0145,
    youngsModulus: 15e9
  },
  G: {
    openNote: 43,
    diameter: 0.00076,
    material: 'steel',
    linearDensity: 0.00655,
    youngsModulus: 20e9
  },
  D: {
    openNote: 50,
    diameter: 0.00058,
    material: 'steel',
    linearDensity: 0.0032,
    youngsModulus: 30e9
  },
  A: {
    openNote: 57,
    diameter: 0.0005,
    material: 'steel',
    linearDensity: 0.00165,
    youngsModulus: 45e9
  }
};

/**
 * Creates a violin string with open length 0.328 m. For a MIDI note, fingers the highest
 * open string at or below the target pitch. Returns the stopped length (m), target (Hz)
 * and default bow force (N) alongside the voice and physical properties.
 */
export function createViolinString(
  noteOrString: number | ViolinStringName,
  options: ViolinStringOptions = {}
): BowedInstrument<ViolinStringName> {
  const {bodyModel, ...voiceOptions} = options;
  // Represent one bridge foot, about 0.02 m off the centre line of the equivalent plate.
  const modelOptions =
    bodyModel === 'violin-body'
      ? {model: createViolinBodyModel(), bridgePoint: [0.195, 0.082, 0] as const}
      : bodyModel;
  return createBowedInstrument(
    noteOrString,
    {...voiceOptions, bodyModel: modelOptions},
    VIOLIN_STRINGS,
    0.328,
    'violin'
  );
}

/**
 * Creates a cello string with open length 0.69 m. For a MIDI note, fingers the highest
 * open string at or below the target pitch. Returns the stopped length (m), target (Hz)
 * and default bow force (N) alongside the voice and physical properties.
 */
export function createCelloString(
  noteOrString: number | CelloStringName,
  options: BowedInstrumentOptions = {}
): BowedInstrument<CelloStringName> {
  return createBowedInstrument(noteOrString, options, CELLO_STRINGS, 0.69, 'cello');
}

function createBowedInstrument<StringName extends string>(
  noteOrString: number | StringName,
  options: BowedInstrumentOptions,
  strings: Readonly<Record<StringName, StringPreset>>,
  openLength: number,
  body: 'violin' | 'cello'
): BowedInstrument<StringName> {
  let stringName: StringName | undefined;
  if (typeof noteOrString === 'number') {
    let highestOpenNote = -Infinity;
    for (const name of Object.keys(strings) as StringName[]) {
      const {openNote} = strings[name];
      if (openNote <= noteOrString && openNote > highestOpenNote) {
        stringName = name;
        highestOpenNote = openNote;
      }
    }
    if (stringName === undefined || !Number.isFinite(noteOrString)) {
      throw new RangeError(
        'BowedString MIDI note must be finite and at or above the lowest open string'
      );
    }
  } else {
    stringName = noteOrString;
  }
  const preset = strings[stringName];
  const openFrequency = computeMidiNoteFrequency(preset.openNote);
  const targetFrequency =
    typeof noteOrString === 'number' ? computeMidiNoteFrequency(noteOrString) : openFrequency;
  const {density, ...material} = STRING_MATERIALS[preset.material];
  const linearDensity = preset.linearDensity ?? computeLinearDensity(preset.diameter, density);
  const properties: StringPhysicalProperties = {
    ...material,
    length: openLength,
    tension: solveStringTension(openFrequency, openLength, linearDensity),
    linearDensity,
    diameter: preset.diameter,
    youngsModulus: preset.youngsModulus ?? material.youngsModulus
  };

  let stoppedLength = openLength * (openFrequency / targetFrequency);
  if (options.dispersionSectionCount) {
    // At the open length, subtract the equivalent stiffness tension from the ideal solution.
    properties.tension *= 1 - computeStiffStringInharmonicity(properties);
    if (targetFrequency !== openFrequency) {
      // At this fixed tension and density, f1² = f_flexible,open² × (x + B_open x²),
      // where x = (L_open/L_stopped)². Solve the positive root in rationalized form.
      const flexible = computeStringFundamental(openLength, properties.tension, linearDensity);
      const inharmonicity = computeStiffStringInharmonicity(properties);
      const ratioSquared = (targetFrequency / flexible) ** 2;
      const lengthRatioSquared =
        (2 * ratioSquared) / (1 + Math.sqrt(1 + 4 * inharmonicity * ratioSquared));
      stoppedLength = openLength / Math.sqrt(lengthRatioSquared);
    }
  }
  properties.length = stoppedLength;
  const voice = new BowedString(properties, {
    ...options,
    body: options.body === false ? false : body
  });
  return {
    voice,
    properties,
    stringName,
    targetFrequency,
    stoppedLength,
    defaultBowForce: voice.defaultBowForce
  };
}
