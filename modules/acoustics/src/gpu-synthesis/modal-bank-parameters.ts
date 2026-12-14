// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement, validateMaximumCount} from '@luma-contributors/analysis/analysis-core';
import {
  COUPLED_TUBE_STEP_LENGTH,
  MODAL_CONTACT_MAXIMUM_SUBSTEPS,
  type CoupledModalTube
} from '../physical-synthesis/coupled-modal-tube';
import type {ExcitationEvent} from '../physical-synthesis/excitation';
import {MATERIALS} from '../modal-analysis/materials';
import type {ModalModel} from '../modal-analysis/modal-model';
import {
  MALLETS,
  computeHertzianContact,
  type MalletProperties
} from '../physical-synthesis/hertzian-contact';
import {
  ModalPropagator,
  computeCoupledModalTube,
  computeMeshBounds,
  computeModalTubeAccelerationGains,
  computeModalTubeCoefficients,
  findNearestVertex,
  type TubeResonatorProperties
} from '../physical-synthesis/modal-resonator-bank';
import {
  EXCITATION_RECORD_FLOATS,
  SYNTHESIS_BLOCK_FRAMES,
  SYNTHESIS_SAMPLE_RATE
} from './gpu-synthesis-types';

/** Simultaneous mallet slots per element. The oldest active slot is reused on overflow. */
export const MODAL_CONTACT_SLOTS = 4;

/**
 * Float offsets within a persistent mallet slot. Penetration is in metres, velocity in m/s,
 * and peakForce is the largest solved force in newtons since this slot's most recent strike.
 * A released slot retains its position at the end of the audio interval in which it separated.
 */
export const MODAL_CONTACT_STATE = Object.freeze({
  active: 0,
  vertex: 1,
  penetration: 2,
  velocity: 3,
  substeps: 4,
  order: 5,
  peakForce: 6,
  length: 7
});

/** @internal Float offsets in the element header. Offsets and counts are bit-cast uint32. */
export const MODAL_ELEMENT_PARAMETER = Object.freeze({
  modeCount: 0,
  vertexCount: 1,
  modeOffset: 2,
  shapeOffset: 3,
  stateOffset: 4,
  contactOffset: 5,
  driveVertex: 6,
  excitationVertex: 7,
  phaseOffset: 8,
  tubeOffset: 9,
  inverseMass: 10,
  stiffness: 11,
  durationFrames: 12,
  hysteresis: 13,
  gain: 14,
  tubeStiffness: 15,
  tubeHistory: 16,
  tubeInput: 17,
  accelerationRadiation: 18,
  tubeRadiationDifference: 19,
  tubeRadiationCoordinate: 20,
  coupledOffset: 21,
  length: 22
});

/** @internal Legacy tube history, or the two scaled acoustic coordinates for two-way tubes. */
export const MODAL_TUBE_STATE = Object.freeze({
  pressure: 0,
  difference: 1,
  drive: 2,
  coupledPressure: 0,
  coupledFlow: 1,
  length: 3
});

/** @internal Float offsets in a mode record. The two diagonal entries store A − I. */
export const MODAL_MODE_PARAMETER = Object.freeze({
  displacement: 0,
  displacementFromVelocity: 1,
  velocityFromDisplacement: 2,
  velocity: 3,
  displacementFromForce: 4,
  velocityFromForce: 5,
  radiation: 6,
  angularSquared: 7,
  inverseMass: 8,
  spectrumIndex: 9,
  angularFrequency: 10,
  accelerationDamping: 11,
  accelerationInverseMass: 12,
  length: 13
});

/** @internal Number of midpoint steps available per audio sample. */
export const MODAL_MAXIMUM_SUBSTEPS = MODAL_CONTACT_MAXIMUM_SUBSTEPS;

/** @internal Per-tube table offsets, starting with pressure gains followed by ZOH steps. */
export const MODAL_COUPLED_TUBE_PARAMETER = Object.freeze({
  velocityRadiation: 0,
  accelerationPressure: 1,
  accelerationFlow: 2,
  barPressure: 3,
  sample: 4,
  midpoint: 4 + COUPLED_TUBE_STEP_LENGTH,
  stepLength: COUPLED_TUBE_STEP_LENGTH,
  length: 4 + (1 + MODAL_MAXIMUM_SUBSTEPS) * COUPLED_TUBE_STEP_LENGTH
});

/** @internal Float offsets in a midpoint coefficient triple. The velocity diagonal stores A₂₂ − 1. */
export const MODAL_MIDPOINT_PARAMETER = Object.freeze({
  displacementFromVelocity: 0,
  velocity: 1,
  displacementPerAcceleration: 2,
  length: 3
});

/** A radiating modal body and its slots' common mallet properties in SI units. */
export type ModalBankElement = {
  /** Structural modes and vertex shapes in the model's normalization. */
  model: ModalModel;
  /** Spherical mallet. Defaults to hard rubber. */
  mallet?: MalletProperties;
  /** Linear pressure gain. Defaults to 1. */
  outputGain?: number;
  /** Direct pressure uses modal velocity by default, or acceleration / undamped angular frequency. */
  radiationLaw?: 'velocity' | 'acceleration';
  /** Mesh vertex receiving the optional external force in N. */
  driveVertex?: number;
  /** Fallback mesh vertex for strikes with no usable position. Defaults to 0. */
  excitationVertexIndex?: number;
  /** Optional quarter-wave tube. Length and radius are in metres. */
  tubeResonator?: TubeResonatorProperties;
};

/** Modal bank block shape and packed event capacity. */
export type ModalBankOptions = {
  /** Samples per second. Defaults to 48 kHz. */
  sampleRate?: number;
  /** Frames per dispatch or twin block. Defaults to 512. */
  blockFrames?: number;
  /** Number of packed excitation records in the GPU input view. Defaults to 64. */
  excitationCapacity?: number;
};

/** Float-indexed layout for one element, retaining in-band modes in the model's order. */
export type ModalBankElementLayout = {
  /** First coefficient record in the parameter view. */
  readonly modeOffset: number;
  /** First shape value in the shape view. */
  readonly shapeOffset: number;
  /** First interleaved (q, q̇) pair, in the model's normalization and units per second. */
  readonly stateOffset: number;
  /** First mallet slot. Penetration is in m, velocity in m/s, both positive towards the body. */
  readonly contactOffset: number;
  /** @internal Frame phase within the offline voice's silence-check period. */
  readonly phaseOffset: number;
  /** First tube history value, when the element has a tube. */
  readonly tubeOffset?: number;
  /** Multiplier from the tube pressure difference per frame to physical pressure at the mouth. */
  readonly tubePressureScale?: number;
  /** @internal Tube recurrence coefficients in parameter order. */
  readonly tubeCoefficients?: readonly [stiffness: number, history: number, input: number];
  /** @internal Two-way coefficients and table index, when the fundamental is retained. */
  readonly coupledTube?: CoupledModalTube;
  /** @internal Index of the optional two-way table, in table-sized units. */
  readonly coupledIndex?: number;
  /** Number of retained modes. */
  readonly modeCount: number;
  /** Maps a retained mode to its original index in the ModalModel. */
  readonly modeIndices: readonly number[];
  /** @internal Maps each retained mode to its packed set of midpoint coefficients. */
  readonly spectrumIndices: readonly number[];
};

/** Modal bank construction layout. All view lengths and offsets count float32 values. */
export type ModalBankLayout = {
  /** Number of independently radiating elements. */
  readonly elementCount: number;
  /** Mode, shape and state offsets, in element order. */
  readonly elements: readonly ModalBankElementLayout[];
  /** Samples per second. */
  readonly sampleRate: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Maximum packed event records per block. */
  readonly excitationCapacity: number;
  /** Floats in the fixed-size event input view. */
  readonly excitationLength: number;
  /** Floats in the parameter view, including the shared midpoint coefficient table. */
  readonly parameterLength: number;
  /** Floats in the vertex-major shape view. */
  readonly shapeLength: number;
  /** Floats in modal motion, contact slots, silence-check phases and tube history. */
  readonly stateLength: number;
  /** Floats of element-major pressure. */
  readonly outputLength: number;
  /** Floats of element-major point forces in N. */
  readonly drivingForceLength: number;
  /** @internal First entry in the packed midpoint coefficient table. */
  readonly midpointOffset: number;
  /** @internal Number of distinct frequency and damping pairs. */
  readonly spectrumCount: number;
  /** @internal Whether a tube can require temporary frame storage. */
  readonly hasTube: boolean;
  /** @internal Maximum retained modes in an element. */
  readonly maximumModeCount: number;
  /** @internal Number of lanes shared by the twin and GPU reduction. */
  readonly workgroupSize: number;
};

const ID = 'ModalBank';
const MAXIMUM_VIEW_LENGTH = 0xffffffff;

function isPositiveInteger(value: number): boolean {
  return Number.isSafeInteger(value) && value > 0;
}

function isFloat(value: number): boolean {
  return Number.isFinite(Math.fround(value));
}

/**
 * Resolves a strike to its mesh vertex using the clip renderer's priority and nearest-vertex ties.
 * Explicit indices are returned as supplied. Array positions are in metres and scalar positions
 * within [0, 1] are fractions along the longest axis. Other positions use the fallback vertex.
 */
export function resolveModalExcitationVertex(
  model: ModalModel,
  event: ExcitationEvent,
  defaultVertex = 0
): number {
  if (event.vertexIndex !== undefined) return event.vertexIndex;
  const {position} = event;
  if (Array.isArray(position)) {
    return findNearestVertex(model, position[0], position[1], position[2]);
  }
  if (typeof position === 'number' && position >= 0 && position <= 1) {
    const {center, axis, axisLength} = computeMeshBounds(model);
    const shift = (position - 0.5) * axisLength;
    const [centerX, centerY, centerZ] = center;
    return findNearestVertex(
      model,
      centerX + (axis === 0 ? shift : 0),
      centerY + (axis === 1 ? shift : 0),
      centerZ + (axis === 2 ? shift : 0)
    );
  }
  return defaultVertex;
}

/** Calculates caller-owned view sizes for a bank. The output and driving force are element-major. */
export function getModalBankLayout(
  elements: readonly ModalBankElement[],
  options: ModalBankOptions = {}
): ModalBankLayout {
  const {
    sampleRate = SYNTHESIS_SAMPLE_RATE,
    blockFrames = SYNTHESIS_BLOCK_FRAMES,
    excitationCapacity = 64
  } = options;
  validateRequirement(ID, isPositiveInteger(elements.length), 'elements.length must be positive');
  validateRequirement(
    ID,
    sampleRate > 0 && isFloat(1 / sampleRate) && isFloat(sampleRate),
    'sampleRate must be positive and finite'
  );
  validateRequirement(ID, isPositiveInteger(blockFrames), 'blockFrames must be a positive integer');
  validateMaximumCount(ID, 'blockFrames', blockFrames, 0x7fffffff);
  validateRequirement(
    ID,
    isPositiveInteger(excitationCapacity),
    'excitationCapacity must be a positive integer'
  );

  let modeOffset = elements.length * MODAL_ELEMENT_PARAMETER.length;
  let shapeOffset = 0;
  let stateOffset = 0;
  let maximumModeCount = 0;
  let coupledCount = 0;
  const spectra = new Map<string, number>();
  const elementLayouts = elements.map(
    ({model, driveVertex, excitationVertexIndex = 0, tubeResonator}, elementIndex) => {
      const name = `elements[${elementIndex}]`;
      const {
        frequencies,
        dampingRatios,
        modalMasses,
        radiationWeights,
        modeShapes,
        modeCount,
        vertexCount
      } = model;
      validateRequirement(
        ID,
        isPositiveInteger(vertexCount) &&
          Number.isSafeInteger(modeCount) &&
          modeCount >= 0 &&
          frequencies.length === modeCount &&
          dampingRatios.length === modeCount &&
          radiationWeights.length === modeCount &&
          (modalMasses === undefined || modalMasses.length === modeCount) &&
          modeShapes.length === modeCount * vertexCount,
        `${name}.model dimensions must match its shape, frequency, damping, weight and mass arrays`
      );
      validateRequirement(
        ID,
        model.radiationWeightUnits !== 'newton-per-modal-displacement',
        `${name}.model requires pressure weights per unit modal velocity`
      );
      validateRequirement(
        ID,
        driveVertex === undefined ||
          (Number.isInteger(driveVertex) && driveVertex >= 0 && driveVertex < vertexCount),
        `${name}.driveVertex must be a mesh vertex index`
      );
      validateRequirement(
        ID,
        Number.isInteger(excitationVertexIndex) &&
          excitationVertexIndex >= 0 &&
          excitationVertexIndex < vertexCount,
        `${name}.excitationVertexIndex must be a mesh vertex index`
      );
      const modeIndices: number[] = [];
      const spectrumIndices: number[] = [];
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        const frequency = frequencies[modeIndex];
        if (!(frequency >= 0 && frequency < 0.45 * sampleRate)) continue;
        const damping = dampingRatios[modeIndex];
        const mass = modalMasses?.[modeIndex] ?? 1;
        validateRequirement(
          ID,
          damping >= 0 &&
            isFloat(damping) &&
            mass > 0 &&
            isFloat(1 / mass) &&
            isFloat((2 * Math.PI * frequency) ** 2) &&
            isFloat(radiationWeights[modeIndex]),
          `${name}.model retained mode ${modeIndex} requires nonnegative finite damping, positive mass and finite float32 coefficients`
        );
        const key = `${frequency}/${damping}`;
        let spectrumIndex = spectra.get(key);
        if (spectrumIndex === undefined) {
          spectrumIndex = spectra.size;
          spectra.set(key, spectrumIndex);
        }
        modeIndices.push(modeIndex);
        spectrumIndices.push(spectrumIndex);
      }
      const retained = modeIndices.length;
      const contactOffset = stateOffset + 2 * retained;
      const phaseOffset = contactOffset + MODAL_CONTACT_SLOTS * MODAL_CONTACT_STATE.length;
      const tubeOffset = tubeResonator ? phaseOffset + 1 : undefined;
      let tubePressureScale: number | undefined;
      let tubeCoefficients: ModalBankElementLayout['tubeCoefficients'];
      const coupledTube = tubeResonator?.twoWayCoupling
        ? computeCoupledModalTube(model, tubeResonator, sampleRate, true)
        : undefined;
      const coupledIndex = coupledTube ? coupledCount++ : undefined;
      if (coupledTube) {
        tubePressureScale = coupledTube.pressureScale;
      } else if (tubeResonator && !tubeResonator.twoWayCoupling) {
        const firstRadiation = modeIndices[0] === 0 ? radiationWeights[0] : 0;
        const [first, second, input, pressureScale] = computeModalTubeCoefficients(
          model,
          tubeResonator,
          sampleRate,
          firstRadiation
        );
        // Store the equivalent pressure-difference recurrence. Compute the small stiffness
        // term before rounding to float32 to preserve the pole frequency of a low tube.
        tubeCoefficients = Object.freeze([
          first + second - 1,
          -second,
          firstRadiation === 0 ? 0 : input
        ]);
        tubePressureScale = pressureScale;
        validateRequirement(
          ID,
          tubeCoefficients.every(isFloat),
          `${name}.tubeResonator must give finite float32 coefficients`
        );
      }
      const layout = Object.freeze({
        modeOffset,
        shapeOffset,
        stateOffset,
        contactOffset,
        phaseOffset,
        tubeOffset,
        tubePressureScale,
        tubeCoefficients,
        coupledTube,
        coupledIndex,
        modeCount: retained,
        modeIndices: Object.freeze(modeIndices),
        spectrumIndices: Object.freeze(spectrumIndices)
      });
      modeOffset += retained * MODAL_MODE_PARAMETER.length;
      shapeOffset += vertexCount * retained;
      stateOffset = phaseOffset + 1 + (tubeResonator ? MODAL_TUBE_STATE.length : 0);
      maximumModeCount = Math.max(maximumModeCount, retained);
      return layout;
    }
  );

  const outputLength = elements.length * blockFrames;
  const excitationLength = excitationCapacity * EXCITATION_RECORD_FLOATS;
  const parameterLength =
    modeOffset +
    spectra.size * MODAL_MAXIMUM_SUBSTEPS * MODAL_MIDPOINT_PARAMETER.length +
    coupledCount * MODAL_COUPLED_TUBE_PARAMETER.length;
  for (const [name, length] of Object.entries({
    outputLength,
    excitationLength,
    parameterLength,
    shapeLength: shapeOffset,
    stateLength: stateOffset
  })) {
    validateMaximumCount(ID, name, length, MAXIMUM_VIEW_LENGTH);
  }
  return Object.freeze({
    elementCount: elements.length,
    elements: Object.freeze(elementLayouts),
    sampleRate,
    blockFrames,
    excitationCapacity,
    excitationLength,
    parameterLength,
    shapeLength: Math.max(1, shapeOffset),
    stateLength: stateOffset,
    outputLength,
    drivingForceLength: outputLength,
    midpointOffset: modeOffset,
    spectrumCount: spectra.size,
    hasTube: elements.some(element => element.tubeResonator !== undefined),
    maximumModeCount,
    workgroupSize: maximumModeCount <= 32 ? 32 : 64
  });
}

/** Packs float32 propagators and radiation gains, plus vertex-major shape rows, for both backends. */
export function packModalBankParameters(
  elements: readonly ModalBankElement[],
  options: ModalBankOptions = {}
): {
  layout: ModalBankLayout;
  parameters: Float32Array<ArrayBuffer>;
  shapes: Float32Array<ArrayBuffer>;
} {
  const layout = getModalBankLayout(elements, options);
  const {sampleRate, spectrumCount, midpointOffset} = layout;
  const parameters = new Float32Array(layout.parameterLength);
  const words = new Uint32Array(parameters.buffer);
  const shapes = new Float32Array(layout.shapeLength);
  const frequencies = new Float64Array(spectrumCount);
  const dampingRatios = new Float64Array(spectrumCount);
  for (const [elementIndex, {model}] of elements.entries()) {
    const {modeIndices, spectrumIndices} = layout.elements[elementIndex];
    for (const [modeIndex, original] of modeIndices.entries()) {
      const spectrumIndex = spectrumIndices[modeIndex];
      frequencies[spectrumIndex] = model.frequencies[original];
      dampingRatios[spectrumIndex] = model.dampingRatios[original];
    }
  }

  // The response depends on frequency and damping, while mass only scales the input column.
  // Share these tables across equal poles, including equal poles on different elements.
  const spectrum = {
    ...elements[0].model,
    modeCount: spectrumCount,
    frequencies,
    dampingRatios,
    modalMasses: undefined
  };
  const sample = new ModalPropagator(spectrumCount);
  sample.configure(spectrum, sampleRate, 1 / sampleRate);
  const midpoint = new ModalPropagator(spectrumCount);
  const midpointStride = spectrumCount * MODAL_MIDPOINT_PARAMETER.length;
  for (let substeps = 1; substeps <= MODAL_MAXIMUM_SUBSTEPS; substeps++) {
    midpoint.configure(spectrum, sampleRate, 1 / (2 * sampleRate * substeps));
    let offset = midpointOffset + (substeps - 1) * midpointStride;
    for (let spectrumIndex = 0; spectrumIndex < spectrumCount; spectrumIndex++) {
      parameters[offset++] = midpoint.displacementFromVelocity[spectrumIndex];
      parameters[offset++] = midpoint.velocity[spectrumIndex] - 1;
      parameters[offset++] = midpoint.displacementFromForce[spectrumIndex];
    }
  }

  for (const [elementIndex, element] of elements.entries()) {
    const {model, driveVertex, outputGain = 1, excitationVertexIndex = 0} = element;
    const mallet: MalletProperties = element.mallet ?? MALLETS['rubber-hard'];
    const {
      material = MATERIALS.steel,
      vertexCount,
      modeShapes,
      modalMasses,
      radiationWeights
    } = model;
    const {
      modeCount,
      modeOffset,
      shapeOffset,
      stateOffset,
      contactOffset,
      phaseOffset,
      tubeOffset,
      tubeCoefficients,
      coupledTube,
      coupledIndex,
      modeIndices,
      spectrumIndices
    } = layout.elements[elementIndex];
    const gain =
      outputGain *
      (model.radiationWeightUnits === 'relative-pascal-per-modal-velocity'
        ? (model.relativeRadiationOutputGain ?? 1)
        : 1);
    const hysteresis = mallet.hysteresisDamping ?? 0;
    const inverseMass = 1 / mallet.mass;
    const {contactStiffness, contactDuration} = computeHertzianContact({
      mallet,
      surfaceYoungsModulus: material.youngsModulus,
      surfacePoissonRatio: material.poissonRatio,
      impactVelocity: 1
    });
    const durationFrames = contactDuration * sampleRate;
    validateRequirement(
      ID,
      isFloat(gain),
      `elements[${elementIndex}].outputGain must give a finite float32 pressure gain`
    );
    validateRequirement(
      ID,
      hysteresis >= 0 &&
        isFloat(hysteresis) &&
        inverseMass > 0 &&
        isFloat(inverseMass) &&
        contactStiffness > 0 &&
        isFloat(contactStiffness) &&
        durationFrames > 0 &&
        isFloat(durationFrames),
      `elements[${elementIndex}].mallet must give finite positive mass, stiffness and duration, and nonnegative hysteresis`
    );
    const header = elementIndex * MODAL_ELEMENT_PARAMETER.length;
    words.set(
      [
        modeCount,
        vertexCount,
        modeOffset,
        shapeOffset,
        stateOffset,
        contactOffset,
        driveVertex ?? vertexCount,
        excitationVertexIndex,
        phaseOffset,
        tubeOffset ?? MAXIMUM_VIEW_LENGTH
      ],
      header
    );
    parameters.set(
      [inverseMass, contactStiffness, durationFrames, hysteresis, gain],
      header + MODAL_ELEMENT_PARAMETER.inverseMass
    );
    const acceleration = element.radiationLaw === 'acceleration';
    words[header + MODAL_ELEMENT_PARAMETER.accelerationRadiation] = acceleration ? 1 : 0;
    if (coupledTube && coupledIndex !== undefined) {
      const offsets = MODAL_COUPLED_TUBE_PARAMETER;
      const base =
        midpointOffset + MODAL_MAXIMUM_SUBSTEPS * midpointStride + coupledIndex * offsets.length;
      words[header + MODAL_ELEMENT_PARAMETER.coupledOffset] = base;
      parameters.set(
        [
          coupledTube.velocityRadiationGain,
          coupledTube.accelerationPressureGain,
          coupledTube.accelerationFlowGain,
          coupledTube.couplingRate /
            (Math.sqrt(coupledTube.mass) * coupledTube.targetAngularFrequency)
        ],
        base
      );
      parameters.set(coupledTube.sampleStep, base + offsets.sample);
      parameters.set(coupledTube.halfSteps, base + offsets.midpoint);
      validateRequirement(
        ID,
        parameters.subarray(base, base + offsets.length).every(Number.isFinite),
        `elements[${elementIndex}].tubeResonator must give finite float32 two-way coefficients`
      );
    }
    if (tubeCoefficients) {
      parameters.set(tubeCoefficients, header + MODAL_ELEMENT_PARAMETER.tubeStiffness);
      if (acceleration && element.tubeResonator && tubeCoefficients[2] !== 0) {
        const tubeRadiation = computeModalTubeAccelerationGains(
          element.tubeResonator,
          sampleRate,
          model.frequencies[0]
        );
        validateRequirement(
          ID,
          tubeRadiation.every(isFloat),
          `elements[${elementIndex}].tubeResonator must give finite float32 acceleration gains`
        );
        parameters.set(tubeRadiation, header + MODAL_ELEMENT_PARAMETER.tubeRadiationDifference);
      }
    }
    for (const [modeIndex, original] of modeIndices.entries()) {
      const spectrumIndex = spectrumIndices[modeIndex];
      const inverseModalMass = 1 / (modalMasses?.[original] ?? 1);
      const offset = modeOffset + modeIndex * MODAL_MODE_PARAMETER.length;
      parameters.set(
        [
          sample.displacement[spectrumIndex] - 1,
          sample.displacementFromVelocity[spectrumIndex],
          sample.velocityFromDisplacement[spectrumIndex],
          sample.velocity[spectrumIndex] - 1,
          sample.displacementFromForce[spectrumIndex] * inverseModalMass,
          sample.velocityFromForce[spectrumIndex] * inverseModalMass,
          radiationWeights[original],
          (2 * Math.PI * frequencies[spectrumIndex]) ** 2,
          inverseModalMass
        ],
        offset
      );
      words[offset + MODAL_MODE_PARAMETER.spectrumIndex] = spectrumIndex;
      const angularFrequency = 2 * Math.PI * frequencies[spectrumIndex];
      if (acceleration && angularFrequency > 0 && radiationWeights[original] !== 0) {
        // Divide the oscillator equation by the angular frequency of the velocity resonance.
        const tube = original === 0 ? coupledTube : undefined;
        const dampingGain = tube
          ? (2 * tube.barDecayRate) / angularFrequency
          : 2 * dampingRatios[spectrumIndex];
        const forceGain = inverseModalMass / angularFrequency;
        validateRequirement(
          ID,
          isFloat(dampingGain) && isFloat(forceGain),
          `elements[${elementIndex}].radiationLaw requires finite float32 acceleration gains for mode ${original}`
        );
        parameters[offset + MODAL_MODE_PARAMETER.angularFrequency] = tube
          ? tube.barAngularFrequency ** 2 / angularFrequency
          : angularFrequency;
        parameters[offset + MODAL_MODE_PARAMETER.accelerationDamping] = dampingGain;
        parameters[offset + MODAL_MODE_PARAMETER.accelerationInverseMass] = forceGain;
      }
    }
    for (let vertexIndex = 0; vertexIndex < vertexCount; vertexIndex++) {
      for (const [modeIndex, original] of modeIndices.entries()) {
        const shape = modeShapes[vertexIndex * model.modeCount + original];
        validateRequirement(
          ID,
          Number.isFinite(shape),
          `elements[${elementIndex}].model mode shapes must be finite`
        );
        shapes[shapeOffset + vertexIndex * modeCount + modeIndex] = shape;
      }
    }
  }
  return {layout, parameters, shapes};
}
