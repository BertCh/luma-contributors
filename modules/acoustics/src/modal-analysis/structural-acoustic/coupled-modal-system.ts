// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/*
 * With velocity potential φ, v = ∇φ and p = −ρφ̇. On the wetted interface the
 * outward structural normal n_s points into fluid. For one fluid the FEM is
 *   M_s ü + K_s u − ρ Lᵀ φ̇ = f,
 *   (ρ/c²) Q φ̈ + ρ(H + Σ R/Δ) φ + ρ L u̇ = 0,
 * where L = ∫_wet N_f (N_s·n_s)ᵀ dS, Q is the volume mass integral, H is
 * the gradient integral and R is the boundary mass integral at an open end
 * with correction Δ. The coupling does no net work. For energy
 * E = (u̇ᵀ M_s u̇ + uᵀ K_s u + φ̇ᵀ M_f φ̇ + φᵀ K_f φ)/2, Ė = u̇ᵀ f.
 *
 * The bases u = Φ q, φ = Ψ r are normalized by Φᵀ M_s Φ = I and
 * Ψᵀ (ρ/c²) Q Ψ = I. Substitution gives
 *   q̈ + 2Z_s Ω_s q̇ + Ω_s² q − Γ ṙ = Φᵀ f,
 *   r̈ + 2Z_f Ω_f ṙ + Ω_f² r + Γᵀ q̇ = 0.
 * Here Γ_ab = ρ ∫_wet (Φ_a·n_s) Ψ_b dS. Each modal coordinate has units
 * kg¹ᐟ² m, so Φ has units kg⁻¹ᐟ² and Ψ has units m kg⁻¹ᐟ² s⁻¹.
 * With area in m² and density in kg/m³, Γ is in s⁻¹.
 *
 * With y = [q̇; ṙ; Ω_s q; Ω_f⁺ r⁺], ẏ = (A − D)y + Bf and E = |y|²/2,
 * where Bf adds Φᵀ f only to the structural velocity rows.
 * A is skew: its velocity block is [[0, Γ], [−Γᵀ, 0]] and each velocity/
 * position pair contributes [[0, −Ω], [Ω, 0]]. D has 2ζΩ on velocity rows
 * and zero elsewhere. A zero-frequency fluid has only a velocity row:
 * ṙ_0 + Γ_0ᵀ q is conserved and yields the static compression stiffness
 * Γ_0 Γ_0ᵀ upon elimination of ṙ_0. We retain the oscillatory modes.
 */

import {computeTetrahedralMeshSamples} from '../mesh/tetrahedral-mesh-sampling';
import {
  computeBoundaryTriangleCrossProduct,
  getTetrahedralBoundaryFaceNodes
} from '../mesh/tetrahedral-mesh';
import {validateModeCount, validatePositiveParameter} from '../modal-sampling';
import {computeSkewSymmetricSchurDecomposition} from './skew-symmetric-decomposition';
import {
  type AcousticFluid,
  type AcousticModalModel,
  AIR_AT_20_CELSIUS,
  type RadiationListener,
  type StructuralAcousticInterface,
  type StructuralModalPart
} from './structural-acoustic-types';

const ANGULAR_SCALE = 2 * Math.PI;
const ZERO_ANGULAR_FREQUENCY = 1e-8;

/** Unit-modal-mass parts and fluids coupled at surface quadrature points in metres. */
export interface CoupledModalSystemOptions {
  parts: StructuralModalPart[];
  fluids: AcousticModalModel[];
  interfaces: StructuralAcousticInterface[];
  /** Complete explicit selection of radiating structural samples. By default all samples
   * radiate except those wetted by an enclosed fluid. */
  radiatingSurfaces?: {partIndex: number; surfaceSampleIndices: Uint32Array}[];
  /** Indices of enclosed fluids, default all. Their wetted faces do not radiate outward. */
  enclosedFluidIndices?: number[];
  /** Keep at most this many coupled modes, lowest first. Defaults to all below maximumFrequency. */
  maximumModeCount?: number;
  /** Maximum coupled frequency in Hz, inclusive. Defaults to no limit. */
  maximumFrequency?: number;
}

/** Transferable coupled modes in energy coordinates (each state row has units J¹ᐟ²). */
export interface CoupledModalSystem {
  structuralModeCount: number;
  fluidModeCount: number;
  /** Prefix offsets including the total at the end. */
  partModeOffsets: Int32Array;
  /** Prefix offsets including the total at the end, relative to the first fluid mode. */
  fluidModeOffsets: Int32Array;
  /** Uncoupled structural frequencies in Hz. */
  structuralFrequencies: Float64Array;
  /** Uncoupled acoustic frequencies in Hz. */
  fluidFrequencies: Float64Array;
  structuralDampingRatios: Float64Array;
  fluidDampingRatios: Float64Array;
  /** Γ, in s⁻¹, row-major with structural rows and fluid columns. */
  couplingMatrix: Float64Array;
  stateSize: number;
  modeCount: number;
  /** Coupled frequencies in Hz, ascending. */
  frequencies: Float64Array;
  /** Dimensionless coupled damping ratios from the phase-averaged modal decay rates. */
  dampingRatios: Float64Array;
  /** e, f pairs with Ae = ωf and Af = −ωe, packed mode × phase × state row.
   * Rows are structural velocities, fluid velocities, structural Ωq and fluid Ωr.
   * The last group includes only fluids' modes with angular frequency above 1e-8 rad/s. */
  modeStateVectors: Float64Array;
  /** Phase-averaged fraction of mode energy in structural rows, 0..1. */
  structuralEnergyFractions: Float64Array;
  /** Index of the uncoupled mode with the largest phase-averaged energy, structural then fluid. */
  dominantUncoupledModes: Int32Array;
  /** Radiation sources in the rotating frame, with two phases per mode. */
  radiation: {
    /** Packed mode × phase in m³/s per unit state amplitude. */
    volumeVelocities: Float64Array;
    /** Packed mode × phase × xyz in m⁴/s per unit state amplitude. */
    dipoleMoments: Float64Array;
    /** Second moments Σ U_s s sᵀ in m⁵/s per unit state amplitude, with centroid-relative
     * source offsets s in metres. Packed at
     * `(2 * mode + phase) * 6` in xx, yy, zz, xy, xz, yz order.
     * Older systems may omit these moments. Newly assembled systems always include them. */
    quadrupoleMoments?: Float64Array;
    /** Area-weighted source centroid xyz in metres. */
    centroid: Float64Array;
    /** Spatially resolved readout for radiating open ends, in fluid, opening and face order.
     * Older coupled systems may omit it. */
    openingSamples?: {
      /** Packed face centroids in metres. */
      positions: Float64Array;
      /** Packed unit normals pointing from the cavity into the exterior. */
      normals: Float64Array;
      /** One area in m² per face. */
      areas: Float64Array;
      /** Mean outward normal velocity, in m/s per unit state amplitude.
       * Packed face × coupled mode × phase. */
      normalVelocityCoefficients: Float64Array;
    };
  };
}

/** Assembles the reduced coupling in s⁻¹, solves the energy-coordinate modes, and projects
 * compact-source volume velocities (m³/s) and their first and second spatial moments
 * (m⁴/s and m⁵/s). */
export function createCoupledModalSystem(options: CoupledModalSystemOptions): CoupledModalSystem {
  const {
    parts,
    fluids,
    interfaces,
    maximumModeCount = Infinity,
    maximumFrequency = Infinity
  } = options;
  if (maximumModeCount !== Infinity) {
    validateModeCount(maximumModeCount);
  }
  if (!(maximumFrequency >= 0)) {
    throw new RangeError('Coupled maximumFrequency must be nonnegative in Hz.');
  }

  const structural = packModalData(parts.map(part => part.modal));
  const acoustic = packModalData(fluids);
  const structuralModeCount = structural.frequencies.length;
  const fluidModeCount = acoustic.frequencies.length;
  const velocityCount = structuralModeCount + fluidModeCount;
  const angularFrequencies = new Float64Array(velocityCount);
  angularFrequencies.set(structural.frequencies.map(frequency => ANGULAR_SCALE * frequency));
  angularFrequencies.set(
    acoustic.frequencies.map(frequency => ANGULAR_SCALE * frequency),
    structuralModeCount
  );
  const velocityDamping = new Float64Array(velocityCount);
  velocityDamping.set(
    structural.dampingRatios.map((ratio, mode) => 2 * ratio * angularFrequencies[mode])
  );
  velocityDamping.set(
    acoustic.dampingRatios.map(
      (ratio, mode) => 2 * ratio * angularFrequencies[structuralModeCount + mode]
    ),
    structuralModeCount
  );

  const positionRows = new Int32Array(velocityCount).fill(-1);
  let stateSize = velocityCount;
  for (let mode = 0; mode < velocityCount; mode++) {
    if (mode < structuralModeCount || angularFrequencies[mode] > ZERO_ANGULAR_FREQUENCY) {
      positionRows[mode] = stateSize++;
    }
  }

  const couplingMatrix = new Float64Array(structuralModeCount * fluidModeCount);
  for (const {partIndex, fluidIndex, surfaceSampleIndices} of interfaces) {
    const part = parts[partIndex];
    const model = fluids[fluidIndex];
    if (!part || !model) {
      throw new RangeError('Coupled interface part or fluid index is out of range.');
    }
    addInterfaceCoupling(
      couplingMatrix,
      fluidModeCount,
      part,
      model,
      surfaceSampleIndices,
      structural.offsets[partIndex],
      acoustic.offsets[fluidIndex]
    );
  }

  const generator = new Float64Array(stateSize ** 2);
  for (let structuralMode = 0; structuralMode < structuralModeCount; structuralMode++) {
    for (let fluidMode = 0; fluidMode < fluidModeCount; fluidMode++) {
      const fluidRow = structuralModeCount + fluidMode;
      const coupling = couplingMatrix[structuralMode * fluidModeCount + fluidMode];
      generator[structuralMode * stateSize + fluidRow] = coupling;
      generator[fluidRow * stateSize + structuralMode] = -coupling;
    }
  }
  for (let mode = 0; mode < velocityCount; mode++) {
    const position = positionRows[mode];
    if (position >= 0) {
      generator[mode * stateSize + position] = -angularFrequencies[mode];
      generator[position * stateSize + mode] = angularFrequencies[mode];
    }
  }

  const {frequencies: angularSpectrum, pairVectors} = computeSkewSymmetricSchurDecomposition(
    generator,
    stateSize,
    {zeroFrequencyTolerance: ZERO_ANGULAR_FREQUENCY}
  );
  const frequencies = angularSpectrum
    .map(angularFrequency => angularFrequency / ANGULAR_SCALE)
    .filter((frequency, mode) => mode < maximumModeCount && frequency <= maximumFrequency);
  const modeCount = frequencies.length;
  const modeStateVectors = pairVectors.slice(0, 2 * modeCount * stateSize);
  const dampingRatios = new Float64Array(modeCount);
  const structuralEnergyFractions = new Float64Array(modeCount);
  const dominantUncoupledModes = new Int32Array(modeCount);
  for (let mode = 0; mode < modeCount; mode++) {
    const first = mode * 2 * stateSize;
    const second = first + stateSize;
    let decayRate = 0;
    let structuralEnergy = 0;
    let dominantEnergy = -1;
    for (let uncoupled = 0; uncoupled < velocityCount; uncoupled++) {
      const velocityEnergy =
        (modeStateVectors[first + uncoupled] ** 2 + modeStateVectors[second + uncoupled] ** 2) / 2;
      decayRate += velocityDamping[uncoupled] * velocityEnergy;
      const position = positionRows[uncoupled];
      const energy =
        position < 0
          ? velocityEnergy
          : velocityEnergy +
            (modeStateVectors[first + position] ** 2 + modeStateVectors[second + position] ** 2) /
              2;
      if (uncoupled < structuralModeCount) {
        structuralEnergy += energy;
      }
      if (energy > dominantEnergy) {
        dominantEnergy = energy;
        dominantUncoupledModes[mode] = uncoupled;
      }
    }
    // First-order, phase-averaged decay σ = (eᵀDe + fᵀDf)/2. Use when damping
    // is light relative to the oscillation and mode spacing. In a degenerate
    // subspace this retains only the selected pairs' mean decay. Dropping
    // off-diagonal damping leaves nonnegative rates and non-increasing energy.
    dampingRatios[mode] = decayRate / angularSpectrum[mode];
    structuralEnergyFractions[mode] = Math.min(1, structuralEnergy);
  }

  const sources = computeRadiationFunctionals(
    options,
    structural.offsets,
    acoustic.offsets,
    angularFrequencies,
    positionRows,
    stateSize
  );
  const radiation = {
    volumeVelocities: new Float64Array(2 * modeCount),
    dipoleMoments: new Float64Array(6 * modeCount),
    quadrupoleMoments: new Float64Array(12 * modeCount),
    centroid: sources.centroid,
    openingSamples: computeOpeningSamples(
      fluids,
      acoustic.offsets,
      structuralModeCount,
      angularFrequencies,
      positionRows,
      modeStateVectors,
      stateSize,
      2 * modeCount
    )
  };
  for (let phase = 0; phase < 2 * modeCount; phase++) {
    for (let row = 0; row < stateSize; row++) {
      const amplitude = modeStateVectors[phase * stateSize + row];
      radiation.volumeVelocities[phase] += amplitude * sources.volume[row];
      for (let axis = 0; axis < 3; axis++) {
        radiation.dipoleMoments[3 * phase + axis] += amplitude * sources.dipole[3 * row + axis];
      }
      for (let component = 0; component < 6; component++) {
        radiation.quadrupoleMoments[6 * phase + component] +=
          amplitude * sources.quadrupole[6 * row + component];
      }
    }
  }

  return {
    structuralModeCount,
    fluidModeCount,
    partModeOffsets: structural.offsets,
    fluidModeOffsets: acoustic.offsets,
    structuralFrequencies: structural.frequencies,
    fluidFrequencies: acoustic.frequencies,
    structuralDampingRatios: structural.dampingRatios,
    fluidDampingRatios: acoustic.dampingRatios,
    couplingMatrix,
    stateSize,
    modeCount,
    frequencies,
    dampingRatios,
    modeStateVectors,
    structuralEnergyFractions,
    dominantUncoupledModes,
    radiation
  };
}

/** Returns [e, f] pressure coefficients in Pa per unit state amplitude, two per mode.
 * For source offset s from the centroid, the far-field distance is r − r̂·s and the
 * spreading factor is 1/r. Expanding U̇ at t − r/c + r̂·s/c gives the positive terms
 * ρ/(4πr) [U̇ + r̂·D̈/c + (r̂ r̂ : Q⃛)/(2c²)]. The common delay r/c is omitted.
 * With Ae = ωf and Af = −ωe, amplitudes evolve as (ȧ,ḃ) = ω(−b,a).
 * For any source moment with row coefficients (M_e,M_f), its derivative has coefficients
 * ω(M_f,−M_e), its second derivative −ω²(M_e,M_f) and its third −ω³(M_f,−M_e).
 * This order-of-magnitude estimate requires k·size ≪ 1 and r ≫ size. It retains only
 * the normal-velocity (simple-source) layer. Omitting the body's pressure (dipole) layer
 * can underestimate the added-mass dipole of a thin body. */
export function computeCoupledListenerCoefficients(
  system: CoupledModalSystem,
  listener: RadiationListener,
  fluid: AcousticFluid = AIR_AT_20_CELSIUS
): Float64Array {
  validatePositiveParameter(fluid.density, 'Listener fluid density');
  validatePositiveParameter(fluid.soundSpeed, 'Listener fluid sound speed');
  const {volumeVelocities, dipoleMoments, quadrupoleMoments, centroid} = system.radiation;
  const [x, y, z] = listener.position;
  const offsetX = x - centroid[0];
  const offsetY = y - centroid[1];
  const offsetZ = z - centroid[2];
  const distance = Math.hypot(offsetX, offsetY, offsetZ);
  validatePositiveParameter(distance, 'Listener distance from radiation centroid');
  const directionX = offsetX / distance;
  const directionY = offsetY / distance;
  const directionZ = offsetZ / distance;
  const directionXX = directionX ** 2;
  const directionYY = directionY ** 2;
  const directionZZ = directionZ ** 2;
  const directionXY = 2 * directionX * directionY;
  const directionXZ = 2 * directionX * directionZ;
  const directionYZ = 2 * directionY * directionZ;
  const pressureScale = fluid.density / (4 * Math.PI * distance);
  const coefficients = new Float64Array(2 * system.modeCount);
  for (let mode = 0; mode < system.modeCount; mode++) {
    const angularFrequency = ANGULAR_SCALE * system.frequencies[mode];
    const quadrupoleScale = angularFrequency ** 3 / (2 * fluid.soundSpeed ** 2);
    for (let phase = 0; phase < 2; phase++) {
      const index = 2 * mode + phase;
      const partner = 2 * mode + (1 - phase);
      const derivativeSign = phase === 0 ? 1 : -1;
      const dipoleProjection =
        (offsetX * dipoleMoments[3 * index] +
          offsetY * dipoleMoments[3 * index + 1] +
          offsetZ * dipoleMoments[3 * index + 2]) /
        distance;
      const volumeDerivative = derivativeSign * angularFrequency * volumeVelocities[partner];
      let quadrupoleTerm = 0;
      if (quadrupoleMoments) {
        const momentOffset = 6 * partner;
        const quadrupoleProjection =
          directionXX * quadrupoleMoments[momentOffset] +
          directionYY * quadrupoleMoments[momentOffset + 1] +
          directionZZ * quadrupoleMoments[momentOffset + 2] +
          directionXY * quadrupoleMoments[momentOffset + 3] +
          directionXZ * quadrupoleMoments[momentOffset + 4] +
          directionYZ * quadrupoleMoments[momentOffset + 5];
        quadrupoleTerm = -derivativeSign * quadrupoleScale * quadrupoleProjection;
      }
      coefficients[index] =
        pressureScale *
        (volumeDerivative -
          (angularFrequency ** 2 * dipoleProjection) / fluid.soundSpeed +
          quadrupoleTerm);
    }
  }
  return coefficients;
}

function packModalData(
  models: {modeCount: number; frequencies: Float64Array; dampingRatios: Float64Array}[]
) {
  const offsets = new Int32Array(models.length + 1);
  models.forEach(({modeCount, frequencies, dampingRatios}, index) => {
    validateModeCount(modeCount);
    if (frequencies.length !== modeCount || dampingRatios.length !== modeCount) {
      throw new RangeError('Coupled modal frequencies and damping ratios must match modeCount.');
    }
    offsets[index + 1] = offsets[index] + modeCount;
  });
  const frequencies = new Float64Array(offsets[models.length]);
  const dampingRatios = new Float64Array(frequencies.length);
  models.forEach((model, index) => {
    frequencies.set(model.frequencies, offsets[index]);
    dampingRatios.set(model.dampingRatios, offsets[index]);
  });
  if (
    !frequencies.every(frequency => frequency >= 0 && Number.isFinite(frequency)) ||
    !dampingRatios.every(ratio => ratio >= 0 && Number.isFinite(ratio))
  ) {
    throw new RangeError(
      'Coupled modal frequencies and damping ratios must be finite and nonnegative.'
    );
  }
  return {offsets, frequencies, dampingRatios};
}

function addInterfaceCoupling(
  coupling: Float64Array,
  fluidModeCount: number,
  part: StructuralModalPart,
  model: AcousticModalModel,
  sampleIndices: Uint32Array,
  structuralOffset: number,
  fluidOffset: number
): void {
  const {surface} = part;
  const {mesh, potentialShapes, fluid} = model;
  validatePositiveParameter(fluid.density, 'Coupled fluid density');
  const positions = new Float64Array(3 * sampleIndices.length);
  sampleIndices.forEach((sample, index) => {
    if (sample >= surface.sampleCount) {
      throw new RangeError('Coupled interface surface sample index is out of range.');
    }
    positions.set(surface.positions.subarray(3 * sample, 3 * sample + 3), 3 * index);
  });
  if (positions.length === 0 || model.modeCount === 0 || part.modal.modeCount === 0) {
    return;
  }
  // Integrate over structural quadrature; nonmatching surface meshes use the
  // adjacent T4/T10 potential interpolant, projected to the closest tet outside.
  const {nodeIndices, weights} = computeTetrahedralMeshSamples(mesh, positions);
  for (let index = 0; index < sampleIndices.length; index++) {
    const sample = sampleIndices[index];
    const weightOffset = index * mesh.elementNodeCount;
    for (let fluidMode = 0; fluidMode < model.modeCount; fluidMode++) {
      let potential = 0;
      for (let node = 0; node < mesh.elementNodeCount; node++) {
        potential +=
          weights[weightOffset + node] *
          potentialShapes[fluidMode * mesh.nodeCount + nodeIndices[weightOffset + node]];
      }
      const weightedPotential = potential * surface.areas[sample] * fluid.density;
      for (let structuralMode = 0; structuralMode < part.modal.modeCount; structuralMode++) {
        coupling[(structuralOffset + structuralMode) * fluidModeCount + fluidOffset + fluidMode] +=
          weightedPotential *
          surface.normalDisplacements[sample * surface.modeCount + structuralMode];
      }
    }
  }
}

function selectRadiationMasks(options: CoupledModalSystemOptions): Uint8Array[] {
  const {parts, fluids, interfaces, radiatingSurfaces, enclosedFluidIndices} = options;
  const masks = parts.map(part => new Uint8Array(part.surface.sampleCount));
  if (radiatingSurfaces) {
    for (const {partIndex, surfaceSampleIndices} of radiatingSurfaces) {
      const mask = masks[partIndex];
      if (!mask) {
        throw new RangeError('Radiating part index is out of range.');
      }
      for (const sample of surfaceSampleIndices) {
        if (sample >= mask.length) {
          throw new RangeError('Radiating surface sample index is out of range.');
        }
        mask[sample] = 1;
      }
    }
  } else {
    const enclosed = new Uint8Array(fluids.length).fill(Number(!enclosedFluidIndices));
    for (const fluidIndex of enclosedFluidIndices ?? []) {
      if (!Number.isInteger(fluidIndex) || fluidIndex < 0 || fluidIndex >= fluids.length) {
        throw new RangeError('Enclosed fluid index is out of range.');
      }
      enclosed[fluidIndex] = 1;
    }
    for (const mask of masks) {
      mask.fill(1);
    }
    for (const {partIndex, fluidIndex, surfaceSampleIndices} of interfaces) {
      if (enclosed[fluidIndex]) {
        for (const sample of surfaceSampleIndices) {
          masks[partIndex][sample] = 0;
        }
      }
    }
  }
  return masks;
}

function computeRadiationFunctionals(
  options: CoupledModalSystemOptions,
  partOffsets: Int32Array,
  fluidOffsets: Int32Array,
  angularFrequencies: Float64Array,
  positionRows: Int32Array,
  stateSize: number
) {
  const {parts, fluids} = options;
  const masks = selectRadiationMasks(options);
  const centroid = new Float64Array(3);
  let totalArea = 0;
  for (const [partIndex, {surface}] of parts.entries()) {
    for (let sample = 0; sample < surface.sampleCount; sample++) {
      if (masks[partIndex][sample]) {
        const area = surface.areas[sample];
        totalArea += area;
        for (let axis = 0; axis < 3; axis++) {
          centroid[axis] += area * surface.positions[3 * sample + axis];
        }
      }
    }
  }
  for (const model of fluids) {
    for (const opening of model.openings) {
      totalArea += opening.area;
      for (let axis = 0; axis < 3; axis++) {
        centroid[axis] += opening.area * opening.centroid[axis];
      }
    }
  }
  if (totalArea > 0) {
    for (let axis = 0; axis < 3; axis++) {
      centroid[axis] /= totalArea;
    }
  }

  const volume = new Float64Array(stateSize);
  const dipole = new Float64Array(3 * stateSize);
  const quadrupole = new Float64Array(6 * stateSize);

  function addRadiationSource(
    row: number,
    flow: number,
    offsetX: number,
    offsetY: number,
    offsetZ: number
  ): void {
    volume[row] += flow;
    dipole[3 * row] += flow * offsetX;
    dipole[3 * row + 1] += flow * offsetY;
    dipole[3 * row + 2] += flow * offsetZ;
    const momentOffset = 6 * row;
    quadrupole[momentOffset] += flow * offsetX ** 2;
    quadrupole[momentOffset + 1] += flow * offsetY ** 2;
    quadrupole[momentOffset + 2] += flow * offsetZ ** 2;
    quadrupole[momentOffset + 3] += flow * offsetX * offsetY;
    quadrupole[momentOffset + 4] += flow * offsetX * offsetZ;
    quadrupole[momentOffset + 5] += flow * offsetY * offsetZ;
  }

  for (const [partIndex, {surface, modal}] of parts.entries()) {
    for (let sample = 0; sample < surface.sampleCount; sample++) {
      if (!masks[partIndex][sample]) {
        continue;
      }
      const offsetX = surface.positions[3 * sample] - centroid[0];
      const offsetY = surface.positions[3 * sample + 1] - centroid[1];
      const offsetZ = surface.positions[3 * sample + 2] - centroid[2];
      for (let mode = 0; mode < modal.modeCount; mode++) {
        const row = partOffsets[partIndex] + mode;
        const flow =
          surface.areas[sample] * surface.normalDisplacements[sample * surface.modeCount + mode];
        addRadiationSource(row, flow, offsetX, offsetY, offsetZ);
      }
    }
  }

  const structuralCount = partOffsets[parts.length];
  for (const [fluidIndex, model] of fluids.entries()) {
    for (const opening of model.openings) {
      const offsetX = opening.centroid[0] - centroid[0];
      const offsetY = opening.centroid[1] - centroid[1];
      const offsetZ = opening.centroid[2] - centroid[2];
      for (let mode = 0; mode < model.modeCount; mode++) {
        const velocityRow = structuralCount + fluidOffsets[fluidIndex] + mode;
        const row = positionRows[velocityRow];
        if (row < 0) {
          continue;
        }
        // The inertive Robin condition gives outward flow −∫ψ r/Δ.
        // The compact aperture is a point source at its area-weighted centroid.
        const flow =
          -opening.openingPotentialIntegrals[mode] /
          (opening.endCorrection * angularFrequencies[velocityRow]);
        addRadiationSource(row, flow, offsetX, offsetY, offsetZ);
      }
    }
  }
  return {volume, dipole, quadrupole, centroid};
}

function computeOpeningSamples(
  fluids: AcousticModalModel[],
  fluidOffsets: Int32Array,
  structuralModeCount: number,
  angularFrequencies: Float64Array,
  positionRows: Int32Array,
  modeStateVectors: Float64Array,
  stateSize: number,
  phaseCount: number
): CoupledModalSystem['radiation']['openingSamples'] {
  let sampleCount = 0;
  for (const {openings} of fluids) {
    for (const {boundaryTriangles} of openings) {
      sampleCount += boundaryTriangles?.length ?? 1;
    }
  }
  if (sampleCount === 0) {
    return undefined;
  }
  const positions = new Float64Array(3 * sampleCount);
  const normals = new Float64Array(3 * sampleCount);
  const areas = new Float64Array(sampleCount);
  const normalVelocityCoefficients = new Float64Array(sampleCount * phaseCount);
  const cross = new Float64Array(3);
  let sample = 0;
  for (const [fluidIndex, {mesh, modeCount, openings, potentialShapes}] of fluids.entries()) {
    if (openings.length === 0) {
      continue;
    }
    const firstFluidRow = structuralModeCount + fluidOffsets[fluidIndex];
    const faceNodes = openings.some(opening => opening.boundaryTriangles)
      ? getTetrahedralBoundaryFaceNodes(mesh)
      : undefined;
    const faceNodeCount = mesh.elementNodeCount === 10 ? 6 : 3;
    const projection = new Float64Array(modeCount * phaseCount);
    for (const opening of openings) {
      // Robin gives u_n = −φ/Δ, and the acoustic position row holds Ωr.
      for (let mode = 0; mode < modeCount; mode++) {
        const velocityRow = firstFluidRow + mode;
        const positionRow = positionRows[velocityRow];
        for (let phase = 0; phase < phaseCount; phase++) {
          projection[mode * phaseCount + phase] =
            positionRow < 0
              ? 0
              : -modeStateVectors[phase * stateSize + positionRow] /
                (opening.endCorrection * angularFrequencies[velocityRow]);
        }
      }
      if (!opening.boundaryTriangles || !faceNodes) {
        // Older acoustic models have one integrated flow and centroid per aperture.
        positions.set(opening.centroid, 3 * sample);
        normals.set(opening.normal, 3 * sample);
        areas[sample] = opening.area;
        for (let mode = 0; mode < modeCount; mode++) {
          addFaceVelocity(
            projection,
            sample,
            mode,
            opening.openingPotentialIntegrals[mode] / opening.area
          );
        }
        sample++;
        continue;
      }
      for (const triangle of opening.boundaryTriangles) {
        const firstNode = triangle * faceNodeCount;
        const first = faceNodes[firstNode];
        const second = faceNodes[firstNode + 1];
        const third = faceNodes[firstNode + 2];
        const {nodePositions, nodeCount} = mesh;
        computeBoundaryTriangleCrossProduct(nodePositions, first, second, third, cross);
        const twiceArea = Math.hypot(cross[0], cross[1], cross[2]);
        areas[sample] = twiceArea / 2;
        for (let axis = 0; axis < 3; axis++) {
          positions[3 * sample + axis] =
            (nodePositions[3 * first + axis] +
              nodePositions[3 * second + axis] +
              nodePositions[3 * third + axis]) /
            3;
          normals[3 * sample + axis] = cross[axis] / twiceArea;
        }
        // On a straight triangle the linear corner basis functions average to 1/3.
        // The quadratic corner functions integrate to zero and edge basis functions
        // average to 1/3. This preserves the integral of the FEM boundary trace.
        const firstMeanNode = firstNode + faceNodeCount - 3;
        for (let mode = 0; mode < modeCount; mode++) {
          const shapeOffset = mode * nodeCount;
          const meanPotential =
            (potentialShapes[shapeOffset + faceNodes[firstMeanNode]] +
              potentialShapes[shapeOffset + faceNodes[firstMeanNode + 1]] +
              potentialShapes[shapeOffset + faceNodes[firstMeanNode + 2]]) /
            3;
          addFaceVelocity(projection, sample, mode, meanPotential);
        }
        sample++;
      }
    }
  }

  function addFaceVelocity(
    projection: Float64Array,
    targetSample: number,
    mode: number,
    meanPotential: number
  ): void {
    const target = targetSample * phaseCount;
    const source = mode * phaseCount;
    for (let phase = 0; phase < phaseCount; phase++) {
      normalVelocityCoefficients[target + phase] += meanPotential * projection[source + phase];
    }
  }

  return {positions, normals, areas, normalVelocityCoefficients};
}
