// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createUnitQuadrature, validatePositiveParameter} from './modal-sampling';
import {computeBesselJ, computeBesselY} from './special-functions';

/** Air properties and reference distance for pressure radiation. */
export interface RadiationOptions {
  /** Air density in kg/m³. Defaults to 1.204. */
  airDensity?: number;
  /** Sound speed in metres per second. Defaults to 343. */
  speedOfSound?: number;
  /** Listener distance in metres. Defaults to 1. */
  listenerDistance?: number;
}

/** Surface quadrature for mass-normalized +z shapes (kg⁻¹ᐟ²), in sample-major order.
 * xyz positions are in metres, areas are in m², and optional packed xyz normals are unit vectors. */
export interface ModalSurfaceSamples {
  modeShapes: Float32Array | Float64Array;
  modeCount: number;
  samplePositions: Float32Array | Float64Array;
  sampleAreas: Float64Array;
  sampleNormals?: Float32Array;
}

/** Selects the acoustic model of a vibrating mid-surface. */
export type SurfaceRadiationModel = 'monopole-surface' | 'thin-body-dipole';

/** Across-width phase model for a thin strip translating along +z. */
export type StripCrossSection = 'axial-line' | 'lamb-strip';

/** One mid-surface quadrature for transverse (+z) motion. Positions are in metres,
 * areas in m², and frequencies in Hz. The modal arrays are sample-major. */
export type ThinBodyRadiationSamples = Pick<
  ModalSurfaceSamples,
  'samplePositions' | 'sampleAreas' | 'modeCount'
> & {
  frequencies: Float64Array;
} & (
    | {
        /** +z shapes on an axial line along x, in kg⁻¹ᐟ² for unit-mass modes. */
        modeShapes: ModalSurfaceSamples['modeShapes'];
        /** Width in metres, constant or one value per axial sample. Areas include width. */
        stripWidth: number | Float64Array;
        /** Defaults to axial-line. Lamb-strip retains the phase across the strip width. */
        stripCrossSection?: StripCrossSection;
      }
    | {
        /** Signed velocity potential jump per unit modal velocity on an xy plate.
         * Multiplication by iρω gives the pressure jump for the exp(iωt) convention. */
        potentialJumps: Float64Array;
      }
  );

/**
 * Computes far-field pressure per unit modal velocity, in Pa, at the reference distance.
 * Each sample radiates as a normal force dipole with strength equal to its pressure
 * jump times area. The outgoing plane-wave phase is retained across the entire body.
 * The result is the square root of mean squared pressure over the full solid angle.
 *
 * Lamb's translating strip has added mass ρπb²/4 per unit length. Dividing by
 * area per unit length gives ρπb/4, which multiplies the local transverse acceleration
 * to give the mean jump. Lamb-strip retains the phase of the elliptic jump across y.
 * For a plate, supply the potential jump from compact two-sided fluid loading.
 */
export function computeThinBodyRadiationWeights(
  input: ThinBodyRadiationSamples,
  options: RadiationOptions = {}
): Float64Array {
  return integrateThinBodyRadiation(input, options);
}

function integrateThinBodyRadiation(
  input: ThinBodyRadiationSamples,
  options: RadiationOptions,
  axialPowerCorrection?: (wavenumber: number, transverseSineSquared: number) => number
): Float64Array {
  const {airDensity = 1.204, speedOfSound = 343, listenerDistance = 1} = options;
  validatePositiveParameter(airDensity, 'airDensity');
  validatePositiveParameter(speedOfSound, 'speedOfSound');
  validatePositiveParameter(listenerDistance, 'listenerDistance');
  const {samplePositions, sampleAreas, frequencies, modeCount} = input;
  const sampleCount = sampleAreas.length;
  const isStrip = 'stripWidth' in input;
  const amplitudes = isStrip ? input.modeShapes : input.potentialJumps;
  if (
    samplePositions.length !== 3 * sampleCount ||
    amplitudes.length !== sampleCount * modeCount ||
    frequencies.length !== modeCount ||
    (isStrip && typeof input.stripWidth !== 'number' && input.stripWidth.length !== sampleCount)
  ) {
    throw new RangeError('Thin-body radiation arrays must match the sample and mode counts');
  }
  const weights = new Float64Array(modeCount);
  if (!sampleCount || !modeCount) return weights;

  const {positionsX, positionsY, extentX, extentY} = centerPlanarSamples(samplePositions);
  const scales = new Float64Array(sampleCount);
  const stripWidthGroups =
    isStrip && input.stripCrossSection === 'lamb-strip' ? new Map<number, number>() : undefined;
  const widthGroupIndices = stripWidthGroups && new Uint32Array(sampleCount);
  let maximumWidth = 0;
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    let addedMassLength = 1;
    if (isStrip) {
      const width =
        typeof input.stripWidth === 'number' ? input.stripWidth : input.stripWidth[sampleIndex];
      validatePositiveParameter(width, 'stripWidth');
      addedMassLength = (Math.PI * width) / 4;
      if (stripWidthGroups && widthGroupIndices) {
        let groupIndex = stripWidthGroups.get(width);
        if (groupIndex === undefined) {
          groupIndex = stripWidthGroups.size;
          stripWidthGroups.set(width, groupIndex);
        }
        widthGroupIndices[sampleIndex] = groupIndex;
        maximumWidth = Math.max(maximumWidth, width);
      }
    }
    scales[sampleIndex] = sampleAreas[sampleIndex] * addedMassLength;
  }
  const strengths = new Float64Array(sampleCount);
  const stripWidths = stripWidthGroups && Float64Array.from(stripWidthGroups.keys());
  const extent =
    isStrip && !stripWidths ? extentX : Math.hypot(extentX, isStrip ? maximumWidth : extentY);
  const pressureScale = airDensity / (4 * Math.PI * listenerDistance);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const frequency = frequencies[modeIndex];
    if (frequency === 0) continue;
    validatePositiveParameter(frequency, 'frequency');
    const angularFrequency = 2 * Math.PI * frequency;
    const wavenumber = angularFrequency / speedOfSound;
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      strengths[sampleIndex] =
        amplitudes[sampleIndex * modeCount + modeIndex] * scales[sampleIndex];
    }
    const phaseSpan = wavenumber * extent;
    const {nodes, weights: angularWeights} = createUnitQuadrature(
      Math.max(12, Math.ceil(phaseSpan / 2) + 4)
    );
    let meanSquare = 0;
    if (stripWidths && widthGroupIndices) {
      meanSquare = computeLambStripMeanSquare(
        positionsX,
        strengths,
        stripWidths,
        widthGroupIndices,
        wavenumber,
        maximumWidth,
        nodes,
        angularWeights
      );
    } else if (isStrip) {
      // At axial direction cosine μ, the azimuthal mean of normal directivity²
      // is (1 − μ²)/2. Real source strengths make the power even in μ.
      for (let index = 0; index < nodes.length; index++) {
        const axialCosine = nodes[index];
        const transverseSineSquared = 1 - axialCosine ** 2;
        const correction = axialPowerCorrection?.(wavenumber, transverseSineSquared) ?? 1;
        meanSquare +=
          ((angularWeights[index] * transverseSineSquared) / 2) *
          correction *
          computeDirectionalPower(positionsX, positionsY, strengths, wavenumber * axialCosine, 0);
      }
    } else {
      meanSquare = computePlanarMeanSquare(
        positionsX,
        positionsY,
        strengths,
        wavenumber,
        phaseSpan,
        nodes,
        angularWeights,
        true
      );
    }
    weights[modeIndex] = pressureScale * angularFrequency * wavenumber * Math.sqrt(meanSquare);
  }
  return weights;
}

function computeLambStripMeanSquare(
  positionsX: Float64Array,
  strengths: Float64Array,
  stripWidths: Float64Array,
  widthGroupIndices: Uint32Array,
  wavenumber: number,
  maximumWidth: number,
  nodes: Float64Array,
  angularWeights: Float64Array
): number {
  const angleCount = Math.max(16, Math.ceil(wavenumber * maximumWidth) + 8);
  const realByWidth = new Float64Array(stripWidths.length);
  const imaginaryByWidth = new Float64Array(stripWidths.length);
  let meanSquare = 0;
  for (let index = 0; index < nodes.length; index++) {
    const axialCosine = nodes[index];
    const transverseCosineSquared = 1 - axialCosine ** 2;
    const transverseCosine = Math.sqrt(transverseCosineSquared);
    const axialWavenumber = wavenumber * axialCosine;
    realByWidth.fill(0);
    imaginaryByWidth.fill(0);
    // Samples of the same width share a transverse form factor.
    for (let sampleIndex = 0; sampleIndex < strengths.length; sampleIndex++) {
      const phase = axialWavenumber * positionsX[sampleIndex];
      const groupIndex = widthGroupIndices[sampleIndex];
      realByWidth[groupIndex] += strengths[sampleIndex] * Math.cos(phase);
      imaginaryByWidth[groupIndex] -= strengths[sampleIndex] * Math.sin(phase);
    }
    // The even width transform and squared normal directivity give quadrant symmetry.
    for (let angleIndex = 0; angleIndex < angleCount; angleIndex++) {
      const angle = (Math.PI * (angleIndex + 0.5)) / (2 * angleCount);
      const widthWavenumber = wavenumber * transverseCosine * Math.cos(angle);
      let real = 0;
      let imaginary = 0;
      for (let groupIndex = 0; groupIndex < stripWidths.length; groupIndex++) {
        const phase = (widthWavenumber * stripWidths[groupIndex]) / 2;
        const formFactor =
          phase < 1e-4 ? 1 - phase ** 2 / 8 : (2 * computeBesselJ(1, phase)) / phase;
        real += realByWidth[groupIndex] * formFactor;
        imaginary += imaginaryByWidth[groupIndex] * formFactor;
      }
      const normalCosineSquared = transverseCosineSquared * Math.sin(angle) ** 2;
      meanSquare +=
        ((angularWeights[index] * normalCosineSquared) / angleCount) * (real ** 2 + imaginary ** 2);
    }
  }
  return meanSquare;
}

/** Axial quadrature for a circular tube in transverse (+z) motion. */
export interface SlenderTubeRadiationSamples {
  /** Modal frequencies in Hz. */
  frequencies: Float64Array;
  /** Number of modes per axial sample. */
  modeCount: number;
  /** Sample-major transverse displacement per unit modal coordinate, in kg⁻¹ᐟ². */
  modeShapes: ModalSurfaceSamples['modeShapes'];
  /** Packed xyz positions in metres along the x axis. */
  samplePositions: ModalSurfaceSamples['samplePositions'];
  /** Axial quadrature lengths in metres. */
  sampleLengths: Float64Array;
  /** Outer tube radius in metres. */
  outerRadius: number;
  /** Compact (default) uses the line dipole. Rigid-cylinder uses the exterior n = 1 response. */
  crossSection?: 'compact' | 'rigid-cylinder';
}

/**
 * Computes spherical RMS far-field pressure in Pa per unit modal velocity for a
 * slender tube in transverse motion. In the compact limit each section translates
 * as a dipole with the displaced plus added area, 2πa², per unit axial length.
 * The rigid-cylinder option corrects this response for the transverse acoustic phase.
 */
export function computeSlenderTubeRadiationWeights(
  input: SlenderTubeRadiationSamples,
  options: RadiationOptions = {}
): Float64Array {
  const {outerRadius, sampleLengths, crossSection = 'compact', ...samples} = input;
  validatePositiveParameter(outerRadius, 'outerRadius');
  // Choose an equivalent strip whose added area πb²/4 equals 2πa².
  const stripWidth = 2 * Math.SQRT2 * outerRadius;
  return integrateThinBodyRadiation(
    {
      ...samples,
      sampleAreas: sampleLengths.map(length => stripWidth * length),
      stripWidth,
      stripCrossSection: 'axial-line'
    },
    options,
    crossSection === 'rigid-cylinder'
      ? (wavenumber, transverseSineSquared) =>
          computeRigidCylinderCorrection(
            wavenumber * outerRadius * Math.sqrt(transverseSineSquared)
          ) ** 2
      : undefined
  );
}

function computeRigidCylinderCorrection(phase: number): number {
  // The omitted x² log(x) term is at roundoff for these small arguments.
  if (phase < 1e-8) return 1;
  // Junger & Feit, ch. 7: the exterior n = 1 solution uses the radial Hankel derivative.
  // H₁′(x) = H₀(x) − H₁(x)/x. Its leading magnitude is 2/(πx²).
  const realDerivative = computeBesselJ(0, phase) - computeBesselJ(1, phase) / phase;
  const imaginaryDerivative = computeBesselY(0, phase) - computeBesselY(1, phase) / phase;
  return 2 / Math.PI / (phase ** 2 * Math.hypot(realDerivative, imaginaryDerivative));
}

/** Surface quadrature for a vibrating plate in the xy plane. */
export type BoxedPlateRadiationSamples = Pick<
  ModalSurfaceSamples,
  'modeCount' | 'samplePositions' | 'sampleAreas'
> & {
  /** Modal frequencies in Hz. */
  frequencies: Float64Array;
  /** Sample-major normal velocity per unit modal velocity, in kg⁻¹ᐟ² for unit-mass modes. */
  modeShapes: ModalSurfaceSamples['modeShapes'];
};

/**
 * Computes spherical RMS far-field pressure in Pa per unit modal velocity for a
 * plate on a closed box, modeled as a simple-source surface in full space.
 * Positions are in metres (z is ignored), and sample areas are in m².
 */
export function computeBoxedPlateRadiationWeights(
  input: BoxedPlateRadiationSamples,
  options: RadiationOptions = {}
): Float64Array {
  const {airDensity = 1.204, speedOfSound = 343, listenerDistance = 1} = options;
  validatePositiveParameter(airDensity, 'airDensity');
  validatePositiveParameter(speedOfSound, 'speedOfSound');
  validatePositiveParameter(listenerDistance, 'listenerDistance');
  const {frequencies, modeCount, modeShapes, samplePositions, sampleAreas} = input;
  const sampleCount = sampleAreas.length;
  if (
    samplePositions.length !== 3 * sampleCount ||
    modeShapes.length !== sampleCount * modeCount ||
    frequencies.length !== modeCount
  ) {
    throw new RangeError('Boxed plate radiation arrays must match the sample and mode counts');
  }
  const weights = new Float64Array(modeCount);
  if (!sampleCount || !modeCount) return weights;

  const {positionsX, positionsY, extentX, extentY} = centerPlanarSamples(samplePositions);
  const extent = Math.hypot(extentX, extentY);
  const strengths = new Float64Array(sampleCount);
  const pressureScale = airDensity / (4 * Math.PI * listenerDistance);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const frequency = frequencies[modeIndex];
    if (frequency === 0) continue;
    validatePositiveParameter(frequency, 'frequency');
    const angularFrequency = 2 * Math.PI * frequency;
    const wavenumber = angularFrequency / speedOfSound;
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      strengths[sampleIndex] =
        modeShapes[sampleIndex * modeCount + modeIndex] * sampleAreas[sampleIndex];
    }
    const phaseSpan = wavenumber * extent;
    const {nodes, weights: angularWeights} = createUnitQuadrature(
      Math.max(12, Math.ceil(phaseSpan / 2) + 4)
    );
    const meanSquare = computePlanarMeanSquare(
      positionsX,
      positionsY,
      strengths,
      wavenumber,
      phaseSpan,
      nodes,
      angularWeights,
      false
    );
    weights[modeIndex] = pressureScale * angularFrequency * Math.sqrt(meanSquare);
  }
  return weights;
}

/**
 * Integrates the coherent radiation of point volume sources over the full sphere.
 * Positions are packed xyz in metres and strengths are sample-major signed volume
 * velocities (m² kg⁻¹ᐟ² per unit mass-normalized modal velocity). Returns spherical
 * RMS far-field pressure amplitudes per unit modal velocity, with an optional
 * prefix of sources integrated separately for radiation damping.
 */
export function computeSphericalMonopoleRadiation(
  input: {
    frequencies: Float64Array;
    samplePositions: Float64Array;
    volumeVelocities: Float64Array;
    primarySampleCount?: number;
  },
  options: RadiationOptions = {}
): {pressure: Float64Array; primaryPressure: Float64Array} {
  const {airDensity = 1.204, speedOfSound = 343, listenerDistance = 1} = options;
  validatePositiveParameter(airDensity, 'airDensity');
  validatePositiveParameter(speedOfSound, 'speedOfSound');
  validatePositiveParameter(listenerDistance, 'listenerDistance');
  const {frequencies, samplePositions, volumeVelocities, primarySampleCount = 0} = input;
  const sampleCount = samplePositions.length / 3;
  const modeCount = frequencies.length;
  if (
    !Number.isInteger(sampleCount) ||
    volumeVelocities.length !== sampleCount * modeCount ||
    !Number.isInteger(primarySampleCount) ||
    primarySampleCount < 0 ||
    primarySampleCount > sampleCount
  ) {
    throw new RangeError(
      'Spherical monopole radiation arrays must match the sample and mode counts'
    );
  }
  const pressure = new Float64Array(modeCount);
  const primaryPressure = new Float64Array(modeCount);
  if (!sampleCount) return {pressure, primaryPressure};

  const minimum = new Float64Array(3).fill(Infinity);
  const maximum = new Float64Array(3).fill(-Infinity);
  for (let index = 0; index < samplePositions.length; index++) {
    const axis = index % 3;
    minimum[axis] = Math.min(minimum[axis], samplePositions[index]);
    maximum[axis] = Math.max(maximum[axis], samplePositions[index]);
  }
  const extents = maximum.map((value, axis) => value - minimum[axis]);
  const polarAxis = extents.indexOf(Math.max(...extents));
  const firstAzimuthAxis = (polarAxis + 1) % 3;
  const secondAzimuthAxis = (polarAxis + 2) % 3;
  const center = maximum.map((value, axis) => (value + minimum[axis]) / 2);
  const polarPositions = new Float64Array(sampleCount);
  const firstAzimuthPositions = new Float64Array(sampleCount);
  const secondAzimuthPositions = new Float64Array(sampleCount);
  const strengths = new Float64Array(sampleCount);
  for (let sample = 0; sample < sampleCount; sample++) {
    polarPositions[sample] = samplePositions[3 * sample + polarAxis] - center[polarAxis];
    firstAzimuthPositions[sample] =
      samplePositions[3 * sample + firstAzimuthAxis] - center[firstAzimuthAxis];
    secondAzimuthPositions[sample] =
      samplePositions[3 * sample + secondAzimuthAxis] - center[secondAzimuthAxis];
  }
  const transverseSpan = Math.hypot(extents[firstAzimuthAxis], extents[secondAzimuthAxis]);
  for (const [mode, frequency] of frequencies.entries()) {
    if (frequency === 0) continue;
    validatePositiveParameter(frequency, 'frequency');
    const angularFrequency = 2 * Math.PI * frequency;
    const wavenumber = angularFrequency / speedOfSound;
    for (let sample = 0; sample < sampleCount; sample++) {
      strengths[sample] = volumeVelocities[sample * modeCount + mode];
    }
    const polarPhase = wavenumber * extents[polarAxis];
    const azimuthPhase = wavenumber * transverseSpan;
    const polar = createUnitQuadrature(
      Math.max(12, Math.ceil(Math.hypot(polarPhase, azimuthPhase) / 2) + 6)
    );
    const azimuthCount = Math.max(12, 2 * Math.ceil(azimuthPhase / 2 + 6));
    const azimuthCosines = new Float64Array(azimuthCount);
    const azimuthSines = new Float64Array(azimuthCount);
    for (let azimuth = 0; azimuth < azimuthCount; azimuth++) {
      const angle = (2 * Math.PI * azimuth) / azimuthCount;
      azimuthCosines[azimuth] = Math.cos(angle);
      azimuthSines[azimuth] = Math.sin(angle);
    }
    let meanSquare = 0;
    let primaryMeanSquare = 0;
    // For real source strengths, power is antipodally symmetric. Integrate one
    // hemisphere in direction cosine and azimuth, with weights normalized to one.
    for (const [polarIndex, cosine] of polar.nodes.entries()) {
      const polarWave = wavenumber * cosine;
      const azimuthWave = wavenumber * Math.sqrt(1 - cosine ** 2);
      const weight = polar.weights[polarIndex] / azimuthCount;
      for (let azimuth = 0; azimuth < azimuthCount; azimuth++) {
        const firstWave = azimuthWave * azimuthCosines[azimuth];
        const secondWave = azimuthWave * azimuthSines[azimuth];
        let real = 0;
        let imaginary = 0;
        for (let sample = 0; sample < primarySampleCount; sample++) {
          const phase =
            polarWave * polarPositions[sample] +
            firstWave * firstAzimuthPositions[sample] +
            secondWave * secondAzimuthPositions[sample];
          real += strengths[sample] * Math.cos(phase);
          imaginary += strengths[sample] * Math.sin(phase);
        }
        primaryMeanSquare += weight * (real * real + imaginary * imaginary);
        for (let sample = primarySampleCount; sample < sampleCount; sample++) {
          const phase =
            polarWave * polarPositions[sample] +
            firstWave * firstAzimuthPositions[sample] +
            secondWave * secondAzimuthPositions[sample];
          real += strengths[sample] * Math.cos(phase);
          imaginary += strengths[sample] * Math.sin(phase);
        }
        meanSquare += weight * (real * real + imaginary * imaginary);
      }
    }
    const scale = (airDensity * angularFrequency) / (4 * Math.PI * listenerDistance);
    pressure[mode] = scale * Math.sqrt(meanSquare);
    primaryPressure[mode] = scale * Math.sqrt(primaryMeanSquare);
  }
  return {pressure, primaryPressure};
}

function centerPlanarSamples(samplePositions: ModalSurfaceSamples['samplePositions']) {
  const sampleCount = samplePositions.length / 3;
  const positionsX = new Float64Array(sampleCount);
  const positionsY = new Float64Array(sampleCount);
  let minimumX = 0;
  let maximumX = 0;
  let minimumY = 0;
  let maximumY = 0;
  // Translate to the first sample to remove the common phase from the power integral.
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    positionsX[sampleIndex] = samplePositions[3 * sampleIndex] - samplePositions[0];
    positionsY[sampleIndex] = samplePositions[3 * sampleIndex + 1] - samplePositions[1];
    minimumX = Math.min(minimumX, positionsX[sampleIndex]);
    maximumX = Math.max(maximumX, positionsX[sampleIndex]);
    minimumY = Math.min(minimumY, positionsY[sampleIndex]);
    maximumY = Math.max(maximumY, positionsY[sampleIndex]);
  }
  return {positionsX, positionsY, extentX: maximumX - minimumX, extentY: maximumY - minimumY};
}

function computePlanarMeanSquare(
  positionsX: Float64Array,
  positionsY: Float64Array,
  strengths: Float64Array,
  wavenumber: number,
  phaseSpan: number,
  nodes: Float64Array,
  angularWeights: Float64Array,
  dipole: boolean
): number {
  // Both hemispheres have the same power. On one hemisphere the normal cosine
  // is uniform in [0, 1], and reversing the in-plane direction preserves power.
  const angleCount = Math.max(24, Math.ceil(phaseSpan) + 8);
  let meanSquare = 0;
  for (let angleIndex = 0; angleIndex < angleCount; angleIndex++) {
    const angle = (Math.PI * (angleIndex + 0.5)) / angleCount;
    const azimuthX = Math.cos(angle);
    const azimuthY = Math.sin(angle);
    for (let index = 0; index < nodes.length; index++) {
      const normalCosine = nodes[index];
      const planarWavenumber = wavenumber * Math.sqrt(1 - normalCosine ** 2);
      const directivitySquared = dipole ? normalCosine ** 2 : 1;
      meanSquare +=
        ((angularWeights[index] * directivitySquared) / angleCount) *
        computeDirectionalPower(
          positionsX,
          positionsY,
          strengths,
          planarWavenumber * azimuthX,
          planarWavenumber * azimuthY
        );
    }
  }
  return meanSquare;
}

/** Converts spherical-mean pressure weights to damping of unit-mass modes. @internal */
export function computeThinBodyRadiationDampingRatios(
  frequencies: Float64Array,
  weights: Float64Array,
  options: RadiationOptions = {}
): Float64Array {
  const {airDensity = 1.204, speedOfSound = 343, listenerDistance = 1} = options;
  // For unit peak modal velocity, E = 1/2 and the cycle-mean power through the
  // sphere is 4πr² |p|²/(2ρc). The loss ratio is P/(2Eω).
  const scale = listenerDistance ** 2 / (airDensity * speedOfSound);
  return weights.map((weight, index) =>
    frequencies[index] > 0 ? (scale * weight ** 2) / frequencies[index] : 0
  );
}

function computeDirectionalPower(
  positionsX: Float64Array,
  positionsY: Float64Array,
  strengths: Float64Array,
  wavenumberX: number,
  wavenumberY: number
): number {
  let real = 0;
  let imaginary = 0;
  for (let sampleIndex = 0; sampleIndex < strengths.length; sampleIndex++) {
    const phase = wavenumberX * positionsX[sampleIndex] + wavenumberY * positionsY[sampleIndex];
    real += strengths[sampleIndex] * Math.cos(phase);
    imaginary -= strengths[sampleIndex] * Math.sin(phase);
  }
  return real ** 2 + imaginary ** 2;
}

/** Signed projected volume displacement (m² kg⁻¹ᐟ²) and dipole magnitude (m³ kg⁻¹ᐟ²)
 * per unit modal coordinate, in mode order. */
export interface ModalMultipoleMoments {
  volumeDisplacements: Float64Array;
  dipoleMoments: Float64Array;
}

/** Integrates signed volume and centroid-relative dipole moments, projecting unit normals onto +z. */
export function computeModalMultipoleMoments(input: ModalSurfaceSamples): ModalMultipoleMoments {
  const {modeShapes, modeCount, samplePositions, sampleAreas, sampleNormals} = input;
  let totalArea = 0;
  let centroidX = 0;
  let centroidY = 0;
  let centroidZ = 0;
  for (let sampleIndex = 0; sampleIndex < sampleAreas.length; sampleIndex++) {
    const positionIndex = 3 * sampleIndex;
    const area = sampleAreas[sampleIndex];
    totalArea += area;
    centroidX += area * samplePositions[positionIndex];
    centroidY += area * samplePositions[positionIndex + 1];
    centroidZ += area * samplePositions[positionIndex + 2];
  }

  const moments = {
    volumeDisplacements: new Float64Array(modeCount),
    dipoleMoments: new Float64Array(modeCount)
  };
  if (totalArea === 0) {
    return moments;
  }
  centroidX /= totalArea;
  centroidY /= totalArea;
  centroidZ /= totalArea;

  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    let volume = 0;
    let dipoleX = 0;
    let dipoleY = 0;
    let dipoleZ = 0;
    for (let sampleIndex = 0; sampleIndex < sampleAreas.length; sampleIndex++) {
      const positionIndex = 3 * sampleIndex;
      const projectedVolume =
        modeShapes[sampleIndex * modeCount + modeIndex] *
        sampleAreas[sampleIndex] *
        (sampleNormals ? sampleNormals[positionIndex + 2] : 1);
      volume += projectedVolume;
      dipoleX += projectedVolume * (samplePositions[positionIndex] - centroidX);
      dipoleY += projectedVolume * (samplePositions[positionIndex + 1] - centroidY);
      dipoleZ += projectedVolume * (samplePositions[positionIndex + 2] - centroidZ);
    }
    moments.volumeDisplacements[modeIndex] = volume;
    moments.dipoleMoments[modeIndex] = Math.hypot(dipoleX, dipoleY, dipoleZ);
  }
  return moments;
}

/**
 * Estimates far-field pressure amplitude per unit modal velocity at frequencies in Hz.
 * Differentiating the volume velocity contributes one factor of ω. The dipole contributes
 * kD/√3 using the angular mean cos² = 1/3. These terms approximate a compact simple
 * source for acoustic wavenumber times source size much less than one.
 */
export function computeRadiationWeightsFromSurface(
  input: ModalSurfaceSamples & {frequencies: Float64Array},
  options: RadiationOptions = {},
  moments = computeModalMultipoleMoments(input)
): Float64Array {
  return computeRadiationWeightsFromMoments(input.frequencies, moments, options, input.modeCount);
}

/** Converts preintegrated compact moments to pressure per unit modal velocity. @internal */
export function computeRadiationWeightsFromMoments(
  frequencies: Float64Array,
  moments: ModalMultipoleMoments,
  options: RadiationOptions,
  modeCount = frequencies.length
): Float64Array {
  const {airDensity = 1.204, speedOfSound = 343, listenerDistance = 1} = options;
  const pressureScale = airDensity / (4 * Math.PI * listenerDistance);
  const weights = new Float64Array(modeCount);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const angularFrequency = 2 * Math.PI * frequencies[modeIndex];
    weights[modeIndex] =
      pressureScale *
      angularFrequency *
      Math.hypot(
        moments.volumeDisplacements[modeIndex],
        (angularFrequency * moments.dipoleMoments[modeIndex]) / (speedOfSound * Math.sqrt(3))
      );
  }
  return weights;
}

/**
 * Converts volume-like gains in place to relative pressure per modal velocity. The first
 * radiating mode sets the reference frequency and has weight 1. Returns its original gain.
 * @internal
 */
export function normalizeRadiationWeights(
  frequencies: Float64Array,
  weights: Float64Array
): number {
  const referenceIndex = weights.findIndex(weight => weight !== 0);
  if (referenceIndex < 0) {
    return 1;
  }
  const referenceWeight = weights[referenceIndex];
  const referenceFrequency = frequencies[referenceIndex];
  for (let modeIndex = 0; modeIndex < weights.length; modeIndex++) {
    weights[modeIndex] =
      (weights[modeIndex] / referenceWeight) * (frequencies[modeIndex] / referenceFrequency);
  }
  return referenceWeight;
}

/**
 * Computes dimensionless radiation damping of unit-mass modes in frequency order (Hz).
 * Uses compact-source monopole and dipole power divided by 2Eω, where E = ω²/2 per
 * squared modal amplitude. The approximation applies for ka ≪ 1 and is capped at 0.05.
 */
export function computeRadiationDampingRatios(
  input: ModalMultipoleMoments & {frequencies: Float64Array},
  options: RadiationOptions = {}
): Float64Array {
  const {frequencies, volumeDisplacements, dipoleMoments} = input;
  const {airDensity = 1.204, speedOfSound = 343} = options;
  const ratios = new Float64Array(frequencies.length);
  for (let modeIndex = 0; modeIndex < frequencies.length; modeIndex++) {
    const angularFrequency = 2 * Math.PI * frequencies[modeIndex];
    const wavenumber = angularFrequency / speedOfSound;
    const volume = volumeDisplacements[modeIndex];
    const dipole = dipoleMoments[modeIndex];
    ratios[modeIndex] = Math.min(
      0.05,
      ((airDensity * wavenumber) / (8 * Math.PI)) * (volume ** 2 + (wavenumber * dipole) ** 2 / 3)
    );
  }
  return ratios;
}
