// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {WAVE_GRAVITY} from '../wave-refraction/wave-dispersion';

export const SLICE_ID = 'vertical-slice-waves';
export const WATER_DENSITY = 1000;
// Four points per cell over 60 × 10 m at 5 cm need about 81 MiB of particle state.
const MAXIMUM_PARTICLES = 960_000;
export type SliceSamples = Float32Array | Float64Array;

/** Local metre transect, increasing x towards shore, z up. Samples include both end points. */
export type VerticalSliceProps = {
  columns: number;
  rows: number;
  cellSize: number;
  floorElevation: number;
  waterLevel: number;
  bedElevation: SliceSamples;
  /** Relative to waterLevel, as returned by GPUNearshoreWaves. Use a contiguous valid transect. */
  surfaceElevation: SliceSamples;
  /** Nearshore velocity projected onto the increasing-x unit vector. */
  meanVelocity: SliceSamples;
  /** Representative wave number in radians/m. Zero selects the long-wave limit. */
  waveNumber: number;
  soundSpeed: number;
  /** Reference controls. Defaults reproduce the quadratic APIC flume. */
  particlesPerAxis?: 2 | 3 | 4;
  /** Seconds per acoustic step, at most the default CFL step. */
  timeStep?: number;
  /** Interpolate frictionless contact at the true bed by default. Nodal reproduces the original spike. */
  bedContact?: 'nodal' | 'interpolated';
  /** Omit for APIC. A number in [0,1] selects PIC/FLIP without affine P2G. */
  flipFraction?: number;
  /** Retain dilated material volume by default. Reset reproduces the original tension clamp. */
  volumeHistory?: 'retain' | 'reset';
  /** Maximum design particle speed in m/s used in the acoustic CFL. */
  speedBudget: number;
  /** Uniformly spaced external samples. Prescribed velocity reflects outgoing waves;
   * elevation only sets the incoming slab depth/profile. The optional linear shallow-water
   * characteristic accepts incoming head and exports the interior outgoing mode. */
  inlet?: {
    mode?: 'velocity' | 'characteristic';
    sampleSeconds: number;
    surfaceElevation: SliceSamples;
    meanVelocity: SliceSamples;
  };
  /** An unpressurised discharge edge, intended for a dry beach or a free outfall. */
  openOutlet?: boolean;
};

// Packed material point, including its affine velocity gradient in inverse seconds.
export const PARTICLE = {
  x: 0,
  z: 1,
  velocityX: 2,
  velocityZ: 3,
  gradientXX: 4,
  gradientXZ: 5,
  gradientZX: 6,
  gradientZZ: 7,
  volumeRatio: 8,
  mass: 9,
  surfaceColumn: 10,
  stride: 11
} as const;

function validateSlice(props: VerticalSliceProps): void {
  validateRequirement(
    SLICE_ID,
    props.volumeHistory === undefined || ['retain', 'reset'].includes(props.volumeHistory),
    'volumeHistory must be retain or reset'
  );
  validateRequirement(
    SLICE_ID,
    [2, 3, 4].includes(props.particlesPerAxis ?? 2),
    'particlesPerAxis must be 2, 3 or 4'
  );
  validateRequirement(
    SLICE_ID,
    props.flipFraction === undefined || (props.flipFraction >= 0 && props.flipFraction <= 1),
    'flipFraction must be in [0, 1]'
  );
  validateRequirement(
    SLICE_ID,
    props.bedContact === undefined || ['nodal', 'interpolated'].includes(props.bedContact),
    'bedContact must be nodal or interpolated'
  );
  for (const name of ['columns', 'rows'] as const) {
    validateRequirement(
      SLICE_ID,
      Number.isSafeInteger(props[name]) && props[name] >= 2,
      `${name} must be an integer >= 2`
    );
  }
  validateRequirement(
    SLICE_ID,
    (props.particlesPerAxis ?? 2) ** 2 * props.columns * props.rows <= MAXIMUM_PARTICLES,
    `columns * rows * ${(props.particlesPerAxis ?? 2) ** 2} must be <= ${MAXIMUM_PARTICLES}`
  );
  for (const name of ['cellSize', 'soundSpeed', 'speedBudget'] as const) {
    validateRequirement(
      SLICE_ID,
      Number.isFinite(props[name]) && props[name] > 0,
      `${name} must be positive and finite`
    );
  }
  validateRequirement(
    SLICE_ID,
    Number.isFinite(props.waterLevel) && Number.isFinite(props.floorElevation),
    'waterLevel and floorElevation must be finite'
  );
  const ceiling = props.floorElevation + props.rows * props.cellSize;
  validateRequirement(
    SLICE_ID,
    Number.isFinite(ceiling) && Number.isFinite(props.columns * props.cellSize),
    'cellSize must give finite extents'
  );
  validateRequirement(
    SLICE_ID,
    Number.isFinite(props.waveNumber) &&
      props.waveNumber >= 0 &&
      props.waveNumber * props.rows * props.cellSize <= 500,
    'waveNumber times window height must be in [0, 500] for the hyperbolic profile'
  );
  const length = props.bedElevation.length;
  validateRequirement(
    SLICE_ID,
    length >= 2 && props.surfaceElevation.length === length && props.meanVelocity.length === length,
    'bedElevation, surfaceElevation and meanVelocity must have equal lengths >= 2'
  );
  for (let sample = 0; sample < length; sample++) {
    const bed = props.bedElevation[sample];
    validateRequirement(
      SLICE_ID,
      bed >= props.floorElevation && bed < ceiling,
      'bedElevation must lie within the window'
    );
    validateRequirement(
      SLICE_ID,
      Number.isFinite(props.surfaceElevation[sample]) &&
        props.waterLevel + props.surfaceElevation[sample] <= ceiling,
      'surfaceElevation must be finite and below the window ceiling'
    );
    validateRequirement(
      SLICE_ID,
      Math.abs(props.meanVelocity[sample]) <= props.speedBudget,
      'meanVelocity must fit speedBudget'
    );
  }
  const inlet = props.inlet;
  if (inlet) {
    validateRequirement(
      SLICE_ID,
      inlet.mode === undefined || ['velocity', 'characteristic'].includes(inlet.mode),
      'inlet.mode must be velocity or characteristic'
    );
    if (inlet.mode === 'characteristic')
      validateRequirement(
        SLICE_ID,
        props.waterLevel > props.bedElevation[0] && props.columns >= 4,
        'characteristic inlet requires positive still depth and at least four columns'
      );
    validateRequirement(
      SLICE_ID,
      Number.isFinite(inlet.sampleSeconds) && inlet.sampleSeconds > 0,
      'inlet.sampleSeconds must be positive and finite'
    );
    validateRequirement(
      SLICE_ID,
      inlet.surfaceElevation.length >= 1 &&
        inlet.meanVelocity.length === inlet.surfaceElevation.length,
      'inlet arrays must have equal nonzero lengths'
    );
    validateRequirement(
      SLICE_ID,
      inlet.meanVelocity.every(value => Math.abs(value) <= props.speedBudget),
      'inlet.meanVelocity must fit speedBudget'
    );
    validateRequirement(
      SLICE_ID,
      inlet.surfaceElevation.every(
        value => Number.isFinite(value) && props.waterLevel + value <= ceiling
      ),
      'inlet.surfaceElevation must be finite and below the ceiling'
    );
  }
}

/** Finite-depth Airy shape of u divided by its depth average, with its vertical integral. */
export function getAiryVelocityScale(waveNumber: number, depth: number, aboveBed: number) {
  const relativeDepth = waveNumber * depth;
  if (relativeDepth < 1e-6) {
    return {horizontal: 1, integral: aboveBed};
  }
  const factor = depth / Math.sinh(relativeDepth);
  return {
    horizontal: waveNumber * factor * Math.cosh(waveNumber * aboveBed),
    integral: factor * Math.sinh(waveNumber * aboveBed)
  };
}

export function sampleLine(samples: SliceSamples, coordinate: number): number {
  const bounded = Math.max(0, Math.min(samples.length - 1, coordinate));
  const left = Math.floor(bounded);
  return (
    samples[left] +
    (bounded - left) * (samples[Math.min(left + 1, samples.length - 1)] - samples[left])
  );
}

export type SliceParticles = {data: Float64Array; count: number};

/** One material column. Midpoint quadrature exactly fills even a fractional wet top cell. */
export function seedSliceColumn(
  particles: SliceParticles,
  props: VerticalSliceProps,
  x: number,
  bed: number,
  surface: number,
  meanVelocity: number,
  velocityDerivative: number,
  bedSlope: number,
  surfaceColumn: number,
  depthDerivative = 0,
  inflow = false
): void {
  const depth = surface - bed;
  if (depth <= 0) return;
  const spacing = props.cellSize / (props.particlesPerAxis ?? 2);
  const layers = Math.max(1, Math.round(depth / spacing));
  const layerHeight = depth / layers;
  validateRequirement(
    SLICE_ID,
    (particles.count + layers) * PARTICLE.stride <= particles.data.length,
    'particle count must fit the window capacity'
  );
  for (let layer = 0; layer < layers; layer++) {
    const aboveBed = (layer + 0.5) * layerHeight;
    const scale = getAiryVelocityScale(props.waveNumber, depth, aboveBed);
    const horizontal = meanVelocity * scale.horizontal;
    const volumeRatio = Math.exp((-WAVE_GRAVITY * (depth - aboveBed)) / props.soundSpeed ** 2);
    // w = -d(Ubar * integral)/dx at fixed z, including variable depth and bed.
    const depthSensitivity =
      props.waveNumber * depth < 1e-6
        ? 0
        : 1 / depth - props.waveNumber / Math.tanh(props.waveNumber * depth);
    const vertical =
      bedSlope * horizontal -
      scale.integral * (velocityDerivative + meanVelocity * depthSensitivity * depthDerivative);
    // In an emitted slab each layer represents the volume crossing the inlet.
    // Integrate its horizontal shape between layer faces to retain the total flux exactly.
    const fluxFraction = inflow
      ? (getAiryVelocityScale(props.waveNumber, depth, (layer + 1) * layerHeight).integral -
          getAiryVelocityScale(props.waveNumber, depth, layer * layerHeight).integral) /
        layerHeight
      : 1;
    const mass = (WATER_DENSITY * spacing * layerHeight * fluxFraction) / volumeRatio;
    validateRequirement(
      SLICE_ID,
      Number.isFinite(mass) && mass > 0,
      'soundSpeed and cellSize must give finite positive hydrostatic particle masses'
    );
    validateRequirement(
      SLICE_ID,
      Math.hypot(horizontal, vertical) <= props.speedBudget,
      'seed velocity must fit speedBudget'
    );
    const start = particles.count++ * PARTICLE.stride;
    particles.data.fill(0, start, start + PARTICLE.stride);
    particles.data[start + PARTICLE.x] = x;
    particles.data[start + PARTICLE.z] = bed + aboveBed;
    particles.data[start + PARTICLE.velocityX] = horizontal;
    particles.data[start + PARTICLE.velocityZ] = vertical;
    particles.data[start + PARTICLE.volumeRatio] = volumeRatio;
    particles.data[start + PARTICLE.mass] = mass;
    particles.data[start + PARTICLE.surfaceColumn] = layer === layers - 1 ? surfaceColumn : -1;
  }
}

/** Seed independent mass-carrying points from a uniformly sampled nearshore transect.
 * Supply bed and waterLevel in one vertical datum and pass the parent’s relative eta. For dry
 * parent samples use bed minus waterLevel and zero velocity. A masked gap splits the
 * transect. Project the parent's column/row velocity onto the along-transect direction first.
 * With local wet depth h and height y above bed, the streamfunction is
 * Umean h sinh(ky)/sinh(kh). Its derivatives give horizontal and vertical velocity.
 * The highest material row of each wet column keeps its identity through folding and contact. */
export function buildVerticalSliceInitialState(props: VerticalSliceProps): SliceParticles {
  validateSlice(props);
  const particles = {
    data: new Float64Array(
      (props.particlesPerAxis ?? 2) ** 2 * props.columns * props.rows * PARTICLE.stride
    ),
    count: 0
  };
  const intervals = props.bedElevation.length - 1;
  const width = props.columns * props.cellSize;
  const samplesPerMetre = intervals / width;
  // The contact geometry is a polyline through grid nodes. Seed against that
  // same geometry when the host transect has a different sampling interval.
  const bedLine =
    intervals === props.columns
      ? props.bedElevation
      : Float64Array.from({length: props.columns + 1}, (_, node) =>
          sampleLine(props.bedElevation, (node / props.columns) * intervals)
        );
  const bedSamplesPerMetre = props.columns / width;
  const packedSurface = props.surfaceElevation instanceof Float32Array;
  const packedWaterLevel = Math.fround(props.waterLevel);
  const parentDepths = Float64Array.from(props.bedElevation, (bed, sample) => {
    const relativeBed = bed - props.waterLevel;
    const surface = props.surfaceElevation[sample];
    const depth = surface - (packedSurface ? Math.fround(relativeBed) : relativeBed);
    // The nearshore solver packs the datum before subtraction. Its exact dry
    // encoding can appear positive when compared against the caller's datum.
    if (packedSurface && depth > 0 && surface === Math.fround(bed - packedWaterLevel)) {
      return 0;
    }
    return depth;
  });
  for (let column = 0; column < (props.particlesPerAxis ?? 2) * props.columns; column++) {
    const x = ((column + 0.5) * props.cellSize) / (props.particlesPerAxis ?? 2);
    const coordinate = x * samplesPerMetre;
    const left = Math.min(intervals - 1, Math.floor(coordinate));
    // Test wetness in the parent's relative precision before adding the datum or
    // sampling the coarser contact bed. A packed dry level must stay dry.
    if (!(sampleLine(parentDepths, coordinate) > 0)) continue;
    const surface = props.waterLevel + sampleLine(props.surfaceElevation, coordinate);
    const bedCoordinate = x * bedSamplesPerMetre;
    const bedLeft = Math.min(props.columns - 1, Math.floor(bedCoordinate));
    const bedSlope = (bedLine[bedLeft + 1] - bedLine[bedLeft]) * bedSamplesPerMetre;
    const velocityDerivative =
      (props.meanVelocity[left + 1] - props.meanVelocity[left]) * samplesPerMetre;
    seedSliceColumn(
      particles,
      props,
      x,
      sampleLine(bedLine, bedCoordinate),
      surface,
      sampleLine(props.meanVelocity, coordinate),
      velocityDerivative,
      bedSlope,
      column,
      (props.surfaceElevation[left + 1] - props.surfaceElevation[left]) * samplesPerMetre - bedSlope
    );
  }
  return particles;
}
