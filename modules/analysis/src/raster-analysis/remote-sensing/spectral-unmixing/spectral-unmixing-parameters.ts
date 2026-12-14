// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../../analysis-core/contracts/status';
import {captureWritableStatusFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphPorts,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../../analysis-core/kernels/philox-random';
import type {RasterWritableDispatch} from '../../raster-grid/raster-view-validation';
import {RASTER_FINITE_WGSL, validateRasterViews} from '../raster-kernel-utils';

/** uint32 seed and the uint32 bit representation of a float32 tolerance. */
export const GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH = 2;

/** A tolerance of one float32 unit roundoff can disappear when compared to a unit-scale value. */
const MINIMUM_TOLERANCE = 1e-7;

export type GPUSpectralUnmixingSettings = {
  /** Unsigned 32-bit seed, default 0. ISRA has a deterministic nonrandom start. */
  seed?: number;
  /** Relative stopping threshold, default 1e-5. The comparison is solver-specific. */
  tolerance?: number;
};

/** Pack into an application-owned GPUParameterBuffer with format uint32. */
export function getGPUSpectralUnmixingParameterValues(
  settings: GPUSpectralUnmixingSettings = {}
): Uint32Array {
  const id = 'spectral-unmixing-parameters';
  const seed = settings.seed ?? 0;
  const tolerance = settings.tolerance ?? 1e-5;
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateFiniteNumber(id, 'tolerance', tolerance, MINIMUM_TOLERANCE, 1);
  const words = new Uint32Array(GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH);
  words[0] = seed;
  new Float32Array(words.buffer)[1] = tolerance;
  return words;
}

export type GPURasterSpectralFitStatus = Required<GPUIterationStatusPort & GPUInvalidStatusPort>;

export const SPECTRAL_FIT_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;

export function captureSpectralFitStatus(
  id: string,
  status: GPURasterSpectralFitStatus
): GPURasterSpectralFitStatus {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must contain four uint32 scalar views'
  );
  return captureWritableStatusFields(id, status, SPECTRAL_FIT_STATUS_FIELDS);
}

type SpectralView = GraphDataView<'float32'> | GraphDataView<'uint32'>;
type SpectralPort = readonly [
  name: string,
  view: SpectralView | undefined,
  format: SpectralView['format'],
  length: number,
  exact?: boolean
];

export function validateSpectralViews(
  id: string,
  props: {
    values: GraphDataView<'float32'>;
    parameters: GraphDataView<'uint32'>;
    mask?: GraphDataView<'uint32'>;
    cellCount: number;
    bandCount: number;
  },
  outputs: readonly SpectralPort[],
  dispatches: readonly RasterWritableDispatch[],
  extraInputs: readonly SpectralPort[] = [],
  status?: GPURasterSpectralFitStatus
): void {
  const spectrumLength = props.cellCount * props.bandCount;
  const inputPorts: SpectralPort[] = [
    ['values', props.values, 'float32', spectrumLength],
    ['parameters', props.parameters, 'uint32', GPU_SPECTRAL_UNMIXING_PARAMETER_LENGTH],
    ...extraInputs
  ];
  if (props.mask !== undefined) inputPorts.push(['mask', props.mask, 'uint32', spectrumLength]);
  const outputPorts: SpectralPort[] = [...outputs];
  if (status) {
    for (const name of SPECTRAL_FIT_STATUS_FIELDS) {
      outputPorts.push([`output.status.${name}`, status[name], 'uint32', 1, true]);
    }
  }
  const ports = [...inputPorts, ...outputPorts];
  validateGraphPorts(
    id,
    Object.fromEntries(ports.map(([name, view]) => [name, view])),
    Object.fromEntries(
      ports.map(
        ([name, , format]) => [name, {required: true, viewType: 'data', formats: [format]}] as const
      )
    )
  );
  for (const [name, view, format, length, exact] of ports) {
    validateRequirement(id, view != null, `${name} must be a ${format} graph view`);
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (exact) {
      validateViewLength(id, name, view, length);
    } else {
      validateRequirement(
        id,
        view.length >= length,
        `${name} must hold at least ${length} entries`
      );
    }
  }
  validateRasterViews(
    id,
    inputPorts.flatMap(([, view]) => (view ? [view] : [])),
    outputPorts.flatMap(([, view]) => (view ? [view] : [])),
    dispatches
  );
}

export const SPECTRAL_TOLERANCE_WGSL = /* wgsl */ `
fn readTolerance() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 1u]);
}
fn validTolerance(tolerance: f32) -> bool {
  return finite(tolerance) && tolerance >= ${MINIMUM_TOLERANCE} && tolerance <= 1.0;
}`;

// Counter word 2 reserves phases 705–707 in the registered fitting purpose: simplex anchor,
// NMF abundances, and NMF endmembers. The second seed word identifies the RS10 solver family.
export const SPECTRAL_RANDOM_WGSL = /* wgsl */ `
${PHILOX_WGSL}
fn spectralRandomWord(entry: u32, phase: u32) -> u32 {
  return philox4x32(
    vec4<u32>(entry, 0u, phase, ${PHILOX_PURPOSES.fittingMinibatchOrder.id}u),
    vec2<u32>(parameters[parametersOffset], 0x52533130u)
  ).x;
}`;

export function getCompleteSpectrumWGSL(
  cellCount: number,
  bandCount: number,
  hasMask: boolean,
  nonnegative: boolean
): string {
  return /* wgsl */ `
const CELL_COUNT: u32 = ${cellCount}u;
const BAND_COUNT: u32 = ${bandCount}u;
${RASTER_FINITE_WGSL}
fn readSpectrum(cell: u32, band: u32) -> f32 {
  return values[valuesOffset + cell * BAND_COUNT + band];
}
fn usableSpectrum(cell: u32) -> bool {
  for (var band = 0u; band < BAND_COUNT; band++) {
    let value = readSpectrum(cell, band);
    if (!finite(value)${nonnegative ? ' || value < 0.0' : ''}${hasMask ? ' || mask[maskOffset + cell * BAND_COUNT + band] == 0u' : ''}) {
      return false;
    }
  }
  return true;
}`;
}
