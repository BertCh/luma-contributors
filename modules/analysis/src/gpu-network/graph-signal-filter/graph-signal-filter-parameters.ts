// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const GRAPH_SIGNAL_FILTER_ID = 'graph-signal-filter';

/** Bounds packed vertex, edge and band-major storage, before device binding checks. */
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT = 1_048_576;
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT = 8_388_608;
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT = 8;

/** Bounds the per-vertex setup and reciprocal-neighbor lookup. Includes any self loop. */
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH = 256;

/** Bound unrolled graph size and keep the coefficient quadrature wider than the polynomial. */
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE = 128;
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS = 64;

/** Keep degrees, normalized weights and positive-vector products in the normal f32 range. */
export const GPU_GRAPH_SIGNAL_FILTER_MINIMUM_WEIGHT = 2 ** -40;
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_WEIGHT = 2 ** 40;
/** Leave headroom for basis and band accumulations over the supported graph size. */
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SIGNAL_MAGNITUDE = 2 ** 60;

/** Keep GPU quadrature useful at the longest supported scales. */
export const GPU_GRAPH_SIGNAL_FILTER_MINIMUM_SCALE = 2 ** -16;
export const GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SCALE = 16;
export const GRAPH_SIGNAL_FILTER_DEFAULT_TOLERANCE = 1e-4;

export type GPUGraphSignalFilterKind = 'heat' | 'bandPass' | 'wavelet';

/** A unique name and transfer function for one block of vertex values in the output. */
export type GPUGraphSignalFilterBand = {
  name: string;
  kind: GPUGraphSignalFilterKind;
};

/** Frame settings in the same order and of the same kinds as the graph's named filters. */
export type GPUGraphSignalFilterBandParameters =
  | {kind: 'heat' | 'wavelet'; scale: number}
  | {kind: 'bandPass'; scale: number; longScale: number};

export const GRAPH_SIGNAL_FILTER_KINDS = ['heat', 'bandPass', 'wavelet'] as const;

/**
 * Packs a GPUParameterBuffer's float32 values: one absolute bound tolerance, then two words
 * per filter (scale, and longScale for band-pass or zero otherwise).
 */
export function getGPUGraphSignalFilterParameterValues(
  settings: readonly GPUGraphSignalFilterBandParameters[],
  tolerance = GRAPH_SIGNAL_FILTER_DEFAULT_TOLERANCE
): Float32Array {
  const id = GRAPH_SIGNAL_FILTER_ID;
  validateRequirement(id, Array.isArray(settings), 'settings must be an array');
  const filterCount = settings.length;
  validateCapacity(
    id,
    'settings.length',
    filterCount,
    1,
    GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT,
    'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT'
  );
  validateFiniteNumber(id, 'tolerance', tolerance, 0, 2);
  const values = new Float32Array(1 + 2 * filterCount);
  values[0] = tolerance;
  for (let index = 0; index < filterCount; index++) {
    const setting: GPUGraphSignalFilterBandParameters = settings[index];
    const path = `settings[${index}]`;
    validateRequirement(
      id,
      setting != null && typeof setting === 'object',
      `${path} must supply kind and scale`
    );
    const kind: GPUGraphSignalFilterKind = setting.kind;
    const scale = setting.scale;
    validateOption(id, `${path}.kind`, kind, GRAPH_SIGNAL_FILTER_KINDS);
    validateFiniteNumber(
      id,
      `${path}.scale`,
      scale,
      GPU_GRAPH_SIGNAL_FILTER_MINIMUM_SCALE,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SCALE
    );
    values[1 + 2 * index] = scale;
    if (kind === 'bandPass') {
      const longScale = 'longScale' in setting ? setting.longScale : NaN;
      validateFiniteNumber(
        id,
        `${path}.longScale`,
        longScale,
        GPU_GRAPH_SIGNAL_FILTER_MINIMUM_SCALE,
        GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SCALE
      );
      validateRequirement(
        id,
        Math.fround(longScale) > values[1 + 2 * index],
        `${path}.longScale must be greater than scale in float32`
      );
      values[2 + 2 * index] = longScale;
    }
  }
  return values;
}
