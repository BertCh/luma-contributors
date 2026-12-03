// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateFiniteNumber
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUPoissonDiskSampleEliminationProps} from './gpu-poisson-disk-sample-elimination';

export const SAMPLE_ELIMINATION_ID = 'poisson-disk-sample-elimination';
/** One workgroup owns the lexicographic maximum. The dense GPU matrix is at most 64 KiB. */
export const POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT = 128;
/** Reference CPU bound for the dense pair matrix (32 MiB of float64 weights). */
export const POISSON_DISK_SAMPLE_ELIMINATION_CPU_MAXIMUM_CANDIDATE_COUNT = 2048;
/** Uint32 Philox seed followed by the bit pattern of the float32 planar domain area. */
export const POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH = 2;

// The half-cutoff from the encoded area and supported counts stays normal in float32.
export const MINIMUM_DOMAIN_AREA = 2 ** -100;
export const MAXIMUM_DOMAIN_AREA = 2 ** 100;
// Shares the registered Poisson sampling key. Dart throwing uses counter word 3 = 0.
export const SAMPLE_ELIMINATION_COUNTER = 0x454c494d;

/** Pack resident parameters for replay. Area is in squared coordinate units. */
export function getGPUPoissonDiskSampleEliminationParameterValues(
  domainArea: number,
  seed = 0
): Uint32Array {
  validateFiniteNumber(
    SAMPLE_ELIMINATION_ID,
    'domainArea',
    domainArea,
    MINIMUM_DOMAIN_AREA,
    MAXIMUM_DOMAIN_AREA
  );
  validateCapacity(SAMPLE_ELIMINATION_ID, 'seed', seed, 0, 0xffffffff);
  const words = new Uint32Array(POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH);
  words[0] = seed;
  new Float32Array(words.buffer)[1] = domainArea;
  return words;
}

export type SampleEliminationSettings = Pick<
  GPUPoissonDiskSampleEliminationProps,
  'spatialContext' | 'domainArea' | 'sampleCount' | 'maximumIterations' | 'seed'
>;

export function resolveSampleEliminationSettings(
  id: string,
  settings: SampleEliminationSettings,
  maximumCandidateCount: number
) {
  const spatialContext = resolveGPUSpatialContext(id, settings.spatialContext, {
    ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
    metricsByCoordinateSpace: {planar: ['native']}
  });
  const {domainArea, sampleCount, maximumIterations} = settings;
  const seed = settings.seed ?? 0;
  validateFiniteNumber(id, 'domainArea', domainArea, MINIMUM_DOMAIN_AREA, MAXIMUM_DOMAIN_AREA);
  validateCapacity(id, 'sampleCount', sampleCount, 0, maximumCandidateCount);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  if (maximumIterations !== undefined) {
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, maximumCandidateCount);
  }
  return Object.freeze({
    spatialContext,
    domainArea: Math.fround(domainArea),
    sampleCount,
    maximumIterations,
    seed
  });
}
