// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Every population count must remain exactly representable in the float32 estimate output. */
export const MAXIMUM_PROGRESSIVE_POPULATION_ROW_COUNT = 2 ** 24;
/** Bounds the dense group table and eight-word fixed-point state to 32 MiB per binding. */
export const MAXIMUM_PROGRESSIVE_GROUP_COUNT = 2 ** 20;
/** Bounds the histogram bin search to eight comparisons. */
export const MAXIMUM_PROGRESSIVE_BIN_COUNT = 256;
/** Bounds each dense group-by-bin table to 16 MiB. */
export const MAXIMUM_PROGRESSIVE_HISTOGRAM_COUNT = 2 ** 22;
// Leaves ample exponent headroom to scale both sums and confidence radii by the population size.
const MAXIMUM_VALUE_MAGNITUDE = 2 ** 64;

/** Immutable settings shared by a series of progressive batches. */
export type GPUProgressiveAggregationSettings = {
  /** Inclusive finite float32 endpoints. Equal endpoints require a single bin. */
  valueRange: readonly [number, number];
  /** Simultaneous confidence over all groups, statistics, bins and prefixes, strictly in (0, 1). */
  confidence: number;
  /** Number of fixed-width bins per group. */
  binCount: number;
};

function getEndpointUnits(bits: number): bigint {
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 === 0 ? magnitude : -magnitude;
}

function roundEdgeBits(numerator: bigint, denominator: bigint): number {
  const magnitude = numerator < 0n ? -numerator : numerator;
  let shift = Math.max(0, (magnitude / denominator).toString(2).length - 24);
  const divisor = denominator << BigInt(shift);
  const remainder = 2n * (magnitude % divisor);
  let significand = Number(magnitude / divisor);
  if (remainder > divisor || (remainder === divisor && (significand & 1) !== 0)) significand++;
  if (significand === 0) return 0;
  if (significand === 0x1000000) {
    significand >>>= 1;
    shift++;
  }
  const sign = numerator < 0n ? 0x80000000 : 0;
  const exponent = significand < 0x800000 ? 0 : (shift + 1) << 23;
  return sign | exponent | (significand & 0x7fffff);
}

function getOrderedEdge(bits: number): number {
  return (bits >>> 31 === 0 ? bits ^ 0x80000000 : ~bits) >>> 0;
}

/** Packs the float32 confidence term's bits followed by ordered float32 edge keys. */
export function getGPUProgressiveAggregationParameterValues(
  settings: GPUProgressiveAggregationSettings
): Uint32Array {
  const id = 'getGPUProgressiveAggregationParameterValues';
  const {valueRange, confidence, binCount} = settings;
  validateCapacity(id, 'binCount', binCount, 1, MAXIMUM_PROGRESSIVE_BIN_COUNT);
  validateRequirement(
    id,
    Number.isFinite(confidence) && confidence > 0 && confidence < 1,
    'confidence must be strictly between 0 and 1'
  );
  validateRequirement(
    id,
    Array.isArray(valueRange) && valueRange.length === 2,
    'valueRange must have two endpoints'
  );
  validateFiniteNumber(
    id,
    'valueRange[0]',
    valueRange[0],
    -MAXIMUM_VALUE_MAGNITUDE,
    MAXIMUM_VALUE_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'valueRange[1]',
    valueRange[1],
    -MAXIMUM_VALUE_MAGNITUDE,
    MAXIMUM_VALUE_MAGNITUDE
  );
  const minimum = Math.fround(valueRange[0]) || 0;
  const maximum = Math.fround(valueRange[1]) || 0;
  validateRequirement(
    id,
    minimum < maximum || (minimum === maximum && binCount === 1),
    'valueRange endpoints must increase in float32, or be equal with binCount = 1'
  );

  const parameters = new Uint32Array(binCount + 2);
  const endpointBits = new Uint32Array(Float32Array.of(minimum, maximum).buffer);
  const minimumUnits = getEndpointUnits(endpointBits[0]);
  const maximumUnits = getEndpointUnits(endpointBits[1]);
  const denominator = BigInt(binCount);
  parameters[0] = new Uint32Array(
    Float32Array.of((Math.LN2 - Math.log1p(-confidence)) / 2).buffer
  )[0];
  parameters[1] = getOrderedEdge(endpointBits[0]);
  for (let edgeIndex = 1; edgeIndex <= binCount; edgeIndex++) {
    // Form the weighted numerator before division, then round the exact rational once.
    const upperWeight = BigInt(edgeIndex);
    const numerator = (denominator - upperWeight) * minimumUnits + upperWeight * maximumUnits;
    const edge = getOrderedEdge(roundEdgeBits(numerator, denominator));
    validateRequirement(
      id,
      binCount === 1 || edge > parameters[edgeIndex],
      'valueRange and binCount must produce distinct float32 edges'
    );
    parameters[edgeIndex + 1] = edge;
  }
  return parameters;
}

/** Packs the mutable one-word rowOffset view for a batch that fits the population. */
export function getGPUProgressiveAggregationBatchParameterValues(
  rowOffset: number,
  batchRowCount: number,
  populationRowCount: number
): Uint32Array {
  const id = 'getGPUProgressiveAggregationBatchParameterValues';
  validateCapacity(
    id,
    'populationRowCount',
    populationRowCount,
    0,
    MAXIMUM_PROGRESSIVE_POPULATION_ROW_COUNT
  );
  validateCapacity(id, 'batchRowCount', batchRowCount, 0, populationRowCount);
  validateCapacity(id, 'rowOffset', rowOffset, 0, populationRowCount - batchRowCount);
  return Uint32Array.of(rowOffset);
}
