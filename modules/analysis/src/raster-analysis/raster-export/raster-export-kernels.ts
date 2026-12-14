// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  RASTER_EXPORT_STATUS_OVERFLOW,
  RASTER_EXPORT_SUM_MAGNITUDE_LIMIT
} from './raster-export-parameters';

/** Prepare only the caller's packed tile copy. Every invocation owns one value and mask word. */
export function createRasterExportPreparationNode(
  graph: GPUCommandGraph,
  id: string,
  input: GPURasterBufferBand<'float32'>,
  values: GraphDataView<'uint32'>,
  validity: GraphDataView<'uint32'>,
  status: GraphDataView<'uint32'>,
  maximumCoverage: number
) {
  const {noDataValue} = input;
  const scale = getWGSLFloatLiteral(input.scale ?? 1);
  const offset = getWGSLFloatLiteral(input.offset ?? 0);
  // Dyadic footprints make this a power of two. Even a full intermediate sum of magnitudes
  // stays at or below 2^127, with headroom below the largest finite float32.
  const maximumMagnitude = getWGSLFloatLiteral(RASTER_EXPORT_SUM_MAGNITUDE_LIMIT / maximumCoverage);
  const maskRead = input.validity ? 'sourceValidity[validityIndex] != 0u' : 'true';
  const skipNodata =
    noDataValue !== undefined && Number.isFinite(noDataValue)
      ? `if (rawValue == ${getWGSLFloatLiteral(noDataValue)}) { return; }`
      : '';
  const guardMagnitude =
    maximumCoverage > 1
      ? `if ((calibratedWord & 0x7fffffffu) > bitcast<u32>(${maximumMagnitude})) {
    atomicOr(&statusWords[statusWordsOffset], ${RASTER_EXPORT_STATUS_OVERFLOW}u);
    return;
  }`
      : '';
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-float-tile`,
    operation: 'GPURasterExportTiles',
    // The iterator already requires the published overview's 8 × 8 capability.
    workgroupSize: 8,
    invocationCount: values.length,
    bindings: [
      getWGSLKernelBinding('sourceWords', values, 'read_write'),
      getWGSLKernelBinding('sourceValidity', validity, 'read_write'),
      getWGSLKernelBinding('statusWords', status, 'atomic')
    ],
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: /* wgsl */ `
  let valueIndex = sourceWordsOffset + index;
  let validityIndex = sourceValidityOffset + index;
  let rawWord = sourceWords[valueIndex];
  let keep = ${maskRead};
  sourceWords[valueIndex] = 0u;
  sourceValidity[validityIndex] = 0u;
  if (!keep || !isFiniteValueBits(rawWord)) { return; }
  let rawValue = bitcast<f32>(rawWord);
  ${skipNodata}
  let calibratedWord = bitcast<u32>(rawValue * ${scale} + ${offset});
  if (!isFiniteValueBits(calibratedWord)) { return; }
  ${guardMagnitude}
  sourceWords[valueIndex] = calibratedWord;
  sourceValidity[validityIndex] = 1u;`
  });
}
