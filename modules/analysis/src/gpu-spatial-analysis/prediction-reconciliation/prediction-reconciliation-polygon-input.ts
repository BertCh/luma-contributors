// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createIdentityOffsetsNode} from '../recipes/recipe-utils';
import {PREDICTION_RECONCILIATION_ID} from './prediction-reconciliation-parameters';
import type {GPUPredictionReconciliationProps} from './prediction-reconciliation-types';

/**
 * Builds a one-polygon-per-feature prediction from polygonizer output and a known live count.
 * Declare this after the producer. The caller rebuilds when the polygon count changes.
 * Polygon-to-ring offsets, including holes, are preserved. Lower-level buffers may retain capacity.
 */
export function addGPUPredictionReconciliationPolygonInput<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  polygonCount: number,
  polygons: Pick<
    GPUPackedGeometryPort<GPUPolygonGeometryPort>,
    'positions' | 'polygonOffsets' | 'ringOffsets'
  > & {status?: GPUPredictionReconciliationProps['predictionStatus']}
): Pick<GPUPredictionReconciliationProps, 'prediction' | 'predictionStatus'> {
  const label = PREDICTION_RECONCILIATION_ID;
  const {positions, polygonOffsets, ringOffsets, status} = polygons;
  for (const [name, view, format] of [
    ['positions', positions, 'float32x2'],
    ['polygonOffsets', polygonOffsets, 'uint32'],
    ['ringOffsets', ringOffsets, 'uint32']
  ] as const) {
    validateSinglePackedView(view, [format], `${label} polygons.${name}`, label);
  }
  validateCapacity(label, 'polygons.ringOffsets.length', ringOffsets.length, 1);
  validateCapacity(label, 'polygonCount', polygonCount, 0, polygonOffsets.length - 1);
  validateGraphViewsBelongToGraph(label, graph, [positions, polygonOffsets, ringOffsets]);
  const livePolygonOffsets = graph.createDataView(polygonOffsets.buffer, {
    format: 'uint32',
    byteOffset: polygonOffsets.byteOffset,
    length: polygonCount + 1
  });
  return {
    prediction: {
      kind: 'polygons',
      positions,
      featureOffsets: createIdentityOffsetsNode(graph, id, polygonCount),
      polygonOffsets: livePolygonOffsets,
      ringOffsets
    },
    predictionStatus: status
  };
}
