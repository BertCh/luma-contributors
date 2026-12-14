// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createIdentityOffsetsNode} from '../recipes/recipe-utils';
import {
  MAXIMUM_FEATURES_PER_SIDE,
  PREDICTION_RECONCILIATION_ID
} from './prediction-reconciliation-parameters';
import type {GPUPredictionReconciliationProps} from './prediction-reconciliation-types';

/**
 * Builds a one-polygon-per-feature prediction from polygonizer output. Declare it after the producer.
 * Pass its status.count view for replay with fixed-capacity geometry and prediction outputs.
 * A numeric count selects a fixed prefix. Polygon-to-ring offsets, including holes, are preserved.
 */
export function addGPUPredictionReconciliationPolygonInput<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  polygonCount: number | GraphDataView<'uint32'>,
  polygons: Pick<
    GPUPackedGeometryPort<GPUPolygonGeometryPort>,
    'positions' | 'polygonOffsets' | 'ringOffsets'
  > & {status?: GPUPredictionReconciliationProps['predictionStatus']}
): Pick<GPUPredictionReconciliationProps, 'prediction' | 'predictionStatus' | 'predictionCount'> {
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
  const capacity = polygonOffsets.length - 1;
  const fixedCount = typeof polygonCount === 'number';
  if (fixedCount) {
    validateCapacity(label, 'polygonCount', polygonCount, 0, capacity);
  } else {
    validateCapacity(label, 'polygons.polygonOffsets.length', polygonOffsets.length, 1);
    validateSinglePackedView(polygonCount, ['uint32'], `${label} polygonCount`, label);
    validateViewLength(label, 'polygonCount', polygonCount, 1);
  }
  const featureCapacity = fixedCount ? polygonCount : capacity;
  validateCapacity(
    label,
    fixedCount ? 'polygonCount' : 'polygons.polygonOffsets feature capacity',
    featureCapacity,
    0,
    MAXIMUM_FEATURES_PER_SIDE
  );
  validateGraphViewsBelongToGraph(label, graph, [
    positions,
    polygonOffsets,
    ringOffsets,
    fixedCount ? undefined : polygonCount
  ]);
  const predictionOffsets = fixedCount
    ? graph.createDataView(polygonOffsets.buffer, {
        format: 'uint32',
        byteOffset: polygonOffsets.byteOffset,
        length: polygonCount + 1
      })
    : polygonOffsets;
  return {
    prediction: {
      kind: 'polygons',
      positions,
      featureOffsets: createIdentityOffsetsNode(graph, id, featureCapacity),
      polygonOffsets: predictionOffsets,
      ringOffsets
    },
    predictionStatus: status,
    predictionCount: fixedCount ? undefined : polygonCount
  };
}
