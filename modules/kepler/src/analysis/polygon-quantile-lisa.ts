// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {captureKeplerConstructionFields} from './construction-snapshot';
import {
  validateKeplerPolygonWeightsBinding,
  type KeplerPolygonWeightsBinding
} from './polygon-weights';
import {addWeightedQuantileLISA, type WeightedQuantileLISAProps} from './weighted-quantile-lisa';

export type KeplerPolygonQuantileLISAProps = Omit<WeightedQuantileLISAProps, 'topology'> & {
  polygonWeights: KeplerPolygonWeightsBinding;
};

/**
 * Selected-quantile joins on exact source-XY polygon contiguity. Geometry validity is applied
 * before type-5 quantiles; valid islands affect boundaries but remain excluded from inference.
 * P-values use the requested alternative, without multiple-testing correction. The deprecated
 */
export function addKeplerPolygonQuantileLISA<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: KeplerPolygonQuantileLISAProps
) {
  const fields = captureKeplerConstructionFields(props, [
    'id',
    'source',
    'population',
    'selectionRevision',
    'settings',
    'values',
    'mask',
    'outputs',
    'polygonWeights'
  ]);
  const polygonWeights = validateKeplerPolygonWeightsBinding(
    graph,
    fields.polygonWeights,
    fields.source,
    fields.values.length
  );
  const result = addWeightedQuantileLISA(graph, {
    ...fields,
    id: fields.id ?? 'kepler-polygon-quantile-lisa',
    topology: {
      source: polygonWeights.source,
      weights: polygonWeights.weights,
      mask: polygonWeights.geometryMask,
      status: polygonWeights.status,
      maximumNeighbors: 64
    }
  });
  return {...result, polygonWeights};
}
