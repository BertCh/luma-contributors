// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPUTileFeatureMergeOutput} from '../../../src/gpu-spatial-analysis/tile-feature-merge/gpu-tile-feature-merge';
import {createOutputBuffer} from '../../utils/gpu-contributor-test-utils';

export function makeMergeDestinations(
  graph: GPUCommandGraph,
  buffers: Map<GraphBufferHandle, Buffer>,
  name: string,
  ringCapacity = 16
) {
  const allocate = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    field: string,
    format: Format,
    length: number
  ) => {
    const width = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(graph.device, width * length);
    const view = importGraphBuffer(graph, `${name}-${field}`, buffer, format, length);
    buffers.set(view.buffer, buffer);
    return view;
  };
  const scalar = (field: string) => allocate(field, 'uint32', 1);
  const boundaryCapacity = 128;
  const output: GPUTileFeatureMergeOutput = {
    geometry: {
      kind: 'polygons',
      positions: allocate('positions', 'float32x2', 128),
      featureOffsets: allocate('feature-offsets', 'uint32', ringCapacity + 1),
      polygonOffsets: allocate('polygon-offsets', 'uint32', ringCapacity + 1),
      ringOffsets: allocate('ring-offsets', 'uint32', ringCapacity + 1)
    },
    status: {
      count: scalar('count'),
      overflow: scalar('overflow'),
      candidateOverflow: scalar('candidate-overflow')
    },
    boundary: {
      endpoints: allocate('boundary', 'float32x4', boundaryCapacity),
      operandIds: allocate('boundary-operands', 'uint32', boundaryCapacity),
      sourceFeatureIds: allocate('boundary-sources', 'uint32', boundaryCapacity),
      status: {
        count: scalar('boundary-count'),
        requiredCount: scalar('boundary-required-count'),
        overflow: scalar('boundary-overflow'),
        candidateOverflow: scalar('boundary-candidate-overflow')
      }
    }
  };
  return {output, allocate};
}
