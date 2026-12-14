// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Borrows one box as the four scalar words accepted by SAM and SAM 2 image prompts. */
export function getGPUDetectionBoxPrompt<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  pixelBoxes: GraphDataView<'float32x4'>,
  row: number,
  count: number
): GraphDataView<'float32'> {
  const id = 'getGPUDetectionBoxPrompt';
  validateSinglePackedView(pixelBoxes, ['float32x4'], `${id} pixelBoxes`);
  validateGraphViewsBelongToGraph(id, graph, [pixelBoxes]);
  validateCapacity(id, 'count', count, 1, pixelBoxes.length);
  validateCapacity(id, 'row', row, 0, count - 1);
  return graph.createDataView(pixelBoxes.buffer, {
    format: 'float32',
    length: 4,
    byteOffset: pixelBoxes.byteOffset + row * pixelBoxes.byteStride
  });
}
