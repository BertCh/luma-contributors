// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUGraphCoarseningOutput} from '../../../src/gpu-network/graph-coarsening/index';

export function createCoarseningOutput(
  createView: <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  nodeCount: number,
  slotCapacity: number,
  levelCount: number
): GPUGraphCoarseningOutput {
  const scalar = () => createView('uint32', 1);
  return {
    levels: Array.from({length: levelCount}, () => ({
      topology: {
        offsets: createView('uint32', nodeCount + 1),
        neighbors: createView('uint32', slotCapacity),
        weights: createView('float32', slotCapacity)
      },
      nodeMask: createView('uint32', nodeCount),
      fineToCoarse: createView('uint32', nodeCount),
      nodeWeights: createView('float32', nodeCount),
      edgeMinimum: createView('float32', slotCapacity),
      edgeMaximum: createView('float32', slotCapacity),
      diameterUpperBound: createView('float32', nodeCount),
      nodeCount: scalar(),
      edgeCount: scalar()
    })),
    status: {
      count: scalar(),
      iterationCount: scalar(),
      converged: scalar(),
      iterationLimitReached: scalar(),
      candidateOverflow: scalar(),
      invalidCount: scalar(),
      complete: scalar()
    }
  };
}
