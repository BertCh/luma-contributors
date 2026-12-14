// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURoadExtractionRecipeOutput} from '../../../src/raster-analysis/road-extraction/index';

export type RoadTestFormat = 'uint32' | 'uint32x2' | 'float32' | 'float32x2';

export function makeRoadOutput(
  view: <Format extends RoadTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  {
    nodeCapacity,
    edgeCapacity,
    vertexCapacity
  }: {
    nodeCapacity: number;
    edgeCapacity: number;
    vertexCapacity: number;
  }
): GPURoadExtractionRecipeOutput {
  const word = (name: string) => view(name, 'uint32', 1);
  const status = (name: string) => ({
    count: word(`${name}-count`),
    requiredCount: word(`${name}-required`),
    overflow: word(`${name}-overflow`)
  });
  return {
    skeleton: {
      nodes: {positions: view('nodes', 'float32x2', nodeCapacity), status: status('nodes')},
      edges: {
        endpoints: view('endpoints', 'uint32x2', edgeCapacity),
        lengths: view('lengths', 'float32', edgeCapacity),
        polylineOffsets: view('lines', 'uint32', edgeCapacity + 1),
        vertices: view('vertices', 'float32x2', vertexCapacity),
        sourceFeatureRows: view('sources', 'uint32', edgeCapacity),
        endAttachmentCells: view('attachments', 'uint32', edgeCapacity),
        status: {
          ...status('edges'),
          vertexCount: word('vertex-count'),
          requiredVertexCount: word('vertex-required')
        }
      },
      status: {
        complete: word('skeleton-complete'),
        approximation: word('skeleton-approximation'),
        converged: word('skeleton-converged'),
        iterationCount: word('skeleton-iterations'),
        iterationLimitReached: word('skeleton-limit')
      }
    },
    csrStorage: {
      offsets: view('offsets', 'uint32', nodeCapacity + 1),
      neighbors: view('neighbors', 'uint32', 2 * edgeCapacity),
      weights: view('weights', 'float32', 2 * edgeCapacity)
    },
    noding: {
      positions: view('noding-positions', 'float32x2', vertexCapacity + 2 * edgeCapacity),
      lineOffsets: view('noding-lines', 'uint32', edgeCapacity + 1)
    },
    status: {count: word('count'), complete: word('complete'), overflow: word('overflow')}
  };
}
