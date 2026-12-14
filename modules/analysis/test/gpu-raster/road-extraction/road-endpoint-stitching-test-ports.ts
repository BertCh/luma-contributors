// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPURoadEndpointStitchingCapacity,
  GPURoadEndpointStitchingOutput
} from '../../../src/raster-analysis/road-extraction/endpoint-stitching/index';
import type {RoadTestFormat} from './road-extraction-test-ports';

export function makeRoadStitchingOutput(
  view: <Format extends RoadTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  {nodeCapacity, edgeCapacity}: GPURoadEndpointStitchingCapacity
): GPURoadEndpointStitchingOutput {
  const word = (name: string) => view(name, 'uint32', 1);
  return {
    topology: {
      nodePositions: view('positions', 'float32x2', nodeCapacity),
      offsets: view('offsets', 'uint32', nodeCapacity + 1),
      neighbors: view('neighbors', 'uint32', 2 * edgeCapacity),
      weights: view('weights', 'float32', 2 * edgeCapacity)
    },
    nodes: {status: {count: word('nodes')}},
    pieces: {status: {count: word('pieces')}},
    status: {
      count: word('count'),
      complete: word('complete'),
      overflow: word('overflow'),
      inputIncomplete: word('input-incomplete'),
      uncertainCount: word('uncertain-count'),
      approximation: word('approximation'),
      converged: word('converged'),
      iterationLimitReached: word('iteration-limit-reached')
    }
  };
}
