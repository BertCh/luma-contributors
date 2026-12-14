// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUStreetParcelExtractionOutput,
  GPUStreetParcelExtractionProps
} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction';
import type {Point, StreetScene} from './street-parcel-reference';

export type FixtureFormat = 'uint32' | 'float32' | 'float32x2' | 'float32x4';

export function getParcelOutputs(
  view: <Format extends FixtureFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  {
    parcels = 6,
    rings = 10,
    vertices = 40
  }: {parcels?: number; rings?: number; vertices?: number} = {}
): GPUStreetParcelExtractionOutput {
  const scalar = (name: string) => view(name, 'uint32', 1);
  return {
    geometry: {
      kind: 'polygons',
      positions: view('parcel-positions', 'float32x2', vertices),
      featureOffsets: view('feature-offsets', 'uint32', parcels + 1),
      polygonOffsets: view('polygon-offsets', 'uint32', parcels + 1),
      ringOffsets: view('ring-offsets', 'uint32', rings + 1)
    },
    sourceFeatureRows: view('source-feature-rows', 'uint32', parcels),
    boundaryHalfEdges: view('boundary-half-edges', 'uint32', vertices),
    status: {
      count: scalar('count'),
      requiredCount: scalar('requiredCount'),
      overflow: scalar('overflow'),
      inputIncomplete: scalar('inputIncomplete'),
      candidateOverflow: scalar('candidateOverflow'),
      invalidCount: scalar('invalidCount'),
      unresolvedCount: scalar('unresolvedCount'),
      complete: scalar('complete')
    }
  };
}

export function packStreetScene(scene: StreetScene, rawEndpoints?: {first: Point; last: Point}) {
  const positions: number[] = [];
  const lineOffsets = [0];
  const edgeLengths: number[] = [];
  const adjacency = scene.nodes.map(() => [] as {neighbor: number; edge: number}[]);
  for (const [edge, street] of scene.streets.entries()) {
    const first = edge === 0 && rawEndpoints ? rawEndpoints.first : scene.nodes[street.from];
    const last = edge === 0 && rawEndpoints ? rawEndpoints.last : scene.nodes[street.to];
    const points = [first, ...(street.interior ?? []), last];
    positions.push(...points.flat());
    lineOffsets.push(positions.length / 2);
    edgeLengths.push(
      points
        .slice(1)
        .reduce(
          (sum, point, index) =>
            sum + Math.hypot(point[0] - points[index][0], point[1] - points[index][1]),
          0
        )
    );
    adjacency[street.from].push({neighbor: street.to, edge});
    if (street.from !== street.to) adjacency[street.to].push({neighbor: street.from, edge});
  }
  const nodePositions = scene.nodes.flat();
  const edgeFrom = scene.streets.map(street => street.from);
  const edgeTo = scene.streets.map(street => street.to);
  const csrOffsets = [0];
  const neighbors: number[] = [];
  const edgeIds: number[] = [];
  const weights: number[] = [];
  for (const row of adjacency) {
    for (const {neighbor, edge} of row) {
      neighbors.push(neighbor);
      edgeIds.push(edge);
      weights.push(edgeLengths[edge]);
    }
    csrOffsets.push(neighbors.length);
  }
  return {
    positions,
    lineOffsets,
    edgeLengths,
    edgeFrom,
    edgeTo,
    nodePositions,
    csrOffsets,
    neighbors,
    edgeIds,
    weights
  };
}

/** Fixed noding output shapes with spare rows for replay and ignored-tail tests. */
export function getParcelNetwork(
  view: <Format extends FixtureFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
): GPUStreetParcelExtractionProps['network'] {
  const word = (name: string) => view(name, 'uint32', 1);
  return {
    pieces: {
      geometry: {
        kind: 'lines',
        positions: view('piece-positions', 'float32x2', 40),
        lineOffsets: view('piece-offsets', 'uint32', 17)
      },
      sourceFeatureRows: view('piece-source-rows', 'uint32', 16),
      status: {
        count: word('piece-count'),
        requiredCount: word('piece-required'),
        vertexCount: word('piece-vertex-count'),
        requiredVertexCount: word('piece-vertex-required'),
        overflow: word('piece-overflow'),
        candidateOverflow: word('piece-candidate-overflow'),
        complete: word('piece-complete')
      }
    },
    nodes: {
      positions: view('node-positions', 'float32x2', 16),
      status: {count: word('node-count'), requiredCount: word('node-required')}
    },
    edges: {
      fromNodes: view('edge-from', 'uint32', 16),
      toNodes: view('edge-to', 'uint32', 16),
      lengths: view('edge-lengths', 'float32', 16)
    },
    topology: {
      offsets: view('csr-offsets', 'uint32', 17),
      neighbors: view('csr-neighbors', 'uint32', 32),
      weights: view('csr-weights', 'float32', 32),
      edgeIds: view('csr-edge-ids', 'uint32', 32)
    },
    status: {overflow: word('network-overflow'), uncertainCount: word('network-uncertain')}
  };
}
