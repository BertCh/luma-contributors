// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUPolygonTriangulation,
  type GPUPolygonTriangulationProps
} from '../../../src/analysis-core/polygon-triangulation/gpu-polygon-triangulation';
import {
  mapToFrame,
  METRE_RESOLUTION_FRAME,
  type SearchPoint
} from './polygon-triangulation-search-cases';

// The closing geometry review's tri.json case 2192 (diag-4096 shear, 32 rows, six holes).
const LATTICE_RINGS: SearchPoint[][] = [
  [
    [28674, 28667],
    [32771, 32763],
    [24582, 24576],
    [28680, 28673],
    [20488, 20483],
    [8199, 8197],
    [7, 7],
    [8193, 8191],
    [20482, 20477],
    [24576, 24570],
    [28672, 28665],
    [20484, 20479]
  ],
  [
    [8197, 8195],
    [12291, 12288],
    [8196, 8194]
  ],
  [
    [16389, 16385],
    [16390, 16386],
    [20486, 20481],
    [20485, 20480]
  ],
  [
    [4102, 4101],
    [4102, 4101],
    [12293, 12290],
    [8197, 8195]
  ],
  [
    [12290, 12287],
    [20483, 20478],
    [20482, 20477]
  ],
  [
    [8194, 8192],
    [8195, 8193],
    [12290, 12287]
  ],
  [
    [12294, 12291],
    [16388, 16384],
    [12293, 12290]
  ]
];

export function createMidpointCaseRings(): SearchPoint[][] {
  return mapToFrame(METRE_RESOLUTION_FRAME, LATTICE_RINGS);
}

export function getMidpointCasePasses<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPolygonTriangulationProps
) {
  const contributor = new GPUPolygonTriangulation(props);
  const nodes = contributor.getCommandNodes(graph);
  const earcutIndex = nodes.findIndex(node => node.id === `${contributor.id}-earcut`);
  const routing = nodes[earcutIndex]?.resources
    ?.flatMap(resource =>
      'buffer' in resource && 'buffer' in resource.buffer ? [resource.buffer] : []
    )
    .find(view => view.buffer.id === `${contributor.id}-routing`);
  if (!routing) throw new Error('Missing default triangulation routing view');
  return {
    firstPass: nodes.slice(0, earcutIndex + 1),
    fallbackPass: nodes.slice(earcutIndex + 1),
    routing
  };
}
