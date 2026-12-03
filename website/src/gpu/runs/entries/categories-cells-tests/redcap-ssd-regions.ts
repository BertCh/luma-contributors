// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURedcapSSDParameterValues,
  GPURedcapSSDRegions,
  GPU_REDCAP_SSD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {buildRows, uploadSpatialWeights} from '../../inputs';
import {findParameter} from '../../interaction';
import {parameters} from './redcap-ssd-regions.parameters';

const LINKAGES = ['single', 'average', 'complete', 'ward'] as const;
const NEIGHBORS = [
  [1, 2],
  [0, 3],
  [0, 3],
  [1, 2]
];
const ROW_COUNT = NEIGHBORS.length;
const REGION_COUNT = findParameter(parameters, 'regionCount');
const REGION_COUNT_OPTIONS = REGION_COUNT.max - REGION_COUNT.min + 1;

function getRegionCountFraction(regionCount: number): number {
  return (regionCount - REGION_COUNT.min + 0.5) / REGION_COUNT_OPTIONS;
}

export default defineOperationRun({
  parameters,
  caption: 'Four adjacent areas. Colors show the minimum-SSD cut of the selected linkage tree.',
  createInputs: ({world}) => {
    const centers = [
      [0.24, 0.73],
      [0.76, 0.73],
      [0.24, 0.27],
      [0.76, 0.27]
    ];
    const vertices = new Float32Array(ROW_COUNT * 8);
    const indices = new Uint32Array(ROW_COUNT * 6);
    const owners = new Uint32Array(ROW_COUNT * 2);
    // Two triangles per input area, with a gap that keeps the contiguity links visible.
    for (const [row, [x, y]] of centers.entries()) {
      const left = (x - 0.2) * world.width;
      const right = (x + 0.2) * world.width;
      const bottom = y - 0.17;
      const top = y + 0.17;
      const firstVertex = row * 4;
      vertices.set([left, bottom, right, bottom, right, top, left, top], firstVertex * 2);
      indices.set(
        [
          firstVertex,
          firstVertex + 1,
          firstVertex + 2,
          firstVertex,
          firstVertex + 2,
          firstVertex + 3
        ],
        row * 6
      );
      owners.set([row, row], row * 2);
    }
    return {
      // The headless Ward vs. complete fixture, drawn in contiguity order.
      attributes: Float32Array.of(0, 0, 2, 0, 3.9, 0, 2, 3.1),
      positions: Float32Array.from(centers.flatMap(([x, y]) => [x * world.width, y])),
      edges: Uint32Array.of(0, 1, 0, 2, 1, 3, 2, 3),
      weights: buildRows(ROW_COUNT, row => NEIGHBORS[row].map(neighbor => [neighbor, 1])),
      vertices,
      indices,
      owners
    };
  },
  build(builder, inputs, values) {
    const settings = builder.allocate('parameters', 'uint32', GPU_REDCAP_SSD_PARAMETER_LENGTH);
    const labels = builder.allocate('labels', 'uint32', ROW_COUNT);
    const objective = builder.allocate('objective', 'float32', 1);
    builder.graph.add(
      new GPURedcapSSDRegions({
        weights: uploadSpatialWeights(builder, inputs.weights),
        values: builder.upload('attributes', 'float32', inputs.attributes).view,
        columnCount: 2,
        standardize: false,
        linkage: LINKAGES[values.linkage],
        parameters: settings.view,
        output: {labels: labels.view, objective: objective.view}
      })
    );
    return {
      outputs: {
        labels,
        objective,
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges: builder.upload('adjacency', 'uint32x2', inputs.edges),
        vertices: builder.upload('area-vertices', 'float32x2', inputs.vertices),
        indices: builder.upload('area-indices', 'uint32', inputs.indices),
        owners: builder.upload('area-owners', 'uint32', inputs.owners)
      },
      update: current =>
        settings.write(getGPURedcapSSDParameterValues({regionCount: current.regionCount}))
    };
  },
  rebuildOn: ['linkage'],
  buildCache: 4,
  interaction: {
    kind: 'level',
    hint: 'cut the tree',
    rest: [getRegionCountFraction(REGION_COUNT.default), 0.5],
    resolve(pointer, {outputs, peek, world}) {
      const regionCount = Math.min(
        REGION_COUNT.max,
        REGION_COUNT.min + Math.floor(pointer.unitX * REGION_COUNT_OPTIONS)
      );
      return {
        values: {regionCount},
        glyphs: [{shape: 'dot', at: [getRegionCountFraction(regionCount) * world.width, 0.055]}],
        readout: `regionCount ${regionCount} · SSD ${peek(outputs.objective)?.[0]?.toFixed(2) ?? '…'}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {
      layer: 'polygons',
      positions: outputs.vertices,
      indices: outputs.indices,
      owners: outputs.owners,
      values: outputs.labels,
      triangleCount: outputs.owners.length,
      range: [0, ROW_COUNT - 1]
    }
  ]
});
