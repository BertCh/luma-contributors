// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURedcapSSDParameterValues,
  GPURedcapSSDRegions,
  GPU_REDCAP_SSD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {buildRows, uploadSpatialWeights} from '../../inputs';
import {bindAxes} from '../../interaction';
import {parameters} from './redcap-ssd-regions.parameters';

const LINKAGES = ['single', 'average', 'complete', 'ward'] as const;
const NEIGHBORS = [
  [1, 2],
  [0, 3],
  [0, 3],
  [1, 2]
];
const ROW_COUNT = NEIGHBORS.length;

export default defineOperationRun({
  parameters,
  caption: 'Four adjacent areas. Colors show the minimum-SSD cut of the selected linkage tree.',
  createInputs: ({world}) => ({
    // The headless Ward vs. complete fixture, drawn in contiguity order.
    attributes: Float32Array.of(0, 0, 2, 0, 3.9, 0, 2, 3.1),
    positions: Float32Array.of(
      0.24 * world.width,
      0.73,
      0.76 * world.width,
      0.73,
      0.24 * world.width,
      0.27,
      0.76 * world.width,
      0.27
    ),
    edges: Uint32Array.of(0, 1, 0, 2, 1, 3, 2, 3),
    weights: buildRows(ROW_COUNT, row => NEIGHBORS[row].map(neighbor => [neighbor, 1]))
  }),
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
        edges: builder.upload('adjacency', 'uint32x2', inputs.edges)
      },
      update: current =>
        settings.write(getGPURedcapSSDParameterValues({regionCount: current.regionCount}))
    };
  },
  rebuildOn: ['linkage'],
  buildCache: 4,
  interaction: bindAxes<unknown, {objective: RunBuffer<'float32'>}>(parameters, {
    kind: 'level',
    hint: 'cut the tree',
    x: 'regionCount',
    decorate: (values, _pointer, {outputs, peek}) => ({
      readout: `regionCount ${values.regionCount} · SSD ${peek(outputs.objective)?.[0]?.toFixed(2) ?? '…'}`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {layer: 'dots', positions: outputs.positions, values: outputs.labels, radius: 14}
  ]
});
