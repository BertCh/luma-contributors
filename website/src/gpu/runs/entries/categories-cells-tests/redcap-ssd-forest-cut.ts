// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURedcapSSDForestCutParameterValues,
  GPURedcapSSDForestCut,
  GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './redcap-ssd-forest-cut.parameters';

export default defineOperationRun({
  parameters,
  caption: 'A path with an outlier and a separate island. Colors show the GPU region labels.',
  createInputs: ({world}) => ({
    // The headless outlier-path fixture with a three-row island to demonstrate the shared floor.
    attributes: Float32Array.of(100, 2, 2, 1, 0, 0, 20, 21, 20),
    rowOrder: Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7, 8),
    parentPositions: Uint32Array.of(0, 0, 1, 2, 3, 4, 6, 6, 7),
    subtreeEnds: Uint32Array.of(6, 6, 6, 6, 6, 6, 9, 9, 9),
    positions: Float32Array.of(
      0.18 * world.width,
      0.81,
      0.5 * world.width,
      0.81,
      0.82 * world.width,
      0.81,
      0.82 * world.width,
      0.55,
      0.5 * world.width,
      0.55,
      0.18 * world.width,
      0.55,
      0.18 * world.width,
      0.23,
      0.5 * world.width,
      0.23,
      0.82 * world.width,
      0.23
    ),
    edges: Uint32Array.of(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 7, 8)
  }),
  build(builder, inputs) {
    const settings = builder.allocate(
      'parameters',
      'uint32',
      GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH
    );
    const labels = builder.allocate('labels', 'uint32', inputs.rowOrder.length);
    const objective = builder.allocate('objective', 'float32', 1);
    builder.graph.add(
      new GPURedcapSSDForestCut({
        forest: {
          rowOrder: builder.upload('row-order', 'uint32', inputs.rowOrder).view,
          parentPositions: builder.upload('parents', 'uint32', inputs.parentPositions).view,
          subtreeEnds: builder.upload('subtree-ends', 'uint32', inputs.subtreeEnds).view
        },
        values: builder.upload('attributes', 'float32', inputs.attributes).view,
        parameters: settings.view,
        output: {labels: labels.view, objective: objective.view}
      })
    );
    return {
      outputs: {
        labels,
        objective,
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges: builder.upload('forest-edges', 'uint32x2', inputs.edges)
      },
      update: current =>
        settings.write(
          getGPURedcapSSDForestCutParameterValues({
            regionCount: current.regionCount,
            minimumRegionSize: current.minimumRegionSize
          })
        )
    };
  },
  interaction: bindAxes<unknown, {objective: RunBuffer<'float32'>}>(parameters, {
    kind: 'pad',
    hint: 'count and floor',
    x: 'regionCount',
    y: 'minimumRegionSize',
    decorate: (values, _pointer, {outputs, peek}) => ({
      readout: `${values.regionCount} regions · floor ${values.minimumRegionSize} · SSD ${peek(outputs.objective)?.[0]?.toFixed(1) ?? '…'}`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {layer: 'dots', positions: outputs.positions, values: outputs.labels, radius: 12}
  ]
});
