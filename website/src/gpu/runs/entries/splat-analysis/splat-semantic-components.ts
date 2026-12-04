// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID,
  GPUSplatSemanticComponents,
  getGPUSplatSemanticComponentsParameterValues
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-semantic-components.parameters';

const MISSING = GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations'],
  caption:
    'Synthetic neighbor graph with illustrative lifted scores. Lower minimumSimilarity to 0.25 ' +
    'to admit the bridge. Probe a splat for its GPU component ID and size.',
  createInputs({aspect}) {
    // The score replay fixture, with a masked high-scoring row at index 4.
    const scores = Float32Array.of(0.5, 0.75, 0.25, 1, 0.875, Infinity, -1, 0.75, 2);
    const mask = Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1, 1);
    const counts = Uint32Array.of(0, 1, 2, 2, 2, 1, 0, 0, 1);
    const indices = Uint32Array.of(
      MISSING,
      MISSING,
      0,
      MISSING,
      1,
      3,
      4,
      6,
      1,
      3,
      3,
      MISSING,
      MISSING,
      MISSING,
      MISSING,
      MISSING,
      7,
      MISSING
    );
    const positions = Float32Array.of(
      0.13,
      0.49,
      0.29,
      0.59,
      0.47,
      0.52,
      0.65,
      0.58,
      0.46,
      0.8,
      0.79,
      0.72,
      0.6,
      0.26,
      0.86,
      0.34,
      0.9,
      0.16
    );
    for (let coordinate = 0; coordinate < positions.length; coordinate += 2) {
      positions[coordinate] *= aspect;
    }
    const edges = Uint32Array.of(1, 0, 2, 1, 2, 3, 3, 4, 3, 6, 4, 1, 5, 3, 8, 7);
    return {
      scores,
      mask,
      counts,
      indices,
      positions,
      edges,
      index: createPointIndex(positions),
      row: -1
    };
  },
  build(builder, inputs, values) {
    const rowCount = inputs.scores.length;
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const edges = builder.upload('neighbor-edges', 'uint32x2', inputs.edges);
    const settings = builder.upload(
      'settings',
      'float32',
      getGPUSplatSemanticComponentsParameterValues()
    );
    const componentIds = builder.allocate('component-ids', 'uint32', rowCount);
    const componentSizes = builder.allocate('component-sizes', 'uint32', rowCount);
    const status = allocateSplatStatus(builder, 'components', [
      'componentCount',
      'candidateOverflow',
      'inputIncomplete',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatSemanticComponents({
        mode: 'scores',
        input: {scores: builder.upload('scores', 'float32', inputs.scores).view},
        mask: builder.upload('mask', 'uint32', inputs.mask).view,
        neighbors: {
          capacity: 2,
          indices: builder.upload('indices', 'uint32', inputs.indices).view,
          counts: builder.upload('counts', 'uint32', inputs.counts).view
        },
        maximumIterations: values.maximumIterations,
        parameters: settings.view,
        output: {
          componentIds: componentIds.view,
          componentSizes: componentSizes.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {positions, edges, componentIds, componentSizes, complete: status.buffers.complete},
      update: current => settings.write(getGPUSplatSemanticComponentsParameterValues(current))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a splat',
    rest({inputs, toUnit}) {
      return toUnit([inputs.positions[2], inputs.positions[3]]);
    },
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.row);
      inputs.row = row;
      const componentId = peek(outputs.componentIds)?.[row];
      const size = peek(outputs.componentSizes)?.[row];
      const complete = peek(outputs.complete)?.[0];
      const readout =
        componentId === undefined || size === undefined || complete === undefined
          ? 'Reading component…'
          : componentId === MISSING
            ? `Row ${row} · ${inputs.mask[row] ? 'excluded' : 'masked'}`
            : `${complete ? 'ID' : 'Provisional ID'} ${componentId} · ${size} splats`;
      return {
        glyphs: [
          {shape: 'crosshair', at: [inputs.positions[row * 2], inputs.positions[row * 2 + 1]]}
        ],
        readout
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
    {layer: 'dots', context: true, positions: outputs.positions, radius: 5},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.componentIds,
      range: [0, 8],
      ramp: 'categorical',
      fade: true,
      radius: 8
    }
  ]
});
