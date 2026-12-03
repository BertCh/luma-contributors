// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScalableRadiationFlowModel} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addMatrixRow} from './_lib/zone-kernels';
import {parameters} from './scalable-radiation-flow-model.parameters';

const POSITIONS = Float32Array.of(0, 0, -1, 0, 1, 0, 0, 1, 3, 0, -2, -1, 2, -2, -2, 2);
const POPULATIONS = Float32Array.of(38, 9, 15, 7, 11, 8, 5, 6);
const OUTFLOWS = Float32Array.of(60, 24, 32, 18, 40, 22, 16, 19);
const ZONE_COUNT = POPULATIONS.length;

function getPosition(positions: Float32Array, zone: number): [number, number] {
  return [positions[zone * 2], positions[zone * 2 + 1]];
}

export default defineOperationRun({
  parameters,
  caption:
    'Hover a synthetic origin to see its predicted trips. The ring passes through the strongest destination. Equal-distance destinations share the same nearer population.',
  createInputs({world}) {
    // Keep the tied distances from the GPU fixture exact in model coordinates.
    const scale = Math.min(world.width / 7, 0.17);
    const positions = POSITIONS.map(
      (coordinate, component) => coordinate * scale + (component % 2 ? 0.5 : world.width * 0.43)
    );
    return {positions, index: createPointIndex(positions), origin: 0};
  },
  build(builder, inputs, values) {
    const positions = builder.upload('display-positions', 'float32x2', inputs.positions);
    const outflows = builder.allocate('outflows', 'float32', ZONE_COUNT);
    const flows = builder.allocate('flows', 'float32', ZONE_COUNT ** 2);
    builder.graph.add(
      new GPUScalableRadiationFlowModel({
        positions: builder.upload('centroids', 'float32x2', POSITIONS).view,
        populations: builder.upload('populations', 'float32', POPULATIONS).view,
        outflows: outflows.view,
        normalization: values.normalization === 1 ? 'finite-size' : 'none',
        output: {flows: flows.view}
      })
    );
    const selection = builder.allocate('origin-selection', 'uint32', 1);
    const row = addMatrixRow(builder, {
      id: 'origin',
      matrix: flows,
      zoneCount: ZONE_COUNT,
      selection
    });
    return {
      outputs: {positions, flows, row},
      update(current) {
        outflows.write(OUTFLOWS.map(outflow => outflow * current.outflows));
        selection.write(Uint32Array.of(inputs.origin));
      }
    };
  },
  rebuildOn: ['normalization'],
  interaction: {
    kind: 'probe',
    hint: 'hover an origin',
    rest: ({inputs, toUnit}) => toUnit(getPosition(inputs.positions, 0)),
    resolve(pointer, {inputs, outputs, peek}) {
      const origin = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.origin);
      const changed = origin !== inputs.origin;
      inputs.origin = origin;
      const at = getPosition(inputs.positions, origin);
      const interaction = {rerun: changed, spotlight: null};
      const flows = peek(outputs.flows);
      if (!flows) {
        return {...interaction, glyphs: [{shape: 'dot', at}], readout: `Zone ${origin + 1}`};
      }
      const row = flows.subarray(origin * ZONE_COUNT, (origin + 1) * ZONE_COUNT);
      let destination = 0;
      let total = 0;
      for (let zone = 0; zone < row.length; zone++) {
        total += row[zone];
        if (row[zone] > row[destination]) destination = zone;
      }
      const to = getPosition(inputs.positions, destination);
      return {
        ...interaction,
        glyphs: [
          {shape: 'dot', at},
          {shape: 'ring', at, radius: Math.hypot(to[0] - at[0], to[1] - at[1]), dashed: true},
          {shape: 'arrow', from: at, to}
        ],
        readout: `Zone ${origin + 1} · ${total.toFixed(1)} expected trips`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', positions: outputs.positions, radius: 4, context: true},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.row,
      range: [0, 32],
      radius: 13,
      sizeByValue: true,
      fade: true
    }
  ]
});
