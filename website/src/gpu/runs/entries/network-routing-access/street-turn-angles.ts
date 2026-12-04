// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUStreetTurnAngles} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './street-turn-angles.parameters';

const PLOT = [0.15, 0.22, 0.94, 0.82] as const;
const RANGE = [-3.3, 3.3] as const;
const PAIR_LABELS = ['1', '2', '3', '4'];

export default defineOperationRun({
  parameters,
  caption:
    'The streets slider changes the northward component of one terminal bearing. Positive turns are counterclockwise.',
  createInputs: () => null,
  build(builder) {
    // Like the headless fixture, these chain rows meet at a junction and include an exact U-turn.
    const chainNodes = builder.upload(
      'chain-nodes',
      'uint32x2',
      Uint32Array.of(0, 1, 1, 2, 1, 3, 1, 4)
    );
    const chainCosts = builder.upload(
      'chain-costs',
      'float32x2',
      Float32Array.of(2, 3, 7, 5, 6, 8, 4, 9)
    );
    const endpointBearings = builder.allocate('endpoint-bearings', 'float32x4', chainNodes.length);
    const turnPairs = builder.allocate('turn-pairs', 'uint32x2', PAIR_LABELS.length);
    const turnOffsets = builder.upload('turn-offsets', 'uint32', Uint32Array.of(0, 2, 4));
    const pairCenters = builder.upload(
      'pair-centers',
      'float32',
      Float32Array.of(0.5, 1.5, 2.5, 3.5)
    );
    const groupCount = turnOffsets.length - 1;
    const signedAngles = builder.allocate('signed-angles', 'float32', turnPairs.length);
    const mean = builder.allocate('mean', 'float32', groupCount);
    const statusWord = (name: string, word: number) =>
      builder.upload(name, 'uint32', Uint32Array.of(word)).view;
    builder.graph.add(
      new GPUStreetTurnAngles({
        streets: {
          chainNodes: chainNodes.view,
          chainCosts: chainCosts.view,
          endpointBearings: endpointBearings.view,
          status: {
            count: statusWord('chain-count', chainNodes.length),
            requiredCount: statusWord('required-chains', chainNodes.length),
            overflow: statusWord('chain-overflow', 0),
            invalidCount: statusWord('invalid-edges', 0),
            complete: statusWord('chains-complete', 1)
          }
        },
        turnOffsets: turnOffsets.view,
        turnPairs: turnPairs.view,
        output: {
          signedAngles: signedAngles.view,
          validCount: builder.allocate('valid-count', 'uint32', groupCount).view,
          sum: builder.allocate('sum', 'float32', groupCount).view,
          mean: mean.view,
          validity: builder.allocate('validity', 'uint32', groupCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {signedAngles, mean, pairCenters},
      update: values => {
        endpointBearings.write(
          Float32Array.of(1, 0, -1, 0, 1, values.streets, -1, -1, 1, -1, -1, 1, 0, 1, 0, -1)
        );
        const swap = values.turnPairs === 1;
        turnPairs.write(Uint32Array.of(0, swap ? 4 : 2, 0, swap ? 2 : 4, 0, 6, 0, 1));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a turn',
    rest: [PLOT[0] + (PLOT[2] - PLOT[0]) / (2 * PAIR_LABELS.length), 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {u} = getChartPosition(PLOT, world, pointer.x, pointer.y);
      const pair = Math.min(PAIR_LABELS.length - 1, Math.floor(u * PAIR_LABELS.length));
      const group = Math.floor(pair / 2);
      const angle = peek(outputs.signedAngles)?.[pair];
      const mean = peek(outputs.mean)?.[group];
      const x = getChartWorldX(PLOT, world, (pair + 0.5) / PAIR_LABELS.length);
      const height = ((angle ?? 0) - RANGE[0]) / (RANGE[1] - RANGE[0]);
      const y = PLOT[1] + height * (PLOT[3] - PLOT[1]);
      return {
        spotlight: null,
        glyphs: [{shape: 'crosshair', at: [x, y]}],
        readout: `Turn ${pair + 1} · ${angle?.toFixed(2) ?? '…'} rad · mean ${mean?.toFixed(2) ?? '…'}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: PAIR_LABELS},
      y: {range: RANGE, ticks: [-3, 0, 3], title: 'Signed turn (rad)'}
    });
    return [
      {layer: 'text', ...grid},
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.signedAngles,
        xValues: outputs.pairCenters,
        xRange: [0, PAIR_LABELS.length],
        range: RANGE,
        rectangle: PLOT,
        radius: 7
      },
      {layer: 'text', ...labels}
    ];
  }
});
