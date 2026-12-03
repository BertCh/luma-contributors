// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMultimodalAnalogueSearchParameterLength,
  getGPUMultimodalAnalogueSearchParameterValues,
  GPUMultimodalAnalogueSearch
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addPositionGather} from '../density-interpolation-regions/support/gather';
import {parameters} from './multimodal-analogue-search.parameters';

const BLOCKS = [
  {columnCount: 2, metric: 'cosine'},
  {columnCount: 1, metric: 'euclidean'},
  {columnCount: 1, metric: 'euclidean'}
] as const;
const COLUMN_COUNT = 4;
const ROW_COUNT = 48;
const RESULT_CAPACITY = 8;
const DEFAULT_QUERY = 19;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic places. The strongest colors mark the closest matches in feature space. The ring excludes nearby places.',
  createInputs({random, world, pixelRows = 540}) {
    const positions = new Float32Array(2 * ROW_COUNT);
    const values = new Float32Array(COLUMN_COUNT * ROW_COUNT);
    const blockMask = new Uint32Array(BLOCKS.length * ROW_COUNT).fill(1);
    for (let row = 0; row < ROW_COUNT; row++) {
      const column = row % 8;
      const band = Math.floor(row / 8);
      positions.set(
        [
          world.width * (0.1 + (0.8 * (column + 0.25 * random())) / 7.25),
          0.18 + (0.67 * (band + 0.25 * random())) / 5.25
        ],
        2 * row
      );
      const angle = (2 * Math.PI * ((2 * column + band) % 7)) / 7;
      values.set(
        [Math.cos(angle), Math.sin(angle), column + random(), band + random()],
        COLUMN_COUNT * row
      );
      if (row % 7 === 0) blockMask[row * BLOCKS.length + 2] = 0;
    }
    return {
      positions,
      values,
      blockMask,
      matchRadius: pixelRows * 0.035,
      index: createPointIndex(positions),
      queryIds: Uint32Array.of(DEFAULT_QUERY)
    };
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const queryIds = builder.upload('query-ids', 'uint32', inputs.queryIds);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      getGPUMultimodalAnalogueSearchParameterLength(BLOCKS.length)
    );
    const topIds = builder.allocate('top-ids', 'uint32', RESULT_CAPACITY);
    const distances = builder.allocate('distances', 'float32', RESULT_CAPACITY);
    const contributions = builder.allocate(
      'contributions',
      'float32',
      RESULT_CAPACITY * BLOCKS.length
    );
    const counts = builder.allocate('counts', 'uint32', 1);
    builder.graph.add(
      new GPUMultimodalAnalogueSearch({
        values: builder.upload('values', 'float32', inputs.values).view,
        blockMask: builder.upload('block-mask', 'uint32', inputs.blockMask).view,
        blocks: BLOCKS,
        positions: positions.view,
        queryIds: queryIds.view,
        parameters: parameterBuffer.view,
        resultCapacity: RESULT_CAPACITY,
        maximumPairCount: ROW_COUNT,
        output: {
          topIds: topIds.view,
          distances: distances.view,
          contributions: contributions.view,
          counts: counts.view,
          validity: builder.allocate('validity', 'uint32', RESULT_CAPACITY).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {
        positions,
        distances,
        contributions,
        counts,
        matches: addPositionGather(builder, topIds, positions, 'matches')
      },
      update(values) {
        queryIds.write(inputs.queryIds);
        parameterBuffer.write(
          getGPUMultimodalAnalogueSearchParameterValues(
            {
              exclusionRadius: values.exclusionRadius,
              weights: [values['weights[0]'], 1, 1]
            },
            BLOCKS.length
          )
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'pick a place',
    rest: ({inputs, toUnit}) =>
      toUnit([inputs.positions[DEFAULT_QUERY * 2], inputs.positions[DEFAULT_QUERY * 2 + 1]]),
    resolve(pointer, {inputs, outputs, values, peek}) {
      const previous = inputs.queryIds[0];
      const query = chooseSticky(inputs.index, pointer.x, pointer.y, previous);
      inputs.queryIds[0] = query;
      const at = [inputs.positions[query * 2], inputs.positions[query * 2 + 1]] as const;
      const count = peek(outputs.counts)?.[0];
      const terms = peek(outputs.contributions)?.subarray(0, BLOCKS.length);
      const explanation =
        count && terms
          ? ` · best match terms (embedding / morphology / indicator) ${Array.from(terms, term => (Number.isFinite(term) ? term.toFixed(2) : '—')).join(' / ')}`
          : '';
      return {
        rerun: query !== previous,
        glyphs: [
          {shape: 'crosshair', at},
          ...(values.exclusionRadius > 0
            ? [{shape: 'ring' as const, at, radius: values.exclusionRadius}]
            : [])
        ],
        readout: `place ${query + 1} · ${count ?? '…'} matches${explanation}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'dots', context: true, positions: outputs.positions, radius: 3.5},
    {
      layer: 'dots',
      positions: outputs.matches,
      values: outputs.distances,
      radius: inputs.matchRadius,
      ramp: 'sequential',
      range: [2, 0]
    }
  ]
});
