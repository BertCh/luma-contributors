// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  GPURasterCloudMask,
  planRasterCloudMaskWeights
} from '@luma-contributors/analysis/raster-analysis';
import {parseHex} from '../../../previews/palette';
import {defineOperationRun} from '../../define-run';
import {legend, parameters} from './raster-cloud-mask.parameters';
import {getCellAt, getCurtainX, getSwipeResult} from './support/gestures';

const RASTER = {columns: 48, rows: 32};
const CELL_COUNT = RASTER.columns * RASTER.rows;
const CLASS_COLORS = legend.map(({color}) => parseHex(color));
const MODEL = {modelVersion: 4, encoder: 'regnety_004'} as const;

function createIllustrativeWeights() {
  const {bufferLengths, layers} = planRasterCloudMaskWeights(MODEL);
  const shards = bufferLengths.map(length => new Float32Array(length));
  function layer(name: string) {
    const {bufferIndex, offset, length} = layers.find(entry => entry.name === name)!;
    return shards[bufferIndex].subarray(offset, offset + length);
  }
  // The headless fixture's sparse stem-to-decoder path. The negative NIR tap detects a dark patch.
  const stem = layer('encoder.model.stem.conv');
  stem[4] = 1;
  stem[(3 + 2) * 9 + 4] = -1;
  stem[(6 + 1) * 9 + 4] = 1;
  for (let channel = 0; channel < 3; channel++) {
    layer('decoder.blocks.3.conv1.0')[(channel * 96 + 64 + channel) * 9 + 4] = 1;
    layer('decoder.blocks.3.conv2.0')[(channel * 32 + channel) * 9 + 4] = 1;
    layer('decoder.blocks.4.conv1.0')[(channel * 32 + channel) * 9 + 4] = 1;
    layer('decoder.blocks.4.conv2.0')[(channel * 16 + channel) * 9 + 4] = 1;
  }
  const head = layer('segmentation_head.0');
  head[4 * 16 * 9] = 0.65;
  head[(1 * 16 + 0) * 9 + 4] = 2.3;
  head[(2 * 16 + 2) * 9 + 4] = 1.35;
  head[(3 * 16 + 1) * 9 + 4] = 1.5;
  return shards;
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['tileWidth', 'halo'],
  caption: 'Synthetic imagery and cloud classes with deterministic illustrative weights.',
  createInputs() {
    const red = new Float32Array(CELL_COUNT);
    const green = new Float32Array(CELL_COUNT);
    const nearInfrared = new Float32Array(CELL_COUNT);
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const column = cell % RASTER.columns;
      const row = Math.floor(cell / RASTER.columns);
      const texture = 0.025 * (Math.sin(0.8 * column + row) + Math.cos(0.7 * row - column));
      const thickCloud = Math.exp(-(((column - 11) / 10) ** 2 + ((row - 10) / 6) ** 2));
      const thinCloud = Math.exp(-(((column - 26) / 10) ** 2 + ((row - 14) / 5) ** 2));
      const shadow = Math.exp(-(((column - 19) / 11) ** 2 + ((row - 23) / 5) ** 2));
      red[cell] = 0.26 + texture + 0.61 * thickCloud + 0.24 * thinCloud - 0.14 * shadow;
      green[cell] = 0.3 + texture + 0.25 * thickCloud + 0.42 * thinCloud - 0.17 * shadow;
      nearInfrared[cell] = 0.56 + texture + 0.12 * thickCloud - 0.44 * shadow;
    }
    return {red, green, nearInfrared, shards: createIllustrativeWeights()};
  },
  build(builder, {red, green, nearInfrared, shards}, values) {
    const redBand = builder.upload('red', 'float32', red);
    const greenBand = builder.upload('green', 'float32', green);
    const nirBand = builder.upload('near-infrared', 'float32', nearInfrared);
    const labels = builder.allocate('labels', 'uint32', CELL_COUNT);
    const probabilities = builder.allocate('probabilities', 'float32', 4 * CELL_COUNT);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPURasterCloudMask({
        device: builder.device,
        grid: {
          width: RASTER.columns,
          height: RASTER.rows,
          affine: [10, 0, 0, 0, -10, 10 * RASTER.rows],
          pixelInterpretation: 'area'
        },
        modelVersion: MODEL.modelVersion,
        tileWidth: values['tileWidth'],
        tileHeight: RASTER.rows,
        halo: values['halo'],
        maximumTileBatchByteLength: 8 * 1024 ** 2,
        weights: [
          {
            encoder: MODEL.encoder,
            buffers: shards.map(
              (shard, index) => builder.upload(`weights-${index}`, 'float32', shard).view
            )
          }
        ],
        input: [
          {id: 'red', format: 'float32', storage: {kind: 'buffer', values: redBand.view}},
          {id: 'green', format: 'float32', storage: {kind: 'buffer', values: greenBand.view}},
          {id: 'near-infrared', format: 'float32', storage: {kind: 'buffer', values: nirBand.view}}
        ],
        output: {
          probabilities: probabilities.view,
          labels: labels.view,
          weightSum: builder.allocate('weight-sum', 'float32', CELL_COUNT).view,
          validity: builder.allocate('validity', 'uint32', CELL_COUNT).view,
          status: {
            complete: status('complete'),
            approximation: status('approximation'),
            tileCount: status('tile-count'),
            batchCount: status('batch-count'),
            budgetLimitedBatchCount: status('budget-limited-batch-count')
          }
        }
      })
    );
    return {outputs: {redBand, labels, probabilities}};
  },
  interaction: {
    kind: 'swipe',
    hint: 'reveal cloud classes',
    rest: [0.5, 0.5],
    resolve(pointer, {outputs, world, peek}) {
      const {index} = getCellAt(RASTER, world, pointer);
      const label = peek(outputs.labels)?.[index];
      const probabilities = peek(outputs.probabilities);
      const probability =
        label === undefined ? undefined : probabilities?.[label * CELL_COUNT + index];
      return getSwipeResult(
        pointer,
        label !== undefined && probability !== undefined
          ? `${legend[label].label} ${Math.round(100 * probability)}%`
          : 'Red band / cloud classes'
      );
    }
  },
  draw: ({outputs, interaction, world}) => [
    {
      layer: 'raster',
      ...RASTER,
      values: outputs.redBand,
      context: true,
      ramp: 'grey',
      range: [0, 1]
    },
    {
      layer: 'raster',
      ...RASTER,
      values: outputs.labels,
      ramp: 'categorical',
      range: [0, 3],
      categories: CLASS_COLORS,
      clip: {side: 'right', x: getCurtainX(interaction, world)}
    }
  ]
});
