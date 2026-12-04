// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterTrainingSamples,
  GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH,
  getGPURasterTrainingSamplesParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './raster-training-samples.parameters';

const COLUMNS = 24;
const ROWS = 12;
const CELL_COUNT = COLUMNS * ROWS;
const CLASS_COUNT = 2;
const FOLD_COUNT = 3;
const PATCH_RADIUS = 1;
const FEATURE_COUNT = 2 * (2 * PATCH_RADIUS + 1) ** 2;
const CAPACITY = FOLD_COUNT * CLASS_COUNT * 12;

export function createTrainingRaster({aspect}: {aspect: number}) {
  const blocks = new Uint32Array(CELL_COUNT);
  const labels = new Uint32Array(CELL_COUNT);
  const firstBand = new Float32Array(CELL_COUNT);
  const secondBand = new Float32Array(CELL_COUNT);
  const validity = new Uint32Array(CELL_COUNT).fill(1);
  for (let sourceCell = 0; sourceCell < CELL_COUNT; sourceCell++) {
    const column = sourceCell % COLUMNS;
    const row = Math.floor(sourceCell / COLUMNS);
    blocks[sourceCell] = Math.floor(column / 8);
    labels[sourceCell] = (Math.floor(row / 3) + Math.floor(column / 3)) % CLASS_COUNT;
    firstBand[sourceCell] = column / COLUMNS;
    secondBand[sourceCell] = row / ROWS;
  }
  validity[3 + 4 * COLUMNS] = 0;
  validity[20 + 7 * COLUMNS] = 0;
  return {aspect, blocks, labels, firstBand, secondBand, validity};
}

export function addTrainingSamples(
  builder: RunBuilder,
  inputs: ReturnType<typeof createTrainingRaster>
) {
  const word = (id: string, length = CAPACITY) => builder.allocate(id, 'uint32', length);
  const blocks = builder.upload('blocks', 'uint32', inputs.blocks);
  const controls = word('controls', GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH);
  const ids = word('sample-ids');
  const labels = word('sample-labels');
  const validity = word('sample-validity');
  const count = word('sample-count', 1);
  const labelBand = builder.upload('classes', 'uint32', inputs.labels);
  const featureValidity = builder.upload('feature-validity', 'uint32', inputs.validity);
  const output = {
    ids: ids.view,
    labels: labels.view,
    blockIds: word('sample-blocks').view,
    foldIds: word('sample-folds').view,
    validity: validity.view,
    features: builder.allocate('sample-features', 'float32', CAPACITY * FEATURE_COUNT).view,
    classCounts: word('class-counts', FOLD_COUNT * CLASS_COUNT).view,
    status: {
      count: count.view,
      requiredCount: word('required-count', 1).view,
      overflow: word('overflow', 1).view,
      complete: word('complete', 1).view
    }
  };
  builder.graph.add(
    new GPURasterTrainingSamples({
      grid: {
        width: COLUMNS,
        height: ROWS,
        affine: [inputs.aspect / COLUMNS, 0, 0, 0, -1 / ROWS, 1],
        pixelInterpretation: 'area'
      },
      labelBand: {
        id: 'classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: labelBand.view}
      },
      featureBands: [inputs.firstBand, inputs.secondBand].map((band, bandIndex) => ({
        id: `band-${bandIndex}`,
        format: 'float32' as const,
        storage: {
          kind: 'buffer' as const,
          values: builder.upload(`band-${bandIndex}`, 'float32', band).view
        },
        validity: bandIndex === 0 ? featureValidity.view : undefined
      })),
      blockIds: blocks.view,
      blockFolds: builder.upload('block-folds', 'uint32', Uint32Array.of(0, 1, 2)).view,
      classCount: CLASS_COUNT,
      foldCount: FOLD_COUNT,
      patchRadius: PATCH_RADIUS,
      parameters: controls.view,
      output
    })
  );
  return {
    blocks,
    ids,
    labels,
    validity,
    count,
    output,
    update(samplesPerClass: number, seed: number) {
      controls.write(
        getGPURasterTrainingSamplesParameterValues({samplesPerClass, seed, scenario: 0})
      );
    }
  };
}

/** Place admitted GPU rows back at their source-cell centers for display. */
export function addSamplePositions(
  builder: RunBuilder,
  name: string,
  ids: RunBuffer<'uint32'>,
  validity: RunBuffer<'uint32'>,
  aspect: number
) {
  const positions = builder.allocate(name, 'float32x2', ids.length);
  builder.graph.add(
    createWGSLKernelNode(builder.graph, {
      id: `${name}-display`,
      operation: 'TrainingSampleDisplay',
      invocationCount: ids.length,
      bindings: [
        getWGSLKernelBinding('sourceIds', ids.view),
        getWGSLKernelBinding('rowValidity', validity.view),
        getWGSLKernelBinding('positions', positions.view, 'read_write')
      ],
      body: /* wgsl */ `
let destination = positionsOffset + 2u * index;
let sourceCell = sourceIds[sourceIdsOffset + index];
var xPosition = -10.0;
var yPosition = -10.0;
if (rowValidity[rowValidityOffset + index] != 0u) {
  xPosition = (f32(sourceCell % ${COLUMNS}u) + 0.5) * ${aspect / COLUMNS};
  yPosition = 1.0 - (f32(sourceCell / ${COLUMNS}u) + 0.5) / f32(${ROWS}u);
}
positions[destination] = xPosition;
positions[destination + 1u] = yPosition;`
    })
  );
  return positions;
}

export function trainingBlockLayer(blocks: RunBuffer<'uint32'>) {
  return {layer: 'raster' as const, context: true, values: blocks, columns: COLUMNS, rows: ROWS};
}

export default defineOperationRun({
  parameters,
  caption: 'Dots mark sampled patch centers by class on three synthetic spatial blocks.',
  createInputs: createTrainingRaster,
  build(builder, inputs) {
    const samples = addTrainingSamples(builder, inputs);
    const positions = addSamplePositions(
      builder,
      'sample-positions',
      samples.ids,
      samples.validity,
      inputs.aspect
    );
    return {
      outputs: {blocks: samples.blocks, positions, labels: samples.labels, count: samples.count},
      update: values => samples.update(values.samplesPerClass, values.seed)
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'resample patches',
    x: 'seed',
    y: 'samplesPerClass'
  }),
  draw: ({outputs}) => [
    trainingBlockLayer(outputs.blocks),
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.labels,
      count: outputs.count,
      radius: 4
    }
  ]
});
