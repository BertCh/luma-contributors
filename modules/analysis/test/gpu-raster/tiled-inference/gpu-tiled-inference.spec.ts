// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeuralKernelSet} from '../../../src/analysis-core/neural-kernels/index';
import {
  GPUTiledInference,
  getGPUTiledInferenceCalibrationParameterValues,
  planGPUTiledInference,
  type GPUTiledInferenceBounds,
  type GPUTiledInferenceModel,
  type GPUTiledInferenceProps
} from '../../../src/raster-analysis/tiled-inference/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {convolveOnCPU, stitchOnCPU, type OracleOptions} from './tiled-inference-oracle';

type FixtureOptions = OracleOptions & {
  budget: number;
  sourceValidity?: Uint32Array;
  sourceScale?: number;
  sourceOffset?: number;
  secondBand?: {values: Float32Array; noDataValue: number; calibration: Float32Array};
  omitLabels?: boolean;
};

function crop<Values extends Float32Array | Uint32Array>(
  source: Values,
  width: number,
  [left, top, right, bottom]: GPUTiledInferenceBounds
) {
  const cropped = Array.from(
    {length: (right - left) * (bottom - top)},
    (_, index) =>
      source[(top + Math.floor(index / (right - left))) * width + left + (index % (right - left))]
  );
  return cropped;
}

function fixture(
  device: Device,
  options: FixtureOptions,
  source: Float32Array,
  adapter?: GPUTiledInferenceModel
) {
  const graph = new GPUCommandGraph(device);
  const grid: GPUTiledInferenceProps['grid'] = {
    width: options.width,
    height: options.height,
    affine: [2, 1, 7, 1, -3, 11],
    pixelInterpretation: 'point'
  };
  const plan = planGPUTiledInference({
    grid,
    tileWidth: options.tileWidth,
    tileHeight: options.tileHeight,
    halo: options.halo,
    receptiveFieldRadius: adapter?.receptiveFieldRadius ?? options.receptiveFieldRadius
  });
  const window = plan.getWindow(options.outputBounds);
  const resources: Buffer[] = [];
  const partitions: ReturnType<typeof graph.compile>[] = [];
  function inputBuffer<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, values);
    resources.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  }
  function outputBuffer<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    count: number
  ) {
    const buffer = createOutputBuffer(device, count);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, count)};
  }
  try {
    const cellCount = window.outputGrid.width * window.outputGrid.height;
    const sourceView = inputBuffer(
      'source',
      'float32',
      Float32Array.from(crop(source, options.width, window.inputBounds))
    );
    const sourceValidity =
      options.sourceValidity &&
      inputBuffer(
        'source-mask',
        'uint32',
        Uint32Array.from(crop(options.sourceValidity, options.width, window.inputBounds))
      );
    const secondBand = options.secondBand && {
      values: inputBuffer(
        'second-source',
        'float32',
        Float32Array.from(crop(options.secondBand.values, options.width, window.inputBounds))
      ),
      noDataValue: options.secondBand.noDataValue,
      calibration: new GPUParameterBuffer(device, {
        id: 'second-source-calibration',
        format: 'float32',
        length: options.secondBand.calibration.length,
        values: options.secondBand.calibration
      })
    };
    if (secondBand) resources.push(secondBand.calibration.buffer);
    const values = outputBuffer('values', 'float32', cellCount * options.predictionChannelCount);
    const weightSum = outputBuffer('weight-sum', 'float32', cellCount);
    const validity = outputBuffer('validity', 'uint32', cellCount);
    const labels = options.omitLabels ? undefined : outputBuffer('labels', 'uint32', cellCount);
    const tileCount = outputBuffer('tile-count', 'uint32', 1);
    const batchCount = outputBuffer('batch-count', 'uint32', 1);
    const budgetLimitedBatchCount = outputBuffer('limited-count', 'uint32', 1);
    const complete = outputBuffer('complete', 'uint32', 1);
    const approximation = outputBuffer('approximation', 'uint32', 1);

    function convolutionAdapter(): GPUTiledInferenceModel {
      const weights = inputBuffer(
        'weights',
        'float32',
        Float32Array.from({length: 18}, (_, index) => (index < 9 ? 1 : -1))
      );
      return {
        receptiveFieldRadius: options.receptiveFieldRadius,
        predictionChannelCount: options.predictionChannelCount,
        scratchByteLengths: [4],
        maximumCommandNodeCount: 3,
        addTileToGraph(tileGraph, tile) {
          tileGraph.add(
            new GPUNeuralKernelSet({
              kind: 'convolution',
              props: {
                id: `${tile.id}-convolution`,
                device,
                shape: {
                  batchSize: 1,
                  inputChannels: tile.inputChannelCount,
                  outputChannels: tile.predictionChannelCount,
                  inputHeight: tile.tile.grid.height,
                  inputWidth: tile.tile.grid.width,
                  kernelHeight: 3,
                  kernelWidth: 3,
                  paddingY: 1,
                  paddingX: 1
                },
                input: tile.input,
                weights: {format: 'float32', values: weights},
                output: {values: tile.prediction, status: {complete: tile.scratch[0]}}
              }
            })
          );
        }
      };
    }

    const props: GPUTiledInferenceProps = {
      grid,
      tileWidth: options.tileWidth,
      tileHeight: options.tileHeight,
      halo: options.halo,
      outputBounds: options.outputBounds,
      blend: options.blend,
      maximumTileBatchByteLength: options.budget,
      model: adapter ?? convolutionAdapter(),
      input: [
        {
          id: 'source',
          format: 'float32',
          storage: {kind: 'buffer', values: sourceView},
          validity: sourceValidity,
          scale: options.sourceScale,
          offset: options.sourceOffset
        },
        ...(secondBand
          ? [
              {
                id: 'second-source',
                format: 'float32' as const,
                storage: {kind: 'buffer' as const, values: secondBand.values},
                noDataValue: secondBand.noDataValue,
                calibration: secondBand.calibration.importToGraph(graph)
              }
            ]
          : [])
      ],
      output: {
        values: values.view,
        weightSum: weightSum.view,
        validity: validity.view,
        labels: labels?.view,
        status: {
          tileCount: tileCount.view,
          batchCount: batchCount.view,
          budgetLimitedBatchCount: budgetLimitedBatchCount.view,
          complete: complete.view,
          approximation: approximation.view
        }
      }
    };
    const contributor = new GPUTiledInference(props);
    if (contributor.graphPartitionCount === 1) {
      graph.add(contributor);
      partitions.push(graph.compile());
    } else {
      const correction = outputBuffer('correction', 'float32', values.view.length);
      for (let index = 0; index < contributor.graphPartitionCount; index++) {
        const partition = new GPUCommandGraph(device);
        function bind<Format extends 'float32' | 'uint32'>(view: GraphDataView<Format>) {
          const {id, defaultBuffer, byteLength, usage} = view.buffer;
          return partition.createDataView(
            partition.importBuffer({id, byteLength, usage}, defaultBuffer),
            {format: view.format, length: view.length, byteOffset: view.byteOffset}
          );
        }
        partition.add(
          new GPUTiledInference({
            ...props,
            graphPartition: {index, correction: bind(correction.view)},
            input: props.input.map(band => ({
              ...band,
              storage: {kind: 'buffer', values: bind(band.storage.values)},
              validity: band.validity && bind(band.validity),
              calibration: band.calibration && bind(band.calibration)
            })),
            output: {
              values: bind(values.view),
              weightSum: bind(weightSum.view),
              validity: bind(validity.view),
              labels: labels && bind(labels.view),
              status: {
                tileCount: bind(tileCount.view),
                batchCount: bind(batchCount.view),
                budgetLimitedBatchCount: bind(budgetLimitedBatchCount.view),
                complete: bind(complete.view),
                approximation: bind(approximation.view)
              }
            }
          })
        );
        partitions.push(partition.compile());
      }
    }
    return {
      compiled: partitions[0],
      partitions,
      contributor,
      secondBandCalibration: secondBand?.calibration,
      async readStatus() {
        return (
          await Promise.all(
            [tileCount, batchCount, budgetLimitedBatchCount, complete, approximation].map(
              ({buffer}) => readUint32(buffer, 1)
            )
          )
        ).map(([word]) => word);
      },
      async readOutputs() {
        const [prediction, weight, valid, label] = await Promise.all([
          readFloat32(values.buffer),
          readFloat32(weightSum.buffer),
          readUint32(validity.buffer),
          labels && readUint32(labels.buffer)
        ]);
        return {prediction, weight, valid, label};
      },
      destroy() {
        try {
          for (const partition of partitions) partition.destroy();
        } finally {
          for (const buffer of resources) buffer.destroy();
        }
      }
    };
  } catch (error) {
    for (const partition of partitions) partition.destroy();
    for (const buffer of resources) buffer.destroy();
    throw error;
  }
}

function compareOutputs(
  actual: Awaited<ReturnType<ReturnType<typeof fixture>['readOutputs']>>,
  expected: ReturnType<typeof stitchOnCPU>,
  exact: boolean,
  context = 'mosaic'
) {
  expect(actual.prediction.length).toBe(expected.values.length);
  for (const [index, value] of expected.values.entries()) {
    if (Number.isNaN(value)) expect(actual.prediction[index]).toBeNaN();
    else if (exact) {
      const prediction = actual.prediction[index];
      expect(
        prediction === value,
        `${context} prediction[${index}]: expected ${value}, received ${prediction}`
      ).toBe(true);
    } else expect(Math.abs(actual.prediction[index] - value)).toBeLessThan(2e-6);
  }
  expect(actual.weight.length).toBe(expected.weightSum.length);
  for (const [index, weight] of expected.weightSum.entries()) {
    expect(Math.abs(actual.weight[index] - weight)).toBeLessThan(2e-6);
  }
  expect(actual.valid).toEqual(Array.from(expected.validity));
  if (actual.label) expect(actual.label).toEqual(Array.from(expected.labels));
}

it('matches the untiled 3x3 convolution exactly across shifted edges and recorded byte-budget batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options: FixtureOptions = {
    width: 11,
    height: 9,
    tileWidth: 6,
    tileHeight: 6,
    halo: 2,
    receptiveFieldRadius: 1,
    blend: 'cosine',
    predictionChannelCount: 2,
    budget: 3 * 580 + 11 * 9 * 8
  };
  const samples = Float32Array.from(
    {length: options.width * options.height},
    (_, index) => ((index * 13) % 29) - 14
  );
  const sourceValidity = new Uint32Array(samples.length).fill(1);
  sourceValidity[14] = 0;
  const masked = samples.slice();
  masked[14] = 0;
  const example = fixture(device, {...options, sourceValidity}, samples);
  try {
    expect(example.contributor.tilesPerBatch).toBe(3);
    expect(example.contributor.batchCount).toBe(4);
    expect(example.compiled.stats.physicalTransientBytes).toBeLessThanOrEqual(options.budget);
    const execution = example.compiled.createExecution(
      {maximumInvocationCount: Number.MAX_SAFE_INTEGER},
      {publicationPolicy: 'progressive'}
    );
    expect(execution.plan.stepCount).toBe(4);
    for (let index = 0; index < execution.plan.stepCount; index++) {
      const encoder = device.createCommandEncoder({id: `tile-batch-${index}`});
      const step = execution.encodeNext(encoder, {parameters: undefined});
      device.submit(encoder.finish());
      expect(step.publications.map(publication => publication.completeness)).toEqual([
        index === 3 ? 'complete' : 'partial'
      ]);
      expect(await example.readStatus()).toEqual([
        3 * (index + 1),
        index + 1,
        index,
        Number(index === 3),
        0
      ]);
    }
    expect(execution.completed).toBe(true);
    const result = await example.readOutputs();
    const untiled = convolveOnCPU(masked, options.width, [0, 0, options.width, options.height]);
    expect(result.prediction.every((value, index) => value === untiled[index])).toBe(true);
    const wholeRaster = fixture(
      device,
      {
        ...options,
        tileWidth: options.width,
        tileHeight: options.height,
        halo: 0,
        sourceValidity,
        budget: options.width * options.height * 24 + 4
      },
      samples
    );
    try {
      submitGraph(device, wholeRaster.compiled);
      expect(result.prediction).toEqual((await wholeRaster.readOutputs()).prediction);
    } finally {
      wholeRaster.destroy();
    }
    const oracle = stitchOnCPU(options, bounds => convolveOnCPU(masked, options.width, bounds));
    compareOutputs(result, oracle, true);
    submitGraph(device, example.compiled);
    compareOutputs(await example.readOutputs(), oracle, true);
    expect(await example.readStatus()).toEqual([12, 4, 3, 1, 0]);
  } finally {
    example.destroy();
  }
}, 60000);

it('exposes a six-versus-nine seam for the same 3x3 model with zero halo', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options: FixtureOptions = {
    width: 13,
    height: 9,
    tileWidth: 6,
    tileHeight: 6,
    halo: 0,
    receptiveFieldRadius: 1,
    blend: 'none',
    predictionChannelCount: 2,
    budget: 580 + 13 * 9 * 8
  };
  const samples = new Float32Array(options.width * options.height).fill(1);
  const example = fixture(device, options, samples);
  try {
    submitGraph(device, example.compiled);
    const result = await example.readOutputs();
    const oracle = stitchOnCPU(options, bounds => convolveOnCPU(samples, options.width, bounds));
    compareOutputs(result, oracle, true);
    expect(result.prediction[options.width + 5]).toBe(6);
    expect(
      convolveOnCPU(samples, options.width, [0, 0, options.width, options.height])[
        options.width + 5
      ]
    ).toBe(9);
    expect(await example.readStatus()).toEqual([6, 6, 5, 1, 1]);
  } finally {
    example.destroy();
  }
}, 60000);

it('writes the same window as the global mosaic and handles a smaller-than-tile raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const base = {
    tileWidth: 6,
    tileHeight: 6,
    halo: 1,
    receptiveFieldRadius: 1,
    blend: 'gaussian' as const,
    predictionChannelCount: 2,
    budget: 580 + 9 * 8,
    omitLabels: true
  };
  const fixtures: FixtureOptions[] = [
    {...base, width: 11, height: 8, outputBounds: [7, 3, 10, 6]},
    {...base, width: 2, height: 3}
  ];
  for (const options of fixtures) {
    const samples = Float32Array.from(
      {length: options.width * options.height},
      (_, index) => (index % 8) + 1
    );
    const example = fixture(device, options, samples);
    try {
      submitGraph(device, example.compiled);
      const result = await example.readOutputs();
      const oracle = stitchOnCPU(options, bounds => convolveOnCPU(samples, options.width, bounds));
      compareOutputs(result, oracle, true);
      const untiled = convolveOnCPU(samples, options.width, [0, 0, options.width, options.height]);
      const bounds = options.outputBounds ?? [0, 0, options.width, options.height];
      const cells = options.width * options.height;
      expect(result.prediction).toEqual([
        ...crop(untiled.subarray(0, cells), options.width, bounds),
        ...crop(untiled.subarray(cells), options.width, bounds)
      ]);
      if (!options.outputBounds) {
        expect(result.weight).toEqual([1, 1, 1, 1, 1, 1]);
        expect(await example.readStatus()).toEqual([1, 1, 0, 1, 0]);
      }
    } finally {
      example.destroy();
    }
  }
}, 60000);

it('distinguishes all four ramps and clears unwritten predictions when a slot is reused', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model: GPUTiledInferenceModel = {
    receptiveFieldRadius: 1,
    predictionChannelCount: 2,
    maximumCommandNodeCount: 1,
    addTileToGraph(graph, tile) {
      const tileCellCount = tile.tile.grid.width * tile.tile.grid.height;
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${tile.id}-model`,
          operation: 'TiledInferenceBlendFixture',
          invocationCount: tile.prediction.length,
          bindings: [
            {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
          ],
          body:
            tile.tile.index === 0
              ? 'if (index > 0u) { predictions[predictionsOffset + index] = 2.0; }'
              : `if (index != ${tileCellCount - 1}u) {
                predictions[predictionsOffset + index] = select(4.0, 6.0, index < ${tileCellCount}u);
              }`
        })
      );
    }
  };
  for (const blend of ['none', 'linear', 'cosine', 'gaussian'] as const) {
    const options: FixtureOptions = {
      width: 10,
      height: 1,
      tileWidth: 8,
      tileHeight: 8,
      halo: 3,
      receptiveFieldRadius: 1,
      blend,
      predictionChannelCount: 2,
      budget: 8 * 16 + 10 * 8
    };
    const example = fixture(device, options, new Float32Array(10).fill(1), model);
    try {
      submitGraph(device, example.compiled);
      const oracle = stitchOnCPU(options, (_, ordinal) =>
        ordinal === 0
          ? [NaN, ...Array<number>(15).fill(2)]
          : [...Array<number>(7).fill(6), NaN, ...Array<number>(8).fill(4)]
      );
      compareOutputs(await example.readOutputs(), oracle, false);
      expect(await example.readStatus()).toEqual([2, 2, 1, 1, 0]);
    } finally {
      example.destroy();
    }
  }
}, 60000);

it('preserves the winning channel through cancellation in one graph and across partitions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options: FixtureOptions = {
    width: 7,
    height: 1,
    tileWidth: 5,
    tileHeight: 5,
    halo: 2,
    receptiveFieldRadius: 0,
    blend: 'none',
    predictionChannelCount: 2,
    budget: 5 * 16 + 7 * 8
  };
  for (const [predictions, secondChannel, maximumCommandNodeCount, expectedPartitionCount] of [
    [[2 ** 24, 2 ** 24, -(2 ** 25)], 0, 1, 1],
    [[2 ** 24, 1, -(2 ** 24)], 0.25, 1, 1],
    [[2 ** 24, 1, -(2 ** 24)], 0.25, 32761, 3]
  ] as const) {
    const model: GPUTiledInferenceModel = {
      receptiveFieldRadius: 0,
      predictionChannelCount: 2,
      tileOriginAlignment: expectedPartitionCount > 1 ? [2, 1] : undefined,
      maximumCommandNodeCount,
      addTileToGraph(graph, tile) {
        graph.add(
          createWGSLKernelNode(graph, {
            id: `${tile.id}-model`,
            operation: 'TiledInferenceCancellationFixture',
            invocationCount: tile.prediction.length,
            bindings: [
              {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
            ],
            constants: {CHANNEL_ZERO: predictions[tile.tile.index], CHANNEL_ONE: secondChannel},
            declarations: 'override CHANNEL_ZERO: f32; override CHANNEL_ONE: f32;',
            body: 'predictions[predictionsOffset + index] = select(CHANNEL_ONE, CHANNEL_ZERO, index < 5u);'
          })
        );
      }
    };
    const oracle = stitchOnCPU(options, (_, ordinal) => [
      ...Array<number>(5).fill(predictions[ordinal]),
      ...Array<number>(5).fill(secondChannel)
    ]);
    expect(oracle.values[3]).toBe(secondChannel === 0 ? 0 : Math.fround(1 / 3));
    expect(oracle.labels[3]).toBe(0);
    const example = fixture(device, options, new Float32Array(7), model);
    try {
      expect(example.partitions).toHaveLength(expectedPartitionCount);
      for (const [index, partition] of example.partitions.entries()) {
        submitGraph(device, partition);
        const complete = index + 1 === expectedPartitionCount;
        const completedBatches = complete ? 3 : index + 1;
        expect(await example.readStatus()).toEqual([
          completedBatches,
          completedBatches,
          completedBatches - 1,
          Number(complete),
          Number(expectedPartitionCount > 1 && index > 0)
        ]);
      }
      const result = await example.readOutputs();
      const context = `cancellation [${predictions.join(', ')}] in ${expectedPartitionCount} graph partitions`;
      compareOutputs(result, oracle, true, context);
      expect(result.label?.[3], context).toBe(0);
      expect(result.weight[3]).toBe(3);
    } finally {
      example.destroy();
    }
  }
}, 60000);

it('marks an inward-shifted pair-pooling tile as approximate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options: FixtureOptions = {
    width: 11,
    height: 1,
    tileWidth: 6,
    tileHeight: 6,
    halo: 1,
    receptiveFieldRadius: 1,
    blend: 'none',
    predictionChannelCount: 1,
    budget: 6 * 12 + 11 * 4
  };
  const model: GPUTiledInferenceModel = {
    receptiveFieldRadius: 1,
    tileOriginAlignment: [2, 1],
    predictionChannelCount: 1,
    maximumCommandNodeCount: 1,
    addTileToGraph(graph, tile) {
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${tile.id}-model`,
          operation: 'TiledInferencePhaseFixture',
          invocationCount: tile.prediction.length,
          bindings: [
            {name: 'sourceValues', view: tile.input, type: 'f32', access: 'read'},
            {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
          ],
          body: `
let pair = (index / 2u) * 2u;
predictions[predictionsOffset + index] = 0.5 * (sourceValues[sourceValuesOffset + pair] + sourceValues[sourceValuesOffset + pair + 1u]);`
        })
      );
    }
  };
  const samples = Float32Array.from({length: 11}, (_, index) => index);
  const example = fixture(device, options, samples, model);
  try {
    submitGraph(device, example.compiled);
    const result = await example.readOutputs();
    const oracle = stitchOnCPU(options, ([left]) =>
      Array.from({length: 6}, (_, index) => left + 2 * Math.floor(index / 2) + 0.5)
    );
    compareOutputs(result, oracle, true);
    expect(result.prediction[8]).toBe(8);
    expect((samples[8] + samples[9]) / 2).toBe(8.5);
    expect(await example.readStatus()).toEqual([3, 3, 2, 1, 1]);
  } finally {
    example.destroy();
  }
}, 60000);

it('packs two calibrated input channels in order and replays with new calibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options: FixtureOptions = {
    width: 4,
    height: 1,
    tileWidth: 3,
    tileHeight: 3,
    halo: 1,
    receptiveFieldRadius: 0,
    blend: 'linear',
    predictionChannelCount: 1,
    budget: 3 * 20 + 4 * 4,
    sourceScale: 2,
    sourceOffset: -1,
    secondBand: {
      values: new Float32Array([3, -999, 4, 1]),
      noDataValue: -999,
      calibration: getGPUTiledInferenceCalibrationParameterValues(3, 2)
    }
  };
  const model: GPUTiledInferenceModel = {
    receptiveFieldRadius: 0,
    predictionChannelCount: 1,
    maximumCommandNodeCount: 1,
    addTileToGraph(graph, tile) {
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${tile.id}-model`,
          operation: 'TiledInferenceChannelFixture',
          invocationCount: tile.prediction.length,
          bindings: [
            {name: 'sourceValues', view: tile.input, type: 'f32', access: 'read'},
            {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
          ],
          constants: {CHANNEL_LENGTH: tile.prediction.length},
          declarations: 'override CHANNEL_LENGTH: u32;',
          body: `
let first = sourceValues[sourceValuesOffset + index];
let second = sourceValues[sourceValuesOffset + CHANNEL_LENGTH + index];
predictions[predictionsOffset + index] = first + 10.0 * second;`
        })
      );
    }
  };
  const example = fixture(device, options, new Float32Array([1, 2, 3, 4]), model);
  try {
    submitGraph(device, example.compiled);
    const first = await example.readOutputs();
    expect(first.prediction).toEqual([111, 3, 145, 57]);
    expect(first.valid).toEqual([1, 1, 1, 1]);
    expect(example.secondBandCalibration).toBeDefined();
    example.secondBandCalibration!.write(getGPUTiledInferenceCalibrationParameterValues(2, -1));
    submitGraph(device, example.compiled);
    expect((await example.readOutputs()).prediction).toEqual([51, 3, 75, 17]);
  } finally {
    example.destroy();
  }
}, 60000);

it('lets a mask-aware model keep an observed zero and reject the filled zero beside it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const example = fixture(
    device,
    {
      width: 2,
      height: 1,
      tileWidth: 2,
      tileHeight: 1,
      halo: 0,
      receptiveFieldRadius: 0,
      blend: 'none',
      predictionChannelCount: 1,
      budget: 2 * (12 + 4),
      sourceScale: 2,
      sourceOffset: -2,
      sourceValidity: new Uint32Array([1, 0])
    },
    new Float32Array([1, 1]),
    {
      predictionChannelCount: 1,
      maximumCommandNodeCount: 1,
      receptiveFieldRadius: 0,
      addTileToGraph(graph, tile) {
        graph.add(
          createWGSLKernelNode(graph, {
            id: `${tile.id}-masked-identity`,
            operation: 'TiledInferenceMaskFixture',
            invocationCount: tile.prediction.length,
            bindings: [
              {name: 'sourceValues', view: tile.input, type: 'f32', access: 'read'},
              {name: 'sourceMask', view: tile.validity, type: 'u32', access: 'read'},
              {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
            ],
            body: `
if (sourceMask[sourceMaskOffset + index] != 0u) {
  predictions[predictionsOffset + index] = sourceValues[sourceValuesOffset + index];
}`
          })
        );
      }
    }
  );
  try {
    submitGraph(device, example.compiled);
    const result = await example.readOutputs();
    expect(result.prediction).toEqual([0, NaN]);
    expect(result.weight).toEqual([1, 0]);
    expect(result.valid).toEqual([1, 0]);
    expect(result.label).toEqual([0, 0xffffffff]);
  } finally {
    example.destroy();
  }
}, 60000);

it('changes and disables the raw nodata sentinel on the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const example = fixture(
    device,
    {
      width: 2,
      height: 1,
      tileWidth: 2,
      tileHeight: 1,
      halo: 0,
      receptiveFieldRadius: 0,
      blend: 'none',
      predictionChannelCount: 1,
      budget: 2 * (20 + 4),
      secondBand: {
        values: new Float32Array([-999, -32768]),
        noDataValue: -999,
        calibration: getGPUTiledInferenceCalibrationParameterValues(1, 0, -999)
      }
    },
    new Float32Array(2),
    {
      predictionChannelCount: 1,
      maximumCommandNodeCount: 1,
      receptiveFieldRadius: 0,
      addTileToGraph(graph, tile) {
        graph.add(
          createWGSLKernelNode(graph, {
            id: `${tile.id}-second-band`,
            operation: 'TiledInferenceNoDataFixture',
            invocationCount: tile.prediction.length,
            bindings: [
              {name: 'sourceValues', view: tile.input, type: 'f32', access: 'read'},
              {name: 'sourceMask', view: tile.validity, type: 'u32', access: 'read'},
              {name: 'predictions', view: tile.prediction, type: 'f32', access: 'read_write'}
            ],
            body: `
if (sourceMask[sourceMaskOffset + 2u + index] != 0u) {
  predictions[predictionsOffset + index] = sourceValues[sourceValuesOffset + 2u + index];
}`
          })
        );
      }
    }
  );
  try {
    for (const [sentinel, values, validity] of [
      [-999, [NaN, -32768], [0, 1]],
      [-32768, [-999, NaN], [1, 0]],
      [NaN, [-999, -32768], [1, 1]]
    ] as const) {
      example.secondBandCalibration!.write(
        getGPUTiledInferenceCalibrationParameterValues(1, 0, sentinel)
      );
      submitGraph(device, example.compiled);
      const result = await example.readOutputs();
      expect(result.prediction).toEqual(values);
      expect(result.valid).toEqual(validity);
    }
  } finally {
    example.destroy();
  }
}, 60000);
