// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUNeuralConvolution} from '../../../src/analysis-core/neural-kernels/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUModelTensorInput,
  GPUModelTensorOutput,
  getGPUModelTensorGeometry,
  getGPUModelTensorInputParameterValues,
  type GPUModelTensorInputOutput
} from '../../../src/raster-analysis/model-tensor/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeCenteredConvolutionModel, makeModel, ROTATED_GRID} from './model-tensor-fixtures';
import {prepareModelTileOnCPU, restoreModelTileOnCPU} from './model-tensor-oracle';

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  function allocate<Format extends 'float32' | 'uint32' | 'sint32'>(
    format: Format,
    data: number | Float32Array | Uint32Array | Int32Array
  ) {
    const count = typeof data === 'number' ? data : data.length;
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    if (typeof data !== 'number') buffer.write(data);
    return {
      buffer,
      view: importGraphBuffer(graph, `buffer-${buffers.length}`, buffer, format, count)
    };
  }
  return {
    graph,
    allocate,
    submit: () => {
      compiled ??= graph.compile();
      return submitGraph(device, compiled);
    },
    destroy: () => {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

/** All expected finite values must be finite within an absolute tolerance. */
function expectRaster(actual: readonly number[], expected: Float64Array, tolerance = 1e-6): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    if (Number.isNaN(expected[index])) {
      expect(value, `element ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `element ${index}`).toBe(true);
      expect(Math.abs(value - expected[index]), `element ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

it.each([
  'zero',
  'edge',
  'reflect'
] as const)('reorders and normalizes input bands with %s padding in both layouts', async padding => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  try {
    const rawRed = new Float32Array([2, 6, 10, 14, 18, 22]);
    const rawNear = new Uint32Array([0, 4194304, 16777217, 12582912, 16777216, 8388608]);
    const redValidity = new Uint32Array([4, 1, 1, 1, 1, 0]);
    const bands: GPURasterBand[] = [
      {
        id: 'red',
        format: 'float32',
        storage: {kind: 'buffer', values: allocate('float32', rawRed).view},
        scale: 2,
        offset: 1,
        validity: allocate('uint32', redValidity).view
      },
      {
        id: 'near',
        format: 'uint32',
        storage: {kind: 'buffer', values: allocate('uint32', rawNear).view},
        scale: 2 ** -24,
        noDataValue: 16777217
      }
    ];
    const results = (['NCHW', 'NHWC'] as const).map(layout => {
      const model = makeModel({
        input: {
          layout,
          padding,
          bands: [
            {name: 'near', normalization: {kind: 'min-max', minimum: 0, maximum: 1}},
            {name: 'red', normalization: {kind: 'mean-std', mean: 5, standardDeviation: 4}}
          ]
        }
      });
      const geometry = getGPUModelTensorGeometry(ROTATED_GRID, model);
      const tensor = allocate('float32', geometry.tensorWordCount);
      const validity = allocate('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height);
      const complete = allocate('uint32', 1);
      graph.add(
        new GPUModelTensorInput({
          id: `prepare-${layout}`,
          device,
          model,
          sourceGrid: ROTATED_GRID,
          bands,
          fillValue: -7,
          output: {tensor: tensor.view, validity: validity.view, status: {complete: complete.view}}
        })
      );
      const expected = prepareModelTileOnCPU({
        model,
        sourceSize: [3, 2],
        modelSize: [3, 2],
        fillValue: -7,
        bands: [
          {name: 'red', values: rawRed, scale: 2, offset: 1, validity: redValidity},
          {name: 'near', format: 'uint32', values: rawNear, scale: 2 ** -24, noDataValue: 16777217}
        ]
      });
      return {tensor, validity, complete, expected};
    });
    fixture.submit();
    const [planar, interleaved] = await Promise.all(
      results.map(async ({tensor, validity, complete, expected}) => {
        const values = await readFloat32(tensor.buffer);
        expectRaster(values, expected.values, 0);
        expect(await readUint32(validity.buffer)).toEqual([...expected.validity]);
        expect(await readUint32(complete.buffer)).toEqual([1]);
        return values;
      })
    );
    const transpose = Array.from(
      {length: 32},
      (_, index) => planar[(index % 2) * 16 + Math.floor(index / 2)]
    );
    expect(interleaved).toEqual(transpose);
    expect(planar.slice(0, 3)).toEqual([0, 0.25, -7]);
    expect(planar[5]).toBe(1); // The adjacent native integer is valid even though float32 rounds both alike.
  } finally {
    fixture.destroy();
  }
});

it('gathers native texture samples, resizes at half pixels, and replays raster parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, allocate} = fixture;
  const texture = device.createTexture({
    format: 'r32uint',
    width: 2,
    height: 1,
    usage: Texture.SAMPLE | Texture.COPY_DST
  });
  try {
    const sourceGrid = {...ROTATED_GRID, width: 2, height: 1};
    const model = makeModel({
      input: {
        paddingMultiple: 1,
        bands: [{name: 'red', normalization: {kind: 'mean-std', mean: 1, standardDeviation: 2}}]
      }
    });
    texture.writeData(new Uint32Array([2, 6]));
    const band = {
      id: 'red',
      format: 'uint32',
      storage: {
        kind: 'texture',
        view: graph.createTextureView(
          graph.importTexture(
            {id: 'source', format: 'r32uint', width: 2, height: 1, usage: texture.props.usage},
            texture
          )
        )
      },
      scale: 2,
      offset: 1
    } satisfies GPURasterBand;
    const parameters = allocate(
      'uint32',
      getGPUModelTensorInputParameterValues({model: model.input, bands: [band], fillValue: -7})
    );
    const tensor = allocate('float32', 4);
    const validity = allocate('uint32', 4);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUModelTensorInput({
        device,
        model,
        sourceGrid,
        modelSize: [4, 1],
        bands: [band],
        parameters: parameters.view,
        output: {tensor: tensor.view, validity: validity.view, status: {complete: complete.view}}
      })
    );
    fixture.submit();
    const reference = {
      model,
      sourceSize: [2, 1] as const,
      modelSize: [4, 1] as const,
      fillValue: -7
    };
    const expected = prepareModelTileOnCPU({
      ...reference,
      bands: [{name: 'red', values: [2, 6], scale: 2, offset: 1}]
    });
    expect(await readFloat32(tensor.buffer)).toEqual([2, 3, 5, 6]);
    expectRaster(await readFloat32(tensor.buffer), expected.values, 0);
    expect(await readUint32(validity.buffer)).toEqual([...expected.validity]);

    parameters.buffer.write(
      getGPUModelTensorInputParameterValues({
        model: model.input,
        bands: [{...band, noDataValue: 6, scale: 1}],
        fillValue: -7
      })
    );
    fixture.submit();
    const replay = prepareModelTileOnCPU({
      ...reference,
      bands: [{name: 'red', values: [2, 6], scale: 1, offset: 1, noDataValue: 6}]
    });
    expect(await readFloat32(tensor.buffer)).toEqual([1, -7, -7, -7]);
    expectRaster(await readFloat32(tensor.buffer), replay.values, 0);
    expect(await readUint32(validity.buffer)).toEqual([...replay.validity]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
    texture.destroy();
  }
});

it('round-trips a rotated raster on the original affine and crops reflected padding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeModel();
    const rawValues = new Float32Array([3, -4, NaN, 8, 13, 0.1]);
    const band: GPURasterBand = {
      id: 'red',
      format: 'float32',
      noDataValue: 0.1,
      storage: {kind: 'buffer', values: allocate('float32', rawValues).view}
    };
    const tensor = allocate('float32', 16);
    const inputValidity = allocate('uint32', 16);
    const inputComplete = allocate('uint32', 1);
    const prepare = new GPUModelTensorInput({
      device,
      model,
      sourceGrid: ROTATED_GRID,
      bands: [band],
      fillValue: -70,
      output: {
        tensor: tensor.view,
        validity: inputValidity.view,
        status: {complete: inputComplete.view}
      }
    });
    const values = allocate('float32', 6);
    const validity = allocate('uint32', 6);
    const complete = allocate('uint32', 1);
    const restore = new GPUModelTensorOutput({
      device,
      model,
      geometry: prepare.geometry,
      predictions: tensor.view,
      inputValidity: inputValidity.view,
      predictionStatus: {complete: inputComplete.view},
      output: {values: values.view, validity: validity.view, status: {complete: complete.view}}
    });
    graph.add(prepare);
    graph.add(restore);
    fixture.submit();
    const inputReference = prepareModelTileOnCPU({
      model,
      sourceSize: [3, 2],
      modelSize: [3, 2],
      bands: [{name: 'red', values: rawValues, noDataValue: 0.1}],
      fillValue: -70
    });
    const expected = restoreModelTileOnCPU({
      model,
      sourceSize: [3, 2],
      modelSize: [3, 2],
      predictions: inputReference.values,
      inputValidity: inputReference.validity
    });
    expectRaster(await readFloat32(values.buffer), expected.values, 0);
    expect(await readUint32(validity.buffer)).toEqual([1, 1, 0, 1, 1, 0]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(prepare.geometry.tensorGrid.affine).toEqual(ROTATED_GRID.affine);
    expect(restore.geometry.sourceGrid).toEqual(ROTATED_GRID);
    expect(restore.bands[0].validity).toBe(validity.view);
  } finally {
    fixture.destroy();
  }
});

it('undoes stride two with cropped bilinear probabilities and exact nearest class ids', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const sourceGrid = {...ROTATED_GRID, width: 4, height: 2};
    const classSchema = {layout: 'NHWC', outputStride: 2, classNames: ['water', 'land']} as const;
    const probabilityModel = makeModel({
      input: {paddingMultiple: 8},
      output: {...classSchema, kind: 'probability', dtype: 'float32'}
    });
    const labelModel = makeModel({
      input: {paddingMultiple: 8},
      output: {...classSchema, kind: 'class-id', dtype: 'uint32'}
    });
    const geometry = getGPUModelTensorGeometry(sourceGrid, probabilityModel);
    expect(geometry.predictionSize).toEqual([4, 4]);
    expect(geometry.croppedPredictionSize).toEqual([2, 1]);
    const rawScores = new Float32Array(32).fill(99); // Padded-only samples cannot enter an interpolation.
    rawScores.set([0, 1, 1, 0]);
    const rawIds = new Uint32Array([1, 0, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99]);
    const modelMask = new Uint32Array(64).fill(1);
    const inputValidity = allocate('uint32', modelMask).view;
    const reference = {
      sourceSize: [4, 2] as const,
      modelSize: [4, 2] as const,
      inputValidity: modelMask
    };
    const scores = allocate('float32', 16);
    const scoresValidity = allocate('uint32', 8);
    const scoresComplete = allocate('uint32', 1);
    const labels = allocate('uint32', 8);
    const labelsValidity = allocate('uint32', 8);
    const labelsComplete = allocate('uint32', 1);
    graph.add(
      new GPUModelTensorOutput({
        id: 'probability-raster',
        device,
        model: probabilityModel,
        geometry,
        inputValidity,
        predictions: allocate('float32', rawScores).view,
        output: {
          values: scores.view,
          validity: scoresValidity.view,
          status: {complete: scoresComplete.view}
        }
      })
    );
    graph.add(
      new GPUModelTensorOutput({
        id: 'label-raster',
        device,
        model: labelModel,
        geometry,
        inputValidity,
        predictions: allocate('uint32', rawIds).view,
        output: {
          classIds: labels.view,
          validity: labelsValidity.view,
          status: {complete: labelsComplete.view}
        }
      })
    );
    fixture.submit();
    const expectedScores = restoreModelTileOnCPU({
      ...reference,
      model: probabilityModel,
      predictions: rawScores
    });
    const expectedLabels = restoreModelTileOnCPU({
      ...reference,
      model: labelModel,
      predictions: rawIds
    });
    const scoreValues = await readFloat32(scores.buffer);
    expectRaster(scoreValues, expectedScores.values);
    expect(scoreValues.slice(0, 4)).toEqual([0, 0.25, 0.75, 1]);
    expect(scoreValues[7]).toBe(1);
    expect((await readUint32(scoresValidity.buffer))[7]).toBe(1);
    expect((await readUint32(labels.buffer)).slice(0, 4)).toEqual([1, 1, 0, 0]);
    expect(await readUint32(labels.buffer)).toEqual([...expectedLabels.classIds]);
    expect(await readUint32(scoresValidity.buffer)).toEqual([...expectedScores.validity]);
    expect(await readUint32(labelsValidity.buffer)).toEqual([...expectedLabels.validity]);
    expect(await readUint32(scoresComplete.buffer)).toEqual([1]);
    expect(await readUint32(labelsComplete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('preserves constant probabilities exactly at every cell of a nonintegral resize', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const sourceGrid = {...ROTATED_GRID, width: 4, height: 14};
    const model = makeModel({
      input: {paddingMultiple: 1},
      output: {
        kind: 'probability',
        dtype: 'float32',
        layout: 'NCHW',
        outputStride: 1,
        classNames: ['water']
      }
    });
    const values = allocate('float32', 56);
    const validity = allocate('uint32', 56);
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: {sourceGrid, modelSize: [2, 2]},
        predictions: allocate('float32', new Float32Array(4).fill(1)).view,
        inputValidity: allocate('uint32', new Uint32Array(4).fill(1)).view,
        output: {
          values: values.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    expect(await readFloat32(values.buffer)).toEqual(Array(56).fill(1));
    expect(await readUint32(validity.buffer)).toEqual(Array(56).fill(1));
  } finally {
    fixture.destroy();
  }
});

it('publishes stable softmax, first-class ties, and suppresses incomplete replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeModel({
      input: {paddingMultiple: 1},
      output: {
        kind: 'logit',
        dtype: 'float32',
        layout: 'NCHW',
        outputStride: 1,
        classNames: ['first', 'second']
      }
    });
    const sourceGrid = {...ROTATED_GRID, width: 4};
    const geometry = getGPUModelTensorGeometry(sourceGrid, model);
    const largestFloat32 = 3.4028234663852886e38;
    const rawPredictions = new Float32Array([
      1000,
      1002,
      -1000,
      -largestFloat32,
      1,
      2,
      3,
      6,
      1000,
      1000,
      -999,
      largestFloat32,
      3,
      2,
      4,
      7
    ]);
    const modelMask = new Uint32Array([1, 1, 1, 1, 1, 1, 0, 0]);
    const sourceMask = new Uint32Array([1, 1, 1, 1, 1, 0, 1, 1]);
    const predictionMask = new Uint32Array([1, 1, 1, 1, 0, 1, 1, 1]);
    const sourceComplete = allocate('uint32', new Uint32Array([1]));
    const values = allocate('float32', 16);
    const classIds = allocate('uint32', 8);
    const validity = allocate('uint32', 8);
    const complete = allocate('uint32', 1);
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry,
        softmax: true,
        predictions: allocate('float32', rawPredictions).view,
        inputValidity: allocate('uint32', modelMask).view,
        sourceValidity: allocate('uint32', sourceMask).view,
        predictionValidity: allocate('uint32', predictionMask).view,
        predictionStatus: {complete: sourceComplete.view},
        output: {
          values: values.view,
          classIds: classIds.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    fixture.submit();
    const reference = {
      model,
      sourceSize: [4, 2] as const,
      modelSize: [4, 2] as const,
      predictions: rawPredictions,
      inputValidity: modelMask,
      sourceValidity: sourceMask,
      predictionValidity: predictionMask,
      softmax: true
    };
    const expected = restoreModelTileOnCPU(reference);
    const result = await readFloat32(values.buffer);
    expectRaster(result, expected.values);
    expect([result[3], result[11]]).toEqual([0, 1]);
    expect(await readUint32(classIds.buffer)).toEqual([
      0, 0, 1, 1, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff
    ]);
    expect(await readUint32(validity.buffer)).toEqual([...expected.validity]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    sourceComplete.buffer.write(new Uint32Array([0]));
    fixture.submit();
    const incomplete = restoreModelTileOnCPU({...reference, predictionComplete: 0});
    expectRaster(await readFloat32(values.buffer), incomplete.values);
    expect(await readUint32(classIds.buffer)).toEqual([...incomplete.classIds]);
    expect(await readUint32(validity.buffer)).toEqual([...incomplete.validity]);
    expect(await readUint32(complete.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('packs an odd binary16 tensor and reads it back when shader-f16 is available', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeModel({
      input: {dtype: 'float16', paddingMultiple: 1},
      output: {
        kind: 'regression',
        dtype: 'float16',
        layout: 'NCHW',
        outputStride: 1,
        bandNames: ['value']
      }
    });
    const sourceGrid = {...ROTATED_GRID, height: 1};
    const inputValues = new Float32Array([65520, 1 + 2 ** -12, -2]);
    const bands: GPURasterBand[] = [
      {
        id: 'red',
        format: 'float32',
        storage: {kind: 'buffer', values: allocate('float32', inputValues).view}
      }
    ];
    const tensor = allocate('uint32', 2);
    const inputValidity = allocate('uint32', 3);
    const inputComplete = allocate('uint32', 1);
    const output: GPUModelTensorInputOutput = {
      tensor: tensor.view,
      validity: inputValidity.view,
      status: {complete: inputComplete.view}
    };
    const parameterWords = getGPUModelTensorInputParameterValues({
      model: model.input,
      bands,
      fillValue: -3
    });
    const parameters = allocate('uint32', parameterWords);
    const props = {
      device,
      model,
      bands,
      sourceGrid,
      fillValue: -3,
      parameters: parameters.view,
      output
    };
    if (!device.features.has('shader-f16')) {
      expect(() => new GPUModelTensorInput(props)).toThrow(
        'model-tensor-input model.input.dtype float16 requires device feature shader-f16'
      );
      return;
    }
    const prepare = new GPUModelTensorInput(props);
    const values = allocate('float32', 3);
    const validity = allocate('uint32', 3);
    graph.add(prepare);
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: prepare.geometry,
        predictions: tensor.view,
        inputValidity: output.validity,
        predictionStatus: output.status,
        output: {
          values: values.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    const expected = prepareModelTileOnCPU({
      model,
      sourceSize: [3, 1],
      modelSize: [3, 1],
      bands: [{name: 'red', values: inputValues}],
      fillValue: -3
    });
    expect(await readUint32(tensor.buffer)).toEqual([0x3c00c200, 0x0000c000]);
    const restored = restoreModelTileOnCPU({
      model,
      sourceSize: [3, 1],
      modelSize: [3, 1],
      predictions: expected.values,
      inputValidity: expected.validity
    });
    expectRaster(await readFloat32(values.buffer), restored.values, 0);
    expect(await readUint32(validity.buffer)).toEqual([...restored.validity]);
    expect((await readFloat32(values.buffer))[1]).toBe(1);
    expect(await readUint32(inputComplete.buffer)).toEqual([1]);

    const malformed = parameterWords.slice();
    new Float32Array(malformed.buffer)[0] = 70000;
    parameters.buffer.write(malformed);
    fixture.submit();
    expect(await readUint32(tensor.buffer)).toEqual([0x3c000000, 0x0000c000]);
    expect(await readUint32(inputValidity.buffer)).toEqual([0, 1, 1]);
    expect(await readUint32(inputComplete.buffer)).toEqual([0]);
    expect(await readUint32(validity.buffer)).toEqual([0, 0, 0]);

    malformed.set(parameterWords);
    new Float32Array(malformed.buffer)[2] = -1;
    parameters.buffer.write(malformed);
    fixture.submit();
    expect(await readUint32(tensor.buffer)).toEqual([0xc200c200, 0x0000c200]);
    expect(await readUint32(inputValidity.buffer)).toEqual([0, 0, 0]);
    expect(await readUint32(inputComplete.buffer)).toEqual([0]);

    parameters.buffer.write(parameterWords);
    fixture.submit();
    expect(await readUint32(tensor.buffer)).toEqual([0x3c00c200, 0x0000c000]);
    expect(await readUint32(inputComplete.buffer)).toEqual([1]);
    expectRaster(await readFloat32(values.buffer), restored.values, 0);
  } finally {
    fixture.destroy();
  }
});

it('places the centers of a width-three stride-two convolution on a ramp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeCenteredConvolutionModel();
    const sourceGrid = {...ROTATED_GRID, width: 6, height: 1};
    const ramp = Float32Array.of(0, 1, 2, 3, 4, 5);
    const tensor = allocate('float32', 6).view;
    const inputValidity = allocate('uint32', 6).view;
    const preparation = new GPUModelTensorInput({
      device,
      model,
      sourceGrid,
      bands: [
        {
          id: 'red',
          format: 'float32',
          storage: {kind: 'buffer', values: allocate('float32', ramp).view}
        }
      ],
      output: {tensor, validity: inputValidity, status: {complete: allocate('uint32', 1).view}}
    });
    const predictions = allocate('float32', 3);
    const predictionStatus = {complete: allocate('uint32', 1).view};
    const values = allocate('float32', 6);
    const validity = allocate('uint32', 6);
    graph.add(preparation);
    graph.add(
      new GPUNeuralConvolution({
        device,
        shape: {
          batchSize: 1,
          inputChannels: 1,
          outputChannels: 1,
          inputWidth: 6,
          inputHeight: 1,
          kernelWidth: 3,
          kernelHeight: 1,
          strideX: 2,
          paddingX: 1
        },
        input: tensor,
        weights: {format: 'float32', values: allocate('float32', Float32Array.of(0, 1, 0)).view},
        output: {values: predictions.view, status: predictionStatus}
      })
    );
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: preparation.geometry,
        predictions: predictions.view,
        inputValidity,
        predictionStatus,
        output: {
          values: values.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    expect(await readFloat32(predictions.buffer)).toEqual([0, 2, 4]);
    const expected = restoreModelTileOnCPU({
      model,
      modelSize: [6, 1],
      sourceSize: [6, 1],
      predictions: [0, 2, 4],
      inputValidity: [1, 1, 1, 1, 1, 1]
    });
    const actual = await readFloat32(values.buffer);
    expectRaster(actual, expected.values, 0);
    expect(actual).toEqual([0, 1, 2, 3, 4, 4]);
    expect(await readUint32(validity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('carries tap validity through a resized identity round trip', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeModel({input: {paddingMultiple: 1}});
    const sourceGrid = {...ROTATED_GRID, width: 4, height: 1};
    const samples = Float32Array.of(10, 10, NaN, NaN);
    const tensor = allocate('float32', 2);
    const inputValidity = allocate('uint32', 2);
    const inputStatus = {complete: allocate('uint32', 1).view};
    const prepare = new GPUModelTensorInput({
      device,
      model,
      sourceGrid,
      modelSize: [2, 1],
      fillValue: -70,
      bands: [
        {
          id: 'red',
          format: 'float32',
          storage: {kind: 'buffer', values: allocate('float32', samples).view}
        }
      ],
      output: {tensor: tensor.view, validity: inputValidity.view, status: inputStatus}
    });
    const values = allocate('float32', 4);
    const validity = allocate('uint32', 4);
    graph.add(prepare);
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: prepare.geometry,
        predictions: tensor.view,
        inputValidity: inputValidity.view,
        predictionStatus: inputStatus,
        output: {
          values: values.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    expect(await readFloat32(tensor.buffer)).toEqual([10, -70]);
    expect(await readUint32(inputValidity.buffer)).toEqual([1, 0]);
    const expected = restoreModelTileOnCPU({
      model,
      modelSize: [2, 1],
      sourceSize: [4, 1],
      predictions: [10, -70],
      inputValidity: [1, 0]
    });
    const actual = await readFloat32(values.buffer);
    expectRaster(actual, expected.values, 0);
    expect(actual[1]).toBeNaN();
    expect(await readUint32(validity.buffer)).toEqual([1, 0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  8192, 65536
])('chooses the exact categorical cell around the half-pixel boundary for width %i', async narrowWidth => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const wideWidth = narrowWidth + 1;
    const nearBoundary = narrowWidth / 2 + 1;
    const grid = {...ROTATED_GRID, width: narrowWidth, height: 1};
    const sourceGrid = {...grid, width: wideWidth};
    const model = makeModel({
      input: {paddingMultiple: 1, tileSize: [wideWidth, 1]},
      output: {
        kind: 'class-id',
        dtype: 'uint32',
        layout: 'NCHW',
        outputStride: 1,
        classNames: ['left', 'right']
      }
    });
    const labels = new Uint32Array(narrowWidth);
    labels.fill(1, nearBoundary);
    const raster = allocate('uint32', labels);
    const modelMask = new Uint32Array(narrowWidth).fill(1);
    modelMask[nearBoundary] = 0;
    const mask = allocate('uint32', modelMask);
    const tensor = allocate('float32', wideWidth);
    const tensorValidity = allocate('uint32', wideWidth);
    const classIds = allocate('uint32', wideWidth);
    const validity = allocate('uint32', wideWidth);
    graph.add(
      new GPUModelTensorInput({
        device,
        model,
        sourceGrid: grid,
        modelSize: [wideWidth, 1],
        method: 'nearest',
        bands: [
          {
            id: 'red',
            format: 'uint32',
            storage: {kind: 'buffer', values: raster.view},
            validity: mask.view
          }
        ],
        output: {
          tensor: tensor.view,
          validity: tensorValidity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    graph.add(
      new GPUModelTensorOutput({
        device,
        model,
        geometry: {sourceGrid, modelSize: [narrowWidth, 1]},
        predictions: raster.view,
        inputValidity: mask.view,
        output: {
          classIds: classIds.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    const expected = restoreModelTileOnCPU({
      model,
      modelSize: [narrowWidth, 1],
      sourceSize: [wideWidth, 1],
      predictions: labels,
      inputValidity: modelMask
    });
    const actualLabels = await readUint32(classIds.buffer);
    expect(actualLabels).toEqual([...expected.classIds]);
    expect(actualLabels.slice(nearBoundary, nearBoundary + 3)).toEqual([0, 0xffffffff, 1]);
    expect((await readFloat32(tensor.buffer)).slice(nearBoundary, nearBoundary + 3)).toEqual([
      0, 0, 1
    ]);
    expect((await readUint32(tensorValidity.buffer)).slice(nearBoundary, nearBoundary + 3)).toEqual(
      [1, 0, 1]
    );
    expect(await readUint32(validity.buffer)).toEqual([...expected.validity]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'uint32',
  'float32'
] as const)('preserves a unit residual when centering a %s sample', async format => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {allocate, graph} = fixture;
  try {
    const model = makeModel({
      input: {
        paddingMultiple: 1,
        bands: [
          {
            name: 'red',
            normalization: {kind: 'mean-std', mean: 16777216, standardDeviation: 1}
          }
        ]
      }
    });
    const sourceGrid = {...ROTATED_GRID, width: 1, height: 1};
    const source = format === 'uint32' ? Uint32Array.of(16777217) : Float32Array.of(1);
    const band: GPURasterBand =
      format === 'uint32'
        ? {id: 'red', format, storage: {kind: 'buffer', values: allocate(format, source).view}}
        : {
            id: 'red',
            format,
            storage: {kind: 'buffer', values: allocate(format, source).view},
            offset: 16777216
          };
    const tensor = allocate('float32', 1);
    const validity = allocate('uint32', 1);
    graph.add(
      new GPUModelTensorInput({
        device,
        model,
        sourceGrid,
        bands: [band],
        output: {
          tensor: tensor.view,
          validity: validity.view,
          status: {complete: allocate('uint32', 1).view}
        }
      })
    );
    fixture.submit();
    const expected = prepareModelTileOnCPU({
      model,
      sourceSize: [1, 1],
      modelSize: [1, 1],
      bands: [{name: 'red', format, values: source, offset: band.offset}]
    });
    expectRaster(await readFloat32(tensor.buffer), expected.values, 0);
    expect(await readFloat32(tensor.buffer)).toEqual([1]);
    expect(await readUint32(validity.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
