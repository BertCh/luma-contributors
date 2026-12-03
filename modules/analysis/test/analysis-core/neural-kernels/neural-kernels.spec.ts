// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createFillNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralActivation,
  GPUNeuralConvolution,
  GPUNeuralDeformableConvolution,
  GPUNeuralDepthwiseConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralKernelSet,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm,
  GPUNeuralRotaryEmbedding,
  getGPUNeuralAttentionParameterValues,
  getGPUNeuralLayerNormParameterValues,
  getGPUNeuralRotaryParameterValues,
  packNeuralQuantizedWeights
} from '../../../src/analysis-core/neural-kernels/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  makeQuantizedReference,
  referenceAttention,
  referenceConvolution,
  referenceEpilogue,
  referenceLayerNorm,
  referenceMatMul,
  referenceRotary,
  sampleNeuralValues
} from './neural-kernel-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;

function makeResult(fixture: Fixture, length: number, byteOffset = 0) {
  const values = fixture.view('float32', new Float32Array(length).fill(-999), byteOffset);
  const complete = fixture.view('uint32', Uint32Array.of(81), 12);
  return {
    values,
    complete,
    byteOffset,
    output: {values: values.view, status: {complete: complete.view}}
  };
}

function expectNear(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  absolute: number,
  relative: number
) {
  expect(actual.length).toBe(expected.length);
  let worst = 0;
  let worstIndex = 0;
  for (let index = 0; index < expected.length; index++) {
    const error =
      Math.abs(actual[index] - expected[index]) / (absolute + relative * Math.abs(expected[index]));
    expect(Number.isFinite(error), `nonfinite result at ${index}`).toBe(true);
    if (error > worst) {
      worst = error;
      worstIndex = index;
    }
  }
  expect(
    worst,
    `index ${worstIndex}: got ${actual[worstIndex]}, expected ${expected[worstIndex]}`
  ).toBeLessThanOrEqual(1);
}

async function readResult(result: ReturnType<typeof makeResult>) {
  expect(await readIntegers(result.complete.buffer, 12)).toEqual([1]);
  return await readFloats(result.values.buffer, result.byteOffset);
}

it('compares published and register-blocked GEMM across odd output tiles and a fused epilogue', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 35;
    const inner = 9;
    const columns = 37;
    const left = sampleNeuralValues(rows * inner, 101);
    const right = sampleNeuralValues(inner * columns, 265);
    const leftView = fixture.view('float32', left, 12).view;
    const rightView = fixture.view('float32', right, 268).view;
    const plain = makeResult(fixture, rows * columns, 20);
    const fused = makeResult(fixture, rows * columns, 32);
    const bias = sampleNeuralValues(columns, 739);
    const residual = sampleNeuralValues(rows * columns, 951);
    const props = {
      device,
      rowCount: rows,
      innerWidth: inner,
      columnCount: columns,
      left: leftView,
      right: {format: 'float32' as const, values: rightView}
    };
    fixture.graph.add(
      new GPUNeuralKernelSet({
        kind: 'mat-mul',
        props: {
          ...props,
          id: 'plain',
          output: plain.output
        }
      })
    );
    fixture.graph.add(
      new GPUNeuralMatMul({
        ...props,
        id: 'fused',
        output: fused.output,
        activation: 'gelu',
        bias: fixture.view('float32', bias).view,
        residual: fixture.view('float32', residual).view
      })
    );
    await fixture.run();
    const shape = {rows, inner, columns};
    expectNear(await readResult(plain), referenceMatMul(left, right, shape), 3e-6, 3e-6);
    expectNear(
      await readResult(fused),
      referenceMatMul(left, right, shape, {bias, residual, activation: 'gelu'}),
      5e-6,
      5e-6
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  8, 4
] as const)('keeps int%i GEMM weights packed, preserving odd row and group tails', async bits => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 17;
    const inner = 9;
    const columns = 35;
    const groupSize = 4;
    const left = sampleNeuralValues(rows * inner, 324);
    const reference = makeQuantizedReference(columns, inner, groupSize, bits);
    const words = packNeuralQuantizedWeights(
      reference.packedValues,
      reference.scales,
      {bits, groupSize},
      columns,
      inner
    );
    const result = makeResult(fixture, rows * columns);
    fixture.graph.add(
      new GPUNeuralMatMul({
        device,
        rowCount: rows,
        innerWidth: inner,
        columnCount: columns,
        transposeRight: true,
        left: fixture.view('float32', left).view,
        right: {
          format: bits === 8 ? 'int8' : 'int4',
          words: fixture.view('uint32', words, 28).view,
          groupSize
        },
        output: result.output
      })
    );
    await fixture.run();
    const actual = await readResult(result);
    const shape = {rows, inner, columns, transposeRight: true};
    expectNear(actual, referenceMatMul(left, reference.dequantized, shape), 1e-5, 3e-6);
    const unquantized = referenceMatMul(left, reference.original, shape);
    // No clipping in this fixture. The largest exact half scale is 1/8, so every weight
    // changes by at most 1/16. The dot error is bounded by that times the row's L1 norm.
    for (let row = 0; row < rows; row++) {
      const bound =
        Math.abs(
          left
            .subarray(row * inner, (row + 1) * inner)
            .reduce((sum, value) => sum + Math.abs(value), 0)
        ) /
          16 +
        5e-5;
      for (let column = 0; column < columns; column++) {
        const index = row * columns + column;
        expect(Math.abs(actual[index] - unquantized[index])).toBeLessThanOrEqual(bound);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('samples grouped NCHW input implicitly and handles a direct depthwise channel multiplier', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {
      batchSize: 2,
      inputChannels: 4,
      outputChannels: 6,
      inputHeight: 7,
      inputWidth: 11,
      kernelHeight: 3,
      kernelWidth: 2,
      paddingY: 1,
      paddingX: 1,
      dilationX: 2,
      strideY: 2
    };
    const input = sampleNeuralValues(2 * 4 * 7 * 11, 791);
    const bias = sampleNeuralValues(6, 673);
    const residual = sampleNeuralValues(2 * 6 * 4 * 11, 831);
    const {packedValues, scales, dequantized} = makeQuantizedReference(6, 12, 5, 4);
    const words = packNeuralQuantizedWeights(packedValues, scales, {bits: 4, groupSize: 5}, 6, 12);
    const expected = referenceConvolution(input, dequantized, shape, {
      groups: 2,
      bias,
      residual,
      activation: 'silu'
    });
    const convolution = makeResult(fixture, expected.length);
    fixture.graph.add(
      new GPUNeuralConvolution({
        device,
        shape,
        groups: 2,
        input: fixture.view('float32', input).view,
        weights: {format: 'int4', groupSize: 5, words: fixture.view('uint32', words).view},
        bias: fixture.view('float32', bias, 12).view,
        residual: fixture.view('float32', residual).view,
        activation: 'silu',
        output: convolution.output
      })
    );

    const depthShape = {
      batchSize: 1,
      inputChannels: 2,
      outputChannels: 4,
      inputHeight: 3,
      inputWidth: 5,
      kernelHeight: 2,
      kernelWidth: 3,
      paddingY: 1,
      paddingX: 1,
      strideX: 2
    };
    const depthInput = sampleNeuralValues(30, 342);
    const depthWeights = sampleNeuralValues(24, 234);
    const depthBias = Float32Array.of(-0.1, 0.2, -0.3, 0.4);
    const depthExpected = referenceConvolution(depthInput, depthWeights, depthShape, {
      groups: 2,
      bias: depthBias,
      activation: 'relu'
    });
    const depthwise = makeResult(fixture, depthExpected.length, 24);
    fixture.graph.add(
      new GPUNeuralDepthwiseConvolution({
        device,
        shape: depthShape,
        input: fixture.view('float32', depthInput).view,
        weights: {format: 'float32', values: fixture.view('float32', depthWeights).view},
        bias: fixture.view('float32', depthBias).view,
        activation: 'relu',
        output: depthwise.output
      })
    );

    await fixture.run();
    expectNear(await readResult(convolution), expected, 5e-6, 5e-6);
    expectNear(await readResult(depthwise), depthExpected, 3e-6, 3e-6);
  } finally {
    fixture.destroy();
  }
});

it('sums a 5000 by 5000 depthwise filter of ones exactly', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 5000;
    const {graph} = fixture;
    const ones = createTransientView(graph, 'depthwise-ones', 'float32', width * width);
    graph.add(
      createFillNode(graph, {
        id: 'fill-depthwise-ones',
        operation: 'depthwise-ones',
        view: ones,
        type: 'f32',
        value: '1.0'
      })
    );
    const result = makeResult(fixture, 1);
    graph.add(
      new GPUNeuralDepthwiseConvolution({
        device,
        shape: {
          batchSize: 1,
          inputChannels: 1,
          outputChannels: 1,
          inputHeight: width,
          inputWidth: width,
          kernelHeight: width,
          kernelWidth: width
        },
        input: ones,
        weights: {format: 'float32', values: ones},
        output: result.output
      })
    );
    await fixture.run();
    expect(await readResult(result)).toEqual([25_000_000]);
  } finally {
    fixture.destroy();
  }
});

it('uses DCNv2 fractional offsets and distinct weight and offset groups with zero extension', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {
      batchSize: 2,
      inputChannels: 4,
      outputChannels: 6,
      inputHeight: 3,
      inputWidth: 5,
      kernelHeight: 2,
      kernelWidth: 1,
      paddingY: 1,
      strideX: 2
    };
    const input = sampleNeuralValues(2 * 4 * 3 * 5, 52);
    const weights = sampleNeuralValues(6 * 4, 21);
    const outputArea = 4 * 3;
    const offsets = sampleNeuralValues(2 * 4 * 2 * 2 * outputArea, 570);
    offsets[0] = 0.625;
    offsets[outputArea] = -0.25;
    offsets[2 * outputArea] = 12;
    const modulation = sampleNeuralValues(2 * 4 * 2 * outputArea, 37).map(
      value => 0.5 + value * 0.5
    );
    modulation[1] = 0;
    const expected = referenceConvolution(input, weights, shape, {
      groups: 2,
      deformable: {
        offsetGroups: 4,
        offsets,
        modulation
      }
    });
    const result = makeResult(fixture, expected.length);
    fixture.graph.add(
      new GPUNeuralDeformableConvolution({
        device,
        shape,
        groups: 2,
        offsetGroups: 4,
        input: fixture.view('float32', input).view,
        weights: {format: 'float32', values: fixture.view('float32', weights).view},
        offsets: fixture.view('float32', offsets).view,
        modulation: fixture.view('float32', modulation).view,
        output: result.output
      })
    );
    await fixture.run();
    expectNear(await readResult(result), expected, 4e-6, 4e-6);
  } finally {
    fixture.destroy();
  }
});

it('matches stable softmax across multiple tiles with rotary positions and broadcast additive masks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {
      batchSize: 2,
      headCount: 2,
      queryCount: 65,
      keyCount: 19,
      queryWidth: 5,
      valueWidth: 3
    };
    const query = sampleNeuralValues(4 * 65 * 5, 15);
    const key = sampleNeuralValues(4 * 19 * 5, 931);
    const inputValues = sampleNeuralValues(4 * 19 * 3, 499);
    const mask = sampleNeuralValues(2 * 65 * 19, 503);
    for (const head of [0, 1]) {
      const base = head * 65 * 19;
      mask.fill(-Infinity, base, base + 19);
      mask.fill(-Infinity, base + 19, base + 19 + 16);
      mask[base + 2 * 19 + 18] = 80;
    }
    const maskShape = [1, 2, 65, 19] as const;
    const cosine = Float32Array.from({length: 2 * 66}, (_, index) => Math.cos(index * 0.389));
    const sine = Float32Array.from({length: 2 * 66}, (_, index) => Math.sin(index * 0.389));
    const scale = 0.375;
    const result = makeResult(fixture, 4 * 65 * 3);
    const queryView = fixture.view('float32', query).view;
    const keyView = fixture.view('float32', key).view;
    const valuesView = fixture.view('float32', inputValues).view;
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        device,
        ...shape,
        query: queryView,
        key: keyView,
        inputValues: valuesView,
        output: result.output,
        mask: {values: fixture.view('float32', mask).view, shape: maskShape},
        parameters: fixture.view('uint32', getGPUNeuralAttentionParameterValues(scale, 1, 3)).view,
        rotary: {
          table: {
            rotaryWidth: 4,
            positionCount: 66,
            cosine: fixture.view('float32', cosine, 12).view,
            sine: fixture.view('float32', sine).view
          }
        }
      })
    );
    const unmasked = makeResult(fixture, 4 * 65 * 3);
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        id: 'unmasked-attention',
        device,
        ...shape,
        query: queryView,
        key: keyView,
        inputValues: valuesView,
        output: unmasked.output
      })
    );
    await fixture.run();
    const actual = await readResult(result);
    expectNear(
      actual,
      referenceAttention(query, key, inputValues, shape, {
        scale,
        mask: {values: mask, shape: maskShape},
        rotary: {queryPositionOffset: 1, keyPositionOffset: 3, width: 4, cosine, sine}
      }),
      6e-6,
      5e-6
    );
    expectNear(
      await readResult(unmasked),
      referenceAttention(query, key, inputValues, shape),
      6e-6,
      5e-6
    );
    for (let group = 0; group < 4; group++) {
      expect(actual.slice(group * 65 * 3, group * 65 * 3 + 3)).toEqual([0, 0, 0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('rotates interleaved pairs and runs standalone bias, sigmoid and residual in one pass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 5;
    const positionCount = 3;
    const input = sampleNeuralValues(2 * positionCount * width, 15);
    const inputView = fixture.view('float32', input).view;
    const cosine = Float32Array.of(1, 1, 0, 0, 1, -1, -1, 1);
    const sine = Float32Array.of(0, 0, 1, -1, 0, 0, 0, 0);
    const rotated = makeResult(fixture, input.length);
    fixture.graph.add(
      new GPUNeuralRotaryEmbedding({
        device,
        sequenceCount: 2,
        positionCount,
        width,
        parameters: fixture.view('uint32', getGPUNeuralRotaryParameterValues(1)).view,
        input: inputView,
        rotary: {
          rotaryWidth: 4,
          positionCount: 4,
          pairing: 'interleaved',
          cosine: fixture.view('float32', cosine).view,
          sine: fixture.view('float32', sine).view
        },
        output: rotated.output
      })
    );
    const activated = makeResult(fixture, input.length);
    const bias = Float32Array.of(0, 5, -5, -0.1, 0.2);
    const residual = sampleNeuralValues(input.length, 249);
    fixture.graph.add(
      new GPUNeuralActivation({
        device,
        rowCount: 2 * positionCount,
        width,
        input: rotated.values.view,
        activation: 'sigmoid',
        bias: fixture.view('float32', bias).view,
        residual: fixture.view('float32', residual).view,
        output: activated.output
      })
    );
    await fixture.run();
    const expectedRotation = referenceRotary(input, positionCount, width, 1, {
      width: 4,
      pairing: 'interleaved',
      cosine,
      sine
    });
    expectNear(await readResult(rotated), expectedRotation, 1e-6, 1e-6);
    expectNear(
      await readResult(activated),
      referenceEpilogue(expectedRotation, width, {activation: 'sigmoid', bias, residual}),
      2e-6,
      2e-6
    );
  } finally {
    fixture.destroy();
  }
});

it('retains normal negative GELU and SiLU tails in standalone and fused activation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unit = fixture.view('float32', Float32Array.of(1)).view;
    const cases = [
      {activation: 'gelu', value: -5.25, expected: -3.9584638217617174e-8},
      {activation: 'silu', value: -89, expected: -1.982353569998212e-37}
    ] as const;
    const results = cases.map(({activation, value, expected}) => {
      const input = fixture.view('float32', Float32Array.of(value)).view;
      const standalone = makeResult(fixture, 1);
      const matrix = makeResult(fixture, 1);
      const convolution = makeResult(fixture, 1);
      fixture.graph.add(
        new GPUNeuralActivation({
          id: `standalone-${activation}-tail`,
          device,
          rowCount: 1,
          width: 1,
          input,
          activation,
          output: standalone.output
        })
      );
      fixture.graph.add(
        new GPUNeuralMatMul({
          id: `matrix-${activation}-tail`,
          device,
          rowCount: 1,
          innerWidth: 1,
          columnCount: 1,
          left: input,
          right: {format: 'float32', values: unit},
          activation,
          output: matrix.output
        })
      );
      fixture.graph.add(
        new GPUNeuralDepthwiseConvolution({
          id: `convolution-${activation}-tail`,
          device,
          shape: {
            batchSize: 1,
            inputChannels: 1,
            outputChannels: 1,
            inputHeight: 1,
            inputWidth: 1,
            kernelHeight: 1,
            kernelWidth: 1
          },
          input,
          weights: {format: 'float32', values: unit},
          activation,
          output: convolution.output
        })
      );
      return {expected, outputs: [standalone, matrix, convolution]};
    });
    await fixture.run();
    for (const {expected, outputs} of results) {
      for (const output of outputs) {
        expectNear(await readResult(output), [expected], 0, 2e-5);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('normalizes an odd residual stream and refreshes finite status when epsilon changes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 67;
    const rowCount = 3;
    const input = sampleNeuralValues(rowCount * width, 482);
    const residual = sampleNeuralValues(rowCount * width, 37);
    input.fill(5, width, 2 * width);
    residual.fill(-2, width, 2 * width);
    // At this common offset direct f32 mean accumulation loses the channel differences.
    for (let channel = 0; channel < width; channel++) {
      input[2 * width + channel] = 2 ** 20 + (channel % 17) * 0.25;
      residual[2 * width + channel] = ((channel % 7) - 3) * 0.125;
    }
    const scale = sampleNeuralValues(width, 749);
    const shift = sampleNeuralValues(width, 199);
    const epsilon = 1 / 16;
    const parameters = fixture.view('float32', getGPUNeuralLayerNormParameterValues(epsilon));
    const result = makeResult(fixture, input.length, 16);
    const residualSum = fixture.view('float32', new Float32Array(input.length), 20);
    const props = {
      device,
      rowCount,
      width,
      input: fixture.view('float32', input).view,
      residual: fixture.view('float32', residual).view,
      scale: fixture.view('float32', scale).view,
      shift: fixture.view('float32', shift).view,
      parameters: parameters.view
    };
    fixture.graph.add(
      new GPUNeuralResidualLayerNorm({
        ...props,
        output: {...result.output, residualSum: residualSum.view}
      })
    );
    const scratchResult = makeResult(fixture, input.length, 28);
    fixture.graph.add(
      new GPUNeuralResidualLayerNorm({
        ...props,
        id: 'layer-norm-with-scratch',
        output: scratchResult.output
      })
    );
    await fixture.run();
    const expected = referenceLayerNorm(input, width, epsilon, residual, scale, shift);
    expectNear(await readResult(result), expected.values, 5e-6, 5e-6);
    expectNear(await readResult(scratchResult), expected.values, 5e-6, 5e-6);
    const actualSum = await readFloats(residualSum.buffer, 20);
    expectNear(actualSum, expected.sum, 2e-7, 2e-7);
    expect(actualSum.slice(2 * width)).toEqual(Array.from(expected.sum.subarray(2 * width)));
    parameters.buffer.write(Float32Array.of(0));
    await fixture.run();
    expect(await readIntegers(result.complete.buffer, 12)).toEqual([0]);
    expect((await readFloats(result.values.buffer, 16)).every(Number.isNaN)).toBe(true);
    expect(await readIntegers(scratchResult.complete.buffer, 12)).toEqual([0]);
    expect((await readFloats(scratchResult.values.buffer, 28)).every(Number.isNaN)).toBe(true);
    parameters.buffer.write(getGPUNeuralLayerNormParameterValues(0.125));
    await fixture.run();
    const replayExpected = referenceLayerNorm(input, width, 0.125, residual, scale, shift).values;
    expectNear(await readResult(result), replayExpected, 5e-6, 5e-6);
    expectNear(await readResult(scratchResult), replayExpected, 5e-6, 5e-6);
  } finally {
    fixture.destroy();
  }
});

it('retains DCNv2 subpixel offsets at wide origins and invalidates raw offsets after ReLU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {
      batchSize: 1,
      inputChannels: 1,
      outputChannels: 1,
      inputHeight: 1,
      inputWidth: 4098,
      kernelHeight: 1,
      kernelWidth: 1,
      strideX: 4096
    };
    const input = new Float32Array(4098);
    input[4095] = 8192;
    input[4097] = 4096;
    const offsets = fixture.view('float32', Float32Array.of(0, 0, 0, 2 ** -12));
    const result = makeResult(fixture, 2);
    fixture.graph.add(
      new GPUNeuralDeformableConvolution({
        device,
        shape,
        input: fixture.view('float32', input).view,
        weights: {format: 'float32', values: fixture.view('float32', Float32Array.of(1)).view},
        offsets: offsets.view,
        modulation: fixture.view('float32', Float32Array.of(1, 1)).view,
        activation: 'relu',
        output: result.output
      })
    );
    await fixture.run();
    expect(await readResult(result)).toEqual([0, 1]);
    offsets.buffer.write(Float32Array.of(0, 0, 0, NaN));
    await fixture.run();
    const invalid = await readFloats(result.values.buffer);
    expect(invalid[0]).toBe(0);
    expect(invalid[1]).toBeNaN();
    expect(await readIntegers(result.complete.buffer, 12)).toEqual([0]);
    offsets.buffer.write(Float32Array.of(0, 0, 0, -(2 ** -12)));
    await fixture.run();
    expect(await readResult(result)).toEqual([0, 2]);
  } finally {
    fixture.destroy();
  }
});

it('retains small attention weights in both key orders across 65,537 keys', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const keyCount = 65_537;
    const key = new Float32Array(keyCount).fill(-17);
    const inputValues = new Float32Array(keyCount);
    key[0] = 0;
    inputValues[0] = 1;
    const shape = {
      batchSize: 1,
      headCount: 1,
      queryCount: 1,
      keyCount,
      queryWidth: 1,
      valueWidth: 1
    };
    const query = fixture.view('float32', Float32Array.of(1)).view;
    const forward = makeResult(fixture, 1);
    const reverse = makeResult(fixture, 1);
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        id: 'forward-key-order',
        device,
        ...shape,
        query,
        key: fixture.view('float32', key).view,
        inputValues: fixture.view('float32', inputValues).view,
        output: forward.output
      })
    );
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        id: 'reverse-key-order',
        device,
        ...shape,
        query,
        key: fixture.view('float32', key.slice().reverse()).view,
        inputValues: fixture.view('float32', inputValues.slice().reverse()).view,
        output: reverse.output
      })
    );
    await fixture.run();
    const expected = [1 / (1 + 65536 * Math.exp(-17))];
    const actualForward = await readResult(forward);
    const actualReverse = await readResult(reverse);
    expectNear(actualForward, expected, 7e-7, 0);
    expectNear(actualReverse, expected, 7e-7, 0);
    expectNear(actualForward, actualReverse, 7e-7, 0);
  } finally {
    fixture.destroy();
  }
});

it('keeps scaled logits and normalized attention values in range at float32 extremes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shape = {batchSize: 1, headCount: 1, queryCount: 1, queryWidth: 1, valueWidth: 1};
    const oneKey = fixture.view('float32', Float32Array.of(2 ** 64));
    const scaled = makeResult(fixture, 1);
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        id: 'scaled-large-logit',
        device,
        ...shape,
        keyCount: 1,
        query: fixture.view('float32', Float32Array.of(2 ** 64)).view,
        key: oneKey.view,
        inputValues: fixture.view('float32', Float32Array.of(7)).view,
        parameters: fixture.view('uint32', getGPUNeuralAttentionParameterValues(0.25)).view,
        output: scaled.output
      })
    );
    const query = fixture.view('float32', Float32Array.of(1)).view;
    const averaged = [2, 17].map(keyCount => {
      const result = makeResult(fixture, 1);
      fixture.graph.add(
        new GPUNeuralFlashAttention({
          id: `large-average-${keyCount}`,
          device,
          ...shape,
          keyCount,
          query,
          key: fixture.view('float32', new Float32Array(keyCount)).view,
          inputValues: fixture.view('float32', new Float32Array(keyCount).fill(2 ** 127)).view,
          output: result.output
        })
      );
      return result;
    });
    await fixture.run();
    expect(await readResult(scaled)).toEqual([7]);
    for (const result of averaged) {
      expectNear(await readResult(result), [2 ** 127], 0, 3e-7);
    }
    oneKey.buffer.write(Float32Array.of(-Infinity));
    await fixture.run();
    expect((await readFloats(scaled.values.buffer))[0]).toBeNaN();
    expect(await readIntegers(scaled.complete.buffer, 12)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('cancels finite key-broadcast mask shifts on replay and honors nonfinite masks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const mask = fixture.view('float32', Float32Array.of(0));
    const result = makeResult(fixture, 1);
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        device,
        batchSize: 1,
        headCount: 1,
        queryCount: 1,
        keyCount: 2,
        queryWidth: 1,
        valueWidth: 1,
        query: fixture.view('float32', Float32Array.of(1)).view,
        key: fixture.view('float32', Float32Array.of(0, 1)).view,
        inputValues: fixture.view('float32', Float32Array.of(0, 1)).view,
        mask: {shape: [1, 1, 1, 1], values: mask.view},
        output: result.output
      })
    );
    await fixture.run();
    const baseline = await readResult(result);
    expectNear(baseline, [0.7310585786300049], 2e-7, 0);
    mask.buffer.write(Float32Array.of(2 ** 25));
    await fixture.run();
    expect(await readResult(result)).toEqual(baseline);
    mask.buffer.write(Float32Array.of(-Infinity));
    await fixture.run();
    expect(await readResult(result)).toEqual([0]);
    for (const invalid of [Infinity, NaN]) {
      mask.buffer.write(Float32Array.of(invalid));
      await fixture.run();
      expect((await readFloats(result.values.buffer))[0]).toBeNaN();
      expect(await readIntegers(result.complete.buffer, 12)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('retains a normal weighted value when its relative probability underflows in a tile or merge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const query = fixture.view('float32', Float32Array.of(1)).view;
    const cases = [2, 17].map(keyCount => {
      const logits = new Float32Array(keyCount).fill(-256);
      logits[0] = 0;
      logits[keyCount - 1] = -104;
      const key = fixture.view('float32', logits);
      const values = new Float32Array(keyCount);
      values[keyCount - 1] = 2 ** 127;
      const result = makeResult(fixture, 1);
      fixture.graph.add(
        new GPUNeuralFlashAttention({
          id: `underflowing-probability-${keyCount}`,
          device,
          batchSize: 1,
          headCount: 1,
          queryCount: 1,
          queryWidth: 1,
          valueWidth: 1,
          keyCount,
          query,
          key: key.view,
          inputValues: fixture.view('float32', values).view,
          output: result.output
        })
      );
      return {key, logits, result};
    });
    for (const logit of [-104, -90]) {
      for (const {key, logits} of cases) {
        logits[logits.length - 1] = logit;
        key.buffer.write(logits);
      }
      await fixture.run();
      const expected = Math.exp(logit) * 2 ** 127;
      for (const {result} of cases) {
        expectNear(await readResult(result), [expected], 0, 2e-5);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('executes the aligned attention cache and a 1024-channel fallback on fixed shapes', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const wideQueryWidth = 1024;
    // Two rows of keys and values need at least this limit before fixed tile state.
    const wideValueWidth = Math.max(
      wideQueryWidth,
      Math.ceil(
        device.limits.maxComputeWorkgroupStorageSize / (2 * Float32Array.BYTES_PER_ELEMENT)
      ) - wideQueryWidth
    );
    const fixtures = [
      {queryWidth: 682, valueWidth: 683, keyCount: 3},
      {queryWidth: wideQueryWidth, valueWidth: wideValueWidth, keyCount: 2}
    ].map(({queryWidth, valueWidth, keyCount}, index) => {
      const shape = {batchSize: 1, headCount: 1, queryCount: 1, queryWidth, valueWidth, keyCount};
      const wide = queryWidth === wideQueryWidth;
      const query = wide ? new Float32Array(queryWidth) : sampleNeuralValues(queryWidth, 39);
      const key = wide
        ? new Float32Array(keyCount * queryWidth)
        : sampleNeuralValues(keyCount * queryWidth, 71);
      const inputValues = wide
        ? new Float32Array(keyCount * valueWidth)
        : sampleNeuralValues(keyCount * valueWidth, 47);
      if (wide) {
        // The last channel alone makes the scaled logits [0, 1] at scale 1/32.
        query[queryWidth - 1] = 32;
        key[key.length - 1] = 1;
        inputValues.fill(1, valueWidth);
      }
      const result = makeResult(fixture, valueWidth);
      fixture.graph.add(
        new GPUNeuralFlashAttention({
          id: `attention-width-${index}`,
          device,
          ...shape,
          query: fixture.view('float32', query).view,
          key: fixture.view('float32', key).view,
          inputValues: fixture.view('float32', inputValues).view,
          output: result.output
        })
      );
      const expected = wide
        ? new Float64Array(valueWidth).fill(1 / (1 + Math.exp(-1)))
        : referenceAttention(query, key, inputValues, shape);
      return {result, expected};
    });
    await fixture.run();
    for (const {result, expected} of fixtures) {
      expectNear(await readResult(result), expected, 5e-6, 5e-6);
    }
  } finally {
    fixture.destroy();
  }
});

it('updates standalone and fused rotary offsets on one compiled graph and guards table bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const standaloneParameters = fixture.view('uint32', getGPUNeuralRotaryParameterValues(0));
    const fusedParameters = fixture.view('uint32', getGPUNeuralAttentionParameterValues(1));
    const query = fixture.view('float32', Float32Array.of(1, 0)).view;
    const table = {
      rotaryWidth: 2,
      positionCount: 3,
      cosine: fixture.view('float32', Float32Array.of(1, 0, -1)).view,
      sine: fixture.view('float32', Float32Array.of(0, 1, 0)).view
    };
    const standalone = makeResult(fixture, 2);
    fixture.graph.add(
      new GPUNeuralRotaryEmbedding({
        device,
        sequenceCount: 1,
        positionCount: 1,
        width: 2,
        input: query,
        parameters: standaloneParameters.view,
        rotary: table,
        output: standalone.output
      })
    );
    const fused = makeResult(fixture, 1);
    fixture.graph.add(
      new GPUNeuralFlashAttention({
        device,
        batchSize: 1,
        headCount: 1,
        queryCount: 1,
        queryWidth: 2,
        keyCount: 2,
        valueWidth: 1,
        query,
        key: fixture.view('float32', Float32Array.of(1, 0, 1, 0)).view,
        inputValues: fixture.view('float32', Float32Array.of(2, 8)).view,
        parameters: fusedParameters.view,
        rotary: {table},
        output: fused.output
      })
    );
    await fixture.run();
    expectNear(await readResult(standalone), [1, 0], 1e-7, 0);
    expectNear(await readResult(fused), [(2 * Math.E + 8) / (Math.E + 1)], 1e-6, 1e-6);
    standaloneParameters.buffer.write(getGPUNeuralRotaryParameterValues(1));
    fusedParameters.buffer.write(getGPUNeuralAttentionParameterValues(1, 1));
    await fixture.run();
    expectNear(await readResult(standalone), [0, 1], 1e-7, 0);
    expectNear(await readResult(fused), [(2 + 8 * Math.E) / (Math.E + 1)], 1e-6, 1e-6);
    standaloneParameters.buffer.write(getGPUNeuralRotaryParameterValues(0xffffffff));
    fusedParameters.buffer.write(getGPUNeuralAttentionParameterValues(1, 0, 2));
    await fixture.run();
    for (const result of [standalone, fused]) {
      expect((await readFloats(result.values.buffer)).every(Number.isNaN)).toBe(true);
      expect(await readIntegers(result.complete.buffer, 12)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('scales opposite-sign LayerNorm inputs before an overflowing anchor subtraction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const components = Float32Array.of(-(2 ** 127), 2 ** 127, 2 ** 127, 2 ** 127 + 2 ** 104);
    const half = components.map(value => value / 2);
    const parameters = fixture.view('float32', getGPUNeuralLayerNormParameterValues(1)).view;
    const withResidual = makeResult(fixture, 4);
    const withoutResidual = makeResult(fixture, 4);
    fixture.graph.add(
      new GPUNeuralResidualLayerNorm({
        id: 'large-variance-plain',
        device,
        rowCount: 2,
        width: 2,
        parameters,
        input: fixture.view('float32', components).view,
        output: withoutResidual.output
      })
    );
    const halfView = fixture.view('float32', half).view;
    fixture.graph.add(
      new GPUNeuralResidualLayerNorm({
        id: 'large-variance-residual',
        device,
        rowCount: 2,
        width: 2,
        parameters,
        input: halfView,
        residual: halfView,
        output: withResidual.output
      })
    );
    await fixture.run();
    for (const result of [withResidual, withoutResidual]) {
      expectNear(await readResult(result), [-1, 1, -1, 1], 2e-7, 0);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the variance of a tiny normal LayerNorm row in range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = makeResult(fixture, 2);
    fixture.graph.add(
      new GPUNeuralResidualLayerNorm({
        device,
        rowCount: 1,
        width: 2,
        input: fixture.view('float32', Float32Array.of(-(2 ** -64), 2 ** -64)).view,
        parameters: fixture.view('float32', getGPUNeuralLayerNormParameterValues(2 ** -126)).view,
        output: result.output
      })
    );
    await fixture.run();
    expectNear(await readResult(result), [-0.4472135955, 0.4472135955], 2e-7, 0);
  } finally {
    fixture.destroy();
  }
});
