// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPULineIntegralConvolution} from '../../../src/raster-analysis/flow-texture/gpu-line-integral-convolution';
import {
  getGPULineIntegralConvolutionParameterValues,
  GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH,
  GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH
} from '../../../src/raster-analysis/flow-texture/line-integral-convolution-parameters';
import {convolveLineIntegralOnCPU} from '../../oracles/line-integral-convolution-cpu';
import {GraphHarness} from '../../gpu-spatial-analysis/trajectory-staypoints/movement-spec-utils';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CANCELLATION_CASES,
  CANCELLATION_NOISE,
  CANCELLATION_SETTINGS,
  getCancellationLICReference,
  NEAR_PARALLEL_VELOCITY
} from './lic-affine-cancellation-reference';
import {ORDINARY_STEP_CASES, ORDINARY_STEP_COMPARISON_WGSL} from './lic-ordinary-step-fixture';

function createFixture(
  device: Device,
  grid: GPURasterMetadata,
  velocity: readonly [number, number],
  parameterWords: Float32Array
) {
  const harness = new GraphHarness(device, 'lic-cancellation');
  recordWGSLKernelNodes(harness.graph);
  const values = harness.output('values', 'float32', grid.width * grid.height);
  const [noiseNode, convolutionNode] = new GPULineIntegralConvolution({
    id: 'affine',
    grid,
    fieldWidth: 1,
    fieldHeight: 1,
    velocities: harness.input('field', Float32Array.from(velocity), 'float32x2', 1),
    parameters: harness.input(
      'parameters',
      parameterWords,
      'float32',
      GPU_LINE_INTEGRAL_CONVOLUTION_PARAMETER_LENGTH
    ),
    uint32Parameters: harness.input(
      'words',
      new Uint32Array(GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH),
      'uint32',
      GPU_LINE_INTEGRAL_CONVOLUTION_UINT32_PARAMETER_LENGTH
    ),
    stepCount: 1,
    output: {values: values.view}
  }).getCommandNodes(harness.graph);
  return {harness, values, noiseNode, convolutionNode};
}

// The two cosine factors have absolute error at most 2^-11 in this fixture's argument range.
// This also allows their accumulated weight error and final division. A wrong fixture landing
// changes the checked value by at least 1/16 at the distinguishing pixel.
const MAXIMUM_LIC_ERROR = 2 ** -9;

it.each(CANCELLATION_CASES)(
  'samples the exact forward landing on WebGPU for the $name',
  async ({
    grid,
    scaledInverse,
    forwardLanding,
    velocity = NEAR_PARALLEL_VELOCITY,
    settings = CANCELLATION_SETTINGS,
    noise = CANCELLATION_NOISE,
    probePixel = 4
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const parameterWords = getGPULineIntegralConvolutionParameterValues(settings, grid);
    expect(parameterWords[15]).toBe(scaledInverse);
    const expected = getCancellationLICReference(grid, velocity, noise, settings.stepLength ?? 0.5);
    expect(expected.forwardLandings[probePixel]).toBe(forwardLanding);

    const {harness, values, noiseNode, convolutionNode} = createFixture(
      device,
      grid,
      velocity,
      parameterWords
    );
    // Distinct noise on each relevant landing makes a wrong axis or sign observable.
    const noiseBinding = getWGSLKernelNodeRecord(harness.graph, noiseNode.id)!.bindings.find(
      binding => binding.name === 'noise'
    )!;
    const literalNoise = Array.from(noise, value => value.toFixed(3)).join(', ');
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: 'fixed-noise',
        operation: 'LICAffineCancellationFixture',
        invocationCount: noise.length,
        body: 'noise[noiseOffset + index] = FIXED_NOISE[index];',
        declarations: `const FIXED_NOISE = array<f32, ${noise.length}>(${literalNoise});`,
        bindings: [noiseBinding]
      })
    );
    harness.graph.add(convolutionNode);
    await harness.run(async () => {
      const actual = await readFloat32(values.buffer, expected.values.length);
      for (let index = 0; index < expected.values.length; index++) {
        expect(Math.abs(actual[index] - expected.values[index])).toBeLessThan(MAXIMUM_LIC_ERROR);
      }
    });
  }
);

it('matches the shared LIC oracle on the roadmap affine with seeded noise', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid} = CANCELLATION_CASES[0];
  const parameterWords = getGPULineIntegralConvolutionParameterValues(CANCELLATION_SETTINGS, grid);
  const field = {width: 1, height: 1, velocities: Float32Array.from(NEAR_PARALLEL_VELOCITY)};
  const expected = convolveLineIntegralOnCPU(field, grid.width, grid.height, 1, parameterWords, 0);
  const {harness, values, noiseNode, convolutionNode} = createFixture(
    device,
    grid,
    NEAR_PARALLEL_VELOCITY,
    parameterWords
  );
  harness.graph.add(noiseNode);
  harness.graph.add(convolutionNode);
  await harness.run(async () => {
    const actual = await readFloat32(values.buffer, expected.values.length);
    for (let index = 0; index < expected.values.length; index++) {
      expect(Math.abs(actual[index] - expected.values[index])).toBeLessThan(MAXIMUM_LIC_ERROR);
    }
  });
});

it.each(ORDINARY_STEP_CASES)(
  'preserves ordinary step words on the same WebGPU adapter for a $name',
  async ({affine, velocity = NEAR_PARALLEL_VELOCITY, stepLength = 1}) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid: GPURasterMetadata = {width: 3, height: 3, pixelInterpretation: 'area', affine};
    const parameterWords = getGPULineIntegralConvolutionParameterValues(
      {...CANCELLATION_SETTINGS, stepLength},
      grid
    );
    expect(parameterWords[15]).toBe(0);
    const {harness, values, noiseNode, convolutionNode} = createFixture(
      device,
      grid,
      velocity,
      parameterWords
    );
    const convolution = getWGSLKernelNodeRecord(harness.graph, convolutionNode.id)!;
    harness.graph.add(noiseNode);
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: 'ordinary-step-words',
        operation: 'LICOrdinaryStepFixture',
        invocationCount: 1,
        bindings: convolution.bindings,
        declarations: convolution.declarations,
        body: ORDINARY_STEP_COMPARISON_WGSL
      })
    );
    await harness.run(async () => {
      const words = await readUint32(values.buffer, 4);
      const step = new Float32Array(Uint32Array.from(words.slice(0, 2)).buffer);
      const exactColumnIsZero = velocity[0] * affine[4] === velocity[1] * affine[1];
      const ordinaryColumnIsNonzero = (words[2] & 0x7fffffff) !== 0;
      if (exactColumnIsZero && ordinaryColumnIsNonzero) {
        // Adapter rounding can create a spurious column component on the collinear fixture.
        expect(Math.abs(step[0])).toBe(0);
        expect(step[1]).toBeCloseTo(stepLength, 6);
      } else {
        expect(words.slice(0, 2)).toEqual(words.slice(2));
      }
      expect(Math.hypot(...step)).toBeCloseTo(stepLength, 5);
    });
  }
);
