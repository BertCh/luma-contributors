// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUMPPIController} from '../../../src/raster-analysis/cost-distance/mppi-controller/gpu-mppi-controller';
import {GPUMPPIControllerOperation} from '../../../src/raster-analysis/cost-distance/mppi-controller/gpu-mppi-controller-operation';
import {
  getGPUMPPIControllerParameterValues,
  GPU_MPPI_CONTROLLER_PARAMETER_LENGTH
} from '../../../src/raster-analysis/cost-distance/mppi-controller/mppi-controller-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeMPPIReference,
  createMPPIObstacleCourse,
  createMPPISweepCase,
  type MPPIReferenceInput
} from './mppi-reference';

function buildGraph(device: Device, input: MPPIReferenceInput) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const usages = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
  const settings = new GPUParameterBuffer(device, {
    id: 'mppi-test-settings',
    format: 'uint32',
    length: GPU_MPPI_CONTROLLER_PARAMETER_LENGTH,
    values: getGPUMPPIControllerParameterValues(input.settings)
  });
  const stepCount = input.controls.length / 2;
  const {rolloutCount} = input;

  function inputPort<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = device.createBuffer({data: values, usage: usages});
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format)};
  }
  function outputPort<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    rows: number
  ) {
    // Exercise nonzero component offsets on both scalar and vector bindings.
    const prefixWords = 2;
    const buffer = createOutputBuffer(
      device,
      prefixWords + rows * (format === 'float32x2' ? 2 : 1)
    );
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length: rows, byteOffset: prefixWords * 4});
    return {buffer, view};
  }

  try {
    const field = inputPort('field', 'float32', input.values);
    const validity = inputPort('validity', 'uint32', input.validity);
    const nominal = inputPort('nominal', 'float32x2', input.controls);
    const controls = outputPort('controls', 'float32x2', stepCount);
    const weights = outputPort('weights', 'float32', rolloutCount);
    const support = outputPort('support', 'float32', 1);
    const trajectories = outputPort('trajectories', 'float32x2', rolloutCount * (stepCount + 1));
    const complete = outputPort('complete', 'uint32', 1);
    const invalidCount = outputPort('invalid-count', 'uint32', 1);
    const approximation = outputPort('approximation', 'uint32', 1);
    graph.add(
      new GPUMPPIController({
        grid: input.grid,
        field: {
          id: 'field',
          format: 'float32',
          storage: {kind: 'buffer', values: field.view},
          validity: validity.view,
          ...input.calibration
        },
        fieldMode: input.mode,
        stepCount,
        rolloutCount,
        controls: nominal.view,
        parameters: settings.importToGraph(graph),
        output: {
          controls: controls.view,
          weights: weights.view,
          effectiveSupport: support.view,
          trajectories: trajectories.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            approximation: approximation.view
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      settings,
      field: field.buffer,
      validity: validity.buffer,
      async run() {
        submitGraph(device, compiled, undefined);
        const [
          updated,
          normalized,
          effective,
          paths,
          completeStatus,
          invalidStatus,
          approximateStatus
        ] = await Promise.all([
          readFloat32(controls.buffer),
          readFloat32(weights.buffer),
          readFloat32(support.buffer),
          readFloat32(trajectories.buffer),
          readUint32(complete.buffer),
          readUint32(invalidCount.buffer),
          readUint32(approximation.buffer)
        ]);
        return {
          controls: updated.slice(2),
          weights: normalized.slice(2),
          trajectories: paths.slice(2),
          effectiveSupport: effective[2],
          complete: completeStatus[2],
          invalidCount: invalidStatus[2],
          approximation: approximateStatus[2],
          prefixes: [
            updated,
            normalized,
            effective,
            paths,
            completeStatus,
            invalidStatus,
            approximateStatus
          ].flatMap(values => values.slice(0, 2))
        };
      },
      async readInputWords() {
        return await Promise.all(
          [field.buffer, validity.buffer, nominal.buffer, settings.buffer].map(buffer =>
            readUint32(buffer)
          )
        );
      },
      destroy() {
        compiled.destroy();
        settings.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    settings.destroy();
    throw error;
  }
}

function expectClose(actual: readonly number[], expected: ArrayLike<number>, tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `component ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `component ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `component ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

it('matches independently seeded rollouts, normalized weights and effective support on a distance grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPIObstacleCourse();
  const fixture = buildGraph(device, input);
  try {
    const before = await fixture.readInputWords();
    const expected = computeMPPIReference(input);
    expect(expected.invalidCount).toBeGreaterThan(0);
    expect(expected.invalidCount).toBeLessThan(input.rolloutCount);
    const first = await fixture.run();
    expect(first.complete).toBe(1);
    expect(first.approximation).toBe(1);
    expect(first.invalidCount).toBe(expected.invalidCount);
    expectClose(first.trajectories, expected.trajectories, 2e-5);
    expectClose(first.weights, expected.weights, 2e-5);
    expectClose(first.controls, expected.controls, 3e-5);
    expectClose([first.effectiveSupport], [expected.effectiveSupport], 2e-3);
    expect(first.weights.reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(1, 6);
    expect(first.prefixes).toEqual(new Array(14).fill(0));
    expect(await fixture.readInputWords()).toEqual(before);

    expect(await fixture.run()).toEqual(first);
    input.settings = {...input.settings, scenario: 0x89abcdf0};
    fixture.settings.write(getGPUMPPIControllerParameterValues(input.settings));
    const changed = await fixture.run();
    const changedReference = computeMPPIReference(input);
    expect(changed.complete).toBe(1);
    expect(changed.invalidCount).toBe(changedReference.invalidCount);
    expectClose(changed.trajectories, changedReference.trajectories, 2e-5);
    expectClose(changed.weights, changedReference.weights, 2e-5);
    expectClose(changed.controls, changedReference.controls, 3e-5);
    expect(changed.trajectories).not.toEqual(first.trajectories);
  } finally {
    fixture.destroy();
  }
});

it('clears a successful cost-grid update when a replayed segment crosses an invalid interior cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  const fixture = buildGraph(device, input);
  try {
    const first = await fixture.run();
    expect(first.complete).toBe(1);
    expect(first.invalidCount).toBe(0);
    expect(first.weights).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(first.effectiveSupport).toBe(4);
    expect(first.controls).toEqual([4, 0]);
    expect(first.trajectories.slice(0, 4)).toEqual([0.5, 1.5, 3.5, 1.5]);

    input.validity[7] = 0;
    fixture.validity.write(input.validity);
    const blocked = await fixture.run();
    const expected = computeMPPIReference(input);
    expect(blocked.complete).toBe(0);
    expect(blocked.approximation).toBe(0);
    expect(blocked.invalidCount).toBe(4);
    expect(blocked.effectiveSupport).toBe(0);
    expectClose(blocked.weights, expected.weights, 0);
    expectClose(blocked.controls, expected.controls, 0);
    expectClose(blocked.trajectories, expected.trajectories, 0);

    input.validity[7] = 1;
    fixture.validity.write(input.validity);
    fixture.settings.write(Uint32Array.of(0), 7);
    const malformed = await fixture.run();
    expect(malformed.complete).toBe(0);
    expect(malformed.invalidCount).toBe(input.rolloutCount);
    expect(malformed.trajectories.every(Number.isNaN)).toBe(true);

    fixture.settings.write(
      getGPUMPPIControllerParameterValues({...input.settings, timeStep: 1.0625})
    );
    const beyondSweepBudget = await fixture.run();
    expect(beyondSweepBudget.complete).toBe(0);
    expect(beyondSweepBudget.invalidCount).toBe(input.rolloutCount);
    expect(beyondSweepBudget.trajectories.slice(0, 4)).toEqual([0.5, 1.5, NaN, NaN]);

    fixture.settings.write(getGPUMPPIControllerParameterValues(input.settings));
    expect(await fixture.run()).toEqual(first);
  } finally {
    fixture.destroy();
  }
});

it('lowers the named-value operation with no trajectory or validity view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  const operation = new GPUMPPIControllerOperation({
    grid: input.grid,
    fieldMode: 'cost',
    field: {id: 'field', format: 'float32', storage: {kind: 'buffer', values: 'field'}},
    controls: 'nominal',
    parameters: 'settings',
    stepCount: 1,
    rolloutCount: input.rolloutCount,
    output: {
      controls: 'updated',
      weights: 'weights',
      effectiveSupport: 'support',
      status: {complete: 'complete', invalidCount: 'invalid', approximation: 'approximation'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      field: {format: 'float32', values: input.values},
      nominal: {format: 'float32x2', values: input.controls},
      settings: {format: 'uint32', values: getGPUMPPIControllerParameterValues(input.settings)}
    },
    operations: [operation],
    outputs: ['updated', 'weights', 'support', 'complete', 'invalid', 'approximation']
  });
  expect(Array.from(result['updated'])).toEqual([4, 0]);
  expect(Array.from(result['weights'])).toEqual([0.25, 0.25, 0.25, 0.25]);
  expect(Array.from(result['support'])).toEqual([4]);
  expect(Array.from(result['complete'])).toEqual([1]);
  expect(Array.from(result['invalid'])).toEqual([0]);
  expect(Array.from(result['approximation'])).toEqual([1]);
});

it('rejects a face touching a blocked cell even when the packed inverse rounds below the face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  input.grid = {width: 2, height: 1, affine: [41, 0, 0, 0, 1, 0], pixelInterpretation: 'area'};
  input.values = Float32Array.of(0, 0);
  input.validity = Uint32Array.of(1, 0);
  input.controls = Float32Array.of(0, 0);
  input.rolloutCount = 1;
  input.settings = {...input.settings, initialPosition: [41, 0.5], goalWeight: 0};
  const fixture = buildGraph(device, input);
  try {
    expect(Math.fround(41 * Math.fround(1 / 41))).toBeLessThan(1);
    expect(computeMPPIReference(input).invalidCount).toBe(1);
    const blocked = await fixture.run();
    expect(blocked.complete).toBe(0);
    expect(blocked.invalidCount).toBe(1);
    expect(blocked.weights).toEqual([0]);
    expect(blocked.trajectories).toEqual([NaN, NaN, NaN, NaN]);

    // The same position is admissible if both cells touched by the start are free.
    fixture.validity.write(Uint32Array.of(1, 1));
    const free = await fixture.run();
    expect(free.complete).toBe(1);
    expect(free.weights).toEqual([1]);
    expect(free.trajectories).toEqual([41, 0.5, 41, 0.5]);
  } finally {
    fixture.destroy();
  }
});

it('retains four sub-ULP advances in the cell-local sweep', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  const width = 32769;
  input.grid = {width, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'};
  input.values = new Float32Array(width);
  input.validity = new Uint32Array(width).fill(1);
  input.validity[32768] = 0;
  input.controls = Float32Array.of(1 / 32, 0, 1 / 32, 0, 1 / 32, 0, 1 / 32, 0);
  input.rolloutCount = 1;
  input.settings = {
    ...input.settings,
    initialPosition: [32768 - 1 / 512, 0.5],
    timeStep: 1 / 64,
    goalWeight: 0
  };
  const fixture = buildGraph(device, input);
  try {
    const expected = computeMPPIReference(input);
    const result = await fixture.run();
    expect(expected.invalidCount).toBe(1);
    expect(result.complete).toBe(0);
    expect(result.invalidCount).toBe(1);
    expect(result.weights).toEqual([0]);
    // Only the fourth arrival touches the blocked face. Published world positions are float32.
    expect(result.trajectories.slice(0, 8).every(Number.isFinite)).toBe(true);
    expect(result.trajectories.slice(8)).toEqual([NaN, NaN]);
    expectClose(result.trajectories, expected.trajectories, 1 / 512);
  } finally {
    fixture.destroy();
  }
});

it('checks a diagonal corner touch and a passable-looking positive no-data value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  input.mode = 'distance';
  input.controls = Float32Array.of(1, 1);
  input.values[1] = 0.1;
  input.calibration = {noDataValue: 0.1, scale: 1, offset: 1};
  input.settings = {
    ...input.settings,
    initialPosition: [0.5, 0.5],
    timeStep: 1,
    minimumClearance: 0.25
  };
  const fixture = buildGraph(device, input);
  try {
    const expected = computeMPPIReference(input);
    const result = await fixture.run();
    // Only the corner at (1, 1) touches cell (1, 0); its calibrated clearance exceeds 0.25.
    expect(expected.invalidCount).toBe(input.rolloutCount);
    expect(result.complete).toBe(0);
    expect(result.invalidCount).toBe(input.rolloutCount);
    expectClose(result.weights, expected.weights, 0);
    expectClose(result.trajectories, expected.trajectories, 0);

    input.values[1] = 2;
    fixture.field.write(input.values);
    const free = await fixture.run();
    expect(free.complete).toBe(1);
    expect(free.weights).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(free.trajectories.slice(0, 4)).toEqual([0.5, 0.5, 1.5, 1.5]);
  } finally {
    fixture.destroy();
  }
});

function createSeededCostCase(): MPPIReferenceInput {
  const input = createMPPISweepCase();
  input.grid = {width: 8, height: 8, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'};
  input.values = new Float32Array(64);
  input.validity = new Uint32Array(64).fill(1);
  input.controls = Float32Array.of(1, 0);
  input.rolloutCount = 257;
  input.settings = {
    ...input.settings,
    initialPosition: [3.375, 3.4375],
    timeStep: 1,
    maximumVelocity: 2.5,
    noiseStandardDeviation: 1,
    goalWeight: 0,
    temperature: 2 ** -20
  };
  return input;
}

it('preserves likelihood weights across a common raster offset and responds to unequal costs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createSeededCostCase();
  const fixture = buildGraph(device, input);
  try {
    const zero = await fixture.run();
    expect(zero.complete).toBe(1);
    expect(zero.invalidCount).toBe(0);
    expect(Math.max(...zero.weights) - Math.min(...zero.weights)).toBeGreaterThan(0.001);
    expectClose(zero.weights, computeMPPIReference(input).weights, 2e-5);

    input.values.fill(192);
    fixture.field.write(input.values);
    const constant = await fixture.run();
    expect(constant.weights).toEqual(zero.weights);
    expect(constant.effectiveSupport).toBe(zero.effectiveSupport);
    expectClose(constant.weights, computeMPPIReference(input).weights, 2e-5);

    // Binary-valued endpoint costs on both sides of the start cell. Keep weights representable.
    input.settings = {...input.settings, temperature: 2};
    fixture.settings.write(getGPUMPPIControllerParameterValues(input.settings));
    for (let index = 0; index < input.values.length; index++) {
      input.values[index] = index % input.grid.width >= 4 ? 6 : 0;
    }
    fixture.field.write(input.values);
    const varied = await fixture.run();
    const variedReference = computeMPPIReference(input);
    expect(varied.complete).toBe(1);
    expect(varied.invalidCount).toBe(0);
    expectClose(varied.weights, variedReference.weights, 2e-5);
    expectClose(varied.controls, variedReference.controls, 3e-5);
    expect(
      Math.max(...varied.weights.map((weight, index) => Math.abs(weight - zero.weights[index])))
    ).toBeGreaterThan(0.001);
  } finally {
    fixture.destroy();
  }
});

it('averages raw saturated proposals and clamps the resulting command', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createSeededCostCase();
  input.controls.fill(0);
  input.settings = {
    ...input.settings,
    initialPosition: [1.5, 3.5],
    maximumVelocity: 1,
    noiseStandardDeviation: 4
  };
  // The blocked left column admits only x proposals greater than -0.5.
  for (let row = 0; row < input.grid.height; row++) input.validity[row * input.grid.width] = 0;
  const fixture = buildGraph(device, input);
  try {
    const expected = computeMPPIReference(input);
    const result = await fixture.run();
    expect(result.complete).toBe(1);
    expect(result.invalidCount).toBe(expected.invalidCount);
    expect(expected.controls[0]).toBe(1);
    expectClose(result.controls, expected.controls, 3e-5);
    const meanApplied = result.weights.reduce(
      (mean, weight, rollout) =>
        weight > 0 ? mean + weight * (result.trajectories[4 * rollout + 2] - 1.5) : mean,
      0
    );
    expect(meanApplied).toBeLessThan(0.999);
  } finally {
    fixture.destroy();
  }
});

it('rejects a rollout whose unscaled weighted cost exceeds finite float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = createMPPISweepCase();
  input.controls.fill(0);
  input.rolloutCount = 1;
  input.values.fill(1);
  input.settings = {
    ...input.settings,
    timeStep: 1,
    fieldWeight: 2 ** 100,
    temperature: 2 ** 100,
    goalWeight: 0
  };
  const fixture = buildGraph(device, input);
  try {
    const finite = await fixture.run();
    expect(finite.complete).toBe(1);
    expect(finite.weights).toEqual([1]);

    // The quotient would be 2^30, but the unscaled product is 2^130.
    input.values.fill(2 ** 30);
    fixture.field.write(input.values);
    const rejected = await fixture.run();
    expect(computeMPPIReference(input).invalidCount).toBe(1);
    expect(rejected.complete).toBe(0);
    expect(rejected.invalidCount).toBe(1);
    expect(rejected.effectiveSupport).toBe(0);
    expect(rejected.weights).toEqual([0]);
    expect(rejected.controls).toEqual([NaN, NaN]);
  } finally {
    fixture.destroy();
  }
});
