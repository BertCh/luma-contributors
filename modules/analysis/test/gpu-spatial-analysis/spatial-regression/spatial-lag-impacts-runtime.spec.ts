// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {CPUSpatialLagImpactsOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation';
import {GPUSpatialLagImpacts} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts';
import {GPUSpatialLagImpactsOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts-operation';
import {getSpatialLagImpactsExtremeWGSL} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-lag-impacts-arithmetic-wgsl';
import {getGPUSpatialLagImpactsParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-lag-impacts-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {runWGSLModuleKernel} from '../../utils/wgsl-module-harness';
import {expectRegressionRowsClose} from './regression-operation-test-utils';
import {
  EXTREME_LAG_IMPACT_CASES,
  LAG_IMPACT_FULL_OVERFLOW_CASES,
  createLagImpactRingInputs,
  getLagImpactRingExpected
} from './spatial-lag-impacts-inverse-reference';

const OPERATIONS = [GPUSpatialLagImpactsOperation, CPUSpatialLagImpactsOperation] as const;

async function runLagImpactOperation(
  device: Device,
  Operation: (typeof OPERATIONS)[number],
  {input, options}: ReturnType<typeof createLagImpactRingInputs>,
  bounds: {parameters?: Float32Array; rhoBound?: number} = {}
): Promise<Float32Array> {
  const output = await runOperationGraph(device, {
    inputs: {
      coefficients: {format: 'float32', values: input.coefficients},
      traces: {format: 'float32', values: input.powerTraces},
      sums: {format: 'float32', values: input.powerSums},
      norm: {format: 'float32', values: input.infinityNorm},
      status: {format: 'uint32', values: input.status},
      ...(bounds.parameters
        ? {parameters: {format: 'float32' as const, values: bounds.parameters}}
        : {})
    },
    operations: [
      new Operation({
        ...options,
        coefficients: 'coefficients',
        traces: {powerTraces: 'traces', powerSums: 'sums', infinityNorm: 'norm'},
        status: 'status',
        parameters: bounds.parameters ? 'parameters' : undefined,
        rhoBound: bounds.rhoBound,
        output: {impacts: 'impacts'}
      })
    ],
    outputs: ['impacts']
  });
  return Float32Array.from(output['impacts']);
}

it.each(
  EXTREME_LAG_IMPACT_CASES
)('matches the finite-series reference in both forms for $name', async ({
  rho,
  coefficient,
  maximumPower,
  inversePower,
  rhoBound,
  rowCount = 4,
  infinityNorm = 1
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createLagImpactRingInputs(rowCount, maximumPower, rho, coefficient, infinityNorm);
  const scaledRho = fixture.input.coefficients[6] * fixture.input.infinityNorm[0];
  const expected = getLagImpactRingExpected(
    rowCount,
    maximumPower,
    scaledRho,
    coefficient,
    inversePower
  );
  for (const Operation of OPERATIONS) {
    const actual = await runLagImpactOperation(device, Operation, fixture, {
      parameters: getGPUSpatialLagImpactsParameterValues({rhoBound})
    });
    expectRegressionRowsClose(actual, expected, 3e-6);
  }
});

it('passes a nondefault bound and reads only the first fit status word in both adapters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createLagImpactRingInputs(4, 1, 0.25, 1, 2);
  for (const Operation of OPERATIONS) {
    const admitted = await runLagImpactOperation(device, Operation, fixture);
    expect(admitted).toEqual(Float32Array.of(1, 0.5, 1.5, -1, -0.5, -1.5));
    const rejected = await runLagImpactOperation(device, Operation, fixture, {
      parameters: getGPUSpatialLagImpactsParameterValues({rhoBound: 0.4})
    });
    expect(rejected.every(Number.isNaN)).toBe(true);
    const status = Uint32Array.of(0, 1);
    const fit = {
      ...fixture,
      input: {...fixture.input, status}
    };
    expect(await runLagImpactOperation(device, Operation, fit)).toEqual(admitted);
    status[1] = 42;
    expect(await runLagImpactOperation(device, Operation, fit)).toEqual(admitted);
    status[0] = 1;
    expect((await runLagImpactOperation(device, Operation, fit)).every(Number.isNaN)).toBe(true);
  }
});

it('uses exact admission at the float32 boundary for scalar and packed bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createLagImpactRingInputs(4, 1, 1 - 2 ** -23, 1, 1 + 2 ** -23);
  const expected = Float32Array.of(1, 1, 2, -1, -1, -2);
  for (const Operation of OPERATIONS) {
    expect(await runLagImpactOperation(device, Operation, fixture, {rhoBound: 1})).toEqual(
      expected
    );
    expect(
      await runLagImpactOperation(device, Operation, fixture, {
        parameters: getGPUSpatialLagImpactsParameterValues({rhoBound: 1})
      })
    ).toEqual(expected);
    fixture.input.coefficients[6] = 1;
    fixture.input.infinityNorm[0] = 1;
    expect(
      (
        await runLagImpactOperation(device, Operation, fixture, {
          rhoBound: 1
        })
      ).every(Number.isNaN)
    ).toBe(true);
    expect(
      (
        await runLagImpactOperation(device, Operation, fixture, {
          parameters: getGPUSpatialLagImpactsParameterValues({rhoBound: 1})
        })
      ).every(Number.isNaN)
    ).toBe(true);
    fixture.input.coefficients[6] = 1 - 2 ** -23;
    fixture.input.infinityNorm[0] = 1 + 2 ** -23;
  }
});

it('preserves the extreme coefficient at zero dependence with nine rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const coefficient = 3.4028234663852886e38;
  const fixture = createLagImpactRingInputs(9, 1, 0, coefficient);
  for (const Operation of OPERATIONS) {
    const impacts = await runLagImpactOperation(device, Operation, fixture);
    const words = new Uint32Array(impacts.buffer);
    expect([words[0], words[2], words[3], words[5]]).toEqual([
      0x7f7fffff, 0x7f7fffff, 0xff7fffff, 0xff7fffff
    ]);
    expectRegressionRowsClose([impacts[1], impacts[4]], [0, 0], 0);
  }
});

it.each(LAG_IMPACT_FULL_OVERFLOW_CASES)('publishes indirect impacts when $name', async ({
  fixture,
  rhoBound,
  expected,
  relativeTolerance
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bounds = {parameters: getGPUSpatialLagImpactsParameterValues({rhoBound})};
  const cpu = await runLagImpactOperation(device, CPUSpatialLagImpactsOperation, fixture, bounds);
  expectRegressionRowsClose(cpu, expected, 0);
  const gpu = await runLagImpactOperation(device, GPUSpatialLagImpactsOperation, fixture, bounds);
  expectRegressionRowsClose(gpu, cpu, relativeTolerance);
});

it('subtracts unequal carried exponents in both operand orders', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const words = await runWGSLModuleKernel(device, {
    id: 'lag-impact-aligned-subtraction',
    inputs: {powerTraces: Float32Array.of(0.5), powerSums: Float32Array.of(0.75)},
    invocationCount: 1,
    outputLength: 2,
    declarations: `${IS_FINITE_VALUE_WGSL}
const ROWS: f32 = 4.0;
${getSpatialLagImpactsExtremeWGSL(1)}`,
    body: `let totalParts = ImpactFloatParts(powerTraces[powerTracesOffset], 130);
  let directParts = ImpactFloatParts(powerSums[powerSumsOffset], 129);
  let roundingMask = bitcast<u32>(totalParts.fraction) & 0x80000000u;
  output[outputOffset] = bitcast<u32>(subtractWideImpacts(totalParts, directParts, roundingMask));
  output[outputOffset + 1u] = bitcast<u32>(subtractWideImpacts(directParts, totalParts, roundingMask));`
  });
  // (0.5 - 0.75 / 2) * 2^130 = 2^127.
  expect(words).toEqual(Uint32Array.of(0x7f000000, 0xff000000));
});

it('pins the exact CPU subnormal word and the documented GPU publication limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createLagImpactRingInputs(4, 1, 2 ** -30, 2 ** -100);
  const cpu = new Uint32Array(
    (await runLagImpactOperation(device, CPUSpatialLagImpactsOperation, fixture)).buffer
  );
  expect(cpu).toEqual(
    Uint32Array.of(0x0d800000, 0x00080000, 0x0d800000, 0x8d800000, 0x80080000, 0x8d800000)
  );
  const gpu = new Uint32Array(
    (await runLagImpactOperation(device, GPUSpatialLagImpactsOperation, fixture)).buffer
  );
  for (const index of [0, 2, 3, 5]) expect(gpu[index]).toBe(cpu[index]);
  for (const index of [1, 4]) expect([cpu[index], 0, 0x80000000]).toContain(gpu[index]);
});

it.each([
  {
    name: 'ordinary positive and negative dependence',
    rowCount: 3,
    maximumPower: 4,
    rho: 0.155,
    coefficient: 1.234567,
    infinityNorm: 2,
    indirectWord: undefined
  },
  {
    name: 'an ordinary subtraction already within tolerance',
    rowCount: 4,
    maximumPower: 1,
    rho: 2 ** -6 + 2 ** -25,
    coefficient: 1,
    infinityNorm: 1,
    indirectWord: 0x3c800000
  }
])('preserves legacy words on replay for $name', async ({
  rowCount,
  maximumPower,
  rho,
  coefficient,
  infinityNorm,
  indirectWord
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'lag-runtime-replay'});
  const {input, options} = createLagImpactRingInputs(
    rowCount,
    maximumPower,
    rho,
    coefficient,
    infinityNorm
  );
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const coefficientBuffer = track(createInputBuffer(device, input.coefficients));
    const statusBuffer = track(createInputBuffer(device, input.status));
    const outputBuffer = track(createOutputBuffer(device, 7));
    const legacyBuffer = track(createOutputBuffer(device, 6));
    const coefficients = importGraphBuffer(graph, 'coefficients', coefficientBuffer, 'float32', 7);
    const status = importGraphBuffer(graph, 'status', statusBuffer, 'uint32', 1);
    const impacts = importGraphBuffer(graph, 'impacts', outputBuffer, 'float32', 7);
    const legacy = importGraphBuffer(graph, 'legacy', legacyBuffer, 'float32', 6);
    const floatInput = (name: string, values: Float32Array) =>
      importGraphBuffer(
        graph,
        name,
        track(createInputBuffer(device, values)),
        'float32',
        values.length
      );
    const traces = {
      powerTraces: floatInput('traces', input.powerTraces),
      powerSums: floatInput('sums', input.powerSums),
      infinityNorm: floatInput('norm', input.infinityNorm)
    };
    parameterBuffer = new GPUParameterBuffer(device, {
      id: 'rho-bound',
      format: 'float32',
      length: 1,
      values: getGPUSpatialLagImpactsParameterValues()
    });
    const parameters = parameterBuffer.importToGraph(graph);
    graph.add(
      new GPUSpatialLagImpacts({
        ...options,
        coefficients,
        traces,
        status,
        parameters,
        output: {impacts}
      })
    );

    // Freeze the pre-change ordinary arithmetic and compare raw words on the same adapter.
    // These fixtures retained ordinary subtraction in the old shader.
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'legacy-ordinary',
        operation: 'spatial lag impacts bit reference',
        variant: 'ordinary',
        invocationCount: options.predictorCount,
        bindings: [
          {name: 'coefficients', view: coefficients, type: 'f32', access: 'read'},
          {name: 'powerTraces', view: traces.powerTraces, type: 'f32', access: 'read'},
          {name: 'powerSums', view: traces.powerSums, type: 'f32', access: 'read'},
          {name: 'infinityNorm', view: traces.infinityNorm, type: 'f32', access: 'read'},
          {name: 'impacts', view: legacy, type: 'f32', access: 'read_write'}
        ],
        declarations: `
fn getLegacyTrace(scaledRho: f32) -> f32 {
  var accumulator = 0.0;
  for (var step = 0u; step < ${maximumPower}u; step++) {
    let power = ${maximumPower}u - step;
    accumulator = accumulator * scaledRho + powerTraces[powerTracesOffset + power - 1u];
  }
  return scaledRho * accumulator + f32(${rowCount}u);
}
fn getLegacyTotal(scaledRho: f32) -> f32 {
  var accumulator = 0.0;
  for (var step = 0u; step < ${maximumPower}u; step++) {
    let power = ${maximumPower}u - step;
    accumulator = accumulator * scaledRho + powerSums[powerSumsOffset + power - 1u];
  }
  return scaledRho * accumulator + f32(${rowCount}u);
}
`,
        body: `
let rho = coefficients[coefficientsOffset + 6u];
let coefficient = coefficients[coefficientsOffset + (1u + index) * 2u];
let scaledRho = rho * infinityNorm[infinityNormOffset];
let direct = coefficient * getLegacyTrace(scaledRho) / ${rowCount}.0;
let total = coefficient * getLegacyTotal(scaledRho) / ${rowCount}.0;
impacts[impactsOffset + index * 3u] = direct;
impacts[impactsOffset + index * 3u + 1u] = total - direct;
impacts[impactsOffset + index * 3u + 2u] = total;`
      })
    );
    compiled = graph.compile();
    const compiledGraph = compiled;
    const readValid = async () => {
      submitGraph(device, compiledGraph, undefined);
      const words = await readUint32(outputBuffer);
      expect(words.slice(0, 6)).toEqual(await readUint32(legacyBuffer));
      expect(words[6]).toBe(0x42c60000);
      return words;
    };
    const expectInvalid = async () => {
      submitGraph(device, compiledGraph, undefined);
      const values = await readFloat32(outputBuffer);
      expect(values.slice(0, 6).every(Number.isNaN)).toBe(true);
      expect(values[6]).toBe(99);
    };
    outputBuffer.write(Float32Array.of(99), 6 * 4);
    const initial = await readValid();
    if (indirectWord !== undefined) expect(initial[1]).toBe(indirectWord);
    parameterBuffer.write(
      getGPUSpatialLagImpactsParameterValues({rhoBound: input.coefficients[6] * infinityNorm})
    );
    await expectInvalid();
    parameterBuffer.write(getGPUSpatialLagImpactsParameterValues({rhoBound: 0.75}));
    expect(await readValid()).toEqual(initial);
    parameterBuffer.write(Float32Array.of(NaN));
    await expectInvalid();
    parameterBuffer.write(getGPUSpatialLagImpactsParameterValues({rhoBound: 0.75}));
    expect(await readValid()).toEqual(initial);
    statusBuffer.write(Uint32Array.of(1));
    await expectInvalid();
    statusBuffer.write(Uint32Array.of(0));
    coefficientBuffer.write(Float32Array.of(-0.235), 6 * 4);
    expect(await readValid()).not.toEqual(initial);
    coefficientBuffer.write(input.coefficients.subarray(6), 6 * 4);
    const restored = await readValid();
    expect(restored).toEqual(initial);
    if (indirectWord !== undefined) expect(restored[1]).toBe(indirectWord);

    // The smallest encodable bound still distinguishes zero dependence from a
    // positive product on implementations allowed to flush subnormal arithmetic.
    parameterBuffer.write(getGPUSpatialLagImpactsParameterValues({rhoBound: 2 ** -149}));
    coefficientBuffer.write(Float32Array.of(0), 6 * 4);
    await readValid();
    coefficientBuffer.write(Float32Array.of(2 ** -149), 6 * 4);
    await expectInvalid();
  } finally {
    compiled?.destroy();
    parameterBuffer?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
