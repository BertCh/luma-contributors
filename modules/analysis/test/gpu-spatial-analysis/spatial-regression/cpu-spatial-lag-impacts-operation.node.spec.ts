// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import {
  computeSpatialLagImpactsOnCPU,
  CPUSpatialLagImpactsOperation,
  type CPUSpatialLagImpactsResult
} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation';
import {GPUSpatialLagImpacts} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts';
import {
  GPUSpatialLagImpactsOperation,
  type SpatialLagImpactsOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts-operation';
import {
  getSpatialLagImpactsFromTraces,
  getSpatialMultiplierTotalFromPowerSums,
  getSpatialMultiplierTraceFromTraces
} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-weights-traces-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  constructRegressionOperationContributor,
  expectRegressionRowsClose
} from './regression-operation-test-utils';

const OPTIONS = {
  coefficientStride: 2,
  rhoIndex: 3,
  predictorCount: 2,
  rowCount: 2,
  maximumPower: 8
};

it('TYP-16 exposes the named lag impacts result type', () => {
  expectTypeOf<
    ReturnType<typeof computeSpatialLagImpactsOnCPU>
  >().toEqualTypeOf<CPUSpatialLagImpactsResult>();
});
const INPUT = {
  coefficients: Float32Array.of(99, 99, 2, 99, -3, 99, 0.25),
  // W = [[0, 2], [2, 0]], norm 2; W/norm swaps the rows.
  powerTraces: Float32Array.of(0, 2, 0, 2, 0, 2, 0, 2, 999),
  powerSums: Float32Array.of(2, 2, 2, 2, 2, 2, 2, 2, 999),
  infinityNorm: Float32Array.of(2)
};
const PROPS: SpatialLagImpactsOperationProps = {
  ...OPTIONS,
  id: 'impacts-test',
  coefficients: 'coefficients',
  traces: {powerTraces: 'traces', powerSums: 'sums', infinityNorm: 'norm'},
  output: {impacts: 'impacts'}
};

it('rejects an empty impacts destination before constructing descriptors (FRM-01)', () => {
  expect(() => new CPUSpatialLagImpactsOperation({...PROPS, output: {impacts: ''}})).toThrow(
    /impacts-test.*non-empty/
  );
});

it('FRM-01 rejects empty required and optional input names in both forms', () => {
  for (const Operation of [CPUSpatialLagImpactsOperation, GPUSpatialLagImpactsOperation]) {
    expect(() => new Operation({...PROPS, coefficients: ''})).toThrow(/impacts-test.*non-empty/);
    expect(() => new Operation({...PROPS, traces: {...PROPS.traces, powerTraces: ''}})).toThrow(
      /impacts-test.*non-empty/
    );
  }
  for (const Operation of [CPUSpatialLagImpactsOperation, GPUSpatialLagImpactsOperation]) {
    expect(() => new Operation({...PROPS, status: ''})).toThrow(/impacts-test.*status.*non-empty/);
    expect(new Operation(PROPS).inputs).not.toHaveProperty('status');
    expect(new Operation({...PROPS, status: 'fitStatus'}).inputs['status']).toBe('fitStatus');
  }
});

it('matches finite geometric-series closed forms for a scaled two-node weights matrix', () => {
  // The swap has even trace 2 and odd trace 0. No Horner recurrence in this oracle.
  const directMultiplier = (1 - 0.5 ** 10) / (1 - 0.5 ** 2);
  const totalMultiplier = (1 - 0.5 ** 9) / (1 - 0.5);
  const expected = [2, -3].flatMap(beta => [
    beta * directMultiplier,
    beta * (totalMultiplier - directMultiplier),
    beta * totalMultiplier
  ]);
  expectRegressionRowsClose(computeSpatialLagImpactsOnCPU(INPUT, OPTIONS).impacts, expected, 1e-7);
});

it('handles zero rho, negative rho, strict bounds and failed fits', () => {
  const coefficients = INPUT.coefficients.slice();
  coefficients[6] = 0;
  expect(
    Array.from(computeSpatialLagImpactsOnCPU({...INPUT, coefficients}, OPTIONS).impacts)
  ).toEqual([2, 0, 2, -3, 0, -3]);
  coefficients[6] = -0.25;
  const totalMultiplier = (1 - (-0.5) ** 9) / 1.5;
  const result = computeSpatialLagImpactsOnCPU({...INPUT, coefficients}, OPTIONS);
  expectRegressionRowsClose(result.impacts.subarray(2, 3), [2 * totalMultiplier], 1e-7);
  coefficients[6] = 0.5;
  expect(
    computeSpatialLagImpactsOnCPU({...INPUT, coefficients}, OPTIONS).impacts.every(Number.isNaN)
  ).toBe(true);
  expect(
    computeSpatialLagImpactsOnCPU({...INPUT, status: Uint32Array.of(2)}, OPTIONS).impacts.every(
      Number.isNaN
    )
  ).toBe(true);
  // The CPU accepts more than 256 terms; at rho=0 the closed form is beta.
  coefficients[6] = 0;
  expect(
    computeSpatialLagImpactsOnCPU(
      {
        ...INPUT,
        coefficients,
        powerTraces: new Float32Array(257),
        powerSums: new Float32Array(257)
      },
      {...OPTIONS, maximumPower: 257}
    ).impacts[0]
  ).toBe(2);
});

const RING_OPTIONS = {
  coefficientStride: 1,
  firstPredictorIndex: 0,
  rhoIndex: 1,
  predictorCount: 1,
  rowCount: 4,
  maximumPower: 4
};

function runRingImpacts(
  beta: number,
  rho: number,
  overrides: Partial<typeof RING_OPTIONS> & {infinityNorm?: number} = {}
) {
  const {infinityNorm = 1, ...options} = {...RING_OPTIONS, ...overrides};
  const {rowCount} = options;
  const input = {
    coefficients: Float32Array.of(beta, rho),
    powerTraces: Float32Array.from({length: options.maximumPower}, (_, power) =>
      (power + 1) % rowCount === 0 ? rowCount : 0
    ),
    powerSums: new Float32Array(options.maximumPower).fill(rowCount),
    infinityNorm: Float32Array.of(infinityNorm)
  };
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const inputView = (name: string, values: Float32Array) => {
      const view = createTransientView(graph, name, 'float32', values.length);
      memory.write(view, values);
      return view;
    };
    const impacts = createTransientView(graph, 'impacts', 'float32', 3);
    const contributor = new GPUSpatialLagImpacts({
      ...options,
      coefficients: inputView('coefficients', input.coefficients),
      traces: {
        powerTraces: inputView('traces', input.powerTraces),
        powerSums: inputView('sums', input.powerSums),
        infinityNorm: inputView('norm', input.infinityNorm)
      },
      output: {impacts}
    });
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    const betaWord = input.coefficients[0];
    const rhoWord = input.coefficients[1];
    // bed78b077 computed the two float64 impacts independently, then subtracted.
    const direct =
      (betaWord *
        getSpatialMultiplierTraceFromTraces(rhoWord, input.powerTraces, rowCount, infinityNorm)) /
      rowCount;
    const total =
      (betaWord *
        getSpatialMultiplierTotalFromPowerSums(rhoWord, input.powerSums, rowCount, infinityNorm)) /
      rowCount;
    return {
      gpu: memory.readFloat32(impacts),
      gpuWords: memory.readUint32(impacts),
      cpu: computeSpatialLagImpactsOnCPU(input, options).impacts,
      baseCPU: Float32Array.of(direct, total - direct, total)
    };
  } finally {
    device.destroy();
  }
}

it('keeps beta as the direct and total impacts at zero dependence even when beta * n overflows', () => {
  const beta = 2 ** 126;
  const {gpu, cpu} = runRingImpacts(beta, 0);
  expect(Array.from(cpu)).toEqual([beta, 0, beta]);
  expect(Array.from(gpu)).toEqual([beta, 0, beta]);
});

it('retains legacy float32 multiply then divide at ordinary zero dependence', () => {
  const beta = 1.5 + 2 ** -22;
  const {gpuWords, cpu} = runRingImpacts(beta, 0, {rowCount: 3, maximumPower: 1});
  // The product is halfway between two binary32 words. Ties-to-even rounds
  // it to 4.5 + 2^-20, and the division rounds to 1.5 + 3 * 2^-23.
  expect(Array.from(gpuWords)).toEqual([0x3fc00003, 0, 0x3fc00003]);
  expect(Array.from(cpu)).toEqual([beta, 0, beta]);
});

it('keeps finite impacts when only the total intermediate product overflows', () => {
  const beta = 1.125 * 2 ** 125;
  const {gpu, cpu} = runRingImpacts(beta, 0.5);
  const expected = [1.0625 * beta, 0.875 * beta, 1.9375 * beta];
  expect(Array.from(cpu)).toEqual(expected);
  expect(Array.from(gpu)).toEqual(expected);
});

it('keeps the indirect impact finite when only the final total overflows', () => {
  const beta = 1.5 * 2 ** 127;
  const {gpu, cpu} = runRingImpacts(beta, 0.5);
  expect(Array.from(cpu)).toEqual([1.0625 * beta, 0.875 * beta, Infinity]);
  expect(gpu).toEqual(cpu);
});

it('recovers the same small indirect impact from the public trace helper', () => {
  const rho = 2 ** -60;
  const {gpu, cpu} = runRingImpacts(1, rho);
  const result = getSpatialLagImpactsFromTraces(rho, 1, [0, 0, 0, 4], [4, 4, 4, 4], 4);
  expect([result.direct, result.indirect, result.total]).toEqual(Array.from(cpu));
  expect(gpu).toEqual(cpu);
});

it.each([26, 60])('preserves the indirect effect at rho = 2^-%i on a directed ring', exponent => {
  const rho = 2 ** -exponent;
  const {gpu, cpu} = runRingImpacts(1, rho);
  expect.soft(Array.from(gpu)).toEqual([1, rho, 1]);
  expect(Array.from(cpu)).toEqual([1, rho, 1]);
});

it.each([
  {beta: 1, rho: Math.fround(2e-7), infinityNorm: 1},
  {beta: 1, rho: Math.fround(1e-15), infinityNorm: 1},
  {beta: 2 ** 100, rho: 2 ** -100, infinityNorm: 2 ** -60}
])('recovers the one-power indirect effect for beta=$beta, rho=$rho, norm=$infinityNorm', ({
  beta,
  rho,
  infinityNorm
}) => {
  // The first power on the directed ring has zero trace and mean row sum one after scaling.
  const expected = Math.fround(beta * rho * infinityNorm);
  const {gpu, cpu} = runRingImpacts(beta, rho, {maximumPower: 1, infinityNorm});
  expectRegressionRowsClose(gpu.subarray(1, 2), [expected], 3e-6);
  expectRegressionRowsClose(cpu.subarray(1, 2), [expected], 3e-6);
});

it('preserves the original float32 words for ordinary positive and negative dependence', () => {
  // Captured from the original shader. Three rows make division sensitive to evaluation order.
  const positive = runRingImpacts(1.234567, 0.31, {rowCount: 3});
  expect(Array.from(positive.gpuWords)).toEqual([1067629432, 1057178670, 1071930767]);
  const negative = runRingImpacts(-2.354531, -0.47, {rowCount: 3});
  expect(Array.from(negative.gpuWords)).toEqual([3221687167, 1056012340, 3218192625]);
  for (const {cpu, baseCPU} of [positive, negative]) {
    expect(new Uint32Array(cpu.buffer)).toEqual(new Uint32Array(baseCPU.buffer));
  }
});

it.each([
  {
    rowCount: 5,
    rho: Math.fround(-0.9893),
    gpuIndirect: 0xbc2d6ec0,
    cpuIndirect: 0xbc2d6ecc,
    total: 0x3f7d4a45
  },
  {
    rowCount: 3,
    rho: -1 + 2 ** -24,
    gpuIndirect: 0xb3800000,
    cpuIndirect: 0xb37fffff,
    total: 0x3f7fffff
  }
])('keeps the base impact words on the $rowCount-row ring with two powers', ({
  rowCount,
  rho,
  gpuIndirect,
  cpuIndirect,
  total
}) => {
  const {gpuWords, cpu, baseCPU} = runRingImpacts(1, rho, {rowCount, maximumPower: 2});
  expect(Array.from(gpuWords)).toEqual([0x3f800000, gpuIndirect, total]);
  const cpuWords = new Uint32Array(cpu.buffer);
  expect(Array.from(cpuWords)).toEqual([0x3f800000, cpuIndirect, total]);
  expect(cpuWords).toEqual(new Uint32Array(baseCPU.buffer));
});

it('rejects inconsistent arrays by argument name', () => {
  for (const name of ['coefficients', 'powerTraces', 'powerSums', 'infinityNorm'] as const) {
    expect(() =>
      computeSpatialLagImpactsOnCPU({...INPUT, [name]: new Float32Array()}, OPTIONS)
    ).toThrow(new RegExp(name));
  }
  expect(() =>
    computeSpatialLagImpactsOnCPU({...INPUT, status: new Uint32Array()}, OPTIONS)
  ).toThrow(/status/);
});

it('checks CPU construction, GPU contributor construction and equal graph contracts', () => {
  const shapes = {
    coefficients: {format: 'float32' as const, length: 7},
    powerTraces: {format: 'float32' as const, length: 8},
    powerSums: {format: 'float32' as const, length: 8},
    infinityNorm: {format: 'float32' as const, length: 1}
  };
  for (const changes of [
    {coefficientStride: 0},
    {rhoIndex: 1},
    {maximumPower: 0},
    {rowCount: 0},
    {firstPredictorIndex: -1},
    {rhoBound: 0}
  ]) {
    expect(() => new CPUSpatialLagImpactsOperation({...PROPS, ...changes})).toThrow(/impacts-test/);
    expect(() =>
      constructRegressionOperationContributor(
        new GPUSpatialLagImpactsOperation({...PROPS, ...changes}),
        shapes
      )
    ).toThrow(/impacts-test/);
  }
  for (const Operation of [CPUSpatialLagImpactsOperation, GPUSpatialLagImpactsOperation]) {
    expect(() => new Operation({...PROPS, predictorCount: 0})).toThrow(/impacts-test/);
    expect(() => new Operation({...PROPS, output: {impacts: 'coefficients'}})).toThrow(
      /impacts-test/
    );
  }
  expect(new CPUSpatialLagImpactsOperation(PROPS).contract.outputs).toEqual(
    new GPUSpatialLagImpactsOperation(PROPS).contract.outputs
  );
  expect(() =>
    constructRegressionOperationContributor(new GPUSpatialLagImpactsOperation(PROPS), shapes)
  ).not.toThrow();
});
