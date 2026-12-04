// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUSpatialLaggedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/gpu-spatial-lagged-regression';
import {GPUSpatialDurbinImpacts} from '../../../src/gpu-spatial-analysis/spatial-regression/durbin-impacts/gpu-spatial-durbin-impacts';
import {GPUSpatialLagImpacts} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts';
import {
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_AT_BOUNDARY,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-maximum-likelihood-parameters';
import {
  createLaggedRegressionScene,
  lagDesignOnCPU,
  toCSR
} from '../../dataframe/spatial-regression-capabilities/spatial-regression-capabilities-oracle';
import {fitSpatialLagMaximumLikelihoodOnCPU} from '../../reference/spatial-maximum-likelihood-cpu';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  DURBIN_IMPACT_WEIGHTS,
  getDenseDurbinImpacts,
  getDenseDurbinMoments,
  packDurbinFitTable
} from './spatial-durbin-impacts-reference';

async function createFixture() {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  return {
    graph,
    input<Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array
    ) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
    },
    output<Format extends 'float32' | 'uint32'>(name: string, format: Format, length: number) {
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

function expectImpactsClose(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(
      2e-6 * Math.max(1, Math.abs(expected[index]))
    );
  }
}

it('matches the dense matrix across Durbin, lag-only, zero-rho and invalid-fit replays', async () => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const maximumPower = 24;
    const rowCount = DURBIN_IMPACT_WEIGHTS.length;
    const beta = [2, -3, 0.75];
    const theta = [-0.75, 0, 1.25];
    const predictorCount = beta.length;
    const laggedPredictorColumns = [2, 0];
    const rho = 0.25;
    const tableValues = packDurbinFitTable(beta, [theta[2], theta[0]], rho);
    const paddedTable = input('fit-table', 'float32', Float32Array.of(NaN, ...tableValues));
    const table = graph.createDataView(paddedTable.view.buffer, {
      format: 'float32',
      byteOffset: 4,
      length: tableValues.length
    });
    const code = input('fit-code', 'uint32', Uint32Array.of(0));
    const converged = input('fit-converged', 'uint32', Uint32Array.of(1));
    const moments = getDenseDurbinMoments(DURBIN_IMPACT_WEIGHTS, maximumPower);
    const norm = input('infinity-norm', 'float32', moments.infinityNorm);
    const traces = {
      powerTraces: input('power-traces', 'float32', moments.powerTraces).view,
      powerSums: input('power-sums', 'float32', moments.powerSums).view,
      infinityNorm: norm.view
    };
    const impacts = output('durbin-impacts', 'float32', 10);
    const ordinary = output('lag-impacts', 'float32', 9);
    const approximation = output('approximation', 'uint32', 1);
    impacts.buffer.write(Float32Array.of(99), 9 * Float32Array.BYTES_PER_ELEMENT);
    graph.add(
      new GPUSpatialDurbinImpacts({
        fit: {table, ...traces, status: {code: code.view, converged: converged.view}},
        rowCount,
        predictorCount,
        laggedPredictorColumns,
        maximumPower,
        output: {impacts: impacts.view, status: {approximation: approximation.view}}
      })
    );
    graph.add(
      new GPUSpatialLagImpacts({
        coefficients: table,
        coefficientStride: 4,
        rhoIndex: 6,
        rowCount,
        predictorCount,
        maximumPower,
        traces,
        status: code.view,
        output: {impacts: ordinary.view}
      })
    );

    async function replay(
      dependence: number,
      ordinaryCoefficients: number[],
      laggedCoefficients: number[]
    ) {
      paddedTable.buffer.write(
        packDurbinFitTable(
          ordinaryCoefficients,
          laggedPredictorColumns.map(column => laggedCoefficients[column]),
          dependence
        ),
        Float32Array.BYTES_PER_ELEMENT
      );
      impacts.buffer.write(new Float32Array(9).fill(77));
      approximation.buffer.write(Uint32Array.of(0));
      fixture.submit();
      const values = await readFloat32(impacts.buffer);
      expect(values[9]).toBe(99);
      expect(await readUint32(approximation.buffer)).toEqual([1]);
      return values.slice(0, 9);
    }
    function dense(
      dependence: number,
      ordinaryCoefficients: number[],
      laggedCoefficients: number[]
    ) {
      return ordinaryCoefficients.flatMap((coefficient, column) =>
        getDenseDurbinImpacts(
          DURBIN_IMPACT_WEIGHTS,
          dependence,
          coefficient,
          laggedCoefficients[column]
        )
      );
    }

    const initial = await replay(rho, beta, theta);
    expectImpactsClose(initial, dense(rho, beta, theta));
    expectImpactsClose(await replay(-rho, beta, theta), dense(-rho, beta, theta));
    expectImpactsClose(await replay(0, beta, theta), dense(0, beta, theta));
    const smallDependence = 2 ** -30;
    const smallDependenceImpacts = await replay(smallDependence, beta, [
      smallDependence,
      0,
      theta[2]
    ]);
    // The first-order spillover is (rho * 2 + theta) times the mean row sum of W, which is one.
    // Higher powers change it by less than 2^-56 here. At rho = 0 it is only theta = 2^-30.
    expect(Math.abs(smallDependenceImpacts[1] - 3 * smallDependence)).toBeLessThan(2 ** -50);

    const exactLagReduction = await replay(rho, beta, [0, 0, 0]);
    expectImpactsClose(exactLagReduction, dense(rho, beta, [0, 0, 0]));
    expect(await readUint32(impacts.buffer, 9)).toEqual(await readUint32(ordinary.buffer));
    const commonFactor = await replay(rho, beta, [-0.5, 0, 1.25]);
    expect(commonFactor.slice(0, 3)).toEqual([2, 0, 2]);
    const smallSpillover = await replay(0, [2 ** 23, -3, 0.75], [0.125, 0, 1.25]);
    expect(smallSpillover.slice(0, 3)).toEqual([2 ** 23, 0.125, 2 ** 23]);

    code.buffer.write(Uint32Array.of(2));
    expect((await replay(rho, beta, theta)).every(Number.isNaN)).toBe(true);
    code.buffer.write(Uint32Array.of(0));
    converged.buffer.write(Uint32Array.of(0));
    expect(await replay(rho, beta, theta)).toEqual(initial);
    expect(await replay(rho, beta, [0, 0, 0])).toEqual(exactLagReduction);
    expect(await readUint32(impacts.buffer, 9)).toEqual(await readUint32(ordinary.buffer));
    converged.buffer.write(Uint32Array.of(1));
    expect((await replay(0.5, beta, theta)).every(Number.isNaN)).toBe(true);
    norm.buffer.write(Float32Array.of(-2));
    expect((await replay(rho, beta, theta)).every(Number.isNaN)).toBe(true);
    norm.buffer.write(moments.infinityNorm);
    const invalidTheta = await replay(rho, beta, [NaN, 0, 1.25]);
    expect(invalidTheta.slice(0, 3).every(Number.isNaN)).toBe(true);
    expectImpactsClose(invalidTheta.slice(3), dense(rho, beta, theta).slice(3));
    expect(await replay(rho, beta, theta)).toEqual(initial);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'nonstandard weights',
    weights: [
      [0, 2],
      [0.5, 0]
    ],
    beta: 2,
    theta: -0.75,
    rho: 0.25,
    expected: [2, -0.3125, 1.6875]
  },
  {
    name: 'zero weights and producer scale one',
    weights: [
      [0, 0],
      [0, 0]
    ],
    beta: 2,
    theta: -0.75,
    rho: 0.25,
    expected: [2, 0, 2]
  },
  {
    name: 'total that cancels at the rounded coefficient',
    weights: [
      [0, 1],
      [0, 0]
    ],
    beta: 1024,
    theta: -2048,
    rho: 2 ** -24,
    expected: [1024, -1024, 2 ** -15]
  },
  {
    name: 'spillover from the residual of an unfused coefficient',
    weights: [
      [0, 1],
      [0, 0]
    ],
    beta: 1 + 2 ** -13,
    theta: -(0.5 + 3 * 2 ** -14),
    rho: 0.5 + 2 ** -13,
    // The product rounds to -theta before an unfused addition. The exact coefficient
    // is 2^-26 and only one of the two rows has a spillover, so its mean is 2^-27.
    expected: [1 + 2 ** -13, 2 ** -27, 1 + 2 ** -13]
  },
  {
    name: 'coefficient overflow before scaling',
    weights: [
      [0, 0.125],
      [0, 0]
    ],
    beta: 2 ** 126,
    theta: 1,
    rho: 4,
    expected: null
  }
])('uses one power for $name', async ({weights, beta, theta, rho, expected}) => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const maximumPower = 1;
    const moments = getDenseDurbinMoments(weights, maximumPower);
    const storage = output('impact-storage', 'float32', 65);
    const impacts = graph.createDataView(storage.view.buffer, {format: 'float32', length: 3});
    const approximation = graph.createDataView(storage.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const table = input('fit-table', 'float32', packDurbinFitTable([2], [0], 0));
    graph.add(
      new GPUSpatialDurbinImpacts({
        fit: {
          table: table.view,
          powerTraces: input('power-traces', 'float32', moments.powerTraces).view,
          powerSums: input('power-sums', 'float32', moments.powerSums).view,
          infinityNorm: input('infinity-norm', 'float32', moments.infinityNorm).view,
          status: {code: input('fit-code', 'uint32', Uint32Array.of(0)).view}
        },
        rowCount: 2,
        predictorCount: 1,
        maximumPower,
        output: {impacts, status: {approximation}}
      })
    );
    fixture.submit();
    expect(await readFloat32(storage.buffer, 3)).toEqual([2, 0, 2]);
    table.buffer.write(packDurbinFitTable([beta], [theta], rho));
    storage.buffer.write(Float32Array.of(77, 77, 77));
    storage.buffer.write(Uint32Array.of(0), 256);
    fixture.submit();
    const actual = await readFloat32(storage.buffer, 3);
    expect((await readUint32(storage.buffer))[64]).toBe(1);
    const dense = getDenseDurbinImpacts(weights, rho, beta, theta, maximumPower);
    if (expected === null) {
      // All exact effects fit in float32. The Durbin route documents a NaN row when the
      // unscaled coefficient exceeds that range, even for a finite, admissible derivative.
      expect(dense).toEqual([2 ** 126, 2 ** 124, 5 * 2 ** 124]);
      expect(actual.every(Number.isNaN)).toBe(true);
    } else {
      expectImpactsClose(actual, dense);
      expect(actual.map(value => value + 0)).toEqual(expected);
    }
  } finally {
    fixture.destroy();
  }
});

function createBoundaryDurbinScene() {
  const first = [2, 0, 0, 0, 0, 0, 0, 0];
  const weights = first.map((_, row) => first.map((_, column) => Number(column === (row ^ 1))));
  const lags = lagDesignOnCPU(weights, first, 1);
  // This residual is orthogonal to [1, X, WX] and fixed by W. Its filtered sum of squares
  // is 4 * (1 - rho)^2. The profile grows throughout the bounded interval for these swap pairs.
  const residual = [0, 0, 1, 1, -1, -1, 0, 0];
  const response = Float32Array.from(
    first,
    (value, row) => 4 + 2 * value - 0.75 * lags[row] + residual[row]
  );
  return {first, weights, csr: toCSR(weights), response};
}

it.each([
  {
    name: 'original Durbin scene',
    createScene: createLaggedRegressionScene,
    maximumPower: 64,
    boundary: false
  },
  {
    name: 'constrained boundary Durbin scene',
    createScene: createBoundaryDurbinScene,
    maximumPower: 8,
    boundary: true
  }
])('consumes the published fit with and without convergence diagnostics for $name', async ({
  createScene,
  maximumPower,
  boundary
}) => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const scene = createScene();
    const rowCount = scene.response.length;
    const lags = lagDesignOnCPU(scene.weights, scene.first, 1);
    const design = Float32Array.from(scene.first.flatMap((value, row) => [value, lags[row]]));
    const cpuFit = fitSpatialLagMaximumLikelihoodOnCPU(scene.csr, design, scene.response, 2, {
      maximumPower,
      traceMode: 'exact'
    });
    expect(cpuFit).not.toBeNull();
    const table = output('fitted-table', 'float32', 16);
    const solver = output('fit-code', 'uint32', 1);
    const convergence = output('fit-converged', 'uint32', 1);
    const summary = output('fit-summary', 'float32', GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH);
    const norm = output('fit-infinity-norm', 'float32', 1);
    const impacts = output('impacts', 'float32', 3);
    const impactsWithoutDiagnostic = output('impacts-without-diagnostic', 'float32', 3);
    table.buffer.write(new Float32Array(16).fill(NaN));
    solver.buffer.write(Uint32Array.of(0xffffffff));
    convergence.buffer.write(Uint32Array.of(0xffffffff));
    const fit = {
      table: table.view,
      summary: summary.view,
      powerTraces: output('fit-power-traces', 'float32', maximumPower).view,
      powerSums: output('fit-power-sums', 'float32', maximumPower).view,
      infinityNorm: norm.view,
      status: {code: solver.view, converged: convergence.view}
    };
    graph.add(
      new GPUSpatialLaggedRegression({
        weights: {
          offsets: input('offsets', 'uint32', scene.csr.offsets).view,
          neighbors: input('neighbors', 'uint32', scene.csr.neighbors).view,
          weights: input('weights', 'float32', scene.csr.weights).view
        },
        predictors: input('predictors', 'float32', Float32Array.from(scene.first)).view,
        response: input('response', 'float32', scene.response).view,
        predictorCount: 1,
        model: {kind: 'durbin', maximumPower, traceMode: 'exact', output: fit},
        output: {
          laggedPredictors: output('lags', 'float32', rowCount).view,
          design: output('design', 'float32', rowCount * 2).view
        }
      })
    );
    graph.add(
      new GPUSpatialDurbinImpacts({
        fit,
        rowCount,
        predictorCount: 1,
        maximumPower,
        output: {impacts: impacts.view}
      })
    );
    graph.add(
      new GPUSpatialDurbinImpacts({
        id: 'durbin-without-convergence-diagnostic',
        fit: {...fit, status: {code: solver.view}},
        rowCount,
        predictorCount: 1,
        maximumPower,
        output: {impacts: impactsWithoutDiagnostic.view}
      })
    );
    fixture.submit();
    expect(await readUint32(solver.buffer)).toEqual([0]);
    const coefficients = (await readFloat32(table.buffer)).filter((_, index) => index % 4 === 0);
    for (const [index, coefficient] of coefficients.entries()) {
      expect(Number.isFinite(coefficient)).toBe(true);
      expect(Math.abs(coefficient - cpuFit!.coefficients[index])).toBeLessThan(1e-2);
    }
    const [, beta, theta, rho] = coefficients;
    if (boundary) {
      expect(cpuFit!.atBoundary).toBe(true);
      expect(await readUint32(convergence.buffer)).toEqual([0]);
      expect(
        (await readFloat32(summary.buffer))[GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_AT_BOUNDARY]
      ).toBe(1);
      expect(Math.abs(rho) * (await readFloat32(norm.buffer))[0]).toBeLessThan(1);
    }
    expectImpactsClose(
      await readFloat32(impacts.buffer),
      getDenseDurbinImpacts(scene.weights, rho, beta, theta, maximumPower)
    );
    expect(await readUint32(impacts.buffer)).toEqual(
      await readUint32(impactsWithoutDiagnostic.buffer)
    );
  } finally {
    fixture.destroy();
  }
});
