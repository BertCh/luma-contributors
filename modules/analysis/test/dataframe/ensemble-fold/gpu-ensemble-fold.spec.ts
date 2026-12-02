// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths,
  GPUEnsembleFold,
  type GPUEnsembleFoldConfiguration,
  type GPUEnsembleFoldOutput,
  type GPUEnsembleFoldSettings
} from '../../../src/dataframe-analysis/ensemble-fold';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {computeEnsembleFoldOracle, type EnsembleScenario} from './ensemble-fold-oracle';

function createFixture(
  device: Device,
  configuration: GPUEnsembleFoldConfiguration,
  settings: GPUEnsembleFoldSettings,
  percentiles: readonly number[] = []
) {
  const {cellCount} = configuration;
  const allBuffers: Buffer[] = [];
  const allGraphs: CompiledGPUCommandGraph[] = [];
  const parameterBuffers: GPUParameterBuffer<'uint32'>[] = [];

  function destroy() {
    for (const graph of allGraphs) graph.destroy();
    for (const parameters of parameterBuffers) parameters.destroy();
    for (const buffer of allBuffers) buffer.destroy();
  }

  try {
    const allocate = (length: number) => {
      const buffer = createOutputBuffer(device, length);
      allBuffers.push(buffer);
      return buffer;
    };
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    const stateBuffers = {
      moments: allocate(lengths.moments),
      histogram: allocate(lengths.histogram),
      control: allocate(lengths.control),
      parameters: allocate(lengths.parameters),
      exceedanceCounts:
        lengths.exceedanceCounts > 0 ? allocate(lengths.exceedanceCounts) : undefined
    };
    const floatOutputs = {
      minimum: allocate(cellCount),
      maximum: allocate(cellCount),
      mean: allocate(cellCount),
      variance: allocate(cellCount),
      standardDeviation: allocate(cellCount),
      exceedanceProbability:
        lengths.exceedanceCounts > 0 ? allocate(lengths.exceedanceCounts) : undefined,
      percentiles: percentiles.length > 0 ? allocate(cellCount * percentiles.length) : undefined
    };
    const validCount = allocate(cellCount);
    const validity = allocate(cellCount);
    const statuses = {
      iterationCount: allocate(1),
      iterationLimitReached: allocate(1),
      complete: allocate(1),
      approximation: allocate(1)
    };
    const values = allocate(cellCount);
    const mask = allocate(cellCount);
    const allocateParameters = (id: string, words: Uint32Array) => {
      const buffer = new GPUParameterBuffer(device, {
        id,
        format: 'uint32',
        length: words.length,
        values: words
      });
      parameterBuffers.push(buffer);
      return buffer;
    };
    const resetParameters = allocateParameters(
      'reset-parameters',
      getGPUEnsembleFoldParameterValues(configuration, settings)
    );
    const percentileParameters = percentiles.length
      ? allocateParameters('percentile-parameters', getGPUEnsembleFoldPercentileValues(percentiles))
      : undefined;

    const importState = (graph: GPUCommandGraph) => ({
      moments: importGraphBuffer(graph, 'moments', stateBuffers.moments, 'uint32', lengths.moments),
      histogram: importGraphBuffer(
        graph,
        'histogram',
        stateBuffers.histogram,
        'uint32',
        lengths.histogram
      ),
      control: importGraphBuffer(graph, 'control', stateBuffers.control, 'uint32', lengths.control),
      parameters: importGraphBuffer(
        graph,
        'ensemble-parameters',
        stateBuffers.parameters,
        'uint32',
        lengths.parameters
      ),
      exceedanceCounts: stateBuffers.exceedanceCounts
        ? importGraphBuffer(
            graph,
            'exceedance-counts',
            stateBuffers.exceedanceCounts,
            'uint32',
            lengths.exceedanceCounts
          )
        : undefined
    });
    const resetGraph = new GPUCommandGraph(device, {id: 'ensemble-reset'});
    resetGraph.add(
      new GPUEnsembleFold({
        phase: 'reset',
        configuration,
        state: importState(resetGraph),
        parameters: resetParameters.importToGraph(resetGraph)
      })
    );
    const foldGraph = new GPUCommandGraph(device, {id: 'ensemble-fold'});
    foldGraph.add(
      new GPUEnsembleFold({
        phase: 'fold',
        configuration,
        state: importState(foldGraph),
        values: importGraphBuffer(foldGraph, 'values', values, 'float32', cellCount),
        mask: importGraphBuffer(foldGraph, 'mask', mask, 'uint32', cellCount)
      })
    );
    const finalizeGraph = new GPUCommandGraph(device, {id: 'ensemble-finalize'});
    const importFloatOutput = (name: keyof typeof floatOutputs, length = cellCount) => {
      const buffer = floatOutputs[name];
      return buffer && importGraphBuffer(finalizeGraph, name, buffer, 'float32', length);
    };
    const output: GPUEnsembleFoldOutput = {
      validCount: importGraphBuffer(finalizeGraph, 'valid-count', validCount, 'uint32', cellCount),
      validity: importGraphBuffer(finalizeGraph, 'validity', validity, 'uint32', cellCount),
      minimum: importGraphBuffer(
        finalizeGraph,
        'minimum',
        floatOutputs.minimum,
        'float32',
        cellCount
      ),
      maximum: importGraphBuffer(
        finalizeGraph,
        'maximum',
        floatOutputs.maximum,
        'float32',
        cellCount
      ),
      mean: importGraphBuffer(finalizeGraph, 'mean', floatOutputs.mean, 'float32', cellCount),
      variance: importGraphBuffer(
        finalizeGraph,
        'variance',
        floatOutputs.variance,
        'float32',
        cellCount
      ),
      standardDeviation: importGraphBuffer(
        finalizeGraph,
        'standard-deviation',
        floatOutputs.standardDeviation,
        'float32',
        cellCount
      ),
      exceedanceProbability: importFloatOutput('exceedanceProbability', lengths.exceedanceCounts),
      percentiles: importFloatOutput('percentiles', cellCount * percentiles.length),
      status: {
        iterationCount: importGraphBuffer(
          finalizeGraph,
          'iteration-count',
          statuses.iterationCount,
          'uint32',
          1
        ),
        iterationLimitReached: importGraphBuffer(
          finalizeGraph,
          'iteration-limit',
          statuses.iterationLimitReached,
          'uint32',
          1
        ),
        complete: importGraphBuffer(finalizeGraph, 'complete', statuses.complete, 'uint32', 1),
        approximation: importGraphBuffer(
          finalizeGraph,
          'approximation',
          statuses.approximation,
          'uint32',
          1
        )
      }
    };
    finalizeGraph.add(
      new GPUEnsembleFold({
        phase: 'finalize',
        configuration,
        state: importState(finalizeGraph),
        percentileParameters: percentileParameters?.importToGraph(finalizeGraph),
        output
      })
    );
    const compile = (graph: GPUCommandGraph) => {
      const compiled = graph.compile();
      allGraphs.push(compiled);
      return compiled;
    };

    const reset = compile(resetGraph);
    const fold = compile(foldGraph);
    const finalize = compile(finalizeGraph);
    return {
      reset: () => submitGraph(device, reset),
      writeSettings(nextSettings: GPUEnsembleFoldSettings) {
        resetParameters.write(getGPUEnsembleFoldParameterValues(configuration, nextSettings));
      },
      fold(scenario: EnsembleScenario) {
        values.write(scenario.values);
        mask.write(scenario.mask ?? new Uint32Array(cellCount).fill(1));
        submitGraph(device, fold);
      },
      writePercentiles(words: Uint32Array) {
        percentileParameters?.write(words);
      },
      async finalize() {
        submitGraph(device, finalize);
        return {
          moments: await readUint32(stateBuffers.moments),
          histogram: await readUint32(stateBuffers.histogram),
          exceedanceCounts: stateBuffers.exceedanceCounts
            ? await readUint32(stateBuffers.exceedanceCounts)
            : [],
          validCount: await readUint32(validCount),
          validity: await readUint32(validity),
          minimum: await readFloat32(floatOutputs.minimum),
          maximum: await readFloat32(floatOutputs.maximum),
          mean: await readFloat32(floatOutputs.mean),
          variance: await readFloat32(floatOutputs.variance),
          standardDeviation: await readFloat32(floatOutputs.standardDeviation),
          exceedanceProbability: floatOutputs.exceedanceProbability
            ? await readFloat32(floatOutputs.exceedanceProbability)
            : [],
          percentiles: floatOutputs.percentiles ? await readFloat32(floatOutputs.percentiles) : [],
          status: {
            iterationCount: (await readUint32(statuses.iterationCount))[0],
            iterationLimitReached: (await readUint32(statuses.iterationLimitReached))[0],
            complete: (await readUint32(statuses.complete))[0],
            approximation: (await readUint32(statuses.approximation))[0]
          }
        };
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function expectAbsoluteError(actual: number, expected: number, tolerance: number, label: string) {
  expect(Number.isFinite(actual), label).toBe(true);
  expect(Math.abs(actual - expected), label).toBeLessThanOrEqual(tolerance);
}

it('rejects packed parameters and submits a fold with a separate parameter buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const configuration = {cellCount: 1, binCount: 4, thresholdCount: 0, maximumIterations: 1};
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const arena = createOutputBuffer(device, 128);
  const histogram = createOutputBuffer(device, lengths.histogram);
  const control = createOutputBuffer(device, lengths.control);
  const parameters = createOutputBuffer(device, lengths.parameters);
  const values = createOutputBuffer(device, 1);
  const settings = new GPUParameterBuffer(device, {
    id: 'reset-settings',
    format: 'uint32',
    length: lengths.parameters,
    values: getGPUEnsembleFoldParameterValues(configuration, {
      histogramRange: [0, 4],
      momentUnitExponent: 0
    })
  });
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const moments = importGraphBuffer(graph, 'state-arena', arena, 'uint32', lengths.moments);
    const fold = {
      phase: 'fold',
      configuration,
      values: importGraphBuffer(graph, 'values', values, 'float32', 1),
      state: {
        moments,
        histogram: importGraphBuffer(graph, 'histogram', histogram, 'uint32'),
        control: importGraphBuffer(graph, 'control', control, 'uint32'),
        parameters: graph.createDataView(moments.buffer, {
          format: 'uint32',
          length: lengths.parameters,
          byteOffset: 256
        })
      }
    } as const;
    expect(() => graph.add(new GPUEnsembleFold(fold))).toThrow(/state\.moments.*state\.parameters/);
    const state = {
      ...fold.state,
      parameters: importGraphBuffer(graph, 'parameters', parameters, 'uint32')
    };
    graph.add(
      new GPUEnsembleFold({
        id: 'ensemble-reset',
        phase: 'reset',
        configuration,
        state,
        parameters: settings.importToGraph(graph)
      })
    );
    graph.add(new GPUEnsembleFold({...fold, state}));
    values.write(Float32Array.of(2));
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(control)).toEqual([1, 0, 0]);
    expect(await readUint32(histogram)).toEqual([0, 0, 1, 0]);
  } finally {
    compiled?.destroy();
    settings.destroy();
    for (const buffer of [arena, histogram, control, parameters, values]) buffer.destroy();
  }
});

it('folds calibrated raster samples and excludes raw nodata without a source mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(
    device,
    {cellCount: 1, binCount: 8, thresholdCount: 1, maximumIterations: 2},
    {
      histogramRange: [-10000, 10000],
      momentUnitExponent: 0,
      thresholds: [{name: 'high', value: 45}]
    }
  );
  try {
    fixture.reset();
    for (const raw of [100, -9999]) {
      const valid = Number.isFinite(raw) && raw !== -9999;
      fixture.fold({
        values: Float32Array.of(valid ? raw * 0.1 : 0),
        mask: Uint32Array.of(Number(valid))
      });
    }
    const result = await fixture.finalize();
    expect(result.validCount).toEqual([1]);
    expect(result.mean).toEqual([10]);
    expect(result.exceedanceProbability).toEqual([0]);
    expect(result.status.iterationCount).toBe(2);
  } finally {
    fixture.destroy();
  }
});

it('replays a fold on shared state and matches two-pass moments and NumPy-linear percentiles in either order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const histogramRange = [-32, 32] as const;
  const binCount = 64;
  const quantum = 2 ** -9;
  const percentiles = [0, 0.01, 0.25, 0.5, 0.51, 0.75, 0.93, 1];
  const thresholds = [
    {name: 'positive', value: 0},
    {name: 'flood', value: 8},
    {name: 'cool', value: -9}
  ];
  const edges = [-0.1, -0.0002, 0.1, 7.9999995, 8, 8.000001];
  const scenarios: EnsembleScenario[] = Array.from({length: 23}, (_, index) => ({
    values: Float32Array.of(
      index % 2 === 0 ? -32 : 32,
      -31 + (index % 3) * quantum,
      [0, 8, NaN, 6][index % 4],
      Infinity,
      index % 2 === 0 ? -0 : 0,
      index === 0 ? 8 : Infinity,
      edges[index % edges.length]
    ),
    mask: Uint32Array.of(1, 1, index % 4 === 3 ? 0 : 9, 0, 1, 1, 1)
  }));
  const cellCount = 7;
  const oracle = computeEnsembleFoldOracle(
    scenarios,
    cellCount,
    histogramRange,
    binCount,
    thresholds.map(threshold => threshold.value),
    percentiles
  );
  const fixture = createFixture(
    device,
    {
      cellCount,
      maximumIterations: scenarios.length,
      binCount,
      thresholdCount: thresholds.length
    },
    {histogramRange, momentUnitExponent: -9, thresholds},
    percentiles
  );
  try {
    fixture.reset();
    for (const scenario of scenarios) fixture.fold(scenario);
    const forward = await fixture.finalize();
    expect(forward.status).toEqual({
      iterationCount: 23,
      iterationLimitReached: 0,
      complete: 1,
      approximation: 1
    });
    expect(forward.validCount).toEqual(oracle.map(cell => cell.validCount));
    expect(forward.validity).toEqual([1, 1, 1, 0, 1, 1, 1]);
    expect(forward.histogram).toEqual(oracle.flatMap(cell => cell.histogram));
    expect(forward.exceedanceCounts).toEqual(oracle.flatMap(cell => cell.exceedanceCounts));
    expect(forward.minimum).toEqual(oracle.map(cell => cell.minimum));
    expect(forward.maximum).toEqual(oracle.map(cell => cell.maximum));

    const quantizationError = 0.51 * quantum;
    for (const [cell, expected] of oracle.entries()) {
      if (expected.validCount > 0) {
        const momentTolerance = cell === 6 ? quantizationError : 0;
        expectAbsoluteError(
          forward.mean[cell],
          expected.mean,
          momentTolerance + 8e-6,
          `mean ${cell}`
        );
        expectAbsoluteError(
          forward.standardDeviation[cell],
          expected.standardDeviation,
          momentTolerance + 1e-6 * expected.standardDeviation + 1e-10,
          `standard deviation ${cell}`
        );
        expectAbsoluteError(
          forward.variance[cell],
          expected.variance,
          2 * expected.standardDeviation * momentTolerance +
            momentTolerance ** 2 +
            1e-6 * expected.variance +
            1e-12,
          `population variance ${cell}`
        );
      } else {
        expect(forward.mean[cell]).toBeNaN();
        expect(forward.standardDeviation[cell]).toBeNaN();
        expect(forward.variance[cell]).toBeNaN();
      }
      for (let threshold = 0; threshold < thresholds.length; threshold++) {
        const actual = forward.exceedanceProbability[threshold * cellCount + cell];
        if (expected.validCount === 0) expect(actual).toBeNaN();
        else
          expectAbsoluteError(
            actual,
            expected.exceedanceProbability[threshold],
            1e-7,
            `probability ${threshold}/${cell}`
          );
      }
      for (const [query, fraction] of percentiles.entries()) {
        const actual = forward.percentiles[query * cellCount + cell];
        if (expected.validCount === 0) expect(actual).toBeNaN();
        else if (fraction === 0 || fraction === 1) expect(actual).toBe(expected.percentiles[query]);
        else
          expectAbsoluteError(
            actual,
            expected.percentiles[query],
            1,
            `percentile ${fraction}/${cell}`
          );
      }
    }

    fixture.reset();
    for (const scenario of [...scenarios].reverse()) fixture.fold(scenario);
    expect(await fixture.finalize()).toEqual(forward);

    // One excess fold must leave all aggregates untouched, and publish a sticky loss flag.
    fixture.fold({values: new Float32Array(cellCount).fill(16)});
    expect(await fixture.finalize()).toEqual({
      ...forward,
      status: {...forward.status, complete: 0, iterationLimitReached: 1}
    });
  } finally {
    fixture.destroy();
  }
});

it('rewrites completeness and empty outputs on reset and on percentile parameter replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const percentileCount = 16;
  const medianQueries = new Array<number>(percentileCount).fill(0.5);
  const fixture = createFixture(
    device,
    {
      cellCount: 2,
      maximumIterations: 3,
      binCount: 4,
      thresholdCount: 0
    },
    {histogramRange: [0, 8], momentUnitExponent: -9},
    medianQueries
  );
  try {
    fixture.reset();
    const empty = await fixture.finalize();
    expect(empty.validity).toEqual([0, 0]);
    expect(empty.percentiles).toEqual(new Array<number>(2 * percentileCount).fill(NaN));
    expect(empty.status).toEqual({
      iterationCount: 0,
      iterationLimitReached: 0,
      complete: 1,
      approximation: 1
    });
    fixture.fold({values: Float32Array.of(1, 999), mask: Uint32Array.of(1, 0)});
    fixture.fold({values: Float32Array.of(7, 3)});
    const baseline = await fixture.finalize();
    const medianMaps = medianQueries.flatMap(() => [4, 3]);
    expect(baseline.percentiles).toEqual(medianMaps);
    expect(baseline.status.complete).toBe(1);

    // The last word is malformed. All earlier query maps should still be published.
    const invalidQueries = getGPUEnsembleFoldPercentileValues(medianQueries);
    invalidQueries[percentileCount - 1] = 16777217;
    fixture.writePercentiles(invalidQueries);
    const malformed = await fixture.finalize();
    expect(malformed.percentiles).toEqual([...medianMaps.slice(0, -2), NaN, NaN]);
    expect(malformed.mean).toEqual([4, 3]);
    expect(malformed.status.complete).toBe(0);
    fixture.writePercentiles(
      getGPUEnsembleFoldPercentileValues([...medianQueries.slice(0, -1), 1])
    );
    const repaired = await fixture.finalize();
    expect(repaired.percentiles).toEqual([...medianMaps.slice(0, -2), 7, 3]);
    expect(repaired.status.complete).toBe(1);

    fixture.fold({values: Float32Array.of(9, 5)});
    const outside = await fixture.finalize();
    expect(outside.validCount).toEqual([3, 2]);
    expect(outside.maximum).toEqual([9, 5]);
    expect(outside.percentiles).toEqual([
      ...medianQueries.slice(0, -1).flatMap(() => [NaN, 4]),
      NaN,
      5
    ]);
    expect(outside.histogram).toEqual([1, 0, 0, 1, 0, 1, 1, 0]);
    expect(outside.status).toEqual({
      iterationCount: 3,
      iterationLimitReached: 0,
      complete: 0,
      approximation: 1
    });
    fixture.reset();
    expect(await fixture.finalize()).toEqual(empty);
  } finally {
    fixture.destroy();
  }
});

it('disarms every fold with a zero scenario budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(
    device,
    {cellCount: 1, maximumIterations: 0, binCount: 1, thresholdCount: 0},
    {histogramRange: [-1, 1], momentUnitExponent: -10}
  );
  try {
    fixture.reset();
    fixture.fold({values: Float32Array.of(0.5)});
    const result = await fixture.finalize();
    expect(result.status).toEqual({
      iterationCount: 0,
      iterationLimitReached: 1,
      complete: 0,
      approximation: 1
    });
    expect(result.histogram).toEqual([0]);
    expect(result.validCount).toEqual([0]);
    expect(result.validity).toEqual([0]);
    expect(result.mean).toEqual([NaN]);
  } finally {
    fixture.destroy();
  }
});

it('snapshots new settings on reset and preserves the observation population outside the histogram', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const firstSettings: GPUEnsembleFoldSettings = {
    histogramRange: [0, 8],
    momentUnitExponent: 0,
    thresholds: [
      {name: 'high', value: 8},
      {name: 'boundary', value: 1 - 2 ** -26}
    ]
  };
  const nextSettings: GPUEnsembleFoldSettings = {
    histogramRange: [0, 16],
    momentUnitExponent: -1,
    momentOrigin: 0.125,
    thresholds: [
      {name: 'high', value: 9},
      {name: 'boundary', value: 1}
    ]
  };
  const fixture = createFixture(
    device,
    {cellCount: 2, maximumIterations: 2, binCount: 8, thresholdCount: 2},
    firstSettings,
    [0.5]
  );
  const first = {values: Float32Array.of(1, 2.25)};
  const second = {values: Float32Array.of(9, 3.25)};
  try {
    fixture.reset();
    fixture.fold(first);
    fixture.writeSettings(nextSettings);
    fixture.fold(second);
    const old = await fixture.finalize();
    expect(old.validCount).toEqual([2, 2]);
    expect(old.minimum).toEqual([1, 2.25]);
    expect(old.maximum).toEqual([9, 3.25]);
    expect(old.mean).toEqual([5, 2.5]);
    expect(old.variance).toEqual([16, 0.25]);
    expect(old.exceedanceProbability).toEqual([0.5, 0, 1, 1]);
    expect(old.histogram.slice(0, 8)).toEqual([0, 1, 0, 0, 0, 0, 0, 0]);
    expect(old.percentiles[0]).toBeNaN();
    expect(Number.isFinite(old.percentiles[1])).toBe(true);
    expect(old.status.complete).toBe(0);

    fixture.reset();
    fixture.fold(first);
    fixture.fold(second);
    const next = await fixture.finalize();
    expect(next.validCount).toEqual([2, 2]);
    expect(next.exceedanceProbability).toEqual([0, 0, 0.5, 1]);
    expect(next.histogram.slice(0, 8)).toEqual([1, 0, 0, 0, 1, 0, 0, 0]);
    expect(next.mean).toEqual([5.125, 2.625]);
    expect(next.percentiles[0]).toBe(5);
    expect(next.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('keeps histogram percentiles and counts for cells outside moment coverage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(
    device,
    {cellCount: 2, maximumIterations: 2, binCount: 8, thresholdCount: 1},
    {histogramRange: [0, 1], momentUnitExponent: -20, thresholds: [{name: 'positive', value: 0}]},
    [0.5]
  );
  try {
    fixture.reset();
    fixture.fold({values: Float32Array.of(0, 0)});
    fixture.fold({values: Float32Array.of(1, 2 ** -8)});
    const result = await fixture.finalize();
    expect(result.validCount).toEqual([2, 2]);
    expect(result.validity).toEqual([1, 1]);
    expect(result.maximum).toEqual([1, 2 ** -8]);
    expect(result.exceedanceProbability).toEqual([0.5, 0.5]);
    expect(result.mean).toEqual([NaN, 2 ** -9]);
    expect(result.variance).toEqual([NaN, 2 ** -18]);
    expect(result.standardDeviation).toEqual([NaN, 2 ** -9]);
    expect(result.percentiles[0]).toBe(0.5);
    expect(result.status.complete).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('keeps the one-bin percentile bound at minimum normal bin width and preserves subnormal output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 2 ** -126;
  const fraction = 11 / 16;
  const fixture = createFixture(
    device,
    {cellCount: 2, maximumIterations: 3, binCount: 4, thresholdCount: 0},
    {histogramRange: [0, 4 * width], momentUnitExponent: -62},
    [fraction]
  );
  try {
    fixture.reset();
    fixture.fold({values: Float32Array.of(0, 0)});
    fixture.fold({values: Float32Array.of(1.875 * width, 0.25 * width)});
    fixture.fold({values: Float32Array.of(3.875 * width, 1.125 * width)});
    const result = await fixture.finalize();
    expect(result.validCount).toEqual([3, 3]);
    expect(result.histogram).toEqual([1, 1, 0, 1, 2, 1, 0, 0]);
    expectAbsoluteError(result.percentiles[0] / width, 2.625, 1, 'minimum normal bin');
    expect(result.percentiles[0] / width).toBe(2.25);
    expect(result.percentiles[1] / width).toBe(0.875);
    expect(result.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('selects rank 256 when the packed median rank product crosses 32 bits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenarioCount = 513;
  const fixture = createFixture(
    device,
    {cellCount: 1, maximumIterations: scenarioCount, binCount: 8, thresholdCount: 0},
    {histogramRange: [0, 8], momentUnitExponent: 0},
    [0.5]
  );
  try {
    fixture.reset();
    fixture.fold({values: Float32Array.of(0)});
    const high = {values: Float32Array.of(8)};
    for (let scenarioIndex = 1; scenarioIndex < scenarioCount; scenarioIndex++) {
      fixture.fold(high);
    }
    const result = await fixture.finalize();
    expect(result.validCount).toEqual([scenarioCount]);
    expect(result.histogram).toEqual([1, 0, 0, 0, 0, 0, 0, 512]);
    expectAbsoluteError(result.percentiles[0], 8, 1, 'wide packed percentile rank');
    expect(result.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});
