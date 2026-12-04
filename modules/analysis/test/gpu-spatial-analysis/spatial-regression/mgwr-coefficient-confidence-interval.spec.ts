// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUMultiscaleGeographicallyWeightedRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation';
import {GPUMultiscaleGeographicallyWeightedRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression-operation';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createMGWRBetweenSweepResponse,
  createMGWRGoldenReselectionScene,
  createMGWRMissingResponseScene,
  createMGWRReselectionScene,
  getMGWRReselectionReferenceBounds,
  refitMGWRReselectionOnCPU
} from './mgwr-reselection-reference';

function expectBounds(actual: ArrayLike<number>, expected: readonly number[]) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) expect(actual[index], `bound ${index}`).toBeNaN();
    else expect(Math.abs(actual[index] - value), `bound ${index}`).toBeLessThan(2e-3);
  });
}

function createReplayGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  };
  const output = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, format === 'float32x2' ? 2 * length : length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  return {graph, buffers, input, output};
}

it('reselects jointly, preserves the ordinary fit byte for byte, and resets on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMGWRReselectionScene();
  const oracle = scene.responses.map(response => refitMGWRReselectionOnCPU(scene, response));
  expect(oracle.map(draw => draw.selectedBandwidths)).toEqual([
    [1, 4],
    [4, 1],
    [1, 4]
  ]);
  const rowCount = scene.mask.length;
  const coefficientCount = 2 * rowCount;
  const {graph, buffers, input, output} = createReplayGraph(device);
  const drawInputs = scene.responses.map((response, index) =>
    input(`draw-${index}`, 'float32', response)
  );
  const level = input('level', 'float32', Float32Array.of(0.5));
  const ordinaryProps = {
    positions: input('positions', 'float32x2', scene.positions).view,
    predictors: input('predictors', 'float32', scene.predictors).view,
    predictorCount: 1,
    response: drawInputs[0].view,
    mask: input('mask', 'uint32', scene.mask).view,
    parameters: input('parameters', 'float32', scene.parameters).view,
    kernel: 'bisquare',
    indexGridSize: false,
    maximumIterations: 8,
    bandwidthCandidates: input('candidates', 'float32', scene.bandwidthCandidates).view,
    bandwidthCandidateCount: 2,
    bandwidthSelection: {criterion: 'AICc'}
  } as const;
  const bounds = output('coefficient-bounds', 'float32x2', coefficientCount);
  const validity = output('coefficient-validity', 'uint32', coefficientCount);
  const validCount = output('coefficient-valid-count', 'uint32', coefficientCount);
  const iterationLimit = output('coefficient-iteration-limit', 'uint32', 1);
  const fitBuffers = [false, true].map(withReselection => {
    const id = withReselection ? 'with-reselection' : 'ordinary';
    const coefficients = output(`${id}-coefficients`, 'float32', coefficientCount);
    const fitted = output(`${id}-fitted`, 'float32', rowCount);
    const selected = output(`${id}-selected`, 'float32', 2);
    const codes = output(`${id}-codes`, 'uint32', rowCount);
    const iterations = output(`${id}-iterations`, 'uint32', 1);
    const bandwidthBounds = output(`${id}-bandwidth-bounds`, 'float32x2', 2);
    const bandwidthValidity = output(`${id}-bandwidth-validity`, 'uint32', 2);
    graph.add(
      new GPUMultiscaleGeographicallyWeightedRegression({
        ...ordinaryProps,
        id,
        output: {
          coefficients: coefficients.view,
          fitted: fitted.view,
          selectedBandwidths: selected.view,
          status: {codes: codes.view, iterationCount: iterations.view}
        },
        bandwidthConfidenceInterval: {
          output: {bounds: bandwidthBounds.view, validity: bandwidthValidity.view}
        },
        coefficientConfidenceInterval: withReselection
          ? {
              responses: drawInputs.map(draw => draw.view),
              parameters: level.view,
              output: {
                bounds: bounds.view,
                validity: validity.view,
                validCount: validCount.view,
                status: {iterationLimitReached: iterationLimit.view}
              }
            }
          : undefined
      })
    );
    return [coefficients, fitted, selected, codes, iterations, bandwidthBounds, bandwidthValidity];
  });
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    expectBounds(
      await readFloat32(bounds.buffer),
      getMGWRReselectionReferenceBounds(
        oracle.map(draw => draw.coefficients),
        0.5
      )
    );
    const completeCounts = Array.from({length: coefficientCount}, (_, index) =>
      index < 16 ? 3 : 0
    );
    const completeValidity = completeCounts.map(count => Number(count === 3));
    expect(await readUint32(validCount.buffer)).toEqual(completeCounts);
    expect(await readUint32(validity.buffer)).toEqual(completeValidity);
    expect(await readUint32(iterationLimit.buffer)).toEqual([0]);
    expect(await readFloat32(fitBuffers[0][2].buffer)).toEqual([1, 4]);
    expect(await readUint32(fitBuffers[0][6].buffer)).toEqual([1, 1]);
    for (const [index, ordinary] of fitBuffers[0].entries()) {
      // Read as uint32 words so both NaN encodings and signed zero are compared exactly.
      expect(await readUint32(fitBuffers[1][index].buffer)).toEqual(
        await readUint32(ordinary.buffer)
      );
    }

    drawInputs[1].buffer.write(new Float32Array(rowCount).fill(NaN));
    submitGraph(device, compiled);
    expect(await readFloat32(bounds.buffer)).toEqual(new Array(2 * coefficientCount).fill(NaN));
    expect(await readUint32(validCount.buffer)).toEqual(
      completeCounts.map(count => Math.max(0, count - 1))
    );
    expect(await readUint32(validity.buffer)).toEqual(new Array(coefficientCount).fill(0));
    expect(await readUint32(iterationLimit.buffer)).toEqual([0]);

    drawInputs[1].buffer.write(scene.responses[1]);
    level.buffer.write(Float32Array.of(0));
    submitGraph(device, compiled);
    expect(await readFloat32(bounds.buffer)).toEqual(new Array(2 * coefficientCount).fill(NaN));
    expect(await readUint32(validCount.buffer)).toEqual(completeCounts);
    expect(await readUint32(validity.buffer)).toEqual(new Array(coefficientCount).fill(0));

    level.buffer.write(Float32Array.of(1));
    submitGraph(device, compiled);
    expectBounds(
      await readFloat32(bounds.buffer),
      getMGWRReselectionReferenceBounds(
        oracle.map(draw => draw.coefficients),
        1
      )
    );
    expect(await readUint32(validity.buffer)).toEqual(completeValidity);

    const switchResponse = createMGWRBetweenSweepResponse(scene);
    const switched = refitMGWRReselectionOnCPU(scene, switchResponse);
    expect(switched.bandwidthHistory.slice(0, 2)).toEqual([
      [4, 1],
      [1, 1]
    ]);
    drawInputs[2].buffer.write(switchResponse);
    level.buffer.write(Float32Array.of(0.5));
    submitGraph(device, compiled);
    const switchedBounds = await readFloat32(bounds.buffer);
    expectBounds(
      switchedBounds,
      getMGWRReselectionReferenceBounds(
        [oracle[0].coefficients, oracle[1].coefficients, switched.coefficients],
        0.5
      )
    );
    // Freezing the first sweep's [4, 1] would lower this endpoint by more than 0.6.
    expect(switchedBounds[1]).toBeCloseTo(5, 3);
    expect(await readUint32(validity.buffer)).toEqual(completeValidity);
  } finally {
    compiled.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

it('keeps every GPU draw on the original complete-case sample across replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMGWRMissingResponseScene();
  const {graph, buffers, input, output} = createReplayGraph(device);
  const rowCount = scene.mask.length;
  const coefficientCount = 2 * rowCount;
  const original = input('original', 'float32', scene.response);
  const first = input('first-draw', 'float32', scene.first);
  const second = input('second-draw', 'float32', scene.second);
  const bounds = output('bounds', 'float32x2', coefficientCount);
  const validity = output('validity', 'uint32', coefficientCount);
  const validCount = output('valid-count', 'uint32', coefficientCount);
  const iterationLimit = output('iteration-limit', 'uint32', 1);
  const codes = output('codes', 'uint32', rowCount);
  graph.add(
    new GPUMultiscaleGeographicallyWeightedRegression({
      positions: input('positions', 'float32x2', scene.positions).view,
      predictors: input('predictors', 'float32', scene.predictors).view,
      predictorCount: 1,
      response: original.view,
      mask: input('mask', 'uint32', scene.mask).view,
      parameters: input('parameters', 'float32', scene.parameters).view,
      kernel: 'bisquare',
      indexGridSize: [2, 1],
      maximumIterations: 8,
      bandwidthCandidates: input('candidates', 'float32', Float32Array.of(1, 1)).view,
      bandwidthCandidateCount: 1,
      bandwidthSelection: {criterion: 'AICc'},
      output: {
        coefficients: output('coefficients', 'float32', coefficientCount).view,
        fitted: output('fitted', 'float32', rowCount).view,
        status: {codes: codes.view, iterationCount: output('iterations', 'uint32', 1).view}
      },
      coefficientConfidenceInterval: {
        responses: [first.view, second.view],
        parameters: input('confidence', 'float32', Float32Array.of(1)).view,
        output: {
          bounds: bounds.view,
          validity: validity.view,
          validCount: validCount.view,
          status: {iterationLimitReached: iterationLimit.view}
        }
      }
    })
  );
  const compiled = graph.compile();
  const included = Array.from({length: coefficientCount}, (_, index) =>
    Number(index >= 2 && scene.mask[Math.floor(index / 2)] !== 0)
  );
  try {
    submitGraph(device, compiled);
    expect((await readUint32(codes.buffer)).slice(0, 2)).toEqual([1, 0]);
    expect(await readUint32(validCount.buffer)).toEqual(included.map(keep => 2 * keep));
    expect(await readUint32(validity.buffer)).toEqual(included);
    const complete = await readFloat32(bounds.buffer);
    expect(complete.slice(0, 4)).toEqual([NaN, NaN, NaN, NaN]);
    expect(complete.slice(4, 6)).toEqual([2, 4]);

    second.buffer.write(scene.incomplete);
    submitGraph(device, compiled);
    expect(await readUint32(validCount.buffer)).toEqual(included);
    expect(await readUint32(validity.buffer)).toEqual(new Array(coefficientCount).fill(0));
    expect(await readFloat32(bounds.buffer)).toEqual(new Array(2 * coefficientCount).fill(NaN));
    expect(await readUint32(iterationLimit.buffer)).toEqual([0]);

    // The missing response in the draw becomes irrelevant when the original fit excludes that row.
    const changedOriginal = scene.response.slice();
    changedOriginal[1] = NaN;
    original.buffer.write(changedOriginal);
    submitGraph(device, compiled);
    const changedSample = included.map((keep, index) => (index < 4 ? 0 : keep));
    expect(await readUint32(validCount.buffer)).toEqual(changedSample.map(keep => 2 * keep));
    expect(await readUint32(validity.buffer)).toEqual(changedSample);
    expect((await readFloat32(bounds.buffer)).slice(8, 10)).toEqual([2, 4]);
    expect(await readUint32(iterationLimit.buffer)).toEqual([0]);
  } finally {
    compiled.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});

for (const route of ['converged-golden', 'search-limit'] as const) {
  it(`MGWR mixed GPU and CPU operations publish coefficient intervals for ${route}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const goldenScene = createMGWRGoldenReselectionScene();
    const converged = route === 'converged-golden';
    const scene = converged ? goldenScene : createMGWRReselectionScene();
    // The two inner probes are below the between-site distance of 2. They tie as
    // within-site smoothers. The oracle compares that matrix to the upper probe's matrix.
    const oracle = goldenScene.responses.map(response =>
      refitMGWRReselectionOnCPU(goldenScene, response)
    );
    expect(
      oracle.every(
        draw =>
          draw.converged &&
          draw.bandwidthHistory.every(bandwidths =>
            bandwidths.every(bandwidth => bandwidth === goldenScene.upper)
          )
      )
    ).toBe(true);
    const expected = getMGWRReselectionReferenceBounds(
      oracle.map(draw => draw.coefficients),
      Math.fround(0.95)
    );
    const withinSite = goldenScene.responses.map(
      response =>
        refitMGWRReselectionOnCPU(goldenScene, response, {
          fixedBandwidths: [goldenScene.lower, goldenScene.lower]
        }).coefficients
    );
    const fixedBounds = getMGWRReselectionReferenceBounds(withinSite, Math.fround(0.95));
    expect(Math.abs(expected[0] - fixedBounds[0])).toBeGreaterThan(0.2);
    for (const Operation of [
      GPUMultiscaleGeographicallyWeightedRegressionOperation,
      CPUMultiscaleGeographicallyWeightedRegressionOperation
    ]) {
      const result = await runOperationGraph(device, {
        inputs: {
          positions: {format: 'float32x2', values: scene.positions},
          predictors: {format: 'float32', values: scene.predictors},
          mask: {format: 'uint32', values: scene.mask},
          parameters: {format: 'float32', values: scene.parameters},
          candidates: {format: 'float32', values: scene.bandwidthCandidates},
          first: {format: 'float32', values: scene.responses[0]},
          second: {format: 'float32', values: scene.responses[1]},
          third: {format: 'float32', values: scene.responses[2]}
        },
        operations: [
          new Operation({
            rowCount: scene.mask.length,
            predictorCount: 1,
            kernel: 'bisquare',
            maximumIterations: 8,
            positions: 'positions',
            predictors: 'predictors',
            response: 'first',
            mask: 'mask',
            parameters: 'parameters',
            bandwidthCandidates: 'candidates',
            bandwidthCandidateCount: 2,
            bandwidthSelection: {
              criterion: 'AICc',
              searchMethod: 'golden-section',
              maximumSearchIterations: 1
            },
            output: {
              coefficients: 'coefficients',
              fitted: 'fitted',
              selectedBandwidths: 'selected',
              status: {
                codes: 'codes',
                iterationCount: 'iterations',
                componentSearchIterationLimitReached: 'searchLimits'
              }
            },
            coefficientConfidenceInterval: {
              responses: ['first', 'second', 'third'],
              output: {
                bounds: 'bounds',
                validity: 'validity',
                validCount: 'validCount',
                status: {iterationLimitReached: 'hitLimit'}
              }
            }
          })
        ],
        outputs: ['bounds', 'validity', 'validCount', 'hitLimit', 'selected', 'searchLimits']
      });
      if (converged) {
        expectBounds(result['bounds'], expected);
        expect(Array.from(result['selected'])).toEqual([goldenScene.upper, goldenScene.upper]);
      } else {
        expect(Array.from(result['bounds']).every(Number.isNaN)).toBe(true);
        expect(result['searchLimits'][0]).toBe(1);
      }
      expect(Array.from(result['validity'])).toEqual(
        Array.from({length: 18}, (_, index) => Number(converged && index < 16))
      );
      expect(Array.from(result['validCount'])).toEqual(
        Array.from({length: 18}, (_, index) => (converged && index < 16 ? 3 : 0))
      );
      expect(Array.from(result['hitLimit'])).toEqual([Number(!converged)]);
    }
  });
}

it('keeps a strictly negative upper endpoint just below an integer type-7 rank', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMGWRReselectionScene();
  const rowCount = scene.mask.length;
  const responses = Array.from({length: 21}, (_, draw) => (draw < 19 ? 'negative' : 'zero'));
  for (const Operation of [
    GPUMultiscaleGeographicallyWeightedRegressionOperation,
    CPUMultiscaleGeographicallyWeightedRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: {format: 'float32x2', values: scene.positions},
        predictors: {format: 'float32', values: scene.predictors},
        mask: {format: 'uint32', values: scene.mask},
        parameters: {format: 'float32', values: Float32Array.of(1e-5, 1, 1)},
        candidates: {format: 'float32', values: Float32Array.of(1, 1)},
        level: {format: 'float32', values: Float32Array.of(0.9)},
        negative: {format: 'float32', values: new Float32Array(rowCount).fill(-1024)},
        zero: {format: 'float32', values: new Float32Array(rowCount)}
      },
      operations: [
        new Operation({
          rowCount,
          predictorCount: 1,
          kernel: 'bisquare',
          maximumIterations: 1,
          positions: 'positions',
          predictors: 'predictors',
          response: 'zero',
          mask: 'mask',
          parameters: 'parameters',
          bandwidthCandidates: 'candidates',
          bandwidthCandidateCount: 1,
          bandwidthSelection: {criterion: 'AICc'},
          output: {
            coefficients: 'coefficients',
            fitted: 'fitted',
            status: {codes: 'codes', iterationCount: 'iterations'}
          },
          coefficientConfidenceInterval: {
            responses,
            parameters: 'level',
            output: {
              bounds: 'bounds',
              validity: 'validity',
              validCount: 'validCount',
              status: {iterationLimitReached: 'hitLimit'}
            }
          }
        })
      ],
      outputs: ['bounds', 'validity', 'validCount', 'hitLimit']
    });
    // The stored confidence puts the upper rank at 19 - 2^-22, between -1024 and zero.
    expect(result['bounds'][0]).toBe(-1024);
    expect(result['bounds'][1]).toBe(-0.000244140625);
    expect(result['validity'][0]).toBe(1);
    expect(result['validCount'][0]).toBe(21);
    expect(Array.from(result['hitLimit'])).toEqual([0]);
  }
});

for (const oddColumnCount of [false, true]) {
  it(
    oddColumnCount
      ? 'captures the gated surface after early convergence with three design columns'
      : 'aggregates the refit budget flag and clears it when only the limited draw is replaced',
    async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const scene = createMGWRReselectionScene();
      const {graph, buffers, input, output} = createReplayGraph(device);
      const rowCount = scene.mask.length;
      const predictorCount = oddColumnCount ? 2 : 1;
      const columnCount = predictorCount + 1;
      const coefficientCount = rowCount * columnCount;
      const secondPredictor = (row: number) => (row % 2 === 0 ? 1 : -1);
      const predictors = oddColumnCount
        ? Float32Array.from({length: rowCount * 2}, (_, index) => {
            const row = Math.floor(index / 2);
            return index % 2 === 0 ? scene.predictors[row] - 0.125 : secondPredictor(row);
          })
        : scene.predictors;
      const changingResponse = oddColumnCount
        ? Float32Array.from(
            {length: rowCount},
            (_, row) => (row < 4 ? 0.25 : -0.25) * secondPredictor(row)
          )
        : scene.responses[0];
      const original = input('original', 'float32', new Float32Array(rowCount));
      const first = input(
        'first-draw',
        'float32',
        new Float32Array(rowCount).fill(oddColumnCount ? 0 : 1)
      );
      const second = input('second-draw', 'float32', changingResponse);
      const bounds = output('bounds', 'float32x2', coefficientCount);
      const validity = output('validity', 'uint32', coefficientCount);
      const validCount = output('valid-count', 'uint32', coefficientCount);
      const iterationLimit = output('iteration-limit', 'uint32', 1);
      const codes = output('codes', 'uint32', rowCount);
      const iterations = output('iterations', 'uint32', 1);
      const parameters = new Float32Array(columnCount + 1).fill(1);
      parameters[0] = oddColumnCount ? 0.5 : 1e-5;
      graph.add(
        new GPUMultiscaleGeographicallyWeightedRegression({
          positions: input('positions', 'float32x2', scene.positions).view,
          predictors: input('predictors', 'float32', predictors).view,
          predictorCount,
          response: original.view,
          mask: input('mask', 'uint32', scene.mask).view,
          parameters: input('parameters', 'float32', parameters).view,
          kernel: 'bisquare',
          maximumIterations: oddColumnCount ? 2 : 1,
          bandwidthCandidates: input('candidates', 'float32', new Float32Array(columnCount).fill(1))
            .view,
          bandwidthCandidateCount: 1,
          bandwidthSelection: {criterion: 'AICc'},
          output: {
            coefficients: output('coefficient', 'float32', coefficientCount).view,
            fitted: output('fitted', 'float32', rowCount).view,
            status: {codes: codes.view, iterationCount: iterations.view}
          },
          coefficientConfidenceInterval: {
            responses: [first.view, second.view],
            parameters: input('confidence', 'float32', Float32Array.of(1)).view,
            output: {
              bounds: bounds.view,
              validity: validity.view,
              validCount: validCount.view,
              status: {iterationLimitReached: iterationLimit.view}
            }
          }
        })
      );
      const compiled = graph.compile();
      const included = Array.from(
        {length: coefficientCount},
        (_, index) => scene.mask[Math.floor(index / columnCount)]
      );
      try {
        submitGraph(device, compiled);
        expect(await readUint32(codes.buffer)).toEqual(
          Array.from(scene.mask, keep => (keep ? 0 : 1))
        );
        expect(await readUint32(iterations.buffer)).toEqual([1]);
        if (oddColumnCount) {
          expect(await readUint32(iterationLimit.buffer)).toEqual([0]);
          expect(await readUint32(validCount.buffer)).toEqual(included.map(keep => 2 * keep));
          expect(await readUint32(validity.buffer)).toEqual(included);
          const values = await readFloat32(bounds.buffer);
          // The third component changes by 0.25 in the first (and only active) sweep.
          // The budget parity points at the surface from just before that component updated.
          expect(values.slice(4, 6)).toEqual([0, 0.25]);
          expect(values.slice(28, 30)).toEqual([-0.25, 0]);
        } else {
          expect(await readUint32(iterationLimit.buffer)).toEqual([1]);
          expect(await readUint32(validCount.buffer)).toEqual(included);
          expect(await readUint32(validity.buffer)).toEqual(new Array(coefficientCount).fill(0));
          expect(await readFloat32(bounds.buffer)).toEqual(
            new Array(2 * coefficientCount).fill(NaN)
          );

          second.buffer.write(new Float32Array(rowCount).fill(2));
          submitGraph(device, compiled);
          expect(await readUint32(iterationLimit.buffer)).toEqual([0]);
          expect(await readUint32(validCount.buffer)).toEqual(included.map(keep => 2 * keep));
          expect(await readUint32(validity.buffer)).toEqual(included);
          expect((await readFloat32(bounds.buffer)).slice(0, 4)).toEqual([1, 2, 0, 0]);
        }
      } finally {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    }
  );
}
