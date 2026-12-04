// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUGeometryMeasures} from '../../../src/gpu-spatial-analysis/geometry-measures/gpu-geometry-measures';
import {
  getGPUSpatialBlockRangeParameterValues,
  GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-range-parameters';
import {CPUSpatialCrossValidationOperation} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {GPUSpatialCrossValidatedOLS} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validated-ols';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  enumerateBlockRings,
  POLYGON_BLOCKS,
  POLYGON_FOLDS,
  POLYGON_PREDICTIONS,
  POLYGON_RANGE_SEARCH,
  POLYGON_SAMPLES,
  POLYGON_WINNING_RANGE
} from './spatial-block-polygon-oracle';

const FOLD_OUTPUT = {
  folds: 'folds',
  training: 'training',
  testing: 'testing',
  counts: 'counts',
  status: 'status'
};
const POLYGON_STATUS = {
  count: 'polygonCount',
  requiredCount: 'requiredPolygonCount',
  overflow: 'polygonOverflow',
  complete: 'polygonsComplete',
  unresolvedCount: 'unresolvedPolygonCount'
};
const POLYGON_OFFSETS = {
  featureOffsets: 'polygonFeatureOffsets',
  polygonOffsets: 'polygonPolygonOffsets',
  ringOffsets: 'polygonRingOffsets'
} as const;
const POLYGON_OUTPUT = {
  geometry: {kind: 'polygons', positions: 'polygonPositions', ...POLYGON_OFFSETS},
  sourceFeatureRows: 'polygonSources',
  foldIds: 'polygonFolds',
  status: POLYGON_STATUS
} as const;
const FOLD_OUTPUT_NAMES = [...Object.values(FOLD_OUTPUT), 'diagnostics'];
const RESULT_NAMES = [
  ...FOLD_OUTPUT_NAMES,
  POLYGON_OUTPUT.geometry.positions,
  POLYGON_OUTPUT.sourceFeatureRows,
  POLYGON_OUTPUT.foldIds,
  ...Object.values(POLYGON_OFFSETS),
  ...Object.values(POLYGON_STATUS)
];

it.each([
  {name: 'interior winner', range: POLYGON_WINNING_RANGE, folds: POLYGON_FOLDS, capacity: 4},
  {name: 'exact edges and overflow', range: 1, folds: [0, 0, 1, 1], capacity: 2}
])('publishes occupied square rings for $name in both operation forms', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    positions: {format: 'float32x2', values: POLYGON_SAMPLES},
    blocks: {format: 'uint32', values: POLYGON_BLOCKS},
    predictions: {format: 'float32x2', values: POLYGON_PREDICTIONS}
  } satisfies Record<string, OperationGraphInput>;
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    predictionPositions: 'predictions',
    predictionRowCount: 4,
    rangeSearch: fixture.range === 1 ? {minimumRange: 1, maximumRange: 1} : POLYGON_RANGE_SEARCH,
    diagnostics: 'diagnostics'
  } as const;
  const props = {
    rowCount: 4,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    output: FOLD_OUTPUT,
    design
  } satisfies SpatialCrossValidationOperationProps;
  const baseline = await runOperationGraph(device, {
    inputs,
    outputs: FOLD_OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  const expected = enumerateBlockRings(POLYGON_SAMPLES, fixture.range, fixture.folds);
  const emitted = expected.slice(0, fixture.capacity);
  for (const Operation of [
    GPUSpatialCrossValidationOperation,
    CPUSpatialCrossValidationOperation
  ]) {
    const operation = new Operation({
      ...props,
      design: {...design, polygons: {...POLYGON_OUTPUT, capacity: fixture.capacity}}
    });
    const result = await runOperationGraph(device, {
      inputs,
      outputs: RESULT_NAMES,
      operations: [operation]
    });
    expect(Array.from(result['folds'])).toEqual(fixture.folds);
    expect(result['diagnostics'][3]).toBe(fixture.range);
    expect(result['diagnostics'][4]).toBe(1);
    expect(result['diagnostics'][5]).toBeCloseTo(1 / 70, 7);
    for (const name of Object.values(FOLD_OUTPUT)) expect(result[name]).toEqual(baseline[name]);
    expect(result['diagnostics'][0]).toBe(baseline['diagnostics'][0]);
    expect(result['diagnostics'][1]).toBe(baseline['diagnostics'][1]);
    expect(result['diagnostics'][2]).toBeCloseTo(baseline['diagnostics'][2], 6);
    expect(Array.from(result['polygonPositions'].slice(0, emitted.length * 10))).toEqual(
      emitted.flatMap(ring => ring.vertices)
    );
    expect(Array.from(result['polygonSources'].slice(0, emitted.length))).toEqual(
      emitted.map(ring => ring.source)
    );
    expect(Array.from(result['polygonFolds'].slice(0, emitted.length))).toEqual(
      emitted.map(ring => ring.fold)
    );
    const offsets = Array.from({length: fixture.capacity + 1}, (_, index) =>
      Math.min(index, emitted.length)
    );
    expect(Array.from(result['polygonFeatureOffsets'])).toEqual(offsets);
    expect(Array.from(result['polygonPolygonOffsets'])).toEqual(offsets);
    expect(Array.from(result['polygonRingOffsets'])).toEqual(offsets.map(offset => 5 * offset));
    expect(Object.values(POLYGON_STATUS).map(name => result[name][0])).toEqual([
      emitted.length,
      expected.length,
      Number(emitted.length < expected.length),
      Number(emitted.length === expected.length),
      0
    ]);
  }
});

it('reports collapsed float32 rings while preserving a valid design on both forms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Translate the constant axis only. Its float32 spacing is 128 at 2^30 and a unit shell
  // collapses on that axis even though the along-line distances and cells are still well defined.
  const translate = (values: Float32Array) =>
    values.map((value, index) => (index % 2 ? value : 2 ** 30));
  const inputs = {
    positions: {format: 'float32x2', values: translate(POLYGON_SAMPLES)},
    blocks: {format: 'uint32', values: POLYGON_BLOCKS},
    predictions: {format: 'float32x2', values: translate(POLYGON_PREDICTIONS)}
  } satisfies Record<string, OperationGraphInput>;
  const props = {
    rowCount: 4,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    output: FOLD_OUTPUT,
    design: {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: 'predictions',
      predictionRowCount: 4,
      rangeSearch: {minimumRange: 1, maximumRange: 1},
      diagnostics: 'diagnostics',
      polygons: {...POLYGON_OUTPUT, capacity: 2}
    }
  } satisfies SpatialCrossValidationOperationProps;
  for (const Operation of [
    GPUSpatialCrossValidationOperation,
    CPUSpatialCrossValidationOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      outputs: RESULT_NAMES,
      operations: [new Operation(props)]
    });
    expect(Array.from(result['folds'])).toEqual([0, 0, 1, 1]);
    expect(Array.from(result['diagnostics'].slice(0, 4))).toEqual([0, 1, 6.5, 1]);
    expect(Object.values(POLYGON_STATUS).map(name => result[name][0])).toEqual([0, 0, 0, 0, 4]);
  }
});

it.each([
  {name: 'owns the cell', members: [-1 - 2 ** -23, -0.75]},
  {name: 'follows the owner', members: [-0.75, -1 - 2 ** -23]}
])('omits a GPU shell when a member outside its west edge $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    positions: {
      format: 'float32x2',
      values: Float32Array.of(-9, 0, -8.75, 0, fixture.members[0], 0, fixture.members[1], 0)
    },
    blocks: {format: 'uint32', values: POLYGON_BLOCKS},
    predictions: {format: 'float32x2', values: Float32Array.of(10, 0, 11, 0, 12, 0, 13, 0)}
  } satisfies Record<string, OperationGraphInput>;
  const props = {
    rowCount: 4,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    output: FOLD_OUTPUT,
    design: {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: 'predictions',
      predictionRowCount: 4,
      rangeSearch: {minimumRange: 1, maximumRange: 1},
      diagnostics: 'diagnostics'
    }
  } satisfies SpatialCrossValidationOperationProps;
  const baseline = await runOperationGraph(device, {
    inputs,
    outputs: FOLD_OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  const result = await runOperationGraph(device, {
    inputs,
    outputs: RESULT_NAMES,
    operations: [
      new GPUSpatialCrossValidationOperation({
        ...props,
        design: {...props.design, polygons: {...POLYGON_OUTPUT, capacity: 4}}
      })
    ]
  });
  // Subtracting -9 rounds the offending sample's offset up to 8, placing it in
  // the cell that starts at -1. The fold search continues to use that cell.
  for (const name of FOLD_OUTPUT_NAMES) expect(result[name]).toEqual(baseline[name]);
  expect(Array.from(result['folds'])).toEqual([0, 0, 1, 1]);
  expect(result['diagnostics'][3]).toBe(1);
  expect(result['diagnostics'][5]).toBeCloseTo(1 / 70, 7);
  expect(Array.from(result['polygonSources'])).toEqual([0, 0xffffffff, 0xffffffff, 0xffffffff]);
  expect(Array.from(result['polygonPositions'].slice(0, 10))).toEqual([
    -9, 0, -8, 0, -8, 1, -9, 1, -9, 0
  ]);
  expect(Array.from(result['polygonRingOffsets'])).toEqual([0, 5, 5, 5, 5]);
  expect(Object.values(POLYGON_STATUS).map(name => result[name][0])).toEqual([1, 1, 0, 0, 1]);
});

it('composes with OLS and rewrites geometry status on fallback and invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const ownedBuffers: ReturnType<typeof createOutputBuffer>[] = [];
  const input = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length: number
  ) => {
    const buffer = createInputBuffer(device, values);
    ownedBuffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const output = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length * (format === 'float32x2' ? 2 : 1));
    ownedBuffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const sampleX = Float32Array.of(0, 1, 2, 10, 11, 12);
    const samples = Float32Array.of(0, 0, 1, 0, 2, 0, 10, 0, 11, 0, 12, 0);
    const predictions = input(
      'predictions',
      'float32x2',
      Float32Array.of(-8, 0, -9, 0, -10, 0, 20, 0, 21, 0, 22, 0),
      6
    );
    const parameters = input(
      'range-parameters',
      'uint32',
      getGPUSpatialBlockRangeParameterValues({minimumRange: 5, maximumRange: 5}, 6),
      GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH
    );
    const mask = input('mask', 'uint32', Uint32Array.of(1, 1, 1, 1, 1, 1), 6);
    const folds = output('folds', 'uint32', 6);
    const diagnostics = output('diagnostics', 'float32', 6);
    const coefficients = output('coefficients', 'float32', 4);
    const fitted = output('fitted', 'float32', 12);
    const fitStatus = output('fit-status', 'uint32', 2);
    const positions = output('ring-positions', 'float32x2', 20);
    const featureOffsets = output('feature-offsets', 'uint32', 5);
    const polygonOffsets = output('polygon-offsets', 'uint32', 5);
    const ringOffsets = output('ring-offsets', 'uint32', 5);
    const sourceFeatureRows = output('ring-sources', 'uint32', 4);
    const foldIds = output('ring-folds', 'uint32', 4);
    const areas = output('areas', 'float32', 4);
    const polygonGeometry = {
      kind: 'polygons',
      positions: positions.view,
      featureOffsets: featureOffsets.view,
      polygonOffsets: polygonOffsets.view,
      ringOffsets: ringOffsets.view
    } as const;
    const count = output('ring-count', 'uint32', 1);
    const requiredCount = output('ring-required-count', 'uint32', 1);
    const overflow = output('ring-overflow', 'uint32', 1);
    const complete = output('ring-complete', 'uint32', 1);
    const unresolvedCount = output('ring-unresolved-count', 'uint32', 1);
    const producer = new GPUSpatialCrossValidatedOLS({
      predictors: input('predictors', 'float32', sampleX, 6).view,
      predictorCount: 1,
      // Each spatial block follows its own line, giving different training-only fits.
      response: input('response', 'float32', Float32Array.of(1, 3, 5, 10, 7, 4), 6).view,
      folds: {
        positions: input('positions', 'float32x2', samples, 6).view,
        blocks: input('blocks', 'uint32', new Uint32Array(6), 6).view,
        mask: mask.view,
        foldCount: 2,
        seed: 0,
        design: {
          mode: 'knndm',
          candidateMethod: 'continuous-range',
          predictionPositions: predictions.view,
          rangeSearch: {minimumRange: 5, maximumRange: 5},
          parameters: parameters.view,
          diagnostics: diagnostics.view,
          polygons: {
            capacity: 4,
            geometry: polygonGeometry,
            sourceFeatureRows: sourceFeatureRows.view,
            foldIds: foldIds.view,
            status: {
              count: count.view,
              requiredCount: requiredCount.view,
              overflow: overflow.view,
              complete: complete.view,
              unresolvedCount: unresolvedCount.view
            }
          }
        },
        output: {
          folds: folds.view,
          training: output('training', 'uint32', 12).view,
          testing: output('testing', 'uint32', 12).view,
          counts: output('counts', 'uint32', 6).view,
          status: output('fold-status', 'uint32', 2).view
        }
      },
      output: {
        coefficients: coefficients.view,
        predictions: fitted.view,
        fitStatus: fitStatus.view,
        metrics: output('metrics', 'float32', 12).view,
        metricStatus: output('metric-status', 'uint32', 2).view
      }
    });
    graph.add(producer);
    graph.add(
      new GPUGeometryMeasures({
        ...polygonGeometry,
        geometryType: 'polygons',
        output: {areas: areas.view}
      })
    );
    const compiled = graph.compile();
    const readStatus = async () =>
      (
        await Promise.all(
          [count, requiredCount, overflow, complete, unresolvedCount].map(port =>
            readUint32(port.buffer)
          )
        )
      ).flat();
    try {
      submitGraph(device, compiled, undefined);
      const expectedFolds = [0, 0, 0, 1, 1, 1];
      const expected = enumerateBlockRings(samples, 5, expectedFolds);
      expect(await readUint32(folds.buffer)).toEqual(expectedFolds);
      expect(await readFloat32(positions.buffer, 20)).toEqual(
        expected.flatMap(ring => ring.vertices)
      );
      expect(await readUint32(sourceFeatureRows.buffer)).toEqual([0, 3, 0xffffffff, 0xffffffff]);
      expect(await readUint32(foldIds.buffer)).toEqual([0, 1, 0xffffffff, 0xffffffff]);
      expect(await readUint32(featureOffsets.buffer)).toEqual([0, 1, 2, 2, 2]);
      expect(await readUint32(polygonOffsets.buffer)).toEqual([0, 1, 2, 2, 2]);
      expect(await readUint32(ringOffsets.buffer)).toEqual([0, 5, 10, 10, 10]);
      expect(await readFloat32(areas.buffer)).toEqual([25, 25, 0, 0]);
      expect(await readStatus()).toEqual([2, 2, 0, 1, 0]);
      expect(await readUint32(fitStatus.buffer)).toEqual([0, 0]);
      expectRowsClose(await readFloat32(coefficients.buffer), [40, -3, 1, 2]);
      expectRowsClose(
        await readFloat32(fitted.buffer),
        [40, 37, 34, 10, 7, 4, 1, 3, 5, 21, 23, 25]
      );

      parameters.buffer.write(
        getGPUSpatialBlockRangeParameterValues({minimumRange: 7, maximumRange: 7}, 6)
      );
      submitGraph(device, compiled, undefined);
      expect((await readFloat32(diagnostics.buffer))[3]).toBe(7);
      expect(await readUint32(folds.buffer)).toEqual(expectedFolds);
      expect(await readFloat32(positions.buffer, 20)).toEqual(
        enumerateBlockRings(samples, 7, expectedFolds).flatMap(ring => ring.vertices)
      );
      expect(await readFloat32(areas.buffer)).toEqual([49, 49, 0, 0]);
      expect(await readStatus()).toEqual([2, 2, 0, 1, 0]);

      predictions.buffer.write(samples);
      submitGraph(device, compiled, undefined);
      expect(await readStatus()).toEqual([0, 0, 0, 1, 0]);
      expect(await readUint32(sourceFeatureRows.buffer)).toEqual(Array(4).fill(0xffffffff));
      expect(await readUint32(foldIds.buffer)).toEqual(Array(4).fill(0xffffffff));
      for (const offsets of [featureOffsets, polygonOffsets, ringOffsets]) {
        expect(await readUint32(offsets.buffer)).toEqual([0, 0, 0, 0, 0]);
      }
      expect(await readFloat32(areas.buffer)).toEqual([0, 0, 0, 0]);
      const randomDesign = await readFloat32(diagnostics.buffer);
      expect(randomDesign.slice(0, 2)).toEqual([0, 0]);
      expect(randomDesign[3]).toBeNaN();
      expect(randomDesign.slice(4)).toEqual([0, 1]);
      // Seed zero ranks rows [5, 3, 1, 4, 2, 0]. The training subsets become
      // [0, 3, 4] and [1, 2, 5]. Their slopes and intercepts use the same denominator 222.
      expect(await readUint32(folds.buffer)).toEqual([1, 0, 0, 1, 1, 0]);
      expect(await readUint32(fitStatus.buffer)).toEqual([0, 0]);
      expectRowsClose(
        await readFloat32(coefficients.buffer),
        [261, 153, 873, 3].map(value => value / 222)
      );
      expectRowsClose(
        await readFloat32(fitted.buffer),
        [261, 414, 567, 1791, 1944, 2097, 873, 876, 879, 903, 906, 909].map(value => value / 222)
      );

      mask.buffer.write(Uint32Array.of(1, 0, 1, 1, 1, 1));
      submitGraph(device, compiled, undefined);
      expect(await readStatus()).toEqual([0, 0, 0, 0, 0]);
      expect(await readUint32(folds.buffer)).toEqual(Array(6).fill(0xffffffff));
      expect(await readUint32(fitStatus.buffer)).toEqual([2, 2]);
      expect(await readFloat32(coefficients.buffer)).toEqual(Array(4).fill(NaN));
      expect(await readFloat32(fitted.buffer)).toEqual(Array(12).fill(NaN));
      expect(await readFloat32(areas.buffer)).toEqual([0, 0, 0, 0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    ownedBuffers.forEach(buffer => buffer.destroy());
  }
});

function expectRowsClose(actual: number[], expected: number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(2e-5);
  }
}
