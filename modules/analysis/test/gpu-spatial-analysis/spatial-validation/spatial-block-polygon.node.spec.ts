// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPUSpatialBlockPolygonOutput} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-polygon-parameters';
import {
  computeSpatialCrossValidationOnCPU,
  CPUSpatialCrossValidationOperation
} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  enumerateBlockRings,
  POLYGON_BLOCKS,
  POLYGON_FOLDS,
  POLYGON_PREDICTIONS,
  POLYGON_RANGE_SEARCH,
  POLYGON_SAMPLES,
  POLYGON_WINNING_RANGE
} from './spatial-block-polygon-oracle';
import {getReferenceRangeObjective} from './spatial-block-range-oracle';

it('matches the independent occupied-cell census and preserves the winning design', () => {
  const input = {
    positions: POLYGON_SAMPLES,
    blocks: POLYGON_BLOCKS,
    predictionPositions: POLYGON_PREDICTIONS
  };
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    rangeSearch: POLYGON_RANGE_SEARCH
  } as const;
  const baseline = computeSpatialCrossValidationOnCPU(input, {foldCount: 2, design});
  const {polygons, ...result} = computeSpatialCrossValidationOnCPU(input, {
    foldCount: 2,
    design: {...design, polygons: {capacity: 2}}
  });
  expect(result).toEqual(baseline);
  expect(Array.from(result.folds)).toEqual(POLYGON_FOLDS);
  expect(Array.from(result.diagnostics!)).toEqual([
    0,
    5,
    0,
    POLYGON_WINNING_RANGE,
    1,
    Math.fround(1 / 70)
  ]);
  const expected = enumerateBlockRings(POLYGON_SAMPLES, POLYGON_WINNING_RANGE, POLYGON_FOLDS);
  expect(expected[0]).toEqual({
    source: 0,
    fold: 1,
    vertices: [-7, -0.25, -2.25, -0.25, -2.25, 4.5, -7, 4.5, -7, -0.25]
  });
  expect(Array.from(polygons!.sourceFeatureRows)).toEqual([0, 1]);
  expect(Array.from(polygons!.foldIds)).toEqual([1, 0]);
  expect(Array.from(polygons!.geometry.positions)).toEqual(expected.flatMap(ring => ring.vertices));
  expect(polygons!.geometry.featureOffsets).toEqual(Uint32Array.of(0, 1, 2));
  expect(polygons!.geometry.polygonOffsets).toEqual(Uint32Array.of(0, 1, 2));
  expect(polygons!.geometry.ringOffsets).toEqual(Uint32Array.of(0, 5, 10));
  expect(polygons!.status.complete).toEqual(Uint32Array.of(1));
});

it('enumerates half-open cells and drops whole rings from the end of the compact output', () => {
  const expected = enumerateBlockRings(POLYGON_SAMPLES, 1, [0, 0, 1, 1]);
  expect(expected.map(ring => ring.vertices[1])).toEqual([3, -5, 4, -4]);
  const {polygons} = computeSpatialCrossValidationOnCPU(
    {positions: POLYGON_SAMPLES, blocks: POLYGON_BLOCKS, predictionPositions: POLYGON_PREDICTIONS},
    {
      foldCount: 2,
      design: {
        mode: 'knndm',
        candidateMethod: 'continuous-range',
        rangeSearch: {minimumRange: 1, maximumRange: 1},
        polygons: {capacity: 1}
      }
    }
  );
  expect(Array.from(polygons!.geometry.positions)).toEqual(expected[0].vertices);
  expect(polygons!.status).toEqual({
    count: Uint32Array.of(1),
    requiredCount: Uint32Array.of(4),
    overflow: Uint32Array.of(1),
    complete: Uint32Array.of(0),
    unresolvedCount: Uint32Array.of(0)
  });
});

it('omits a CPU shell when rounding places a non-owner member on its exclusive east edge', () => {
  const range = 0.25 + 2 ** -25;
  const input = {
    positions: Float32Array.of(1, 0, 1.25, 0, 2.125, 0, 2.1875, 0),
    blocks: POLYGON_BLOCKS,
    predictionPositions: Float32Array.of(10, 0, 11, 0, 12, 0, 13, 0)
  };
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    rangeSearch: {minimumRange: range, maximumRange: range}
  } as const;
  const baseline = computeSpatialCrossValidationOnCPU(input, {foldCount: 2, design});
  const {polygons, ...result} = computeSpatialCrossValidationOnCPU(input, {
    foldCount: 2,
    design: {...design, polygons: {capacity: 4}}
  });
  // Cell zero extends strictly beyond 1.25 before its upper bound rounds down to 1.25.
  expect(1 + range).toBeGreaterThan(1.25);
  expect(Math.fround(1 + range)).toBe(1.25);
  expect(result).toEqual(baseline);
  expect(result.folds).toEqual(Uint32Array.of(0, 0, 1, 1));
  expect(result.diagnostics![3]).toBe(range);
  expect(polygons!.sourceFeatureRows).toEqual(
    Uint32Array.of(2, 0xffffffff, 0xffffffff, 0xffffffff)
  );
  expect(polygons!.geometry.ringOffsets).toEqual(Uint32Array.of(0, 5, 5, 5, 5));
  expect(polygons!.status).toEqual({
    count: Uint32Array.of(1),
    requiredCount: Uint32Array.of(1),
    overflow: Uint32Array.of(0),
    complete: Uint32Array.of(0),
    unresolvedCount: Uint32Array.of(1)
  });
});

it('validates and snapshots direct polygon output ports before declaring commands', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let ordinal = 0;
    const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
      format: Format,
      length: number
    ) => createTransientView(graph, `block-rings-test-${ordinal++}`, format, length);
    const polygons: GPUSpatialBlockPolygonOutput = {
      capacity: 2,
      geometry: {
        kind: 'polygons',
        positions: view('float32x2', 10),
        featureOffsets: view('uint32', 3),
        polygonOffsets: view('uint32', 3),
        ringOffsets: view('uint32', 3)
      },
      sourceFeatureRows: view('uint32', 2),
      foldIds: view('uint32', 2),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        complete: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      }
    };
    const design = {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: view('float32x2', 4),
      rangeSearch: POLYGON_RANGE_SEARCH,
      polygons
    } as const;
    const props = {
      id: 'block-rings',
      positions: view('float32x2', 4),
      blocks: view('uint32', 4),
      mask: view('uint32', 4),
      foldCount: 2,
      design,
      output: {
        folds: view('uint32', 4),
        training: view('uint32', 8),
        testing: view('uint32', 8),
        counts: view('uint32', 6),
        status: view('uint32', 2)
      }
    };
    for (const [output, message] of [
      [{...polygons, capacity: 0}, 'design.polygons.capacity must be an integer in [1, 4]'],
      [{...polygons, capacity: 5}, 'design.polygons.capacity must be an integer in [1, 4]'],
      [
        {...polygons, geometry: {...polygons.geometry, positions: view('float32x2', 9)}},
        'design.polygons.geometry.positions must have 10 rows'
      ],
      [
        {
          ...polygons,
          geometry: {
            ...polygons.geometry,
            positions: view(
              'uint32',
              10
            ) as unknown as GPUSpatialBlockPolygonOutput['geometry']['positions']
          }
        },
        'design.polygons.geometry.positions must be packed, uint32-aligned float32x2 GPU data'
      ],
      ...(['featureOffsets', 'polygonOffsets', 'ringOffsets'] as const).map(
        field =>
          [
            {...polygons, geometry: {...polygons.geometry, [field]: view('uint32', 2)}},
            `design.polygons.geometry.${field} must have 3 rows`
          ] as const
      ),
      [
        {...polygons, sourceFeatureRows: view('uint32', 1)},
        'design.polygons.sourceFeatureRows must have 2 rows'
      ],
      [{...polygons, foldIds: view('uint32', 1)}, 'design.polygons.foldIds must have 2 rows'],
      [
        {
          ...polygons,
          status: undefined as unknown as GPUSpatialBlockPolygonOutput['status']
        },
        'design.polygons.status must supply five uint32 scalars'
      ],
      [
        {
          ...polygons,
          status: {
            ...polygons.status,
            count: undefined as unknown as GPUSpatialBlockPolygonOutput['status']['count']
          }
        },
        'design.polygons.status.count must supply a packed uint32 view'
      ],
      [
        {...polygons, status: {...polygons.status, count: view('uint32', 2)}},
        'design.polygons.status.count must have 1 rows'
      ],
      // Pass an extra field from an existing status object to exercise runtime validation.
      [
        {
          ...polygons,
          status: Object.assign({...polygons.status}, {invalidCount: view('uint32', 1)})
        },
        'design.polygons.status.invalidCount'
      ],
      [
        {...polygons, foldIds: polygons.sourceFeatureRows},
        'design.polygons.sourceFeatureRows and design.polygons.foldIds logical writable byte ranges must not overlap'
      ]
    ] as const) {
      expect(
        () => new GPUSpatialCrossValidation({...props, design: {...design, polygons: output}})
      ).toThrow(`block-rings ${message}`);
    }
    const aliased = graph.createDataView(props.positions.buffer, {format: 'uint32', length: 2});
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, polygons: {...polygons, foldIds: aliased}}
        })
    ).toThrow(
      'block-rings outputs must not share buffers with inputs: design.polygons.foldIds conflicts with positions'
    );
    expect(
      () =>
        new GPUSpatialCrossValidation({
          ...props,
          design: {...design, candidateMethod: 'lloyd'}
        })
    ).toThrow('block-rings design.polygons requires design.candidateMethod continuous-range');

    const producer = new GPUSpatialCrossValidation(props);
    const originalCount = polygons.status.count;
    const originalOffsets = polygons.geometry.ringOffsets;
    polygons.capacity = 0;
    polygons.status.count = view('uint32', 2);
    polygons.geometry.ringOffsets = view('uint32', 1);
    const snapshot = producer.props.design;
    expect(snapshot?.mode === 'knndm' && snapshot.polygons?.status.count).toBe(originalCount);
    expect(snapshot?.mode === 'knndm' && snapshot.polygons?.geometry.ringOffsets).toBe(
      originalOffsets
    );
    const kernels = getGPUCommandNodeKernelSources(producer.getCommandNodes(graph));
    const search = kernels.find(kernel => kernel.source.includes('fn assignRangeFolds'))?.source;
    expect(search).toContain('bestCells = candidateCells; bestOwners = candidateOwners;');
    expect(search).toContain('select(4294967295u, bestFolds[row], bestOwners[row] == row)');
    const geometry = kernels.find(kernel => kernel.source.includes('fn writeVertex'))?.source;
    expect(geometry).toContain('if (success && isFiniteBits(range) && range > 0.0)');
    expect(geometry).toContain('if (slot >= 2u) { continue; }');
    expect(geometry).toContain('!all(point >= lower) || !all(point < upper)');

    createTransientView(graph, 'collision-cv-internal-range-polygon-scratch', 'uint32', 1);
    graph.add(new GPUSpatialCrossValidation({...producer.props, id: 'collision-cv'}));
    expect(() =>
      createTransientView(graph, 'collision-cv-internal-range-polygon-scratch-1', 'uint32', 1)
    ).toThrow('already in use');
    expect(() =>
      graph.add(
        new GPUSpatialCrossValidation({
          ...props,
          id: 'without-polygons',
          design: {...design, polygons: undefined}
        })
      )
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('distinguishes an empty seeded fallback from a search with no feasible partition', () => {
  const input = {positions: POLYGON_SAMPLES, blocks: POLYGON_BLOCKS};
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    rangeSearch: {minimumRange: 100, maximumRange: 100},
    polygons: {capacity: 2}
  } as const;
  const fallback = computeSpatialCrossValidationOnCPU(
    {...input, predictionPositions: POLYGON_SAMPLES},
    {foldCount: 2, seed: 7, design}
  );
  const seeded = computeSpatialCrossValidationOnCPU(
    {...input, blocks: Uint32Array.of(0, 1, 2, 3)},
    {foldCount: 2, seed: 7}
  );
  expect(fallback.folds).toEqual(seeded.folds);
  const objective = getReferenceRangeObjective(POLYGON_SAMPLES, POLYGON_SAMPLES, seeded.folds);
  expect(Array.from(fallback.diagnostics!)).toEqual([0, 0, objective, NaN, 0, 1]);
  expect(fallback.polygons!.status.count).toEqual(Uint32Array.of(0));
  expect(fallback.polygons!.status.complete).toEqual(Uint32Array.of(1));
  expect(fallback.polygons!.sourceFeatureRows).toEqual(Uint32Array.of(0xffffffff, 0xffffffff));
  expect(fallback.polygons!.geometry.ringOffsets).toEqual(Uint32Array.of(0, 0, 0));

  const failed = computeSpatialCrossValidationOnCPU(
    {...input, predictionPositions: POLYGON_PREDICTIONS},
    {foldCount: 2, design}
  );
  expect(Array.from(failed.diagnostics!.slice(0, 4))).toEqual([2, 1, NaN, NaN]);
  expect(failed.polygons!.status.count).toEqual(Uint32Array.of(0));
  expect(failed.polygons!.status.complete).toEqual(Uint32Array.of(0));
});

it('refuses a polygon capacity or duplicate polygon value before lowering either named form', () => {
  const design = {
    mode: 'knndm',
    candidateMethod: 'continuous-range',
    predictionPositions: 'predictions',
    predictionRowCount: 4,
    rangeSearch: POLYGON_RANGE_SEARCH,
    polygons: {
      capacity: 2,
      geometry: {
        kind: 'polygons',
        positions: 'ring-vertices',
        featureOffsets: 'feature-offsets',
        polygonOffsets: 'polygon-offsets',
        ringOffsets: 'ring-offsets'
      },
      sourceFeatureRows: 'ring-source-rows',
      foldIds: 'ring-folds',
      status: {
        count: 'ring-count',
        requiredCount: 'required-rings',
        overflow: 'ring-overflow',
        complete: 'rings-complete',
        unresolvedCount: 'unresolved-rings'
      }
    }
  } as const;
  const props = {
    id: 'named-rings',
    rowCount: 4,
    foldCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    design,
    output: {
      folds: 'folds',
      training: 'training',
      testing: 'testing',
      counts: 'counts',
      status: 'status'
    }
  } satisfies SpatialCrossValidationOperationProps;
  for (const Operation of [
    GPUSpatialCrossValidationOperation,
    CPUSpatialCrossValidationOperation
  ]) {
    expect(() => new Operation(props)).not.toThrow();
    expect(
      () =>
        new Operation({...props, design: {...design, polygons: {...design.polygons, capacity: 5}}})
    ).toThrow('named-rings design.polygons.capacity must be an integer in [1, 4]');
    expect(
      () =>
        new Operation({
          ...props,
          design: {...design, polygons: {...design.polygons, foldIds: 'folds'}}
        })
    ).toThrow('named-rings outputs.polygonFoldIds');
  }
});
