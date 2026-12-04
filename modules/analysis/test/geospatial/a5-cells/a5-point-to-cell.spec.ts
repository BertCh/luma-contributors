// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {dggs, fp64} from '@luma.gl/shaders';
import {cellToBoundary, cellToLonLat} from 'a5-js';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUA5CellAggregation} from '../../../src/geospatial-analysis/a5-cells/gpu-a5-cell-aggregation';
import {A5_POINT_TO_CELL_CURVE_WGSL} from '../../../src/geospatial-analysis/a5-cells/point-to-cell/a5-point-to-cell-curve-wgsl';
import {getA5PointToCellParametersWGSL} from '../../../src/geospatial-analysis/a5-cells/point-to-cell/a5-point-to-cell-parameters';
import {A5_POINT_TO_CELL_PROJECTION_WGSL} from '../../../src/geospatial-analysis/a5-cells/point-to-cell/a5-point-to-cell-projection-wgsl';
import {
  GPUA5PointToCell,
  GPUA5PointToCellOperation
} from '../../../src/geospatial-analysis/a5-cells/point-to-cell/index';
import {createOracleFixture} from '../../gpu-spatial-analysis/global-coordinates/output-oracle-fixture';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  A5_FINE_BOUNDARY_POINT,
  A5_FINE_INTERIORS,
  A5_ORIENTATION_INTERIORS,
  A5_PENTAGON_REFINEMENT_KEY,
  A5_PENTAGON_REFINEMENT_POINT,
  makeA5FaceBoundaryFixture,
  MISSING_A5_KEY,
  referenceA5Lookup
} from './a5-point-to-cell-reference';
import {A5_INTERIOR_REFERENCE_POINTS, NORTH_FACE, packA5Keys, SOUTH_FACE} from './a5-reference';

const LOOKUP_PORTS = {
  cells: 'lookup-cells',
  validity: 'lookup-validity',
  flags: 'lookup-flags',
  status: {
    invalidCount: 'lookup-invalid',
    unresolvedCount: 'lookup-unresolved',
    complete: 'lookup-complete'
  }
};

async function runA5Lookup(positions: Float32Array, resolution: number) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return runOperationGraph(device, {
    inputs: {points: {format: 'float32x2', values: positions}},
    operations: [
      new GPUA5PointToCellOperation({
        positions: 'points',
        rowCount: positions.length / 2,
        resolution,
        output: LOOKUP_PORTS
      })
    ],
    outputs: [
      LOOKUP_PORTS.cells,
      LOOKUP_PORTS.validity,
      LOOKUP_PORTS.flags,
      ...Object.values(LOOKUP_PORTS.status)
    ]
  });
}

it('passes GPU lookup words to A5 aggregation across the face seam, poles and a replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  const positions = makeA5FaceBoundaryFixture();
  const rowCount = positions.length / 2;
  const firstMask = new Uint32Array([1, 1, 1, 7, 1, 1, 1, 1, 1, 1, 1, 0]);
  const maskByteOffset = Uint32Array.BYTES_PER_ELEMENT;
  const maskBuffer = device.createBuffer({
    data: new Uint32Array(rowCount + 1),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const keys = fixture.output('uint32x2', rowCount);
  const validity = fixture.output('uint32', rowCount);
  const flags = fixture.output('uint32', rowCount);
  const invalid = fixture.output('uint32', 1);
  const unresolved = fixture.output('uint32', 1);
  const complete = fixture.output('uint32', 1);
  const aggregateCells = fixture.output('uint32x2', 2);
  const aggregateRows = fixture.output('uint32', 2);
  const aggregateSum = fixture.output('float32', 2);
  const count = fixture.output('uint32', 1);
  const requiredCount = fixture.output('uint32', 1);
  const overflow = fixture.output('uint32', 1);
  const aggregateInvalid = fixture.output('uint32', 1);
  const aggregateComplete = fixture.output('uint32', 1);
  const values = [-2, 11, 101, 7, 13, 17, 19, 103, 107, 109, 113, 127];
  try {
    const maskHandle = fixture.graph.importBuffer(
      {id: 'point-mask', byteLength: maskBuffer.byteLength, usage: maskBuffer.usage},
      maskBuffer
    );
    const maskView = fixture.graph.createDataView(maskHandle, {
      format: 'uint32',
      length: rowCount,
      byteOffset: maskByteOffset
    });
    fixture.graph.add(
      new GPUA5PointToCell({
        positions: fixture.input('float32x2', [...positions]),
        mask: maskView,
        resolution: 0,
        output: {
          cells: keys.view,
          validity: validity.view,
          flags: flags.view,
          status: {
            invalidCount: invalid.view,
            unresolvedCount: unresolved.view,
            complete: complete.view
          }
        }
      })
    );
    fixture.graph.add(
      new GPUA5CellAggregation({
        resolution: 0,
        cells: keys.view,
        mask: validity.view,
        values: fixture.input('float32', values),
        cellCapacity: 2,
        output: {
          cells: aggregateCells.view,
          rowCount: aggregateRows.view,
          sum: aggregateSum.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidCount: aggregateInvalid.view,
            complete: aggregateComplete.view
          }
        }
      })
    );
    const compiled = fixture.graph.compile();
    try {
      const polarMask = Uint32Array.from(firstMask, (_, row) => Number(row === 3 || row === 4));
      for (const {mask, unresolvedRows} of [
        {mask: firstMask, unresolvedRows: [2]},
        {mask: polarMask, unresolvedRows: []},
        {mask: new Uint32Array(rowCount), unresolvedRows: []}
      ]) {
        maskBuffer.write(mask, maskByteOffset);
        for (const output of [
          keys,
          validity,
          flags,
          invalid,
          unresolved,
          complete,
          aggregateCells,
          aggregateRows,
          aggregateSum,
          count,
          requiredCount,
          overflow,
          aggregateInvalid,
          aggregateComplete
        ]) {
          output.poison();
        }
        submitGraph(device, compiled, undefined);
        const expected = referenceA5Lookup(positions, 0, mask, unresolvedRows);
        expect(await keys.read()).toEqual([...expected.cells]);
        expect(await validity.read()).toEqual([...expected.validity]);
        expect(await flags.read()).toEqual([...expected.flags]);
        expect(await invalid.read()).toEqual([expected.invalidCount]);
        expect(await unresolved.read()).toEqual([expected.unresolvedCount]);
        expect(await complete.read()).toEqual([Number(expected.unresolvedCount === 0)]);

        const perCell = new Map<bigint, number[]>();
        const referenceWords = new DataView(expected.cells.buffer);
        for (const [row, value] of values.entries()) {
          if (expected.validity[row] === 0) continue;
          const key = referenceWords.getBigUint64(8 * row, true);
          perCell.set(key, [...(perCell.get(key) ?? []), value]);
        }
        const ordered = [...perCell.keys()].sort((first, second) => (first < second ? -1 : 1));
        const retained = [ordered[0] ?? 0n, ordered[1] ?? 0n];
        expect(await aggregateCells.read()).toEqual([...packA5Keys(retained)]);
        expect(await aggregateRows.read()).toEqual(
          retained.map(key => perCell.get(key)?.length ?? 0)
        );
        expect(await aggregateSum.read()).toEqual(
          retained.map(key => (perCell.get(key) ?? []).reduce((sum, value) => sum + value, 0))
        );
        expect(await count.read()).toEqual([Math.min(ordered.length, 2)]);
        expect(await requiredCount.read()).toEqual([ordered.length]);
        expect(await overflow.read()).toEqual([Number(ordered.length > 2)]);
        const validCount = expected.validity.reduce((sum, value) => sum + value, 0);
        expect(await aggregateInvalid.read()).toEqual([rowCount - validCount]);
        expect(await aggregateComplete.read()).toEqual([Number(ordered.length <= 2)]);
        if (mask === polarMask) {
          expect(await aggregateCells.read()).toEqual([...packA5Keys([NORTH_FACE, SOUTH_FACE])]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    maskBuffer.destroy();
    fixture.destroy();
  }
});

it('reports the quintant tie and polar apexes separately from invalid coordinates', async () => {
  const positions = new Float32Array([-75, 80, -57, 80, -39, 80, 20, 90, 50, -90, 181, 89]);
  const expected = referenceA5Lookup(positions, 1, undefined, [1, 3, 4]);
  const result = await runA5Lookup(positions, 1);
  expect(result[LOOKUP_PORTS.cells]).toEqual(expected.cells);
  expect(result[LOOKUP_PORTS.validity]).toEqual(expected.validity);
  expect([...result[LOOKUP_PORTS.flags]]).toEqual([0, 4, 0, 4, 4, 2]);
  expect([...result[LOOKUP_PORTS.status.invalidCount]]).toEqual([1]);
  expect([...result[LOOKUP_PORTS.status.unresolvedCount]]).toEqual([3]);
  expect([...result[LOOKUP_PORTS.status.complete]]).toEqual([0]);
});

it('matches interiors across twelve faces and finds a pentagon beyond the first estimate', async () => {
  // Select an interior center from the same serialized segment and curve digit of each
  // face. The physical sectors and orientations represented by those digits differ by face.
  const centers = Array.from({length: 12}, (_, face) => {
    const header = BigInt(5 * face + 2) << 58n;
    return cellToLonLat(header | (1n << 56n) | (1n << 55n));
  });
  // A5 emits the split ring in reverse lattice order. Index 4 is the C–D edge midpoint.
  const boundary = cellToBoundary(A5_PENTAGON_REFINEMENT_KEY, {closedRing: false, segments: 2});
  const positions = new Float32Array([
    ...centers.flat(),
    ...A5_PENTAGON_REFINEMENT_POINT,
    ...boundary[4]
  ]);
  const expected = referenceA5Lookup(positions, 2, undefined, [13]);
  const result = await runA5Lookup(positions, 2);
  expect(result[LOOKUP_PORTS.cells]).toEqual(expected.cells);
  expect(result[LOOKUP_PORTS.cells].slice(-4)).toEqual(
    packA5Keys([A5_PENTAGON_REFINEMENT_KEY, MISSING_A5_KEY])
  );
  expect(result[LOOKUP_PORTS.validity]).toEqual(expected.validity);
  expect([...result[LOOKUP_PORTS.status.unresolvedCount]]).toEqual([1]);
  expect([...result[LOOKUP_PORTS.status.complete]]).toEqual([0]);
});

it.each(
  A5_INTERIOR_REFERENCE_POINTS
)('matches both key words at interior resolution $resolution', async ({
  coordinates,
  resolution
}) => {
  const positions = new Float32Array(coordinates);
  const expected = referenceA5Lookup(positions, resolution, undefined, []);
  const result = await runA5Lookup(positions, resolution);
  expect(result[LOOKUP_PORTS.cells]).toEqual(expected.cells);
  expect([...result[LOOKUP_PORTS.validity]]).toEqual([1]);
  expect([...result[LOOKUP_PORTS.status.complete]]).toEqual([1]);
});

it('keeps the parent and child digits across all six A5 curve orientations', async () => {
  const resolution = 3;
  const keys = A5_ORIENTATION_INTERIORS.map(({key}) => key);
  const positions = new Float32Array(keys.flatMap(key => cellToLonLat(key)));
  const expected = packA5Keys(keys);
  expect(referenceA5Lookup(positions, resolution, undefined, []).cells).toEqual(expected);
  const result = await runA5Lookup(positions, resolution);
  for (const [row, {orientation}] of A5_ORIENTATION_INTERIORS.entries()) {
    expect(result[LOOKUP_PORTS.cells].slice(2 * row, 2 * row + 2), orientation).toEqual(
      expected.slice(2 * row, 2 * row + 2)
    );
  }
  expect([...result[LOOKUP_PORTS.flags]]).toEqual([0, 0, 0, 0, 0, 0]);
  expect([...result[LOOKUP_PORTS.status.complete]]).toEqual([1]);
});

it('keeps both fixed resolution-29 interior keys and withholds the quintant boundary', async () => {
  const positions = new Float32Array([
    ...A5_FINE_INTERIORS.flatMap(({longitude, latitude}) => [longitude, latitude]),
    ...A5_FINE_BOUNDARY_POINT
  ]);
  const expected = referenceA5Lookup(positions, 29, undefined, [2]);
  const expectedComplete = Number(expected.unresolvedCount === 0);
  expect(expected.cells).toEqual(
    packA5Keys([...A5_FINE_INTERIORS.map(({key}) => key), MISSING_A5_KEY])
  );
  expect([...expected.flags]).toEqual([0, 0, 4]);
  const result = await runA5Lookup(positions, 29);
  expect(result[LOOKUP_PORTS.cells]).toEqual(expected.cells);
  expect(result[LOOKUP_PORTS.validity]).toEqual(expected.validity);
  expect(result[LOOKUP_PORTS.flags]).toEqual(expected.flags);
  expect([...result[LOOKUP_PORTS.status.invalidCount]]).toEqual([expected.invalidCount]);
  expect([...result[LOOKUP_PORTS.status.unresolvedCount]]).toEqual([expected.unresolvedCount]);
  expect([...result[LOOKUP_PORTS.status.complete]]).toEqual([expectedComplete]);
});

it('splits positive and negative multi-unit low words without losing lattice units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  const high = 2 ** 27;
  const splitWords = fixture.input('float32x4', [high, 3.25, high, -3.25]);
  const whole = fixture.output('uint32x2', 1);
  const fraction = fixture.output('float32x2', 1);
  try {
    fixture.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'a5-split-lattice',
          operation: 'a5-point-to-cell',
          invocationCount: 1,
          modules: [dggs, fp64],
          declarations: [
            getA5PointToCellParametersWGSL(29),
            A5_POINT_TO_CELL_PROJECTION_WGSL,
            A5_POINT_TO_CELL_CURVE_WGSL
          ].join('\n'),
          bindings: [
            {name: 'splitWords', view: splitWords, type: 'f32', access: 'read'},
            {name: 'whole', view: whole.view, type: 'u32', access: 'read_write'},
            {name: 'fraction', view: fraction.view, type: 'f32', access: 'read_write'}
          ],
          body: `
  let point = A5LatticePoint(
    vec2f(splitWords[splitWordsOffset], splitWords[splitWordsOffset + 1u]),
    vec2f(splitWords[splitWordsOffset + 2u], splitWords[splitWordsOffset + 3u]));
  let lattice = a5SplitLatticePoint(point);
  whole[wholeOffset] = u32(lattice.whole.x);
  whole[wholeOffset + 1u] = u32(lattice.whole.y);
  fraction[fractionOffset] = lattice.fraction.x;
  fraction[fractionOffset + 1u] = lattice.fraction.y;`
        })
      ]
    });
    const compiled = fixture.graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await whole.read()).toEqual([high + 3, high - 4]);
      expect(await fraction.read()).toEqual([0.25, 0.75]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes empty status with zero-row subviews at the end of their buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  const invalid = fixture.output('uint32', 1);
  const unresolved = fixture.output('uint32', 1);
  const complete = fixture.output('uint32', 1);
  try {
    const graph = fixture.graph;
    const emptyInput = fixture.input('float32x2', [0, 0]).buffer;
    const emptyMask = fixture.input('uint32', [1]).buffer;
    const emptyOutput = fixture.output('uint32x2', 1).view.buffer;
    graph.add(
      new GPUA5PointToCell({
        resolution: 29,
        positions: graph.createDataView(emptyInput, {
          format: 'float32x2',
          length: 0,
          byteOffset: emptyInput.byteLength
        }),
        mask: graph.createDataView(emptyMask, {
          format: 'uint32',
          length: 0,
          byteOffset: emptyMask.byteLength
        }),
        output: {
          cells: graph.createDataView(emptyOutput, {
            format: 'uint32x2',
            length: 0,
            byteOffset: emptyOutput.byteLength
          }),
          validity: graph.createDataView(emptyOutput, {
            format: 'uint32',
            length: 0,
            byteOffset: emptyOutput.byteLength
          }),
          flags: graph.createDataView(emptyOutput, {
            format: 'uint32',
            length: 0,
            byteOffset: emptyOutput.byteLength
          }),
          status: {
            invalidCount: invalid.view,
            unresolvedCount: unresolved.view,
            complete: complete.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await invalid.read()).toEqual([0]);
      expect(await unresolved.read()).toEqual([0]);
      expect(await complete.read()).toEqual([1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
