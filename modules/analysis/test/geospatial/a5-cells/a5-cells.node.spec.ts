// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUA5PointToCellOperation,
  GPUA5CellAggregation,
  GPUA5CellAggregationOperation,
  computeA5PointToCellOnCPU,
  type GPUA5CellAggregationProps
} from '../../../src/geospatial-analysis/a5-cells/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  AGGREGATION_MASK,
  A5_INTERIOR_REFERENCE_POINTS,
  NORTH_FACE,
  NORTH_QUINTANTS,
  packA5Keys,
  referenceA5Aggregation,
  SOUTH_FACE
} from './a5-reference';

it('indexes the two polar faces and clears masked, geographic-out-of-range and nonfinite rows', () => {
  const positions = new Float64Array([5, 90, -121, -90, 12, 55, 180.25, 0, 0, -91, NaN, 0]);
  const output = computeA5PointToCellOnCPU(positions, {
    resolution: 0,
    mask: new Uint32Array([1, 7, 0, 1, 1, 1])
  });
  expect(output.cells).toEqual(packA5Keys([NORTH_FACE, SOUTH_FACE, 0n, 0n, 0n, 0n]));
  expect([...output.validity]).toEqual([1, 1, 0, 0, 0, 0]);
  expect(computeA5PointToCellOnCPU(new Float64Array(0), {resolution: 0}).cells).toHaveLength(0);
});

it.each(
  A5_INTERIOR_REFERENCE_POINTS
)('matches the pinned A5 interior ID at resolution $resolution', ({
  coordinates,
  resolution,
  cell
}) => {
  const result = computeA5PointToCellOnCPU(new Float64Array(coordinates), {resolution});
  expect(result.cells).toEqual(packA5Keys([cell]));
  expect([...result.validity]).toEqual([1]);
});

it('distinguishes both sides of the northern quintant edge in binary64', () => {
  // At latitude 80° the north face contains the points. With A5's +93° longitude offset,
  // longitude −57° gives azimuth 36°, the shared ray of the first two physical quintants.
  const resolution = 1;
  const interior = computeA5PointToCellOnCPU(new Float64Array([-75, 80, -39, 80]), {resolution});
  expect(interior.cells).toEqual(packA5Keys(NORTH_QUINTANTS));
  const acrossEdge = new Float64Array([-57.000001, 80, -56.999999, 80]);
  const precise = computeA5PointToCellOnCPU(acrossEdge, {resolution});
  expect(precise.cells).toEqual(packA5Keys(NORTH_QUINTANTS));
  expect([...precise.validity]).toEqual([1, 1]);
  const rounded = new Float32Array(acrossEdge);
  expect([...rounded]).toEqual([-57, 80, -57, 80]);
  const quantized = computeA5PointToCellOnCPU(rounded, {resolution});
  const first = quantized.cells.subarray(0, 2);
  expect([packA5Keys([NORTH_QUINTANTS[0]]), packA5Keys([NORTH_QUINTANTS[1]])]).toContainEqual(
    first
  );
  expect(quantized.cells.subarray(2, 4)).toEqual(first);
  expect([...quantized.validity]).toEqual([1, 1]);
});

it('rejects inconsistent point ports, nonuniform resolution and planar coordinates', () => {
  const props = {
    rowCount: 2,
    resolution: 0,
    positions: 'points',
    output: {cells: 'keys', validity: 'keep'}
  };
  expect(() => new CPUA5PointToCellOperation({...props, resolution: 30})).toThrow(
    /^a5-point-to-cell resolution must be an integer in \[0, 29\]/
  );
  expect(() => new CPUA5PointToCellOperation({...props, rowCount: 1_048_577})).toThrow(
    /^a5-point-to-cell rowCount must be an integer in \[0, 1048576\]/
  );
  expect(() => new CPUA5PointToCellOperation({...props, positions: ''})).toThrow(
    /^a5-point-to-cell inputs.positions must be a non-empty graph value name/
  );
  expect(
    () => new CPUA5PointToCellOperation({...props, output: {cells: 'keys', validity: 'points'}})
  ).toThrow(/^a5-point-to-cell outputs\.validity must name a graph value/);
  expect(
    () =>
      new CPUA5PointToCellOperation({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'native'}
      })
  ).toThrow(/^a5-point-to-cell does not support planar coordinates/);
  expect(() => computeA5PointToCellOnCPU(new Float32Array(3), {resolution: 0})).toThrow(
    /^a5-point-to-cell rowCount must be an integer/
  );
  expect(() =>
    computeA5PointToCellOnCPU(new Float32Array(2), {
      resolution: 0,
      mask: new Uint32Array(0)
    })
  ).toThrow(/^a5-point-to-cell mask must have 1 rows/);
});

it('rejects explicit NAD27 coordinates and recognizes shared WGS84 datum aliases', () => {
  const props = {
    rowCount: 1,
    resolution: 0,
    positions: 'points',
    output: {cells: 'keys', validity: 'keep'}
  };
  const spatialContext = {
    coordinateSpace: 'longitude-latitude',
    metric: 'none',
    datum: 'EPSG:4267'
  } as const;
  const positions = new Float64Array([0, 90]);
  const message = /^a5-point-to-cell spatialContext\.datum must identify WGS84 \(EPSG:4326\)/;
  expect(() => computeA5PointToCellOnCPU(positions, {resolution: 0, spatialContext})).toThrow(
    message
  );
  expect(() => new CPUA5PointToCellOperation({...props, spatialContext})).toThrow(message);
  for (const datum of [' wgs 84 ', 'EPSG:6326', 'epsg:4326']) {
    const wgs84 = {...spatialContext, datum};
    expect(() => new CPUA5PointToCellOperation({...props, spatialContext: wgs84})).not.toThrow();
    expect(
      computeA5PointToCellOnCPU(positions, {resolution: 0, spatialContext: wgs84}).cells
    ).toEqual(packA5Keys([NORTH_FACE]));
  }
});

it('independently groups nonconsecutive duplicates and leaves invalid rows out once', () => {
  const result = referenceA5Aggregation(AGGREGATION_MASK, 2);
  expect(result.cells).toEqual([2, 0x10000000, 2, 0xa0000000]);
  expect(result.rowCount).toEqual([2, 2]);
  expect(result.sum).toEqual([34, 3]);
  expect(result.minimum).toEqual([3, -2]);
  expect(result.maximum).toEqual([31, 5]);
  expect(result.status).toEqual({
    count: 2,
    requiredCount: 3,
    overflow: 1,
    invalidCount: 6,
    complete: 0
  });
});

it('checks packed aggregation ports, scalar status shapes, physical aliases and fixed construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const cells = createTransientView(graph, 'keys', 'uint32x2', 2);
  const rowCount = createTransientView(graph, 'row-count', 'uint32', 2);
  const output = {
    cells: createTransientView(graph, 'output-keys', 'uint32x2', 2),
    rowCount,
    status: {
      count: createTransientView(graph, 'count', 'uint32', 1),
      requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1),
      invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1),
      complete: createTransientView(graph, 'complete', 'uint32', 1)
    }
  };
  const props: GPUA5CellAggregationProps = {resolution: 14, cells, cellCapacity: 2, output};
  try {
    expect(() => new GPUA5CellAggregation({...props, resolution: 30})).toThrow(
      /^a5-cell-aggregation resolution must be an integer in \[0, 29\]/
    );
    expect(() => new GPUA5CellAggregation({...props, cellCapacity: 0})).toThrow(
      /^a5-cell-aggregation cellCapacity must be an integer/
    );
    expect(() => new GPUA5CellAggregation({...props, cellCapacity: 3})).toThrow(
      /^a5-cell-aggregation output.cells must have 3 rows/
    );
    expect(
      () => new GPUA5CellAggregation({...props, cells: rowCount as unknown as typeof cells})
    ).toThrow(/^a5-cell-aggregation cells must be packed, uint32-aligned uint32x2/);
    expect(() => new GPUA5CellAggregation({...props, mask: output.status.count})).toThrow(
      /^a5-cell-aggregation mask must have 2 rows/
    );
    const shortValues = createTransientView(graph, 'short-values', 'float32', 1);
    expect(() => new GPUA5CellAggregation({...props, values: shortValues})).toThrow(
      /^a5-cell-aggregation values must have 2 rows/
    );
    const sum = createTransientView(graph, 'sum', 'float32', 2);
    expect(() => new GPUA5CellAggregation({...props, output: {...output, sum}})).toThrow(
      /^a5-cell-aggregation output.sum requires values/
    );
    expect(() => new GPUA5CellAggregation({...props, output: {...output, cells}})).toThrow(
      /^a5-cell-aggregation outputs must not share buffers with inputs: output.cells conflicts with cells/
    );
    for (const name of [
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'complete'
    ] as const) {
      expect(
        () =>
          new GPUA5CellAggregation({
            ...props,
            output: {...output, status: {...output.status, [name]: rowCount}}
          })
      ).toThrow(`a5-cell-aggregation output.status.${name} must have 1 rows`);
    }
    expect(
      () =>
        new GPUA5CellAggregation({
          ...props,
          output: {...output, status: {...output.status, complete: output.status.count}}
        })
    ).toThrow(/^a5-cell-aggregation .*logical output byte ranges must not overlap/);
    const unsupported = {...output.status, unresolvedCount: output.status.count};
    expect(
      () => new GPUA5CellAggregation({...props, output: {...output, status: unsupported}})
    ).toThrow(/^a5-cell-aggregation output.status.unresolvedCount has no writer/);
    const contributor = new GPUA5CellAggregation(props);
    props.resolution = 0;
    props.output.status.complete = output.status.count;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getGPUCommandNodeKernelSources(nodes).map(({source}) => source);
    expect(sources.some(source => source.includes('(low & 4294967295u) == 2147483648u'))).toBe(
      true
    );
    expect(
      sources.some(source => source.includes('groupStarts[groupStartsOffset + index + 1u]'))
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('rejects conflicting named aggregation outputs before lowering', () => {
  expect(
    () =>
      new GPUA5CellAggregationOperation({
        resolution: 0,
        cells: 'keys',
        cellCapacity: 1,
        output: {
          cells: 'keys',
          rowCount: 'rows',
          status: {
            count: 'count',
            requiredCount: 'required',
            overflow: 'overflow',
            invalidCount: 'invalid',
            complete: 'complete'
          }
        }
      })
  ).toThrow(/^a5-cell-aggregation outputs\.cells must name a graph value/);
});
