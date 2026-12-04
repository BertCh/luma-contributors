// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  computePointToCellOnCPU,
  CPUPointToCellOperation
} from '../../../src/gpu-spatial-analysis/cell-indexing/cpu-point-to-cell-operation';
import {
  GPUPointToCell,
  type GPUPointToCellProps
} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-point-to-cell';
import {
  GPUPointToCellOperation,
  type PointToCellOperationProps
} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-point-to-cell-operation';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {s2CellToFaceIJ} from './cell-indexing-oracle';
import {
  getS2PointPrecisionCutoffFixture,
  getS2PointPrecisionFaceFixture,
  getS2PointPrecisionFixture,
  S2_POINT_PRECISION_LEVELS
} from './s2-point-precision-fixture';

it.each(S2_POINT_PRECISION_LEVELS)('classifies both sides of S2 edges at level %i', resolution => {
  const fixture = getS2PointPrecisionFixture(resolution);
  const options = {family: 's2', resolution, precision: 'double-single'} as const;
  const result = computePointToCellOnCPU(fixture.positions, options, fixture.mask);
  expect(result).toEqual({
    cells: fixture.cells,
    validity: fixture.validity,
    status: {unresolvedCount: fixture.unresolvedCount}
  });

  // For tiny face-0 angles u ≈ longitude and v ≈ latitude (radians), and ds/du = 3/4 at u=0.
  // Thus the horizontal offsets are -1.25, -0.75, +0.75 and +1.25 cell widths, and the
  // vertical offset is +1.5 widths. The f32 input rounding cannot change any of these floors.
  const size = 2 ** resolution;
  const half = size / 2;
  expect(fixture.keys.slice(0, 4).map(s2CellToFaceIJ)).toEqual(
    [-2, -1, 0, 1].map(offset => ({face: 0, i: half + offset, j: half + 1, level: resolution}))
  );
  // At the 45° seam, du/dlongitude = 2 and ds/du = 3/8. One f32 degree ulp on either
  // side moves the point about 0.75 * ulp-in-radians * size cell widths in from its face edge.
  // The vertical offset is 1.5 * sqrt(2) widths on both faces.
  const distance = Math.floor(0.75 * (Math.PI / 180) * 2 ** -18 * size);
  expect(fixture.keys.slice(4, 6).map(s2CellToFaceIJ)).toEqual([
    {face: 0, i: size - distance - 1, j: half + 2, level: resolution},
    {face: 1, i: distance, j: half + 2, level: resolution}
  ]);
});

it.each([
  {resolution: 26, fixture: getS2PointPrecisionFaceFixture()},
  {resolution: 30, fixture: getS2PointPrecisionCutoffFixture()}
])('matches literal S2 edge and face keys at level $resolution', ({resolution, fixture}) => {
  const result = computePointToCellOnCPU(fixture.positions, {
    family: 's2',
    resolution,
    precision: 'double-single'
  });
  expect(result).toEqual({
    cells: fixture.cells,
    validity: fixture.validity,
    status: {unresolvedCount: fixture.unresolvedCount}
  });
});

it('validates the S2 selector and caller-owned status before declaring work', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const positions = createTransientView(graph, 'positions', 'float32x2', 2);
    const cells = createTransientView(graph, 'cells', 'uint32x2', 2);
    const unresolvedCount = createTransientView(graph, 'unresolved-count', 'uint32', 1);
    const props = {
      id: 's2-fine',
      family: 's2',
      resolution: 30,
      precision: 'double-single',
      positions,
      output: {cells, status: {unresolvedCount}}
    } satisfies GPUPointToCellProps;

    for (const resolution of [25, 26.5, 31])
      expect(() => new GPUPointToCell({...props, resolution})).toThrow(
        /^s2-fine resolution .*double-single.*\[26, 30\]/
      );
    expect(() => new GPUPointToCell({...props, precision: 'fp64' as never})).toThrow(
      /^s2-fine precision.*float32.*double-single/
    );
    expect(() => new GPUPointToCell({...props, precision: 'float32'})).toThrow(
      /^s2-fine output\.status\.unresolvedCount requires family 's2'.*double-single/
    );
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 1);
    const wrongLength = createTransientView(graph, 'wrong-length', 'uint32', 2);
    expect(
      () =>
        new GPUPointToCell({
          ...props,
          output: {cells, status: {unresolvedCount: wrongFormat as never}}
        })
    ).toThrow(/^s2-fine output\.status\.unresolvedCount.*packed.*uint32/);
    expect(
      () => new GPUPointToCell({...props, output: {cells, status: {unresolvedCount: wrongLength}}})
    ).toThrow(/^s2-fine output\.status\.unresolvedCount length.*\[1, 1\]/);
    const statusWithUnsupportedField = {unresolvedCount, complete: unresolvedCount};
    expect(
      () => new GPUPointToCell({...props, output: {cells, status: statusWithUnsupportedField}})
    ).toThrow(/^s2-fine output\.status\.complete has no writer.*unresolvedCount/);
    const inputAlias = graph.createDataView(positions.buffer, {format: 'uint32', length: 1});
    expect(
      () => new GPUPointToCell({...props, output: {cells, status: {unresolvedCount: inputAlias}}})
    ).toThrow(
      /^s2-fine outputs must not share buffers with inputs: output\.status\.unresolvedCount conflicts with positions/
    );
    const outputAlias = graph.createDataView(cells.buffer, {format: 'uint32', length: 1});
    expect(
      () => new GPUPointToCell({...props, output: {cells, status: {unresolvedCount: outputAlias}}})
    ).toThrow(/^s2-fine .*output\.status\.unresolvedCount.*logical byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('accepts adjacent keys and count in one 12-byte output buffer', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const positions = createTransientView(graph, 'positions', 'float32x2', 1);
    const output = createTransientView(graph, 'shared-output', 'uint32', 3);
    const cells = graph.createDataView(output.buffer, {format: 'uint32x2', length: 1});
    const unresolvedCount = graph.createDataView(output.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 8
    });
    const props = {
      family: 's2',
      resolution: 30,
      precision: 'double-single',
      positions,
      output: {cells, status: {unresolvedCount}}
    } satisfies GPUPointToCellProps;
    const contributor = new GPUPointToCell(props);
    expect(contributor.getCommandNodes(graph)).toHaveLength(4);
    expect(
      () => new GPUPointToCell({...props, output: {cells, validity: unresolvedCount}})
    ).toThrow(/output\.validity.*aligned binding byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('budgets singleton chunks using one reduction pass each', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const rowCount = 6_553;
    const positionBacking = createTransientView(graph, 'positions', 'float32x2', rowCount);
    const keyBacking = createTransientView(graph, 'cells', 'uint32x2', rowCount);
    const unresolvedCount = createTransientView(graph, 'unresolved-count', 'uint32', 1);
    const positions = createVectorView(
      'position-chunks',
      'float32x2',
      Array.from({length: rowCount}, (_, row) =>
        graph.createDataView(positionBacking.buffer, {
          format: 'float32x2',
          length: 1,
          byteOffset: row * 8
        })
      )
    );
    const cells = createVectorView(
      'cell-chunks',
      'uint32x2',
      Array.from({length: rowCount}, (_, row) =>
        graph.createDataView(keyBacking.buffer, {
          format: 'uint32x2',
          length: 1,
          byteOffset: row * 8
        })
      )
    );
    const contributor = new GPUPointToCell({
      family: 's2',
      resolution: 30,
      precision: 'double-single',
      positions,
      output: {cells, status: {unresolvedCount}}
    });
    // One upload, two nodes per singleton, two merge levels and one finalizer.
    expect(contributor.estimatedCommandNodeCount).toBe(13_110);
  } finally {
    device.destroy();
  }
});

it('uses the published integer-backed shader and preserves the default shader selection', () => {
  const device = createNullWebGPUDevice();
  try {
    const getSource = (precision: GPUPointToCellProps['precision']) => {
      const graph = new GPUCommandGraph(device);
      const positions = createTransientView(graph, 'positions', 'float32x2', 2);
      const cells = createTransientView(graph, 'cells', 'uint32x2', 2);
      const status =
        precision === 'double-single'
          ? {unresolvedCount: createTransientView(graph, 'unresolved-count', 'uint32', 1)}
          : undefined;
      const props: GPUPointToCellProps = {
        family: 's2',
        resolution: 30,
        precision,
        positions,
        output: {cells, status}
      };
      const contributor = new GPUPointToCell(props);
      props.precision = 'float32';
      props.resolution = 25;
      if (status) delete props.output.status;
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
      const kernel = getGPUCommandNodeKernelSources(nodes).find(record =>
        record.source.includes('fn cellIndexS2FromLngLat(')
      );
      expect(kernel).toBeDefined();
      return kernel!.source;
    };
    const defaultSource = getSource(undefined);
    expect(defaultSource).toBe(getSource('float32'));
    expect(defaultSource).toContain('key = cellIndexS2FromLngLat(longitude, latitude, RESOLUTION)');
    expect(defaultSource).not.toContain('unresolvedOut');
    const source = getSource('double-single');
    expect(source).toContain('const RESOLUTION: u32 = 30u');
    expect(source).toContain(
      'key = cellIndexS2ExtendedFromLngLat(longitude, latitude, RESOLUTION)'
    );
    expect(source).toContain('fn fp64_two_sum_integer_bits(');
    expect(source).toContain('fn fp64_sincos(');
    expect(source).not.toContain('fp64arithmetic.SPLIT');
    expect(new WgslReflect(source).storage.map(binding => binding.name)).toEqual([
      'chunkParameters',
      'positions',
      'cellsOut',
      'unresolvedOut'
    ]);
  } finally {
    device.destroy();
  }
});

it('keeps the named scalar port shape, including with zero input rows', () => {
  const props: PointToCellOperationProps = {
    id: 's2-operation',
    family: 's2',
    resolution: 30,
    precision: 'double-single',
    rowCount: 0,
    positions: 'positions',
    output: {cells: 'cells', status: {unresolvedCount: 'unresolved'}}
  };
  const outputWithUnknownStatus = {
    cells: 'cells',
    status: {unresolvedCount: 'unresolved', complete: 'complete'}
  };
  for (const Operation of [GPUPointToCellOperation, CPUPointToCellOperation]) {
    expect(new Operation(props).contract.outputs).toMatchObject({
      unresolved: {length: 1, format: 'uint32'}
    });
    expect(() => new Operation({...props, resolution: 25})).toThrow(
      /^s2-operation resolution .*double-single.*\[26, 30\]/
    );
    expect(() => new Operation({...props, output: outputWithUnknownStatus})).toThrow(
      /^s2-operation output\.status\.complete has no writer.*unresolvedCount/
    );
  }
  expect(computePointToCellOnCPU(new Float32Array(), props)).toEqual({
    cells: new Uint32Array(),
    validity: new Uint32Array(),
    status: {unresolvedCount: 0}
  });
});
