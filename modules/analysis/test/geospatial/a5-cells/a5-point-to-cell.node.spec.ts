// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUA5CellAggregation} from '../../../src/geospatial-analysis/a5-cells/gpu-a5-cell-aggregation';
import {
  GPUA5PointToCell,
  GPUA5PointToCellOperation,
  type GPUA5PointToCellProps
} from '../../../src/geospatial-analysis/a5-cells/point-to-cell/index';
import {computeA5PointToCellOnCPU} from '../../../src/geospatial-analysis/a5-cells/cpu-a5-point-to-cell-operation';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  A5_FINE_INTERIORS,
  A5_PENTAGON_REFINEMENT_KEY,
  A5_PENTAGON_REFINEMENT_POINT,
  makeA5FaceBoundaryFixture,
  MISSING_A5_KEY,
  referenceA5Lookup
} from './a5-point-to-cell-reference';
import {NORTH_FACE, NORTH_QUINTANTS, packA5Keys, SOUTH_FACE} from './a5-reference';

it('checks the independent lookup oracle against literal polar and northern quintant keys', () => {
  const polar = referenceA5Lookup(
    new Float32Array([-180, 90, 180, -90, NaN, 0, 5, 91]),
    0,
    new Uint32Array([1, 7, 1, 0]),
    []
  );
  expect(polar.cells).toEqual(packA5Keys([NORTH_FACE, SOUTH_FACE, MISSING_A5_KEY, MISSING_A5_KEY]));
  expect([...polar.flags]).toEqual([0, 0, 2, 1]);
  expect([...polar.validity]).toEqual([1, 1, 0, 0]);
  expect(polar.invalidCount).toBe(1);
  expect(polar.unresolvedCount).toBe(0);
  const positions = new Float32Array([-75, 80, -57, 80, -39, 80]);
  const quintants = referenceA5Lookup(positions, 1, undefined, [1]);
  expect(quintants.cells).toEqual(
    packA5Keys([NORTH_QUINTANTS[0], MISSING_A5_KEY, NORTH_QUINTANTS[1]])
  );
  expect([...quintants.flags]).toEqual([0, 4, 0]);
  expect(quintants.unresolvedCount).toBe(1);
});

it('places face-seam controls on opposite sides in the A5 reference', () => {
  const [longitude, above, , below, , seam] = makeA5FaceBoundaryFixture();
  expect(Math.abs(longitude + 93)).toBeLessThan(1e-6);
  expect(above).toBeGreaterThan(seam);
  expect(below).toBeLessThan(seam);
  const result = computeA5PointToCellOnCPU(new Float32Array([longitude, above, longitude, below]), {
    resolution: 0
  });
  expect(result.cells).toEqual(packA5Keys([NORTH_FACE, 0x0600000000000000n]));
});

it('checks the pentagon beyond the triangular estimate against its literal key', () => {
  const positions = new Float32Array(A5_PENTAGON_REFINEMENT_POINT);
  const result = referenceA5Lookup(positions, 2, undefined, []);
  expect(result.cells).toEqual(packA5Keys([A5_PENTAGON_REFINEMENT_KEY]));
});

it('checks both fine-resolution interior keys over a binary64 neighborhood', () => {
  for (const {longitude, latitude, key} of A5_FINE_INTERIORS) {
    const point = new Float32Array([longitude, latitude]);
    expect([...point]).toEqual([longitude, latitude]);
    expect(computeA5PointToCellOnCPU(point, {resolution: 29}).cells).toEqual(packA5Keys([key]));
    const neighborhood = new Float64Array(
      [-0.02, 0, 0.02].flatMap(longitudeDelta =>
        [-8e-9, 0, 8e-9].flatMap(latitudeDelta => [
          longitude + longitudeDelta,
          latitude + latitudeDelta
        ])
      )
    );
    expect(computeA5PointToCellOnCPU(neighborhood, {resolution: 29}).cells).toEqual(
      packA5Keys(Array<bigint>(9).fill(key))
    );
  }
});

it('validates packed ports, named status, output aliases, datum, and row and resolution caps', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const positions = createTransientView(graph, 'positions', 'float32x2', 2);
    const mask = createTransientView(graph, 'mask', 'uint32', 2);
    const cells = createTransientView(graph, 'cells', 'uint32x2', 2);
    const validity = createTransientView(graph, 'validity', 'uint32', 2);
    const flags = createTransientView(graph, 'flags', 'uint32', 2);
    const status = {
      invalidCount: createTransientView(graph, 'invalid', 'uint32', 1),
      unresolvedCount: createTransientView(graph, 'unresolved', 'uint32', 1),
      complete: createTransientView(graph, 'complete', 'uint32', 1)
    };
    const output = {cells, validity, flags, status};
    const props: GPUA5PointToCellProps = {
      id: 'lookup-test',
      positions,
      mask,
      resolution: 29,
      output
    };
    const tooMany = createTransientView(graph, 'large', 'float32x2', 1_048_577);

    expect(() => new GPUA5PointToCell({...props, output: undefined as never})).toThrow(
      'lookup-test output must contain caller-owned views'
    );
    expect(
      () => new GPUA5PointToCell({...props, output: {...output, status: null as never}})
    ).toThrow(
      'lookup-test output.status must contain invalidCount, unresolvedCount and complete scalar views'
    );
    for (const resolution of [-1, 1.5, 30]) {
      expect(() => new GPUA5PointToCell({...props, resolution})).toThrow(
        'lookup-test resolution must be an integer in [0, 29]'
      );
    }
    expect(() => new GPUA5PointToCell({...props, positions: cells as never})).toThrow(
      expect.objectContaining({
        id: 'lookup-test',
        contributor: 'GPUA5PointToCell',
        code: 'VIEW_FORMAT',
        path: 'positions',
        message: expect.stringContaining(
          'lookup-test positions must be packed, uint32-aligned float32x2 GPU data'
        )
      })
    );
    expect(() => new GPUA5PointToCell({...props, positions: tooMany})).toThrow(
      'lookup-test positions.length must be an integer in [0, 1048576]'
    );
    expect(() => new GPUA5PointToCell({...props, mask: cells as never})).toThrow(
      'lookup-test mask must be packed, uint32-aligned uint32 GPU data'
    );
    expect(() => new GPUA5PointToCell({...props, mask: status.complete})).toThrow(
      'lookup-test mask must have 2 rows'
    );
    expect(
      () => new GPUA5PointToCell({...props, output: {...output, cells: validity as never}})
    ).toThrow('lookup-test output.cells must be packed, uint32-aligned uint32x2 GPU data');
    const shortCells = createTransientView(graph, 'short-cells', 'uint32x2', 1);
    expect(() => new GPUA5PointToCell({...props, output: {...output, cells: shortCells}})).toThrow(
      'lookup-test output.cells must have 2 rows'
    );
    for (const name of ['validity', 'flags'] as const) {
      expect(
        () => new GPUA5PointToCell({...props, output: {...output, [name]: cells as never}})
      ).toThrow(`lookup-test output.${name} must be packed, uint32-aligned uint32 GPU data`);
      expect(
        () => new GPUA5PointToCell({...props, output: {...output, [name]: status.complete}})
      ).toThrow(`lookup-test output.${name} must have 2 rows`);
    }
    for (const name of ['invalidCount', 'unresolvedCount', 'complete'] as const) {
      expect(
        () =>
          new GPUA5PointToCell({
            ...props,
            output: {...output, status: {...status, [name]: validity}}
          })
      ).toThrow(`lookup-test output.status.${name} must have 1 rows`);
      expect(
        () =>
          new GPUA5PointToCell({
            ...props,
            output: {...output, status: {...status, [name]: cells as never}}
          })
      ).toThrow(`lookup-test output.status.${name} must be packed, uint32-aligned uint32 GPU data`);
    }
    const unsupported = {...status, uncertainCount: status.complete};
    expect(
      () => new GPUA5PointToCell({...props, output: {...output, status: unsupported}})
    ).toThrow('lookup-test output.status.uncertainCount has no writer');
    expect(() => new GPUA5PointToCell({...props, output: {...output, flags: validity}})).toThrow(
      /^lookup-test .*logical output byte ranges must not overlap/
    );
    expect(() => new GPUA5PointToCell({...props, output: {...output, validity: mask}})).toThrow(
      'lookup-test outputs must not share buffers with inputs: output.validity conflicts with mask'
    );
    const offsetBuffer = graph.createTransientBuffer({
      id: 'status-alias',
      byteLength: 8,
      usage: Buffer.STORAGE
    });
    const countView = graph.createDataView(offsetBuffer, {format: 'uint32', length: 1});
    const completeView = graph.createDataView(offsetBuffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUA5PointToCell({
          ...props,
          output: {
            ...output,
            status: {...status, unresolvedCount: countView, complete: completeView}
          }
        })
    ).toThrow(/^lookup-test .* must not share a physical buffer/);
    expect(
      () =>
        new GPUA5PointToCell({
          ...props,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'none',
            datum: 'EPSG:4267'
          }
        })
    ).toThrow('lookup-test spatialContext.datum must identify WGS84 (EPSG:4326)');
    expect(
      () =>
        new GPUA5PointToCell({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'native'}
        })
    ).toThrow('lookup-test does not support planar coordinates');

    const originalComplete = output.status.complete;
    const contributor = new GPUA5PointToCell(props);
    props.resolution = 0;
    output.status.complete = output.status.invalidCount;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const writableResources = nodes
      .at(-1)
      ?.resources?.filter(
        resource => 'buffer' in resource && resource.usage === 'storage-read-write'
      );
    expect(writableResources).toHaveLength(1);
    const completeResource = writableResources?.[0];
    expect(completeResource && 'buffer' in completeResource && completeResource.buffer).toBe(
      originalComplete
    );
    const sources = getGPUCommandNodeKernelSources(nodes).map(({source}) => source);
    const lookup = sources.find(source => source.includes('fn a5ProbeKey'));
    if (lookup === undefined) throw new Error('Missing A5 lookup shader');
    expect(findReservedIdentifiers(stripWGSLComments(lookup))).toEqual([]);
    expect(lookup).toContain('const A5_CURVE_LEVELS = 28u;');
    expect(lookup).toContain('const A5_MARKER_BIT = 1u;');
    expect(lookup).toContain('cells[destination] = key.y;');
    expect(lookup).toContain('dggs_a5_make_anchor(key, cell');
    expect(lookup).toContain('fn fp64_two_sum_integer_bits');
    // The precision regression can be silent on compilers that leave the original
    // native expression alone. Check both split subtractions in the emitted source.
    expect(lookup).toContain('sub_fp64(point.first, vec2f(highWhole.x, 0.0))');
    expect(lookup).toContain('sub_fp64(point.second, vec2f(highWhole.y, 0.0))');
  } finally {
    device.destroy();
  }
});

it('accepts an empty lookup view that aggregation refuses', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const pointStorage = createTransientView(graph, 'point-storage', 'float32x2', 1);
    const keyStorage = createTransientView(graph, 'key-storage', 'uint32x2', 1);
    const positions = graph.createDataView(pointStorage.buffer, {
      format: 'float32x2',
      length: 0,
      byteOffset: pointStorage.buffer.byteLength
    });
    const cells = graph.createDataView(keyStorage.buffer, {
      format: 'uint32x2',
      length: 0,
      byteOffset: keyStorage.buffer.byteLength
    });
    const validity = createTransientView(graph, 'empty-validity', 'uint32', 0);
    const status = {
      invalidCount: createTransientView(graph, 'empty-invalid', 'uint32', 1),
      unresolvedCount: createTransientView(graph, 'empty-unresolved', 'uint32', 1),
      complete: createTransientView(graph, 'empty-complete', 'uint32', 1)
    };
    const props = {
      resolution: 29,
      positions,
      output: {
        cells,
        validity,
        flags: createTransientView(graph, 'empty-flags', 'uint32', 0),
        status
      }
    };
    expect(new GPUA5PointToCell(props).getCommandNodes(graph)).toHaveLength(1);
    const otherGraph = new GPUCommandGraph(device);
    const foreignMask = createTransientView(otherGraph, 'foreign-mask', 'uint32', 0);
    expect(() =>
      new GPUA5PointToCell({...props, mask: foreignMask}).getCommandNodes(graph)
    ).toThrow('a5-point-to-cell views must belong to the target graph');
    expect(
      () =>
        new GPUA5CellAggregation({
          resolution: 29,
          cells,
          mask: validity,
          cellCapacity: 1,
          output: {
            cells: keyStorage,
            rowCount: createTransientView(graph, 'aggregate-rows', 'uint32', 1),
            status: {
              count: createTransientView(graph, 'aggregate-count', 'uint32', 1),
              requiredCount: createTransientView(graph, 'aggregate-required', 'uint32', 1),
              overflow: createTransientView(graph, 'aggregate-overflow', 'uint32', 1),
              invalidCount: status.invalidCount,
              complete: status.complete
            }
          }
        })
    ).toThrow('a5-cell-aggregation cells.length must be an integer in [1, 1048576]');
  } finally {
    device.destroy();
  }
});

it('validates named operation ports and permits empty row outputs', () => {
  const props = {
    rowCount: 0,
    positions: 'position-values',
    resolution: 0,
    output: {
      cells: 'lookup-keys',
      validity: 'lookup-validity',
      flags: 'lookup-flags',
      status: {
        invalidCount: 'lookup-invalid',
        unresolvedCount: 'lookup-unresolved',
        complete: 'lookup-complete'
      }
    }
  };
  expect(new GPUA5PointToCellOperation(props).outputs['cells'].length).toBe(0);
  expect(() => new GPUA5PointToCellOperation({...props, rowCount: -1})).toThrow(
    'a5-point-to-cell rowCount must be an integer in [0, 1048576]'
  );
  expect(() => new GPUA5PointToCellOperation({...props, positions: ''})).toThrow(
    'a5-point-to-cell inputs.positions must be a non-empty graph value name'
  );
  expect(
    () =>
      new GPUA5PointToCellOperation({
        ...props,
        output: {...props.output, cells: props.positions}
      })
  ).toThrow('a5-point-to-cell outputs.cells must name a graph value');
  expect(
    () =>
      new GPUA5PointToCellOperation({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'native'}
      })
  ).toThrow('a5-point-to-cell does not support planar coordinates');
});
