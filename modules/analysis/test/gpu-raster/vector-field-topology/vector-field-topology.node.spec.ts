// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  getGPUVectorFieldTopologyParameterValues,
  GPUVectorFieldTopology,
  GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS,
  GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT,
  type GPUVectorFieldTopologyProps
} from '../../../src/raster-analysis/vector-field-topology/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  boundaryContinuum,
  cancelledResultantPair,
  cancelledVortex,
  CLASS,
  closeColumnPair,
  doubleGyre,
  evaluateTopology,
  foldedBoundaryRoot,
  grid,
  lambOseen,
  sampleField,
  scanBoundaryField
} from './vector-field-topology-reference';

function createProps(width = 3, height = 3, capacity = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const cellCount = width * height;
  const velocityU = createTransientView(graph, 'u', 'float32', cellCount);
  const velocityV = createTransientView(graph, 'v', 'float32', cellCount);
  const validityU = createTransientView(graph, 'u-validity', 'uint32', cellCount);
  const validityV = createTransientView(graph, 'v-validity', 'uint32', cellCount);
  const props = {
    grid: grid(width, height),
    u: {
      id: 'u',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: velocityU},
      validity: validityU
    },
    v: {
      id: 'v',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: velocityV},
      validity: validityV
    },
    parameters: createTransientView(graph, 'parameters', 'float32', 10),
    output: {
      diagnostics: createTransientView(graph, 'diagnostics', 'float32x4', cellCount),
      swirlingStrength: createTransientView(graph, 'swirl', 'float32', cellCount),
      validity: createTransientView(graph, 'validity', 'uint32', cellCount),
      criticalPoints: {
        ids: createTransientView(graph, 'ids', 'uint32', capacity),
        positions: createTransientView(graph, 'positions', 'float32x2', capacity),
        classes: createTransientView(graph, 'classes', 'uint32', capacity),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1),
          unresolvedCount: createTransientView(graph, 'unresolved-count', 'uint32', 1),
          complete: createTransientView(graph, 'complete', 'uint32', 1)
        }
      }
    }
  } satisfies GPUVectorFieldTopologyProps;
  return {graph, props};
}

describe('GPUVectorFieldTopology construction', () => {
  it('refuses grid, coordinate and affine configurations that exceed the supported limits', () => {
    const {props} = createProps();
    const construct = (overrides: Partial<GPUVectorFieldTopologyProps>) => () =>
      new GPUVectorFieldTopology({...props, ...overrides});
    expect(construct({grid: grid(1, 3)})).toThrow(
      'vector-field-topology grid.width must be an integer in [2, 65535]'
    );
    expect(construct({grid: grid(3, 65536)})).toThrow(
      'vector-field-topology grid.height must be an integer in [2, 65535]'
    );
    expect(construct({grid: grid(4097, 2049 + 1)})).toThrow(
      'vector-field-topology grid interpolation cell count must be an integer in [1, 8388608]'
    );
    expect(construct({grid: grid(3, 3, [1, 1, 0, 1, 1, 0])})).toThrow(
      'vector-field-topology grid.affine must be invertible'
    );
    expect(construct({grid: grid(3, 3, [1e-50, 0, 0, 0, 1, 0])})).toThrow(
      'vector-field-topology grid.affine relative to localOrigin must be finite and invertible in float32'
    );
    expect(construct({grid: grid(3, 3, [1, 1, 0, 0, 1, 0]), cellSizeMode: 'web-mercator'})).toThrow(
      'vector-field-topology grid.affine must be axis-aligned'
    );
    expect(construct({cellSizeMode: 'geographic'})).toThrow(
      'vector-field-topology longitude-latitude spatialContext and geographic cellSizeMode must be supplied together'
    );
    expect(construct({cellSizeMode: 'degrees' as 'uniform'})).toThrow(
      'vector-field-topology cellSizeMode must be uniform, web-mercator, or geographic'
    );
    expect(construct({grid: {...props.grid, pixelInterpretation: 'square' as 'point'}})).toThrow(
      'vector-field-topology grid.pixelInterpretation must be area or point'
    );
    expect(construct({grid: grid(3, 3, [1, 0, Infinity, 0, 1, 0])})).toThrow(
      'vector-field-topology grid.affine must contain six finite values'
    );
  });

  it('refuses malformed bands and parameters, including correct-length views of the wrong format', () => {
    const {graph, props} = createProps();
    const construct = (overrides: Partial<GPUVectorFieldTopologyProps>) => () =>
      new GPUVectorFieldTopology({...props, ...overrides});
    const wrongFormat = createTransientView(graph, 'integer-input', 'uint32', 9);
    const short = createTransientView(graph, 'short', 'float32', 8);
    expect(
      construct({u: {...props.u, format: 'uint32', storage: {kind: 'buffer', values: wrongFormat}}})
    ).toThrow('vector-field-topology u must be a buffer-backed float32 raster band');
    expect(construct({u: {...props.u, id: ''}})).toThrow(
      'vector-field-topology u.id must be a nonempty raster band identifier'
    );
    expect(
      construct({
        u: {
          ...props.u,
          storage: {kind: 'buffer', values: wrongFormat as unknown as GraphDataView<'float32'>}
        }
      })
    ).toThrow(
      'vector-field-topology u.storage.values must be packed, uint32-aligned float32 GPU data'
    );
    expect(construct({u: {...props.u, storage: {kind: 'buffer', values: short}}})).toThrow(
      'vector-field-topology u.storage.values must have 9 rows'
    );
    expect(
      construct({
        v: {...props.v, validity: props.u.storage.values as unknown as GraphDataView<'uint32'>}
      })
    ).toThrow('vector-field-topology v.validity must be packed, uint32-aligned uint32 GPU data');
    expect(construct({v: {...props.v, scale: Number.MAX_VALUE}})).toThrow(
      'vector-field-topology v.scale must be a finite number'
    );
    expect(construct({v: {...props.v, offset: NaN}})).toThrow(
      'vector-field-topology v.offset must be a finite number'
    );
    expect(construct({v: {...props.v, noDataValue: Infinity}})).toThrow(
      'vector-field-topology v.noDataValue must be a finite number'
    );
    expect(construct({parameters: short})).toThrow(
      'vector-field-topology parameters must have 10 rows'
    );
    expect(construct({parameters: wrongFormat as unknown as GraphDataView<'float32'>})).toThrow(
      'vector-field-topology parameters must be packed, uint32-aligned float32 GPU data'
    );
  });

  it('requires every caller-owned status and list buffer to fit its named layout', () => {
    const {graph, props} = createProps();
    const {output} = props;
    const {criticalPoints} = output;
    const construct = (overrides: Partial<typeof criticalPoints>) => () =>
      new GPUVectorFieldTopology({
        ...props,
        output: {...output, criticalPoints: {...criticalPoints, ...overrides}}
      });
    const tooMany = createTransientView(
      graph,
      'too-many',
      'uint32',
      GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT + 1
    );
    const onePosition = createTransientView(graph, 'one-position', 'float32x2', 1);
    expect(construct({ids: tooMany})).toThrow(
      'vector-field-topology output.criticalPoints.ids capacity must be an integer in [0, 16777216]'
    );
    expect(construct({positions: onePosition})).toThrow(
      'vector-field-topology output.criticalPoints.positions must have 2 rows'
    );
    expect(construct({classes: criticalPoints.status.count})).toThrow(
      'vector-field-topology output.criticalPoints.classes must have 2 rows'
    );
    expect(construct({status: {...criticalPoints.status, complete: criticalPoints.ids}})).toThrow(
      'vector-field-topology output.criticalPoints.status.complete must have 1 rows'
    );
    expect(
      construct({
        status: {
          ...criticalPoints.status,
          candidateOverflow: criticalPoints.status.count
        } as typeof criticalPoints.status
      })
    ).toThrow(
      'vector-field-topology output.criticalPoints.status.candidateOverflow is unsupported'
    );
    expect(
      construct({
        status: {
          ...criticalPoints.status,
          requiredCount: undefined as unknown as GraphDataView<'uint32'>
        }
      })
    ).toThrow(
      'vector-field-topology output.criticalPoints.status.requiredCount must be one packed view'
    );
    expect(construct({classes: criticalPoints.ids})).toThrow(
      /vector-field-topology.*criticalPoints.*overlap/
    );
    expect(
      () =>
        new GPUVectorFieldTopology({
          ...props,
          output: {...output, swirlingStrength: props.u.storage.values}
        })
    ).toThrow(/vector-field-topology.*swirlingStrength.*storage.values/);
    expect(
      () =>
        new GPUVectorFieldTopology({...props, output: {...output, validity: criticalPoints.ids}})
    ).toThrow('vector-field-topology output.validity must have 9 rows');
  });

  it('refuses read-only and writable status bindings over one physical buffer', () => {
    const {graph, props} = createProps();
    const criticalPoints = props.output.criticalPoints;
    const backing = graph.createTransientBuffer({
      id: 'shared-status',
      byteLength: 260,
      usage: Buffer.STORAGE
    });
    const unresolvedCount = graph.createDataView(backing, {
      format: 'uint32',
      byteOffset: 0,
      length: 1
    });
    const count = graph.createDataView(backing, {format: 'uint32', byteOffset: 256, length: 1});
    expect(
      () =>
        new GPUVectorFieldTopology({
          ...props,
          output: {
            ...props.output,
            criticalPoints: {
              ...criticalPoints,
              status: {...criticalPoints.status, unresolvedCount, count}
            }
          }
        })
    ).toThrow(/vector-field-topology.*criticalPoints.status.*read-only and writable storage/);
  });

  it('refuses inherited unsupported status getters without invoking them', () => {
    const {props} = createProps();
    const criticalPoints = props.output.criticalPoints;
    let reads = 0;
    const prototype = Object.defineProperty({}, 'candidateOverflow', {
      get() {
        reads++;
        return criticalPoints.status.count;
      }
    });
    const status = Object.assign(Object.create(prototype), criticalPoints.status);
    expect(
      () =>
        new GPUVectorFieldTopology({
          ...props,
          output: {...props.output, criticalPoints: {...criticalPoints, status}}
        })
    ).toThrow(
      'vector-field-topology output.criticalPoints.status.candidateOverflow is unsupported'
    );
    expect(reads).toBe(0);
  });

  it('reports missing required containers and affine with the custom ID', () => {
    const {props} = createProps();
    const id = 'reviewed-topology';
    const missing = undefined as never;
    expect(() => new GPUVectorFieldTopology({...props, id, u: missing})).toThrow(
      'reviewed-topology u must be a raster band'
    );
    expect(
      () => new GPUVectorFieldTopology({...props, id, u: {...props.u, storage: missing}})
    ).toThrow('reviewed-topology u.storage must be a buffer-backed float32 raster storage');
    expect(() => new GPUVectorFieldTopology({...props, id, grid: missing})).toThrow(
      'reviewed-topology grid must be raster metadata'
    );
    expect(
      () => new GPUVectorFieldTopology({...props, id, grid: {...props.grid, affine: missing}})
    ).toThrow('reviewed-topology grid.affine must contain six finite values');
  });

  it('reads required storage and affine getters once', () => {
    const {props} = createProps();
    const {storage} = props.u;
    const {affine} = props.grid;
    let storageReads = 0;
    let affineReads = 0;
    new GPUVectorFieldTopology({
      ...props,
      u: {
        ...props.u,
        get storage() {
          return ++storageReads === 1 ? storage : (undefined as never);
        }
      },
      grid: {
        ...props.grid,
        get affine() {
          return ++affineReads === 1 ? affine : (undefined as never);
        }
      }
    });
    expect({storageReads, affineReads}).toEqual({storageReads: 1, affineReads: 1});
  });

  it('packs signed affine axes, row edges and the float32 centre tolerance', () => {
    const metadata = grid(2, 3, [2, 0, 10, 0, -4, 60], 'point');
    expect(
      Array.from(
        getGPUVectorFieldTopologyParameterValues(
          {degeneracyTolerance: 0.001953125, cellSizeMode: 'geographic'},
          metadata
        )
      )
    ).toEqual([10, 60, 2, 0, 0, -4, -8, 0.001953125, 62, 50]);
    expect(() =>
      getGPUVectorFieldTopologyParameterValues({degeneracyTolerance: 0.02}, metadata)
    ).toThrow('vector-field-topology degeneracyTolerance must be a finite number in [0, 0.01]');
    expect(() =>
      getGPUVectorFieldTopologyParameterValues({}, grid(2, 3, [1, 0, 0, 0, 1e38, 1e38]))
    ).toThrow('vector-field-topology grid.affine last row edge must be a finite number');
  });

  it('requires geographic sample latitudes to stay within the poles', () => {
    const {graph, props} = createProps(2, 2);
    const geographic = {
      cellSizeMode: 'geographic',
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
    } as const;
    const error =
      'vector-field-topology grid.affine sample row latitudes must be strictly between -90 and 90 degrees';
    for (const metadata of [
      grid(2, 2, [1, 0, 0, 0, 1, 100]),
      grid(2, 2, [1, 0, 0, 0, -1, -89]),
      grid(2, 2, [1, 0, 0, 0, 1, 88.5], 'area'),
      grid(2, 2, [1, 0, 0, 0, -1, 90 - 2 ** -20])
    ]) {
      expect(() => getGPUVectorFieldTopologyParameterValues(geographic, metadata)).toThrow(error);
      expect(() => new GPUVectorFieldTopology({...props, ...geographic, grid: metadata})).toThrow(
        error
      );
    }

    const polar = grid(2, 2, [1, 0, 0, 0, -2, 89.75]);
    const packed = getGPUVectorFieldTopologyParameterValues(geographic, polar);
    expect(packed.slice(8)).toEqual(Float32Array.of(90.75, 86.75));
    const producer = new GPUVectorFieldTopology({...props, ...geographic, grid: polar});
    const kernels = getParsedKernelSources(producer.getCommandNodes(graph));
    expect(kernels.get('vector-field-topology-status')).toContain('&& hasUsableLatitudes()');
  });

  it('snapshots layouts, parses all WGSL, and keeps zero-capacity and multi-level graphs bounded', () => {
    const {graph, props} = createProps(33, 33);
    const contributor = new GPUVectorFieldTopology(props);
    props.grid.width = 2;
    props.output.criticalPoints.status.count = props.output.criticalPoints.status.complete;
    props.output.validity = props.u.validity;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get('vector-field-topology-diagnostics')).toContain('const WIDTH: u32 = 33u;');
    expect(kernels.get('vector-field-topology-critical-points')).toContain(
      'orientSign(first, second, vec2f(0.0))'
    );
    expect(kernels.get('vector-field-topology-status')).toContain('min(CAPACITY, total)');

    const originIndex = nodes.findIndex(node => node.id === 'vector-field-topology-cell-origins');
    expect(originIndex).toBeGreaterThanOrEqual(0);
    const originNode = nodes[originIndex];
    const criticalNode = nodes[originIndex + 1];
    expect(criticalNode.id).toBe('vector-field-topology-critical-points');
    const originScratch = originNode.resources?.[1];
    expect(originScratch).toBeDefined();
    expect(criticalNode.resources).toContainEqual(originScratch);
    expect(kernels.get(originNode.id)).toContain('rootPositions[base] = origin.x');
    expect(kernels.get(criticalNode.id)).toContain(
      'let cellOrigin = vec2f(rootPositions[base], rootPositions[base + 1u]);'
    );

    // The largest diagnostics binding on the core profile reaches 128 MiB. Only graph
    // declarations are built here, so the NullDevice never allocates those raster buffers.
    const maximum = createProps(4096, 2048);
    const maximumContributor = new GPUVectorFieldTopology(maximum.props);
    expect(maximumContributor.getCommandNodes(maximum.graph).length).toBeLessThanOrEqual(
      maximumContributor.estimatedCommandNodeCount
    );

    const empty = createProps(2, 2, 0);
    const emptyNodes = new GPUVectorFieldTopology(empty.props).getCommandNodes(empty.graph);
    expect(emptyNodes.map(node => node.id)).not.toContain('vector-field-topology-scatter');
    expect(emptyNodes.map(node => node.id)).toContain('vector-field-topology-status');
    expect(() => contributor.getCommandNodes(empty.graph)).toThrow(
      'vector-field-topology views must belong to the target graph'
    );
  });
});

describe('vector field topology CPU oracle', () => {
  it('distinguishes each of the six classes and keeps the rotation sign on descending rows', () => {
    expect(GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS).toEqual(CLASS);
    const metadata = grid(3, 3, [2, 0, -2, 0, -1, 1]);
    const matrices = [
      {rates: [2, 0, 0, 1], expected: CLASS.source},
      {rates: [-2, 0, 0, -1], expected: CLASS.sink},
      {rates: [2, 0, 0, -1], expected: CLASS.saddle},
      {rates: [0, -2, 2, 0], expected: CLASS.centre},
      {rates: [0.5, -2, 2, 0.5], expected: CLASS.spiralSource},
      {rates: [-0.5, -2, 2, -0.5], expected: CLASS.spiralSink}
    ];
    for (const {rates, expected} of matrices) {
      const field = sampleField(metadata, (positionX, positionY) => [
        rates[0] * positionX + rates[1] * positionY,
        rates[2] * positionX + rates[3] * positionY
      ]);
      const oracle = evaluateTopology(metadata, field);
      expect(oracle.roots).toEqual([{id: 0, position: [0, 0], pointClass: expected}]);
      expect(oracle.unresolvedCount).toBe(0);
      expect(oracle.validity).toEqual(Array.from({length: 9}, () => 1));
      if (expected === CLASS.centre) {
        expect(oracle.metrics.slice(0, 4)).toEqual([4, 0, -16, 4]);
        expect(oracle.swirlingStrength[0]).toBe(2);
      }
      if (expected === CLASS.sink) expect(oracle.metrics.slice(0, 4)).toEqual([0, -3, 1, -2.5]);
      if (expected === CLASS.saddle) expect(oracle.metrics.slice(0, 4)).toEqual([0, 1, 9, -2.5]);
    }
  });

  it('finds two opposite-index roots in one cell and deflates a boundary root alongside an interior root', () => {
    const metadata = grid(2, 2);
    const evaluate = (velocityV: (positionX: number, positionY: number) => number) =>
      evaluateTopology(
        metadata,
        sampleField(metadata, (positionX, positionY) => [
          positionX + positionY - 1,
          velocityV(positionX, positionY)
        ])
      );
    expect(evaluate((positionX, positionY) => positionX * positionY - 3 / 16).roots).toEqual([
      {id: 0, position: [0.25, 0.75], pointClass: CLASS.saddle},
      {id: 0, position: [0.75, 0.25], pointClass: CLASS.source}
    ]);
    expect(evaluate((positionX, positionY) => (1 - positionX) * (positionY - 0.25)).roots).toEqual([
      {id: 0, position: [0.75, 0.25], pointClass: CLASS.source},
      {id: 0, position: [1, 0], pointClass: CLASS.saddle}
    ]);
    expect(evaluate((positionX, positionY) => positionX * positionY - 0.25).unresolvedCount).toBe(
      1
    );
  });

  it('resolves the analytic close-column pair with a row-projected resultant', () => {
    const metadata = grid(2, 2);
    const oracle = evaluateTopology(metadata, sampleField(metadata, closeColumnPair));
    expect(oracle.unresolvedCount).toBe(0);
    expect(oracle.roots.map(root => root.pointClass)).toEqual([CLASS.sink, CLASS.saddle]);
    for (const [index, relativeRow] of [-0.25, 0.25].entries()) {
      expect(oracle.roots[index].position[0]).toBeCloseTo(0.5 + relativeRow * 2 ** -10, 12);
      expect(oracle.roots[index].position[1]).toBeCloseTo(0.5 + relativeRow, 12);
    }
  });

  it('finds both roots when the float32 column resultant loses their discriminant sign', () => {
    const metadata = grid(2, 2);
    const field = sampleField(metadata, cancelledResultantPair);
    const oracle = evaluateTopology(metadata, field);
    expect(oracle.unresolvedCount).toBe(0);
    expect(oracle.roots).toHaveLength(2);
    expect(oracle.roots[0].position[0]).toBeCloseTo(0.6240234375, 12);
    expect(oracle.roots[0].position[1]).toBeCloseTo(0.25, 12);
    expect(oracle.roots[1].position[0]).toBeCloseTo(0.6259765625, 12);
    expect(oracle.roots[1].position[1]).toBeCloseTo(0.75, 12);
  });

  it('rejects a shared-edge root with conflicting incident classes in either column order', () => {
    for (const metadata of [grid(3, 2), grid(3, 2, [-1, 0, 2, 0, 1, 0])]) {
      const oracle = evaluateTopology(metadata, sampleField(metadata, foldedBoundaryRoot));
      expect(oracle.roots).toEqual([]);
      expect(oracle.unresolvedCount).toBe(1);
    }
  });

  it('excludes both orders of a zero segment ending at a nonsingular cell', () => {
    const metadata = grid(3, 2);
    for (const reflected of [false, true]) {
      const oracle = evaluateTopology(metadata, boundaryContinuum(metadata, reflected));
      expect(oracle.roots).toEqual([]);
      expect(oracle.unresolvedCount).toBeGreaterThan(0);
    }
  });

  it('retains the analytic vortex product of opposite-scale float32 derivatives', () => {
    const metadata = grid(2, 2);
    const field = sampleField(metadata, (positionX, positionY) => [
      2 ** 80 * positionY,
      -(2 ** -80) * positionX
    ]);
    const oracle = evaluateTopology(metadata, field);
    expect(oracle.validity).toEqual([1, 1, 1, 1]);
    for (let index = 0; index < 4; index++) {
      expect(oracle.metrics.slice(index * 4 + 2, index * 4 + 4)).toEqual([-4, 1]);
      expect(oracle.swirlingStrength[index]).toBe(1);
    }
  });

  it('resolves the unit vortex invariants in float64 despite cancellation of float32 products', () => {
    const metadata = grid(2, 2);
    const oracle = evaluateTopology(metadata, sampleField(metadata, cancelledVortex));
    expect(oracle.validity).toEqual([1, 1, 1, 1]);
    expect(oracle.swirlingStrength).toEqual([1, 1, 1, 1]);
    for (let index = 0; index < 4; index++) {
      expect(oracle.metrics.slice(index * 4 + 2, index * 4 + 4)).toEqual([-4, 1]);
    }
  });

  it('places scan-boundary roots in cell order with two roots in the final cell', () => {
    const metadata = grid(258, 2);
    const fields = [scanBoundaryField(metadata, true), scanBoundaryField(metadata, false)];
    expect(evaluateTopology(metadata, fields[0]).roots.map(root => root.id)).toEqual([
      254, 255, 256, 256
    ]);
    expect(evaluateTopology(metadata, fields[1]).roots.map(root => root.id)).toEqual([254, 255]);
  });

  it('matches the analytic Lamb–Oseen centre and two double-gyre centres', () => {
    const vortexGrid = grid(13, 13, [0.125, 0, -0.75, 0, 0.125, -0.75]);
    const vortex = evaluateTopology(vortexGrid, sampleField(vortexGrid, lambOseen));
    expect(vortex.roots).toEqual([{id: 65, position: [0, 0], pointClass: CLASS.centre}]);
    expect(vortex.metrics[84 * 4]).toBeCloseTo((2 * -Math.expm1(-(0.125 ** 2))) / 0.125 ** 2, 6);
    expect(vortex.swirlingStrength[84]).toBeCloseTo(0.992228, 5);
    const gyreGrid = grid(8, 4, [0.25, 0, 0.125, 0, 0.25, 0.125]);
    const gyre = evaluateTopology(gyreGrid, sampleField(gyreGrid, doubleGyre));
    expect(gyre.roots.map(root => root.pointClass)).toEqual([CLASS.centre, CLASS.centre]);
    expect(gyre.roots.map(root => root.id)).toEqual([8, 12]);
    expect(gyre.roots[0].position).toEqual([0.5, 0.5]);
    expect(gyre.roots[1].position).toEqual([1.5, 0.5]);
  });
});
