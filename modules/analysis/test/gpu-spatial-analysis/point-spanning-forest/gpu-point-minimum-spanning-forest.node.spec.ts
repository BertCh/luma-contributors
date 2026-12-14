// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  GPUCommandGraph
} from '@luma.gl/graph/api';
import {GPUGridIndex} from '@luma.gl/graph/gpu-geospatial';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {
  findNonFiniteBitcasts,
  findReservedIdentifiers
} from '../../../../../examples/deck/spatial-analysis-showcase/scripts/check-wgsl-identifiers.mjs';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT} from '../../../src/analysis-core/contracts/spatial-context';
import {
  getGPUPointMinimumSpanningForestParameterValues,
  GPUPointMinimumSpanningForest,
  type GPUPointMinimumSpanningForestProps
} from '../../../src/gpu-spatial-analysis/point-spanning-forest/index';
import {createForestPointCoordinateNodes} from '../../../src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-coordinates';
import {FOREST_POINT_DISTANCE_WGSL} from '../../../src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-kernels';
import {createForestRoundNodes} from '../../../src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-rounds';
import {createForestTreeNodes} from '../../../src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-tree';
import {createForestVerificationNodes} from '../../../src/gpu-spatial-analysis/point-spanning-forest/point-spanning-forest-verification';
import {
  createNullWebGPUDevice,
  getStorageBindingCount,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  COLLINEAR_POINTS,
  createForestOutput,
  DUPLICATES_AND_CLUSTERS,
  MISSING_CHEAPER_CHORD,
  ROUNDED_LENGTH,
  ROUNDED_LENGTH_CUTOFF,
  ROUNDED_NEIGHBOR_BOUNDARY,
  ROUNDED_TRIANGLE,
  TINY_SPACING,
  TWO_ROUND_POINTS,
  UNSORTED_EDGES
} from './point-spanning-forest-fixtures';
import {getNearestEdges, runKruskal, verifyRadiusCut} from './point-spanning-forest-oracle';

function createScene() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let resourceIndex = 0;
  const view = <Format extends 'uint32' | 'float32' | 'uint32x2' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `forest-test-${resourceIndex++}`, format, length);
  const pointProps = (vertexCount = 4, verify = false): GPUPointMinimumSpanningForestProps => ({
    input: {
      kind: 'points',
      positions: view('float32x2', vertexCount),
      neighborCount: 2,
      ...(verify ? {verification: 'radius-cut'} : {})
    },
    parameters: view('float32', 2),
    output: createForestOutput(view, vertexCount, 4, verify)
  });
  const edgeProps = (): GPUPointMinimumSpanningForestProps => ({
    input: {
      kind: 'edges',
      vertexCount: 4,
      endpoints: view('uint32x2', 7),
      weights: view('float32', 7)
    },
    parameters: view('float32', 2),
    output: createForestOutput(view, 4, 4, false)
  });
  return {device, graph, view, pointProps, edgeProps};
}

describe('GPUPointMinimumSpanningForest validation', () => {
  it('names route, coordinate, count, shape, status and budget limits', () => {
    const {device, view, pointProps, edgeProps} = createScene();
    try {
      const point = pointProps();
      const edge = edgeProps();
      if (point.input.kind !== 'points' || edge.input.kind !== 'edges')
        throw new Error('bad fixture');
      const pointInput = point.input;
      const edgeInput = edge.input;
      const construct =
        (changes: Partial<GPUPointMinimumSpanningForestProps>, base = point) =>
        () =>
          new GPUPointMinimumSpanningForest({...base, ...changes});
      const prefix = 'GPUPointMinimumSpanningForest ';
      expect(
        construct({input: {...pointInput, kind: 'other'} as unknown as typeof pointInput})
      ).toThrow(prefix + "input.kind must be 'points' or 'edges'");
      expect(construct({input: {...pointInput, positions: view('float32x2', 0)}})).toThrow(
        prefix + 'input.positions length must be an integer in [1, 65536]'
      );
      expect(construct({input: {...pointInput, neighborCount: 257}})).toThrow(
        prefix + 'input.neighborCount must be an integer in [1, 256]'
      );
      expect(
        construct({input: {...pointInput, spatialContext: GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT}})
      ).toThrow(prefix + "input.spatialContext.coordinateSpace must be 'planar'");
      expect(construct({input: {...pointInput, verification: 'other' as 'radius-cut'}})).toThrow(
        prefix + "input.verification must be omitted or 'radius-cut'"
      );
      expect(() => new GPUPointMinimumSpanningForest(pointProps(2049, true))).toThrow(
        prefix +
          'input.positions length with radius-cut verification must be an integer in [1, 2048]'
      );
      expect(construct({input: {...edgeInput, vertexCount: 65537}}, edge)).toThrow(
        prefix + 'input.vertexCount must be an integer in [1, 65536]'
      );
      expect(construct({input: {...edgeInput, weights: view('float32', 6)}}, edge)).toThrow(
        prefix + 'input.weights must have 7 rows'
      );
      expect(construct({maximumIterations: 4})).toThrow(
        prefix + 'maximumIterations must be an integer in [0, 3]'
      );
      expect(construct({parameters: view('float32', 1)})).toThrow(
        prefix + 'parameters must have 2 rows'
      );
      expect(
        construct({parameters: view('uint32', 2) as unknown as typeof point.parameters})
      ).toThrow(/GPUPointMinimumSpanningForest parameters must be packed.*float32/);
      expect(construct({output: {...point.output, endpoints: view('uint32x2', 3)}})).toThrow(
        prefix + 'output.endpoints must have 4 rows'
      );
      expect(construct({output: {...point.output, clusterLabels: view('uint32', 3)}})).toThrow(
        prefix + 'output.clusterLabels must have 4 rows'
      );
      expect(
        construct({
          output: {...point.output, status: {...point.output.status, converged: view('uint32', 2)}}
        })
      ).toThrow(prefix + 'output.status.converged must have 1 rows');
      expect(
        construct({
          output: {
            ...point.output,
            status: {...point.output.status, cutPropertyVerified: view('uint32', 1)}
          }
        })
      ).toThrow(
        prefix + "output.status.cutPropertyVerified requires input.verification 'radius-cut'"
      );
      expect(construct({input: {...pointInput, verification: 'radius-cut'}})).toThrow(
        prefix + 'output.status.cutPropertyVerified must be a view'
      );
      expect(construct({output: {...point.output, clusterLabels: point.output.ids}})).toThrow(
        /GPUPointMinimumSpanningForest .*output\.ids.*output\.clusterLabels/
      );
      expect(
        construct(
          {
            output: {
              ...edge.output,
              weights: edgeInput.weights,
              ids: view('uint32', 7),
              endpoints: view('uint32x2', 7),
              persistencePairs: view('float32x2', 7)
            }
          },
          edge
        )
      ).toThrow(
        prefix +
          'outputs must not share buffers with inputs: output.weights conflicts with input.weights'
      );
    } finally {
      device.destroy();
    }
  });

  it('rejects absent and unsupported result ports', () => {
    const {device, view, pointProps} = createScene();
    try {
      const props = pointProps(4, true);
      const {output} = props;
      const prefix = 'GPUPointMinimumSpanningForest ';
      expect(
        () =>
          new GPUPointMinimumSpanningForest({
            ...props,
            output: undefined as unknown as typeof output
          })
      ).toThrow(prefix + 'output must contain the caller-owned result views');
      expect(
        () =>
          new GPUPointMinimumSpanningForest({
            ...props,
            output: {...output, status: undefined as unknown as typeof output.status}
          })
      ).toThrow(prefix + 'output.status must contain the named uint32 scalars');
      const unknownStatus = {...output.status, unresolvedCount: view('uint32', 1)};
      expect(
        () =>
          new GPUPointMinimumSpanningForest({
            ...props,
            output: {...output, status: unknownStatus}
          })
      ).toThrow(prefix + 'output.status.unresolvedCount has no writer');
      expect(
        () =>
          new GPUPointMinimumSpanningForest({
            ...props,
            output: {
              ...output,
              status: {...output.status, euclideanMinimumSpanningTreeVerified: undefined}
            }
          })
      ).toThrow(prefix + 'output.status.euclideanMinimumSpanningTreeVerified must be a view');
    } finally {
      device.destroy();
    }
  });

  it('rejects non-enumerable and inherited writable status destinations', () => {
    const {device, view, pointProps} = createScene();
    try {
      const props = pointProps();
      const destination = view('uint32', 1);
      const hiddenStatus = Object.defineProperty({...props.output.status}, 'unresolvedCount', {
        value: destination
      });
      const inheritedStatus = Object.setPrototypeOf(
        {...props.output.status},
        {
          unresolvedCount: destination
        }
      );
      for (const status of [hiddenStatus, inheritedStatus]) {
        expect(
          () => new GPUPointMinimumSpanningForest({...props, output: {...props.output, status}})
        ).toThrow('GPUPointMinimumSpanningForest output.status.unresolvedCount has no writer');
      }
    } finally {
      device.destroy();
    }
  });

  it('packs inclusive thresholds and finite nonnegative radii', () => {
    expect(getGPUPointMinimumSpanningForestParameterValues()).toEqual(Float32Array.of(Infinity, 0));
    expect(
      getGPUPointMinimumSpanningForestParameterValues({distanceThreshold: 0, verificationRadius: 4})
    ).toEqual(Float32Array.of(0, 4));
    expect(() =>
      getGPUPointMinimumSpanningForestParameterValues({distanceThreshold: 1e100})
    ).toThrow(
      'GPUPointMinimumSpanningForest distanceThreshold must be a nonnegative finite float32 or +Infinity'
    );
    expect(() =>
      getGPUPointMinimumSpanningForestParameterValues({verificationRadius: Infinity})
    ).toThrow(
      'GPUPointMinimumSpanningForest verificationRadius must be a nonnegative finite float32'
    );
    expect(() =>
      getGPUPointMinimumSpanningForestParameterValues({
        distanceThreshold: null as unknown as number
      })
    ).toThrow(
      'GPUPointMinimumSpanningForest distanceThreshold must be a nonnegative finite float32 or +Infinity'
    );
    expect(() =>
      getGPUPointMinimumSpanningForestParameterValues({
        verificationRadius: '4' as unknown as number
      })
    ).toThrow(
      'GPUPointMinimumSpanningForest verificationRadius must be a nonnegative finite float32'
    );
  });
});

describe('Kruskal oracle', () => {
  it('rejects a path exceeding the exact squared cutoff by one lattice unit', () => {
    const radius = 2 ** 28;
    const points = [
      [0, 0],
      [radius, 1],
      [radius, 0]
    ] as const;
    const forest = [
      [1, 2, 1],
      [0, 1, radius]
    ] as const;
    expect(verifyRadiusCut(points, forest, radius - 16)).toBe(true);
    expect(verifyRadiusCut(points, forest, radius)).toBe(false);
    expect(
      verifyRadiusCut(
        points,
        [
          [1, 2, 1],
          [0, 2, radius]
        ],
        radius
      )
    ).toBe(true);
  });

  it('retains single-sided equally spaced neighbors and labels the inclusive cut', () => {
    const candidates = getNearestEdges(COLLINEAR_POINTS, 1);
    expect(candidates).toEqual([
      [0, 1, 1],
      [1, 0, 1],
      [2, 1, 1],
      [3, 2, 1]
    ]);
    expect(runKruskal(4, candidates, 1)).toMatchObject({
      edges: [
        [0, 1, 1],
        [1, 2, 1],
        [2, 3, 1]
      ],
      componentCount: 1,
      clusterLabels: [0, 0, 0, 0]
    });
  });

  it('keeps a zero-death pair while leaving two far clusters disconnected', () => {
    const result = runKruskal(5, getNearestEdges(DUPLICATES_AND_CLUSTERS, 1), 0);
    expect(result).toMatchObject({
      edges: [
        [0, 1, 0],
        [0, 2, 1],
        [3, 4, 1]
      ],
      componentCount: 2,
      clusterLabels: [0, 0, 2, 3, 4],
      persistencePairs: [0, 0, 0, 1, 0, 1]
    });
    expect(verifyRadiusCut(DUPLICATES_AND_CLUSTERS, result.edges, 1)).toBe(true);
    expect(verifyRadiusCut(DUPLICATES_AND_CLUSTERS, result.edges, 4)).toBe(false);
  });

  it('finds a cut violation inside a connected but non-Euclidean kNN tree', () => {
    const result = runKruskal(6, getNearestEdges(MISSING_CHEAPER_CHORD, 2), Infinity);
    expect(result.componentCount).toBe(1);
    expect(result.edges.at(-1)).toEqual([3, 5, Math.fround(Math.sqrt(116))]);
    expect(verifyRadiusCut(MISSING_CHEAPER_CHORD, result.edges, 8)).toBe(true);
    expect(verifyRadiusCut(MISSING_CHEAPER_CHORD, result.edges, 9)).toBe(false);
  });

  it('selects a lower source slot only after resolving weight and endpoints', () => {
    expect(runKruskal(4, UNSORTED_EDGES, 1)).toEqual({
      edges: [
        [0, 1, 0],
        [2, 3, 1],
        [1, 2, 2]
      ],
      sourceRows: [3, 0, 2],
      componentCount: 1,
      clusterLabels: [0, 0, 2, 2],
      persistencePairs: [0, 0, 0, 1, 0, 2]
    });
  });
});

it('declares parseable kernels within eight bindings and snapshots graph shape', () => {
  const {device, graph, view, pointProps} = createScene();
  try {
    const props = pointProps(257, true);
    const contributor = new GPUPointMinimumSpanningForest(props);
    expect(props.input.kind).toBe('points');
    if (props.input.kind === 'points') {
      props.input.neighborCount = 1;
      props.input.positions = view('float32x2', 100);
      props.input.verification = undefined;
    }
    props.maximumIterations = 0;
    props.output.status.cutPropertyVerified = undefined;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.includes('-boruvka-hook-9'))).toBe(true);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.configurations.length).toBeGreaterThan(30);
    for (const {id, source} of kernels.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      expect(findNonFiniteBitcasts(source), id).toEqual([]);
      expect(findReservedIdentifiers(source), id).toEqual([]);
    }
    expect(
      kernels.configurations.some(({id}) => id.includes('initialize-neighbor-parameters'))
    ).toBe(true);
    expect(nodes.some(({id}) => id.includes('bvh-node-data'))).toBe(false);
    expect([...kernels.values()].some(source => source.includes('atomicMin(&bestEdge'))).toBe(true);
    expect(
      [...kernels.values()].some(source => source.includes('getCutRoot(first, squaredDistance)'))
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('executes the Boruvka WGSL via the CPU interpreter and gates off completed rounds', () => {
  const {device, graph, view} = createScene();
  try {
    const endpoints = view('uint32', 4);
    const sortedIndices = view('uint32', 4);
    const sortedWeights = view('uint32', 4);
    const rounds = createForestRoundNodes(graph, {
      id: 'interpreted-rounds',
      vertexCount: 4,
      maximumIterations: 3,
      endpoints,
      sortedIndices,
      sortedWeights
    });
    const memory = createCPUGraphMemory();
    memory.write(endpoints, Uint32Array.of(1, (2 << 16) | 3, (1 << 16) | 2, 3));
    memory.write(sortedIndices, Uint32Array.of(0, 1, 2, 3));
    memory.write(sortedWeights, new Uint32Array(Float32Array.of(1, 1, 3, 5).buffer));
    executeCommandNodesOnCPU(rounds.nodes, memory);
    expect([...memory.readUint32(rounds.flags)]).toEqual([1, 1, 1, 0]);
    expect([...memory.readUint32(rounds.progress)]).toEqual([0, 2]);
    expect(memory.workgroupCounts.get('interpreted-rounds-choose-edges-2') ?? 0).toBe(0);
  } finally {
    device.destroy();
  }
});

it.each([
  {
    name: 'missing cheaper edge',
    points: MISSING_CHEAPER_CHORD,
    radii: [8, 9, 8],
    violations: [0, 1, 0]
  },
  {
    name: 'rounded triangle',
    points: ROUNDED_TRIANGLE,
    radii: [4095.5, 4096, 4097],
    violations: [0, 1, 1]
  }
])('uses exact squared distances in the ranked-tree probe for the $name', ({
  points,
  radii,
  violations
}) => {
  const {device, graph, view} = createScene();
  try {
    const vertexCount = points.length;
    const threshold = 4;
    const oracle = runKruskal(vertexCount, getNearestEdges(points, 2), threshold);
    const edgeCount = oracle.edges.length;
    const endpoints = view('uint32', edgeCount);
    const sortedIndices = view('uint32', edgeCount);
    const sortedWeights = view('uint32', edgeCount);
    const total = view('uint32', 1);
    const parameters = view('float32', 2);
    const positions = view('float32x2', vertexCount);
    const clusterLabels = view('uint32', vertexCount);
    const invalidCount = view('uint32', 1);
    const tree = createForestTreeNodes(graph, {
      id: 'interpreted-tree',
      vertexCount,
      maximumForestEdges: edgeCount,
      endpoints,
      sortedIndices,
      sortedWeights,
      compactRanks: sortedIndices,
      total,
      parameters,
      clusterLabels
    });
    const coordinates = createForestPointCoordinateNodes(
      graph,
      'interpreted-coordinates',
      positions,
      2
    );
    const probe = createForestVerificationNodes(graph, {
      id: 'interpreted-probe',
      vertexCount,
      nodeCount: tree.nodeCount,
      parents: tree.parents,
      exponentRange: coordinates.exponentRange,
      compactRanks: sortedIndices,
      endpoints,
      sortedIndices,
      total,
      positions,
      parameters,
      invalidCount
    });
    const memory = createCPUGraphMemory();
    memory.write(
      endpoints,
      Uint32Array.from(oracle.edges, ([first, second]) => (first << 16) | second)
    );
    memory.write(
      sortedIndices,
      Uint32Array.from(oracle.edges, (_, index) => index)
    );
    memory.write(
      sortedWeights,
      new Uint32Array(Float32Array.from(oracle.edges, ([, , weight]) => weight).buffer)
    );
    memory.write(total, Uint32Array.of(edgeCount));
    memory.write(positions, Float32Array.from(points.flat()));
    memory.write(parameters, Float32Array.of(threshold, 8));
    executeCommandNodesOnCPU([...coordinates.nodes, ...tree.nodes], memory);
    expect([...memory.readUint32(clusterLabels)]).toEqual(oracle.clusterLabels);
    for (const [index, radius] of radii.entries()) {
      memory.write(parameters, Float32Array.of(threshold, radius));
      executeCommandNodesOnCPU(probe.nodes, memory);
      expect(Number(!verifyRadiusCut(points, oracle.edges, radius))).toBe(violations[index]);
      expect([...memory.readUint32(probe.violation)]).toEqual([violations[index]]);
    }
  } finally {
    device.destroy();
  }
});

it('declares the empty edge route with no compact destination slots', () => {
  const {device, graph, view, edgeProps} = createScene();
  try {
    const props = edgeProps();
    props.input = {
      kind: 'edges',
      vertexCount: 4,
      endpoints: view('uint32x2', 0),
      weights: view('float32', 0)
    };
    props.output = createForestOutput(view, 4, 0, false);
    props.maximumIterations = 0;
    const contributor = new GPUPointMinimumSpanningForest(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(getParsedKernelSources(nodes).configurations.length).toBeGreaterThan(5);
    expect(nodes.some(node => node.id.includes('publish-edges'))).toBe(false);
  } finally {
    device.destroy();
  }
});

describe('forest graph with CPU stand-ins for cooperative primitives', () => {
  useCPUExecutorTestHooks();
  let restoreGrid: () => void;
  beforeEach(() => {
    // These scenes occupy a single cell. Publish its IDs serially so the interpreter can run
    // the actual kNN walk and forest kernels without the upstream grid's cooperative scan.
    restoreGrid = vi.spyOn(GPUGridIndex.prototype, 'getCommandNodes').mockImplementation(function (
      this: GPUGridIndex,
      graph
    ) {
      expect(this.gridSize).toEqual([1, 1]);
      return [
        createWGSLKernelNode(graph, {
          id: `${this.id}-serial-fixture`,
          operation: 'test',
          invocationCount: 1,
          bindings: [
            {
              name: 'gridPositions',
              view: this.positions as GraphDataView<'float32x2'>,
              type: 'u32',
              access: 'read'
            },
            getWGSLKernelBinding(
              'offsets',
              this.cellOffsets as GraphDataView<'uint32'>,
              'read_write'
            ),
            getWGSLKernelBinding(
              'objectIds',
              this.objectIds as GraphDataView<'uint32'>,
              'read_write'
            ),
            getWGSLKernelBinding('count', this.count, 'read_write'),
            getWGSLKernelBinding('overflow', this.overflow, 'read_write')
          ],
          body: `var accepted = 0u;
for (var row = 0u; row < ${this.positions.length}u; row++) {
  if ((gridPositions[gridPositionsOffset + 2u * row] & 0x7fffffffu) >= 0x7f800000u) { continue; }
  objectIds[objectIdsOffset + accepted] = row;
  accepted++;
}
offsets[offsetsOffset] = 0u;
offsets[offsetsOffset + 1u] = accepted;
count[countOffset] = accepted;
overflow[overflowOffset] = 0u;`
        })
      ];
    }).mockRestore;
  });
  afterEach(() => restoreGrid());

  it('withholds completeness on a rounded k=1 boundary and recovers on replay', () => {
    const {device, graph, pointProps} = createScene();
    try {
      const props = pointProps(3);
      if (props.input.kind !== 'points') throw new Error('bad fixture');
      props.input.neighborCount = 1;
      const nodes = new GPUPointMinimumSpanningForest(props).getCommandNodes(graph);
      const memory = createCPUGraphMemory();
      memory.write(props.parameters, getGPUPointMinimumSpanningForestParameterValues());
      memory.write(props.input.positions, Float32Array.from(ROUNDED_NEIGHBOR_BOUNDARY.flat()));
      executeCommandNodesOnCPU(nodes, memory);
      expect(getNearestEdges(ROUNDED_NEIGHBOR_BOUNDARY, 1)[0].slice(0, 2)).toEqual([0, 2]);
      expect([...memory.readUint32(props.output.endpoints, 4)]).toEqual([1, 2, 0, 1]);
      expect([...memory.readUint32(props.output.status.converged)]).toEqual([1]);
      expect([...memory.readUint32(props.output.status.complete)]).toEqual([0]);

      memory.write(props.input.positions, Float32Array.from(COLLINEAR_POINTS.slice(0, 3).flat()));
      executeCommandNodesOnCPU(nodes, memory);
      expect([...memory.readUint32(props.output.endpoints, 4)]).toEqual([0, 1, 1, 2]);
      expect([...memory.readUint32(props.output.status.complete)]).toEqual([1]);
    } finally {
      device.destroy();
    }
  });

  it('rounds the original point distance once for weights, H0 deaths and inclusive labels', () => {
    const {device, graph, pointProps} = createScene();
    try {
      const props = pointProps(2);
      if (props.input.kind !== 'points') throw new Error('bad fixture');
      const nodes = new GPUPointMinimumSpanningForest(props).getCommandNodes(graph);
      const memory = createCPUGraphMemory();
      memory.write(
        props.input.positions,
        Float32Array.from(ROUNDED_NEIGHBOR_BOUNDARY.slice(0, 2).flat())
      );
      memory.write(
        props.parameters,
        getGPUPointMinimumSpanningForestParameterValues({
          distanceThreshold: ROUNDED_LENGTH_CUTOFF
        })
      );
      executeCommandNodesOnCPU(nodes, memory);
      expect([...memory.readFloat32(props.output.weights, 1)]).toEqual([ROUNDED_LENGTH]);
      expect([...memory.readFloat32(props.output.persistencePairs, 2)]).toEqual([
        0,
        ROUNDED_LENGTH
      ]);
      expect([...memory.readUint32(props.output.clusterLabels)]).toEqual([0, 1]);
    } finally {
      device.destroy();
    }
  });

  it('keeps original CSR slots in the exhausted first-round point forest', () => {
    const {device, graph, pointProps} = createScene();
    try {
      const props = pointProps(TWO_ROUND_POINTS.length);
      if (props.input.kind !== 'points') throw new Error('bad fixture');
      props.maximumIterations = 1;
      const nodes = new GPUPointMinimumSpanningForest(props).getCommandNodes(graph);
      const memory = createCPUGraphMemory();
      memory.write(props.input.positions, Float32Array.from(TWO_ROUND_POINTS.flat()));
      memory.write(props.parameters, getGPUPointMinimumSpanningForestParameterValues());
      executeCommandNodesOnCPU(nodes, memory);
      expect([...memory.readUint32(props.output.ids, 2)]).toEqual([0, 5]);
      expect([...memory.readUint32(props.output.endpoints, 4)]).toEqual([0, 1, 2, 3]);
      expect([...memory.readUint32(props.output.status.iterationLimitReached)]).toEqual([1]);
    } finally {
      device.destroy();
    }
  });

  it('publishes nonnegative weights, canonical endpoints and caller row IDs through the complete edge route', () => {
    const {device, graph, edgeProps} = createScene();
    try {
      const props = edgeProps();
      if (props.input.kind !== 'edges') throw new Error('bad fixture');
      const contributor = new GPUPointMinimumSpanningForest(props);
      const nodes = contributor.getCommandNodes(graph);
      const threshold = 1;
      const oracle = runKruskal(props.input.vertexCount, UNSORTED_EDGES, threshold);
      const memory = createCPUGraphMemory();
      memory.write(
        props.input.endpoints,
        Uint32Array.from(UNSORTED_EDGES.flatMap(([first, second]) => [first, second]))
      );
      memory.write(
        props.input.weights,
        Float32Array.from(UNSORTED_EDGES, ([, , weight]) => weight)
      );
      memory.write(
        props.parameters,
        getGPUPointMinimumSpanningForestParameterValues({distanceThreshold: threshold})
      );
      executeCommandNodesOnCPU(nodes, memory);
      expect([...memory.readUint32(props.output.ids, 3)]).toEqual(oracle.sourceRows);
      expect([...memory.readUint32(props.output.endpoints, 6)]).toEqual(
        oracle.edges.flatMap(([first, second]) => [first, second])
      );
      expect([...memory.readFloat32(props.output.persistencePairs, 6)]).toEqual(
        oracle.persistencePairs
      );
      expect([...memory.readUint32(props.output.clusterLabels)]).toEqual(oracle.clusterLabels);
      expect([...memory.readUint32(props.output.status.complete)]).toEqual([1]);
    } finally {
      device.destroy();
    }
  });
});

it('rounds the exact point distance and normalizes tiny or mixed-range coordinates', () => {
  const {device, graph, view} = createScene();
  try {
    const positions = view('float32x2', 3);
    const weight = view('uint32', 1);
    const coordinates = createForestPointCoordinateNodes(graph, 'tiny-coordinates', positions, 1);
    const distance = createWGSLKernelNode(graph, {
      id: 'tiny-distance',
      operation: 'test',
      invocationCount: 1,
      bindings: [
        {name: 'positions', view: positions, type: 'u32', access: 'read'},
        {name: 'weight', view: weight, type: 'u32', access: 'read_write'}
      ],
      declarations: FOREST_POINT_DISTANCE_WGSL,
      body: 'weight[weightOffset] = getPointDistanceKey(0u, 1u);'
    });
    const memory = createCPUGraphMemory();
    memory.write(positions, Float32Array.of(0, 0, TINY_SPACING, 0, 4 * TINY_SPACING, 0));
    executeCommandNodesOnCPU([...coordinates.nodes, distance], memory);
    expect([...memory.readFloat32(weight)]).toEqual([TINY_SPACING]);
    expect([...memory.readFloat32(coordinates.scaledPositions)]).toEqual([
      0,
      0,
      2 ** 58,
      0,
      2 ** 60,
      0
    ]);
    expect([...memory.readUint32(coordinates.precisionLimited)]).toEqual([0]);
    memory.write(positions, Float32Array.of(0, 0, TINY_SPACING, 0, 2 ** 60, 0));
    executeCommandNodesOnCPU(coordinates.nodes, memory);
    expect([...memory.readUint32(coordinates.precisionLimited)]).toEqual([1]);
    const subnormalSpacing = 2 ** -149;
    memory.write(positions, Float32Array.of(0, 0, subnormalSpacing, 0, 0, 0));
    executeCommandNodesOnCPU([distance], memory);
    expect([...memory.readUint32(weight)]).toEqual([1]);

    // A signed coordinate difference exactly on a rounding midpoint chooses the even key.
    for (const [first, expected] of [
      [1, 1],
      [1 + 2 ** -23, 1 + 2 ** -22]
    ]) {
      memory.write(positions, Float32Array.of(first, 0, -(2 ** -24), 0, 0, 0));
      executeCommandNodesOnCPU([distance], memory);
      expect([...memory.readFloat32(weight)]).toEqual([expected]);
    }
  } finally {
    device.destroy();
  }
});
