// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  GPURasterSkeletonNetwork,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS,
  GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS,
  getGPURasterSkeletonNetworkParameterValues,
  getGPURasterSkeletonNetworkUint32ParameterValues,
  type GPURasterSkeletonNetworkProps
} from '../../../src/raster-analysis/skeleton-network/index';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {makeSkeletonGrid, skeletonFixtures, traceSkeletonOnCPU} from './skeleton-network-oracle';

function makeProps(graph: GPUCommandGraph): GPURasterSkeletonNetworkProps {
  const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const status = (prefix: string) => ({
    count: word(`${prefix}-count`),
    requiredCount: word(`${prefix}-needed`),
    overflow: word(`${prefix}-overflow`)
  });
  return {
    id: 'test-network',
    grid: makeSkeletonGrid(9, 9),
    input: {
      id: 'mask',
      format: 'uint32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'input', 'uint32', 81)}
    },
    parameters: createTransientView(graph, 'params', 'float32', 10),
    maximumIterations: 2,
    maximumThinningIterations: 3,
    output: {
      nodes: {
        positions: createTransientView(graph, 'positions', 'float32x2', 12),
        status: status('node')
      },
      edges: {
        endpoints: createTransientView(graph, 'endpoints', 'uint32x2', 10),
        polylineOffsets: createTransientView(graph, 'polyline-offsets', 'uint32', 11),
        vertices: createTransientView(graph, 'vertices', 'float32x2', 30),
        lengths: createTransientView(graph, 'lengths', 'float32', 10),
        sourceFeatureRows: createTransientView(graph, 'source-feature-rows', 'uint32', 10),
        endAttachmentCells: createTransientView(graph, 'end-attachment-cells', 'uint32', 10),
        status: {
          ...status('edge'),
          vertexCount: word('vertex-count'),
          requiredVertexCount: word('vertex-needed')
        }
      },
      status: {
        complete: word('complete'),
        approximation: word('approximation'),
        converged: word('converged'),
        iterationCount: word('iteration-count'),
        iterationLimitReached: word('iteration-limit')
      }
    }
  };
}

const refusals: [RegExp, (props: GPURasterSkeletonNetworkProps, graph: GPUCommandGraph) => void][] =
  [
    [
      /grid must be a raster metadata object/,
      props => {
        Object.assign(props, {grid: undefined});
      }
    ],
    [
      /output must contain nodes, edges and status/,
      props => {
        Object.assign(props, {output: undefined});
      }
    ],
    [
      /output.nodes must contain positions and status/,
      props => {
        Object.assign(props.output, {nodes: undefined});
      }
    ],
    [
      /output.edges must contain endpoints, polylineOffsets, vertices, lengths, sourceFeatureRows, endAttachmentCells and status/,
      props => {
        Object.assign(props.output, {edges: undefined});
      }
    ],
    [
      /output.status must be a status record/,
      props => {
        Object.assign(props.output, {status: undefined});
      }
    ],
    [
      /input.storage.values must be packed, uint32-aligned uint32 GPU data/,
      (props, graph) => {
        const backing = createTransientView(graph, 'interleaved-data', 'uint32', 162);
        props.input.storage.values = graph.createDataView(backing.buffer, {
          format: 'uint32',
          length: 81,
          byteStride: 8
        });
      }
    ],
    [
      /grid.width must be an integer in \[1, 262144\]/,
      props => {
        props.grid.width = 0;
      }
    ],
    [
      /grid.height must be an integer in \[1, 262144\]/,
      props => {
        props.grid.height = 0;
      }
    ],
    [
      /grid cells must be at most 262144/,
      props => {
        props.grid.width = 513;
        props.grid.height = 512;
      }
    ],
    [
      /grid.affine must be invertible/,
      props => {
        props.grid.affine = [1, 1, 0, 1, 1, 0];
      }
    ],
    [
      /grid.affine must contain six finite values/,
      props => {
        props.grid.affine = [Infinity, 0, 0, 0, 1, 0];
      }
    ],
    [
      /grid.pixelInterpretation must be area or point/,
      props => {
        Object.assign(props.grid, {pixelInterpretation: 'other'});
      }
    ],
    [
      /cellSizeMode must be uniform, web-mercator, or geographic/,
      props => {
        Object.assign(props, {cellSizeMode: 'other'});
      }
    ],
    [
      /grid.affine must be axis-aligned/,
      props => {
        props.cellSizeMode = 'geographic';
        props.grid.affine = [1, 0.5, 0, 0, 1, 0];
      }
    ],
    [
      /does not support longitude-latitude coordinates/,
      props => {
        props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'ellipsoidal'};
      }
    ],
    [
      /spatialContext.ellipsoid must be omitted/,
      props => {
        props.cellSizeMode = 'geographic';
        props.spatialContext = {
          coordinateSpace: 'longitude-latitude',
          metric: 'ellipsoidal',
          ellipsoid: {semiMajorAxis: 2, flattening: 0.5}
        };
      }
    ],
    [
      /input must be a buffer-backed uint32 raster band/,
      props => {
        Object.assign(props.input, {format: 'sint32'});
      }
    ],
    [
      /input.scale and input.offset must be 1 and 0/,
      props => {
        props.input.scale = 2;
      }
    ],
    [
      /input.noDataValue must be an integer in \[0, 4294967295\]/,
      props => {
        props.input.noDataValue = -1;
      }
    ],
    [
      /input.storage.values must have 81 rows/,
      (props, graph) => {
        props.input.storage.values = createTransientView(graph, 'short-mask', 'uint32', 80);
      }
    ],
    [
      /input.validity must have 81 rows/,
      (props, graph) => {
        props.input.validity = createTransientView(graph, 'short-validity', 'uint32', 80);
      }
    ],
    [
      /input.validity must be packed, uint32-aligned uint32 GPU data/,
      (props, graph) => {
        props.input.validity = createTransientView(
          graph,
          'wrong-validity',
          'float32',
          81
        ) as unknown as GraphDataView<'uint32'>;
      }
    ],
    [
      /parameters must have 10 rows/,
      (props, graph) => {
        props.parameters = createTransientView(graph, 'short-params', 'float32', 8);
      }
    ],
    [
      /output.edges.endpoints must be packed, uint32-aligned uint32x2 GPU data/,
      (props, graph) => {
        props.output.edges.endpoints = createTransientView(
          graph,
          'wrong-endpoints',
          'float32x2',
          10
        ) as unknown as GraphDataView<'uint32x2'>;
      }
    ],
    [
      /output.edges.lengths must have 10 rows/,
      (props, graph) => {
        props.output.edges.lengths = createTransientView(graph, 'short-lengths', 'float32', 9);
      }
    ],
    [
      /output.edges.sourceFeatureRows must have 10 rows/,
      (props, graph) => {
        props.output.edges.sourceFeatureRows = createTransientView(
          graph,
          'short-provenance',
          'uint32',
          9
        );
      }
    ],
    [
      /output.edges.endAttachmentCells must have 10 rows/,
      (props, graph) => {
        props.output.edges.endAttachmentCells = createTransientView(
          graph,
          'short-attachments',
          'uint32',
          9
        );
      }
    ],
    [
      /uint32Parameters must contain the per-frame sentinel/,
      props => {
        props.input.noDataValue = 17;
      }
    ],
    [
      /uint32Parameters must have 1 rows/,
      (props, graph) => {
        props.uint32Parameters = createTransientView(graph, 'wide-nodata', 'uint32', 2);
      }
    ],
    [
      /output.edges.polylineOffsets must have 11 rows/,
      (props, graph) => {
        props.output.edges.polylineOffsets = createTransientView(
          graph,
          'short-offsets',
          'uint32',
          10
        );
      }
    ],
    [
      /output.status.converged must have 1 rows/,
      (props, graph) => {
        props.output.status.converged = createTransientView(graph, 'wide-convergence', 'uint32', 2);
      }
    ],
    [
      /output.status.complete must be one packed view/,
      props => {
        Object.assign(props.output.status, {complete: undefined});
      }
    ],
    [
      /output.edges.status.validity/,
      props => {
        Object.assign(props.output.edges.status, {validity: props.output.status.converged});
      }
    ],
    [
      /outputs must not share buffers with inputs.*output.edges.polylineOffsets.*input.storage.values/,
      (props, graph) => {
        props.output.edges.polylineOffsets = graph.createDataView(
          props.input.storage.values.buffer,
          {format: 'uint32', length: 11}
        );
      }
    ],
    [
      /output.nodes.status.count.*output.nodes.status.overflow|output.nodes.status.overflow.*output.nodes.status.count/,
      props => {
        props.output.nodes.status.overflow = props.output.nodes.status.count;
      }
    ],
    [
      /maximumIterations must be an integer in \[0, 64\]/,
      props => {
        props.maximumIterations = 65;
      }
    ],
    [
      /maximumThinningIterations must be an integer in \[1, 1024\]/,
      props => {
        props.maximumThinningIterations = 0;
      }
    ]
  ];

for (const [message, change] of refusals) {
  it(`refuses ${message.source}`, () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    try {
      const props = makeProps(graph);
      change(props, graph);
      expect(() => new GPURasterSkeletonNetwork(props)).toThrow(
        new RegExp(`^test-network ${message.source}`)
      );
    } finally {
      graph.device.destroy();
    }
  });
}

it('validates georeferences and thresholds when packing parameters', () => {
  expect(
    Array.from(
      getGPURasterSkeletonNetworkParameterValues({
        grid: skeletonFixtures.diagonal.grid,
        minimumSpurLength: 2
      })
    )
  ).toEqual([10, 50, 2, 0.5, -0.25, -3, -5.875, 0, 2, 0]);
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      grid: makeSkeletonGrid(1, 1),
      minimumSpurLength: -1
    })
  ).toThrow(
    /^raster-skeleton-network minimumSpurLength must be a finite number in \[0, Infinity\]/
  );
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      grid: {...makeSkeletonGrid(1, 1), affine: [1, 0, 0, 0, 1, 90]},
      cellSizeMode: 'geographic'
    })
  ).toThrow(
    /^raster-skeleton-network grid.affine must place geographic cell centres within latitude/
  );
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      grid: {...makeSkeletonGrid(2, 2), affine: [1e38, 0, 0, 0, -2e-38, 0]}
    })
  ).toThrow(
    /^raster-skeleton-network grid.affine upper bound on edge lengths must be a finite number/
  );
});

it('refuses a ground step beyond the float32 division range', () => {
  const maximumDivisor = 2 ** 126;
  const grid = {
    ...makeSkeletonGrid(2, 1),
    pixelInterpretation: 'point' as const,
    affine: [maximumDivisor, 0, 0, 0, 1, 0] as const
  };
  expect(getGPURasterSkeletonNetworkParameterValues({grid})[2]).toBe(maximumDivisor);
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      grid: {...grid, affine: [1.5 * maximumDivisor, 0, 0, 0, 1, 0]}
    })
  ).toThrow(
    /^raster-skeleton-network grid.affine maximum ground step component must be at most 2\^126/
  );
});

it('snapshots the nested ports and declares bounded ranking and gated pruning', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  try {
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    const network = new GPURasterSkeletonNetwork(props);
    props.maximumIterations = 50;
    props.maximumThinningIterations = 60;
    props.grid.width = 1;
    props.output.edges.endpoints = createTransientView(graph, 'replacement', 'uint32x2', 1);
    const nodes = network.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(network.estimatedCommandNodeCount);
    expect(getWGSLKernelNodeRecord(graph, 'test-network-classify')?.invocationCount).toBe(81);
    expect(getWGSLKernelNodeRecord(graph, 'test-network-jump-6')?.invocationCount).toBe(162);
    expect(getWGSLKernelNodeRecord(graph, 'test-network-jump-7')).toBeUndefined();
    expect(nodes.find(node => node.id === 'test-network-prune-1-spurs')?.condition).toMatchObject({
      source: 'gpu',
      mode: 'indirect'
    });
    expect(nodes.some(node => node.id === 'test-network-prune-2-spurs')).toBe(false);
    expect(nodes.some(node => node.id === 'test-network-thinning-3-1')).toBe(true);
    expect(nodes.some(node => node.id === 'test-network-thinning-4-1')).toBe(false);
    expect(
      getWGSLKernelNodeRecord(graph, 'test-network-find-publication-boundary')?.constants
    ).toMatchObject({EDGE_CAPACITY: 10});
  } finally {
    graph.device.destroy();
  }
});

it('preflights scratch and graph ownership before allocating resources', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const differentGraph = new GPUCommandGraph(graph.device);
  try {
    const network = new GPURasterSkeletonNetwork(makeProps(graph));
    const otherAllocations = vi.spyOn(differentGraph, 'createTransientBuffer');
    expect(() => network.getCommandNodes(differentGraph)).toThrow(
      /^test-network views must belong to the target graph/
    );
    expect(otherAllocations).not.toHaveBeenCalled();

    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBufferBindingSize: 7000}
    });
    const allocations = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => network.getCommandNodes(graph)).toThrow(
      /^test-network .*directed edge candidates scratch.*7776/
    );
    expect(allocations).not.toHaveBeenCalled();
  } finally {
    graph.device.destroy();
  }
});

it('merges the junction cells of a plus and traces the four original attachments', () => {
  const {grid, mask} = skeletonFixtures.plus;
  const result = traceSkeletonOnCPU(mask, grid);
  expect(result.nodes).toEqual([4, 31, 36, 44, 76]);
  expect(result.edges).toEqual([
    {start: 4, end: 31, cells: [4, 13, 22, 31], length: 3},
    {start: 36, end: 31, cells: [36, 37, 38, 39], length: 3},
    {start: 31, end: 44, cells: [41, 42, 43, 44], length: 3},
    {start: 31, end: 76, cells: [49, 58, 67, 76], length: 3}
  ]);
});

it('keeps one closed self-edge at the minimum cell of a degree-two ring', () => {
  const {grid, mask} = skeletonFixtures.ring;
  const result = traceSkeletonOnCPU(mask, grid, 100);
  expect(result.nodes).toEqual([4]);
  expect(result.edges).toHaveLength(1);
  expect(result.edges[0]).toMatchObject({
    start: 4,
    end: 4,
    cells: [4, 14, 24, 34, 44, 52, 60, 68, 76, 66, 56, 46, 36, 28, 20, 12, 4]
  });
  expect(result.edges[0].length).toBeCloseTo(16 * Math.SQRT2, 10);
});

it('prunes only below threshold and checks for pending work after the last round', () => {
  const {grid, mask} = skeletonFixtures.spurs;
  expect(traceSkeletonOnCPU(mask, grid).edges.map(edge => edge.length)).toEqual([2, 4, 1]);
  const pruned = traceSkeletonOnCPU(mask, grid, 2, 1);
  expect(pruned.edges.map(edge => edge.length)).toEqual([2, 4]);
  expect(pruned).toMatchObject({iterationCount: 1, converged: true});

  expect(traceSkeletonOnCPU(mask, grid, 2, 8)).toMatchObject({iterationCount: 2, converged: true});

  const cascade = skeletonFixtures.cascade;
  expect(traceSkeletonOnCPU(cascade.mask, cascade.grid, 5.5, 0)).toMatchObject({
    iterationCount: 0,
    converged: false
  });
  const truncated = traceSkeletonOnCPU(cascade.mask, cascade.grid, 5.5, 1);
  expect(truncated.edges.map(edge => edge.length)).toEqual([7, 5, 7]);
  expect(truncated).toMatchObject({iterationCount: 1, converged: false});
  const complete = traceSkeletonOnCPU(cascade.mask, cascade.grid, 5.5, 2);
  expect(complete.edges.map(edge => edge.length)).toEqual([7, 7]);
  expect(complete).toMatchObject({iterationCount: 2, converged: true});
});

it('respects diagonal step lengths and point interpretation through a sheared affine', () => {
  const {grid, mask} = skeletonFixtures.diagonal;
  const result = traceSkeletonOnCPU(mask, grid);
  expect(result.nodes).toEqual([10, 40]);
  expect(result.edges[0].cells.map(result.centre)).toEqual([
    [12.5, 46.75],
    [15, 43.5],
    [17.5, 40.25],
    [20, 37]
  ]);
  expect(result.edges[0].length).toBeCloseTo(3 * Math.hypot(2.5, 3.25), 10);
});

for (const cellSizeMode of ['uniform', 'geographic', 'web-mercator'] as const) {
  it(`audits declared WGSL kernels in ${cellSizeMode} mode`, () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    try {
      recordWGSLKernelNodes(graph);
      const network = new GPURasterSkeletonNetwork({...makeProps(graph), cellSizeMode});
      const nodes = network.getCommandNodes(graph);
      for (const node of nodes) {
        const record = getWGSLKernelNodeRecord(graph, node.id);
        if (record?.operation !== 'GPURasterSkeletonNetwork') continue;
        expect(auditWGSLModule(record.source, record.constants), node.id).toEqual([]);
        expect(() => new WgslParser().parse(record.source), node.id).not.toThrow();
      }
    } finally {
      graph.device.destroy();
    }
  });
}

it('counts every component dispatch in a two-cell graph with pruning disabled', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: (props: {id: string}) => ({id: props.id, hash: '', destroy: () => {}})
  });
  const graph = new GPUCommandGraph(device);
  try {
    const props = makeProps(graph);
    props.grid = makeSkeletonGrid(2, 1);
    props.input.storage.values = createTransientView(graph, 'two-cell-mask', 'uint32', 2);
    props.maximumIterations = 0;
    props.maximumThinningIterations = 1;
    graph.add(new GPURasterSkeletonNetwork(props));
    const compiled = graph.compile();
    try {
      const {nodes, commandCount} = compiled.preflight;
      for (const name of ['junctions', 'chains']) {
        const labeller = nodes.filter(node => node.id.startsWith(`test-network-${name}-`));
        expect(labeller).toHaveLength(194);
        expect(labeller.reduce((total, node) => total + node.commandCount, 0)).toBe(194);
        expect(labeller.every(node => node.commandCount === 1)).toBe(true);
      }
      expect(commandCount).toBe(nodes.length);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('accounts for scan and component command nodes at the declared limits', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  try {
    const props = makeProps(graph);
    props.grid = makeSkeletonGrid(512, 512);
    props.input.storage.values = createTransientView(
      graph,
      'large-mask',
      'uint32',
      GPU_RASTER_SKELETON_NETWORK_MAXIMUM_CELLS
    );
    props.maximumIterations = GPU_RASTER_SKELETON_NETWORK_MAXIMUM_ITERATIONS;
    props.maximumThinningIterations = GPU_RASTER_SKELETON_NETWORK_MAXIMUM_THINNING_ITERATIONS;
    const network = new GPURasterSkeletonNetwork(props);
    const nodes = network.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(network.estimatedCommandNodeCount);
    expect(nodes.find(node => node.id === 'test-network-junctions-hook-0')?.workload).toMatchObject(
      {
        maximumWorkgroupCount: 4096,
        maximumInvocationCount: 262144
      }
    );
    expect(
      nodes.find(node => node.id === 'test-network-junctions-convergence-0')?.workload
    ).toMatchObject({
      maximumWorkgroupCount: 1,
      maximumInvocationCount: 64
    });
  } finally {
    graph.device.destroy();
  }
});

it('keeps parallel edges with the same pair of contracted junctions', () => {
  const {grid, expectedSkeleton} = skeletonFixtures.parallelBranches;
  const {nodes, edges} = traceSkeletonOnCPU(expectedSkeleton, grid);
  expect(nodes).toEqual([12, 58]);
  expect(edges.map(edge => [edge.start, edge.end])).toEqual([
    [12, 58],
    [12, 58],
    [12, 58]
  ]);
  expect(edges.map(edge => edge.cells)).toEqual([
    [12, 20, 28, 36, 46, 56, 66],
    [14, 24, 34, 44, 52, 60, 68],
    [22, 31, 40, 49, 58]
  ]);
});

it('rejects unresolved absolute cell centres and accepts the same affine with local placement', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  try {
    const props = makeProps(graph);
    props.grid = {
      width: 2,
      height: 1,
      affine: [1, 0, 16777217, 0, 1, 0],
      pixelInterpretation: 'point'
    };
    props.input.storage.values = createTransientView(graph, 'two-cells', 'uint32', 2);
    expect(() => new GPURasterSkeletonNetwork(props)).toThrow(
      /^test-network grid.affine relative to localOrigin must resolve cell centres within 1\/4 cell/
    );
    props.localOrigin = [16777217, 0];
    expect(() => new GPURasterSkeletonNetwork(props)).not.toThrow();
    expect(
      Array.from(
        getGPURasterSkeletonNetworkParameterValues({
          grid: props.grid,
          localOrigin: props.localOrigin
        })
      )
    ).toEqual([0, 0, 1, 0, 0, 1, 1, 0, 0, 0]);
  } finally {
    graph.device.destroy();
  }
});

it('accepts logically disjoint status subviews written in separate passes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  try {
    const props = makeProps(graph);
    const backing = createTransientView(graph, 'shared-status', 'uint32', 2);
    props.output.nodes.status.count = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 0
    });
    props.output.status.complete = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const network = new GPURasterSkeletonNetwork(props);
    expect(() => network.getCommandNodes(graph)).not.toThrow();

    props.output.status.complete = props.output.nodes.status.count;
    expect(() => new GPURasterSkeletonNetwork(props)).toThrow(/^test-network .*logical.*overlap/);

    props.output.status.complete = createTransientView(graph, 'complete-separate', 'uint32', 1);
    props.output.nodes.status.overflow = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(() => new GPURasterSkeletonNetwork(props)).toThrow(
      /^test-network .*aligned binding.*overlap/
    );
  } finally {
    graph.device.destroy();
  }
});

it('validates the Web Mercator CRS and packs absolute northing independently of local placement', () => {
  const grid = {
    ...makeSkeletonGrid(2, 1),
    affine: [100, 0, 50, 0, -100, 10] as const,
    coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::3857'}
  };
  const spatialContext = {
    coordinateSpace: 'planar',
    metric: 'native',
    frame: {
      id: 'relative storage',
      kind: 'crs',
      crs: 'epsg:3857',
      anchor: 'relative-origin',
      origin: [0, 8399738]
    }
  } satisfies GPURasterSkeletonNetworkProps['spatialContext'];
  const options = {
    grid,
    cellSizeMode: 'web-mercator',
    spatialContext,
    localOrigin: [50, 10]
  } as const;
  expect(Array.from(getGPURasterSkeletonNetworkParameterValues(options))).toEqual([
    0, 0, 100, 0, 0, -100, -10000, 0, 0, 8399748
  ]);
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      ...options,
      grid: {...grid, coordinateReferenceSystem: {authority: 'EPSG:32633'}}
    })
  ).toThrow(
    /^raster-skeleton-network grid.coordinateReferenceSystem.authority must identify EPSG:3857/
  );
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      ...options,
      grid: {
        ...grid,
        coordinateReferenceSystem: {
          ...grid.coordinateReferenceSystem,
          projectionJson: {id: {authority: 'EPSG', code: 4326}}
        }
      }
    })
  ).toThrow(
    /^raster-skeleton-network grid.coordinateReferenceSystem.projectionJson must identify EPSG:3857/
  );
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      ...options,
      grid: {
        ...grid,
        coordinateReferenceSystem: {
          ...grid.coordinateReferenceSystem,
          wellKnownText: 'GEOGCRS["WGS 84", ID["EPSG", 4326]]'
        }
      }
    })
  ).toThrow(
    /^raster-skeleton-network grid.coordinateReferenceSystem.wellKnownText must identify EPSG:3857/
  );
  expect(() =>
    getGPURasterSkeletonNetworkParameterValues({
      ...options,
      spatialContext: {...spatialContext, frame: {...spatialContext.frame, crs: 'EPSG:32633'}}
    })
  ).toThrow(/^raster-skeleton-network spatialContext.frame.crs must identify EPSG:3857/);
});

it('packs every bit of the mutable uint32 nodata sentinel and binds it as data', () => {
  expect(getGPURasterSkeletonNetworkUint32ParameterValues(16777219)).toEqual(
    Uint32Array.of(16777219)
  );
  expect(getGPURasterSkeletonNetworkUint32ParameterValues(0xffffffff)).toEqual(
    Uint32Array.of(0xffffffff)
  );
  expect(() => getGPURasterSkeletonNetworkUint32ParameterValues(0x100000000)).toThrow(
    /^raster-skeleton-network noDataValue must be an integer/
  );
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  try {
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    props.input.noDataValue = 16777219;
    props.uint32Parameters = createTransientView(graph, 'nodata', 'uint32', 1);
    new GPURasterSkeletonNetwork(props).getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, 'test-network-mask');
    expect(kernel?.bindings).toContainEqual({
      name: 'uint32Parameters',
      view: props.uint32Parameters,
      type: 'u32',
      access: 'read'
    });
    expect(kernel?.body).toContain('value != uint32Parameters[uint32ParametersOffset]');
    expect(kernel?.constants).not.toHaveProperty('NO_DATA');
  } finally {
    graph.device.destroy();
  }
});
