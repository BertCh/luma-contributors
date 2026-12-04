// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPURoadEndpointStitchingCapacity,
  GPURoadEndpointStitching,
  type GPURoadEndpointStitchingProps,
  type GPURoadEndpointStitchingTile
} from '../../../src/raster-analysis/road-extraction/endpoint-stitching/index';
import {planRoadEndpointStitching} from '../../../src/raster-analysis/road-extraction/endpoint-stitching/road-endpoint-stitching-layout';
import * as tileSeamLayout from '../../../src/raster-analysis/tile-seam-reconciliation/tile-seam-layout';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  leftBounds,
  makeRoadSeamScene,
  rightBounds,
  roadSeamScenes,
  stitchingGrid,
  stitchingTileCapacity,
  traceMonolithicRoadsOnCPU
} from './road-endpoint-stitching-oracle';
import {makeRoadStitchingOutput} from './road-endpoint-stitching-test-ports';
import {makeRoadOutput} from './road-extraction-test-ports';

function withRoadGraph(check: (graph: GPUCommandGraph, device: Device) => void): void {
  const device = createNullWebGPUDevice();
  try {
    check(new GPUCommandGraph(device), device);
  } finally {
    device.destroy();
  }
}

function makeProps(graph: GPUCommandGraph, edgeCapacity = stitchingTileCapacity.edgeCapacity) {
  const tiles = [leftBounds, rightBounds].map(
    (pixelBounds, index): GPURoadEndpointStitchingTile => ({
      pixelBounds,
      network: makeRoadOutput(
        (name, format, length) =>
          createTransientView(graph, `tile-${index}-${name}`, format, length),
        {...stitchingTileCapacity, edgeCapacity}
      )
    })
  );
  const explicitAttachments = createTransientView(graph, 'attachment-override', 'uint32', 66);
  tiles[1].attachmentNodes = explicitAttachments;
  return {
    grid: {...stitchingGrid},
    tiles,
    parameters: createTransientView(graph, 'parameters', 'float32', 10),
    output: makeRoadStitchingOutput(
      (name, format, length) => createTransientView(graph, `stitched-${name}`, format, length),
      getGPURoadEndpointStitchingCapacity(stitchingGrid, tiles)
    )
  } satisfies GPURoadEndpointStitchingProps;
}

type FixtureProps = ReturnType<typeof makeProps>;
const refusals: [string | RegExp, (props: FixtureProps, graph: GPUCommandGraph) => void][] = [
  ['grid must contain dimensions and an affine', props => Object.assign(props, {grid: null})],
  [
    'grid.affine must contain six finite values',
    props => Object.assign(props.grid, {affine: null})
  ],
  [
    'grid cells must be an integer in [1, 4294967295]',
    props => {
      props.grid.width = 4294967295;
    }
  ],
  [
    'grid.affine must be invertible',
    props => {
      props.grid.affine = [1, 0, 0, 0, 0, 0];
    }
  ],
  ['tiles must be an array of tile cores', props => Object.assign(props, {tiles: null})],
  [
    'tiles.length must be an integer in [1, 64]',
    props => {
      props.tiles = [];
    }
  ],
  [
    'tiles.length must be an integer in [1, 64]',
    props => {
      props.tiles = Array(65).fill(props.tiles[0]);
    }
  ],
  [
    'tiles[0] must describe a road tile core',
    props => {
      Object.assign(props.tiles, {0: null});
    }
  ],
  [
    'tiles[0].grade must be an integer in [0, 4294967294]',
    props => {
      props.tiles[0].grade = -1;
    }
  ],
  [
    'tiles[0].pixelBounds must contain four cell coordinates',
    props => Object.assign(props.tiles[0], {pixelBounds: [0, 0]})
  ],
  [
    'tiles[0].pixelBounds[2] must be an integer in [1, 12]',
    props => {
      props.tiles[0].pixelBounds = [0, 0, 13, 11];
    }
  ],
  [
    'tiles[1].pixelBounds must not overlap tiles[0].pixelBounds',
    props => {
      props.tiles[1].pixelBounds = [5, 0, 11, 11];
    }
  ],
  [
    'maximumIterations must be an integer in [0, 64]',
    props => Object.assign(props, {maximumIterations: -1})
  ],
  [
    'maximumThinningIterations must be an integer in [1, 1024]',
    props => Object.assign(props, {maximumThinningIterations: 0})
  ],
  [
    'tiles cell count must be an integer in [1, 1048576]',
    props => {
      props.grid.width = 2048;
      props.grid.height = 1024;
      props.tiles[0].pixelBounds = [0, 0, 2048, 1024];
    }
  ],
  [
    'tiles[0] retracing window cells must be an integer in [1, 262144]',
    (props, graph) => {
      props.grid.width = 1024;
      props.grid.height = 1024;
      props.tiles[0].pixelBounds = [0, 0, 1, 1024];
      props.tiles[1].pixelBounds = [1, 1023, 1024, 1024];
      delete props.tiles[1].attachmentNodes;
      props.tiles[0].network.stitchingMask = {
        values: createTransientView(graph, 'long-mask', 'uint32', 1024)
      };
      props.tiles[1].network.stitchingMask = {
        values: createTransientView(graph, 'wide-mask', 'uint32', 1023)
      };
    }
  ],
  [
    'local and seam edge capacity must be an integer in [1, 1048576]',
    (props, graph) => {
      props.grid.width = 1024;
      props.grid.height = 512;
      props.tiles = [props.tiles[0]];
      props.tiles[0].pixelBounds = [0, 0, 1024, 512];
      const edgeCount = 1048577;
      const edges = props.tiles[0].network.skeleton.edges;
      edges.endpoints = createTransientView(graph, 'too-many-edges', 'uint32x2', edgeCount);
      edges.lengths = createTransientView(graph, 'too-many-lengths', 'float32', edgeCount);
      edges.sourceFeatureRows = createTransientView(graph, 'too-many-starts', 'uint32', edgeCount);
      edges.endAttachmentCells = createTransientView(graph, 'too-many-ends', 'uint32', edgeCount);
    }
  ],
  [
    'tiles[0].network must contain skeleton and status',
    props => Object.assign(props.tiles[0], {network: null})
  ],
  [
    'tiles[0].network.skeleton must contain nodes and edges',
    props => Object.assign(props.tiles[0].network, {skeleton: null})
  ],
  [
    'tiles[0].network.status must contain complete and overflow',
    props => Object.assign(props.tiles[0].network, {status: null})
  ],
  [
    'tiles[0].network.skeleton.nodes must contain positions and status',
    props => Object.assign(props.tiles[0].network.skeleton, {nodes: null})
  ],
  [
    'tiles[0].network.skeleton.edges must contain edge views and status',
    props => Object.assign(props.tiles[0].network.skeleton, {edges: null})
  ],
  [
    'tiles[0].network.skeleton.nodes.status must contain count',
    props => Object.assign(props.tiles[0].network.skeleton.nodes, {status: null})
  ],
  [
    'tiles[0].network.skeleton.edges.status must contain count',
    props => Object.assign(props.tiles[0].network.skeleton.edges, {status: null})
  ],
  [
    'tiles[1].attachmentNodes must have 66 rows',
    (props, graph) => {
      props.tiles[1].attachmentNodes = createTransientView(
        graph,
        'short-attachments',
        'uint32',
        65
      );
    }
  ],
  [
    'tiles[0].network.stitchingMask.values must have 66 rows',
    (props, graph) => {
      props.tiles[0].network.stitchingMask = {
        values: createTransientView(graph, 'short-mask', 'uint32', 65)
      };
    }
  ],
  [
    'tiles[0].network.skeleton.edges.lengths must have 6 rows',
    (props, graph) => {
      props.tiles[0].network.skeleton.edges.lengths = createTransientView(
        graph,
        'short-lengths',
        'float32',
        5
      );
    }
  ],
  [
    'tiles[0].network.skeleton.edges.sourceFeatureRows must be packed, uint32-aligned uint32 GPU data',
    (props, graph) => {
      Object.assign(props.tiles[0].network.skeleton.edges, {
        sourceFeatureRows: createTransientView(graph, 'float-attachments', 'float32', 6)
      });
    }
  ],
  [
    'tiles[0].network.skeleton.nodes.positions.length must be an integer in [1, 66]',
    (props, graph) => {
      props.tiles[0].network.skeleton.nodes.positions = createTransientView(
        graph,
        'too-many-nodes',
        'float32x2',
        67
      );
    }
  ],
  [
    'tiles[0].network.skeleton.edges.endpoints.length must be an integer in [1, 264]',
    (props, graph) => {
      props.tiles[0].network.skeleton.edges.endpoints = createTransientView(
        graph,
        'too-many-endpoints',
        'uint32x2',
        265
      );
    }
  ],
  [
    'parameters must have 10 rows',
    (props, graph) => {
      props.parameters = createTransientView(graph, 'short-affine', 'float32', 9);
    }
  ],
  [
    'output must contain topology, nodes, pieces and status',
    props => Object.assign(props, {output: null})
  ],
  [
    'output.topology must contain nodePositions, offsets, neighbors and weights',
    props => Object.assign(props.output, {topology: null})
  ],
  ['output.nodes must contain status', props => Object.assign(props.output, {nodes: null})],
  [
    'output.nodes.status must contain count',
    props => Object.assign(props.output.nodes, {status: null})
  ],
  ['output.pieces must contain status', props => Object.assign(props.output, {pieces: null})],
  [
    'output.pieces.status must contain count',
    props => Object.assign(props.output.pieces, {status: null})
  ],
  [
    'output.status must contain one-row uint32 views',
    props => Object.assign(props.output, {status: null})
  ],
  [
    'output.topology.offsets must have 13 rows',
    (props, graph) => {
      props.output.topology.offsets = createTransientView(graph, 'short-csr', 'uint32', 12);
    }
  ],
  [
    'output.status.complete must have 1 rows',
    (props, graph) => {
      props.output.status.complete = createTransientView(graph, 'vector-status', 'uint32', 2);
    }
  ],
  [
    /output.status.requiredCount/,
    props => Object.assign(props.output.status, {requiredCount: props.output.status.count})
  ],
  [
    /outputs must not share buffers with inputs.*output.topology.nodePositions/,
    (props, graph) => {
      props.tiles[0].network.skeleton.nodes.positions = graph.createDataView(
        props.output.topology.nodePositions.buffer,
        {format: 'float32x2', length: 6}
      );
    }
  ],
  [
    /output.status.count.*output.status.complete|output.status.complete.*output.status.count/,
    props => {
      props.output.status.complete = props.output.status.count;
    }
  ]
];

it.each(refusals)('refuses %s at construction', (message, mutate) => {
  withRoadGraph(graph => {
    const props = makeProps(graph);
    mutate(props, graph);
    expect(() => new GPURoadEndpointStitching(props)).toThrow(
      typeof message === 'string' ? `road-endpoint-stitching ${message}` : message
    );
  });
});

it('rejects two writable handles for one physical buffer and accepts disjoint views of one handle', () => {
  withRoadGraph((graph, device) => {
    const props = makeProps(graph);
    const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
    const buffer = device.createBuffer(descriptor);
    try {
      const first = graph.importBuffer({id: 'node-counter', ...descriptor}, buffer);
      const second = graph.importBuffer({id: 'piece-counter-alias', ...descriptor}, buffer);
      const shiftedWord = {format: 'uint32', length: 1, byteOffset: 256} as const;
      props.output.nodes.status.count = graph.createDataView(first, {format: 'uint32', length: 1});
      props.output.pieces.status.count = graph.createDataView(second, shiftedWord);
      expect(() => new GPURoadEndpointStitching(props)).toThrow(
        'road-endpoint-stitching output.pieces.status.count and output.nodes.status.count must use one graph handle for the same writable physical buffer'
      );
      props.output.pieces.status.count = graph.createDataView(first, shiftedWord);
      expect(() => graph.add(new GPURoadEndpointStitching(props))).not.toThrow();
    } finally {
      buffer.destroy();
    }
  });
});

it('counts shifted side pairs and a corner once, and separates grades', () => {
  withRoadGraph(graph => {
    const {tiles, grid} = makeProps(graph);
    // Eleven horizontal pairs plus two groups of ten shifted diagonal pairs.
    expect(getGPURoadEndpointStitchingCapacity(grid, tiles)).toEqual({
      nodeCapacity: 12,
      edgeCapacity: 43
    });
    tiles[1].grade = 7;
    expect(getGPURoadEndpointStitchingCapacity(grid, tiles).edgeCapacity).toBe(12);

    // Only the northwest-to-southeast diagonal crosses these disjoint rectangular corners.
    tiles[0].pixelBounds = [0, 0, 6, 5];
    tiles[1].pixelBounds = [6, 5, 12, 11];
    tiles[1].grade = 0;
    delete tiles[1].attachmentNodes;
    expect(getGPURoadEndpointStitchingCapacity(grid, tiles).edgeCapacity).toBe(13);
  });
});

it('uses shared seam ownership and direction for all four forward steps', () => {
  withRoadGraph(graph => {
    const {tiles, grid} = makeProps(graph);
    const east: GPURoadEndpointStitchingTile = {
      ...tiles[1],
      pixelBounds: [6, 0, 12, 5],
      attachmentNodes: undefined
    };
    const west: GPURoadEndpointStitchingTile = {...tiles[0], pixelBounds: [0, 0, 6, 5]};
    const south: GPURoadEndpointStitchingTile = {...west, pixelBounds: [0, 5, 6, 11]};

    // A grade between the adjacent tiles makes group positions differ from full tile indices.
    const orderedTiles = [east, {...west, grade: 7}, south, west];
    const getSegments = tileSeamLayout.getSeamSegments;
    let scratchCellReads = 0;
    const seamPlanner = vi
      .spyOn(tileSeamLayout, 'getSeamSegments')
      .mockImplementation((group, connectivity) =>
        getSegments(group, connectivity).map(seam => ({
          ...seam,
          get firstCell() {
            scratchCellReads++;
            return seam.firstCell;
          },
          get secondCell() {
            scratchCellReads++;
            return seam.secondCell;
          }
        }))
      );
    try {
      const {seams} = planRoadEndpointStitching('road-endpoint-stitching', grid, orderedTiles);
      const steps = seams.map(({firstTile, secondTile, side, length}) => [
        firstTile.tileIndex,
        secondTile.tileIndex,
        side,
        length
      ]);
      expect(steps).toContainEqual([3, 0, 2, 5]);
      expect(steps).toContainEqual([3, 0, 3, 4]);
      expect(steps).toContainEqual([3, 2, 4, 6]);
      expect(steps).toContainEqual([0, 3, 5, 4]);
      const corner = steps.filter(([first, second]) => first === 0 && second === 2);
      expect(corner).toEqual([[0, 2, 5, 1]]);
      // Each offset is copied once into the road plan. Ownership and side use shared metadata.
      expect(scratchCellReads).toBe(2 * seams.length);
    } finally {
      seamPlanner.mockRestore();
    }
  });
});

it.each(
  roadSeamScenes
)('matches the hand-derived directed distances for the monolithic %s mask', kind => {
  const scene = makeRoadSeamScene(kind);
  const costs = traceMonolithicRoadsOnCPU(scene.layers, scene.terminals, scene.grid);
  for (const [row, columns] of scene.distances.entries()) {
    for (const [column, distance] of columns.entries()) {
      if (distance === Infinity) expect(costs[row][column]).toBe(Infinity);
      else expect(costs[row][column]).toBeCloseTo(distance, 5);
    }
  }
});

it.each([
  6, 130
])('snapshots tile plans and budgets the CSR sort at local capacity %s', edgeCapacity => {
  withRoadGraph(graph => {
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph, edgeCapacity);
    const stitch = new GPURoadEndpointStitching(props);
    const expectedCount = props.output.nodes.status.count;
    props.tiles[0].pixelBounds = rightBounds;
    props.tiles[1].grade = 7;
    props.output.nodes.status.count = props.output.pieces.status.count;
    const attemptedStatus = {count: props.output.status.complete};
    expect(Reflect.set(stitch.outputTopology.nodes, 'status', attemptedStatus)).toBe(false);
    const commands = stitch.getCommandNodes(graph);
    expect(commands.length).toBeLessThanOrEqual(stitch.estimatedCommandNodeCount);
    expect(stitch.outputTopology.nodes.status.count).toBe(expectedCount);
    const publish = getWGSLKernelNodeRecord(graph, 'road-endpoint-stitching-publish-node-count');
    expect(publish?.bindings.find(binding => binding.name === 'count')?.view).toBe(expectedCount);
    const seamNodes = commands.filter(node => /-seam-\d+$/.test(node.id));
    expect(seamNodes).toHaveLength(3);
    const seamRecords = seamNodes.map(node => getWGSLKernelNodeRecord(graph, node.id));
    expect(seamRecords.map(record => record?.constants['SIDE'])).toEqual([2, 3, 5]);
    expect(seamRecords.map(record => record?.invocationCount)).toEqual([11, 10, 10]);
    expect(commands.filter(node => node.id.endsWith('-index-attachments'))).toHaveLength(2);
    for (const node of commands) {
      const record = getWGSLKernelNodeRecord(graph, node.id);
      if (record) expect(() => new WgslParser().parse(record.source)).not.toThrow();
    }
  });
});

it('budgets a retrace and reserves capacity for nodes that did not exist on the separate tiles', () => {
  withRoadGraph(graph => {
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    delete props.tiles[1].attachmentNodes;
    for (const [tileIndex, tile] of props.tiles.entries()) {
      tile.network.stitchingMask = {
        values: createTransientView(graph, `mask-${tileIndex}`, 'uint32', 66)
      };
    }
    const capacity = getGPURoadEndpointStitchingCapacity(props.grid, props.tiles);
    expect(capacity).toEqual({nodeCapacity: 132, edgeCapacity: 528});
    props.output = makeRoadStitchingOutput(
      (name, format, length) => createTransientView(graph, `retrace-${name}`, format, length),
      capacity
    );
    const stitch = new GPURoadEndpointStitching(props);
    const commands = stitch.getCommandNodes(graph);
    expect(commands.length).toBeLessThanOrEqual(stitch.estimatedCommandNodeCount);
    expect(commands.some(node => node.id === 'road-endpoint-stitching-retrace-0-classify')).toBe(
      true
    );
    const source = getWGSLKernelNodeRecord(
      graph,
      'road-endpoint-stitching-retrace-0-shift-affine'
    )?.source;
    expect(source).toBeDefined();
    expect(() => new WgslParser().parse(source!)).not.toThrow();
  });
});
