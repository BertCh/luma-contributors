// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUStreetSimplification,
  type GPUStreetSimplificationProps
} from '../../../src/gpu-network/network-capabilities/street-simplification/gpu-street-simplification';
import {
  GPUStreetTurnAngles,
  type GPUStreetTurnAnglesProps
} from '../../../src/gpu-network/network-capabilities/street-simplification/gpu-street-turn-angles';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  getFloat32StreetScene,
  getStreetPathCosts,
  STREET_SCENE,
  summarizeStreetTurns,
  TURN_OFFSETS,
  TURN_PAIRS,
  walkStreetChains,
  type StreetEdge
} from './street-simplification-oracle';

function createStreetFixture(edgeCount = 19, turnCount = 11) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {
    id: 'street-simplification-fixture'
  });
  let nextView = 0;
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x2' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `fixture-${nextView++}`, format, length);
  const simplification: GPUStreetSimplificationProps = {
    edgeNodes: view('uint32x2', edgeCount),
    edgeIds: view('uint32', edgeCount),
    weights: view('float32x2', edgeCount),
    nodePositions: view('float32x2', 25),
    preservedNodes: view('uint32', 25),
    output: {
      ids: view('uint32', edgeCount),
      chainNodes: view('uint32x2', edgeCount),
      chainCosts: view('float32x2', edgeCount),
      endpointBearings: view('float32x4', edgeCount),
      chainOffsets: view('uint32', edgeCount + 1),
      sourceEdgeIds: view('uint32', edgeCount),
      sourceEdgeRows: view('uint32', edgeCount),
      sourceEdgeDirections: view('uint32', edgeCount),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  const angles: GPUStreetTurnAnglesProps = {
    streets: simplification.output,
    turnOffsets: view('uint32', 5),
    turnPairs: view('uint32x2', turnCount),
    output: {
      signedAngles: view('float32', turnCount),
      validCount: view('uint32', 4),
      sum: view('float32', 4),
      mean: view('float32', 4),
      validity: view('uint32', 4),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
  return {graph, view, simplification, angles};
}

it('walks physical chains once and preserves directed distances between retained nodes', () => {
  const result = walkStreetChains(STREET_SCENE);
  expect(result.status).toEqual({
    count: 14,
    requiredCount: 14,
    overflow: 0,
    invalidCount: 0,
    complete: 1
  });
  expect(result.chains.map(chain => chain.id)).toEqual([
    0, 6, 8, 10, 12, 14, 17, 22, 24, 26, 28, 30, 34, 36
  ]);
  expect(result.offsets).toEqual([0, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 17, 18, 19]);
  expect(result.chains[0]).toEqual({
    id: 0,
    nodes: [0, 3],
    costs: [5, 31],
    bearings: [
      [1, 0],
      [0, -1]
    ],
    sources: [
      [91, 0],
      [1, 3],
      [91, 4]
    ]
  });
  expect(result.chains[6]).toEqual({
    id: 17,
    nodes: [10, 10],
    costs: [Infinity, 41],
    bearings: [
      [1, 1],
      [1, 0]
    ],
    sources: [
      [98, 17],
      [99, 19],
      [100, 21]
    ]
  });
  expect(result.chains[7].bearings).toEqual([
    [0, 0],
    [0, 0]
  ]);
  expect(result.chains[8].nodes).toEqual([15, 15]);
  expect(result.chains[11].costs).toEqual([5, Infinity]);
  expect(result.anchors).toContain(5);
  expect(result.anchors).toContain(17);
  expect(result.anchors).toContain(23);
  expect(result.anchors).not.toContain(20);

  const contracted = result.chains.map(
    ({nodes, id, costs}): StreetEdge => [...nodes, id, ...costs]
  );
  const originalDistances = getStreetPathCosts(STREET_SCENE.positions.length, STREET_SCENE.edges);
  const simplifiedDistances = getStreetPathCosts(STREET_SCENE.positions.length, contracted);
  expect(originalDistances[0][4]).toBe(10);
  expect(originalDistances[4][0]).toBe(Infinity);
  expect(originalDistances[4][4]).toBe(0);
  for (const start of result.anchors) {
    for (const end of result.anchors) {
      expect(simplifiedDistances[start][end], `distance ${start} to ${end}`).toBe(
        originalDistances[start][end]
      );
    }
  }
  const retainedSourceRows = result.chains
    .flatMap(chain => chain.sources.map(([, orientedRow]) => Math.floor(orientedRow / 2)))
    .sort((first, second) => first - second);
  expect(retainedSourceRows).toEqual(STREET_SCENE.edges.map((_, row) => row));
});

it('keeps a junction-attached cycle as a loop and distinguishes rejected rows from overflow', () => {
  const attached = walkStreetChains({
    positions: [
      [0, 0],
      [1, 0],
      [0, 1],
      [-1, 0]
    ],
    edges: [
      [0, 1, 1, 1, 4],
      [1, 2, 2, 2, 5],
      [2, 0, 3, 3, 6],
      [0, 3, 4, 8, 9]
    ]
  });
  expect(attached.chains.map(chain => [chain.nodes, chain.costs])).toEqual([
    [
      [0, 0],
      [6, 15]
    ],
    [
      [0, 3],
      [8, 9]
    ]
  ]);
  const rejected = walkStreetChains(
    {
      ...STREET_SCENE,
      edges: [[0, 99, 200, 1, 1], [1, 2, 201, NaN, 1], ...STREET_SCENE.edges]
    },
    1
  );
  expect(rejected.status).toEqual({
    count: 1,
    requiredCount: 14,
    overflow: 1,
    invalidCount: 2,
    complete: 0
  });
  expect(rejected.offsets).toEqual([0, 3]);
});

it('derives left, right and U-turn angles from tangents and distinguishes missing turns', () => {
  const simplified = walkStreetChains(STREET_SCENE);
  const result = summarizeStreetTurns(simplified, TURN_PAIRS, TURN_OFFSETS);
  expect(result.signedAngles.slice(0, 8)).toEqual([
    -Math.PI / 2,
    Math.PI / 2,
    0,
    Math.PI,
    0,
    NaN,
    NaN,
    NaN
  ]);
  expect(result.signedAngles[8]).toBeCloseTo((3 * Math.PI) / 4, 12);
  expect(result.signedAngles.slice(9)).toEqual([NaN, NaN]);
  expect(result.groups[0]).toEqual({
    validCount: 4,
    sum: 2 * Math.PI,
    mean: Math.PI / 2,
    validity: 1
  });
  expect(result.groups[1]).toEqual({validCount: 0, sum: 0, mean: NaN, validity: 0});
  expect(result.status).toEqual({complete: 0, invalidCount: 5, inputIncomplete: 0});
  const malformed = summarizeStreetTurns(simplified, TURN_PAIRS, [0, 4, 3, 8, 11]);
  expect(malformed.signedAngles.every(Number.isNaN)).toBe(true);
  expect(malformed.groups.every(group => Number.isNaN(group.sum))).toBe(true);
  expect(malformed.status).toEqual({complete: 0, invalidCount: 0, inputIncomplete: 0});
  const partial = summarizeStreetTurns(walkStreetChains(STREET_SCENE, 2), [[0, 2]], [0, 1]);
  expect(partial.signedAngles).toEqual([-Math.PI / 2]);
  expect(partial.status).toEqual({complete: 0, invalidCount: 0, inputIncomplete: 1});
  const complete = summarizeStreetTurns(simplified, [[0, 2]], [0, 1]);
  expect(complete.status).toEqual({complete: 1, invalidCount: 0, inputIncomplete: 0});
});

it('validates the street input layouts, row limits and caller-owned output at construction', () => {
  const {view, simplification: props} = createStreetFixture();
  const construct = (overrides: Partial<GPUStreetSimplificationProps>) => () =>
    new GPUStreetSimplification({...props, ...overrides});
  expect(construct({output: undefined})).toThrow(/^street-simplification output is required/);
  expect(construct({output: {...props.output, status: undefined as never}})).toThrow(
    /^street-simplification output.status is required/
  );
  expect(
    construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
  ).toThrow(/^street-simplification spatialContext does not support longitude-latitude/);
  expect(construct({edgeNodes: view('uint32', 19) as never})).toThrow(
    /^street-simplification edgeNodes must be packed, uint32-aligned uint32x2/
  );
  expect(construct({edgeNodes: view('uint32x2', 2 ** 20 + 1)})).toThrow(
    /^street-simplification edgeNodes rows must be an integer in \[0, 1048576\]/
  );
  expect(construct({nodePositions: view('float32x2', 0)})).toThrow(
    /^street-simplification nodePositions rows must be an integer in \[1, 4194304\]/
  );
  expect(construct({edgeIds: view('uint32', 18)})).toThrow(/edgeIds must have 19 rows/);
  expect(construct({weights: view('float32x2', 18)})).toThrow(/weights must have 19 rows/);
  expect(construct({preservedNodes: view('uint32', 24)})).toThrow(
    /preservedNodes must have 25 rows/
  );
  expect(construct({output: {...props.output, ids: view('uint32', 2 ** 20 + 1)}})).toThrow(
    /output.ids rows must be an integer in \[0, 1048576\]/
  );
  for (const [field, invalidView, rows] of [
    ['chainNodes', view('uint32x2', 18), 19],
    ['chainCosts', view('float32x2', 18), 19],
    ['endpointBearings', view('float32x4', 18), 19],
    ['chainOffsets', view('uint32', 19), 20],
    ['sourceEdgeIds', view('uint32', 18), 19],
    ['sourceEdgeRows', view('uint32', 18), 19],
    ['sourceEdgeDirections', view('uint32', 18), 19]
  ] as const) {
    expect(construct({output: {...props.output, [field]: invalidView}})).toThrow(
      `street-simplification output.${field} must have ${rows} rows`
    );
  }
  for (const field of Object.keys(props.output.status)) {
    expect(
      construct({
        output: {...props.output, status: {...props.output.status, [field]: view('uint32', 2)}}
      })
    ).toThrow(`street-simplification output.status.${field} must have 1 rows`);
  }
  const unsupportedStatus = {...props.output.status, candidateOverflow: view('uint32', 1)};
  expect(construct({output: {...props.output, status: unsupportedStatus}})).toThrow(
    /output.status.candidateOverflow has no writer/
  );
  expect(
    construct({output: {...props.output, sourceEdgeRows: props.output.sourceEdgeIds}})
  ).toThrow(/output/);
  expect(construct({output: {...props.output, sourceEdgeIds: props.edgeIds}})).toThrow(
    /outputs must not share buffers with inputs/
  );
});

it('validates the turn layouts, row limits, status destinations and buffer disjointness', () => {
  const {view, angles: props} = createStreetFixture();
  const construct = (overrides: Partial<GPUStreetTurnAnglesProps>) => () =>
    new GPUStreetTurnAngles({...props, ...overrides});
  expect(construct({streets: undefined})).toThrow(/^street-turn-angles streets is required/);
  expect(construct({streets: {...props.streets, status: undefined as never}})).toThrow(
    /^street-turn-angles streets.status is required/
  );
  expect(construct({output: undefined})).toThrow(/^street-turn-angles output is required/);
  expect(construct({output: {...props.output, status: undefined as never}})).toThrow(
    /^street-turn-angles output.status is required/
  );
  expect(construct({turnOffsets: view('uint32', 1)})).toThrow(
    /^street-turn-angles turnOffsets rows must be an integer in \[2, 4194305\]/
  );
  expect(construct({turnPairs: view('uint32', 11) as never})).toThrow(
    /turnPairs must be packed, uint32-aligned uint32x2/
  );
  expect(construct({turnPairs: view('uint32x2', 2 ** 22 + 1)})).toThrow(
    /turnPairs rows must be an integer in \[0, 4194304\]/
  );
  expect(
    construct({streets: {...props.streets, chainNodes: view('uint32x2', 2 ** 20 + 1)}})
  ).toThrow(/streets.chainNodes rows must be an integer in \[0, 1048576\]/);
  for (const [field, invalidView] of [
    ['chainCosts', view('float32x2', 18)],
    ['endpointBearings', view('float32x4', 18)]
  ] as const) {
    expect(construct({streets: {...props.streets, [field]: invalidView}})).toThrow(
      `street-turn-angles streets.${field} must have 19 rows`
    );
  }
  for (const [field, invalidView, rows] of [
    ['signedAngles', view('float32', 10), 11],
    ['validCount', view('uint32', 3), 4],
    ['sum', view('float32', 3), 4],
    ['mean', view('float32', 3), 4],
    ['validity', view('uint32', 3), 4]
  ] as const) {
    expect(construct({output: {...props.output, [field]: invalidView}})).toThrow(
      `street-turn-angles output.${field} must have ${rows} rows`
    );
  }
  for (const field of Object.keys(props.streets.status)) {
    expect(
      construct({
        streets: {...props.streets, status: {...props.streets.status, [field]: view('uint32', 2)}}
      })
    ).toThrow(`street-turn-angles streets.status.${field} must have 1 rows`);
  }
  for (const field of Object.keys(props.output.status)) {
    expect(
      construct({
        output: {...props.output, status: {...props.output.status, [field]: view('uint32', 2)}}
      })
    ).toThrow(`street-turn-angles output.status.${field} must have 1 rows`);
  }
  const unsupportedStatus = {...props.output.status, overflow: view('uint32', 1)};
  expect(construct({output: {...props.output, status: unsupportedStatus}})).toThrow(
    /output.status.overflow has no writer/
  );
  expect(construct({output: {...props.output, mean: props.output.sum}})).toThrow(/output/);
  expect(
    construct({
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          complete: props.streets.status.complete
        }
      }
    })
  ).toThrow(/outputs must not share buffers with inputs/);
});

it('rejects disjoint subviews of an output buffer read and written in one dispatch', () => {
  const {graph, view, simplification, angles} = createStreetFixture(1, 1);
  const statusBuffer = view('uint32', 65).buffer;
  const invalidCount = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
  const count = graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset: 256});
  expect(
    () =>
      new GPUStreetSimplification({
        ...simplification,
        output: {
          ...simplification.output,
          status: {...simplification.output.status, invalidCount, count}
        }
      })
  ).toThrow(/^street-simplification dispatch \d+ outputs must not share buffers with inputs/);

  const summaryBuffer = view('uint32', 68).buffer;
  const validCount = graph.createDataView(summaryBuffer, {format: 'uint32', length: 4});
  const sum = graph.createDataView(summaryBuffer, {format: 'float32', length: 4, byteOffset: 256});
  expect(
    () =>
      new GPUStreetTurnAngles({
        ...angles,
        output: {...angles.output, validCount, sum}
      })
  ).toThrow(/^street-turn-angles dispatch \d+ outputs must not share buffers with inputs/);
});

it('compares float32 displacements and distinguishes both sides of exact reversal', () => {
  const edges: StreetEdge[] = [
    [0, 1, 1, 1, 1],
    [1, 2, 2, 1, 1]
  ];
  const tiny = 2 ** -40;
  for (const [height, expectedAngle] of [
    [-tiny, -Math.PI + Math.atan(tiny)],
    [tiny, Math.PI - Math.atan(tiny)],
    [0, Math.PI]
  ]) {
    const scene = getFloat32StreetScene({
      positions: [
        [-1, 0],
        [0, 0],
        [-1, height]
      ],
      edges,
      preservedNodes: [1]
    });
    const angles = summarizeStreetTurns(walkStreetChains(scene), [[0, 2]], [0, 1]);
    const [angle] = angles.signedAngles;
    if (height === 0) {
      expect(angle).toBe(Math.PI);
    } else {
      expect(Math.sign(angle)).toBe(Math.sign(height));
      expect(Math.abs(angle)).toBeLessThan(Math.PI);
      expect(angle).toBeCloseTo(expectedAngle, 14);
    }
  }
  const rounded = walkStreetChains(
    getFloat32StreetScene({
      positions: [
        [1, 0],
        [1 + 2 ** -25, 0]
      ],
      edges: [edges[0]]
    })
  );
  expect(rounded.chains[0].bearings).toEqual([
    [0, 0],
    [0, 0]
  ]);
  expect(rounded.status.complete).toBe(1);

  const minimumNormal = 2 ** -126;
  const belowLimit = walkStreetChains(
    getFloat32StreetScene({
      positions: [
        [2 * minimumNormal, minimumNormal],
        [3 * minimumNormal, 1.5 * minimumNormal]
      ],
      edges: [edges[0]]
    })
  );
  expect(belowLimit.status).toEqual({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    invalidCount: 1,
    complete: 0
  });
});

it('declares bounded gated rounds, scan/reduction passes and every empty-route status writer', () => {
  const {graph, simplification, angles} = createStreetFixture();
  const simplified = new GPUStreetSimplification(simplification);
  const turned = new GPUStreetTurnAngles(angles);
  const foreign = createStreetFixture();
  expect(() => simplified.getCommandNodes(foreign.graph)).toThrow(
    /^street-simplification views must belong to the target graph/
  );
  expect(() => turned.getCommandNodes(foreign.graph)).toThrow(
    /^street-turn-angles views must belong to the target graph/
  );
  const {edgeNodes, edgeIds, weights, nodePositions} = simplification;
  // Mutate nested port maps after construction. GetCommandNodes must still use the initial ports.
  simplification.edgeNodes = foreign.simplification.edgeNodes;
  simplification.edgeIds = foreign.simplification.edgeIds;
  simplification.weights = foreign.simplification.weights;
  simplification.output.status.count = foreign.simplification.output.status.count;
  angles.streets.chainCosts = foreign.simplification.output.chainCosts;

  expect(simplified.routingSource.edgeNodes).toBe(edgeNodes);
  expect(simplified.routingSource.edgeIds).toBe(edgeIds);
  expect(simplified.routingSource.weights).toBe(weights);
  expect(simplified.routingSource.nodeCount).toBe(nodePositions.length);

  const chainNodes = simplified.getCommandNodes(graph);
  const turnNodes = turned.getCommandNodes(graph);
  expect(chainNodes.length).toBeLessThanOrEqual(simplified.estimatedCommandNodeCount);
  expect(turnNodes.length).toBeLessThanOrEqual(turned.estimatedCommandNodeCount);
  expect(simplified.maximumIterations).toBe(5);
  for (const stage of ['cycle', 'path']) {
    const prefix = `street-simplification-${stage}`;
    const jumps = chainNodes.filter(node => node.id.startsWith(`${prefix}-jump-`));
    const commits = chainNodes.filter(node => node.id.startsWith(`${prefix}-commit-`));
    expect(jumps).toHaveLength(5);
    expect(commits).toHaveLength(5);
    for (const node of [...jumps, ...commits]) {
      const condition = node.condition;
      expect(condition, node.id).toMatchObject({
        source: 'gpu',
        mode: 'indirect',
        byteOffset: 0,
        buffer: {id: `${prefix}-gate`}
      });
      if (condition?.source !== 'gpu') throw new Error(`missing indirect gate on ${node.id}`);
      expect(
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.usage === 'indirect' &&
            'buffer' in resource.buffer &&
            resource.buffer.buffer === condition.buffer
        ),
        node.id
      ).toBe(true);
    }
  }
  expect(chainNodes.some(node => node.id.includes('-head-scan'))).toBe(true);
  expect(chainNodes.some(node => node.id.includes('-source-scan'))).toBe(true);
  expect(turnNodes.some(node => node.id === 'street-turn-angles-reduce-angle-sum')).toBe(true);
  const sources = getParsedKernelSources([...chainNodes, ...turnNodes]);
  expect(sources.get('street-simplification-register-incidence')).toContain('atomicXor');
  expect(sources.get('street-simplification-seed-paths')).toContain(
    'getEndNode(index) == cycleState'
  );
  expect(sources.get('street-simplification-cycle-update-0')).toContain('atomicExchange');
  expect(sources.get('street-simplification-scatter-sources')).toContain('precedingCount');
  expect(sources.get('street-turn-angles-evaluate-turns')).toContain(
    'orientExact(vec2<f32>(0.0), incomingBearing, outgoingBearing)'
  );
  expect(sources.get('street-turn-angles-evaluate-turns')).toContain(
    'guardedAtan2(crossProduct, dotProduct)'
  );
  for (const kernel of sources.configurations) {
    expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
  }

  const empty = createStreetFixture(0, 0);
  expect(
    new GPUStreetSimplification(empty.simplification)
      .getCommandNodes(empty.graph)
      .map(node => node.id)
  ).toEqual(['street-simplification-publish-empty']);
  const emptyTurns = new GPUStreetTurnAngles(empty.angles).getCommandNodes(empty.graph);
  expect(emptyTurns.some(node => node.id === 'street-turn-angles-publish-status')).toBe(true);
  expect(emptyTurns.some(node => node.id.includes('-reduce-'))).toBe(false);

  const hierarchical = createStreetFixture(257, 257);
  const hierarchicalChains = new GPUStreetSimplification(hierarchical.simplification);
  const hierarchicalTurns = new GPUStreetTurnAngles(hierarchical.angles);
  expect(hierarchicalChains.getCommandNodes(hierarchical.graph).length).toBeLessThanOrEqual(
    hierarchicalChains.estimatedCommandNodeCount
  );
  expect(hierarchicalTurns.getCommandNodes(hierarchical.graph).length).toBeLessThanOrEqual(
    hierarchicalTurns.estimatedCommandNodeCount
  );
});
