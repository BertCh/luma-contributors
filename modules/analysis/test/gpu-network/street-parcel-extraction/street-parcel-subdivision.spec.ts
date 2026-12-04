// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUStreetParcelExtraction} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction';
import {
  GPUStreetParcelSubdivision,
  getGPUStreetParcelSubdivisionParameterValues,
  STREET_PARCEL_SUBDIVISION_CODES
} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/street-parcel-subdivision/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getParcelNetwork,
  getParcelOutputs,
  packStreetScene,
  type FixtureFormat
} from './street-parcel-fixture';
import {SINGLE_BLOCK, walkStreetParcels} from './street-parcel-reference';
import {COMPLETE_SUBDIVISION, getSubdivisionOutputs} from './street-parcel-subdivision-fixture';
import {
  clipParcel,
  CONCAVE_SHELL,
  CORNER_CUT,
  DISJOINT_SHELL,
  MAIN_SHELL,
  makeRing,
  NEW_EDGE,
  OBLIQUE_CUT,
  ringArea,
  SECOND_SHELL,
  SHELL_WITH_HOLE,
  TANGENT_CUT,
  type CutLine,
  type ParcelBlock,
  type ParcelVertex
} from './street-parcel-subdivision-reference';

const CODES = STREET_PARCEL_SUBDIVISION_CODES;
const OUTPUT_PREFIX = 'children-';

function createResources(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const view = <Format extends FixtureFormat>(name: string, format: Format, length: number) => {
    const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
    const buffer = createOutputBuffer(device, components * length);
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  return {
    graph,
    view,
    integers: (name: string) => readUint32(buffers.get(name)!),
    floats: (name: string) => readFloat32(buffers.get(name)!),
    put: (name: string, values: Uint32Array | Float32Array) => buffers.get(name)!.write(values),
    destroy: () => {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

type Resources = ReturnType<typeof createResources>;

function loadBlocks(resources: Resources, blocks: readonly ParcelBlock[]) {
  const featureOffsets = [0];
  const polygonOffsets = [0];
  const ringOffsets = [0];
  const positions: number[] = [];
  const halfEdges: number[] = [];
  for (const [index, block] of blocks.entries()) {
    for (const ring of block) {
      for (const {point, halfEdge} of ring) {
        positions.push(...point);
        halfEdges.push(halfEdge);
      }
      ringOffsets.push(halfEdges.length);
    }
    featureOffsets.push(index + 1);
    polygonOffsets.push(ringOffsets.length - 1);
  }
  const padded = (values: number[], capacity: number) => {
    const words = new Uint32Array(capacity).fill(values.at(-1)!);
    words.set(values);
    return words;
  };
  const positionStorage = new Float32Array(80).fill(NaN);
  positionStorage.set(positions);
  const edgeStorage = new Uint32Array(40).fill(NEW_EDGE);
  edgeStorage.set(halfEdges);
  resources.put('parcel-positions', positionStorage);
  resources.put('boundary-half-edges', edgeStorage);
  resources.put('feature-offsets', padded(featureOffsets, 7));
  resources.put('polygon-offsets', padded(polygonOffsets, 7));
  resources.put('ring-offsets', padded(ringOffsets, 11));
  for (const [name, word] of Object.entries({
    ...COMPLETE_SUBDIVISION,
    count: blocks.length,
    requiredCount: blocks.length
  })) {
    resources.put(name, new Uint32Array([word]));
  }
}

async function readStatus(resources: Resources) {
  return Object.fromEntries(
    await Promise.all(
      Object.keys(COMPLETE_SUBDIVISION).map(async name => [
        name,
        (await resources.integers(OUTPUT_PREFIX + name))[0]
      ])
    )
  );
}

async function readChildren(resources: Resources, count: number) {
  const [features, polygons, rings, parents, edges, positions] = await Promise.all([
    resources.integers('children-feature-offsets'),
    resources.integers('children-polygon-offsets'),
    resources.integers('children-ring-offsets'),
    resources.integers('children-source-feature-rows'),
    resources.integers('children-boundary-half-edges'),
    resources.floats('children-parcel-positions')
  ]);
  expect(features).toEqual(features.map((_, index) => Math.min(index, count)));
  expect(polygons).toEqual(features);
  expect(rings[0]).toBe(0);
  expect(rings.slice(count)).toEqual(rings.slice(count).map(() => rings[count]));
  return Array.from({length: count}, (_, index) => {
    const length = rings[index + 1] - rings[index];
    expect(length).toBeGreaterThanOrEqual(3);
    const vertices = Array.from({length}, (_, offset): ParcelVertex => {
      const row = rings[index] + offset;
      return {point: [positions[2 * row], positions[2 * row + 1]], halfEdge: edges[row]};
    });
    expect(vertices.at(-1)!.halfEdge).toBe(NEW_EDGE);
    expect(vertices.slice(0, -1).every(vertex => vertex.halfEdge !== NEW_EDGE)).toBe(true);
    return {parent: parents[index], vertices};
  });
}

type Children = Awaited<ReturnType<typeof readChildren>>;

function expectPair(
  children: Children,
  parent: number,
  shell: readonly ParcelVertex[],
  line: CutLine
) {
  expect(children.map(child => child.parent)).toEqual([parent, parent]);
  const expected = clipParcel(shell, line);
  expect(expected).toHaveLength(2);
  for (const [index, child] of children.entries()) {
    const reference = expected[index];
    expect(child.vertices.map(vertex => vertex.halfEdge)).toEqual(
      reference.map(vertex => vertex.halfEdge)
    );
    for (const [vertex, {point}] of child.vertices.entries()) {
      expect(Number.isFinite(point[0]) && Number.isFinite(point[1])).toBe(true);
      expect(point[0]).toBeCloseTo(reference[vertex].point[0], 5);
      expect(point[1]).toBeCloseTo(reference[vertex].point[1], 5);
    }
    expect(ringArea(child.vertices)).toBeGreaterThan(0);
  }
  expect(children.reduce((area, child) => area + ringArea(child.vertices), 0)).toBeCloseTo(
    ringArea(shell),
    4
  );
}

it('clips independent blocks in parent order and refreshes every code and status on replay', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put} = resources;
  try {
    graph.add(
      new GPUStreetParcelSubdivision({
        blocks: getParcelOutputs(view),
        parameters: view('line', 'float32x4', 1),
        output: getSubdivisionOutputs(view)
      })
    );
    const compiled = graph.compile();
    const run = (line: CutLine) => {
      put('line', getGPUStreetParcelSubdivisionParameterValues(...line));
      submitGraph(device, compiled, undefined);
    };
    try {
      loadBlocks(resources, [
        [MAIN_SHELL],
        [DISJOINT_SHELL],
        [SECOND_SHELL],
        SHELL_WITH_HOLE,
        [CONCAVE_SHELL]
      ]);
      run(OBLIQUE_CUT);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count: 4,
        requiredCount: 4,
        complete: 0,
        unresolvedCount: 2
      });
      expect(await resources.integers('parent-codes')).toEqual([
        CODES.split,
        CODES.disjoint,
        CODES.split,
        CODES.unsupportedHole,
        CODES.unsupportedShell,
        CODES.notProcessed
      ]);
      const children = await readChildren(resources, 4);
      expectPair(children.slice(0, 2), 0, MAIN_SHELL, OBLIQUE_CUT);
      expectPair(children.slice(2, 4), 2, SECOND_SHELL, OBLIQUE_CUT);

      loadBlocks(resources, [[MAIN_SHELL]]);
      run(CORNER_CUT);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count: 2,
        requiredCount: 2
      });
      expectPair(await readChildren(resources, 2), 0, MAIN_SHELL, CORNER_CUT);
      expect((await resources.integers('children-ring-offsets')).slice(0, 3)).toEqual([0, 3, 6]);

      const mixedCut: CutLine = [
        [3, 4],
        [0, 0]
      ];
      run(mixedCut);
      expectPair(await readChildren(resources, 2), 0, MAIN_SHELL, mixedCut);
      expect((await resources.integers('children-ring-offsets')).slice(0, 3)).toEqual([0, 4, 7]);

      for (const line of [
        TANGENT_CUT,
        [
          [0, 0],
          [1, -1]
        ]
      ] as const) {
        run(line);
        expect(await readStatus(resources)).toEqual(COMPLETE_SUBDIVISION);
        expect(await resources.integers('parent-codes')).toEqual([CODES.tangent, 0, 0, 0, 0, 0]);
        expect(await readChildren(resources, 0)).toEqual([]);
      }

      put('complete', new Uint32Array([0]));
      run(OBLIQUE_CUT);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        inputIncomplete: 1,
        complete: 0
      });
      expect(await resources.integers('parent-codes')).toEqual([0, 0, 0, 0, 0, 0]);

      put('complete', new Uint32Array([1]));
      put('candidateOverflow', new Uint32Array([1]));
      run(OBLIQUE_CUT);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        candidateOverflow: 1,
        inputIncomplete: 1,
        complete: 0
      });
      expect(await resources.integers('parent-codes')).toEqual([0, 0, 0, 0, 0, 0]);

      loadBlocks(resources, [[MAIN_SHELL]]);
      put('line', new Float32Array([0, 0, 0, 0]));
      submitGraph(device, compiled, undefined);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        invalidCount: 1,
        complete: 0
      });
      expect(await resources.integers('parent-codes')).toEqual([0, 0, 0, 0, 0, 0]);

      const adjacent = 1 + 2 ** -23;
      loadBlocks(resources, [
        [
          makeRing([
            [1, 0],
            [adjacent, 0],
            [adjacent, 1],
            [1, 1]
          ])
        ]
      ]);
      // The top intersection is strictly between adjacent float32 x coordinates.
      run([
        [1, 0],
        [adjacent, 2]
      ]);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        unresolvedCount: 1,
        complete: 0
      });
      expect((await resources.integers('parent-codes'))[0]).toBe(CODES.unresolved);

      loadBlocks(resources, [[MAIN_SHELL]]);
      put('ring-offsets', new Uint32Array([0, 41]));
      run(OBLIQUE_CUT);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        invalidCount: 1,
        complete: 0
      });
      expect((await resources.integers('parent-codes'))[0]).toBe(CODES.invalid);

      loadBlocks(resources, []);
      run(OBLIQUE_CUT);
      expect(await readStatus(resources)).toEqual(COMPLETE_SUBDIVISION);
      expect(await resources.integers('parent-codes')).toEqual([0, 0, 0, 0, 0, 0]);
      expect(await readChildren(resources, 0)).toEqual([]);
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it('rejects rounded hits that bend a street edge or drift from an oblique cut', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put} = resources;
  try {
    graph.add(
      new GPUStreetParcelSubdivision({
        blocks: getParcelOutputs(view),
        parameters: view('line', 'float32x4', 1),
        output: getSubdivisionOutputs(view)
      })
    );
    const compiled = graph.compile();
    try {
      const largeCoordinate = 1_000_000;
      const bentStreet = makeRing([
        [0, largeCoordinate],
        [4, largeCoordinate],
        [4, largeCoordinate + 0.1875]
      ]);
      const shortBlock = makeRing([
        [largeCoordinate, 0],
        [largeCoordinate + 0.25, 0],
        [largeCoordinate + 0.25, 1],
        [largeCoordinate, 1]
      ]);
      // Rounding the triangle's upper hit changes its area by 1/16.
      // The rectangle's bottom hit stays on the street while missing the requested oblique line.
      const cases: readonly {shell: readonly ParcelVertex[]; line: CutLine}[] = [
        {
          shell: bentStreet,
          line: [
            [2, largeCoordinate],
            [2, largeCoordinate + 1]
          ]
        },
        {
          shell: shortBlock,
          line: [
            [largeCoordinate + 0.0625, -1],
            [largeCoordinate + 0.125, 1]
          ]
        }
      ];
      for (const {shell, line} of cases) {
        loadBlocks(resources, [[shell]]);
        put('line', getGPUStreetParcelSubdivisionParameterValues(...line));
        submitGraph(device, compiled, undefined);
        expect(await readStatus(resources)).toEqual({
          ...COMPLETE_SUBDIVISION,
          unresolvedCount: 1,
          complete: 0
        });
        expect((await resources.integers('parent-codes'))[0]).toBe(CODES.unresolved);
        expect(await readChildren(resources, 0)).toEqual([]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it('preserves the exact coordinate of a vertical cut and uses bitwise identical shared street hits', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put} = resources;
  try {
    graph.add(
      new GPUStreetParcelSubdivision({
        blocks: getParcelOutputs(view),
        parameters: view('line', 'float32x4', 1),
        output: getSubdivisionOutputs(view)
      })
    );
    const compiled = graph.compile();
    try {
      const cutCoordinate = 2 ** -16;
      loadBlocks(resources, [
        [
          makeRing([
            [-1024, 0],
            [1024, 0],
            [1024, 1],
            [-1024, 1]
          ])
        ]
      ]);
      put(
        'line',
        getGPUStreetParcelSubdivisionParameterValues([cutCoordinate, 0], [cutCoordinate, 1])
      );
      submitGraph(device, compiled, undefined);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count: 2,
        requiredCount: 2
      });
      const verticalChildren = await readChildren(resources, 2);
      expect(
        verticalChildren.map(({vertices}) => [vertices[0].point, vertices.at(-1)!.point])
      ).toEqual([
        [
          [cutCoordinate, 1],
          [cutCoordinate, 0]
        ],
        [
          [cutCoordinate, 0],
          [cutCoordinate, 1]
        ]
      ]);

      const lower = [1, -1] as const;
      const upper = [-0.25 - 2 ** -25, 1] as const;
      loadBlocks(resources, [
        [makeRing([lower, upper, [-3, 1], [-3, -1]], 40)],
        [makeRing([upper, lower, [3, -1], [3, 1]], 41)]
      ]);
      put('line', getGPUStreetParcelSubdivisionParameterValues([-2, 0], [2, 0]));
      submitGraph(device, compiled, undefined);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count: 4,
        requiredCount: 4
      });
      const adjoiningChildren = await readChildren(resources, 4);
      expect(adjoiningChildren.map(child => child.parent)).toEqual([0, 0, 1, 1]);
      const hitWords = adjoiningChildren.map(({parent, vertices}) => {
        const street = 40 + parent;
        const hit = vertices.find(
          ({point, halfEdge}, index) =>
            point[1] === 0 &&
            (halfEdge === street ||
              vertices[(index + vertices.length - 1) % vertices.length].halfEdge === street)
        );
        expect(hit).toBeDefined();
        return Array.from(new Uint32Array(Float32Array.from(hit!.point).buffer));
      });
      expect(hitWords).toEqual([hitWords[0], hitWords[0], hitWords[0], hitWords[0]]);
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it('matches exact lattice cuts when a distant oblique line defeats direct float subtraction', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put} = resources;
  try {
    graph.add(
      new GPUStreetParcelSubdivision({
        blocks: getParcelOutputs(view),
        parameters: view('line', 'float32x4', 1),
        output: getSubdivisionOutputs(view)
      })
    );
    const compiled = graph.compile();
    try {
      const distant = 2 ** 20;
      const origin = 2 ** -15;
      const spacing = 2 ** -38;
      put(
        'line',
        getGPUStreetParcelSubdivisionParameterValues([distant, distant], [distant + 1, distant + 1])
      );
      // In lattice units the line is y = x. Use exact integer vertices and rational
      // areas, independently of the float64 clipping oracle's distant-origin subtraction.
      const cases = [
        {
          shell: [
            [0, 0],
            [1, 0],
            [1, 1],
            [0, 1]
          ],
          children: [
            [
              [1, 1],
              [0, 1],
              [0, 0]
            ],
            [
              [0, 0],
              [1, 0],
              [1, 1]
            ]
          ],
          areas: [0.5, 0.5]
        },
        {
          shell: [
            [0, 1],
            [4, 1],
            [4, 3],
            [0, 3]
          ],
          children: [
            [
              [3, 3],
              [0, 3],
              [0, 1],
              [1, 1]
            ],
            [
              [1, 1],
              [4, 1],
              [4, 3],
              [3, 3]
            ]
          ],
          areas: [4, 4]
        }
      ];
      for (const {shell, children, areas} of cases) {
        loadBlocks(resources, [
          [makeRing(shell.map(([x, y]) => [origin + x * spacing, origin + y * spacing] as const))]
        ]);
        submitGraph(device, compiled, undefined);
        expect(await readStatus(resources)).toEqual({
          ...COMPLETE_SUBDIVISION,
          count: 2,
          requiredCount: 2
        });
        const normalized = (await readChildren(resources, 2)).map(({vertices}) =>
          vertices.map(vertex => ({
            ...vertex,
            point: [
              (vertex.point[0] - origin) / spacing,
              (vertex.point[1] - origin) / spacing
            ] as const
          }))
        );
        expect(normalized.map(ring => ring.map(vertex => vertex.point))).toEqual(children);
        expect(normalized.map(ringArea)).toEqual(areas);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it.each([
  {children: 3, vertices: 32, count: 2},
  {children: 4, vertices: 16, count: 2},
  {children: 1, vertices: 32, count: 0},
  {children: 4, vertices: 7, count: 0}
])('writes only whole pairs with $children child rows and $vertices vertex rows', async ({
  children,
  vertices,
  count
}) => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put} = resources;
  try {
    graph.add(
      new GPUStreetParcelSubdivision({
        blocks: getParcelOutputs(view),
        parameters: view('line', 'float32x4', 1),
        output: getSubdivisionOutputs(view, {children, vertices})
      })
    );
    loadBlocks(resources, [[MAIN_SHELL], [DISJOINT_SHELL], [SECOND_SHELL]]);
    put('line', getGPUStreetParcelSubdivisionParameterValues(...OBLIQUE_CUT));
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count,
        requiredCount: 4,
        overflow: 1,
        complete: 0
      });
      expect(await resources.integers('parent-codes')).toEqual([
        count === 0 ? CODES.overflow : CODES.split,
        CODES.disjoint,
        CODES.overflow,
        0,
        0,
        0
      ]);
      const written = await readChildren(resources, count);
      if (count > 0) expectPair(written, 0, MAIN_SHELL, OBLIQUE_CUT);
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it('runs after extraction while preserving parent geometry, provenance and routing CSR', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  const {graph, view, put, integers} = resources;
  try {
    const network = getParcelNetwork(view);
    const output = getParcelOutputs(view);
    const baseline = getParcelOutputs((name, format, length) =>
      view(`baseline-${name}`, format, length)
    );
    const packed = packStreetScene(SINGLE_BLOCK);
    const topology = {
      'csr-offsets': new Uint32Array(packed.csrOffsets),
      'csr-neighbors': new Uint32Array(packed.neighbors),
      'csr-edge-ids': new Uint32Array(packed.edgeIds),
      'csr-weights': new Float32Array(packed.weights)
    };
    const fields = {
      ...topology,
      'piece-positions': new Float32Array(packed.positions),
      'piece-offsets': new Uint32Array(packed.lineOffsets),
      'node-positions': new Float32Array(packed.nodePositions),
      'edge-from': new Uint32Array(packed.edgeFrom),
      'edge-to': new Uint32Array(packed.edgeTo),
      'piece-count': new Uint32Array([SINGLE_BLOCK.streets.length]),
      'piece-required': new Uint32Array([SINGLE_BLOCK.streets.length]),
      'piece-vertex-count': new Uint32Array([packed.positions.length / 2]),
      'piece-vertex-required': new Uint32Array([packed.positions.length / 2]),
      'node-count': new Uint32Array([SINGLE_BLOCK.nodes.length]),
      'node-required': new Uint32Array([SINGLE_BLOCK.nodes.length]),
      'piece-complete': new Uint32Array([1]),
      'piece-overflow': new Uint32Array([0]),
      'piece-candidate-overflow': new Uint32Array([0]),
      'network-overflow': new Uint32Array([0]),
      'network-uncertain': new Uint32Array([0])
    };
    for (const [name, values] of Object.entries(fields)) put(name, values);
    const line: CutLine = [
      [1, 0],
      [1, 4]
    ];
    const parameters = view('line', 'float32x4', 1);
    put('line', getGPUStreetParcelSubdivisionParameterValues(...line));
    graph.add(
      new GPUStreetParcelExtraction({id: 'baseline-extraction', network, output: baseline})
    );
    graph.add(
      new GPUStreetParcelExtraction({
        network,
        output,
        subdivision: {parameters, output: getSubdivisionOutputs(view)}
      })
    );

    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readStatus(resources)).toEqual({
        ...COMPLETE_SUBDIVISION,
        count: 2,
        requiredCount: 2
      });
      const [{shell}] = walkStreetParcels(SINGLE_BLOCK);
      const children = await readChildren(resources, 2);
      expectPair(
        children,
        0,
        shell.map(segment => ({point: segment.start, halfEdge: segment.halfEdge})),
        line
      );
      expect(children.map(child => ringArea(child.vertices))).toEqual([4, 12]);

      const parentFields: Readonly<Record<string, number | undefined>> = {
        'parcel-positions': 8,
        'boundary-half-edges': 4,
        'source-feature-rows': 1,
        'feature-offsets': undefined,
        'polygon-offsets': undefined,
        'ring-offsets': undefined
      };
      for (const [name, liveWords] of Object.entries(parentFields)) {
        expect((await integers(name)).slice(0, liveWords)).toEqual(
          (await integers(`baseline-${name}`)).slice(0, liveWords)
        );
      }
      for (const name of Object.keys(COMPLETE_SUBDIVISION)) {
        expect(await integers(name)).toEqual(await integers(`baseline-${name}`));
      }
      for (const [name, values] of Object.entries(topology)) {
        expect((await integers(name)).slice(0, values.length)).toEqual(
          Array.from(new Uint32Array(values.buffer))
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});
