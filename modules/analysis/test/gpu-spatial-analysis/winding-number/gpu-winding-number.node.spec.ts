// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUWindingNumber,
  type GPUWindingNumberMeshInput,
  type GPUWindingNumberOutput,
  type GPUWindingNumberProps,
  type GPUWindingNumberRingInput
} from '../../../src/gpu-spatial-analysis/winding-number/gpu-winding-number';
import {getGPUWindingNumberParameterValues} from '../../../src/gpu-spatial-analysis/winding-number/winding-number-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  combineCubes,
  computeWindingReference,
  getCancellingFaceWinding,
  getSlenderFaceWinding,
  getTiltedFaceQueries,
  makeBowTie,
  makeBudgetMesh,
  makeBudgetRings,
  makeCancellingFace,
  makeCube,
  makeNestedRings,
  makeSlenderFace,
  makeTiltedFace,
  makeWideRing
} from './winding-number-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function makeOutput(graph: GPUCommandGraph, length = 1): GPUWindingNumberOutput {
  return {
    windingNumber: createTransientView(graph, 'winding', 'float32', length),
    inside: createTransientView(graph, 'inside', 'uint32', length),
    validity: createTransientView(graph, 'validity', 'uint32', length),
    status: {
      iterationCount: createTransientView(graph, 'iteration-count', 'uint32', 1),
      converged: createTransientView(graph, 'converged', 'uint32', 1),
      iterationLimitReached: createTransientView(graph, 'iteration-limit', 'uint32', 1)
    }
  };
}

function makeMeshProps(
  graph: GPUCommandGraph,
  triangleCount = 12,
  queryCount = 1,
  positionCount = 8
): GPUWindingNumberProps & GPUWindingNumberMeshInput {
  return {
    kind: 'triangle-mesh',
    positions: createTransientView(graph, 'positions', 'float32x3', positionCount),
    triangles: createTransientView(graph, 'triangles', 'uint32x3', triangleCount),
    queries: createTransientView(graph, 'queries', 'float32x3', queryCount),
    output: makeOutput(graph, queryCount)
  };
}

function makeRingProps(
  graph: GPUCommandGraph,
  positionCount = 7,
  offsetCount = 3,
  queryCount = 1
): GPUWindingNumberProps & GPUWindingNumberRingInput {
  return {
    kind: 'polygon-rings',
    positions: createTransientView(graph, 'positions', 'float32x2', positionCount),
    ringOffsets: createTransientView(graph, 'offsets', 'uint32', offsetCount),
    queries: createTransientView(graph, 'queries', 'float32x2', queryCount),
    output: makeOutput(graph, queryCount)
  };
}

function expectValues(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - value)).toBeLessThan(1e-12);
  }
}

it('computes analytic cube, opening, nested shell and inverted shell values in float64', () => {
  const closedQueries = new Float32Array([0, 0, 0, 2, 0, 0]);
  expectValues(computeWindingReference(makeCube(), closedQueries).windingNumber, [1, 0]);
  const openQueries = new Float32Array([0, 0, 0, 0, 0, 0.875, 0, 0, 1.125]);
  const missingFaceWinding = Math.atan2(1, 0.125 * Math.sqrt(2 + 0.125 ** 2)) / Math.PI;
  const open = computeWindingReference(makeCube(1, true), openQueries);
  expectValues(open.windingNumber, [5 / 6, 1 - missingFaceWinding, missingFaceWinding]);
  expect(open.inside).toEqual([1, 1, 0]);

  const nestedQueries = new Float32Array([0, 0, 0, 0.75, 0, 0, 2, 0, 0]);
  expectValues(
    computeWindingReference(combineCubes(false), nestedQueries).windingNumber,
    [2, 1, 0]
  );
  expectValues(computeWindingReference(combineCubes(true), nestedQueries).windingNumber, [0, 1, 0]);
  const cube = makeCube();
  const inverted = {...cube, triangles: Uint32Array.from(cube.triangles).reverse()};
  const negative = computeWindingReference(inverted, closedQueries);
  expectValues(negative.windingNumber, [-1, 0]);
  expect(negative.inside).toEqual([0, 0]);
});

it('has nonzero analytic open-cube winding even when float32 subtraction overflows', () => {
  for (const radius of [1e-22, 1, 1e30, 1.6e38]) {
    const queries = new Float32Array([0, 0, 0, 0, 0, 2 * radius]);
    const mesh = makeCube(radius, true);
    const oracle = computeWindingReference(mesh, queries);
    expectValues(oracle.windingNumber, [5 / 6, 1 / 6]);
    expect(oracle.inside).toEqual([1, 0]);
    if (radius === 1.6e38) {
      const endpoint = mesh.positions[2];
      const query = queries[5];
      expect(Math.fround(endpoint - query)).toBe(-Infinity);
      const scaledDifference = Math.fround(
        Math.fround(endpoint * 2 ** -64) - Math.fround(query * 2 ** -64)
      );
      const expected = (endpoint - query) * 2 ** -64;
      expect(Math.abs((scaledDifference - expected) / expected)).toBeLessThan(1e-7);
    }
  }
});

function interpretWindingKernels(
  geometry: Parameters<typeof computeWindingReference>[0],
  queries: Float32Array,
  threshold = 0.5
) {
  const graph = new GPUCommandGraph(device);
  const dimension = geometry.kind === 'triangle-mesh' ? 3 : 2;
  const queryCount = queries.length / dimension;
  const positionCount = geometry.positions.length / dimension;
  const props =
    geometry.kind === 'triangle-mesh'
      ? makeMeshProps(graph, geometry.triangles.length / 3, queryCount, positionCount)
      : makeRingProps(graph, positionCount, geometry.ringOffsets.length, queryCount);
  const parameters = createTransientView(graph, 'settings', 'float32', 1);
  const contributor = new GPUWindingNumber({...props, parameters});
  const kernels = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  const winding = new Float32Array(queryCount);
  const inside = new Uint32Array(queryCount);
  const validity = new Uint32Array(queryCount);
  const topologyInvalid = new Uint32Array(1);
  const memory: Record<string, Float32Array | Uint32Array> = {
    queries,
    positions: geometry.positions,
    ...(geometry.kind === 'triangle-mesh'
      ? {triangles: geometry.triangles}
      : {
          ringOffsets: geometry.ringOffsets,
          topologyInvalid,
          fillTarget: topologyInvalid,
          successors: new Uint32Array(positionCount)
        }),
    settings: getGPUWindingNumberParameterValues(threshold),
    accumulator: new Uint32Array(queryCount),
    winding,
    inside,
    validity,
    iterationCount: new Uint32Array(1),
    converged: new Uint32Array(1),
    iterationLimitReached: new Uint32Array(1)
  };
  for (const {source, constants} of kernels) {
    const bindings: Record<number, Float32Array | Uint32Array> = {};
    for (const binding of new WgslReflect(source).storage) {
      bindings[binding.binding] = memory[binding.name];
    }
    // The interpreter treats WGSL phony assignments as ordinary variable writes.
    const executableSource = source.replace(/^\s*_ = [^;]+;\s*$/gm, '');
    new WgslExec(new WgslParser().parse(executableSource)).dispatchWorkgroups(
      'main',
      1,
      {0: bindings},
      {constants}
    );
  }
  return {windingNumber: [...winding], inside: [...inside], validity: [...validity]};
}

it('interprets the emitted WGSL for the open cube at the float32 range limit', () => {
  const result = interpretWindingKernels(
    makeCube(1.6e38, true),
    new Float32Array([0, 0, 0, 0, 0, 3.2e38])
  );
  expect(result.windingNumber[0]).toBeCloseTo(5 / 6, 5);
  expect(result.windingNumber[1]).toBeCloseTo(1 / 6, 5);
  expect(result.inside).toEqual([1, 0]);
  expect(result.validity).toEqual([1, 1]);
});

it('keeps a slender face for every cyclic ordering, even when float64 edge differences collapse', () => {
  const queries = new Float32Array([0, 0, 1]);
  for (const length of [2 ** 26, 2 ** 60]) {
    const expected = getSlenderFaceWinding(length);
    for (const rotation of [0, 1, 2]) {
      const mesh = makeSlenderFace(length, rotation);
      expectValues(computeWindingReference(mesh, queries, 0.1).windingNumber, [expected]);
      const result = interpretWindingKernels(mesh, queries, 0.1);
      expect(result.windingNumber[0]).toBeCloseTo(expected, 5);
      expect(result.inside).toEqual([1]);
      expect(result.validity).toEqual([1]);
    }
  }
});

it.each([
  2 ** -15,
  2 ** -30
])('matches the analytic winding and containment when solid-angle terms cancel at scale %s', scale => {
  const queries = new Float32Array([0, 0, scale]);
  const threshold = -0.2;
  const expected = getCancellingFaceWinding(scale);
  for (const rotation of [0, 1, 2]) {
    const mesh = makeCancellingFace(scale, rotation);
    const result = interpretWindingKernels(mesh, queries, threshold);
    expect(result.windingNumber[0]).toBeCloseTo(expected, 6);
    expect(result.inside).toEqual([1]);
    expect(result.validity).toEqual([1]);
    const oracle = computeWindingReference(mesh, queries, threshold);
    expectValues(oracle.windingNumber, [expected]);
    expect(oracle.inside).toEqual([1]);
    expect(oracle.validity).toEqual([1]);
  }
});

it('distinguishes a tilted face from adjacent points on both sides and its coplanar exterior', () => {
  const mesh = makeTiltedFace();
  const queries = getTiltedFaceQueries();
  const expected = computeWindingReference(mesh, queries);
  expect(expected.validity).toEqual([0, 1, 1, 1]);
  expect(expected.windingNumber[1]).toBeGreaterThan(0.49);
  expect(expected.windingNumber[2]).toBeLessThan(-0.49);
  const result = interpretWindingKernels(mesh, queries);
  expect(result.validity, `tilted-face winding: ${result.windingNumber}`).toEqual([0, 1, 1, 1]);
  expect(result.windingNumber[0]).toBeNaN();
  expect(result.windingNumber[1]).toBeCloseTo(expected.windingNumber[1], 5);
  expect(result.windingNumber[2]).toBeCloseTo(expected.windingNumber[2], 5);
  expect(result.windingNumber[3]).toBe(0);
});

it('separates wide ring interior, boundary and exterior even when normalized rays are antiparallel', () => {
  const rings = makeWideRing();
  const queries = new Float32Array([0, 1, 0, 0, 0, -1]);
  const expected = computeWindingReference(rings, queries);
  expectValues([expected.windingNumber[0], expected.windingNumber[2]], [1, 0]);
  expect(expected.windingNumber[1]).toBeNaN();
  const result = interpretWindingKernels(rings, queries);
  expect(result.validity).toEqual([1, 0, 1]);
  expect(result.inside).toEqual([1, 0, 0]);
  expect(result.windingNumber[0]).toBeCloseTo(1, 5);
  expect(result.windingNumber[1]).toBeNaN();
  expect(result.windingNumber[2]).toBeCloseTo(0, 5);
});

it('keeps orientation in rings, closes their ends separately and detects the self-crossing boundary', () => {
  const nested = computeWindingReference(makeNestedRings(), new Float32Array([0, 0, 1, 0, 3, 0]));
  expectValues(nested.windingNumber, [0, 1, 0]);
  expect(nested.inside).toEqual([0, 1, 0]);
  const bowTie = computeWindingReference(makeBowTie(), new Float32Array([0, 1, 0, -1, 0, 0]));
  expectValues(bowTie.windingNumber.slice(0, 2), [1, -1]);
  expect(bowTie.windingNumber[2]).toBeNaN();
  expect(bowTie.inside).toEqual([1, 0, 0]);
  expect(bowTie.validity).toEqual([1, 1, 0]);
});

it('distinguishes a nonzero primitive prefix from the cancelled winding of the full geometry', () => {
  const queries = new Float32Array([0, 0, 0]);
  const mesh = makeBudgetMesh();
  expectValues(computeWindingReference(mesh, queries, 0.5, 0).windingNumber, [0]);
  expectValues(computeWindingReference(mesh, queries, 0.5, 64).windingNumber, [1]);
  expectValues(computeWindingReference(mesh, queries).windingNumber, [0]);
  const rings = makeBudgetRings();
  const ringQueries = new Float32Array([0, 0]);
  expectValues(computeWindingReference(rings, ringQueries, 0.5, 64).windingNumber, [0.75]);
  expectValues(computeWindingReference(rings, ringQueries).windingNumber, [0]);
});

it('refuses unsupported modes, spatial context, shapes, formats and budgets at construction', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeMeshProps(graph);
  const reject = (overrides: Partial<typeof props>, message: RegExp) =>
    expect(() => new GPUWindingNumber({...props, ...overrides})).toThrow(message);

  reject(
    {kind: 'rings' as typeof props.kind},
    /^winding-number kind .*triangle-mesh.*polygon-rings/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^winding-number spatialContext does not support longitude-latitude coordinates/
  );
  reject({maximumIterations: -1}, /^winding-number maximumIterations .*\[0, 256\]/);
  reject({maximumIterations: 257}, /^winding-number maximumIterations .*\[0, 256\]/);
  reject({maximumIterations: 1.5}, /^winding-number maximumIterations .*\[0, 256\]/);
  reject(
    {positions: createTransientView(graph, 'empty-positions', 'float32x3', 0)},
    /^winding-number positions.length .*\[1, 1048576\]/
  );
  reject(
    {positions: createTransientView(graph, 'extra-positions', 'float32x3', 1_048_577)},
    /^winding-number positions.length .*\[1, 1048576\]/
  );
  reject(
    {
      positions: createTransientView(
        graph,
        'wrong-format',
        'float32x2',
        8
      ) as unknown as typeof props.positions
    },
    /^winding-number positions must be packed, uint32-aligned float32x3/
  );
  reject(
    {queries: createTransientView(graph, 'too-many-queries', 'float32x3', 65_537)},
    /^winding-number queries.length .*\[0, 65536\]/
  );
  reject(
    {
      queries: createTransientView(
        graph,
        'wrong-queries',
        'float32x2',
        1
      ) as unknown as typeof props.queries
    },
    /^winding-number queries must be packed, uint32-aligned float32x3/
  );
  reject(
    {triangles: createTransientView(graph, 'extra-triangles', 'uint32x3', 16_385)},
    /^winding-number triangles.length .*\[0, 16384\]/
  );
  reject(
    {
      triangles: createTransientView(
        graph,
        'wrong-triangles',
        'uint32',
        36
      ) as unknown as typeof props.triangles
    },
    /^winding-number triangles must be packed, uint32-aligned uint32x3/
  );
  reject(
    {parameters: createTransientView(graph, 'long-parameters', 'float32', 2)},
    /^winding-number parameters must have 1 rows/
  );
  reject(
    {
      parameters: createTransientView(
        graph,
        'wrong-parameters',
        'uint32',
        1
      ) as unknown as GraphDataView<'float32'>
    },
    /^winding-number parameters must be packed, uint32-aligned float32/
  );
});

it('refuses infeasible ring offset lengths and wrong ring layouts at construction', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeRingProps(graph);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        ringOffsets: createTransientView(graph, 'too-few-offsets', 'uint32', 1)
      })
  ).toThrow(/^winding-number ringOffsets.length .*\[2, 3\]/);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        ringOffsets: createTransientView(graph, 'too-many-offsets', 'uint32', 4)
      })
  ).toThrow(/^winding-number ringOffsets.length .*\[2, 3\]/);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        ringOffsets: createTransientView(
          graph,
          'wrong-offsets',
          'float32',
          3
        ) as unknown as typeof props.ringOffsets
      })
  ).toThrow(/^winding-number ringOffsets must be packed, uint32-aligned uint32/);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        positions: createTransientView(graph, 'too-few-vertices', 'float32x2', 2)
      })
  ).toThrow(/^winding-number positions.length .*\[3, 16384\]/);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        positions: createTransientView(graph, 'too-many-vertices', 'float32x2', 16_385)
      })
  ).toThrow(/^winding-number positions.length .*\[3, 16384\]/);
});

it('rejects geographic CRS identifiers and explicit angular units with a planar none metric', () => {
  const props = makeRingProps(new GPUCommandGraph(device));
  for (const frame of [
    {id: 'geographic', kind: 'crs', crs: 'EPSG:4326'},
    {id: 'geographic', kind: 'crs', crs: 'urn:ogc:def:crs:EPSG::4269'},
    {id: 'angular', kind: 'crs', unit: {name: 'radians', degreesPerUnit: 180 / Math.PI}}
  ] as const) {
    expect(
      () =>
        new GPUWindingNumber({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'none', frame}
        })
    ).toThrow(/^winding-number spatialContext.frame must identify Cartesian coordinates/);
  }
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'none',
          frame: {id: 'projected', kind: 'crs', crs: 'EPSG:3857'}
        }
      })
  ).not.toThrow();
});

it('checks each output length and format, including every named status scalar', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeMeshProps(graph);
  const output = props.output;
  expect(
    () => new GPUWindingNumber({...props, output: undefined as unknown as typeof output})
  ).toThrow(/^winding-number output must supply the caller-owned views/);
  expect(
    () =>
      new GPUWindingNumber({
        ...props,
        output: {...output, status: undefined as unknown as typeof output.status}
      })
  ).toThrow(/^winding-number output.status must supply the three status views/);
  for (const name of ['windingNumber', 'validity', 'inside'] as const) {
    const format = output[name].format;
    const tooShort = createTransientView(graph, `short-${name}`, format, 0);
    const wrong = createTransientView(
      graph,
      `wrong-${name}`,
      format === 'float32' ? 'uint32' : 'float32',
      1
    );
    expect(() => new GPUWindingNumber({...props, output: {...output, [name]: tooShort}})).toThrow(
      new RegExp(`^winding-number output\\.${name}\\.length must be at least queries.length`)
    );
    expect(() => new GPUWindingNumber({...props, output: {...output, [name]: wrong}})).toThrow(
      new RegExp(`^winding-number output\\.${name} must be packed, uint32-aligned ${format}`)
    );
  }
  for (const name of ['iterationCount', 'converged', 'iterationLimitReached'] as const) {
    const tooLong = createTransientView(graph, `long-${name}`, 'uint32', 2);
    const wrong = createTransientView(graph, `wrong-${name}`, 'float32', 1);
    const withStatus = (view: GraphDataView) =>
      new GPUWindingNumber({
        ...props,
        output: {...output, status: {...output.status, [name]: view}}
      });
    expect(() => withStatus(tooLong)).toThrow(
      new RegExp(`^winding-number output\\.status\\.${name} must have 1 rows`)
    );
    expect(() => withStatus(wrong)).toThrow(
      new RegExp(`^winding-number output\\.status\\.${name} must be packed, uint32-aligned uint32`)
    );
  }
  const extra = {...output.status, overflow: output.inside};
  expect(() => new GPUWindingNumber({...props, output: {...output, status: extra}})).toThrow(
    /^winding-number output.status.overflow is unsupported/
  );
  const hidden = Object.defineProperty({...output.status}, 'complete', {value: output.inside});
  expect(() => new GPUWindingNumber({...props, output: {...output, status: hidden}})).toThrow(
    /^winding-number output.status.complete is unsupported/
  );
  let reads = 0;
  const inherited = Object.assign(
    Object.create({
      get complete() {
        reads++;
        return output.inside;
      }
    }),
    output.status
  );
  expect(() => new GPUWindingNumber({...props, output: {...output, status: inherited}})).toThrow(
    /^winding-number output.status.complete is unsupported/
  );
  expect(reads).toBe(0);
});

it('refuses aliased inputs or outputs and foreign graph resources', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeMeshProps(graph);
  expect(
    () => new GPUWindingNumber({...props, output: {...props.output, validity: props.output.inside}})
  ).toThrow(
    /^winding-number .*output.inside.*output.validity.*must not overlap|^winding-number .*output.validity.*output.inside.*must not overlap/
  );
  expect(() => new GPUWindingNumber({...props, parameters: props.output.windingNumber})).toThrow(
    /^winding-number outputs must not share buffers with inputs.*output.windingNumber.*parameters/
  );
  expect(() => new GPUWindingNumber(props).getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^winding-number .*views must belong to the target graph/
  );
});

it('requires a single imported handle for disjoint writable views of one physical buffer', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeMeshProps(graph);
  const buffer = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const first = graph.importBuffer({id: 'first', byteLength: 260, usage: Buffer.STORAGE}, buffer);
    const second = graph.importBuffer(
      {id: 'second', byteLength: 260, usage: Buffer.STORAGE},
      buffer
    );
    const makeWinding = (handle: typeof first) =>
      new GPUWindingNumber({
        ...props,
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            iterationCount: graph.createDataView(first, {format: 'uint32', length: 1}),
            converged: graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 256})
          }
        }
      });
    expect(() => makeWinding(second)).toThrow(
      /must use one graph handle for the same writable physical buffer/
    );
    expect(() => makeWinding(first).getCommandNodes(graph)).not.toThrow();
  } finally {
    buffer.destroy();
  }
});

it('packs a replayable finite threshold and preserves its sign', () => {
  expect([...getGPUWindingNumberParameterValues()]).toEqual([0.5]);
  expect([...getGPUWindingNumberParameterValues(-1.25)]).toEqual([-1.25]);
  expect(() => getGPUWindingNumberParameterValues(Infinity)).toThrow(
    /^winding-number threshold must be a finite number/
  );
  expect(() => getGPUWindingNumberParameterValues(1e45, 'custom')).toThrow(
    /^custom threshold must be a finite number/
  );
});

it('snapshots nested output maps and emits exact signed-angle tiles with a bounded loop', () => {
  const graph = new GPUCommandGraph(device);
  const setup = makeMeshProps(graph, 65);
  const props = {
    ...setup,
    maximumIterations: 2,
    output: {...setup.output, status: {...setup.output.status}}
  };
  const contributor = new GPUWindingNumber(props);
  props.maximumIterations = 0;
  props.triangles = createTransientView(graph, 'mutated-triangles', 'uint32x3', 1);
  props.output.inside = props.output.validity;
  props.output.status.converged = props.output.status.iterationCount;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(5);
  expect(() => graph.add(nodes)).not.toThrow();
  expect(getParsedKernelSources(nodes).size).toBeGreaterThanOrEqual(4);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  const tiles = kernels.filter(kernel => kernel.id.includes('-tile-'));
  expect(tiles.map(tile => tile.constants)).toEqual([
    expect.objectContaining({FIRST_PRIMITIVE: 0, TILE_PRIMITIVE_COUNT: 64, POSITION_COUNT: 8}),
    expect.objectContaining({FIRST_PRIMITIVE: 64, TILE_PRIMITIVE_COUNT: 1, POSITION_COUNT: 8})
  ]);
  expect(tiles[0].source).toBe(tiles[1].source);
  expect(tiles[0].source).toContain('tilePrimitive < 64u');
  expect(tiles[0].source).toContain('guardedAtan2');
  expect(kernels.at(-1)?.constants).toMatchObject({PROCESSED_TILE_COUNT: 2, COMPLETE_TRAVERSAL: 1});
});

it('declares ring validation before closing edges and writes status on zero tiles or zero queries', () => {
  const ringGraph = new GPUCommandGraph(device);
  const rings = new GPUWindingNumber(makeRingProps(ringGraph));
  const ringNodes = rings.getCommandNodes(ringGraph);
  expect(ringNodes).toHaveLength(rings.estimatedCommandNodeCount);
  expect(getParsedKernelSources(ringNodes).size).toBe(7);
  const ids = ringNodes.map(node => node.id);
  expect(ids).toEqual([
    'winding-number-reset-ring-topology',
    'winding-number-validate-ring-offsets',
    'winding-number-find-ring-successors',
    'winding-number-initialize',
    'winding-number-tile-0',
    'winding-number-publish-queries',
    'winding-number-publish-status'
  ]);

  const graph = new GPUCommandGraph(device);
  const mesh = new GPUWindingNumber({...makeMeshProps(graph), maximumIterations: 0});
  const nodes = mesh.getCommandNodes(graph);
  expect(nodes).toHaveLength(mesh.estimatedCommandNodeCount);
  expect(getGPUCommandNodeKernelSources(nodes).at(-1)?.constants).toMatchObject({
    PROCESSED_TILE_COUNT: 0,
    COMPLETE_TRAVERSAL: 0
  });

  const emptyGraph = new GPUCommandGraph(device);
  const empty = new GPUWindingNumber(makeMeshProps(emptyGraph, 12, 0));
  const emptyNodes = empty.getCommandNodes(emptyGraph);
  expect(emptyNodes).toHaveLength(empty.estimatedCommandNodeCount);
  expect(emptyNodes).toHaveLength(1);
  expect(getGPUCommandNodeKernelSources(emptyNodes)[0].constants).toMatchObject({
    PROCESSED_TILE_COUNT: 0,
    COMPLETE_TRAVERSAL: 1
  });
});

it('publishes status for an empty query view at the end of its buffer and checks unused graph ownership', () => {
  const graph = new GPUCommandGraph(device);
  const handle = graph.createTransientBuffer({
    id: 'end-query',
    byteLength: 256,
    usage: Buffer.STORAGE
  });
  const queries = graph.createDataView(handle, {format: 'float32x3', length: 0, byteOffset: 256});
  const props = {...makeMeshProps(graph, 12, 0), queries};
  const nodes = new GPUWindingNumber(props).getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual(['winding-number-publish-status']);
  expect(getGPUCommandNodeKernelSources(nodes)[0].constants).toMatchObject({
    PROCESSED_TILE_COUNT: 0,
    COMPLETE_TRAVERSAL: 1
  });
  const foreignGraph = new GPUCommandGraph(device);
  const positions = createTransientView(foreignGraph, 'foreign-positions', 'float32x3', 8);
  expect(() => new GPUWindingNumber({...props, positions}).getCommandNodes(graph)).toThrow(
    /^winding-number views must belong to the target graph/
  );
});

it('honors maximumIterations zero for a 65-triangle mesh', () => {
  const graph = new GPUCommandGraph(device);
  const props = {...makeMeshProps(graph, 65), maximumIterations: 0};
  const nodes = new GPUWindingNumber(props).getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([
    'winding-number-initialize',
    'winding-number-publish-queries',
    'winding-number-publish-status'
  ]);
  expect(getGPUCommandNodeKernelSources(nodes).at(-1)?.constants).toMatchObject({
    PROCESSED_TILE_COUNT: 0,
    COMPLETE_TRAVERSAL: 0
  });
});

it('defaults to 64 tiles and declares the exact command budget at the maximum', () => {
  const graph = new GPUCommandGraph(device);
  const props = makeMeshProps(graph, 16_384);
  const defaultBudget = new GPUWindingNumber(props);
  expect(defaultBudget.estimatedCommandNodeCount).toBe(67);
  const maximumBudget = new GPUWindingNumber({...props, maximumIterations: 256});
  expect(maximumBudget.estimatedCommandNodeCount).toBe(259);
  expect(maximumBudget.getCommandNodes(graph)).toHaveLength(259);
});
