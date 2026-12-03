// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterSkeleton} from '../../../src/raster-analysis/gpu-raster-skeleton';
import {
  GPURasterSkeletonNetwork,
  getGPURasterSkeletonNetworkParameterValues,
  getGPURasterSkeletonNetworkUint32ParameterValues
} from '../../../src/raster-analysis/skeleton-network/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {expectCensusValues} from '../census-raster-oracle-utils';
import {
  makeSkeletonGrid,
  makeSkeletonMask,
  skeletonFixtures,
  traceSkeletonOnCPU
} from './skeleton-network-oracle';

type SkeletonCase = {
  grid: GPURasterMetadata;
  mask: number[];
  minimumSpurLength?: number;
  maximumIterations?: number;
  maximumThinningIterations?: number;
  cellSizeMode?: GPURasterCellSizeMode;
  spatialContext?: GPUSpatialContext;
  localOrigin?: readonly [number, number];
  capacities?: {nodes: number; edges: number; vertices: number};
  validity?: number[];
  noDataValue?: number;
  expectedSkeleton?: readonly number[];
  expectThinningLimit?: boolean;
};

type HarnessFormat = 'float32' | 'float32x2' | 'uint32' | 'uint32x2';

function createNetworkHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; words: number; integer: boolean}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function allocate<Format extends HarnessFormat>(format: Format, values: ArrayLike<number>) {
    const components = format.endsWith('x2') ? 2 : 1;
    const integer = format.startsWith('uint32');
    const buffer = device.createBuffer({
      data: integer ? Uint32Array.from(values) : Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const view = importGraphBuffer(
      graph,
      `skeleton-test-${buffers.length}`,
      buffer,
      format,
      values.length / components
    );
    return {view, buffer};
  }
  return {
    graph,
    input: allocate,
    output<Format extends HarnessFormat>(name: string, format: Format, length: number) {
      const words = length * (format.endsWith('x2') ? 2 : 1);
      const {view, buffer} = allocate(format, new Array<number>(words).fill(12345));
      outputs.set(name, {buffer, words, integer: format.startsWith('uint32')});
      return view;
    },
    async submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
      const result: Record<string, number[]> = {};
      for (const [name, {buffer, words, integer}] of outputs) {
        result[name] = await (integer ? readUint32 : readFloat32)(buffer, words);
      }
      return result;
    },
    destroy() {
      compiled?.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

function declareNetwork(
  harness: ReturnType<typeof createNetworkHarness>,
  {
    grid,
    mask,
    minimumSpurLength = 0,
    maximumIterations = 8,
    maximumThinningIterations = 64,
    cellSizeMode = 'uniform',
    spatialContext,
    localOrigin,
    capacities = {nodes: 32, edges: 32, vertices: 128},
    validity,
    noDataValue
  }: SkeletonCase
) {
  const source = harness.input('uint32', mask);
  const uint32Parameters =
    noDataValue === undefined
      ? undefined
      : harness.input('uint32', getGPURasterSkeletonNetworkUint32ParameterValues(noDataValue));
  const parameters = harness.input(
    'float32',
    getGPURasterSkeletonNetworkParameterValues({
      grid,
      minimumSpurLength,
      cellSizeMode,
      spatialContext,
      localOrigin
    })
  );
  const word = (name: string) => harness.output(name, 'uint32', 1);
  harness.graph.add(
    new GPURasterSkeletonNetwork({
      grid,
      parameters: parameters.view,
      uint32Parameters: uint32Parameters?.view,
      cellSizeMode,
      spatialContext,
      localOrigin,
      maximumIterations,
      maximumThinningIterations,
      input: {
        id: 'mask',
        format: 'uint32',
        storage: {kind: 'buffer', values: source.view},
        noDataValue,
        validity: validity ? harness.input('uint32', validity).view : undefined
      },
      output: {
        nodes: {
          positions: harness.output('positions', 'float32x2', capacities.nodes),
          status: {
            count: word('nodeCount'),
            requiredCount: word('requiredNodeCount'),
            overflow: word('nodeOverflow')
          }
        },
        edges: {
          endpoints: harness.output('endpoints', 'uint32x2', capacities.edges),
          polylineOffsets: harness.output('offsets', 'uint32', capacities.edges + 1),
          vertices: harness.output('vertices', 'float32x2', capacities.vertices),
          lengths: harness.output('lengths', 'float32', capacities.edges),
          sourceFeatureRows: harness.output('sourceFeatureRows', 'uint32', capacities.edges),
          endAttachmentCells: harness.output('endAttachmentCells', 'uint32', capacities.edges),
          status: {
            count: word('edgeCount'),
            requiredCount: word('requiredEdgeCount'),
            overflow: word('edgeOverflow'),
            vertexCount: word('vertexCount'),
            requiredVertexCount: word('requiredVertexCount')
          }
        },
        status: {
          complete: word('complete'),
          approximation: word('approximation'),
          converged: word('converged'),
          iterationCount: word('iterationCount'),
          iterationLimitReached: word('iterationLimitReached')
        }
      }
    })
  );
  return {maskBuffer: source.buffer, noDataBuffer: uint32Parameters?.buffer};
}

async function compareNetwork(options: SkeletonCase) {
  const {
    grid,
    mask,
    minimumSpurLength = 0,
    maximumIterations = 8,
    maximumThinningIterations = 64,
    cellSizeMode = 'uniform',
    capacities = {nodes: 32, edges: 32, vertices: 128},
    validity,
    noDataValue,
    expectedSkeleton,
    expectThinningLimit = false,
    localOrigin = [0, 0]
  } = options;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createNetworkHarness(device);
  const cleanMask = mask.map((value, index) =>
    Number(value !== 0 && value !== noDataValue && (!validity || validity[index] !== 0))
  );
  let actual: Record<string, number[]>;
  try {
    harness.graph.add(
      new GPURasterSkeleton({
        grid,
        input: harness.input('uint32', cleanMask).view,
        maximumIterations: maximumThinningIterations,
        output: {
          skeleton: harness.output('skeleton', 'uint32', mask.length),
          status: {converged: harness.output('thinningConverged', 'uint32', 1)}
        }
      })
    );
    declareNetwork(harness, options);
    actual = await harness.submit();
  } finally {
    harness.destroy();
  }
  expect(actual['skeleton']).toEqual(expectedSkeleton ?? cleanMask);
  expect(actual['thinningConverged']).toEqual([Number(!expectThinningLimit)]);
  const oracle = traceSkeletonOnCPU(
    actual['skeleton'],
    grid,
    minimumSpurLength,
    maximumIterations,
    cellSizeMode
  );
  const nodes = oracle.nodes.slice(0, capacities.nodes);
  const nodeRows = new Map(nodes.map((cell, index) => [cell, index]));
  const edgeLengths: number[] = [];
  const offsets = [0];
  const vertices: number[] = [];
  const edgeEndpoints: number[] = [];
  const sourceFeatureRows: number[] = [];
  const endAttachmentCells: number[] = [];
  const centre = (cell: number) => {
    const [worldX, worldY] = oracle.centre(cell);
    return [worldX - localOrigin[0], worldY - localOrigin[1]];
  };
  for (const edge of oracle.edges) {
    const start = nodeRows.get(edge.start);
    const end = nodeRows.get(edge.end);
    if (
      start === undefined ||
      end === undefined ||
      edgeLengths.length === capacities.edges ||
      vertices.length / 2 + edge.cells.length > capacities.vertices
    )
      break;
    edgeEndpoints.push(start, end);
    sourceFeatureRows.push(edge.cells[0]);
    endAttachmentCells.push(edge.cells[edge.cells.length - 1]);
    edgeLengths.push(edge.length);
    vertices.push(...edge.cells.flatMap(centre));
    offsets.push(vertices.length / 2);
  }
  const positions = nodes.flatMap(centre);
  // World coordinates in these fixtures are dyadic or small decimal degree values. Ground
  // lengths admit float32 rounding in the affine, latitude scale and tree summation.
  expectCensusValues(actual['positions'].slice(0, positions.length), positions, 1e-5);
  expectCensusValues(actual['vertices'].slice(0, vertices.length), vertices, 1e-5);
  expectCensusValues(actual['endpoints'].slice(0, edgeEndpoints.length), edgeEndpoints);
  expectCensusValues(
    actual['sourceFeatureRows'].slice(0, sourceFeatureRows.length),
    sourceFeatureRows
  );
  expectCensusValues(
    actual['endAttachmentCells'].slice(0, endAttachmentCells.length),
    endAttachmentCells
  );
  expectCensusValues(
    actual['lengths'].slice(0, edgeLengths.length),
    edgeLengths,
    cellSizeMode === 'uniform' ? 1e-5 : 0.05
  );
  expectCensusValues(actual['offsets'].slice(0, offsets.length), offsets);
  for (const [field, length] of Object.entries({
    positions: positions.length,
    vertices: vertices.length,
    endpoints: edgeEndpoints.length,
    lengths: edgeLengths.length,
    sourceFeatureRows: sourceFeatureRows.length,
    endAttachmentCells: endAttachmentCells.length,
    offsets: offsets.length
  })) {
    expect(
      actual[field].slice(length).every(value => value === 12345),
      field
    ).toBe(true);
  }
  const nodeOverflow = nodes.length !== oracle.nodes.length;
  const edgeOverflow = edgeLengths.length !== oracle.edges.length;
  const converged = oracle.converged && !expectThinningLimit;
  const status = {
    nodeCount: nodes.length,
    requiredNodeCount: oracle.nodes.length,
    nodeOverflow: Number(nodeOverflow),
    edgeCount: edgeLengths.length,
    requiredEdgeCount: oracle.edges.length,
    edgeOverflow: Number(edgeOverflow),
    vertexCount: vertices.length / 2,
    requiredVertexCount: oracle.edges.reduce((count, edge) => count + edge.cells.length, 0),
    complete: Number(converged && !nodeOverflow && !edgeOverflow),
    approximation: Number(cellSizeMode !== 'uniform'),
    converged: Number(converged),
    iterationCount: oracle.iterationCount,
    iterationLimitReached: Number(!converged)
  };
  for (const [name, value] of Object.entries(status)) expect(actual[name], name).toEqual([value]);
  return actual;
}

for (const [name, fixture] of Object.entries(skeletonFixtures)) {
  if (name === 'plus') continue;
  it(`extracts ${name} as an ordered undirected network`, async () => {
    await compareNetwork({...fixture, minimumSpurLength: name === 'spurs' ? 2 : 0});
  });
}

it('uses contracted costs and preserves the attachments needed to reconstruct a plus route', async () => {
  const actual = await compareNetwork(skeletonFixtures.plus);
  const westEdge = 1;
  const eastEdge = 2;
  expect(actual['endpoints'].slice(2 * westEdge, 2 * eastEdge + 2)).toEqual([2, 1, 1, 3]);
  expect(actual['endAttachmentCells'][westEdge]).toBe(39);
  expect(actual['sourceFeatureRows'][eastEdge]).toBe(41);
  const contractedCost = actual['lengths'][westEdge] + actual['lengths'][eastEdge];
  expect(contractedCost).toBe(6);

  // The centre cell 40 connects attachment cells 39 and 41 on the original skeleton.
  const offsets = actual['offsets'];
  const west = actual['vertices'].slice(2 * offsets[westEdge], 2 * offsets[westEdge + 1]);
  const east = actual['vertices'].slice(2 * offsets[eastEdge], 2 * offsets[eastEdge + 1]);
  const route = [...west, 4.5, 4.5, ...east];
  expectCensusValues(route, Array.from({length: 9}, (_, column) => [column + 0.5, 4.5]).flat());
  let travelLength = 0;
  for (let word = 2; word < route.length; word += 2) {
    travelLength += Math.hypot(route[word] - route[word - 2], route[word + 1] - route[word - 1]);
  }
  expect(travelLength).toBe(8);
});

for (const maximumIterations of [0, 1, 2]) {
  it(`publishes the pruning cascade with a ${maximumIterations}-round budget`, async () => {
    await compareNetwork({...skeletonFixtures.cascade, maximumIterations, minimumSpurLength: 5.5});
  });
}

for (const [name, capacities] of Object.entries({
  nodes: {nodes: 3, edges: 6, vertices: 32},
  edges: {nodes: 8, edges: 2, vertices: 32},
  vertices: {nodes: 8, edges: 6, vertices: 6}
})) {
  it(`preserves a coherent prefix when capacity runs out of ${name}`, async () => {
    await compareNetwork({...skeletonFixtures.plus, capacities});
  });
}

it('carries isolated valid cells and excludes both invalid cells and raw nodata', async () => {
  const grid = makeSkeletonGrid(6, 6);
  const mask = makeSkeletonMask(grid, [
    [1, 1],
    [3, 3],
    [5, 5]
  ]);
  mask[7] = 17;
  mask[21] = 8;
  mask[35] = 8;
  const validity = new Array<number>(mask.length).fill(1);
  validity[21] = 0;
  await compareNetwork({grid, mask, noDataValue: 17, validity});
});

it('publishes zero edge counts and an explicit terminal offset for an empty mask', async () => {
  const grid = makeSkeletonGrid(5, 3);
  await compareNetwork({grid, mask: makeSkeletonMask(grid)});
});

it('uses the current skeleton and withholds completeness at the thinning limit', async () => {
  const grid = makeSkeletonGrid(13, 11);
  const mask = makeSkeletonMask(
    grid,
    ...Array.from({length: 7}, (_, row) =>
      Array.from({length: 9}, (_, column) => [column + 2, row + 2] as const)
    )
  );
  await compareNetwork({
    grid,
    mask,
    maximumThinningIterations: 1,
    expectedSkeleton: [
      '0000000000000',
      '0000000000000',
      '0000000000000',
      '0001111111000',
      '0001111111000',
      '0001111111000',
      '0001111111000',
      '0001111110000',
      '0000000000000',
      '0000000000000',
      '0000000000000'
    ]
      .join('')
      .split('')
      .map(Number),
    expectThinningLimit: true
  });
});

it('publishes geographic positions and midpoint-scaled ground lengths', async () => {
  const grid: GPURasterMetadata = {
    ...makeSkeletonGrid(5, 5),
    affine: [0.125, 0, -10, 0, -0.125, 61]
  };
  const mask = makeSkeletonMask(grid, [
    [1, 1],
    [2, 2],
    [3, 3]
  ]);
  await compareNetwork({grid, mask, cellSizeMode: 'geographic'});
});

it.each([-90, 90])('publishes an exact zero edge length at latitude %d', async latitude => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [90, 0, 0, 0, -1, latitude],
    pixelInterpretation: 'point'
  };
  const result = await compareNetwork({
    grid,
    mask: [1, 1],
    cellSizeMode: 'geographic',
    maximumIterations: 0,
    maximumThinningIterations: 1
  });
  expect(result['edgeCount']).toEqual([1]);
  expect(result['lengths'][0]).toBe(0);
});

it('preserves a positive geographic edge length one float32 latitude below the north pole', async () => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [90, 0, 0, 0, -1, 90 - 2 ** -17],
    pixelInterpretation: 'point'
  };
  await compareNetwork({
    grid,
    mask: [1, 1],
    cellSizeMode: 'geographic',
    maximumIterations: 0,
    maximumThinningIterations: 1
  });
});

it('ranks a 513-vertex polyline across workgroup and scan boundaries', async () => {
  const grid = makeSkeletonGrid(513, 1);
  await compareNetwork({
    grid,
    mask: new Array<number>(513).fill(1),
    capacities: {nodes: 2, edges: 1, vertices: 513}
  });
});

it('preserves a one-cell edge at a large affine origin using local placement', async () => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [1, 0, 16777217, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createNetworkHarness(device);
  try {
    expect(() => getGPURasterSkeletonNetworkParameterValues({grid})).toThrow(
      /resolve cell centres/
    );
    declareNetwork(harness, {grid, mask: [1, 1], localOrigin: [16777217, 0]});
    const result = await harness.submit();
    expectCensusValues(result['vertices'].slice(0, 4), [0, 0, 1, 0]);
    expectCensusValues(result['positions'].slice(0, 4), [0, 0, 1, 0]);
    expectCensusValues(result['lengths'].slice(0, 1), [1]);
    expect(result['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

for (const frameRelative of [false, true]) {
  it(`scales Web Mercator at 60°N with ${frameRelative ? 'a relative frame' : 'a local output origin'}`, async () => {
    const northing = 6378137 * Math.asinh(Math.tan(Math.PI / 3));
    // WGS84 prime-vertical radius divided by the Web Mercator radius, times cos(60°).
    const flattening = 1 / 298.257223563;
    const expectedLength = 50 / Math.sqrt(1 - flattening * (2 - flattening) * 0.75);
    const grid: GPURasterMetadata = {
      width: 2,
      height: 1,
      affine: [100, 0, 0, 0, -100, frameRelative ? 0 : northing],
      pixelInterpretation: 'point',
      coordinateReferenceSystem: {authority: 'EPSG:3857'}
    };
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createNetworkHarness(device);
    try {
      declareNetwork(harness, {
        grid,
        mask: [1, 1],
        cellSizeMode: 'web-mercator',
        localOrigin: frameRelative ? undefined : [0, northing],
        spatialContext: frameRelative
          ? {
              coordinateSpace: 'planar',
              metric: 'native',
              frame: {
                id: 'relative Mercator',
                kind: 'crs',
                crs: 'EPSG:3857',
                anchor: 'relative-origin',
                origin: [0, northing]
              }
            }
          : undefined
      });
      const result = await harness.submit();
      expectCensusValues(result['vertices'].slice(0, 4), [0, 0, 100, 0]);
      expectCensusValues(result['lengths'].slice(0, 1), [expectedLength], 0.0001);
      expect(result['approximation']).toEqual([1]);
      expect(result['complete']).toEqual([1]);
    } finally {
      harness.destroy();
    }
  });
}

it('updates the exact uint32 nodata sentinel on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createNetworkHarness(device);
  try {
    const noDataValues = [17, 18, 16777219, 16777220];
    const {noDataBuffer} = declareNetwork(harness, {
      grid: makeSkeletonGrid(7, 1),
      mask: [17, 0, 18, 0, 16777219, 0, 16777220],
      noDataValue: noDataValues[0]
    });
    for (const [missingIndex, sentinel] of noDataValues.entries()) {
      noDataBuffer!.write(getGPURasterSkeletonNetworkUint32ParameterValues(sentinel));
      const result = await harness.submit();
      expect(result['nodeCount']).toEqual([3]);
      expect(result['edgeCount']).toEqual([0]);
      expectCensusValues(
        result['positions'].slice(0, 6),
        [0.5, 2.5, 4.5, 6.5].filter((_, index) => index !== missingIndex).flatMap(x => [x, 0.5])
      );
      expect(result['complete']).toEqual([1]);
    }
  } finally {
    harness.destroy();
  }
});

it('clears pruning exhaustion and counts when replaying a cascade, an empty mask and the cascade', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createNetworkHarness(device);
  try {
    const fixture = skeletonFixtures.cascade;
    const {maskBuffer} = declareNetwork(harness, {
      ...fixture,
      minimumSpurLength: 5.5,
      maximumIterations: 1
    });
    for (const empty of [false, true, false]) {
      maskBuffer.write(
        empty ? new Uint32Array(fixture.mask.length) : Uint32Array.from(fixture.mask)
      );
      const result = await harness.submit();
      expect(result['nodeCount']).toEqual([empty ? 0 : 4]);
      expect(result['edgeCount']).toEqual([empty ? 0 : 3]);
      expect(result['vertexCount']).toEqual([empty ? 0 : 22]);
      expect(result['offsets'].slice(0, empty ? 1 : 4)).toEqual(empty ? [0] : [0, 8, 14, 22]);
      expect(result['iterationCount']).toEqual([1]);
      expect(result['converged']).toEqual([Number(empty)]);
      expect(result['iterationLimitReached']).toEqual([Number(!empty)]);
      expect(result['complete']).toEqual([Number(empty)]);
    }
  } finally {
    harness.destroy();
  }
});
