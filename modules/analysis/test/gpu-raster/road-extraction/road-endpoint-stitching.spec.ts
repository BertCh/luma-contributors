// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURoadEndpointStitchingCapacity,
  GPURoadEndpointStitching,
  type GPURoadEndpointStitchingTile
} from '../../../src/raster-analysis/road-extraction/endpoint-stitching/index';
import {
  addRoadExtractionRecipe,
  getGPURoadExtractionThresholdValues
} from '../../../src/raster-analysis/road-extraction/index';
import {getGPURasterSkeletonNetworkParameterValues} from '../../../src/raster-analysis/skeleton-network/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  findRoadSeamNode,
  fullBounds,
  getDirectedRoadDistances,
  getRoadSeamCellCentre,
  leftBounds,
  makeRoadSeamMask,
  makeRoadSeamScene,
  rightBounds,
  roadSeamScenes,
  stitchingBudgets,
  stitchingGrid,
  stitchingTileCapacity,
  traceMonolithicRoadsOnCPU,
  unitStitchingGrid
} from './road-endpoint-stitching-oracle';
import {makeRoadStitchingOutput} from './road-endpoint-stitching-test-ports';
import {MISSING_NODE, roadThresholds} from './road-extraction-oracle';
import {makeRoadOutput, type RoadTestFormat} from './road-extraction-test-ports';

function makeHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; wordCount: number}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function allocate<Format extends RoadTestFormat>(
    name: string,
    format: Format,
    values: ArrayLike<number>
  ) {
    const components = format.endsWith('x2') ? 2 : 1;
    const buffer = device.createBuffer({
      data: format.startsWith('uint32') ? Uint32Array.from(values) : Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.set(name, {buffer, wordCount: values.length});
    return importGraphBuffer(graph, name, buffer, format, values.length / components);
  }
  return {
    graph,
    allocate,
    output<Format extends RoadTestFormat>(name: string, format: Format, length: number) {
      return allocate(
        name,
        format,
        new Array<number>(length * (format.endsWith('x2') ? 2 : 1)).fill(12345)
      );
    },
    write(name: string, values: Uint32Array) {
      buffers.get(name)!.buffer.write(values);
    },
    read(name: string, type: 'integer' | 'float' = 'integer') {
      const {buffer, wordCount} = buffers.get(name)!;
      return (type === 'float' ? readFloat32 : readUint32)(buffer, wordCount);
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    destroy() {
      compiled?.destroy();
      for (const {buffer} of buffers.values()) buffer.destroy();
    }
  };
}

type Harness = ReturnType<typeof makeHarness>;

function addRoadTile(
  harness: Harness,
  name: string,
  pixelBounds: GPURoadEndpointStitchingTile['pixelBounds'],
  cells: Parameters<typeof makeRoadSeamMask>[1],
  grade?: number,
  globalGrid = stitchingGrid,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
): GPURoadEndpointStitchingTile {
  const {grid, probabilities} = makeRoadSeamMask(pixelBounds, cells, globalGrid);
  const output = makeRoadOutput(
    (port, format, length) => harness.output(`${name}-${port}`, format, length),
    stitchingTileCapacity
  );
  const {outputs} = addRoadExtractionRecipe(harness.graph, {
    id: name,
    grid,
    input: {
      id: `${name}-probabilities`,
      format: 'float32',
      storage: {kind: 'buffer', values: harness.allocate(`${name}-mask`, 'float32', probabilities)}
    },
    thresholds: harness.allocate(
      `${name}-thresholds`,
      'float32',
      getGPURoadExtractionThresholdValues(roadThresholds)
    ),
    parameters: harness.allocate(
      `${name}-parameters`,
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid, cellSizeMode})
    ),
    cellSizeMode,
    ...stitchingBudgets,
    output
  });
  return {pixelBounds, grade, network: outputs};
}

function addStitching(
  harness: Harness,
  tiles: readonly GPURoadEndpointStitchingTile[],
  grid = stitchingGrid,
  cellSizeMode: GPURasterCellSizeMode = 'uniform',
  minimumSpurLength = 0,
  maximumIterations = stitchingBudgets.maximumIterations
) {
  const capacity = getGPURoadEndpointStitchingCapacity(grid, tiles);
  const stitch = new GPURoadEndpointStitching({
    grid,
    cellSizeMode,
    tiles,
    maximumIterations,
    maximumThinningIterations: stitchingBudgets.maximumThinningIterations,
    parameters: harness.allocate(
      'stitch-parameters',
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid, cellSizeMode, minimumSpurLength})
    ),
    output: makeRoadStitchingOutput(
      (name, format, length) => harness.output(`stitched-${name}`, format, length),
      capacity
    )
  });
  harness.graph.add(stitch);
}

async function readStitching(harness: Harness) {
  const [
    offsets,
    neighbors,
    weights,
    nodes,
    [nodeCount],
    [count],
    [pieces],
    [complete],
    [overflow],
    [inputIncomplete],
    [uncertainCount],
    [approximation],
    [converged],
    [iterationLimitReached]
  ] = await Promise.all([
    harness.read('stitched-offsets'),
    harness.read('stitched-neighbors'),
    harness.read('stitched-weights', 'float'),
    harness.read('stitched-positions', 'float'),
    harness.read('stitched-nodes'),
    harness.read('stitched-count'),
    harness.read('stitched-pieces'),
    harness.read('stitched-complete'),
    harness.read('stitched-overflow'),
    harness.read('stitched-input-incomplete'),
    harness.read('stitched-uncertain-count'),
    harness.read('stitched-approximation'),
    harness.read('stitched-converged'),
    harness.read('stitched-iteration-limit-reached')
  ]);
  expect(offsets.slice(nodeCount)).toEqual(new Array(offsets.length - nodeCount).fill(count));
  expect(neighbors.slice(count)).toEqual(new Array(neighbors.length - count).fill(MISSING_NODE));
  expect(weights.slice(count).every(Number.isNaN)).toBe(true);
  return {
    offsets,
    neighbors,
    weights,
    nodes,
    nodeCount,
    count,
    pieces,
    complete,
    overflow,
    inputIncomplete,
    uncertainCount,
    approximation,
    converged,
    iterationLimitReached
  };
}

for (const kind of roadSeamScenes) {
  it(`matches directed terminal connectivity and lengths on the monolithic ${kind}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = makeHarness(device);
    try {
      const scene = makeRoadSeamScene(kind);
      addStitching(
        harness,
        scene.tiles.map(({layer, bounds}, index) =>
          addRoadTile(harness, `tile-${index}`, bounds, layer.cells, layer.grade, scene.grid)
        ),
        scene.grid
      );
      harness.submit();
      const stitched = await readStitching(harness);
      expect(stitched).toMatchObject({
        complete: 1,
        overflow: 0,
        inputIncomplete: 0,
        uncertainCount: 0,
        approximation: 0,
        converged: 1,
        iterationLimitReached: 0,
        count: scene.directedCount,
        pieces: Math.ceil(scene.directedCount / 2)
      });
      const nodes = scene.terminals.map(({cell}) => findRoadSeamNode(stitched, cell, scene.grid));
      const costs = getDirectedRoadDistances(stitched);
      const reference = traceMonolithicRoadsOnCPU(scene.layers, scene.terminals, scene.grid);
      for (const [row, columns] of reference.entries()) {
        for (const [column, distance] of columns.entries()) {
          const actual = costs[nodes[row]][nodes[column]];
          if (distance === Infinity) expect(actual).toBe(Infinity);
          else {
            expect(actual).toBeCloseTo(distance, 5);
            expect(actual).toBeCloseTo(scene.distances[row][column], 5);
          }
        }
      }
    } finally {
      harness.destroy();
    }
  });
}

it('publishes the retained junction on a retrace pruning limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const scene = makeRoadSeamScene('interior-t-junction');
    const tiles = scene.tiles.map(({layer, bounds}, index) =>
      addRoadTile(harness, `tile-${index}`, bounds, layer.cells, layer.grade, scene.grid)
    );
    addStitching(harness, tiles, scene.grid, 'uniform', 5, 0);
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 0,
      inputIncomplete: 0,
      overflow: 0,
      converged: 0,
      iterationLimitReached: 1,
      count: 6,
      pieces: 3
    });
  } finally {
    harness.destroy();
  }
});

it('propagates a source certificate independently of retrace convergence and capacity loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const scene = makeRoadSeamScene('interior-t-junction');
    const tiles = scene.tiles.map(({layer, bounds}, index) =>
      addRoadTile(harness, `tile-${index}`, bounds, layer.cells, layer.grade, scene.grid)
    );
    tiles[0].network = {
      ...tiles[0].network,
      status: {
        ...tiles[0].network.status,
        complete: harness.allocate('source-certificate', 'uint32', [1])
      }
    };
    addStitching(harness, tiles, scene.grid);
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 1,
      inputIncomplete: 0,
      overflow: 0
    });

    harness.write('source-certificate', Uint32Array.of(0));
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 0,
      inputIncomplete: 1,
      overflow: 0,
      converged: 1,
      iterationLimitReached: 0,
      count: 6
    });

    harness.write('source-certificate', Uint32Array.of(1));
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 1,
      inputIncomplete: 0,
      overflow: 0
    });
  } finally {
    harness.destroy();
  }
});

it('preserves every original CSR word for a single tile with a self-edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    addStitching(harness, [
      addRoadTile(harness, 'original', fullBounds, [
        [7, 3],
        [8, 4],
        [9, 5],
        [8, 6],
        [7, 7],
        [6, 6],
        [5, 5],
        [6, 4]
      ])
    ]);
    harness.submit();
    for (const name of ['offsets', 'neighbors', 'weights'] as const) {
      // Reading weights as uint32 also compares untouched sentinel NaN payloads bit for bit.
      expect(await harness.read(`stitched-${name}`)).toEqual(
        await harness.read(`original-${name}`)
      );
    }
    expect(await harness.read('stitched-count')).toEqual([1]);
    expect(await harness.read('stitched-pieces')).toEqual([1]);
    expect(await harness.read('stitched-complete')).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('preserves fixed single-tile CSR words including source ties and padding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const scene = makeRoadSeamScene('elbow');
    const tile = addRoadTile(
      harness,
      'original',
      fullBounds,
      scene.layers[0].cells,
      0,
      unitStitchingGrid
    );
    addStitching(harness, [tile], unitStitchingGrid);
    harness.submit();
    // Node order: west, junction, south. The junction row follows west, corner loop, south.
    const missing = MISSING_NODE;
    const quietNaN = 0x7fc00000;
    const four = 0x40800000;
    const two = 0x40000000;
    const three = 0x40400000;
    const expected = {
      offsets: [0, 1, 4, 5, 5, 5, 5],
      neighbors: [1, 0, 1, 2, 1, missing, missing, missing, missing, missing, missing, missing],
      weights: [
        four,
        four,
        two,
        three,
        three,
        quietNaN,
        quietNaN,
        quietNaN,
        quietNaN,
        quietNaN,
        quietNaN,
        quietNaN
      ]
    };
    for (const [name, words] of Object.entries(expected)) {
      expect(await harness.read(`stitched-${name}`)).toEqual(words);
      expect(await harness.read(`original-${name}`)).toEqual(words);
    }
  } finally {
    harness.destroy();
  }
});

it.each([
  'retrace',
  'explicit'
] as const)('uses the nonzero global latitude on a %s seam', route => {
  return expectGeographicSeam(route === 'explicit');
});

async function expectGeographicSeam(explicit: boolean) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const grid: GPURasterMetadata = {
      width: 8,
      height: 12,
      affine: [1, 0, -10, 0, 1, 60],
      pixelInterpretation: 'point',
      coordinateReferenceSystem: {authority: 'EPSG:4326'}
    };
    const cells = [
      [2, 7],
      [3, 7],
      [4, 7],
      [5, 7]
    ] as const;
    const west = addRoadTile(harness, 'west', [1, 6, 4, 9], cells, 0, grid, 'geographic');
    const east = addRoadTile(harness, 'east', [4, 6, 7, 9], cells, 0, grid, 'geographic');
    if (explicit) {
      const westCells = new Uint32Array(9).fill(MISSING_NODE);
      const eastCells = new Uint32Array(9).fill(MISSING_NODE);
      westCells[5] = 1;
      eastCells[3] = 0;
      west.attachmentNodes = harness.allocate('west-explicit-attachments', 'uint32', westCells);
      east.attachmentNodes = harness.allocate('east-explicit-attachments', 'uint32', eastCells);
    }
    addStitching(harness, [west, east], grid, 'geographic');
    harness.submit();
    const stitched = await readStitching(harness);
    const latitude = (67 * Math.PI) / 180;
    const primeVertical = 6378137 / Math.sqrt(1 - 0.0066943799901413165 * Math.sin(latitude) ** 2);
    const step = (primeVertical * Math.cos(latitude) * Math.PI) / 180;
    expect(stitched).toMatchObject({complete: 1, approximation: 1, count: explicit ? 6 : 2});
    const first = findRoadSeamNode(stitched, explicit ? [3, 7] : [2, 7], grid);
    const second = findRoadSeamNode(stitched, explicit ? [4, 7] : [5, 7], grid);
    for (const [source, destination] of [
      [first, second],
      [second, first]
    ]) {
      const slot = stitched.neighbors.findIndex(
        (neighbor, index) =>
          index >= stitched.offsets[source] &&
          index < stitched.offsets[source + 1] &&
          neighbor === destination
      );
      expect(slot).toBeGreaterThanOrEqual(0);
      expect(stitched.weights[slot] / (explicit ? step : 3 * step)).toBeCloseTo(1, 5);
    }
  } finally {
    harness.destroy();
  }
}

it.each([
  false,
  true
])('publishes displaced and isolated attachments with explicit coverage %s', async explicit => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const allocate = harness.allocate;
    const makeTile = (
      name: string,
      pixelBounds: GPURoadEndpointStitchingTile['pixelBounds'],
      positions: number[],
      hasEdge: boolean
    ): GPURoadEndpointStitchingTile => ({
      pixelBounds,
      network: {
        skeleton: {
          nodes: {
            positions: allocate(`${name}-position`, 'float32x2', positions),
            status: {count: allocate(`${name}-nodes`, 'uint32', [positions.length / 2])}
          },
          edges: {
            endpoints: allocate(
              `${name}-ends`,
              'uint32x2',
              hasEdge ? [0, 1] : [MISSING_NODE, MISSING_NODE]
            ),
            lengths: allocate(`${name}-length`, 'float32', [11]),
            sourceFeatureRows: allocate(`${name}-source`, 'uint32', [31]),
            endAttachmentCells: allocate(`${name}-attachment`, 'uint32', [35]),
            status: {count: allocate(`${name}-edges`, 'uint32', [Number(hasEdge)])}
          }
        },
        status: {
          complete: allocate(`${name}-complete`, 'uint32', [1]),
          overflow: allocate(`${name}-overflow`, 'uint32', [0])
        }
      }
    });
    const firstTile = makeTile(
      'first',
      leftBounds,
      [...getRoadSeamCellCentre([1, 5]), ...getRoadSeamCellCentre([4, 4])],
      true
    );
    const secondTile = makeTile('second', rightBounds, [...getRoadSeamCellCentre([6, 5])], false);
    if (explicit) {
      const firstMap = new Uint32Array(66).fill(MISSING_NODE);
      firstMap[35] = 1;
      firstTile.attachmentNodes = allocate('first-explicit-attachments', 'uint32', firstMap);
    }
    const map = new Uint32Array(66).fill(MISSING_NODE);
    map[30] = 0;
    secondTile.attachmentNodes = allocate('explicit-attachments', 'uint32', map);
    addStitching(harness, [firstTile, secondTile]);

    harness.submit();
    const first = await readStitching(harness);
    expect(first).toMatchObject({
      complete: Number(explicit),
      inputIncomplete: Number(!explicit),
      overflow: 0,
      count: 4,
      nodeCount: 3
    });
    expect(first.offsets).toEqual([0, 1, 3, 4]);
    const distances = getDirectedRoadDistances(first);
    expect(distances[0][2]).toBeCloseTo(11 + Math.hypot(2, -0.25), 5);
    expect(distances[2][0]).toBeCloseTo(11 + Math.hypot(2, -0.25), 5);

    map[30] = 1; // outside the live node prefix
    harness.write('explicit-attachments', map);
    harness.submit();
    const malformed = await readStitching(harness);
    expect(malformed).toMatchObject({complete: 0, inputIncomplete: 1, overflow: 0, count: 2});
    expect(getDirectedRoadDistances(malformed)[0][2]).toBe(Infinity);

    map[30] = 0;
    harness.write('explicit-attachments', map);
    harness.write('first-complete', Uint32Array.of(0));
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 0,
      inputIncomplete: 1,
      overflow: 0,
      count: 4
    });

    harness.write('first-complete', Uint32Array.of(1));
    harness.write('first-overflow', Uint32Array.of(1));
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: 0,
      inputIncomplete: 1,
      overflow: 1,
      count: 4
    });

    harness.write('first-overflow', Uint32Array.of(0));
    harness.submit();
    expect(await readStitching(harness)).toMatchObject({
      complete: Number(explicit),
      inputIncomplete: Number(!explicit),
      overflow: 0,
      count: 4
    });
  } finally {
    harness.destroy();
  }
});
