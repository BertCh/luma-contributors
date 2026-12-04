// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUStreetParcelExtraction,
  type GPUStreetParcelExtractionStatus
} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction';
import {GPUTensorFieldStreetTracing} from '../../../src/gpu-network/tensor-street-tracing/gpu-tensor-field-street-tracing';
import {
  getGPUTensorFieldStreetTracingParameterValues,
  getGPUTensorStreetBasisValues
} from '../../../src/gpu-network/tensor-street-tracing/street-tracing-parameters';
import {getStreetOutputs} from '../../gpu-raster/tensor-street-tracing/street-tracing-fixture';
import {
  GRID_SCENE,
  type ReferenceScene
} from '../../gpu-raster/tensor-street-tracing/street-tracing-reference';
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
import {
  EXTREME_TRIANGLE,
  getInsetBlocks,
  NESTED_BLOCKS,
  RECTANGULAR_BLOCKS,
  signedArea,
  SINGLE_BLOCK,
  summarizeParcels,
  TOUCHING_HOLE_DIRECTIONS,
  TOUCHING_HOLES,
  walkStreetParcels,
  type Parcel,
  type Point,
  type StreetScene
} from './street-parcel-reference';

const COMPLETE_STATUS = {
  count: 0,
  requiredCount: 0,
  overflow: 0,
  inputIncomplete: 0,
  candidateOverflow: 0,
  invalidCount: 0,
  unresolvedCount: 0,
  complete: 1
} satisfies Record<keyof GPUStreetParcelExtractionStatus, number>;

function createResources(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const destroy = () => {
    for (const buffer of buffers.values()) buffer.destroy();
  };
  const view = <Format extends FixtureFormat>(name: string, format: Format, length: number) => {
    const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
    const buffer = createOutputBuffer(device, length * components);
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const integers = (name: string) => readUint32(buffers.get(name)!);
  const floats = (name: string) => readFloat32(buffers.get(name)!);
  const put = (name: string, values: Uint32Array | Float32Array) =>
    buffers.get(name)!.write(values);
  const status = async () =>
    Object.fromEntries(
      await Promise.all(
        Object.keys(COMPLETE_STATUS).map(async name => [name, (await integers(name))[0]])
      )
    );
  return {graph, buffers, view, destroy, integers, floats, put, status};
}

function loadNetwork(
  resources: ReturnType<typeof createResources>,
  scene: StreetScene,
  rawEndpoints?: {first: Point; last: Point}
) {
  const packed = packStreetScene(scene, rawEndpoints);
  const keep = new Map<string, number[]>();
  const put = (name: string, values: number[], padding: number, floating = false) => {
    const length = resources.buffers.get(name)!.byteLength / 4;
    const storage = floating ? new Float32Array(length) : new Uint32Array(length);
    storage.fill(padding);
    storage.set(values);
    resources.put(name, storage);
    // Compare raw bits of inputs, including the unused storage and NaN sentinel values.
    keep.set(name, Array.from(new Uint32Array(storage.buffer)));
  };
  put('piece-positions', packed.positions, NaN, true);
  put('piece-offsets', packed.lineOffsets, packed.positions.length / 2);
  put(
    'piece-source-rows',
    scene.streets.map((_, index) => 100 + index),
    0xffffffff
  );
  put('node-positions', packed.nodePositions, NaN, true);
  put('edge-from', packed.edgeFrom, 0xffffffff);
  put('edge-to', packed.edgeTo, 0xffffffff);
  put('edge-lengths', packed.edgeLengths, 0, true);
  put('csr-offsets', packed.csrOffsets, packed.neighbors.length);
  put('csr-neighbors', packed.neighbors, 0xffffffff);
  put('csr-weights', packed.weights, NaN, true);
  put('csr-edge-ids', packed.edgeIds, 0xffffffff);
  put('piece-count', [scene.streets.length], 0);
  put('piece-required', [scene.streets.length], 0);
  put('piece-complete', [1], 0);
  put('piece-vertex-count', [packed.positions.length / 2], 0);
  put('piece-vertex-required', [packed.positions.length / 2], 0);
  put('node-count', [scene.nodes.length], 0);
  put('node-required', [scene.nodes.length], 0);
  for (const name of [
    'piece-overflow',
    'piece-candidate-overflow',
    'network-overflow',
    'network-uncertain'
  ]) {
    put(name, [0], 0);
  }
  return keep;
}

async function readParcels(
  resources: ReturnType<typeof createResources>,
  count: number
): Promise<Parcel[]> {
  const [features, polygons, rings, positions, halfEdges, sourceRows] = await Promise.all([
    resources.integers('feature-offsets'),
    resources.integers('polygon-offsets'),
    resources.integers('ring-offsets'),
    resources.floats('parcel-positions'),
    resources.integers('boundary-half-edges'),
    resources.integers('source-feature-rows')
  ]);
  expect(features).toEqual(features.map((_, index) => Math.min(index, count)));
  expect(polygons.slice(count).every(value => value === polygons[count])).toBe(true);
  expect(rings.slice(polygons[count]).every(value => value === rings[polygons[count]])).toBe(true);
  expect(polygons[0]).toBe(0);
  expect(rings[0]).toBe(0);
  const point = (row: number): Point => {
    const coordinate: Point = [positions[2 * row], positions[2 * row + 1]];
    expect(coordinate.every(Number.isFinite)).toBe(true);
    return coordinate;
  };
  return Array.from({length: count}, (_, parcel) => {
    const startRing = polygons[parcel];
    const endRing = polygons[parcel + 1];
    expect(endRing).toBeGreaterThan(startRing);
    const walks = Array.from({length: endRing - startRing}, (_, offset) => {
      const ring = startRing + offset;
      const first = rings[ring];
      const last = rings[ring + 1];
      expect(last - first).toBeGreaterThanOrEqual(3);
      return Array.from({length: last - first}, (_, vertex) => {
        const row = first + vertex;
        return {
          start: point(row),
          end: point(row + 1 < last ? row + 1 : first),
          halfEdge: halfEdges[row]
        };
      });
    });
    const [shell, ...holes] = walks;
    expect(sourceRows[parcel]).toBe(Math.floor(shell[0].halfEdge / 2));
    expect(signedArea(shell)).toBeGreaterThan(0);
    for (const hole of holes) expect(signedArea(hole)).toBeLessThan(0);
    return {shell, holes};
  });
}

it('matches the CPU planar-face walk across replay and preserves noded geometry and the CSR byte for byte', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  try {
    const {graph, view} = resources;
    graph.add(
      new GPUStreetParcelExtraction({
        network: getParcelNetwork(view),
        output: getParcelOutputs(view)
      })
    );
    const compiled = graph.compile();
    const run = () => submitGraph(device, compiled, undefined);
    try {
      for (const scene of [
        RECTANGULAR_BLOCKS,
        NESTED_BLOCKS,
        {...NESTED_BLOCKS, streets: NESTED_BLOCKS.streets.slice(0, 2)},
        TOUCHING_HOLES,
        getInsetBlocks(1)
      ]) {
        const preserved = loadNetwork(
          resources,
          scene,
          scene.nodes === NESTED_BLOCKS.nodes ? {first: [0.125, 0], last: [0, 0.125]} : undefined
        );
        run();
        const expected = walkStreetParcels(scene);
        expect(await resources.status()).toEqual({
          ...COMPLETE_STATUS,
          count: expected.length,
          requiredCount: expected.length
        });
        const parcels = await readParcels(resources, expected.length);
        const summary = summarizeParcels(parcels);
        expect(summary).toEqual(summarizeParcels(expected));
        if (scene === TOUCHING_HOLES) {
          expect(summary.map(({holes}) => 1 + holes.length)).toEqual([3, 1, 1]);
          expect(summary[0].holes.map(hole => hole.map(row => row[2]))).toEqual(
            TOUCHING_HOLE_DIRECTIONS
          );
          expect(summary[0].holes.map(hole => hole.length)).toEqual([4, 4]);
        }
        for (const [name, words] of preserved)
          expect(await resources.integers(name), name).toEqual(words);
      }

      loadNetwork(resources, SINGLE_BLOCK);
      resources.put('piece-complete', Uint32Array.of(0));
      run();
      expect(await resources.status()).toEqual({
        ...COMPLETE_STATUS,
        inputIncomplete: 1,
        complete: 0
      });
      expect(await readParcels(resources, 0)).toEqual([]);

      for (const [name, liveCount] of [
        ['piece-required', 4],
        ['node-required', 4],
        ['piece-vertex-required', 8]
      ] as const) {
        loadNetwork(resources, SINGLE_BLOCK);
        resources.put(name, Uint32Array.of(liveCount - 1));
        run();
        expect(await resources.status(), name).toEqual({
          ...COMPLETE_STATUS,
          invalidCount: 1,
          complete: 0
        });
        expect(await readParcels(resources, 0)).toEqual([]);

        resources.put(name, Uint32Array.of(liveCount + 1));
        run();
        expect(await resources.status(), name).toEqual({
          ...COMPLETE_STATUS,
          inputIncomplete: 1,
          complete: 0
        });
        expect(await readParcels(resources, 0)).toEqual([]);
      }

      loadNetwork(resources, EXTREME_TRIANGLE);
      run();
      // The exact doubled area is -2^-80 * (2^30 - 2^-80). The two tiny coordinates
      // occur in four copied vertices and on an endpoint of all three piece rows.
      expect(await resources.status()).toEqual({...COMPLETE_STATUS, invalidCount: 7, complete: 0});
      expect(await readParcels(resources, 0)).toEqual([]);

      loadNetwork(resources, SINGLE_BLOCK);
      resources.put('piece-candidate-overflow', Uint32Array.of(1));
      run();
      expect(await resources.status()).toEqual({
        ...COMPLETE_STATUS,
        candidateOverflow: 1,
        inputIncomplete: 1,
        complete: 0
      });
      expect(await readParcels(resources, 0)).toEqual([]);

      loadNetwork(resources, RECTANGULAR_BLOCKS);
      resources.put('network-uncertain', Uint32Array.of(1));
      run();
      expect(await resources.status()).toEqual({
        ...COMPLETE_STATUS,
        inputIncomplete: 1,
        complete: 0
      });

      loadNetwork(resources, RECTANGULAR_BLOCKS);
      resources.put('edge-from', Uint32Array.of(12)); // The view has 16 rows, but only 12 are live.
      run();
      expect(await resources.status()).toEqual({...COMPLETE_STATUS, invalidCount: 1, complete: 0});
      expect(await readParcels(resources, 0)).toEqual([]);

      loadNetwork(resources, RECTANGULAR_BLOCKS);
      resources.put('piece-positions', Float32Array.of(NaN));
      run();
      expect(await resources.status()).toEqual({...COMPLETE_STATUS, invalidCount: 1, complete: 0});
      expect(await readParcels(resources, 0)).toEqual([]);

      loadNetwork(resources, {nodes: [], streets: []});
      run();
      expect(await resources.status()).toEqual(COMPLETE_STATUS);
      expect(await readParcels(resources, 0)).toEqual([]);

      loadNetwork(resources, RECTANGULAR_BLOCKS);
      run();
      expect(await resources.status()).toEqual({...COMPLETE_STATUS, count: 3, requiredCount: 3});
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

it('publishes a complete prefix and never writes a shell without its hole', async () => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  try {
    const {graph, view} = resources;
    graph.add(
      new GPUStreetParcelExtraction({
        network: getParcelNetwork(view),
        output: getParcelOutputs(view, {parcels: 2, rings: 3, vertices: 8})
      })
    );
    loadNetwork(resources, NESTED_BLOCKS);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await resources.status()).toEqual({
        ...COMPLETE_STATUS,
        count: 1,
        requiredCount: 2,
        overflow: 1,
        complete: 0
      });
      expect(summarizeParcels(await readParcels(resources, 1))).toEqual(
        summarizeParcels(walkStreetParcels(NESTED_BLOCKS).slice(0, 1))
      );
      expect(await resources.integers('polygon-offsets')).toEqual([0, 2, 2]);
      expect(await resources.integers('ring-offsets')).toEqual([0, 4, 8, 8]);

      // Now the first parcel itself needs more than eight vertices. Its hole is still required
      // and the later four-vertex parcel cannot bypass it.
      const outer = NESTED_BLOCKS.streets[0];
      const longer: StreetScene = {
        ...NESTED_BLOCKS,
        streets: [
          {...outer, interior: [[4, 0], ...(outer.interior ?? [])]},
          ...NESTED_BLOCKS.streets.slice(1)
        ]
      };
      loadNetwork(resources, longer);
      submitGraph(device, compiled, undefined);
      expect(await resources.status()).toEqual({
        ...COMPLETE_STATUS,
        requiredCount: 2,
        overflow: 1,
        complete: 0
      });
      expect(await readParcels(resources, 0)).toEqual([]);
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});

const TRACED_BLOCK_SCENE: ReferenceScene = {
  ...GRID_SCENE,
  grid: {width: 8, height: 8, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
  settings: {stepLength: 0.5, separationDistance: 0.125, seedJitter: 0, localOrigin: [0, 0]},
  seedColumns: 2,
  seedRows: 2,
  stepsPerDirection: 12
};

async function readTracedStreetScene(
  resources: ReturnType<typeof createResources>
): Promise<StreetScene> {
  const {integers, floats} = resources;
  const [[nodeCount], [pieceCount], nodePositions, positions, offsets, fromRows, toRows] =
    await Promise.all([
      integers('node-count'),
      integers('piece-count'),
      floats('node-positions'),
      floats('piece-positions'),
      integers('piece-offsets'),
      integers('edge-from'),
      integers('edge-to')
    ]);
  const nodes = Array.from(
    {length: nodeCount},
    (_, row): Point => [nodePositions[2 * row], nodePositions[2 * row + 1]]
  );
  const streets = Array.from({length: pieceCount}, (_, row) => {
    const firstInterior = offsets[row] + 1;
    const interior = Array.from(
      {length: offsets[row + 1] - firstInterior - 1},
      (_, offset): Point => {
        const address = 2 * (firstInterior + offset);
        return [positions[address], positions[address + 1]];
      }
    );
    return {from: fromRows[row], to: toRows[row], interior};
  });
  return {nodes, streets};
}

it.each([
  {label: 'a cross with no bounded face', scene: GRID_SCENE, expectedCount: 0, expectedPieces: 4},
  {label: 'a rectangular block', scene: TRACED_BLOCK_SCENE, expectedCount: 1, expectedPieces: 12}
])('consumes live tracer output for $label in the same graph', async ({
  scene,
  expectedCount,
  expectedPieces
}) => {
  const device = await getWebGPUTestDevice('core');
  requireTestDevice(device);
  const resources = createResources(device);
  try {
    const {graph, view, put, integers} = resources;
    const {grid, seed, seedColumns, seedRows, stepsPerDirection, settings, elements} = scene;
    const parameters = getGPUTensorFieldStreetTracingParameterValues(settings, grid);
    const basis = getGPUTensorStreetBasisValues(elements!);
    const lineCapacity = 2 * seedColumns * seedRows;
    const positionCapacity = lineCapacity * (2 * stepsPerDirection + 1);
    const traceOutput = getStreetOutputs(
      view,
      grid.width * grid.height,
      lineCapacity,
      positionCapacity
    );
    const trace = new GPUTensorFieldStreetTracing({
      grid,
      seedColumns,
      seedRows,
      stepsPerDirection,
      intersectionCapacity: 128,
      maximumIterations: 8,
      seed: view('trace-seed', 'uint32', 1),
      snapTolerance: view('trace-tolerance', 'float32', 1),
      parameters: view('trace-parameters', 'float32', parameters.length),
      basis: view('trace-basis', 'float32', basis.length),
      output: traceOutput
    });
    put('trace-seed', Uint32Array.of(seed));
    put('trace-tolerance', Float32Array.of(0));
    put('trace-parameters', parameters);
    put('trace-basis', basis);
    graph.add(trace);
    // The tracer fixture also has a 'complete' buffer. Keep both producers' destinations distinct.
    graph.add(
      new GPUStreetParcelExtraction({
        network: traceOutput.network,
        spatialContext: trace.spatialContext,
        output: getParcelOutputs((name, format, length) =>
          view(name in COMPLETE_STATUS ? `parcel-${name}` : name, format, length)
        )
      })
    );
    const compiled = graph.compile();
    try {
      const run = () => submitGraph(device, compiled, undefined);
      const readParcelStatus = async () =>
        Object.fromEntries(
          await Promise.all(
            Object.keys(COMPLETE_STATUS).map(async name => [
              name,
              (await integers(`parcel-${name}`))[0]
            ])
          )
        );
      run();
      expect((await integers('complete'))[0]).toBe(1);
      expect((await integers('piece-count'))[0]).toBe(expectedPieces);
      expect(await readParcelStatus()).toEqual({
        ...COMPLETE_STATUS,
        count: expectedCount,
        requiredCount: expectedCount
      });
      const parcels = await readParcels(resources, expectedCount);
      const traced = await readTracedStreetScene(resources);
      expect(summarizeParcels(parcels)).toEqual(summarizeParcels(walkStreetParcels(traced)));
      if (expectedCount !== 0) {
        // Two horizontal and two vertical lines run through the seed rows and columns at 2 and 6.
        const shell = parcels[0].shell;
        expect(signedArea(shell)).toBe(16);
        expect(parcels[0].holes).toEqual([]);
        const directions = new Set(shell.map(segment => segment.halfEdge));
        expect(directions.size).toBe(4);
        for (const segment of shell) {
          const street = traced.streets[Math.floor(segment.halfEdge / 2)];
          const path = [
            traced.nodes[street.from],
            ...(street.interior ?? []),
            traced.nodes[street.to]
          ];
          if ((segment.halfEdge & 1) !== 0) path.reverse();
          expect(
            path
              .slice(1)
              .some(
                (point, index) =>
                  point[0] === segment.end[0] &&
                  point[1] === segment.end[1] &&
                  path[index][0] === segment.start[0] &&
                  path[index][1] === segment.start[1]
              )
          ).toBe(true);
        }

        const invalidParameters = parameters.slice();
        invalidParameters[0] = NaN;
        put('trace-parameters', invalidParameters);
        run();
        expect((await integers('network-overflow'))[0]).toBe(1);
        expect(await readParcelStatus()).toMatchObject({
          count: 0,
          requiredCount: 0,
          inputIncomplete: 1,
          complete: 0
        });
        expect(await readParcels(resources, 0)).toEqual([]);

        put('trace-parameters', parameters);
        run();
        expect((await integers('network-overflow'))[0]).toBe(0);
        expect(await readParcelStatus()).toEqual({...COMPLETE_STATUS, count: 1, requiredCount: 1});
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    resources.destroy();
  }
});
