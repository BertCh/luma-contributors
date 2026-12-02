// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT,
  getGPUFlowCartogramParameterValues,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  GPUFlowCartogram,
  type GPUFlowCartogramParameters,
  type GPUFlowCartogramStatus
} from '../../../src/gpu-spatial-analysis/flow-cartogram';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  concentratedCartogramDensity,
  computeFlowCartogramReference,
  CROSSING_CARTOGRAM_FIXTURE,
  hasCollapsedOrDoubledEdges,
  hasProperCrossings,
  maxAreaError,
  PADDED_CARTOGRAM_FIXTURE,
  rectangle,
  ringArea,
  WALL_CARTOGRAM_FIXTURE,
  type FlowFixture
} from './flow-cartogram-reference';

type Scenario = {
  fixture: FlowFixture;
  grid?: GPURasterMetadata;
  controls?: GPUFlowCartogramParameters;
  maximumIterations?: number;
  maximumCorrections?: number;
  edgeSubdivisionCount?: number;
  layout?: {featureOffsets: number[]; polygonOffsets: number[]};
  crossingCapacity?: number;
  density?: {
    values: number[];
    validity?: number[];
    scale?: number;
    offset?: number;
    noDataValue?: number;
  };
  replayWeights?: number[];
  replayRingOffsets?: number[];
};

const STATUS_FIELDS = [
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'crossingDetected'
] as const satisfies readonly (keyof GPUFlowCartogramStatus)[];

async function runCartogram(device: Device, scenario: Scenario) {
  const {fixture, controls, maximumIterations, crossingCapacity, density} = scenario;
  const edgeSubdivisionCount =
    scenario.edgeSubdivisionCount ?? DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT;
  const {width, height} = fixture;
  const grid: GPURasterMetadata = scenario.grid ?? {
    width,
    height,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) => {
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE | Buffer.COPY_DST});
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(
        graph,
        name,
        buffer,
        format,
        data.length / (format === 'float32x2' ? 2 : 1)
      )
    };
  };
  const output = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    count: number
  ) => {
    const buffer = createOutputBuffer(device, count * (format === 'float32x2' ? 2 : 1));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, count)};
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  const nativeDevice = device.handle as GPUDevice;
  nativeDevice.pushErrorScope('validation');
  try {
    const packed = getGPUFlowCartogramParameterValues(grid, controls);
    parameters = new GPUParameterBuffer(device, {
      id: 'flow-parameters',
      format: 'float32',
      length: GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
      values: packed
    });
    const worldOrigin = [packed[0], packed[1]];
    const worldStep = [packed[2], packed[3]];
    const sourcePositions = fixture.rings.flatMap(ring =>
      ring.flatMap(point =>
        point.map((coordinate, axis) => worldOrigin[axis] + coordinate * worldStep[axis])
      )
    );
    let vertexCount = 0;
    const offsets = fixture.rings.map(ring => {
      vertexCount += ring.length;
      return vertexCount;
    });
    const featureCount = fixture.weights.length;
    const identityOffsets = Array.from({length: featureCount + 1}, (_, row) => row);
    const featureOffsets = Uint32Array.from(scenario.layout?.featureOffsets ?? identityOffsets);
    const polygonOffsets = Uint32Array.from(scenario.layout?.polygonOffsets ?? identityOffsets);
    const positions = output('moved', 'float32x2', vertexCount * edgeSubdivisionCount);
    const movedRingOffsets = output('moved-ring-offsets', 'uint32', offsets.length + 1);
    const displacement = output('displacement', 'float32x2', width * height);
    const sourceRows = output('source-rows', 'uint32', featureCount);
    const error = output('error', 'float32', 1);
    const status = STATUS_FIELDS.map(name => output(name, 'uint32', 1));
    const weights = input('weights', 'float32', new Float32Array(fixture.weights));
    const ringOffsets = input('ring-offsets', 'uint32', new Uint32Array([0, ...offsets]));
    const contributor = new GPUFlowCartogram({
      grid,
      parameters: parameters.importToGraph(graph),
      positions: input('positions', 'float32x2', new Float32Array(sourcePositions)).view,
      featureOffsets: input('feature-offsets', 'uint32', featureOffsets).view,
      polygonOffsets: input('polygon-offsets', 'uint32', polygonOffsets).view,
      ringOffsets: ringOffsets.view,
      values: weights.view,
      maximumIterations,
      maximumCorrections: scenario.maximumCorrections,
      edgeSubdivisionCount,
      crossingCapacity,
      densityRaster: density
        ? {
            id: 'caller-density',
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: input('density', 'float32', new Float32Array(density.values)).view
            },
            validity: density.validity
              ? input('density-validity', 'uint32', new Uint32Array(density.validity)).view
              : undefined,
            scale: density.scale,
            offset: density.offset,
            noDataValue: density.noDataValue
          }
        : undefined,
      output: {
        positions: positions.view,
        ringOffsets: movedRingOffsets.view,
        displacement: displacement.view,
        sourceFeatureRows: sourceRows.view,
        maxAreaError: error.view,
        status: {
          validity: status[0].view,
          iterationCount: status[1].view,
          converged: status[2].view,
          iterationLimitReached: status[3].view,
          candidateOverflow: status[4].view,
          approximation: status[5].view,
          unresolvedCount: status[6].view,
          crossingDetected: status[7].view
        }
      }
    });
    graph.add(contributor);
    compiled = graph.compile();
    const read = async () => {
      const coordinates = await readFloat32(positions.buffer, 2 * positions.view.length);
      const ringOffsets = await readUint32(movedRingOffsets.buffer, offsets.length + 1);
      const vertices = coordinates.filter(
        (_, index) => Math.floor(index / 2) % edgeSubdivisionCount === 0
      );
      const rings = ringOffsets
        .slice(0, -1)
        .map((first, ring) =>
          Array.from({length: ringOffsets[ring + 1] - first}, (_, row): [number, number] => [
            coordinates[2 * (first + row)],
            coordinates[2 * (first + row) + 1]
          ])
        );
      const gridDisplacement = await readFloat32(displacement.buffer, 2 * width * height);
      const sourceFeatureRows = await readUint32(sourceRows.buffer, featureCount);
      const [maxAreaError] = await readFloat32(error.buffer, 1);
      const flags = await Promise.all(
        status.map(async entry => (await readUint32(entry.buffer, 1))[0])
      );
      return {
        vertices,
        rings,
        ringOffsets,
        displacement: gridDisplacement,
        sourceFeatureRows,
        maxAreaError,
        flags
      };
    };
    submitGraph(device, compiled, undefined);
    const first = await read();
    let replay: typeof first | undefined;
    if (scenario.replayWeights || scenario.replayRingOffsets) {
      if (scenario.replayWeights) weights.buffer.write(new Float32Array(scenario.replayWeights));
      if (scenario.replayRingOffsets)
        ringOffsets.buffer.write(new Uint32Array(scenario.replayRingOffsets));
      submitGraph(device, compiled, undefined);
      replay = await read();
    }
    return {first, replay, sourcePositions, worldOrigin, worldStep, edgeSubdivisionCount};
  } finally {
    try {
      const error = await nativeDevice.popErrorScope();
      expect(error?.message, 'WebGPU graph validation').toBeUndefined();
    } finally {
      compiled?.destroy();
      parameters?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  }
}

function expectWithin(
  actual: readonly number[],
  expected: readonly number[],
  absoluteTolerance: number
) {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((value, index) => {
    expect(Number.isFinite(value), `element ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `element ${index}`).toBeLessThanOrEqual(
      absoluteTolerance
    );
  });
}

function expectReference(
  cartogram: Awaited<ReturnType<typeof runCartogram>>,
  reference: ReturnType<typeof computeFlowCartogramReference>,
  fixture: FlowFixture
) {
  const {first, worldOrigin, worldStep} = cartogram;
  const localVertices = first.vertices.map(
    (coordinate, index) => (coordinate - worldOrigin[index % 2]) / worldStep[index % 2]
  );
  const localDisplacement = first.displacement.map(
    (coordinate, index) => coordinate / worldStep[index % 2]
  );
  // Positions are compared in local units to cover non-unit and flipped world steps.
  expectWithin(localVertices, reference.rings.flat(2), 0.001);
  expectWithin(localDisplacement, reference.displacement, 0.001);
  expectWithin([first.maxAreaError], [reference.maxAreaError], 0.0005);
  const [validity, , ...outcomeFlags] = first.flags;
  expect([validity, ...outcomeFlags]).toEqual([
    1,
    reference.converged,
    reference.iterationLimitReached,
    0,
    1,
    0,
    reference.crossingDetected
  ]);
  expect(first.sourceFeatureRows).toEqual(fixture.rings.map((_, index) => index));
  const movedRings = first.rings.map(ring =>
    ring.map(([x, y]): [number, number] => [
      (x - worldOrigin[0]) / worldStep[0],
      (y - worldOrigin[1]) / worldStep[1]
    ])
  );
  expectWithin(movedRings.flat(2), reference.geometryRings.flat(2), 0.001);
  expect(hasProperCrossings(movedRings)).toBe(false);
  expect(hasCollapsedOrDoubledEdges(movedRings)).toBe(false);
}

function expectSharedSeam(fixture: FlowFixture, result: Awaited<ReturnType<typeof runCartogram>>) {
  const [leftRing, rightRing] = fixture.rings;
  const rightOffset = leftRing.length;
  const seam = leftRing
    .flatMap(([x, y], row) => {
      const opposite = rightRing.findIndex(point => point[0] === x && point[1] === y);
      return opposite < 0 ? [] : [{row, opposite, y}];
    })
    .sort((first, second) => first.y - second.y);
  expect(seam).toHaveLength(
    1 + Math.max(...seam.map(point => point.y)) - Math.min(...seam.map(point => point.y))
  );
  expect(seam.length).toBeGreaterThan(2);
  seam.forEach(({row, opposite}, index) => {
    if (index > 0) {
      expect((row - seam[index - 1].row + leftRing.length) % leftRing.length).toBe(1);
      expect((seam[index - 1].opposite - opposite + rightRing.length) % rightRing.length).toBe(1);
      const subdivisionCount = result.edgeSubdivisionCount;
      for (let step = 1; step < subdivisionCount; step++) {
        const previous = seam[index - 1].row;
        expect(result.first.rings[0][previous * subdivisionCount + step]).toEqual(
          result.first.rings[1][opposite * subdivisionCount + subdivisionCount - step]
        );
      }
    }
    const moved = result.first.vertices;
    expect(moved.slice(2 * row, 2 * row + 2)).toEqual(
      moved.slice(2 * (rightOffset + opposite), 2 * (rightOffset + opposite) + 2)
    );
  });
}

it('GPU polygon density expands the heavier region, preserves the seam and improves area error', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = WALL_CARTOGRAM_FIXTURE;
  const result = await runCartogram(device, {fixture});
  expectReference(result, computeFlowCartogramReference(fixture), fixture);
  expect(result.first.maxAreaError).toBeLessThan(0.05);
  expect(result.first.flags[2]).toBe(1);
  expect(result.first.vertices[16]).toBeGreaterThan(11.8);
  expectSharedSeam(fixture, result);
  expect(result.first.vertices[17]).toBe(0);

  // Check the actual float32 stopping point. The float64 oracle checks geometry and outcome,
  // while rounding in the midpoint error test can change which trial sizes are accepted.
  const trialCount = result.first.flags[1];
  expect(Number.isInteger(trialCount)).toBe(true);
  expect(trialCount).toBeGreaterThanOrEqual(8); // Unit-time flow, with a maximum step of 1/8.
  expect(trialCount).toBeLessThan(96);
  const atBudget = await runCartogram(device, {
    fixture,
    maximumIterations: trialCount,
    maximumCorrections: 0
  });
  expect(atBudget.first).toEqual(result.first);
  const belowBudget = await runCartogram(device, {
    fixture,
    maximumIterations: trialCount - 1,
    maximumCorrections: 0
  });
  expect(belowBudget.first.flags).toEqual([1, trialCount - 1, 0, 1, 0, 1, 0, 0]);
}, 30000);

it('GPU reports the area error of rounded world positions at a large grid origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = WALL_CARTOGRAM_FIXTURE;
  const origin = 2 ** 20;
  const {first} = await runCartogram(device, {
    fixture,
    grid: {
      width: fixture.width,
      height: fixture.height,
      affine: [1, 0, origin, 0, 1, 0],
      pixelInterpretation: 'area'
    }
  });
  const moved = first.rings.map(ring => ring.map(([x, y]): [number, number] => [x - origin, y]));
  expect(first.flags[0]).toBe(1);
  expectWithin([first.maxAreaError], [maxAreaError(moved, fixture)], 0.000001);
}, 30000);

it('GPU caller raster uses valid calibrated samples and both flux axes on a flipped world grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: FlowFixture = {
    ...PADDED_CARTOGRAM_FIXTURE,
    rings: PADDED_CARTOGRAM_FIXTURE.rings.map(ring =>
      ring.map(([x, y]) => [x === 8 ? x + (y - 4) ** 2 / 24 : x, y])
    )
  };
  const values = Array.from(
    {length: fixture.width * fixture.height},
    (_, cell) => 1 + (cell % fixture.width < 8 ? 2 : 0) + Math.floor(cell / fixture.width) / 8
  );
  const validity = Array(values.length).fill(1);
  values[2] = -999;
  values[15] = 99;
  validity[15] = 0;
  const calibrated = values.map((value, index) =>
    value === -999 || !validity[index] ? NaN : 2 * value + 1
  );
  const grid: GPURasterMetadata = {
    width: fixture.width,
    height: fixture.height,
    affine: [2, 0, 35, 0, -4, 70],
    pixelInterpretation: 'point'
  };
  const controls = {smoothing: 0.25, areaErrorTolerance: 0.03};
  const result = await runCartogram(device, {
    fixture,
    grid,
    controls,
    density: {values, validity, scale: 2, offset: 1, noDataValue: -999}
  });
  const reference = computeFlowCartogramReference(fixture, {
    ...controls,
    density: calibrated,
    cellSize: [2, 4]
  });
  expectReference(result, reference, fixture);
  expect(result.first.flags[1]).toBe(reference.iterationCount);
  expectSharedSeam(fixture, result);
  expect(
    result.first.displacement.some(
      (coordinate, index) => index % 2 === 1 && Math.abs(coordinate) > 0.05
    )
  ).toBe(true);
}, 30000);

it('GPU reports a partial flow before exhaustion and resets to identity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = PADDED_CARTOGRAM_FIXTURE;
  const result = await runCartogram(device, {fixture, maximumIterations: 6, replayWeights: [1, 1]});
  expectReference(result, computeFlowCartogramReference(fixture, {maximumIterations: 6}), fixture);
  expect(result.first.flags[1]).toBe(6);
  expect(result.first.flags[3]).toBe(1);
  expect(result.first.maxAreaError).toBeLessThan(1);
  expect(result.replay?.vertices).toEqual(result.sourcePositions);
  expect(result.replay?.displacement).toEqual(Array(2 * fixture.width * fixture.height).fill(0));
  expect(result.replay?.flags).toEqual([1, 0, 1, 0, 0, 1, 0, 0]);
  expect(result.replay?.maxAreaError).toBe(0);
});

it('GPU publishes NaN geometry for lost raster crossings and for replayed malformed offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = PADDED_CARTOGRAM_FIXTURE;
  const overflow = await runCartogram(device, {fixture, maximumIterations: 0, crossingCapacity: 2});
  expect(overflow.first.flags).toEqual([0, 0, 0, 0, 1, 0, 0, 0]);
  expect(overflow.first.vertices.every(Number.isNaN)).toBe(true);
  expect(overflow.first.displacement.every(Number.isNaN)).toBe(true);
  expect(overflow.first.maxAreaError).toBeNaN();
  const replay = await runCartogram(device, {
    fixture,
    maximumIterations: 0,
    replayRingOffsets: [0, 24, 99]
  });
  expect(replay.first.flags).toEqual([1, 0, 0, 1, 0, 1, 0, 0]);
  expect(replay.replay?.flags).toEqual([0, 0, 0, 0, 0, 0, 0, 0]);
  expect(replay.replay?.vertices.every(Number.isNaN)).toBe(true);
  expect(replay.replay?.maxAreaError).toBeNaN();
});

it('GPU rerasterizes completed polygon flows until the area tolerance or correction limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: FlowFixture = {
    width: 2,
    height: 2,
    rings: [rectangle(0, 0, 1, 2), rectangle(1, 0, 2, 2)],
    weights: [3, 1]
  };
  const single = await runCartogram(device, {
    fixture,
    controls: {smoothing: 1, areaErrorTolerance: 0.05},
    maximumCorrections: 0
  });
  const loose = await runCartogram(device, {
    fixture,
    controls: {smoothing: 1, areaErrorTolerance: 0.5}
  });
  const tight = await runCartogram(device, {
    fixture,
    controls: {smoothing: 1, areaErrorTolerance: 0.05}
  });
  expect(single.first.maxAreaError).toBeGreaterThan(1 / 3);
  expect(single.first.maxAreaError).toBeLessThan(0.6);
  expect(single.first.flags.slice(2, 4)).toEqual([0, 1]);
  expect(loose.first.flags.slice(2, 4)).toEqual([1, 0]);
  expect(loose.first.flags[1]).toBeGreaterThan(single.first.flags[1]);
  expect(loose.first.maxAreaError).toBeLessThanOrEqual(0.5);
  expect(tight.first.flags.slice(2, 4)).toEqual([1, 0]);
  expect(tight.first.flags[1]).toBeGreaterThan(loose.first.flags[1]);
  expect(tight.first.maxAreaError).toBeLessThanOrEqual(0.05);
  expect(tight.first.displacement[0]).toBeGreaterThan(single.first.displacement[0] + 0.05);
}, 30000);

it('GPU preserves tiny components with distant origins in either multipolygon order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 1024;
  const height = 4;
  const thickness = 2 ** -18;
  const far = rectangle(768, 1, 769, 1 + thickness);
  const narrow = rectangle(1, 1, 1 + thickness, 2);
  const comparison = rectangle(10, 1, 10 + 2 * thickness, 2);
  for (const components of [
    [far, narrow],
    [narrow, far]
  ]) {
    const fixture = {width, height, rings: [...components, comparison], weights: [1, 1]};
    const result = await runCartogram(device, {
      fixture,
      layout: {featureOffsets: [0, 2, 3], polygonOffsets: [0, 1, 2, 3]},
      controls: {areaErrorTolerance: 0},
      maximumIterations: 0,
      density: {values: Array(width * height).fill(1)}
    });
    expect(result.first.vertices).toEqual(result.sourcePositions);
    expect(result.first.maxAreaError).toBe(0);
    expect(result.first.flags).toEqual([1, 0, 1, 0, 0, 1, 0, 0]);
  }
});

it('GPU flags distinct subcell targets that the selected raster cannot resolve', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: FlowFixture = {
    width: 4,
    height: 4,
    rings: [rectangle(1, 1, 1.25, 1.25), rectangle(1.25, 1, 1.5, 1.25)],
    weights: [3, 1]
  };
  const result = await runCartogram(device, {fixture, maximumCorrections: 0});
  expect(result.first.vertices).toEqual(result.sourcePositions);
  // The original areas are 1/16 each, against targets 3/32 and 1/32.
  expectWithin([result.first.maxAreaError], [1], 1e-6);
  expect(result.first.flags).toEqual([1, 0, 0, 0, 0, 1, 2, 0]);
});

it('GPU mixes fractional coverage for distinct cells even when neither feature covers a center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {
    width: 4,
    height: 4,
    rings: [rectangle(1, 1, 1.25, 1.25), rectangle(2, 1, 2.25, 1.25)],
    weights: [3, 1]
  };
  const result = await runCartogram(device, {fixture, maximumCorrections: 0});
  expect(result.first.flags[0]).toBe(1);
  expect(result.first.flags[1]).toBeGreaterThan(0);
  expect(result.first.flags[6]).toBe(0);
  // Each feature occupies 1/16 of its respective cell. The uncovered part is background 1.
  const density = Array(16).fill(1);
  density[5] += 1 / 32;
  density[6] -= 1 / 32;
  const reference = computeFlowCartogramReference(fixture, {density});
  expectWithin(result.first.displacement, reference.displacement, 0.001);
});

it('GPU leaves exactly matching unequal area shares at zero error with an extreme no-data marker', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 16;
  const height = 4;
  const fixture = {
    width,
    height,
    rings: [rectangle(1, 1, 8, 2), rectangle(9, 1, 15, 2)],
    weights: [7, 6]
  };
  const noDataValue = -3.4028234663852886e38;
  const values = Array(width * height).fill(noDataValue);
  values[width + 1] = 2;
  const result = await runCartogram(device, {
    fixture,
    controls: {areaErrorTolerance: 0},
    maximumIterations: 0,
    density: {values, noDataValue}
  });
  expect(result.first.vertices).toEqual(result.sourcePositions);
  expect(result.first.maxAreaError).toBe(0);
  expect(result.first.flags).toEqual([1, 0, 1, 0, 0, 1, 0, 0]);
});

it('GPU transports samples several cells away from a concentrated raster peak within budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 32;
  const height = 32;
  const fixture = {width, height, rings: [rectangle(12, 12, 19, 19)], weights: [1]};
  const values = Array(width * height).fill(0);
  values[15 * width + 15] = 1;
  const {first} = await runCartogram(device, {fixture, density: {values}, maximumIterations: 512});
  expect(first.flags[0]).toBe(1);
  expect(first.flags[3]).toBe(0);
  expect(first.flags[1]).toBeGreaterThan(8);
  // Mass expands outward from the central cell. A time step stalled near zero cannot
  // carry the immediate left, right, top and bottom neighbors several cells outward.
  expect(first.displacement[2 * (15 * width + 14)]).toBeLessThan(-3);
  expect(first.displacement[2 * (15 * width + 16)]).toBeGreaterThan(3);
  expect(first.displacement[2 * (14 * width + 15) + 1]).toBeLessThan(-3);
  expect(first.displacement[2 * (16 * width + 15) + 1]).toBeGreaterThan(3);
  const reference = computeFlowCartogramReference(fixture, {
    density: values,
    maximumIterations: 512
  });
  for (const [column, row] of [
    [14, 15],
    [16, 15],
    [15, 14],
    [15, 16]
  ]) {
    const center: [number, number] = [column + 0.5, row + 0.5];
    const endpoint = reference.integrateAtTimeOne(center);
    const offset = 2 * (row * width + column);
    expectWithin(
      first.displacement.slice(offset, offset + 2),
      [endpoint[0] - center[0], endpoint[1] - center[1]],
      0.08
    );
  }
}, 30000);

it('GPU subdivides disjoint polygon chords and refuses to certify detected crossings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = {
    fixture: CROSSING_CARTOGRAM_FIXTURE,
    density: {values: concentratedCartogramDensity()},
    controls: {areaErrorTolerance: 0.5}
  };
  const coarse = (await runCartogram(device, {...scenario, edgeSubdivisionCount: 1})).first;
  expect(coarse.maxAreaError).toBeLessThan(0.5);
  expect(hasProperCrossings(coarse.rings)).toBe(true);
  expect(coarse.flags).toMatchObject({0: 1, 2: 0, 3: 0, 7: 1});

  const subdivided = (await runCartogram(device, scenario)).first;
  expect(subdivided.ringOffsets).toEqual([0, 16, 32]);
  expect(hasProperCrossings(subdivided.rings)).toBe(false);
  expect(subdivided.maxAreaError).toBeLessThan(0.5);
  expect(subdivided.flags).toMatchObject({0: 1, 2: 1, 3: 0, 7: 0});
}, 30000);

it('GPU measures a cancellation-prone triangle against its analytic area', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const delta = 1 / 256;
  const analyticArea = 1.5 * delta ** 2;
  const comparison = rectangle(70, 70, 70 + 3 * delta, 70 + delta / 2);
  expect(ringArea(comparison)).toBe(analyticArea);
  for (const shift of [0, 1]) {
    const triangle: FlowFixture['rings'][number] = [
      [shift, shift],
      [shift + 64 + delta, shift + 64 + 2 * delta],
      [shift + 64 - 2 * delta, shift + 64 - delta]
    ];
    const {first} = await runCartogram(device, {
      fixture: {width: 128, height: 128, rings: [triangle, comparison], weights: [1, 1]},
      density: {values: Array(128 * 128).fill(1)},
      controls: {areaErrorTolerance: 0},
      maximumIterations: 0
    });
    expect(first.maxAreaError).toBe(0);
    expect(first.flags).toEqual([1, 0, 1, 0, 0, 1, 0, 0]);
    expect(ringArea(first.rings[0])).toBe(analyticArea);
  }
}, 30000);

it('GPU preserves a one-ULP weight mismatch before normalizing the shares', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nextWeight = Math.fround(14 + 2 ** -20);
  const expectedError = (nextWeight - 14) / 21;
  const {first} = await runCartogram(device, {
    fixture: {
      width: 8,
      height: 8,
      rings: [rectangle(1, 1, 2, 2), rectangle(4, 1, 6, 2)],
      weights: [7, nextWeight]
    },
    controls: {areaErrorTolerance: 0},
    density: {values: Array(64).fill(1)},
    maximumIterations: 0
  });
  expectWithin([first.maxAreaError], [expectedError], 2e-14);
  expect(first.flags).toEqual([1, 0, 0, 0, 0, 1, 0, 0]);
});

it('GPU counts a rejected trial as work even though it commits no timestep', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {width: 8, height: 8, rings: [rectangle(2, 2, 5, 5)], weights: [1]};
  const {first, sourcePositions} = await runCartogram(device, {
    fixture,
    density: {values: concentratedCartogramDensity()},
    maximumIterations: 1
  });
  expect(first.vertices).toEqual(sourcePositions);
  expect(first.displacement.every(coordinate => coordinate === 0)).toBe(true);
  expect(first.flags).toEqual([1, 1, 0, 1, 0, 1, 0, 0]);
});

it('GPU accepts an affine at the inclusive minimum cell size', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {width: 4, height: 4, rings: [rectangle(0, 0, 2, 2)], weights: [1]};
  const {first} = await runCartogram(device, {
    fixture,
    grid: {width: 4, height: 4, affine: [1e-12, 0, 0, 0, -1e-12, 0], pixelInterpretation: 'area'},
    density: {values: Array(16).fill(1)},
    maximumIterations: 0
  });
  expect(first.flags[0]).toBe(1);
});
