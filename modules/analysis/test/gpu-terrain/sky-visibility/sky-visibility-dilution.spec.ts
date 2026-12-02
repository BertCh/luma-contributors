// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSkyVisibilityDilution,
  type GPUSkyVisibilityDilutionOutput
} from '../../../src/gpu-terrain/sky-visibility/gpu-sky-visibility-dilution';
import {GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS} from '../../../src/gpu-terrain/sky-visibility/sky-visibility-dilution-kernels';
import {getGPUSkyVisibilityDilutionParameterValues} from '../../../src/gpu-terrain/sky-visibility/sky-visibility-dilution-parameters';
import {
  encodeGPUTerrainHorizonUnorm16,
  getGPUTerrainHorizonParameterValues,
  GPUTerrainHorizon
} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-horizon';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ANALYTIC_DILUTION,
  ANALYTIC_DIRECTIONS,
  bracketFloat32,
  getHighElevationFrames,
  getPropagatedDirectionFixture,
  HIGH_ELEVATION_DIRECTIONS
} from './sky-visibility-dilution-fixtures';
import {referenceSkyVisibility, type SatelliteDirection} from './sky-visibility-dilution-oracle';

const REASON_FLAGS = {
  available: 0,
  insufficient: GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS.INSUFFICIENT_SATELLITES,
  singular: GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS.SINGULAR_GEOMETRY,
  incomplete: GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS.INPUT_INCOMPLETE
} as const;

function createOutput(device: Device, graph: GPUCommandGraph, cellCount: number) {
  const count = createOutputBuffer(device, cellCount);
  // One leading word makes the float32x4 view verify scalar-component offset arithmetic.
  const dilution = createOutputBuffer(device, 1 + 4 * cellCount + 1);
  const validity = createOutputBuffer(device, cellCount);
  const flags = createOutputBuffer(device, cellCount);
  const approximation = createOutputBuffer(device, 1);
  dilution.write(new Float32Array(1 + 4 * cellCount + 1).fill(123));
  const dilutionHandle = graph.importBuffer(
    {id: 'dilution', byteLength: dilution.byteLength, usage: dilution.usage},
    dilution
  );
  const output: GPUSkyVisibilityDilutionOutput = {
    visibleSatelliteCount: importGraphBuffer(graph, 'count', count, 'uint32'),
    dilution: graph.createDataView(dilutionHandle, {
      format: 'float32x4',
      byteOffset: 4,
      length: cellCount
    }),
    validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
    cellFlags: importGraphBuffer(graph, 'flags', flags, 'uint32'),
    status: {approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')}
  };
  return {
    output,
    async check(expected: readonly ReturnType<typeof referenceSkyVisibility>[]) {
      const [actualCounts, actualDilution, actualValidity, actualFlags, actualApproximation] =
        await Promise.all([
          readUint32(count),
          readFloat32(dilution),
          readUint32(validity),
          readUint32(flags),
          readUint32(approximation)
        ]);
      expect(actualApproximation).toEqual([1]);
      expect(actualDilution[0]).toBe(123);
      expect(actualDilution.at(-1)).toBe(123);
      for (const [cell, reference] of expected.entries()) {
        const result = actualDilution.slice(1 + 4 * cell, 1 + 4 * (cell + 1));
        expect(actualCounts[cell], `cell ${cell} visible count`).toBe(reference.visibleCount);
        expect(actualFlags[cell], `cell ${cell} flags`).toBe(REASON_FLAGS[reference.reason]);
        expect(actualValidity[cell], `cell ${cell} validity`).toBe(
          Number(reference.dilution !== null)
        );
        const expectedDilution = reference.dilution;
        if (expectedDilution) {
          result.forEach((value, channel) => {
            const label = `cell ${cell}, channel ${channel}`;
            expect(Number.isFinite(value), label).toBe(true);
            // Float32 WGSL cofactors/trigonometry versus float64 QR.
            expect(Math.abs(value - expectedDilution[channel]), label).toBeLessThan(
              2e-5 + 2e-5 * Math.abs(expectedDilution[channel])
            );
          });
        } else {
          expect(result.every(Number.isNaN), `cell ${cell} unavailable values`).toBe(true);
        }
      }
      return actualDilution.slice(1, -1);
    },
    destroy() {
      for (const buffer of [count, dilution, validity, flags, approximation]) buffer.destroy();
    }
  };
}

function packDirections(directions: readonly SatelliteDirection[]): Float32Array {
  return Float32Array.from(directions.flat());
}

function useUploadedPrecision(directions: readonly SatelliteDirection[]): SatelliteDirection[] {
  return directions.map(([azimuth, elevation]) => [Math.fround(azimuth), Math.fround(elevation)]);
}

function encodeHorizon(horizon: Float32Array): Uint32Array {
  const packed = new Uint32Array(Math.ceil(horizon.length / 2));
  for (const [index, angle] of horizon.entries()) {
    packed[index >> 1] |= encodeGPUTerrainHorizonUnorm16(angle) << ((index & 1) * 16);
  }
  return packed;
}

function decodeHorizon(packed: Uint32Array, length: number): Float64Array {
  return Float64Array.from({length}, (_, index) => {
    const code = (packed[index >> 1] >>> (index % 2 === 0 ? 0 : 16)) & 65535;
    return code ? (code - 32768) * (180 / 65534) : NaN;
  });
}

async function checkDirectFrames(
  directionCount: number,
  storedHorizon: Float32Array | Uint32Array,
  frames: readonly (readonly SatelliteDirection[])[]
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const packed = storedHorizon instanceof Uint32Array;
  const horizon = createInputBuffer(device, storedHorizon);
  const directions = createInputBuffer(device, packDirections(frames[0]));
  const mask = createInputBuffer(device, new Float32Array([0]));
  const results = createOutput(device, graph, 1);
  graph.add(
    new GPUSkyVisibilityDilution({
      grid: makeGPURasterMetadata({width: 1, height: 1}),
      terrain: {
        kind: 'horizon',
        directionCount,
        horizonFormat: packed ? 'unorm16' : 'float32',
        horizon: importGraphBuffer(graph, 'horizon', horizon, packed ? 'uint32' : 'float32')
      },
      satelliteDirections: importGraphBuffer(graph, 'directions', directions, 'float32x2'),
      parameters: importGraphBuffer(graph, 'mask', mask, 'float32'),
      output: results.output
    })
  );
  const compiled = graph.compile();
  const referenceHorizon = packed ? decodeHorizon(storedHorizon, directionCount) : storedHorizon;
  const checked = [];
  try {
    for (const frame of frames) {
      directions.write(packDirections(frame));
      const reference = referenceSkyVisibility(useUploadedPrecision(frame), 0, referenceHorizon);
      submitGraph(device, compiled, undefined);
      checked.push({reference, dilution: await results.check([reference])});
    }
    return checked;
  } finally {
    compiled.destroy();
    results.destroy();
    for (const input of [horizon, directions, mask]) input.destroy();
  }
}

it('distinguishes the adjacent uploaded floats at a seven-sector cutoff and exact ties', async () => {
  const [below, above] = bracketFloat32(180 / 7);
  expect(below).toBe(25.714284896850586);
  const frames = [below, above].map(
    azimuth => [[azimuth, 30], ...ANALYTIC_DIRECTIONS.slice(1)] satisfies SatelliteDirection[]
  );
  const checked = await checkDirectFrames(7, new Float32Array([0, 60, 0, 0, 0, 0, 0]), frames);
  expect(checked.map(({reference}) => reference.visibleCount)).toEqual([4, 3]);
  expect(checked.map(({reference}) => reference.reason)).toEqual(['available', 'insufficient']);

  const [beforeTie, tie] = bracketFloat32(45);
  const afterTie = 45 + 2 ** -18;
  const ties = await checkDirectFrames(
    4,
    new Float32Array([0, 60, 0, 0]),
    [beforeTie, tie, afterTie].map(azimuth => [[azimuth, 30]])
  );
  expect(ties.map(({reference}) => reference.visibleCount)).toEqual([1, 0, 0]);
});

it('compares elevation with raw packed code 32769 and preserves an exact endpoint tie', async () => {
  const [below, above] = bracketFloat32(180 / 65534);
  const priorDecodedAngle = 0.00274658203125;
  const rawCodes = new Uint32Array([0x80008001, 0xffff8000]);
  const checked = await checkDirectFrames(
    4,
    rawCodes,
    [priorDecodedAngle, below, above].map(elevation => [
      [0, elevation],
      [270, 90]
    ])
  );
  expect(checked.map(({reference}) => reference.visibleCount)).toEqual([1, 1, 2]);
});

it('preserves accepted high-elevation DOP in both orders at the 128-row limit', async () => {
  const baseline = referenceSkyVisibility(HIGH_ELEVATION_DIRECTIONS, 0);
  expect(baseline.reason).toBe('available');
  const checked = await checkDirectFrames(4, new Float32Array(4), getHighElevationFrames());
  for (const {reference, dilution} of checked) {
    expect(reference.visibleCount).toBe(128);
    expect(reference.reason).toBe('available');
    for (const [channel, value] of dilution.entries()) {
      expect(value * Math.sqrt(32)).toBeCloseTo(baseline.dilution![channel], 3);
    }
  }
});

it.each([
  'float32',
  'unorm16'
] as const)('matches float64 QR across a circular five-sector %s horizon and replayed frames', async horizonFormat => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const cellCount = 6;
  const directionCount = 5;
  const directions: SatelliteDirection[] = [
    [358, 30],
    [120, 30],
    [240, 30],
    [45, 90],
    getPropagatedDirectionFixture()
  ];
  // 358° rounds through the seam into sector 0; 45° and 139° land in sectors 1 and 2.
  const angles = new Float32Array([
    0,
    0,
    0,
    0,
    0,
    45,
    0,
    0,
    0,
    0,
    45,
    0,
    45,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    NaN,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    45
  ]);
  const horizonValidity = new Uint32Array([1, 1, 1, 0, 1, 1]);
  const horizonValues = horizonFormat === 'float32' ? angles : encodeHorizon(angles);
  const referenceAngles =
    horizonValues instanceof Uint32Array
      ? decodeHorizon(horizonValues, angles.length)
      : horizonValues;
  const horizonBuffer = createInputBuffer(device, horizonValues);
  const horizonValidityBuffer = createInputBuffer(device, horizonValidity);
  const satelliteBuffer = createInputBuffer(device, packDirections(directions));
  const mask = new GPUParameterBuffer(device, {id: 'mask', format: 'float32', length: 1});
  const results = createOutput(device, graph, cellCount);
  const contributor = new GPUSkyVisibilityDilution({
    grid: makeGPURasterMetadata({width: 3, height: 2}),
    terrain: {
      kind: 'horizon',
      directionCount,
      horizonFormat,
      horizon: importGraphBuffer(
        graph,
        'horizon',
        horizonBuffer,
        horizonFormat === 'float32' ? 'float32' : 'uint32'
      ),
      validity: importGraphBuffer(graph, 'horizon-validity', horizonValidityBuffer, 'uint32')
    },
    satelliteDirections: importGraphBuffer(graph, 'satellites', satelliteBuffer, 'float32x2'),
    parameters: mask.importToGraph(graph),
    output: results.output
  });
  graph.add(contributor);
  const compiled = graph.compile();
  const ring: SatelliteDirection[] = [
    [0, 30],
    [90, 30],
    [180, 30],
    [270, 30],
    [30, -10]
  ];
  try {
    const runFrame = async (frame: readonly SatelliteDirection[], elevationMaskDegrees: number) => {
      satelliteBuffer.write(packDirections(frame));
      // A raw malformed mask deliberately exercises shader-side no-data handling.
      mask.write(
        Number.isFinite(elevationMaskDegrees)
          ? getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees})
          : new Float32Array([elevationMaskDegrees])
      );
      submitGraph(device, compiled, undefined);
      const uploaded = useUploadedPrecision(frame);
      const expected = Array.from({length: cellCount}, (_, cell) =>
        referenceSkyVisibility(
          uploaded,
          elevationMaskDegrees,
          referenceAngles.subarray(cell * directionCount, (cell + 1) * directionCount),
          horizonValidity[cell] !== 0
        )
      );
      await results.check(expected);
      return expected;
    };

    const sky = await runFrame(directions, 30);
    expect(sky.map(cell => cell.visibleCount)).toEqual([5, 4, 2, 0, 0, 5]);
    expect(sky.map(cell => cell.reason)).toEqual([
      'available',
      'available',
      'insufficient',
      'incomplete',
      'incomplete',
      'available'
    ]);
    const ties = await runFrame(
      [
        [36, 30],
        [324, 30],
        [360, 30],
        [30, -10],
        [30, -10]
      ],
      0
    );
    expect(ties[1].visibleCount).toBe(1);
    expect((await runFrame(ring, 0))[0].reason).toBe('singular');
    expect((await runFrame([...ring.slice(0, 3), [270, 30.01], ring[4]], 0))[0].reason).toBe(
      'singular'
    );
    expect(
      (
        await runFrame(
          Array.from({length: 5}, () => [123, 42] as const),
          0
        )
      )[0].reason
    ).toBe('singular');
    expect((await runFrame(directions, 31))[0].visibleCount).toBe(2);
    expect((await runFrame([...directions.slice(0, 4), [NaN, 40]], 0))[0].reason).toBe(
      'incomplete'
    );
    expect((await runFrame(directions, NaN))[0].reason).toBe('incomplete');
    expect((await runFrame(directions, 30))[0]).toEqual(sky[0]);
  } finally {
    compiled.destroy();
    mask.destroy();
    results.destroy();
    for (const buffer of [horizonBuffer, horizonValidityBuffer, satelliteBuffer]) buffer.destroy();
  }
});

it('emits exact zero counts and unavailable dilution when the satellite table is empty', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const horizon = createInputBuffer(device, new Float32Array(4));
  const mask = new GPUParameterBuffer(device, {
    id: 'mask',
    format: 'float32',
    length: 1,
    values: new Float32Array([0])
  });
  const results = createOutput(device, graph, 1);
  graph.add(
    new GPUSkyVisibilityDilution({
      grid: makeGPURasterMetadata({width: 1, height: 1}),
      terrain: {
        kind: 'horizon',
        directionCount: 4,
        horizon: importGraphBuffer(graph, 'horizon', horizon, 'float32')
      },
      satelliteDirections: createTransientView(graph, 'empty-satellites', 'float32x2', 0),
      parameters: mask.importToGraph(graph),
      output: results.output
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    await results.check([referenceSkyVisibility([], 0)]);
  } finally {
    compiled.destroy();
    horizon.destroy();
    mask.destroy();
    results.destroy();
  }
});

function referenceCardinalHorizon(
  elevations: Float32Array,
  validity: Uint32Array,
  pixel: number,
  rowDirection: 'north' | 'south',
  eastColumnStep = 1,
  groundCellSize: readonly [number, number] = [1, 1]
): number[] {
  const width = 3;
  const height = 3;
  const column = pixel % width;
  const row = Math.floor(pixel / width);
  const north = rowDirection === 'north' ? 1 : -1;
  return [
    [0, north],
    [eastColumnStep, 0],
    [0, -north],
    [-eastColumnStep, 0]
  ].map(([columnOffset, rowOffset]) => {
    const sampleColumn = column + columnOffset;
    const sampleRow = row + rowOffset;
    const sample = sampleRow * width + sampleColumn;
    if (sampleColumn < 0 || sampleColumn >= width || sampleRow < 0 || sampleRow >= height) return 0;
    // Cardinal rays land on a pixel center, where that cell carries the entire weight.
    if (!validity[sample]) return 0;
    const distance = groundCellSize[columnOffset === 0 ? 1 : 0];
    return (Math.atan2(elevations[sample] - elevations[pixel], distance) * 180) / Math.PI;
  });
}

it.each([
  ['south', false],
  ['north', false],
  ['south', true]
] as const)('uses the DEM producer on flat ground and a ridge with rows-%s (geographic=%s)', async (rowDirection, geographic) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = {
    ...makeGPURasterMetadata({
      width: 3,
      height: 3,
      rowDirection,
      cellSize: geographic ? 0.01 : 1,
      origin: geographic ? [0, 0.015] : [0, 0]
    }),
    ...(geographic ? {coordinateReferenceSystem: {authority: 'EPSG:4326'}} : {})
  };
  // WGS84 equatorial radii of curvature along the parallel and meridian, respectively.
  const groundCellSize = geographic
    ? ([(6_378_137 * Math.PI) / 18_000, (6_335_439.327 * Math.PI) / 18_000] as const)
    : ([1, 1] as const);
  const cellCount = grid.width * grid.height;
  const directions = ANALYTIC_DIRECTIONS;
  const inputs: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    inputs.push(buffer);
    return buffer;
  };
  const elevations = new Float32Array(cellCount);
  const elevationValidity = new Uint32Array(cellCount).fill(1);
  const elevationsBuffer = input(elevations);
  const elevationValidityBuffer = input(elevationValidity);
  const horizon = createOutputBuffer(device, 4 * cellCount);
  const results = createOutput(device, graph, cellCount);
  graph.add(
    new GPUSkyVisibilityDilution({
      grid,
      terrain: {
        kind: 'dem',
        directionCount: 4,
        horizon: importGraphBuffer(graph, 'terrain-horizon', horizon, 'float32'),
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'elevation', elevationsBuffer, 'float32')
          },
          validity: importGraphBuffer(
            graph,
            'elevation-validity',
            elevationValidityBuffer,
            'uint32'
          )
        },
        parameters: importGraphBuffer(
          graph,
          'horizon-settings',
          input(getGPUTerrainHorizonParameterValues({}, grid)),
          'float32'
        ),
        maximumRadius: 1
      },
      satelliteDirections: importGraphBuffer(
        graph,
        'directions',
        input(packDirections(directions)),
        'float32x2'
      ),
      parameters: importGraphBuffer(
        graph,
        'mask',
        input(getGPUSkyVisibilityDilutionParameterValues({elevationMaskDegrees: 30})),
        'float32'
      ),
      output: results.output
    })
  );
  const compiled = graph.compile();
  try {
    const open = referenceSkyVisibility(directions, 30);
    submitGraph(device, compiled, undefined);
    const flat = await results.check(Array.from({length: cellCount}, () => open));
    const flatHorizon = await readFloat32(horizon);
    expect(flatHorizon.every(angle => angle === 0)).toBe(true);
    for (const [channel, expected] of ANALYTIC_DILUTION.entries()) {
      expect(flat[channel]).toBeCloseTo(expected, 5);
    }

    const referenceForTerrain = () =>
      Array.from({length: cellCount}, (_, pixel) =>
        referenceSkyVisibility(
          directions,
          30,
          referenceCardinalHorizon(
            elevations,
            elevationValidity,
            pixel,
            rowDirection,
            1,
            groundCellSize
          ),
          elevationValidity[pixel] !== 0
        )
      );
    // Place the rise due north of the center in both affine orientations.
    const ridgeHeight = geographic ? 10 : 3;
    const ridgeCell = rowDirection === 'north' ? 7 : 1;
    elevations[ridgeCell] = ridgeHeight;
    elevationsBuffer.write(elevations);
    submitGraph(device, compiled, undefined);
    const expected = referenceForTerrain();
    await results.check(expected);
    expect(expected[4].visibleCount).toBe(geographic ? 4 : 3);
    expect(expected[4].reason).toBe(geographic ? 'available' : 'insufficient');
    const northHorizon = (await readFloat32(horizon))[4 * 4];
    expect(northHorizon).toBeCloseTo(
      (Math.atan2(ridgeHeight, groundCellSize[1]) * 180) / Math.PI,
      4
    );

    // A zero-weight corner beside the ridge must leave the ridge's obstruction intact.
    const noDataCorner = rowDirection === 'north' ? 8 : 2;
    elevationValidity[noDataCorner] = 0;
    elevationValidityBuffer.write(elevationValidity);
    submitGraph(device, compiled, undefined);
    const withNoData = referenceForTerrain();
    await results.check(withNoData);
    expect((await readFloat32(horizon))[4 * 4]).toBe(northHorizon);
    expect(withNoData[4]).toEqual(expected[4]);
    expect(withNoData[noDataCorner].reason).toBe('incomplete');

    // The sole positive-weight sample is different: masking the ridge must discard its angle.
    elevationValidity[noDataCorner] = 1;
    elevationValidity[ridgeCell] = 0;
    elevationValidityBuffer.write(elevationValidity);
    submitGraph(device, compiled, undefined);
    const missingRidge = referenceForTerrain();
    await results.check(missingRidge);
    expect((await readFloat32(horizon))[4 * 4]).toBe(0);
    expect(missingRidge[4]).toEqual(open);
    expect(missingRidge[ridgeCell].reason).toBe('incomplete');
  } finally {
    compiled.destroy();
    results.destroy();
    horizon.destroy();
    for (const buffer of inputs) buffer.destroy();
  }
});

it.each([
  'east',
  'west'
] as const)('checks the precomputed terrain horizon frame with an asymmetric ridge and %s-increasing columns', async columnDirection => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const eastColumnStep = columnDirection === 'east' ? 1 : -1;
  const grid = makeGPURasterMetadata({width: 3, height: 3, cellSize: [eastColumnStep, 1]});
  const cellCount = 9;
  const directionCount = 4;
  const elevations = new Float32Array(cellCount);
  elevations[5] = 3;
  const referenceValidity = new Uint32Array(cellCount).fill(1);
  const directions: SatelliteDirection[] = [
    [90, 30],
    [210, 30],
    [330, 30],
    [0, 90]
  ];
  const inputs: Buffer[] = [];
  const input = (values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    inputs.push(buffer);
    return buffer;
  };
  const produced = createOutputBuffer(device, cellCount * directionCount);
  const producedHorizon = importGraphBuffer(graph, 'produced-horizon', produced, 'float32');
  const results = createOutput(device, graph, cellCount);
  graph.add(
    new GPUTerrainHorizon({
      grid,
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'elevation', input(elevations), 'float32')
        }
      },
      parameters: importGraphBuffer(
        graph,
        'horizon-settings',
        input(getGPUTerrainHorizonParameterValues({}, grid)),
        'float32'
      ),
      directionCount,
      maximumRadius: 1,
      output: {horizon: producedHorizon}
    })
  );

  const common = {
    grid,
    satelliteDirections: importGraphBuffer(
      graph,
      'directions',
      input(packDirections(directions)),
      'float32x2'
    ),
    parameters: importGraphBuffer(graph, 'mask', input(new Float32Array([0])), 'float32'),
    output: results.output
  };
  const producerTerrain = {kind: 'horizon' as const, directionCount, horizon: producedHorizon};
  const compassHorizon = Array.from({length: cellCount}, (_, cell) =>
    referenceCardinalHorizon(elevations, referenceValidity, cell, 'south', eastColumnStep)
  );
  if (columnDirection === 'east') {
    graph.add(new GPUSkyVisibilityDilution({...common, terrain: producerTerrain}));
  } else {
    expect(() => new GPUSkyVisibilityDilution({...common, terrain: producerTerrain})).toThrow(
      'sky-visibility-dilution terrain.sectorFrame terrain-grid requires grid.affine'
    );
    graph.add(
      new GPUSkyVisibilityDilution({
        ...common,
        terrain: {
          ...producerTerrain,
          sectorFrame: 'compass',
          horizon: importGraphBuffer(
            graph,
            'compass-horizon',
            input(Float32Array.from(compassHorizon.flat())),
            'float32'
          )
        }
      })
    );
  }
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    // The existing producer uses increasing columns for sector 1 in both storage orientations.
    expect((await readFloat32(produced))[4 * directionCount + 1]).toBeGreaterThan(70);
    const reference = compassHorizon.map(angles => referenceSkyVisibility(directions, 0, angles));
    await results.check(reference);
    expect(reference[4].visibleCount).toBe(columnDirection === 'east' ? 3 : 4);
    expect(reference[4].reason).toBe(columnDirection === 'east' ? 'insufficient' : 'available');
  } finally {
    compiled.destroy();
    produced.destroy();
    results.destroy();
    for (const buffer of inputs) buffer.destroy();
  }
});
