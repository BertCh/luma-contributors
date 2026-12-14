// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterOccupancyFrontiers} from '../../../src/raster-analysis/connected-components/frontiers/index';
import {
  GPUVolumeOccupancyFusion,
  getGPUVolumeOccupancyFusionParameterValues,
  type GPUVolumeOccupancyFusionSettings
} from '../../../src/raster-analysis/voxelization/occupancy-fusion/index';
import {
  getGPUVolumeVoxelizationParameterValues,
  type GPUVolumeVoxelizationPlacement
} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createFrontierTestOutput, frontierGrid} from '../new-frontiers/occupancy-frontiers-oracle';
import {
  fuseOccupancyOnLattice,
  LATTICE_UNITS_PER_CELL,
  type Coordinates,
  type LatticeRay,
  type OccupancyFrame
} from './occupancy-fusion-oracle';

function createFixture(
  device: Device,
  dimensions: Coordinates,
  rays: readonly LatticeRay[],
  placement: GPUVolumeVoxelizationPlacement,
  options: {
    reset?: boolean;
    settings?: GPUVolumeOccupancyFusionSettings;
    includeRayFlags?: boolean;
    initialState?: Pick<OccupancyFrame, 'logOdds' | 'validity'>;
    expectedFrontiers?: readonly number[];
  } = {}
) {
  const {
    reset = false,
    settings: initialSettings = {},
    includeRayFlags = true,
    initialState,
    expectedFrontiers
  } = options;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const offset = 4;
  function allocate<Format extends GPUVectorFormat>(id: string, format: Format, length: number) {
    const rowByteLength = getGPUVectorFormatInfo(format).byteLength;
    // A guard word before each view checks scalar offsets even on tightly packed float32x3 rows.
    const byteLength = offset + Math.max(1, length) * rowByteLength;
    const buffer = device.createBuffer({
      id,
      data: new Uint32Array(byteLength / 4).fill(0xdeadbeef),
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffers.push(buffer);
    const handle = graph.importBuffer({id, byteLength, usage: buffer.usage}, buffer);
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset: offset})};
  }
  const origins = allocate('origins', 'float32x3', rays.length);
  const endpoints = allocate('endpoints', 'float32x3', rays.length);
  const hits = includeRayFlags ? allocate('hits', 'uint32', rays.length) : undefined;
  const mask = includeRayFlags ? allocate('mask', 'uint32', rays.length) : undefined;
  function writeRays(next: readonly LatticeRay[]) {
    expect(next).toHaveLength(rays.length);
    if (next.length === 0) return;
    const toScene = (coordinates: Coordinates) =>
      coordinates.map(
        (coordinate, axis) =>
          placement.origin[axis] + (coordinate * placement.voxelSize) / LATTICE_UNITS_PER_CELL
      );
    origins.buffer.write(new Float32Array(next.flatMap(ray => toScene(ray.start))), offset);
    endpoints.buffer.write(new Float32Array(next.flatMap(ray => toScene(ray.endpoint))), offset);
    hits?.buffer.write(
      Uint32Array.from(next, ray => (ray.hit === false ? 0 : 7)),
      offset
    );
    mask?.buffer.write(
      Uint32Array.from(next, ray => ray.mask ?? 5),
      offset
    );
  }
  writeRays(rays);
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const logOdds = allocate('log-odds', 'sint32', cellCount);
  const validity = allocate('validity', 'uint32', cellCount);
  const invalidCount = allocate('invalid-count', 'uint32', 1);
  const invalidParameters = allocate('invalid-parameters', 'uint32', 1);
  const complete = allocate('complete', 'uint32', 1);
  const frontierColumns = new Map<GraphDataView<'uint32'>, Buffer>();
  let frontierColumnIndex = 0;
  const frontierOutput =
    expectedFrontiers &&
    createFrontierTestOutput(
      length => {
        const {view, buffer} = allocate(`frontier-${frontierColumnIndex++}`, 'uint32', length);
        frontierColumns.set(view, buffer);
        return view;
      },
      cellCount,
      cellCount
    );
  logOdds.buffer.write(
    initialState
      ? new Int32Array(initialState.logOdds)
      : new Int32Array(cellCount).fill(reset ? 999 : 0),
    offset
  );
  validity.buffer.write(
    initialState ? new Uint32Array(initialState.validity) : new Uint32Array(cellCount),
    offset
  );
  const gridParameters = new GPUParameterBuffer(device, {
    id: 'grid-placement',
    format: 'float32',
    length: 4,
    values: getGPUVolumeVoxelizationParameterValues(placement)
  });
  const settings = new GPUParameterBuffer(device, {
    id: 'fusion-settings',
    format: 'uint32',
    length: 3,
    values: getGPUVolumeOccupancyFusionParameterValues(initialSettings)
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  async function readWords(buffer: Buffer, signed: boolean): Promise<number[]> {
    const bytes = await buffer.readAsync();
    const byteOffset = bytes.byteOffset + offset;
    const length = (bytes.byteLength - offset) / 4;
    const words = signed
      ? new Int32Array(bytes.buffer, byteOffset, length)
      : new Uint32Array(bytes.buffer, byteOffset, length);
    expect(new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0]).toBe(0xdeadbeef);
    return Array.from(words);
  }
  return {
    writeRays,
    gridParameters,
    settings,
    async expectFrame(expected: OccupancyFrame, badParameters = 0) {
      if (!compiled) {
        graph.add(
          new GPUVolumeOccupancyFusion({
            grid: {dimensions, parameters: gridParameters.importToGraph(graph)},
            origins: origins.view,
            endpoints: endpoints.view,
            hits: hits?.view,
            mask: mask?.view,
            parameters: settings.importToGraph(graph),
            reset,
            output: {
              logOdds: logOdds.view,
              validity: validity.view,
              status: {
                invalidCount: invalidCount.view,
                invalidParameters: invalidParameters.view,
                complete: complete.view
              }
            }
          })
        );
        if (frontierOutput) {
          graph.add(
            new GPURasterOccupancyFrontiers({
              grid: frontierGrid(dimensions[0], dimensions[1]),
              input: {
                id: 'fused-log-odds',
                format: 'sint32',
                storage: {kind: 'buffer', values: logOdds.view},
                validity: validity.view
              },
              connectivity: 4,
              output: frontierOutput
            })
          );
        }
        compiled = graph.compile();
      }
      submitGraph(device, compiled, undefined);
      expect(await readWords(logOdds.buffer, true)).toEqual(expected.logOdds);
      expect(await readWords(validity.buffer, false)).toEqual(expected.validity);
      expect(await readWords(invalidCount.buffer, false)).toEqual([expected.invalidCount]);
      expect(await readWords(invalidParameters.buffer, false)).toEqual([badParameters]);
      expect(await readWords(complete.buffer, false)).toEqual([
        Number(badParameters === 0 && expected.invalidCount === 0)
      ]);
      if (frontierOutput) {
        expect(await readWords(frontierColumns.get(frontierOutput.validity)!, false)).toEqual(
          expectedFrontiers
        );
      }
    },
    destroy() {
      compiled?.destroy();
      gridParameters.destroy();
      settings.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

it('feeds signed occupancy and validity directly into frontier extraction in the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [4, 1, 1] as const;
  const rays: LatticeRay[] = [{start: [1, 1, 1], endpoint: [3, 1, 1], hit: false}];
  const initialState = {logOdds: [0, 0, 0, 0], validity: [0, 0, 1, 0], invalidCount: 0};
  const fixture = createFixture(
    device,
    dimensions,
    rays,
    {origin: [0, 0, 0], voxelSize: 1},
    {
      initialState,
      expectedFrontiers: [1, 0, 0, 0]
    }
  );
  try {
    await fixture.expectFrame(fuseOccupancyOnLattice(dimensions, rays, initialState));
  } finally {
    fixture.destroy();
  }
});

it('fuses clipped, occluded, face-aligned, corner and no-return rays into dense x-fastest cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [4, 3, 3] as const;
  const rays: LatticeRay[] = [
    {start: [16, 4, 2], endpoint: [4, 4, 2]}, // negative along an interior face
    {start: [-2, -2, -2], endpoint: [10, 10, 10]}, // exact corner ties
    {start: [-2, 14, 14], endpoint: [18, -6, -6], hit: false}, // mixed-sign entry and exit ties
    {start: [-2, -2, -2], endpoint: [11, 10, 10]}, // a narrow positive interval near a corner
    {start: [-4, 4, 2], endpoint: [4, -4, 2]}, // only touches an exterior edge
    {start: [-4, 9, 2], endpoint: [0, 9, 2]}, // an entering-face hit with no free interval
    {start: [1, 2, 9], endpoint: [4, 2, 9]}, // endpoint belongs to the next cell
    {start: [1, 2, 7], endpoint: [4, 2, 7], hit: false}, // boundary endpoint alone gives no vote
    {start: [0, 12, 2], endpoint: [16, 12, 2]}, // parallel to and outside the upper face
    {start: [2, 2, 2], endpoint: [2, 2, 2]},
    {start: [1, 1, 1], endpoint: [Infinity, 1, 1]},
    {start: [NaN, 0, 0], endpoint: [1, 1, 1], mask: 0},
    {start: [13, 9, 9], endpoint: [15, 9, 9], mask: 0} // finite hit in cell (3, 2, 2)
  ];
  const fixture = createFixture(
    device,
    dimensions,
    rays,
    {origin: [32, -16, 10], voxelSize: 0.5},
    {reset: true}
  );
  try {
    const expected = fuseOccupancyOnLattice(dimensions, rays);
    expect(expected.invalidCount).toBe(2);
    expect(expected.logOdds[35]).toBe(0);
    expect(expected.validity[35]).toBe(0);
    await fixture.expectFrame(expected);
    fixture.writeRays([...rays].reverse());
    await fixture.expectFrame(expected);
  } finally {
    fixture.destroy();
  }
});

it('defaults to surface hits and preserves mixed-direction crossing order across replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [2, 2, 1] as const;
  const rays = [{start: [1, 7, 2], endpoint: [7, 2, 2]}] as const;
  const fixture = createFixture(
    device,
    dimensions,
    rays,
    {origin: [0, 0, 0], voxelSize: 1},
    {includeRayFlags: false}
  );
  try {
    // The x plane is crossed at 3/6 and the y plane at 3/5. Only the path
    // (0, 1) -> (1, 1) -> (1, 0) has positive length.
    const first = {logOdds: [0, 1024, -512, -512], validity: [0, 1, 1, 1], invalidCount: 0};
    expect(fuseOccupancyOnLattice(dimensions, rays)).toEqual(first);
    await fixture.expectFrame(first);
    await fixture.expectFrame({...first, logOdds: [0, 2048, -1024, -1024]});
  } finally {
    fixture.destroy();
  }
});

it('retains sub-ULP grid planes and exact crossing ties in a translated scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [4, 4, 1] as const;
  const rays: LatticeRay[] = [
    {start: [0, 0, 2], endpoint: [16, 16, 2]},
    {start: [16, 16, 2], endpoint: [0, 0, 2]}
  ];
  const fixture = createFixture(device, dimensions, rays, {
    origin: [16777216, 16777216, 0],
    voxelSize: 0.5
  });
  try {
    const expected = fuseOccupancyOnLattice(dimensions, rays);
    expect(expected.validity.flatMap((valid, index) => (valid ? [index] : []))).toEqual([
      0, 5, 10, 15
    ]);
    expect(expected.logOdds.filter(Boolean)).toEqual([512, -1024, -1024, -1024]);
    await fixture.expectFrame(expected);
  } finally {
    fixture.destroy();
  }
});

it('replays accumulation with saturation, opposing evidence, masks, and live settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [4, 1, 1] as const;
  const hit = {start: [1, 1, 1], endpoint: [9, 1, 1]} as const;
  const shortHit = {start: [9, 1, 1], endpoint: [11, 1, 1]} as const;
  const miss = {...shortHit, hit: false};
  const masked = {...miss, start: [NaN, 0, 0], mask: 0} as const;
  const first = [hit, hit, hit, hit];
  const settings = {freeUnits: 512, occupiedUnits: 1024, maximumUnits: 1024};
  const fixture = createFixture(
    device,
    dimensions,
    first,
    {origin: [0, 0, 0], voxelSize: 1},
    {
      settings: {maximumLogOdds: 1}
    }
  );
  try {
    let expected = fuseOccupancyOnLattice(dimensions, first, undefined, settings);
    expect(expected.logOdds).toEqual([-1024, -1024, 1024, 0]);
    await fixture.expectFrame(expected);
    const conflict = [shortHit, miss, miss, miss];
    fixture.writeRays(conflict);
    expected = fuseOccupancyOnLattice(dimensions, conflict, expected, settings);
    expect(expected.logOdds).toEqual([-1024, -1024, 512, 0]);
    await fixture.expectFrame(expected);
    const cancellation = [miss, masked, masked, masked];
    fixture.writeRays(cancellation);
    expected = fuseOccupancyOnLattice(dimensions, cancellation, expected, settings);
    expect(expected.logOdds).toEqual([-1024, -1024, 0, 0]);
    expect(expected.validity).toEqual([1, 1, 1, 0]);
    await fixture.expectFrame(expected);
    fixture.settings.write(new Uint32Array([0, 1024, 1024]));
    fixture.writeRays([
      {start: [13, 1, 1], endpoint: [15, 1, 1]},
      {start: [1, 1, 1], endpoint: [1, 1, 1]},
      masked,
      masked
    ]);
    await fixture.expectFrame(expected, 1);
    fixture.settings.write(
      getGPUVolumeOccupancyFusionParameterValues({freeLogOdds: -0.25, maximumLogOdds: 1})
    );
    fixture.writeRays(cancellation);
    expected = fuseOccupancyOnLattice(dimensions, cancellation, expected, {
      ...settings,
      freeUnits: 256
    });
    expect(expected.logOdds).toEqual([-1024, -1024, -256, 0]);
    await fixture.expectFrame(expected);
  } finally {
    fixture.destroy();
  }
});

it('bounds an imported observed prior before applying free evidence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [1, 1, 1] as const;
  const rays = [{start: [1, 1, 1], endpoint: [3, 1, 1], hit: false}] as const;
  const initialState = {logOdds: [33792], validity: [1], invalidCount: 0};
  const fixture = createFixture(
    device,
    dimensions,
    rays,
    {origin: [0, 0, 0], voxelSize: 1},
    {
      initialState,
      settings: {maximumLogOdds: 32}
    }
  );
  try {
    const expected = {logOdds: [32256], validity: [1], invalidCount: 0};
    expect(
      fuseOccupancyOnLattice(dimensions, rays, initialState, {
        freeUnits: 512,
        occupiedUnits: 1024,
        maximumUnits: 32768
      })
    ).toEqual(expected);
    await fixture.expectFrame(expected);
  } finally {
    fixture.destroy();
  }
});

it('reports invalid placement without resetting state and clears an empty valid reset submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [2, 1, 1] as const;
  const initialState = {logOdds: [999, 999], validity: [1, 0], invalidCount: 0};
  const fixture = createFixture(
    device,
    dimensions,
    [],
    {origin: [0, 0, 0], voxelSize: 1},
    {
      reset: true,
      initialState
    }
  );
  try {
    fixture.gridParameters.write(new Float32Array([0, 0, 0, 0]));
    await fixture.expectFrame(initialState, 1);
    fixture.gridParameters.write(new Float32Array([0, 0, 0, 1]));
    await fixture.expectFrame({logOdds: [0, 0], validity: [0, 0], invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});
