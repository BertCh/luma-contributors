// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {beforeAll, expect, test} from 'vitest';
import type {Coordinate} from '../src/map/projection';
import {greatCircleDistance} from '../src/map/projection';
import clusterFootprints from '../src/workspace/processing/gpu/cluster-footprints';
import dbscan from '../src/workspace/processing/gpu/dbscan';
import densitySurface from '../src/workspace/processing/gpu/density-surface';
import {clusterPoints} from '../src/workspace/processing/points-clusters';
import {pointDensity} from '../src/workspace/processing/points-distribution';
import {getGrid} from '../src/workspace/processing/raster-grid';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer, filterRows, type MapDataset} from '../src/workspace/session';

const WEBGPU_TIMEOUT_MILLISECONDS = 60000;
let device: Device;
beforeAll(async () => {
  const borrowed = await getWebGPUTestDevice();
  if (!borrowed) throw new Error('Point engine parity requires WebGPU.');
  device = borrowed;
}, WEBGPU_TIMEOUT_MILLISECONDS);

function createRun(
  points: [longitude: number, latitude: number, weight?: number | null][],
  values: ToolRun['values']
): ToolRun {
  const layer = createLayer(
    {
      name: 'locations',
      features: points.map(([longitude, latitude, weight]) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, latitude]},
        properties: {weight: weight ?? null}
      }))
    },
    'locations'
  );
  return {
    layer,
    layers: [layer],
    kind: 'point',
    rows: points.map((_, index) => index),
    values,
    device,
    signal: new AbortController().signal
  };
}

function expectRelative(actual: number, expected: number, tolerance: number) {
  expect(Math.abs(actual / expected - 1)).toBeLessThan(tolerance);
}

function memberships(result: MapDataset) {
  return result.features.map(({properties}) => [
    properties['Cluster'],
    properties['Membership'],
    properties['Members']
  ]);
}

function expectDensityPrecision(dataset: MapDataset, metric: string, row: number) {
  const layer = createLayer(dataset, 'gpu-density');
  const layout = getGrid({
    layer,
    layers: [layer],
    rows: layer.features.map((_, index) => index),
    kind: layer.kind
  });
  expect(layout.float32Bands).toEqual([metric]);
  const value = Number(layer.features[row].properties[metric]);
  const threshold = value * (1 + 1e-8);
  expect(threshold).toBeGreaterThan(value);
  expect(Math.fround(threshold)).toBe(value);
  expect(
    filterRows(layer, {
      attributes: {
        match: 'all',
        rules: [{field: metric, operator: 'between', value: [threshold, threshold]}]
      }
    })
  ).toContain(row);
}

test(
  'density matches the CPU grid and regional Gaussian intensity with missing weights',
  async () => {
    const run = createRun(
      [
        [0, 0, 2],
        [0.017, 0.01, 4],
        [0.02, 0.012, 1],
        [40, 40, null]
      ],
      {resolution: 4, bandwidth: 2, weight: 'weight'}
    );
    const cpu = await pointDensity(run);
    const gpu = await densitySurface.run(run);
    expect(gpu.source).toContain('1 skipped');
    expect(gpu.source).toContain('WebGPU GPUKernelDensity');
    expect(gpu.features.map(({geometry}) => geometry)).toEqual(
      cpu.features.map(({geometry}) => geometry)
    );
    expect(gpu.style).toEqual(cpu.style);
    expect(getReportSummary(gpu) ?? []).toEqual(getReportSummary(cpu) ?? []);
    expect(cpu.summary?.find(entry => entry.label === 'grid')).toBeUndefined();
    expectDensityPrecision(gpu, 'Weight per km²', 0);
    gpu.features.forEach(({properties}, index) => {
      // At the equator over this extent, planar distortion is negligible at this float32 tolerance.
      expectRelative(
        Number(properties['Weight per km²']),
        Number(cpu.features[index].properties['Weight per km²']),
        3e-5
      );
    });
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'density cuts off distant Gaussian tails and uses midpoint latitude for the planar frame',
  async () => {
    const tails = createRun(
      [
        [0, 0],
        [0.09, 0.09]
      ],
      {resolution: 4, bandwidth: 1, weight: ''}
    );
    const cpuTails = await pointDensity(tails);
    const gpuTails = await densitySurface.run(tails);
    expect(getReportSummary(gpuTails) ?? []).toEqual(getReportSummary(cpuTails) ?? []);
    expectDensityPrecision(gpuTails, 'Events per km²', 3);
    expect(cpuTails.features[0].properties['Events per km²']).toBeGreaterThan(0);
    expect(gpuTails.features[0].properties['Events per km²']).toBe(0);
    expectRelative(
      Number(gpuTails.features[3].properties['Events per km²']),
      Number(cpuTails.features[3].properties['Events per km²']),
      3e-5
    );

    const wide = createRun(
      [
        [0, 55],
        [30, 72]
      ],
      {resolution: 4, bandwidth: 1000, weight: ''}
    );
    const cpuWide = await pointDensity(wide);
    const gpuWide = await densitySurface.run(wide);
    expect(gpuWide.features.map(({geometry}) => geometry)).toEqual(
      cpuWide.features.map(({geometry}) => geometry)
    );
    const maximumRelativeDifference = Math.max(
      ...gpuWide.features.map(({properties}, index) =>
        Math.abs(
          Number(properties['Events per km²']) /
            Number(cpuWide.features[index].properties['Events per km²']) -
            1
        )
      )
    );
    expect(maximumRelativeDifference).toBeGreaterThan(0.01);
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'DBSCAN and cluster footprints match CPU membership, hulls, summaries and output fields',
  async () => {
    const run = createRun(
      [
        [0, 0, 5],
        [0.005, 0],
        [0, 0.005],
        [0.012, 0],
        [1, 1]
      ],
      {radius: 1, minimum: 3}
    );
    const expected = [
      [1, 'Core', 4],
      [1, 'Core', 4],
      [1, 'Core', 4],
      [1, 'Border', 4],
      [0, 'Noise', 0]
    ];
    const cpu = await clusterPoints(run, false);
    const gpu = await dbscan.run(run);
    expect(memberships(cpu)).toEqual(expected);
    expect(memberships(gpu)).toEqual(expected);
    expect(gpu.features).toEqual(cpu.features);
    expect(gpu.summary).toEqual(cpu.summary);

    const cpuFootprints = await clusterPoints(run, true);
    const gpuFootprints = await clusterFootprints.run(run);
    expect(gpuFootprints.features.map(({geometry}) => geometry)).toEqual(
      cpuFootprints.features.map(({geometry}) => geometry)
    );
    expect(gpuFootprints.summary).toEqual(cpuFootprints.summary);
    expect(gpuFootprints.source).toContain(
      'WebGPU GPUDBSCAN, GPUGroupGeometry, GPUGroupConvexHull, GPUGeometryMeasures'
    );
    expect(gpu.table).toEqual(gpuFootprints.table);
    const properties = gpuFootprints.features[0].properties;
    expect(properties['Cluster']).toBe(1);
    expect(properties['Members']).toBe(4);
    expect(properties['Footprint']).toBe('Convex hull');
    // Spherical approximation and f32 error are below this relative tolerance on a small hull.
    for (const field of ['Area (km²)', 'Perimeter (km)']) {
      expectRelative(
        Number(properties[field]),
        Number(cpuFootprints.features[0].properties[field]),
        2e-4
      );
    }
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'DBSCAN keeps shared borders with the first core component and exposes float32 radius differences',
  async () => {
    const ties = createRun(
      [-0.008, -0.015, -0.015, -0.015, 0, 0.008, 0.015, 0.015, 0.015].map(longitude => [
        longitude,
        0
      ]),
      {radius: 1, minimum: 4}
    );
    const cpuTies = await clusterPoints(ties, false);
    const gpuTies = await dbscan.run(ties);
    expect(memberships(gpuTies)).toEqual(memberships(cpuTies));
    expect(memberships(gpuTies)[4]).toEqual([1, 'Border', 5]);

    const boundaryRadius = greatCircleDistance([0, 0], [0.25, 0]) / 1000;
    const boundary = createRun(
      [
        [0, 0],
        [0.25, 0]
      ],
      {radius: boundaryRadius, minimum: 2}
    );
    expect(memberships(await clusterPoints(boundary, false))).toEqual([
      [1, 'Core', 2],
      [1, 'Core', 2]
    ]);
    for (const scale of [0.999999, 1.000001]) {
      const input = {...boundary, values: {...boundary.values, radius: boundaryRadius * scale}};
      expect(memberships(await dbscan.run(input))).toEqual(
        memberships(await clusterPoints(input, false))
      );
    }

    const high: Coordinate = [0, 80.000156];
    const center: Coordinate = [0, 80];
    const radius = 0.01715;
    expect(greatCircleDistance(center, high)).toBeGreaterThan(radius * 1000);
    expect(greatCircleDistance(center, [high[0], Math.fround(high[1])])).toBeLessThan(
      Math.fround(radius * 1000)
    );
    const near = createRun([[...center], [...high], [0.00005, 80]], {radius, minimum: 1});
    expect(memberships(await clusterPoints(near, false)).map(values => values[0])).toEqual([
      1, 2, 1
    ]);
    expect(memberships(await dbscan.run(near)).map(values => values[0])).toEqual([1, 1, 1]);
    await expect(clusterPoints(near, true)).rejects.toThrow(/No regional cluster/);
    expect((await clusterFootprints.run(near)).features).toHaveLength(1);
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'footprints preserve wrapped summaries and expose hull lattice and spherical area differences',
  async () => {
    const seam = createRun(
      [
        [0, 0],
        [0.004, 0],
        [0, 0.004],
        [-179.999, 0],
        [179.999, 0]
      ],
      {radius: 1, minimum: 2}
    );
    const cpuSeam = await clusterPoints(seam, true);
    const gpuSeam = await clusterFootprints.run(seam);
    expect(gpuSeam.features).toHaveLength(1);
    expect(gpuSeam.table?.[1]).toEqual(cpuSeam.table?.[1]);
    expect(gpuSeam.table?.[1]['Footprint']).toMatch(/date line/);

    const almostCollinear = createRun(
      [
        [0, 0],
        [0.005, 0],
        [0.01, 1e-10],
        [1, 1],
        [1.005, 1],
        [1, 1.005]
      ],
      {radius: 2, minimum: 3}
    );
    expect((await clusterPoints(almostCollinear, true)).features).toHaveLength(2);
    const snapped = await clusterFootprints.run(almostCollinear);
    expect(snapped.features).toHaveLength(1);
    expect(snapped.table?.[0]['Footprint']).toBe('Degenerate');
    expect((await dbscan.run(almostCollinear)).table?.[0]).toEqual(snapped.table?.[0]);

    const slanted = createRun(
      [
        [0, 25],
        [40, 25],
        [0, 70]
      ],
      {radius: 6000, minimum: 1}
    );
    const cpuSlanted = await clusterPoints(slanted, true);
    const gpuSlanted = await clusterFootprints.run(slanted);
    const area = 'Area (km²)';
    const exact = Number(cpuSlanted.features[0].properties[area]);
    const approximation = Number(gpuSlanted.features[0].properties[area]);
    expect(gpuSlanted.features[0].geometry).toEqual(cpuSlanted.features[0].geometry);
    expect(Math.abs(approximation / exact - 1)).toBeGreaterThan(0.01);
    expect((await dbscan.run(slanted)).table?.[0][area]).toBe(approximation);

    const halfWorld = createRun(
      [
        [-90, 60],
        [90, 60],
        [0, 70]
      ],
      {radius: 8000, minimum: 1}
    );
    expect((await clusterPoints(halfWorld, true)).features).toHaveLength(1);
    await expect(clusterFootprints.run(halfWorld)).rejects.toThrow(/hull validation.*choose CPU/);
    await expect(dbscan.run(halfWorld)).rejects.toThrow(/hull validation.*choose CPU/);
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'both cluster tools keep restored collinear hulls degenerate and reject vanished measurement area',
  async () => {
    const collinear = createRun(
      [
        [0, 0],
        [0.001, 0.003],
        [0.003, 0.009]
      ],
      {radius: 1, minimum: 2}
    );
    const cpu = await clusterPoints(collinear, false);
    const gpu = await dbscan.run(collinear);
    expect(gpu.features).toEqual(cpu.features);
    expect(gpu.summary).toEqual(cpu.summary);
    expect(gpu.table).toEqual([
      {Cluster: 1, Members: 3, Footprint: 'Degenerate', 'Area (km²)': null, 'Perimeter (km)': null}
    ]);
    await expect(clusterPoints(collinear, true)).rejects.toThrow(/No regional cluster/);
    await expect(clusterFootprints.run(collinear)).rejects.toThrow(/No regional cluster/);

    const thin = createRun(
      [
        [0, 40],
        [0.001, 40.000001],
        [0.002, 40]
      ],
      {radius: 1, minimum: 2}
    );
    const footprint = await clusterPoints(thin, true);
    expect(Number(footprint.features[0].properties['Area (km²)'])).toBeGreaterThan(0);
    await expect(dbscan.run(thin)).rejects.toThrow(/nonpositive.*Choose CPU/);
    await expect(clusterFootprints.run(thin)).rejects.toThrow(/nonpositive.*Choose CPU/);
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);

test(
  'point engines reject empty selections and honor cancellation before footprint measurements',
  async () => {
    const run = createRun(
      [
        [0, 0],
        [0.004, 0],
        [0, 0.004]
      ],
      {radius: 1, minimum: 2, resolution: 4, bandwidth: 2}
    );
    const empty = {...run, rows: []};
    for (const execute of [
      pointDensity,
      (input: ToolRun) => clusterPoints(input, false),
      (input: ToolRun) => clusterPoints(input, true),
      densitySurface.run,
      dbscan.run,
      clusterFootprints.run
    ]) {
      await expect(execute(empty)).rejects.toThrow(/No usable observations/);
    }
    const controller = new AbortController();
    const progress: string[] = [];
    await expect(
      clusterFootprints.run({
        ...run,
        signal: controller.signal,
        progress: (_, message) => {
          progress.push(message);
          if (message.includes('Measuring cluster footprints')) controller.abort();
        }
      })
    ).rejects.toMatchObject({name: 'AbortError'});
    expect(progress.some(message => message.includes('Reading WebGPU clusters'))).toBe(true);
    expect(device.isLost).toBe(false);
  },
  WEBGPU_TIMEOUT_MILLISECONDS
);
