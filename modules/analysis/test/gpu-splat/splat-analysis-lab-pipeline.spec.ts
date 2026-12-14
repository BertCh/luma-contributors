// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, luma} from '@luma.gl/core';
import {WebGPUDevice} from '@luma.gl/core/webgpu';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED,
  GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE,
  GPU_SPLAT_VIEWSHED_STATUS_VISIBLE
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {
  getLabDeviceOptions,
  getProbeSources,
  getProbeValues,
  withLabValidation
} from '../../../../examples/splat/analysis-lab/src/lab-runtime';
import {LabDisplay, readLabWords} from '../../../../examples/splat/analysis-lab/src/lab-display';
import {
  getLabMapGrid,
  getLabSection,
  getOrbitCamera
} from '../../../../examples/splat/analysis-lab/src/lab-camera';
import {
  LAB_LENS_IDS,
  LAB_LENSES,
  type LabGroup,
  type LabLensId
} from '../../../../examples/splat/analysis-lab/src/lab-lenses';
import {
  createLabPipeline,
  getDefaultLabSettings,
  LAB_TILE_SIZE,
  type LabPipeline,
  type LabPoints,
  type LabRaster
} from '../../../../examples/splat/analysis-lab/src/lab-pipeline';
import {
  LAKE_ELEVATION,
  LAKE_TEST_POSITION,
  makeMountainScene,
  type LabScene
} from '../../../../examples/splat/analysis-lab/src/lab-scene';
import {
  getWorkedReference,
  makeWorkedScene
} from '../../../../examples/splat/analysis-lab/src/lab-worked-example';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {readFloats, readIntegers} from '../spatial-test-utils';
import {computeSplatFrameOnCPU} from './reference/splat-reference';

const TEST_RASTER = {width: 49, height: 37};
const ZERO_STATUS_FIELDS = new Set([
  'candidateOverflow',
  'overflow',
  'invalidCount',
  'invalidDepthCount',
  'unresolvedCount',
  'stationOverflow'
]);

function readFloatView(pipeline: LabPipeline, view: GraphDataView): Promise<number[]> {
  return readFloats(pipeline.buffer(view));
}

function readUintView(pipeline: LabPipeline, view: GraphDataView<'uint32'>): Promise<number[]> {
  return readIntegers(pipeline.buffer(view));
}

async function expectComplete(pipeline: LabPipeline): Promise<void> {
  const allStatus = Object.entries(pipeline.status).flatMap(([name, fields]) =>
    Object.entries(fields).map(async ([field, view]) => ({
      name,
      field,
      value: (await readUintView(pipeline, view))[0]
    }))
  );
  const values = await Promise.all(allStatus);
  for (const {name, field, value} of values) {
    const describe = () =>
      `${pipeline.group} / ${name}.${field} = ${value}. ` +
      values
        .filter(entry => entry.name === name)
        .map(entry => `${entry.field}=${entry.value}`)
        .concat(
          pipeline.capacities[name] === undefined ? [] : [`capacity=${pipeline.capacities[name]}`]
        )
        .join(', ');
    if (ZERO_STATUS_FIELDS.has(field)) expect(value, describe()).toBe(0);
    if (field === 'complete') expect(value, describe()).toBe(1);
  }
}

function expectedRaster(pipeline: LabPipeline, lens: LabLensId): LabRaster {
  const image = pipeline.images[lens];
  if (!image || image.kind !== 'raster') throw new Error(`Missing ${lens} raster.`);
  return image;
}

function expectedPoints(pipeline: LabPipeline, lens: 'lidar' | 'points'): LabPoints {
  const image = pipeline.images[lens];
  if (!image || image.kind !== 'points') throw new Error(`Missing ${lens} point cloud.`);
  return image;
}

async function readRaster(pipeline: LabPipeline, lens: LabLensId) {
  const raster = expectedRaster(pipeline, lens);
  if (!raster.validity) throw new Error(`Missing ${lens} validity.`);
  const [data, validity] = await Promise.all([
    readFloatView(pipeline, raster.values),
    readUintView(pipeline, raster.validity)
  ]);
  const stride = raster.values.rowByteLength / 4;
  const active = validity.flatMap((flag, index) => (flag ? [index] : []));
  const fraction = active.length / validity.length;
  const minimumFraction = lens === 'section' ? 0.002 : 0.07;
  expect(fraction, `${lens}: valid fraction ${fraction}`).toBeGreaterThan(minimumFraction);
  expect(
    validity.every(flag => flag === 0 || flag === 1),
    `${lens}: non-binary validity`
  ).toBe(true);
  expect(
    active.every(index => data.slice(stride * index, stride * (index + 1)).every(Number.isFinite)),
    `${lens}: valid pixels must have finite channels`
  ).toBe(true);
  return {data, validity, active, raster};
}

const GROUPS = [...new Set<LabGroup>(LAB_LENS_IDS.map(lens => LAB_LENSES[lens].group))];

it.each(GROUPS)('runs the %s lens group on the small mountain', async group => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeMountainScene('small');
  const settings = getDefaultLabSettings(scene);
  const pipeline = createLabPipeline(device, scene, TEST_RASTER, group);
  try {
    pipeline.run(settings);
    await expectComplete(pipeline);
    switch (group) {
      case 'observation': {
        const [rgb, expected, median, first, ambiguity] = await Promise.all([
          readRaster(pipeline, 'rgb'),
          readRaster(pipeline, 'expected'),
          readRaster(pipeline, 'median'),
          readRaster(pipeline, 'first-surface'),
          readRaster(pipeline, 'ambiguity')
        ]);
        expect(first.validity, 'default first surface at 0.5 and median validity').toEqual(
          median.validity
        );
        expect(first.data, 'default first surface at 0.5 and median values').toEqual(median.data);
        const difference = expectedRaster(pipeline, 'difference');
        expect(difference.values, 'difference uses median as minuend').toBe(median.raster.values);
        expect(difference.secondary, 'difference subtracts the registered expected depth').toBe(
          expected.raster.values
        );
        expect(
          median.active.some(
            index =>
              expected.validity[index] &&
              Math.abs(median.data[index] - expected.data[index]) > 2 &&
              ambiguity.data[index] > 1
          ),
          'overlapping surfaces show a nonzero median difference and dispersion'
        ).toBe(true);
        const opacity = await readFloatView(pipeline, pipeline.probe.opacity);
        const opacityError = Math.max(
          ...rgb.active.map(index => Math.abs(rgb.data[4 * index + 3] - opacity[index]))
        );
        expect(
          opacityError,
          `premultiplied colour alpha agrees with coverage, max error ${opacityError}`
        ).toBeLessThan(1e-5);
        break;
      }
      case 'normals': {
        const {data, active} = await readRaster(pipeline, 'normals');
        const error = Math.max(
          ...active.map(index => Math.abs(Math.hypot(...data.slice(3 * index, 3 * index + 3)) - 1))
        );
        expect(error, `blended normal normalization, max error ${error}`).toBeLessThan(2e-5);
        const mid =
          Math.floor(TEST_RASTER.height / 2) * TEST_RASTER.width +
          Math.floor(TEST_RASTER.width / 2);
        expect(data[mid * 3 + 2], 'scene-space up channel over the massif').toBeGreaterThan(0);
        break;
      }
      case 'anisotropy': {
        const {data, active} = await readRaster(pipeline, 'anisotropy');
        expect(
          active.every(index => data[3 * index] >= 0 && data[3 * index] <= 1),
          'linearity in [0,1]'
        ).toBe(true);
        expect(
          active.some(index => data[3 * index] > 0.025),
          'crown or cliff rows change blended linearity'
        ).toBe(true);
        break;
      }
      case 'points': {
        const points = expectedPoints(pipeline, 'points');
        const [positions, flags, depths] = await Promise.all([
          readFloatView(pipeline, points.positions),
          readUintView(pipeline, points.validity),
          readFloatView(pipeline, pipeline.probe.expected.depth)
        ]);
        const valid = flags.flatMap((flag, index) => (flag ? [index] : []));
        expect(valid.length, 'usable depth points').toBeGreaterThan(flags.length * 0.07);
        const camera = getOrbitCamera(scene, TEST_RASTER, settings.orbit);
        const matrix = camera.viewMatrix;
        for (const index of valid.filter((_, index) => index % 41 === 0)) {
          const [east, north, up] = positions.slice(3 * index, 3 * index + 3);
          expect(
            [east, north, up].every(Number.isFinite),
            `point ${index}: ${east}, ${north}, ${up}`
          ).toBe(true);
          // Treating depth as ray range instead of camera z changes this value off-axis.
          const cameraCoordinate = (axis: number) =>
            matrix[axis] * east +
            matrix[4 + axis] * north +
            matrix[8 + axis] * up +
            matrix[12 + axis];
          const cameraDepth = cameraCoordinate(2);
          expect(
            Math.abs(cameraDepth - depths[index]),
            `point ${index}: z ${cameraDepth} vs depth ${depths[index]}`
          ).toBeLessThan(0.003);
          // Unprojection to the optical axis preserves depth but fails both pixel coordinates.
          // 2e-4 px covers 0.003 m of position error at this focal length and camera distance.
          const column =
            camera.principalPoint[0] + (camera.focalLength[0] * cameraCoordinate(0)) / cameraDepth;
          const row =
            camera.principalPoint[1] + (camera.focalLength[1] * cameraCoordinate(1)) / cameraDepth;
          const pixelColumn = (index % TEST_RASTER.width) + 0.5;
          const pixelRow = Math.floor(index / TEST_RASTER.width) + 0.5;
          expect(
            Math.abs(column - pixelColumn),
            `point ${index}: column ${column} vs ${pixelColumn}`
          ).toBeLessThan(2e-4);
          expect(
            Math.abs(row - pixelRow),
            `point ${index}: row ${row} vs ${pixelRow}`
          ).toBeLessThan(2e-4);
        }
        expect(positions.some(Number.isNaN), 'uncovered pixels produce NaN point holes').toBe(true);
        break;
      }
      case 'elevation': {
        const {data, validity, raster} = await readRaster(pipeline, 'elevation');
        if (!raster.secondary || !raster.secondaryValidity)
          throw new Error('Missing registered terrain hillshade.');
        const [shade, shadeFlags] = await Promise.all([
          readFloatView(pipeline, raster.secondary),
          readUintView(pipeline, raster.secondaryValidity)
        ]);
        const grid = getLabMapGrid(scene, TEST_RASTER);
        const column = Math.floor((LAKE_TEST_POSITION[0] - grid.westEdge) / grid.cellSize);
        const row = Math.floor((grid.northEdge - LAKE_TEST_POSITION[1]) / grid.cellSize);
        const index = row * grid.width + column;
        expect(
          [validity[index], shadeFlags[index]],
          'valid north-up lake cell and hillshade'
        ).toEqual([1, 1]);
        expect(
          Math.abs(data[index] - LAKE_ELEVATION),
          `lake cell elevation ${data[index]} m`
        ).toBeLessThan(1.1);
        expect(
          Math.abs(shade[index] - Math.sin((38 * Math.PI) / 180)),
          `flat lake hillshade ${shade[index]}`
        ).toBeLessThan(0.015);
        expect(
          shade.every(
            (value, index) =>
              !shadeFlags[index] || (Number.isFinite(value) && value >= 0 && value <= 1)
          ),
          'valid hillshade is finite and bounded'
        ).toBe(true);
        break;
      }
      case 'section': {
        const {data, active} = await readRaster(pipeline, 'section');
        expect(
          active.every(index => data[index] > 0 && data[index] <= 1),
          'section occupancy is bounded'
        ).toBe(true);
        const profile = pipeline.profile;
        if (!profile) throw new Error('Missing section elevation profile.');
        const [elevations, codes] = await Promise.all([
          readFloatView(pipeline, profile.elevations),
          readUintView(pipeline, profile.rowStatus)
        ]);
        const line = getLabSection(
          scene,
          TEST_RASTER.width,
          settings.sectionPosition,
          settings.sectionAzimuth
        );
        const maximumElevation = Math.max(...elevations.filter((_, index) => codes[index] === 0));
        const expectedElevation = scene.groundElevation(line.start[0], scene.station[1]);
        expect(codes.filter(code => code === 0).length, 'valid profile stations').toBeGreaterThan(
          profile.elevations.length * 0.6
        );
        expect(
          elevations.every((value, index) => codes[index] !== 0 || Number.isFinite(value)),
          'finite profile stations'
        ).toBe(true);
        expect(
          Math.abs(maximumElevation - expectedElevation),
          `profile peaks at ${maximumElevation} m near the ${expectedElevation} m summit`
        ).toBeLessThan(34);
        break;
      }
      case 'viewshed': {
        const raster = expectedRaster(pipeline, 'viewshed');
        if (raster.values.format !== 'uint32' || !raster.secondary)
          throw new Error('Missing viewshed class or transmittance.');
        const viewshedStatus = pipeline.status['Viewshed'];
        // Read the class and transmittance from their separate same-grid columns.
        const [codes, transparency, visibleCount] = await Promise.all([
          readIntegers(pipeline.buffer(raster.values)),
          readFloatView(pipeline, raster.secondary),
          readUintView(pipeline, viewshedStatus['visibleCount'])
        ]);
        const count = codes.filter(code => code === GPU_SPLAT_VIEWSHED_STATUS_VISIBLE).length;
        expect(count, `visible ground targets ${count}/${codes.length}`).toBeGreaterThan(
          codes.length * 0.05
        );
        expect(visibleCount, 'visibility status counts the visible codes').toEqual([count]);
        const grid = getLabMapGrid(scene, TEST_RASTER);
        const lakeColumn = Math.floor((LAKE_TEST_POSITION[0] - grid.westEdge) / grid.cellSize);
        const lakeRow = Math.floor((grid.northEdge - LAKE_TEST_POSITION[1]) / grid.cellSize);
        const lake = lakeRow * grid.width + lakeColumn;
        // The float64 projected walk finds a largest eligible alpha of 6.61e-6 before
        // the lake target. All alphas fall below 1/255, so its transparency is exactly 1.
        // Adding the orbit low pass makes the near tower appear much wider and blocks this ray.
        expect(
          [codes[lake], transparency[lake]],
          `lake cell (${lakeColumn}, ${lakeRow}) code ${codes[lake]}, T ${transparency[lake]}`
        ).toEqual([GPU_SPLAT_VIEWSHED_STATUS_VISIBLE, 1]);
        const southwest = 28 * grid.width + 10;
        expect(codes[southwest], `southwest summit view T ${transparency[southwest]}`).toBe(
          GPU_SPLAT_VIEWSHED_STATUS_VISIBLE
        );
        expect(
          codes.every((code, index) => {
            const value = transparency[index];
            if (!Number.isFinite(value) || value < 0 || value > 1) return false;
            if (code === GPU_SPLAT_VIEWSHED_STATUS_VISIBLE) return value >= 0.5;
            if (code === GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED) return value <= 0.5;
            return code === GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE && value === 0;
          }),
          'viewshed statuses agree with their transmittance'
        ).toBe(true);
        // Lower the observer from 29 m to 26 m above the summit. At (29, 13) the
        // close tower components now reduce T to about 0.059 instead of the clipped 0.963.
        const towerTarget = 13 * grid.width + 29;
        pipeline.run({
          ...settings,
          observer: [scene.station[0], scene.station[1], scene.station[2] - 3]
        });
        await expectComplete(pipeline);
        const [lowered, loweredTransmittance] = await Promise.all([
          readIntegers(pipeline.buffer(raster.values)),
          readFloatView(pipeline, raster.secondary)
        ]);
        expect(
          lowered[towerTarget],
          `lowered tower ray T ${loweredTransmittance[towerTarget]}`
        ).toBe(GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED);
        const lowerEast = -230;
        const lowerNorth = -210;
        pipeline.run({
          ...settings,
          observer: [lowerEast, lowerNorth, scene.groundElevation(lowerEast, lowerNorth) + 22]
        });
        if (raster.candidateOverflow !== viewshedStatus['candidateOverflow'])
          throw new Error('The viewshed display must consume the same loss status as its query.');
        // Maintainer decision of 2026-12-01 (item 7): projection culls have a separate count.
        const observerFrameStatus = pipeline.status['observer-frame'];
        const [requiredCount] = await readUintView(pipeline, observerFrameStatus['requiredCount']);
        expect(await readUintView(pipeline, observerFrameStatus['overflow'])).toEqual([
          Number(requiredCount > pipeline.capacities['observer-frame'])
        ]);
        const [precisionCullCount] = await readUintView(
          pipeline,
          observerFrameStatus['precisionCullCount']
        );
        expect(
          precisionCullCount,
          'grazing foothill projections report precision loss'
        ).toBeGreaterThan(0);
        expect(
          await readUintView(pipeline, raster.candidateOverflow),
          'a viewshed with candidate loss is rendered unresolved'
        ).toEqual([1]);
        const [replay, replayTransparency, replayCount] = await Promise.all([
          readIntegers(pipeline.buffer(raster.values)),
          readFloatView(pipeline, raster.secondary),
          readUintView(pipeline, viewshedStatus['visibleCount'])
        ]);
        // The foothill eye puts the lake beyond the right edge of the observer image.
        // The southwest cell stays in frame and its ray crosses foreground splats.
        expect(
          [replay[lake], replayTransparency[lake]],
          'lake cell after moving the observer'
        ).toEqual([GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE, 0]);
        expect(
          replay[southwest],
          `southwest foothill view T ${replayTransparency[southwest]}`
        ).toBe(GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED);
        expect(replayCount, 'moving the observer rewrites the visibility status').toEqual([
          replay.filter(code => code === GPU_SPLAT_VIEWSHED_STATUS_VISIBLE).length
        ]);
        break;
      }
      case 'lidar': {
        const points = expectedPoints(pipeline, 'lidar');
        const background = points.background;
        if (!background?.raster.secondary || !background.raster.secondaryValidity)
          throw new Error('Missing LiDAR relief and its validity.');
        const reliefGrid = getLabMapGrid(scene, TEST_RASTER);
        expect(background.grid, 'north-up extent for both relief and returns').toEqual(reliefGrid);
        const lakeColumn = Math.floor(
          (LAKE_TEST_POSITION[0] - reliefGrid.westEdge) / reliefGrid.cellSize
        );
        const lakeRow = Math.floor(
          (reliefGrid.northEdge - LAKE_TEST_POSITION[1]) / reliefGrid.cellSize
        );
        const lakePixel = lakeRow * reliefGrid.width + lakeColumn;
        const [reliefHeight, reliefValid] = await Promise.all([
          readFloatView(pipeline, background.raster.values),
          readUintView(pipeline, background.raster.secondaryValidity)
        ]);
        expect(reliefValid[lakePixel], 'scanner relief includes the lake').toBe(1);
        expect(Math.abs(reliefHeight[lakePixel] - LAKE_ELEVATION)).toBeLessThan(1.1);
        const [ranges, positions, flags] = await Promise.all([
          readFloatView(pipeline, points.values),
          readFloatView(pipeline, points.positions),
          readUintView(pipeline, points.validity)
        ]);
        const good = flags.flatMap((flag, index) => (flag ? [index] : []));
        expect(good.length, 'at least a few per cent of beams return').toBeGreaterThan(
          flags.length * 0.03
        );
        expect(
          flags.filter((_, index) => index % 12 === 11).every(flag => flag === 0),
          'upward channel returns nothing against open sky'
        ).toBe(true);
        expect(
          ranges.every((range, index) =>
            flags[index]
              ? Number.isFinite(range) && range >= settings.lidarMinimumRange
              : Number.isNaN(range)
          ),
          'range is finite only for a valid return'
        ).toBe(true);
        for (const index of good.filter((_, index) => index % 29 === 0)) {
          const position = positions.slice(3 * index, 3 * index + 3);
          const distance = Math.hypot(
            ...position.map((coordinate, axis) => coordinate - scene.station[axis])
          );
          expect(
            Math.abs(distance - ranges[index]),
            `beam ${index}: range ${ranges[index]}, position distance ${distance}`
          ).toBeLessThan(0.003);
        }
        expect(
          await readUintView(pipeline, pipeline.status['LiDAR']['firstReturnCount']),
          'scanner live return tally'
        ).toEqual([good.length]);

        if (!(device instanceof WebGPUDevice)) throw new Error('Expected a WebGPU device.');
        const canvas = document.createElement('canvas');
        canvas.width = 192;
        canvas.height = 144;
        let renderer: LabDisplay | undefined;
        try {
          await withLabValidation(
            device.handle,
            () => {
              renderer = new LabDisplay(device.handle, canvas);
              renderer.draw(
                pipeline,
                expectedRaster(pipeline, 'rgb'),
                points,
                getOrbitCamera(scene, TEST_RASTER, settings.orbit),
                0.5
              );
            },
            reason => {
              throw reason;
            }
          );
        } finally {
          renderer?.destroy();
        }

        const nearestReturn = good.reduce((nearest, index) =>
          ranges[index] < ranges[nearest] ? index : nearest
        );
        const higherMinimum = Math.ceil(ranges[nearestReturn]) + 1;
        pipeline.run({...settings, lidarMinimumRange: higherMinimum});
        await expectComplete(pipeline);
        const [replayRanges, replayFlags] = await Promise.all([
          readFloatView(pipeline, points.values),
          readUintView(pipeline, points.validity)
        ]);
        expect(
          replayFlags.every((flag, index) =>
            flag ? replayRanges[index] >= higherMinimum : Number.isNaN(replayRanges[index])
          ),
          'live minimum range rejects the old near return on the same graph'
        ).toBe(true);
        break;
      }
    }
  } finally {
    pipeline.destroy();
  }
}, 180_000);

it('matches the worked ray and rewrites per-frame thresholds on one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeWorkedScene();
  const pipeline = createLabPipeline(device, scene, TEST_RASTER, 'observation');
  const expected = getWorkedReference();
  const centre =
    Math.floor(TEST_RASTER.height / 2) * TEST_RASTER.width + Math.floor(TEST_RASTER.width / 2);
  const centreValue = async (view: GraphDataView) => (await readFloatView(pipeline, view))[centre];
  try {
    const settings = getDefaultLabSettings(scene);
    const referenceFrame = computeSplatFrameOnCPU(
      scene,
      getOrbitCamera(scene, TEST_RASTER, settings.orbit),
      {...TEST_RASTER, tileSize: LAB_TILE_SIZE}
    );
    // The projected circles of radii 34, 17 and 11 require 130 + 90 + 42 tiles.
    expect(referenceFrame.requiredCount).toBe(262);
    const frame = pipeline.status['orbit-frame'];
    const capacity = pipeline.capacities['orbit-frame'];
    expect(capacity, `worked frame capacity ${capacity}`).toBeGreaterThanOrEqual(
      referenceFrame.requiredCount
    );
    pipeline.run(settings);
    await expectComplete(pipeline);
    const [pairs, required] = await Promise.all([
      readUintView(pipeline, frame['count']),
      readUintView(pipeline, frame['requiredCount'])
    ]);
    expect([pairs, required], `worked frame pair counts with capacity ${capacity}`).toEqual([
      [referenceFrame.requiredCount],
      [referenceFrame.requiredCount]
    ]);
    const outputs = pipeline.probe;
    const [mean, median, opacity, dispersion] = await Promise.all([
      centreValue(outputs.expected.depth),
      centreValue(outputs.median.depth),
      centreValue(outputs.opacity),
      centreValue(outputs.dispersion)
    ]);
    // Raw opacities as weights give 6.71 m instead of 5.397 m. The tolerance covers float32
    // projection and population variance after the centred alpha crossings.
    expect(
      Math.abs(mean - expected.expected),
      `centre mean ${mean}, expected ${expected.expected}`
    ).toBeLessThan(2e-5);
    expect(median, `centre median ${median}`).toBe(6);
    expect(Math.abs(opacity - expected.opacity), `centre opacity ${opacity}`).toBeLessThan(2e-6);
    expect(
      Math.abs(dispersion - expected.dispersion),
      `centre dispersion ${dispersion}`
    ).toBeLessThan(2e-5);
    pipeline.run({...settings, firstSurfaceOpacity: 0.9});
    await expectComplete(pipeline);
    const [surface, surfaceValid] = await Promise.all([
      centreValue(outputs.firstSurface.depth),
      readUintView(pipeline, outputs.firstSurface.validity)
    ]);
    expect([surface, surfaceValid[centre]], '0.9 crossing moves to the third splat').toEqual([
      10, 1
    ]);

    pipeline.run({...settings, minimumOpacity: 0.99, firstSurfaceOpacity: 0.9});
    await expectComplete(pipeline);
    for (const [label, view] of [
      ['expected', outputs.expected.validity],
      ['median', outputs.median.validity],
      ['first surface', outputs.firstSurface.validity],
      ['dispersion', outputs.dispersionValidity],
      ['coverage', outputs.opacityValidity]
    ] as const) {
      expect((await readUintView(pipeline, view))[centre], `minimum opacity clears ${label}`).toBe(
        0
      );
    }
    expect(
      Math.abs((await centreValue(outputs.opacity)) - expected.opacity),
      'coverage retains accumulated opacity'
    ).toBeLessThan(2e-6);
    const sources = getProbeSources(
      pipeline,
      Math.floor(TEST_RASTER.width / 2),
      Math.floor(TEST_RASTER.height / 2)
    );
    const probe = getProbeValues(await readLabWords(device.handle, pipeline, sources));
    expect(probe, 'probe preserves raw opacity and clears invalid measurements').toEqual({
      opacity: await centreValue(outputs.opacity),
      opacityValid: false,
      expected: null,
      median: null,
      firstSurface: null,
      dispersion: null
    });
  } finally {
    pipeline.destroy();
  }
}, 60_000);

it('keeps the well-conditioned splat one metre below the observer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: LabScene = {
    kind: 'small',
    positions: Float32Array.of(0, 0, 9),
    scales: Float32Array.of(0.25, 0.25, 0.25),
    rotations: Float32Array.of(1, 0, 0, 0),
    opacities: Float32Array.of(0.9),
    colors: Float32Array.of(1, 1, 1, 1),
    semanticIds: Uint32Array.of(0),
    extent: {east: 0, north: 0, halfWidth: 3, bottom: 0, top: 12},
    station: [0, 0, 10],
    groundElevation: () => 0
  };
  const pipeline = createLabPipeline(device, scene, {width: 3, height: 3}, 'viewshed');
  try {
    pipeline.run(getDefaultLabSettings(scene));
    await expectComplete(pipeline);
    const image = expectedRaster(pipeline, 'viewshed');
    if (!image.secondary) throw new Error('Missing viewshed transmittance.');
    const [classes, transmission] = await Promise.all([
      readIntegers(pipeline.buffer(image.values)),
      readFloatView(pipeline, image.secondary)
    ]);
    expect(classes[4], `one-metre occluder centre T ${transmission[4]}`).toBe(
      GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED
    );
    // The splat lies on the exact centre ray and precedes the ground target. T = 1 − alpha.
    expect(
      Math.abs(transmission[4] - (1 - scene.opacities[0])),
      `one-metre occluder centre T ${transmission[4]}`
    ).toBeLessThan(2e-7);
  } finally {
    pipeline.destroy();
  }
}, 60_000);

function makeSingleWorkedSplat(): LabScene {
  return {
    ...makeWorkedScene(),
    positions: Float32Array.of(0, 3, 0),
    scales: Float32Array.of(2, 0.25, 1),
    rotations: Float32Array.of(1, 0, 0, 0),
    opacities: Float32Array.of(0.8),
    colors: Float32Array.of(0.9, 0.46, 0.33, 1),
    semanticIds: Uint32Array.of(1)
  };
}

const WORKED_CENTRE =
  Math.floor(TEST_RASTER.height / 2) * TEST_RASTER.width + Math.floor(TEST_RASTER.width / 2);

it('measures the normal and linearity of a known covariance and replays changed scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeSingleWorkedSplat();
  const settings = getDefaultLabSettings(scene);
  const normals = createLabPipeline(device, scene, TEST_RASTER, 'normals');
  try {
    normals.run(settings);
    await expectComplete(normals);
    const image = expectedRaster(normals, 'normals');
    if (!image.validity) throw new Error('Missing normal validity.');
    const [flags, values] = await Promise.all([
      readUintView(normals, image.validity),
      readFloatView(normals, image.values)
    ]);
    const direction = values.slice(3 * WORKED_CENTRE, 3 * WORKED_CENTRE + 3);
    expect(flags[WORKED_CENTRE], `centred normal ${direction}`).toBe(1);
    // With the eye at the origin, the identity-rotated shortest Y axis faces south.
    // 2e-6 allows float32 normalization and the roundoff in the centred camera.
    expect(
      Math.hypot(direction[0], direction[1] + 1, direction[2]),
      `centred normal ${direction}`
    ).toBeLessThan(2e-6);
  } finally {
    normals.destroy();
  }
  const anisotropy = createLabPipeline(device, scene, TEST_RASTER, 'anisotropy');
  try {
    const image = expectedRaster(anisotropy, 'anisotropy');
    if (!image.validity) throw new Error('Missing anisotropy validity.');
    for (const [scales, expected] of [
      [scene.scales, 0.5],
      [Float32Array.of(1, 1, 1), 0]
    ] as const) {
      anisotropy.buffer(anisotropy.scene.scales).write(scales);
      anisotropy.run(settings);
      await expectComplete(anisotropy);
      const [flags, values] = await Promise.all([
        readUintView(anisotropy, image.validity),
        readFloatView(anisotropy, image.values)
      ]);
      expect(flags[WORKED_CENTRE], `centred linearity validity for ${scales}`).toBe(1);
      const linearity = values[3 * WORKED_CENTRE];
      // Sorted scales give (2−1)/2 or (1−1)/1. Allow float32 blend normalization.
      expect(
        Math.abs(linearity - expected),
        `linearity ${linearity} at scales ${scales}`
      ).toBeLessThan(2e-6);
    }
  } finally {
    anisotropy.destroy();
  }
}, 60_000);

it('keeps centred geometry when its colour is missing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeWorkedScene();
  for (let row = 0; row < scene.opacities.length; row++) scene.colors[4 * row] = NaN;
  const pipeline = createLabPipeline(device, scene, TEST_RASTER, 'points');
  try {
    pipeline.run(getDefaultLabSettings(scene));
    await expectComplete(pipeline);
    const points = expectedPoints(pipeline, 'points');
    if (!points.colorValidity) throw new Error('The renderer needs the independent colour mask.');
    const [geometry, color, coordinates, rgb] = await Promise.all([
      readUintView(pipeline, points.validity),
      readUintView(pipeline, points.colorValidity),
      readFloatView(pipeline, points.positions),
      readFloatView(pipeline, points.values)
    ]);
    expect(
      [geometry[WORKED_CENTRE], color[WORKED_CENTRE]],
      'centre geometry and colour masks'
    ).toEqual([1, 0]);
    expect(
      coordinates.slice(3 * WORKED_CENTRE, 3 * WORKED_CENTRE + 3).every(Number.isFinite),
      'missing colour preserves finite geometry'
    ).toBe(true);
    expect(
      rgb.slice(4 * WORKED_CENTRE, 4 * WORKED_CENTRE + 4),
      'missing gathered colour is zero-filled'
    ).toEqual([0, 0, 0, 0]);
  } finally {
    pipeline.destroy();
  }
}, 60_000);

it('collects luma debug validation and native validation from the same device', async () => {
  const errors: string[] = [];
  const report = (error: unknown) => {
    errors.push(error instanceof Error ? error.message : String(error));
  };
  const device = await luma.createDevice(getLabDeviceOptions(true, report));
  if (!(device instanceof WebGPUDevice)) throw new Error('Expected a WebGPU device.');
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.COPY_DST});
  const tooLarge = Uint32Array.of(0, 0);
  try {
    await withLabValidation(device.handle, () => buffer.write(tooLarge), report);
    // The luma.gl inner validation scope handles this write before the native outer scope.
    await expect.poll(() => errors.find(message => message.includes('.write()'))).toBeDefined();
    await expect(
      withLabValidation(
        device.handle,
        () => device.handle.queue.writeBuffer(buffer.handle, 0, tooLarge),
        report
      )
    ).rejects.toThrow('WebGPU validation:');
  } finally {
    buffer.destroy();
    device.destroy();
  }
}, 60_000);
