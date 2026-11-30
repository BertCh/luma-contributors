// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT,
  GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
  isSplatRowValid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it, vi} from 'vitest';
import {getOrbitCamera} from '../../../../examples/splat/analysis-lab/src/lab-camera';
import {getAnalysisRasterSize} from '../../../../examples/splat/analysis-lab/src/lab-controls';
import {LAB_LENS_IDS, LAB_LENSES} from '../../../../examples/splat/analysis-lab/src/lab-lenses';
import {
  createLabPipeline,
  getDefaultLabSettings,
  getLabFrameTileSize,
  LAB_MAXIMUM_RASTER_AXIS,
  LAB_TILE_SIZE
} from '../../../../examples/splat/analysis-lab/src/lab-pipeline';
import {
  getMountainElevation,
  LAB_LAND_COVER,
  LAKE_ELEVATION,
  LAKE_TEST_POSITION,
  makeMountainScene,
  type LabScene
} from '../../../../examples/splat/analysis-lab/src/lab-scene';
import {
  getWorkedReference,
  makeWorkedScene
} from '../../../../examples/splat/analysis-lab/src/lab-worked-example';
import {
  createLabHoverProbe,
  getProbeValues,
  LabOutOfMemoryError,
  presentWithLabFallback,
  withLabValidation
} from '../../../../examples/splat/analysis-lab/src/lab-runtime';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {computeSplatFrameOnCPU} from './reference/splat-reference';

function assertSceneRows(scene: LabScene): void {
  const rows = scene.opacities.length;
  expect(scene.positions.length).toBe(3 * rows);
  expect(scene.scales.length).toBe(3 * rows);
  expect(scene.rotations.length).toBe(4 * rows);
  expect(scene.colors.length).toBe(4 * rows);
  expect(scene.semanticIds.length).toBe(rows);
  let invalidRow = -1;
  let rotationError = 0;
  for (let row = 0; row < rows; row++) {
    const offset = 3 * row;
    const quaternionOffset = 4 * row;
    const position = [
      scene.positions[offset],
      scene.positions[offset + 1],
      scene.positions[offset + 2]
    ] as const;
    const scale = [
      scene.scales[offset],
      scene.scales[offset + 1],
      scene.scales[offset + 2]
    ] as const;
    const quaternion = [
      scene.rotations[quaternionOffset],
      scene.rotations[quaternionOffset + 1],
      scene.rotations[quaternionOffset + 2],
      scene.rotations[quaternionOffset + 3]
    ] as const;
    if (
      !isSplatRowValid(position, scale, quaternion, scene.opacities[row]) ||
      scene.opacities[row] <= 0 ||
      !scene.colors
        .subarray(quaternionOffset, quaternionOffset + 4)
        .every(value => value >= 0 && value <= 1)
    ) {
      invalidRow = row;
      break;
    }
    rotationError = Math.max(rotationError, Math.abs(1 - Math.hypot(...quaternion)));
  }
  expect(invalidRow, `${scene.kind}: first invalid row ${invalidRow}`).toBe(-1);
  expect(rotationError, `${scene.kind}: float32 normalized rotation error`).toBeLessThan(1e-7);
}

it.each([
  ['small', 20_000],
  ['default', 150_000]
] as const)('generates valid and deterministic %s scenes', (kind, approximateCount) => {
  const seed = 171;
  const scene = makeMountainScene(kind, seed);
  const duplicate = makeMountainScene(kind, seed);
  const different = makeMountainScene(kind, seed + 1);
  const rows = scene.opacities.length;
  expect(Math.abs(rows - approximateCount), `${kind}: scene row count ${rows}`).toBeLessThan(1500);
  expect(rows).toBeLessThan(GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT);
  expect(rows).toBeLessThan(GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS);
  assertSceneRows(scene);
  for (const key of [
    'positions',
    'scales',
    'rotations',
    'opacities',
    'colors',
    'semanticIds'
  ] as const) {
    expect(
      scene[key].every((value, index) => value === duplicate[key][index]),
      `seeded ${key}`
    ).toBe(true);
  }
  expect(different.positions[0]).not.toBe(scene.positions[0]);
  expect(new Set(scene.semanticIds)).toEqual(new Set(Object.values(LAB_LAND_COVER)));
  expect(getMountainElevation(...LAKE_TEST_POSITION)).toBe(LAKE_ELEVATION);
  expect(scene.station[2] - getMountainElevation(scene.station[0], scene.station[1])).toBe(29);
});

it('reproduces and rounds the three-splat ray from its independent float64 blend', () => {
  const worked = makeWorkedScene();
  assertSceneRows(worked);
  expect(Array.from(worked.positions)).toEqual([0, 3, 0, 0, 6, 0, 0, 10, 0]);
  const result = getWorkedReference();
  expect(result.expected.toFixed(2)).toBe('5.40');
  expect(result.median).toBe(6);
  expect(result.opacity).toBeCloseTo(0.9125, 15);
  expect(Math.round(result.opacity * 1000) / 10).toBe(91.3);
  expect(result.dispersion.toFixed(2)).toBe('2.03');
});

it('constructs every lens group against the public runtime graph and port contracts', () => {
  const device = createNullWebGPUDevice();
  const scene = makeWorkedScene();
  const size = {width: 49, height: 37};
  const {tileCount} = getSplatTileLayout(size.width, size.height, LAB_TILE_SIZE);
  const groups = new Set(LAB_LENS_IDS.map(lens => LAB_LENSES[lens].group));
  try {
    for (const group of groups) {
      const pipeline = createLabPipeline(device, scene, size, group);
      try {
        expect(
          pipeline.capacities['orbit-frame'],
          `${group}: a worked splat can touch every tile after zoom`
        ).toBe(scene.opacities.length * tileCount);
        for (const lens of LAB_LENS_IDS.filter(id => LAB_LENSES[id].group === group)) {
          expect(pipeline.images[lens], `declared ${lens} image`).toBeDefined();
        }
      } finally {
        pipeline.destroy();
      }
    }
  } finally {
    device.destroy();
  }
});

it('keeps the desktop orbit within its pair budget and reduces resolution on a small binding', () => {
  const display = {width: 1052, height: 565};
  const size = getAnalysisRasterSize(display, LAB_MAXIMUM_RASTER_AXIS, 128 * 1024 ** 2);
  expect(size).toEqual({width: 960, height: 516});
  const smaller = getAnalysisRasterSize(display, LAB_MAXIMUM_RASTER_AXIS, 4 * 1024 ** 2);
  expect(smaller.width).toBeLessThan(size.width);
  expect(smaller.width * smaller.height * 32).toBeLessThanOrEqual(4 * 1024 ** 2);

  const device = createNullWebGPUDevice();
  const scene = makeMountainScene('default');
  const pipeline = createLabPipeline(device, scene, size, 'observation');
  try {
    const camera = getOrbitCamera(scene, size, getDefaultLabSettings(scene).orbit);
    const frame = computeSplatFrameOnCPU(scene, camera, {
      ...size,
      tileSize: getLabFrameTileSize(size),
      pairCapacity: 0
    });
    expect(frame.requiredCount).toBeGreaterThan(scene.opacities.length);
    expect(frame.requiredCount).toBeLessThanOrEqual(pipeline.capacities['orbit-frame']);
  } finally {
    pipeline.destroy();
    device.destroy();
  }
});

it('retains allocation and validation diagnostics and retries the first frame once', async () => {
  const scopes: GPUErrorFilter[] = [];
  const scopeResults = [{message: 'allocation'}, {message: 'invalid buffer'}, null, null];
  const native = {
    pushErrorScope: (scope: GPUErrorFilter) => {
      scopes.push(scope);
    },
    popErrorScope: async () => scopeResults.shift() ?? null
  };
  const messages: string[] = [];
  const report = (reason: unknown) => {
    messages.push(reason instanceof Error ? reason.message : String(reason));
  };
  const scenes: string[] = [];
  let scene = 'default';
  await presentWithLabFallback(
    () =>
      withLabValidation(
        native,
        () => {
          scenes.push(scene);
        },
        report
      ),
    error => {
      expect(error).toBeInstanceOf(LabOutOfMemoryError);
      report(error);
      scene = 'small';
    }
  );
  expect(scenes).toEqual(['default', 'small']);
  expect(scopes).toEqual(['validation', 'out-of-memory', 'validation', 'out-of-memory']);
  expect(messages).toEqual(['WebGPU validation: invalid buffer', 'allocation']);
});

it('reports the raw opacity and its independent coverage validity', () => {
  const data = new DataView(new ArrayBuffer(10 * 4));
  data.setFloat32(8, 0.9125, true);
  expect(getProbeValues(data)).toEqual({
    expected: null,
    median: null,
    firstSurface: null,
    dispersion: null,
    opacity: Math.fround(0.9125),
    opacityValid: false
  });
  data.setUint32(36, 1, true);
  expect(getProbeValues(data).opacityValid).toBe(true);
});

it('samples the trailing hover pixel and refreshes it after a stationary frame replay', async () => {
  vi.useFakeTimers({toFake: ['performance', 'setTimeout', 'clearTimeout']});
  try {
    const samples: [number, number, number][] = [];
    const published: ((typeof samples)[number] | undefined)[] = [];
    let frame = 1;
    let finishRead: (() => void) | undefined;
    const hover = createLabHoverProbe(
      async ([column, row]) => {
        const sample: (typeof samples)[number] = [column, row, frame];
        samples.push(sample);
        if (samples.length === 1)
          await new Promise<void>(resolve => {
            finishRead = resolve;
          });
        return sample;
      },
      result => {
        published.push(result);
      },
      error => {
        throw error;
      }
    );
    hover.move([24, 18]);
    await vi.advanceTimersByTimeAsync(30);
    hover.move([25, 18]);
    await vi.advanceTimersByTimeAsync(40);
    finishRead?.();
    await vi.advanceTimersByTimeAsync(39);
    expect(samples).toEqual([[24, 18, 1]]);
    await vi.advanceTimersByTimeAsync(1);
    expect(samples).toEqual([
      [24, 18, 1],
      [25, 18, 1]
    ]);
    expect(published).toEqual([[25, 18, 1]]);
    frame = 2;
    hover.refresh();
    expect(published.at(-1)).toBeUndefined();
    await vi.advanceTimersByTimeAsync(110);
    expect(published.at(-1)).toEqual([25, 18, 2]);
    hover.move();
    expect(published.at(-1)).toBeUndefined();
  } finally {
    vi.useRealTimers();
  }
});
