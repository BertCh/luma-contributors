// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUImageHeightSurface,
  type GPUImageHeightSurfaceProps
} from '../../../src/raster-analysis/image-height-surface/gpu-image-height-surface';
import {
  getGPUImageHeightSurfaceControlParameterValues,
  GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS,
  resolveHeightControlProps
} from '../../../src/raster-analysis/image-height-surface/image-height-control-parameters';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BACKUP_CONTROL_CASE,
  FAR_PLANE_CONTROL_CASE,
  makeCornerControlCase,
  POOLED_CONTROL_CASE,
  UNEVEN_TILE_CONTROL_CASE
} from './image-height-control-edge-fixtures';
import {
  computeHeightControlReference,
  computePackedHeightControls,
  EXPECTED_HEIGHT_CONTROL_PAIRS,
  fitReferenceControls,
  getGroundControlIntersection,
  getHeightControlTile,
  getPackedGroundControlIntersection,
  HEIGHT_CONTROL_SCENE,
  HEIGHT_CONTROL_TILES,
  MISSING_HEIGHT_CONTROL,
  selectReferenceControls
} from './image-height-control-reference';

it('separates a hidden ground intersection, competing controls and a raised canopy', () => {
  // Pixel 1 reaches the hidden cell [row 1, column 0] at z-depth 10, but entered a higher
  // ridge at z-depth 20/3, before the near plane. Its depth agrees with the affine fit.
  expect(getGroundControlIntersection(1, 512)).toEqual({kind: 'blocked', cell: 1});
  expect(getGroundControlIntersection(8, 512)).toEqual({
    kind: 'ground',
    cell: 14,
    cameraDepth: 13.75
  });
  expect(getGroundControlIntersection(10, 512)).toEqual({
    kind: 'ground',
    cell: 16,
    cameraDepth: 16.25
  });
  const expected = computeHeightControlReference();
  // Cut the two candidates in cell 11 by pixel index, and the two in cell 12 by confidence.
  expect(expected.candidates.map(({pixel}) => pixel)).toEqual([3, 6, 7, 10]);
  expect(expected.anchors.filter(word => word !== MISSING_HEIGHT_CONTROL)).toEqual(
    EXPECTED_HEIGHT_CONTROL_PAIRS
  );
  expect(expected.complete).toBe(1);
  expect(expected.approximation).toBe(1);
  expect(expected.unresolvedCount).toBe(0);
  // The predictor gives the canopy z-depth 9. At z = 12 - 0.8 * 9 its height above DEM 1 is 3.8.
  expect(expected.heights[14]).toBeCloseTo(3.8, 5);
  expect(expected.heights[12]).toBeCloseTo(0, 5);
  expect(expected.heights[0]).toBeNaN();
  const limited = computeHeightControlReference({maximumSteps: 4});
  expect(limited.unresolvedCount).toBe(1); // The visible outlier needs five cell visits.
  expect(limited.anchors).toEqual(expected.anchors);
  expect(limited.heights).toEqual(expected.heights);
  expect(limited.complete).toBe(0);
  expect(limited.approximation).toBe(1);
  const empty = computeHeightControlReference({minimumConfidence: 1});
  expect(empty.anchors.every(word => word === MISSING_HEIGHT_CONTROL)).toBe(true);
  expect(empty.heights.every(Number.isNaN)).toBe(true);
  expect(empty.unresolvedCount).toBe(0);
  expect(empty.complete).toBe(0);
  expect(empty.approximation).toBe(0);
});

it('recognizes a consensus supported by the pooled fit even when every observed pair misses', () => {
  const inverseDepths = [0.1, 0.113, 0.12];
  const controls = inverseDepths.map((inverseDepth, index) => ({
    tile: index,
    pixel: index,
    cell: index,
    cameraDepth: 1 / inverseDepth,
    prediction: index
  }));
  expect(Math.abs(0.126 / 0.12 - 1)).toBeGreaterThan(0.02);
  expect(Math.abs(0.11 / 0.113 - 1)).toBeGreaterThan(0.02);
  expect(Math.abs(0.106 / 0.1 - 1)).toBeGreaterThan(0.02);
  const fitted = fitReferenceControls(controls);
  expect(fitted.slope).toBeCloseTo(0.01, 13);
  expect(fitted.intercept).toBeCloseTo(0.101, 13);
  expect(
    selectReferenceControls(
      controls.map(control => [control]),
      0.02
    )
  ).toEqual(controls);
  const {scene, inputs, tileShape} = POOLED_CONTROL_CASE;
  expect(computePackedHeightControls(scene, inputs, tileShape).anchors).toEqual(
    Uint32Array.of(0, 0, 1, 1, 2, 2)
  );
});

it('prefers the earlier hypothesis when equal support and quality bins leave a tie', () => {
  const predictions = [0, 0, 1, 2];
  const inverseDepths = [0.095, 0.105, 0.200000001, 0.3];
  const tiles = inverseDepths.map((inverseDepth, index) => [
    {
      tile: index,
      pixel: index,
      cell: index,
      cameraDepth: 1 / inverseDepth,
      prediction: predictions[index]
    }
  ]);
  const firstError = (0.1975 / inverseDepths[2] - 1) ** 2;
  const secondError = (0.2025 / inverseDepths[2] - 1) ** 2;
  expect(secondError).toBeLessThan(firstError);
  expect(Math.floor(65535 * (1 - firstError / (3 * 0.02 ** 2)))).toBe(57001);
  expect(Math.floor(65535 * (1 - secondError / (3 * 0.02 ** 2)))).toBe(57001);
  expect(selectReferenceControls(tiles, 0.02).map(control => control.tile)).toEqual([0, 2, 3]);
});

it('uses a backup inlier and assigns competing cells in a non-divisible terrain grid to one tile', () => {
  const backup = computePackedHeightControls(
    BACKUP_CONTROL_CASE.scene,
    BACKUP_CONTROL_CASE.inputs,
    BACKUP_CONTROL_CASE.tileShape
  );
  expect(backup.candidates.map(control => control.pixel)).toEqual([1, 6, 14]);
  expect(backup.anchors).toEqual(Uint32Array.of(0, 0, 6, 1, 14, 2));
  const {scene, inputs, tileShape} = UNEVEN_TILE_CONTROL_CASE;
  expect(getHeightControlTile(scene.grid, tileShape, 13)).toBe(3);
  expect(getHeightControlTile(scene.grid, tileShape, 14)).toBe(3);
  expect(getPackedGroundControlIntersection(scene, 6, 512)).toEqual({
    kind: 'ground',
    cell: 13,
    cameraDepth: 1.625
  });
  expect(getPackedGroundControlIntersection(scene, 7, 512)).toEqual({
    kind: 'ground',
    cell: 14,
    cameraDepth: 1.375
  });
  expect(computePackedHeightControls(scene, inputs, tileShape).anchors).toEqual(
    Uint32Array.of(0, 0, 2, 3, MISSING_HEIGHT_CONTROL, MISSING_HEIGHT_CONTROL, 7, 14)
  );
});

it('distinguishes the hidden corner interval from the included far endpoint in float64', () => {
  const firstColumnDepth = 1 - (0.25 + 2 ** -25);
  expect(firstColumnDepth).toBeLessThan(0.75);
  expect(Math.fround(firstColumnDepth)).toBe(0.75);
  expect(getPackedGroundControlIntersection(makeCornerControlCase(false).scene, 0, 512)).toEqual({
    kind: 'blocked',
    cell: 1
  });
  expect(getPackedGroundControlIntersection(makeCornerControlCase(true).scene, 0, 512)).toEqual({
    kind: 'unresolved'
  });
  const {scene, inputs, tileShape} = FAR_PLANE_CONTROL_CASE;
  expect(getPackedGroundControlIntersection(scene, 0, 512)).toEqual({
    kind: 'ground',
    cell: 1,
    cameraDepth: 1
  });
  const {candidates} = computePackedHeightControls(scene, inputs, tileShape);
  expect(candidates.map(({cell, cameraDepth}) => [cell, cameraDepth])).toEqual([
    [1, 1],
    [2, 0.25],
    [4, 0.25],
    [25, 1]
  ]);
  expect(fitReferenceControls(candidates)).toEqual({slope: 1, intercept: 0});
});

it.each([
  {minimumConfidence: NaN},
  {minimumConfidence: 1.01},
  {relativeDepthTolerance: 0.6}
])('clears the oracle when thresholds are invalid on replay (%j)', thresholds => {
  const result = computeHeightControlReference(thresholds);
  expect(result.complete).toBe(0);
  expect(result.unresolvedCount).toBe(0);
  expect(result.anchors.every(word => word === MISSING_HEIGHT_CONTROL)).toBe(true);
  expect(result.heights.every(Number.isNaN)).toBe(true);
});

function createConstructionFixture() {
  const context = createKernelAuditContext('image-height-control');
  const {view} = context;
  const {grid, imageGrid} = HEIGHT_CONTROL_SCENE;
  const pixelCount = imageGrid.width * imageGrid.height;
  const cellCount = grid.width * grid.height;
  const band = (id: string, length: number) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', length)},
    validity: view('uint32', length)
  });
  const props = {
    mode: 'oblique',
    depthKind: 'relative-inverse-z',
    grid: {...grid},
    imageGrid: {...imageGrid},
    terrain: band('terrain', cellCount),
    depth: band('depth', pixelCount),
    parameters: view('float32', 16),
    inputComplete: view('uint32', 1),
    groundControls: {
      ...HEIGHT_CONTROL_TILES,
      maximumSteps: 4,
      mask: view('uint32', pixelCount),
      confidence: view('float32', pixelCount),
      parameters: view('float32', 2),
      output: {anchors: view('uint32x2', cellCount), status: {unresolvedCount: view('uint32', 1)}}
    },
    output: {
      heights: view('float32', cellCount),
      validity: view('uint32', cellCount),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPUImageHeightSurfaceProps;
  return {context, props};
}

it('validates discovery routes, shape, view types and output ownership at construction', () => {
  const {context, props} = createConstructionFixture();
  const {view, device} = context;
  const controls = props.groundControls;
  const refusal = (candidate: unknown, message: RegExp) =>
    expect(() => new GPUImageHeightSurface(candidate as GPUImageHeightSurfaceProps)).toThrow(
      new RegExp(`^gpu-image-height-surface ${message.source}`)
    );
  const refuseControls = (candidate: unknown, message: RegExp) =>
    refusal({...props, groundControls: candidate}, message);
  try {
    refusal(
      {...props, mode: 'nadir', prediction: props.terrain},
      /groundControls is supported only/
    );
    refusal({...props, depthKind: 'metric-z'}, /groundControls is supported only/);
    refusal(
      {...props, anchors: controls.output.anchors},
      /groundControls and anchors are mutually exclusive/
    );
    refuseControls(undefined, /anchors must supply 2 to 32/);
    refuseControls(null, /groundControls must supply mask/);
    refuseControls(false, /groundControls must supply mask.*in an object/);
    refuseControls(
      {...controls, tileColumns: 10},
      /groundControls\.tileColumns must be an integer in \[1, 9\]/
    );
    refuseControls(
      {...controls, tileRows: 0},
      /groundControls\.tileRows must be an integer in \[1, 3\]/
    );
    refuseControls(
      {...controls, tileColumns: 2, tileRows: 1},
      /groundControls\.tileColumns \* tileRows must be an integer in \[3, 32\]/
    );
    refusal(
      {
        ...props,
        grid: {...props.grid, width: 11},
        terrain: {
          ...props.terrain,
          storage: {kind: 'buffer', values: view('float32', 33)},
          validity: view('uint32', 33)
        },
        output: {...props.output, heights: view('float32', 33), validity: view('uint32', 33)},
        groundControls: {...controls, tileColumns: 11}
      },
      /groundControls\.tileColumns \* tileRows must be an integer in \[3, 32\]/
    );
    for (const maximumSteps of [0, GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_CONTROL_STEPS + 1]) {
      refuseControls(
        {...controls, maximumSteps},
        /groundControls\.maximumSteps must be an integer in \[1, 4096\]/
      );
    }
    expect(() =>
      resolveHeightControlProps('gpu-image-height-surface', controls, props.grid, 2 ** 31)
    ).toThrow(/^gpu-image-height-surface groundControls imageGrid pixel count/);
    refuseControls({...controls, mask: view('float32', 15)}, /groundControls\.mask must be packed/);
    refuseControls(
      {...controls, mask: view('uint32', 14)},
      /groundControls\.mask must have 15 rows/
    );
    refuseControls(
      {...controls, confidence: view('uint32', 15)},
      /groundControls\.confidence must be packed/
    );
    refuseControls(
      {...controls, confidence: view('float32', 14)},
      /groundControls\.confidence must have 15 rows/
    );
    refuseControls(
      {...controls, parameters: view('uint32', 2)},
      /groundControls\.parameters must be packed/
    );
    refuseControls(
      {...controls, parameters: view('float32', 1)},
      /groundControls\.parameters must have 2 rows/
    );
    refuseControls(
      {...controls, output: null},
      /groundControls\.output must supply anchors and status/
    );
    refuseControls(
      {...controls, output: 1},
      /groundControls\.output must supply anchors and status in an object/
    );
    const refuseOutput = (output: unknown, message: RegExp) =>
      refuseControls({...controls, output}, message);
    refuseOutput(
      {...controls.output, anchors: view('uint32', 27)},
      /groundControls\.output\.anchors must be packed/
    );
    refuseOutput(
      {...controls.output, anchors: view('uint32x2', 26)},
      /groundControls\.output\.anchors must have 27 rows/
    );
    refuseOutput(
      {...controls.output, status: null},
      /groundControls\.output\.status must supply unresolvedCount/
    );
    refuseOutput(
      {...controls.output, status: 'invalid'},
      /groundControls\.output\.status must supply unresolvedCount in an object/
    );
    refuseOutput(
      {...controls.output, status: {unresolvedCount: view('float32', 1)}},
      /groundControls\.output\.status\.unresolvedCount must be packed/
    );
    refuseOutput(
      {...controls.output, status: {unresolvedCount: view('uint32', 2)}},
      /groundControls\.output\.status\.unresolvedCount must have 1 rows/
    );
    refuseOutput(
      {...controls.output, status: {...controls.output.status, complete: view('uint32', 1)}},
      /groundControls\.output\.status\.complete has no writer/
    );
    refuseOutput(
      {...controls.output, status: {unresolvedCount: props.output.status.complete}},
      /.*logical byte ranges must not overlap/
    );
    expect(() => getGPUImageHeightSurfaceControlParameterValues({minimumConfidence: 1.1})).toThrow(
      /^gpu-image-height-surface groundControls\.minimumConfidence must be a finite number in \[0, 1\]/
    );
    expect(() =>
      getGPUImageHeightSurfaceControlParameterValues({relativeDepthTolerance: 0})
    ).toThrow(
      /^gpu-image-height-surface groundControls\.relativeDepthTolerance must be a finite number/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the discovery topology and keeps confidence, pixel and visibility passes ordered', () => {
  const {context, props} = createConstructionFixture();
  const {view, graph, device} = context;
  try {
    const contributor = new GPUImageHeightSurface(props);
    props.groundControls.tileRows = 1;
    props.groundControls.maximumSteps = 1;
    props.groundControls.output.anchors = view('uint32x2', 1);
    props.groundControls.output.status.unresolvedCount = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    const kernel = (stage: string) => {
      const node = nodes.find(candidate => candidate.id === `${contributor.id}-${stage}`);
      expect(node, stage).toBeDefined();
      return getGPUCommandNodeKernelSources([node!])[0].source;
    };
    const trace = kernel('trace');
    expect(trace).toContain('MAXIMUM_CONTROL_STEPS = 4u');
    expect(trace).toContain('TILE_COUNT = 27u');
    expect(trace).toContain('atomicMax(&tileSelection');
    expect(kernel('select')).toContain('atomicMin(&tileSelection');
    expect(kernel('score')).toContain('<< 27u');
    expect(kernel('score')).toContain('quality << 11u');
    expect(kernel('fit-primary')).toContain('let predictionSpan');
    expect(kernel('refit')).toContain('let requiredCount = max(MINIMUM_CONTROLS');
    expect(kernel('publish')).toContain('unresolvedCount[unresolvedCountOffset] == 0u');
    for (const stage of [
      'prepare',
      'eligibility',
      'trace',
      'select',
      'backup-score',
      'backup-select',
      'gather',
      'fit-primary',
      'score',
      'refit',
      'publish'
    ]) {
      expect(getStorageBindingCount(kernel(stage))).toBeLessThanOrEqual(8);
    }
    const traceIndex = nodes.findIndex(node => node.id === `${contributor.id}-trace`);
    const selectIndex = nodes.findIndex(node => node.id === `${contributor.id}-select`);
    expect(traceIndex).toBeLessThan(selectIndex);
  } finally {
    device.destroy();
  }
});

it.each([
  {pixels: 256, tiles: 11, expected: 20},
  {pixels: 257, tiles: 11, expected: 21},
  {pixels: 256, tiles: 12, expected: 21},
  {pixels: 256, tiles: 16, expected: 21},
  {pixels: 257, tiles: 17, expected: 22}
])('budgets $expected nodes for $pixels pixels and $tiles tiles including both normalization paths', ({
  pixels,
  tiles,
  expected
}) => {
  const {context, props} = createConstructionFixture();
  const {view, graph, device} = context;
  try {
    const surface = new GPUImageHeightSurface({
      ...props,
      grid: {...props.grid, width: 17, height: 1},
      imageGrid: {width: pixels, height: 1},
      terrain: {
        ...props.terrain,
        storage: {kind: 'buffer', values: view('float32', 17)},
        validity: undefined
      },
      depth: {
        ...props.depth,
        storage: {kind: 'buffer', values: view('float32', pixels)},
        validity: view('uint32', pixels),
        calibration: view('float32', 3)
      },
      output: {...props.output, heights: view('float32', 17), validity: view('uint32', 17)},
      groundControls: {
        ...props.groundControls,
        tileColumns: tiles,
        tileRows: 1,
        mask: view('uint32', pixels),
        confidence: view('float32', pixels),
        output: {...props.groundControls.output, anchors: view('uint32x2', tiles)}
      }
    });
    expect(surface.estimatedCommandNodeCount).toBe(expected);
    const nodes = surface.getCommandNodes(graph);
    expect(nodes).toHaveLength(expected);
    expect(nodes.some(node => node.id.endsWith('-sum-unresolved-level-1'))).toBe(pixels > 256);
    // With two candidates per tile, the pooled seed and triangular pair table cross at 11/12 tiles.
    expect(nodes.some(node => node.id.endsWith('-max-hypothesis-level-1'))).toBe(tiles >= 12);
  } finally {
    device.destroy();
  }
});
