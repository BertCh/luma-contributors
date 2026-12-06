// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUObjectBoxAxes,
  getGPUObjectBoxes3DParameterValues,
  GPUObjectBoxes3D,
  GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS,
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS,
  type GPUObjectBoxes3DProps
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createSeededRandom} from '../../utils/wgsl-module-harness';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BOX_CENTER,
  BOX_SIZE,
  BOX_YAW,
  FULL_PERCENTILE_RANGE,
  getBoxCorners,
  makeInteriorScene,
  makeScene,
  makeSeededAxisBoxes,
  TRIM_SETTINGS
} from './object-boxes-3d-fixtures';
import {fitReferenceBox, type Point} from './object-boxes-3d-reference';

function makeNodeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `object-box-test-${serial++}`, format, length);
  const props = {
    id: 'object-box-test',
    grid: {width: 16, height: 16},
    objectCount: 2,
    labels: view('uint32', 256),
    pointMap: view('float32x3', 256),
    validity: view('uint32', 256),
    output: {boxes: view('uint32', 2 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)}
  } satisfies GPUObjectBoxes3DProps;
  return {device, graph, view, props};
}

it('recovers hand-measured geometry and classifies image support with the exhaustive CPU oracle', () => {
  const scene = makeScene();
  const fits = Array.from({length: scene.objectCount}, (_, object) =>
    fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, object, TRIM_SETTINGS)
  );
  expect(fits.map(fit => fit.status)).toEqual([
    'ok',
    'partial',
    'tooFewPoints',
    'tooFewPoints',
    'degenerate',
    'partial'
  ]);
  expect(fits.map(fit => fit.supportPixelCount)).toEqual([165, 8, 0, 3, 8, 8]);
  expect(fits.map(fit => fit.touchesBorder)).toEqual([false, true, false, false, false, false]);
  expect(fits.map(fit => fit.invalidFractionExceeded)).toEqual([
    false,
    false,
    false,
    false,
    false,
    true
  ]);
  expect(fits[0].confidence).toBe(164 / 165);
  expect(fits[1].confidence).toBe(0.5);
  expect(fits[5].confidence).toBe(8 / 13);
  expect(fits[0].center).toBeDefined();
  expect(fits[0].size).toBeDefined();
  fits[0].center?.forEach((coordinate, axis) =>
    expect(coordinate).toBeCloseTo(BOX_CENTER[axis], 5)
  );
  fits[0].size?.forEach((extent, axis) => expect(extent).toBeCloseTo(BOX_SIZE[axis], 5));
  expect(fits[0].yaw).toBeCloseTo(BOX_YAW, 5);
  const untrimmed = fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, 0, {
    lowerPercentile: 0,
    upperPercentile: 1
  });
  expect(untrimmed.size?.[1]).toBeGreaterThan(100);
});

it('pins the literal v1 record ABI', () => {
  expect(GPU_OBJECT_BOX_RECORD_LAYOUT).toEqual({
    strideWords: 16,
    strideBytes: 64,
    center: 0,
    size: 3,
    yaw: 6,
    up: 7,
    supportPixelCount: 10,
    status: 11,
    confidence: 12,
    classId: 13,
    objectId: 14,
    flags: 15
  });
  expect(GPU_OBJECT_BOX_STATUS).toEqual({ok: 0, partial: 1, tooFewPoints: 2, degenerate: 3});
  expect(GPU_OBJECT_BOX_FLAGS).toEqual({
    touchesImageBorder: 1,
    invalidFractionExceeded: 2,
    upUnavailable: 4,
    candidateOverflow: 8,
    invalidParameters: 16,
    approximation: 32,
    uncertifiedGeometry: 64,
    invalidObjectIds: 2048,
    occupied: 4096
  });
});

it('decodes the axes with the stored v1 seed cutoff before normalizing the up vector', () => {
  const [heading, up, across] = getGPUObjectBoxAxes([0.9, -0.4, 0]);
  const length = Math.hypot(0.9, 0.4);
  expect(heading[0]).toBeCloseTo(0.4 / length, 14);
  expect(heading[1]).toBeCloseTo(0.9 / length, 14);
  expect(heading[2]).toBe(0);
  expect(up[0]).toBeCloseTo(0.9 / length, 14);
  expect(across[2]).toBeCloseTo(1, 14);
  const [quarterTurn] = getGPUObjectBoxAxes([0.9, -0.4, 0], Math.PI / 2);
  expect(quarterTurn[2]).toBeCloseTo(1, 14);
  const cutoff = Math.fround(0.9);
  const [atCutoff] = getGPUObjectBoxAxes([cutoff, -0.4, 0]);
  const [aboveCutoff] = getGPUObjectBoxAxes([cutoff + 2 ** -24, -0.4, 0]);
  expect(atCutoff[2]).toBe(0);
  expect(aboveCutoff[2]).toBe(1);
});

it('uses the reference heading for near squares and the true minimum area at micrometer scale', () => {
  const size: Point = [1, 1, 1 + 2 ** -22];
  const nearSquare = makeInteriorScene(getBoxCorners([0, 0, 0], size, 0, [0, -1, 0]));
  const squareFit = fitReferenceBox(
    nearSquare.grid,
    nearSquare.labels,
    nearSquare.pointMap,
    nearSquare.validity,
    0,
    FULL_PERCENTILE_RANGE
  );
  expect(squareFit.yaw).toBeCloseTo(0, 14);
  expect(squareFit.size).toEqual(size);

  const radius = Math.fround(5e-7);
  const corners: Point[] = [
    [radius, 0, 0],
    [0, 0, radius],
    [-radius, 0, 0],
    [0, 0, -radius]
  ];
  const raisedCorners: Point[] = corners.map(([horizontal, , depth]) => [horizontal, -1, depth]);
  const diamond = makeInteriorScene([...corners, ...raisedCorners]);
  const diamondFit = fitReferenceBox(
    diamond.grid,
    diamond.labels,
    diamond.pointMap,
    diamond.validity,
    0,
    {...FULL_PERCENTILE_RANGE, minimumExtent: 1e-8}
  );
  expect(diamondFit.size).toBeDefined();
  expect(diamondFit.size?.[0]).toBeCloseTo(Math.SQRT2 * radius, 17);
  expect(diamondFit.size?.[2]).toBeCloseTo(Math.SQRT2 * radius, 17);
  expect(diamondFit.yaw).toBeCloseTo(-Math.PI / 4, 14);
});

it('enforces layout, named limits, output ownership and up-source exclusivity at construction', () => {
  const {device, graph, view, props} = makeNodeFixture();
  try {
    const plane = {coefficients: view('float32x4', 1), validity: view('uint32', 1)};
    const refusals: [Partial<GPUObjectBoxes3DProps>, RegExp][] = [
      [{grid: undefined}, /^object-box-test grid must supply width and height/],
      [{grid: {width: 0, height: 16}}, /^object-box-test grid.width must be an integer/],
      [{grid: {width: 16, height: 0}}, /^object-box-test grid.height must be an integer/],
      [
        {grid: {width: GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS, height: 2}},
        /^object-box-test grid.width \* grid.height must be at most 2097152/
      ],
      [{objectCount: 0}, /^object-box-test objectCount must be an integer/],
      [{objectCount: 257}, /^object-box-test objectCount must be at most 256/],
      [{labels: view('uint32', 255)}, /^object-box-test labels must have 256 rows/],
      [
        {pointMap: view('float32', 256) as unknown as typeof props.pointMap},
        /^object-box-test pointMap must be packed, uint32-aligned float32x3 GPU data/
      ],
      [{validity: view('uint32', 257)}, /^object-box-test validity must have 256 rows/],
      [{classIds: view('uint32', 1)}, /^object-box-test classIds must have 2 rows/],
      [{objectIds: view('uint32', 1)}, /^object-box-test objectIds must have 2 rows/],
      [
        {labelEncoding: 'object-id'},
        /^object-box-test labelEncoding 'object-id' requires objectIds/
      ],
      [
        {labelEncoding: 'dense' as GPUObjectBoxes3DProps['labelEncoding']},
        /^object-box-test labelEncoding must be 'slot' or 'object-id'/
      ],
      [
        {plane: {...plane, coefficients: view('float32x4', 2)}},
        /^object-box-test plane.coefficients must have 1 rows/
      ],
      [
        {plane: {...plane, validity: view('uint32', 2)}},
        /^object-box-test plane.validity must have 1 rows/
      ],
      [{normals: view('float32x3', 255)}, /^object-box-test normals must have 256 rows/],
      [
        {plane, normals: view('float32x3', 256)},
        /^object-box-test plane and normals are mutually exclusive/
      ],
      [{parameters: view('float32', 7)}, /^object-box-test parameters must have 8 rows/],
      [{output: undefined}, /^object-box-test output must supply boxes/],
      [{output: {boxes: view('uint32', 31)}}, /^object-box-test output.boxes must have 32 rows/],
      [
        {
          output: {boxes: graph.createDataView(props.labels.buffer, {format: 'uint32', length: 32})}
        },
        /^object-box-test outputs must not share buffers with inputs/
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /^object-box-test spatialContext must be local planar with native metric and meter coordinates/
      ],
      [{up: [0, 0, 0]}, /^object-box-test up must have a component with magnitude at least/],
      [{up: [NaN, 1, 0]}, /^object-box-test up\[0\] must be a finite number/],
      [
        {up: [1, 0] as unknown as readonly [number, number, number]},
        /^object-box-test up must contain exactly three/
      ],
      [
        {lowerPercentile: -0.1},
        /^object-box-test lowerPercentile must be a finite number in \[0, 1\]/
      ],
      [
        {upperPercentile: 1.1},
        /^object-box-test upperPercentile must be a finite number in \[0, 1\]/
      ],
      [
        {lowerPercentile: 0.5, upperPercentile: 0.5 + Number.EPSILON},
        /^object-box-test upperPercentile must exceed lowerPercentile/
      ],
      [
        {invalidFractionThreshold: 2},
        /^object-box-test invalidFractionThreshold must be a finite number/
      ],
      [{minimumPointCount: 2}, /^object-box-test minimumPointCount must be an integer/],
      [{minimumExtent: 0}, /^object-box-test minimumExtent must be a finite number/]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => new GPUObjectBoxes3D({...props, ...overrides})).toThrow(message);
    }

    const anotherGraph = new GPUCommandGraph(device);
    const foreignLabels = createTransientView(anotherGraph, 'foreign-labels', 'uint32', 256);
    const foreign = new GPUObjectBoxes3D({...props, labels: foreignLabels});
    expect(() => foreign.getCommandNodes(graph)).toThrow(
      /^object-box-test views must belong to the target graph/
    );
  } finally {
    device.destroy();
  }
});

it('requires a new logical output prefix when reusing a two-object allocation for one object', () => {
  const {device, graph, props} = makeNodeFixture();
  try {
    expect(() => new GPUObjectBoxes3D(props)).not.toThrow();
    expect(() => new GPUObjectBoxes3D({...props, objectCount: 1})).toThrow(
      /^object-box-test output.boxes must have 16 rows/
    );
    const oneBox = graph.createDataView(props.output.boxes.buffer, {format: 'uint32', length: 16});
    expect(
      () => new GPUObjectBoxes3D({...props, objectCount: 1, output: {boxes: oneBox}})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('snapshots graph shape and ports, exposes a bounded declaration, and audits each WGSL variant', () => {
  const {device, graph, view, props} = makeNodeFixture();
  try {
    const contributor = new GPUObjectBoxes3D({
      ...props,
      labelEncoding: 'object-id',
      objectIds: view('uint32', 2),
      classIds: view('uint32', 2),
      normals: view('float32x3', 256),
      parameters: view('float32', 8)
    });
    props.grid.width = 1;
    props.objectCount = 13;
    props.output.boxes = view('uint32', 1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('object-box-test-classify-pixels')).toContain(
      'const IMAGE_WIDTH: u32 = 16u'
    );
    expect(sources.get('object-box-test-classify-pixels')).toContain(
      'const OBJECT_COUNT: u32 = 2u'
    );
    expect(sources.get('object-box-test-map-label-ids')).toContain('lowerBoundObjectIds');
    expect(sources.get('object-box-test-gravity-frame')).toContain('getObjectBoxAxes(up, 0.0)');
    expect(sources.get('object-box-test-retain-points')).toContain('atomicMin(&diagnostics');
    expect(sources.get('object-box-test-project-retained-points')).toContain(
      'readPoint(index) - origin'
    );
    expect(sources.get('object-box-test-tile-hulls')).toContain('upperBoundTileStarts');
    expect(sources.get('object-box-test-merge-hulls-0')).toContain('slot + TILE_SPAN >= slotCount');
    expect(sources.get('object-box-test-tile-hulls')).toContain('turn == 2');
    expect(sources.get('object-box-test-score-rectangles')).toContain('orientExactDeterminant');
    expect(sources.get('object-box-test-percentile-bounds')).toContain('exactFractionRanks');
    expect(sources.get('object-box-test-publish-boxes')).toContain('let diagnosticBase');
    expect(sources.get('object-box-test-publish-boxes')).toContain('exactFractionRanks');
    expect(sources.get('object-box-test-publish-boxes')).toContain('index * 16u');
    for (const {source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    expect(
      Array.from(
        getGPUObjectBoxes3DParameterValues({
          up: [1, 0, 0],
          lowerPercentile: 0.125,
          upperPercentile: 0.875,
          invalidFractionThreshold: 0.5,
          minimumPointCount: 3,
          minimumExtent: 0.25
        })
      )
    ).toEqual([1, 0, 0, 0.125, 0.875, 0.5, 3, 0.25]);
  } finally {
    device.destroy();
  }
});

it('declares a sort when the preferred analysis-owned scratch ID is preoccupied', () => {
  const {device, graph, props} = makeNodeFixture();
  try {
    const occupiedId = 'gpu-object-boxes-3d-internal-second-order-pass-0-sorted-keys';
    createTransientView(graph, occupiedId, 'uint32', 256);
    const contributor = new GPUObjectBoxes3D({...props, id: undefined});
    expect(() => graph.add(contributor)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('recovers the closed-form dimensions of 24 seeded asymmetric cuboids', () => {
  const scene = makeSeededAxisBoxes();
  scene.expected.forEach(({center, size}, object) => {
    const box = fitReferenceBox(
      scene.grid,
      scene.labels,
      scene.pointMap,
      scene.validity,
      object,
      FULL_PERCENTILE_RANGE
    );
    expect(box).toMatchObject({
      center,
      size,
      supportPixelCount: 8,
      status: 'ok'
    });
    expect(Math.abs(box.yaw ?? NaN)).toBe(0);
  });
});

it('decodes a seeded set of near-parallel heading axes against the analytic triple product', () => {
  const random = createSeededRandom(0x0b7cf5d4);
  for (let sample = 0; sample < 24; sample++) {
    const slope = (0.5 + random()) * (sample % 2 === 0 ? 1 : -1) * 2 ** -(9 + (sample % 10));
    const storedSlope = 2 * Math.fround(slope / 2);
    const [heading, up, across] = getGPUObjectBoxAxes([0.5, storedSlope / 2, 0]);
    const inverseLength = 1 / Math.hypot(1, storedSlope);
    const sign = Math.sign(storedSlope);
    const expected = [sign * storedSlope * inverseLength, -sign * inverseLength, 0];
    // Six float64 roundoffs cover the three cross products and normalizations.
    heading.forEach((component, axis) =>
      expect(Math.abs(component - expected[axis])).toBeLessThanOrEqual(
        6 * Number.EPSILON * Math.abs(expected[axis])
      )
    );
    expect(Math.abs(up[0] - inverseLength)).toBeLessThanOrEqual(2 * Number.EPSILON);
    expect(Math.abs(across[2] + sign)).toBeLessThanOrEqual(4 * Number.EPSILON);
  }
});

it('accepts the largest declared image and object count at construction', () => {
  const {device, view, props} = makeNodeFixture();
  try {
    const pixels = GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS;
    expect(
      () =>
        new GPUObjectBoxes3D({
          ...props,
          grid: {width: 2048, height: pixels / 2048},
          objectCount: 256,
          labels: view('uint32', pixels),
          pointMap: view('float32x3', pixels),
          validity: view('uint32', pixels),
          output: {boxes: view('uint32', 256 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords)}
        })
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});
