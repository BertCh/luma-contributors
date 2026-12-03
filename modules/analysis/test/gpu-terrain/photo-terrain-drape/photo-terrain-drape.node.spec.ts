// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../../src/analysis-core/contracts/earth';
import {GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import {
  GPUPhotoTerrainDrape,
  type GPUPhotoTerrainDrapeProps
} from '../../../src/gpu-terrain/photo-terrain-drape/gpu-photo-terrain-drape';
import {
  getGPUPhotoTerrainDrapeParameterValues,
  GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH,
  type GPUPhotoTerrainDrapeSettings
} from '../../../src/gpu-terrain/photo-terrain-drape/photo-terrain-drape-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computePhotoTerrainDrapeOnCPU,
  getPhotoDrapePairConstraints,
  getPhotoDrapeVisibility
} from './photo-terrain-drape-oracle';
import {
  CLOSE_GROUND_CELL,
  createAnisotropicAffineScene,
  createCloseGroundScene,
  createConflictingGainScene,
  createCurvedScene,
  createNearHorizonScene,
  createGainScene,
  createPercentageCloserScene,
  createRidgeScene,
  createSlopedColorScene,
  RIDGE_FRONT_CELL,
  RIDGE_VALLEY_CELL
} from './photo-terrain-drape-scenes';

const CONTRIBUTOR = 'GPUPhotoTerrainDrape';

it('rejects the nearer photo behind a real DEM ridge and leaves the front slope covered', () => {
  const scene = createRidgeScene();
  const firstPhoto = scene.photos[0];
  const centerPixel = 6 * firstPhoto.imageWidth + 6;
  expect(firstPhoto.range[centerPixel]).toBeLessThan(Math.hypot(4, 2));
  const firstOnly = computePhotoTerrainDrapeOnCPU({...scene, photos: [firstPhoto]});
  expect(firstOnly.photoIndex[RIDGE_FRONT_CELL]).toBe(0);
  expect(firstOnly.validity[RIDGE_VALLEY_CELL]).toBe(0);
  expect(firstOnly.photoIndex[RIDGE_VALLEY_CELL]).toBe(0xffffffff);
  expect(firstOnly.viewAngle[RIDGE_VALLEY_CELL]).toBeNaN();
  const both = computePhotoTerrainDrapeOnCPU(scene);
  expect(both.photoIndex[RIDGE_VALLEY_CELL]).toBe(1);
  expect(both.color[4 * RIDGE_VALLEY_CELL + 2]).toBeCloseTo(0.7, 6);
  expect(both.viewAngle[RIDGE_VALLEY_CELL]).toBe(0);
  expect(both.groundSamplingDistance[RIDGE_VALLEY_CELL]).toBe(1);
  const transparentRanges = new Float32Array(firstPhoto.range.length).fill(Infinity);
  const unknown = computePhotoTerrainDrapeOnCPU({
    ...scene,
    photos: [{...firstPhoto, range: transparentRanges}]
  });
  expect(unknown.validity.some(Boolean)).toBe(false);
});

it('recovers exposure, separates chromaticity and propagates constraints across a chain', () => {
  const scene = createGainScene();
  const output = computePhotoTerrainDrapeOnCPU(scene);
  expect(Array.from(output.exposureGain)).toEqual([
    expect.closeTo(1.25, 2),
    expect.closeTo(0.8, 2),
    expect.closeTo(1, 2),
    1
  ]);
  const expectedBalance = [0.8, 1, 1.25, 1.25, 1, 0.8, 1, 1, 1, 1, 1, 1];
  for (const [index, value] of output.whiteBalanceGain.entries()) {
    expect(value).toBeCloseTo(expectedBalance[index], 2);
  }
  expect(output.photoIndex[144]).toBe(0);
  expect(Array.from(output.color.subarray(4 * 144, 4 * 144 + 4))).toEqual([
    expect.closeTo(0.3, 2),
    expect.closeTo(0.4, 2),
    expect.closeTo(0.28, 2),
    1
  ]);
  expect(Array.from(output.validity.subarray(0, 3))).toEqual([0, 0, 1]);
});

it('compares strided depths before weighting the 2×2 vote and denies an uncertified photo', () => {
  const scene = createPercentageCloserScene();
  const photo = scene.photos[0];
  expect(getPhotoDrapeVisibility(photo, [2, 3], 10, 0.05, 0.001, true)).toBe(0.75 * 0.25);
  expect(getPhotoDrapeVisibility(photo, [2, 3], 10, 0.05, 0.001, false)).toBe(0);
  const voted = computePhotoTerrainDrapeOnCPU(scene);
  expect(voted.validity[4]).toBe(1);
  expect(
    computePhotoTerrainDrapeOnCPU({...scene, settings: {minimumVisibility: 0.2}}).validity[4]
  ).toBe(0);
  expect(computePhotoTerrainDrapeOnCPU({...scene, visibility: 'nearest'}).validity[4]).toBe(0);
  const suppressed = computePhotoTerrainDrapeOnCPU({
    ...scene,
    photos: [{...photo, rangeComplete: 0}]
  });
  expect(suppressed.complete).toBe(0);
  expect(suppressed.validity.some(Boolean)).toBe(false);
  expect(Array.from(suppressed.exposureGain)).toEqual([1]);
});

it('uses the apparent camera ray and the physical chord for curved range images', () => {
  const scene = createCurvedScene();
  const photo = scene.photos[0];
  const result = computePhotoTerrainDrapeOnCPU(scene);
  expect(result.validity[4]).toBe(1);
  expect(result.viewAngle[4]).toBeGreaterThan(1.4);
  expect(result.groundSamplingDistance[4]).toBeGreaterThan(20);
  expect(
    computePhotoTerrainDrapeOnCPU({
      ...scene,
      photos: [{...photo, camera: {...photo.camera, earthCurvature: false}}]
    }).validity[4]
  ).toBe(0);
});

it.each([
  ['depthBias', -1, 'depthBias must be a finite number in [0, Infinity]'],
  ['relativeDepthBias', 2, 'relativeDepthBias must be a finite number in [0, 1]'],
  ['slopeBiasScale', -1, 'slopeBiasScale must be a finite number in [0, 1]'],
  ['minimumVisibility', 0, 'minimumVisibility must be a finite number in'],
  ['gainRegularization', -1, 'gainRegularization must be a finite number in'],
  ['minimumGainColor', 0, 'minimumGainColor must be a finite number in'],
  ['maximumGainColor', 0.01, 'maximumGainColor must be a finite number in']
] as const)('rejects a parameter outside its packed range (%s)', (name, value, message) => {
  expect(() =>
    getGPUPhotoTerrainDrapeParameterValues({[name]: value}, createRidgeScene().grid)
  ).toThrow(`${CONTRIBUTOR} ${message}`);
});

function makeGraphContext(width = 3, height = 2, photoCount = 2) {
  const cellCount = width * height;
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let resourceCount = 0;
  const view = <Format extends 'float32' | 'uint32' | 'float32x3' | 'float32x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `test-resource-${resourceCount++}`, format, length);
  const grid = {
    width,
    height,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'point'
  } as const;
  const photo = {
    imageWidth: 2,
    imageHeight: 2,
    pixels: view('float32x4', 4),
    range: view('float32', 4),
    cameraParameters: view('float32', GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH),
    rangeComplete: view('uint32', 1)
  };
  const props = {
    grid,
    elevation: {
      id: 'dem',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)}
    },
    photos: Array.from({length: photoCount}, () => ({...photo})),
    overlapPairs: 'all',
    visibility: 'percentage-closer',
    parameters: view('float32', GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH),
    output: {
      color: view('float32x4', cellCount),
      photoIndex: view('uint32', cellCount),
      viewAngle: view('float32', cellCount),
      groundSamplingDistance: view('float32', cellCount),
      validity: view('uint32', cellCount),
      exposureGain: view('float32', photoCount),
      whiteBalanceGain: view('float32x3', photoCount),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  } satisfies GPUPhotoTerrainDrapeProps;
  return {device, graph, props, view};
}

type GraphContext = ReturnType<typeof makeGraphContext>;

it.each([
  [
    'empty photos',
    ({props}: GraphContext) => ({...props, photos: []}),
    'photos must contain at least one'
  ],
  [
    'nonplanar coordinates',
    ({props}: GraphContext) => ({
      ...props,
      spatialContext: {
        coordinateSpace: 'longitude-latitude',
        metric: 'great-circle'
      }
    }),
    'does not support longitude-latitude coordinates'
  ],
  [
    'cell size',
    ({props}: GraphContext) => ({...props, cellSizeMode: 'geographic'}),
    'cellSizeMode must be uniform'
  ],
  [
    'visibility mode',
    ({props}: GraphContext) => ({...props, visibility: 'bilinear'}),
    'visibility must be nearest or percentage-closer'
  ],
  [
    'grid affine',
    ({props}: GraphContext) => ({...props, grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}}),
    'grid.affine must have a finite'
  ],
  [
    'range stride',
    ({props}: GraphContext) => ({...props, photos: [{...props.photos[0], rangeStride: 3}]}),
    'photos[0] stride must be'
  ],
  [
    'image width',
    ({props}: GraphContext) => ({...props, photos: [{...props.photos[0], imageWidth: 0}]}),
    'photos[0] imageWidth must be'
  ],
  [
    'pixel count',
    ({props, view}: GraphContext) => ({
      ...props,
      photos: [{...props.photos[0], pixels: view('float32x4', 3)}]
    }),
    'photos[0].pixels must have 4 rows'
  ],
  [
    'range length',
    ({props, view}: GraphContext) => ({
      ...props,
      photos: [{...props.photos[0], range: view('float32', 3)}]
    }),
    'photos[0].range must have 4 rows'
  ],
  [
    'camera parameter format',
    ({props, view}: GraphContext) => ({
      ...props,
      photos: [
        {
          ...props.photos[0],
          cameraParameters: view('uint32', GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH)
        }
      ]
    }),
    'photos[0].cameraParameters must be packed'
  ],
  [
    'input certificate',
    ({props, view}: GraphContext) => ({
      ...props,
      photos: [{...props.photos[0], rangeComplete: view('uint32', 2)}]
    }),
    'photos[0].rangeComplete must have 1 rows'
  ],
  [
    'malformed pair',
    ({props}: GraphContext) => ({...props, overlapPairs: [[0]]}),
    'overlapPairs[0] must contain two'
  ],
  [
    'reversed pair',
    ({props}: GraphContext) => ({...props, overlapPairs: [[1, 0]]}),
    'overlapPairs[0][1] must be'
  ],
  [
    'duplicate pair',
    ({props}: GraphContext) => ({
      ...props,
      overlapPairs: [
        [0, 1],
        [0, 1]
      ]
    }),
    'overlapPairs[1] must be a unique'
  ],
  [
    'command budget',
    ({props}: GraphContext) => ({...props, photos: Array(120).fill(props.photos[0])}),
    'estimated command node count must be'
  ],
  [
    'settings length',
    ({props, view}: GraphContext) => ({...props, parameters: view('float32', 1)}),
    'parameters must have 11 rows'
  ],
  [
    'view angle length',
    ({props, view}: GraphContext) => ({
      ...props,
      output: {...props.output, viewAngle: view('float32', 1)}
    }),
    'output.viewAngle must have 6 rows'
  ],
  [
    'unsupported status',
    ({props, view}: GraphContext) => ({
      ...props,
      output: {...props.output, status: {...props.output.status, requiredCount: view('uint32', 1)}}
    }),
    'output.status.requiredCount is unsupported'
  ],
  [
    'shared writable storage',
    ({props}: GraphContext) => ({
      ...props,
      output: {...props.output, validity: props.output.photoIndex}
    }),
    'logical byte ranges must not overlap'
  ]
] as const)('refuses %s at construction', (_name, modify, expected) => {
  const context = makeGraphContext();
  try {
    expect(
      () => new GPUPhotoTerrainDrape(context.graph, modify(context) as GPUPhotoTerrainDrapeProps)
    ).toThrow(new RegExp(`^${CONTRIBUTOR}.*${expected.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`));
  } finally {
    context.device.destroy();
  }
});

it('preflights binding limits before declaring work', () => {
  const {device, graph, props} = makeGraphContext();
  try {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => new GPUPhotoTerrainDrape(graph, props)).toThrow(
      `${CONTRIBUTOR} device.limits.maxStorageBuffersPerShaderStage`
    );
    Object.defineProperty(device, 'limits', {
      value: {
        ...device.limits,
        maxStorageBuffersPerShaderStage: 8,
        maxStorageBufferBindingSize: 128
      }
    });
    expect(() => new GPUPhotoTerrainDrape(graph, props)).toThrow(
      `${CONTRIBUTOR} projected samples`
    );
  } finally {
    device.destroy();
  }
});

it('checks scratch storage before declaring nodes as well as at construction', () => {
  const {device, graph, props} = makeGraphContext();
  try {
    const drape = new GPUPhotoTerrainDrape(graph, props);
    const originalLimits = device.limits;
    Object.defineProperty(device, 'limits', {
      value: {...originalLimits, maxStorageBufferBindingSize: 128}
    });
    expect(() => drape.getCommandNodes(graph)).toThrow(`${CONTRIBUTOR} projected samples`);

    // The failed declaration must leave graph resource IDs available for retry.
    Object.defineProperty(device, 'limits', {value: originalLimits});
    expect(drape.getCommandNodes(graph)).not.toHaveLength(0);
  } finally {
    device.destroy();
  }
});

it('refuses an oversized overlap dispatch and accepts the same layout across two workgroups', () => {
  const {device, graph, props, view} = makeGraphContext();
  try {
    const photoCount = 8;
    const options: GPUPhotoTerrainDrapeProps = {
      ...props,
      photos: Array.from({length: photoCount}, () => props.photos[0]),
      overlapPairs: Array.from({length: photoCount - 1}, (_, first) => [first, first + 1] as const),
      output: {
        ...props.output,
        exposureGain: view('float32', photoCount),
        whiteBalanceGain: view('float32x3', photoCount)
      }
    };
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxComputeWorkgroupsPerDimension: 1}
    });
    expect(() => new GPUPhotoTerrainDrape(graph, options)).toThrow(
      `${CONTRIBUTOR} overlap matrix words requires 2 workgroups`
    );
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxComputeWorkgroupsPerDimension: 2}
    });
    expect(new GPUPhotoTerrainDrape(graph, options).getCommandNodes(graph)).not.toHaveLength(0);
  } finally {
    device.destroy();
  }
});

it('captures views and compile-time settings, and its generated modules fit the node estimate', () => {
  const {device, graph, props} = makeGraphContext();
  try {
    const drape = new GPUPhotoTerrainDrape(graph, props);
    props.photos[0].imageWidth = 999;
    props.photos.length = 1;
    props.output.status.complete = props.output.status.approximation;
    const nodes = drape.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(drape.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const projected = sources.getConfigurations(`${CONTRIBUTOR}-photo-0-project`)[0];
    expect(projected.constants).toMatchObject({IMAGE_WIDTH: 2, FILTER_VISIBILITY: 1});
    expect(projected.source).toContain('rangeComplete[rangeCompleteOffset] != 1u');
    expect(projected.source).toContain('mix(rangeVote(');
    expect(projected.source).toContain('(cell - eyeInteger()) - eyeFraction()');
    expect(projected.source).toContain('imageNumerator / depth');
    expect(projected.source).not.toContain('undefinedu');
    expect(
      sources.getConfigurations(`${CONTRIBUTOR}-gain-round-0-eliminate-1`)[0].constants
    ).toMatchObject({
      MATRIX_WIDTH: 3,
      PIVOT: 1
    });
    expect(() => drape.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      `${CONTRIBUTOR} graph must match the graph supplied at construction`
    );
  } finally {
    device.destroy();
  }
});

it('generates missing terrain and view metrics through the shared runtime NaN helper', () => {
  const {device, graph, props} = makeGraphContext();
  try {
    const sources = getParsedKernelSources(
      new GPUPhotoTerrainDrape(graph, props).getCommandNodes(graph)
    );
    for (const kernel of ['reset-selection', 'surface']) {
      expect(sources.getConfigurations(`${CONTRIBUTOR}-${kernel}`)[0].source).toContain(
        'let missing = getNaN();'
      );
    }
    for (const {id, source} of sources.configurations) {
      expect(source, id).not.toMatch(/bitcast<f32>\(\s*0x7fc00000u\s*\)/i);
    }
  } finally {
    device.destroy();
  }
});

it('packs the signed affine, checks the target length, and keeps settings out of pipeline constants', () => {
  const {grid} = createRidgeScene();
  const settings: GPUPhotoTerrainDrapeSettings = {depthBias: 2, slopeBiasScale: 1};
  const packed = getGPUPhotoTerrainDrapeParameterValues(settings, grid);
  expect(Array.from(packed.slice(0, 7))).toEqual([1, 0, 0, -1, 2, expect.closeTo(0.001, 7), 1]);
  expect(() => getGPUPhotoTerrainDrapeParameterValues(settings, grid, new Float32Array(1))).toThrow(
    `${CONTRIBUTOR}`
  );
});

it('uses the sheared affine to derive the terrain normal and samples premultiplied linear color', () => {
  const result = computePhotoTerrainDrapeOnCPU(createSlopedColorScene());
  expect(result.validity[4]).toBe(1);
  expect(result.viewAngle[4]).toBeCloseTo(Math.atan(0.5), 6);
  expect(result.groundSamplingDistance[4]).toBeCloseTo(1.25 ** 0.25, 6);
  expect(Array.from(result.color.subarray(16, 20))).toEqual([
    expect.closeTo(0.1, 6),
    expect.closeTo(0.2, 6),
    expect.closeTo(0.3, 6),
    1
  ]);
});

it('uses the final tile in the overlap median even when the preceding tile straddles it', () => {
  const scene = createGainScene();
  const firstPair = getPhotoDrapePairConstraints(scene)[0];
  expect(firstPair.weight).toBe(1);
  const baselineLogRatio = Math.log(0.32 / 0.5);
  expect(firstPair.center[1]).toBeCloseTo(baselineLogRatio, 6);
  const meanLogRatio = baselineLogRatio + (127 * Math.log(0.8) + 126 * Math.log(1.4)) / 287;
  expect(firstPair.center[1]).not.toBeCloseTo(meanLogRatio, 3);
  const masked = scene.validity!.slice();
  masked.fill(0, 256);
  const truncated = getPhotoDrapePairConstraints({...scene, validity: masked})[0];
  expect(truncated.center[1]).toBeCloseTo(Math.log(0.32 / 0.5) + 0.5 * Math.log(0.8), 6);
});

it('rejects a one-cell pair and gives the weaker edge less influence in a contradictory cycle', () => {
  const single = createConflictingGainScene(true);
  expect(getPhotoDrapePairConstraints(single)).toEqual([]);
  expect(Array.from(computePhotoTerrainDrapeOnCPU(single).exposureGain)).toEqual([1, 1]);
  const cycle = createConflictingGainScene(false);
  const edges = getPhotoDrapePairConstraints(cycle);
  expect(edges.map(edge => edge.weight)).toEqual([0.8, 0.16, 0.8]);
  expect(edges.map(edge => edge.center[0])).toEqual([
    expect.closeTo(-Math.LN2, 6),
    expect.closeTo(Math.LN2, 6),
    expect.closeTo(-Math.LN2, 6)
  ]);
  const result = computePhotoTerrainDrapeOnCPU(cycle);
  // For these symmetric edges x1 = 0 and x2 = -x0. Five scalar Huber updates give this x0.
  expect(result.exposureGain[0]).toBeCloseTo(1.63492335, 5);
  expect(result.exposureGain[1]).toBeCloseTo(1, 6);
  expect(result.exposureGain[2]).toBeCloseTo(1 / 1.63492335, 5);
});

it('breaks equal-quality pixel-center ties at the boundary between overlap regions', () => {
  const scene = createConflictingGainScene(false);
  const photoIndex = computePhotoTerrainDrapeOnCPU(scene).photoIndex;
  // At columns 1 and 2, the focal length and overhead depth are both 10.
  // Normalizing first and fusing the later multiply/add straddles these exact centers.
  for (const [column, firstPhoto] of [
    [1, 1],
    [2, 0]
  ] as const) {
    const east = column - 8;
    const fusedNormalizedProjection = Math.fround(Math.fround(east / 10) * 10 + 8.5);
    expect(fusedNormalizedProjection).not.toBe(column + 0.5);
    expect(photoIndex[14 * 17 + column]).toBe(firstPhoto);
  }
});

it.each([
  false,
  true
])('keeps a 10 m hit within a 1 m ground limit (fractional eye %s)', fractionalEye => {
  const scene = createCloseGroundScene(fractionalEye);
  const result = computePhotoTerrainDrapeOnCPU(scene);
  expect(result.validity[CLOSE_GROUND_CELL]).toBe(1);
  const offset = 4 * CLOSE_GROUND_CELL;
  expect(result.color[offset]).toBeCloseTo(fractionalEye ? 0.225 : 0.3, 6);
  expect(result.color[offset + 1]).toBeCloseTo(fractionalEye ? 0.375 : 0.3, 6);
  if (!fractionalEye) expect(scene.photos[0].range[24]).toBe(10);
});

it('uses the curved projection Jacobian and endpoint ray at a near-horizon flat cell', () => {
  const result = computePhotoTerrainDrapeOnCPU(createNearHorizonScene());
  const groundRange = 15_000;
  const drop = groundRange ** 2 / (2 * GPU_EARTH_MEAN_RADIUS_METERS);
  const depth = Math.hypot(groundRange, 20 + drop);
  expect(result.validity[4]).toBe(1);
  expect(result.groundSamplingDistance[4]).toBeCloseTo(
    Math.sqrt(depth ** 3 / (50_000 ** 2 * (20 - drop))),
    4
  );
  expect(result.viewAngle[4]).toBeCloseTo(Math.atan2(groundRange, 20 - drop), 6);
});

it('keeps the vertical normal of a flat DEM with very different affine scales', () => {
  const result = computePhotoTerrainDrapeOnCPU(createAnisotropicAffineScene());
  expect(result.validity[0]).toBe(1);
  expect(result.viewAngle[0]).toBeCloseTo(0, 6);
  expect(result.groundSamplingDistance[0]).toBeCloseTo(1, 6);
});

it('accepts 40 exhaustive photos at 289 DEM cells and budgets enough nodes for the robust fit', () => {
  const {device, graph, props} = makeGraphContext(17, 17, 40);
  try {
    const drape = new GPUPhotoTerrainDrape(graph, props);
    const nodes = drape.getCommandNodes(graph);
    expect(drape.estimatedCommandNodeCount).toBeLessThan(6_000);
    expect(nodes.length).toBeLessThanOrEqual(drape.estimatedCommandNodeCount);
    // 780 overlap weights need 4, then 1, then finalization.
    expect(
      nodes.filter(node => node.id.startsWith(`${CONTRIBUTOR}-overlap-weight-sum-`))
    ).toHaveLength(3);
  } finally {
    device.destroy();
  }
});

it('fits two active rows for one candidate among 1000 photos and scatters to caller rows', () => {
  const {device, graph, props} = makeGraphContext(3, 2, 1_000);
  try {
    const drape = new GPUPhotoTerrainDrape(graph, {...props, overlapPairs: [[4, 999]]});
    const nodes = drape.getCommandNodes(graph);
    const pivots = nodes.filter(node => node.workload?.variant === 'eliminate-overlap-pivot');
    expect(pivots).toHaveLength(10);
    for (const pivot of pivots) expect(pivot.workload?.maximumInvocationCount).toBe(6);
    expect(
      nodes.filter(node => node.workload?.variant === 'scatter-gain').map(node => node.id)
    ).toEqual([`${CONTRIBUTOR}-scatter-gain-4`, `${CONTRIBUTOR}-scatter-gain-999`]);
  } finally {
    device.destroy();
  }
});

it.each([
  [false, 512],
  [true, 3072]
] as const)('preflights workgroup memory with gains enabled = %s', (fit, minimum) => {
  const {device, graph, props} = makeGraphContext();
  try {
    const limits = device.limits;
    const options: GPUPhotoTerrainDrapeProps = {...props, overlapPairs: fit ? 'all' : []};
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxComputeWorkgroupStorageSize: minimum - 1}
    });
    expect(() => new GPUPhotoTerrainDrape(graph, options)).toThrow(
      `${CONTRIBUTOR} device.limits.maxComputeWorkgroupStorageSize must be an integer in [${minimum},`
    );
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxComputeWorkgroupStorageSize: minimum}
    });
    expect(new GPUPhotoTerrainDrape(graph, options).getCommandNodes(graph).length).toBeGreaterThan(
      0
    );
  } finally {
    device.destroy();
  }
});
