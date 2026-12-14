// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../../src/analysis-core/contracts/earth';
import {
  CAMERA_RANGE_IMAGE_PARAMETER_SLOT,
  getGPUTerrainCameraRangeImageParameterValues,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
  type GPUTerrainCameraRangeImageSettings
} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import {
  GPUTerrainCameraRangeImage,
  type GPUTerrainCameraRangeImageProps
} from '../../../src/gpu-terrain/camera-range-image/gpu-terrain-camera-range-image';
import {expect, it} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeTerrainCameraRangeImageOnCPU} from './camera-range-image-oracle';
import {
  aboveNonDyadicTangent,
  belowNonDyadicTangent,
  blockBeyondCap,
  blockWithHoles,
  cappedBlock,
  cone,
  curvedPlane,
  CURVED_RAY_SLOPE,
  decimalNoDataPlane,
  fullyRefractedPlane,
  insideTerrain,
  invalidBlock,
  maskedBlock,
  nearTangentMiss,
  noDataBlock,
  nonDyadicTangent,
  obliqueBeyondGroundCap,
  obliqueGroundCap,
  saddle,
  singleBlock,
  stridedFlat,
  TANGENT_HEIGHT_INCREMENT,
  tangentSaddle,
  tiltedPlane,
  upward,
  verticalPlane,
  westboundBlock,
  widePlaneMaskedCell,
  widePlaneValidCell
} from './camera-range-image-scenes';

it('computes closed-form flat-plane hits at real pixel centers with skew, stride and a negative affine', () => {
  const result = computeTerrainCameraRangeImageOnCPU(stridedFlat);
  expect([result.width, result.height]).toEqual([3, 2]);
  for (let row = 0; row < 2; row++) {
    for (let column = 0; column < 3; column++) {
      const index = row * 3 + column;
      const expectedNorth = 1 - 2 * row;
      const expectedEast = 2 * column - 2 + 0.2 * expectedNorth;
      expect(result.sky[index]).toBe(0);
      expect(result.hitEast[index]).toBeCloseTo(expectedEast, 12);
      expect(result.hitNorth[index]).toBeCloseTo(expectedNorth, 12);
      expect(result.hitUp[index]).toBeCloseTo(-10, 12);
      expect(result.range[index]).toBeCloseTo(Math.hypot(expectedEast, expectedNorth, 10), 12);
      expect(result.zDepth[index]).toBeCloseTo(10, 12);
    }
  }
});

it.each([
  ['tilted plane', tiltedPlane, (4 * Math.SQRT2) / 3],
  ['block entered from outside', singleBlock, 5.5],
  ['block from the opposite side', westboundBlock, 6.5],
  ['block exactly at the cap', cappedBlock, 5.5],
  ['cone front slope', cone, 2.5],
  ['first of two interior crossings', saddle, Math.SQRT2 / 4],
  ['interior double root', tangentSaddle, Math.SQRT2 / 2],
  ['double root at 7/20', nonDyadicTangent, 0.35 * Math.SQRT2],
  [
    'first crossing just below a double root at 7/20',
    belowNonDyadicTangent,
    ((7 - Math.sqrt(TANGENT_HEIGHT_INCREMENT)) / 20) * Math.SQRT2
  ],
  ['calibrated surface bordering a hole', blockWithHoles, 5.2],
  ['oblique hit admitted by the ground cap', obliqueGroundCap, 10 * Math.SQRT2],
  ['vertical hit with a one-meter ground cap', verticalPlane, 10],
  ['valid side of a wide DEM boundary', widePlaneValidCell, 10],
  ['eye inside the terrain solid', insideTerrain, 0]
] as const)('recovers the analytic range for %s', (_name, scene, expectedRange) => {
  const result = computeTerrainCameraRangeImageOnCPU(scene);
  expect(result.sky[0]).toBe(0);
  expect(result.range[0]).toBeCloseTo(expectedRange, 7);
  expect(result.zDepth[0]).toBeCloseTo(expectedRange, 7);
});

it.each([
  ['range cap before the surface', blockBeyondCap],
  ['ground cap before the oblique hit', obliqueBeyondGroundCap],
  ['upward ray', upward],
  ['ray just above an interior tangency', nearTangentMiss],
  ['ray one float32 height increment above the 7/20 tangency', aboveNonDyadicTangent],
  ['interior of the masked block cell', maskedBlock],
  ['masked side of a wide DEM boundary', widePlaneMaskedCell],
  ['validity hole across the whole scene', invalidBlock],
  ['elevation samples equal to noDataValue', noDataBlock],
  ['float32 encoding of the decimal no-data sentinel', decimalNoDataPlane]
] as const)('writes the no-hit convention for %s', (_name, scene) => {
  const result = computeTerrainCameraRangeImageOnCPU(scene);
  expect(result.sky[0]).toBe(1);
  expect(result.range[0]).toBe(Infinity);
  for (const value of [result.zDepth[0], result.hitEast[0], result.hitNorth[0], result.hitUp[0]]) {
    expect(value).toBeNaN();
  }
});

it('uses the nearer curved-plane root and projects the true ENU position onto the optical axis', () => {
  const radius = GPU_EARTH_MEAN_RADIUS_METERS;
  for (const [refraction, scene] of [
    [0.13, curvedPlane],
    [1, fullyRefractedPlane]
  ] as const) {
    const curvature = (1 - refraction) / (2 * radius);
    const groundDistance =
      200 / (CURVED_RAY_SLOPE + Math.sqrt(CURVED_RAY_SLOPE ** 2 - 400 * curvature));
    const angle = groundDistance / radius;
    const east = radius * Math.sin(angle);
    const up = -100 * Math.cos(angle) - 2 * (radius + 100) * Math.sin(angle / 2) ** 2;
    const result = computeTerrainCameraRangeImageOnCPU(scene);
    expect(result.sky[0]).toBe(0);
    expect(result.hitEast[0]).toBeCloseTo(east, 7);
    expect(result.hitUp[0]).toBeCloseTo(up, 8);
    expect(result.range[0]).toBeCloseTo(Math.hypot(east, up), 7);
    expect(result.zDepth[0]).toBeCloseTo(
      (east - CURVED_RAY_SLOPE * up) / Math.hypot(1, CURVED_RAY_SLOPE),
      7
    );
  }
});

function withGraph(
  check: (
    graph: GPUCommandGraph,
    props: GPUTerrainCameraRangeImageProps,
    device: ReturnType<typeof createNullWebGPUDevice>
  ) => void,
  grid = singleBlock.grid
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const makeFloat = (name: string, length = 4) =>
      createTransientView(graph, name, 'float32', length);
    const makeStatus = (name: string) => createTransientView(graph, name, 'uint32', 1);
    const props: GPUTerrainCameraRangeImageProps = {
      grid,
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {kind: 'buffer', values: makeFloat('elevation', grid.width * grid.height)}
      },
      imageWidth: 2,
      imageHeight: 2,
      parameters: makeFloat('parameters', GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH),
      output: {
        range: makeFloat('range'),
        zDepth: makeFloat('zDepth'),
        hitEast: makeFloat('hitEast'),
        hitNorth: makeFloat('hitNorth'),
        hitUp: makeFloat('hitUp'),
        sky: createTransientView(graph, 'sky', 'uint32', 4),
        status: {
          complete: makeStatus('complete'),
          converged: makeStatus('converged'),
          iterationCount: makeStatus('iterationCount'),
          iterationLimitReached: makeStatus('iterationLimitReached'),
          unresolvedCount: makeStatus('unresolvedCount')
        }
      }
    };
    check(graph, props, device);
  } finally {
    device.destroy();
  }
}

it('refuses unsupported geometry, counts, views, aliased outputs and storage limits before adding nodes', () => {
  withGraph((graph, props, device) => {
    const check = (patch: Partial<GPUTerrainCameraRangeImageProps>, message: string) => {
      expect(() => new GPUTerrainCameraRangeImage(graph, {...props, ...patch})).toThrow(
        `GPUTerrainCameraRangeImage ${message}`
      );
    };
    check({grid: {...props.grid, width: 1}}, 'grid.width must be an integer in [2, 16777216]');
    check({grid: {...props.grid, height: 1}}, 'grid.height must be an integer in [2, 16777216]');
    check(
      {grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}},
      'grid.affine must have a finite, non-singular inverse in float32'
    );
    check({imageWidth: 0}, 'imageWidth must be an integer in [1, 8388608]');
    check({imageHeight: 8388609}, 'imageHeight must be an integer in [1, 8388608]');
    check(
      {imageWidth: 65536, imageHeight: 65536},
      'strided image pixel count must be at most 4294967295'
    );
    check({stride: 3}, 'stride must be an integer in [1, 2]');
    check({maximumIterations: 0}, 'maximumIterations must be an integer in [1, 4294967295]');
    check({cellSizeMode: 'geographic' as 'uniform'}, 'cellSizeMode must be uniform');
    check(
      {
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle'
        } as GPUSpatialContext
      },
      'spatialContext does not support longitude-latitude coordinates'
    );
    check(
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'}},
      'spatialContext units native are not supported; results are in meters'
    );
    check(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {kind: 'crs', id: 'feet', unit: {name: 'feet', metersPerUnit: 0.3048}}
        }
      },
      'spatialContext units meters contradict frame.unit feet'
    );
    check(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {kind: 'local-lambert-equal-area', id: 'equal-area'}
        }
      },
      'spatialContext measures distance'
    );
    expect(
      () =>
        new GPUTerrainCameraRangeImage(graph, {
          ...props,
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            frame: {kind: 'crs', id: 'meters', unit: {name: 'meters', metersPerUnit: 1}}
          }
        })
    ).not.toThrow();
    check(
      {parameters: props.output.range},
      `parameters must have ${GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH} rows`
    );
    check(
      {elevation: {...props.elevation, scale: Number.MAX_VALUE}},
      'elevation.scale must be a finite number'
    );
    check(
      {output: {...props.output, hitEast: props.parameters}},
      'output.hitEast must have 4 rows'
    );
    check(
      {output: {...props.output, sky: props.output.range as unknown as GraphDataView<'uint32'>}},
      'output.sky must be packed'
    );
    check(
      {output: {...props.output, status: {...props.output.status, complete: props.output.sky}}},
      'output.status.complete must have 1 rows'
    );
    const statusWithUnsupportedField = {
      ...props.output.status,
      overflow: props.output.status.complete
    };
    check(
      {output: {...props.output, status: statusWithUnsupportedField}},
      'output.status.overflow is unsupported'
    );
    check(
      {output: {...props.output, hitNorth: props.output.hitEast}},
      'output[3] chunk 0 logical byte ranges must not overlap'
    );
    const foreignGraph = new GPUCommandGraph(device);
    check(
      {
        parameters: createTransientView(
          foreignGraph,
          'foreign',
          'float32',
          GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
        )
      },
      'views must belong to the target graph'
    );
    const limits = device.limits;
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 7}
    });
    check(
      {},
      'device.limits.maxStorageBuffersPerShaderStage must be an integer in [8, 4294967295]'
    );
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBufferBindingSize: 144}
    });
    check({}, 'max pyramid');
  });
});

it('refuses an aligned parameter binding that exceeds the device limit at construction', () => {
  withGraph((graph, props, device) => {
    const parameterLength = GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH;
    const offsetWords = 63;
    const backing = createTransientView(
      graph,
      'offset-parameters',
      'float32',
      offsetWords + parameterLength
    );
    const parameters = graph.createDataView(backing.buffer, {
      format: 'float32',
      byteOffset: 252,
      length: parameterLength
    });
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 256}
    });
    expect(() => new GPUTerrainCameraRangeImage(graph, props)).not.toThrow();
    expect(() => new GPUTerrainCameraRangeImage(graph, {...props, parameters})).toThrow(
      /GPUTerrainCameraRangeImage parameters chunk 0.*364.*256/
    );
  }, verticalPlane.grid);
});

it('validates pinhole and pose settings before packing, with a split eye height and authoritative pixel centers', () => {
  const {settings, grid} = stridedFlat;
  const check = (patch: Partial<GPUTerrainCameraRangeImageSettings>, message: string) => {
    expect(() =>
      getGPUTerrainCameraRangeImageParameterValues({...settings, ...patch}, grid)
    ).toThrow(`GPUTerrainCameraRangeImage ${message}`);
  };
  check({intrinsics: [1, 0, 0, 1, 1, 0, 0, 0, 1]}, 'intrinsics must be finite float32 row-major');
  check({intrinsics: [0, 0, 0, 0, 1, 0, 0, 0, 1]}, 'intrinsics.focalX must be a finite number');
  check({intrinsics: [1, 0, 0, 0, -1, 0, 0, 0, 1]}, 'intrinsics.focalY must be a finite number');
  check({cameraToEnu: [Infinity, 0, 0, 0, 1, 0, 0, 0, 1]}, 'cameraToEnu must contain nine finite');
  check(
    {cameraToEnu: [1, 0, 0, 0, 1, 0, 0, 0, -1]},
    'cameraToEnu must be a right-handed orthonormal rotation'
  );
  check({eye: [0, NaN, 10]}, 'eye must contain three finite float32');
  check({maximumDistance: 150_001}, 'maximumDistance must be a finite number in');
  check({refractionCoefficient: -0.2}, 'refractionCoefficient must be a finite number in [0, 1]');
  check({earthCurvature: 1 as unknown as boolean}, 'earthCurvature must be boolean');
  expect(() =>
    getGPUTerrainCameraRangeImageParameterValues(
      settings,
      grid,
      new Float32Array(GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH - 1)
    )
  ).toThrow(
    `GPUTerrainCameraRangeImage target must hold ${GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH} values`
  );
  const target = new Float32Array(GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH + 2).fill(99);
  const eyeHeight = 10.00000001;
  expect(
    getGPUTerrainCameraRangeImageParameterValues(
      {...settings, eye: [settings.eye[0], settings.eye[1], eyeHeight]},
      grid,
      target
    )
  ).toBe(target);
  expect(Array.from(target.subarray(0, 2))).toEqual([4, 4]);
  expect(target[2]).toBe(10);
  expect(target[3]).toBeCloseTo(eyeHeight - 10, 15);
  expect(Array.from(target.subarray(GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH))).toEqual([
    99, 99
  ]);
  const slots = CAMERA_RANGE_IMAGE_PARAMETER_SLOT;
  for (const [scene, expectedOffset] of [
    [widePlaneMaskedCell, 1 / 1024],
    [widePlaneValidCell, -1 / 1024]
  ] as const) {
    const packed = getGPUTerrainCameraRangeImageParameterValues(scene.settings, scene.grid);
    expect(packed[slots.eyeColumnInteger]).toBe(32_768);
    expect(packed[slots.eyeColumnFraction]).toBe(expectedOffset);
    expect(packed[slots.eyeRowInteger] + packed[slots.eyeRowFraction]).toBe(0.5);
  }
});

it('declares bounded traversal, max-only mip reduction and every final publication from captured ports', () => {
  withGraph((graph, props) => {
    const contributor = new GPUTerrainCameraRangeImage(graph, props);
    expect([contributor.width, contributor.height]).toEqual([2, 2]);
    props.imageWidth = 5;
    props.maximumIterations = 4;
    props.output.range = props.output.hitEast;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const shaders = getParsedKernelSources(nodes);
    const traceId = 'GPUTerrainCameraRangeImage-trace';
    expect(shaders.constantsById.get(traceId)).toMatchObject({
      IMAGE_WIDTH: 2,
      STRIDE: 1,
      MAXIMUM_ITERATIONS: 16_384,
      INVOCATION_COUNT: 4
    });
    const trace = shaders.get(traceId);
    expect(trace).toContain('pyramidLevelIndex(level, lower.x, lower.y)');
    expect(trace).toContain('minimumRayHeight(ray, interval)');
    expect(trace).toContain('firstQuadraticContact(quadratic, linear, constant)');
    expect(trace).toContain('isLessUint64(alignedSquare, alignedProduct)');
    expect(trace).toContain('iteration < MAXIMUM_ITERATIONS');
    expect(shaders.get('GPUTerrainCameraRangeImage-max-pyramid-level-0')).not.toContain(
      'var<storage, read_write> minimumLevels'
    );
    expect(shaders.get('GPUTerrainCameraRangeImage-publish-image')).toContain(
      'dot(hit, opticalAxis())'
    );
    expect(shaders.get('GPUTerrainCameraRangeImage-publish-status')).toContain(
      'unresolvedCount[unresolvedCountOffset]'
    );
  });
});
