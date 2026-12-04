// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getGPUVirtualDepthCameraParameterValues,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPUVirtualDepthCamera,
  type GPUVirtualDepthCameraProps,
  type GPUVirtualDepthCameraSettings
} from '../../../src/gpu-terrain/virtual-depth-camera/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeVirtualDepthCameraReference,
  makeVirtualDepthCameraSettings
} from './virtual-depth-camera-reference';

const GRID: GPURasterMetadata = {
  width: 2,
  height: 2,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'point'
};

function makeViews() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const elevation = {
    id: 'terrain',
    format: 'float32',
    storage: {kind: 'buffer', values: view('elevation', 'float32', 4)}
  } as const;
  const props: GPUVirtualDepthCameraProps = {
    grid: {...GRID},
    imageWidth: 2,
    imageHeight: 1,
    maximumIterations: 3,
    elevation,
    buildingHeights: {
      ...elevation,
      id: 'buildings',
      storage: {kind: 'buffer', values: view('buildings', 'float32', 4)}
    },
    parameters: view('camera-parameters', 'uint32', GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH),
    output: {
      depth: view('depth', 'float32', 2),
      incidenceAngle: view('angle', 'float32', 2),
      validity: view('validity', 'uint32', 2),
      status: {
        complete: view('complete', 'uint32', 1),
        converged: view('converged', 'uint32', 1),
        iterationCount: view('count', 'uint32', 1),
        iterationLimitReached: view('limit', 'uint32', 1)
      }
    }
  };
  return {elevation, graph, props, view};
}

it('refuses unsupported coordinate models and grid, image and traversal sizes', () => {
  const {props} = makeViews();
  const refusals: [Partial<GPUVirtualDepthCameraProps>, string][] = [
    [{cellSizeMode: 'web-mercator'}, 'cellSizeMode must be uniform'],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      'spatialContext does not support longitude-latitude coordinates'
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      'spatialContext does not support the none metric'
    ],
    [{grid: undefined as never}, 'grid must specify raster dimensions and affine'],
    [{grid: {...GRID, affine: [] as never}}, 'grid.affine must contain six finite values'],
    [{grid: {...GRID, width: 1}}, 'grid.width must be an integer in [2, 32768]'],
    [{grid: {...GRID, height: 32769}}, 'grid.height must be an integer in [2, 32768]'],
    [
      {grid: {...GRID, width: 8192, height: 4096}},
      'grid.width * grid.height must be at most 16777216'
    ],
    [{grid: {...GRID, affine: [1, 2, 0, 2, 4, 0]}}, 'grid.affine must be invertible'],
    [
      {grid: {...GRID, affine: [1e-8, 0, 0, 0, 1, 0]}},
      'grid.affine inverse coefficient must be a finite number'
    ],
    [
      {grid: {...GRID, affine: [16, 16, 0, 16, 16 + 2 ** -18, 0]}},
      'grid.affine inverse must have a normal float32 determinant'
    ],
    [{imageWidth: 0}, 'imageWidth must be an integer in [1, 8192]'],
    [{imageHeight: 8193}, 'imageHeight must be an integer in [1, 8192]'],
    [{imageWidth: 8192, imageHeight: 1024}, 'imageWidth * imageHeight must be at most 4194304'],
    [{maximumIterations: 4097}, 'maximumIterations must be an integer in [0, 4096]']
  ];
  for (const [changes, message] of refusals) {
    expect(() => new GPUVirtualDepthCamera({...props, ...changes})).toThrow(
      'virtual-depth-camera ' + message
    );
  }
  expect(() => new GPUVirtualDepthCamera({...props, maximumIterations: 0})).not.toThrow();
});

it('checks band and parameter formats, output shape, status fields and writable aliasing', () => {
  const {graph, props, elevation, view} = makeViews();
  const {output} = props;
  const refusals: [Partial<GPUVirtualDepthCameraProps>, string][] = [
    [{elevation: null as never}, 'elevation must be a raster band'],
    [{elevation: {...elevation, id: ''}}, 'elevation.id must be nonempty'],
    [
      {elevation: {...elevation, storage: undefined as never}},
      'elevation.storage must be a buffer or texture'
    ],
    [
      {buildingHeights: {...elevation, storage: {kind: 'texture', view: undefined as never}}},
      'buildingHeights.storage.view.texture.usage must include Texture.SAMPLE'
    ],
    [
      {
        elevation: {
          ...elevation,
          storage: {kind: 'buffer', values: view('short-band', 'float32', 3)}
        }
      },
      'elevation.storage.values must have 4 rows'
    ],
    [
      {elevation: {...elevation, validity: view('short-mask', 'uint32', 3)}},
      'elevation.validity must have 4 rows'
    ],
    [
      {buildingHeights: {...elevation, scale: Infinity}},
      'buildingHeights.scale must be a finite number'
    ],
    [{elevation: {...elevation, offset: NaN}}, 'elevation.offset must be a finite number'],
    [{parameters: view('short-params', 'uint32', 23)}, 'parameters must have 24 rows'],
    [
      {parameters: view('float-params', 'float32', 24) as never},
      'parameters must be packed, uint32-aligned uint32 GPU data'
    ],
    [{output: undefined as never}, 'output must contain packed image and status views'],
    [
      {output: {...output, status: undefined as never}},
      'output.status must contain four named one-row uint32 views'
    ],
    [
      {output: {...output, depth: view('short-depth', 'float32', 1)}},
      'output.depth must have 2 rows'
    ],
    [
      {output: {...output, validity: view('float-validity', 'float32', 2) as never}},
      'output.validity must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {
        output: {
          ...output,
          status: {...output.status, complete: view('long-complete', 'uint32', 2)}
        }
      },
      'output.status.complete must have 1 rows'
    ],
    [
      {output: {...output, status: {...output.status, overflow: output.status.complete} as never}},
      'output.status.overflow must be one of complete, iterationCount, converged, iterationLimitReached'
    ],
    [
      {output: {...output, incidenceAngle: output.depth}},
      'output.depth chunk 0 and output.incidenceAngle chunk 0 logical byte ranges must not overlap'
    ]
  ];
  for (const [changes, message] of refusals) {
    expect(() => new GPUVirtualDepthCamera({...props, ...changes})).toThrow(
      'virtual-depth-camera ' + message
    );
  }
  const elevationPrefix = graph.createDataView(elevation.storage.values.buffer, {
    format: 'float32',
    length: 2
  });
  expect(
    () => new GPUVirtualDepthCamera({...props, output: {...output, depth: elevationPrefix}})
  ).toThrow(
    'virtual-depth-camera outputs must not share buffers with inputs: output.depth conflicts with elevation.storage.values'
  );
});

it('subtracts the world origin before float32 conversion and retains a full uint32 seed', () => {
  const originX = 100_000_000;
  const originY = 200_000_000;
  const grid: GPURasterMetadata = {
    ...GRID,
    affine: [2, 1, originX, 1, -2, originY],
    pixelInterpretation: 'area'
  };
  const encoded = getGPUVirtualDepthCameraParameterValues(
    makeVirtualDepthCameraSettings(grid, {
      cameraPosition: [originX + 4.5, originY - 1.5, 8],
      seed: 0xffffabcd
    })
  );
  const floats = new Float32Array(encoded.buffer);
  expect(encoded).toHaveLength(24);
  expect(encoded[0]).toBe(0xffffabcd);
  expect(Array.from(floats.slice(5, 8))).toEqual([1, 1, 8]);
  expect(Array.from(floats.slice(14, 18))).toEqual([0.4, 0.2, 0.2, -0.4].map(Math.fround));
  expect(Array.from(floats.slice(8, 14)).map(value => value || 0)).toEqual([0, 0, -1, 1, 0, 0]);
});

it('refuses invalid pinhole, pose, clipping and noise settings before packing', () => {
  const valid = makeVirtualDepthCameraSettings(GRID);
  const refusals: [Partial<GPUVirtualDepthCameraSettings>, string][] = [
    [{focalLength: [] as never}, 'focalLength must contain two pixel values'],
    [{principalPoint: [] as never}, 'principalPoint must contain two pixel values'],
    [{focalLength: [0, 1]}, 'focalLength[0] must be a finite number in [0.125, 32768]'],
    [{principalPoint: [0, NaN]}, 'principalPoint[1] must be a finite number in [-32768, 32768]'],
    [{cameraPosition: [Infinity, 0, 1]}, 'cameraPosition must contain three finite coordinates'],
    [{cameraPosition: [2 ** 21, 0, 1]}, 'cameraPosition column must be a finite number'],
    [{cameraPosition: [0, 2 ** 21, 1]}, 'cameraPosition row must be a finite number'],
    [{cameraPosition: [0, 0, 1e8]}, 'cameraPosition height must be a finite number'],
    [{cameraForward: [1, 0, Infinity]}, 'cameraForward must contain three finite coordinates'],
    [{cameraForward: [0, 0, 0]}, 'cameraForward must have nonzero length'],
    [{cameraUp: [0, 0, 1]}, 'cameraUp must form a sine of at least 0.0001 with cameraForward'],
    [{minimumDepth: 0}, 'minimumDepth must be a finite number'],
    [{maximumDepth: 1e8}, 'maximumDepth must be a finite number'],
    [{minimumDepth: 1, maximumDepth: 1 + 1e-9}, 'maximumDepth must exceed minimumDepth in float32'],
    [{depthSigmaIntercept: -1}, 'depthSigmaIntercept must be a finite number'],
    [{depthSigmaSlope: 2}, 'depthSigmaSlope must be a finite number in [0, 1]'],
    [{depthResolution: -1}, 'depthResolution must be a finite number'],
    [{depthResolution: 1e-10}, 'depthResolution must be zero or at least'],
    [{depthResolution: 2 ** -149}, 'depthResolution must be zero or at least'],
    [{incidenceDropout: -0.01}, 'incidenceDropout must be a finite number in [0, 1]'],
    [{seed: 2 ** 32}, 'seed must be an integer in [0, 4294967295]']
  ];
  for (const [changes, message] of refusals) {
    expect(() => getGPUVirtualDepthCameraParameterValues({...valid, ...changes})).toThrow(
      'virtual-depth-camera ' + message
    );
  }
});

it('finds building occlusion and its oblique normal in an analytic profile', () => {
  const grid = {...GRID, width: 5, height: 3};
  const settings = makeVirtualDepthCameraSettings(grid, {
    cameraPosition: [-1, 0.25, 2],
    cameraForward: [1, 0, 0],
    cameraUp: [0, 0, 1],
    focalLength: [8, 1]
  });
  const elevation = Array<number>(15).fill(0);
  const buildings = elevation.map((_, index) => (index % 5 === 2 ? 4 : 0));
  const [center, outside] = computeVirtualDepthCameraReference(
    settings,
    2,
    1,
    elevation,
    buildings
  );
  expect(center.validity).toBe(1);
  expect(center.depth).toBe(2.5);
  expect(center.incidenceAngle).toBeCloseTo(Math.atan(0.25), 12);
  expect(outside.validity).toBe(0);
  expect(outside.depth).toBeNaN();
  expect(computeVirtualDepthCameraReference(settings, 1, 1, elevation)[0].validity).toBe(0);
});

it('uses axial depth and each facet’s valid vertices, with half-up quantisation', () => {
  const settings = makeVirtualDepthCameraSettings(GRID, {
    cameraPosition: [0.5, 0.5, 2.25],
    principalPoint: [1, 0.5],
    depthResolution: 0.5
  });
  const [missing, present] = computeVirtualDepthCameraReference(settings, 2, 1, [0, 0, NaN, 0]);
  expect(missing.validity).toBe(0);
  expect(missing.incidenceAngle).toBeNaN();
  expect(present.validity).toBe(1);
  expect(present.depth).toBe(2.5);
  expect(present.incidenceAngle).toBeCloseTo(Math.atan(0.125), 12);
});

it('uses the encoded resolution and clips the reconstructed float32 depth in the oracle', () => {
  const elevation = [0, 0, 0, 0];
  const settings = makeVirtualDepthCameraSettings(GRID, {
    cameraPosition: [0.5, 0.5, 0.25],
    depthResolution: 0.1
  });
  const [betweenBins] = computeVirtualDepthCameraReference(settings, 1, 1, elevation);
  expect(betweenBins.depth).toBe(Math.fround(0.2));

  const farPlane = {
    ...settings,
    cameraPosition: [0.5, 0.5, 1] as const,
    depthResolution: 0.2,
    maximumDepth: 1
  };
  const [measured] = computeVirtualDepthCameraReference(farPlane, 1, 1, elevation);
  expect(measured.depth).toBe(1);
  expect(measured.validity).toBe(1);
});

it('excludes out-of-range terrain before adding building height in the oracle', () => {
  const settings = makeVirtualDepthCameraSettings(GRID);
  const buildings = Array<number>(4).fill(10_000_000);
  const [missing] = computeVirtualDepthCameraReference(
    settings,
    1,
    1,
    Array<number>(4).fill(-10_000_001),
    buildings
  );
  expect(missing.validity).toBe(0);
  expect(missing.depth).toBeNaN();
  const [inRange] = computeVirtualDepthCameraReference(
    settings,
    1,
    1,
    Array<number>(4).fill(-10_000_000),
    buildings
  );
  expect(inRange.validity).toBe(1);
  expect(inRange.depth).toBe(10);
});

it('snapshots the grid, port maps and iteration budget and declares bounded kernels', () => {
  const {props, graph, view, elevation} = makeViews();
  const originalComplete = props.output.status.complete;
  const replacementComplete = view('other-complete', 'uint32', 1);
  const originalElevation = elevation.storage.values;
  const replacementElevation = view('other-elevation', 'float32', 4);
  const validity = view('terrain-validity', 'uint32', 4);
  let storageReads = 0;
  let kindReads = 0;
  props.elevation = {
    id: 'getter-backed-elevation',
    format: 'float32',
    validity,
    get storage() {
      storageReads++;
      const values = storageReads === 1 ? originalElevation : replacementElevation;
      return {
        get kind(): 'buffer' {
          kindReads++;
          return 'buffer';
        },
        values
      };
    }
  };
  const producer = new GPUVirtualDepthCamera(props);
  props.grid.width = 1;
  props.imageWidth = 1;
  props.maximumIterations = 99;
  props.buildingHeights = undefined;
  props.output.status.complete = replacementComplete;
  const nodes = producer.getCommandNodes(graph);
  expect(storageReads).toBe(1);
  expect(kindReads).toBe(1);
  // The canonical buffer already has a validity view, so the assembly kernel reads it directly.
  const assemble = nodes.find(node => node.id === 'virtual-depth-camera-assemble-surface');
  expect(
    assemble?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read' &&
        resource.buffer === originalElevation
    )
  ).toBe(true);
  expect(
    assemble?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === replacementElevation
    )
  ).toBe(false);
  const publication = nodes.find(node => node.id === 'virtual-depth-camera-publish-status');
  expect(
    publication?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read-write' &&
        resource.buffer === originalComplete
    )
  ).toBe(true);
  expect(
    publication?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === replacementComplete
    )
  ).toBe(false);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const trace = sources.get('virtual-depth-camera-trace') ?? '';
  expect(trace).toContain('const IMAGE_WIDTH: u32 = 2u;');
  expect(trace).toContain('const GRID_WIDTH: u32 = 2u;');
  expect(trace).toContain('iteration < MAXIMUM_ITERATIONS');
  expect(trace).toContain('const MAXIMUM_ITERATIONS: u32 = 3u;');
  expect(trace).toContain('vec4u(pixel, 0u, 2u, 0u)');
  expect(trace).toContain('resolutionMagnitude = parameters[parametersOffset + 22u] & 0x7fffffffu');
  expect(trace).toContain(
    'resolutionMagnitude == 0u || camera.depthResolution >= MINIMUM_DEPTH_RESOLUTION'
  );
  expect(getStorageBindingCount(trace)).toBe(6);
  expect(sources.get('virtual-depth-camera-assemble-surface')).toContain('buildingValidity');
  expect(sources.get('virtual-depth-camera-publish-status')).toContain('iterationLimitReached');
});
