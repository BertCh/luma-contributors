// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUDepthUnprojection,
  GPUDepthUnprojectionOperation,
  getGPUDepthUnprojectionLegacyParameterValues,
  getGPUDepthUnprojectionOptionsValues,
  getGPUDepthUnprojectionParameterValues,
  type GPUDepthUnprojectionParameters,
  type GPUDepthUnprojectionProps
} from '../../../src/raster-analysis/depth-unprojection/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  bracketFoldedLensRoot,
  KNOWN_DISTORTED_RAY,
  makeDistortedDepthFixture,
  makeStridedDepthFixture,
  unprojectDepthReference
} from './depth-unprojection-reference';

const IDENTIFIER = 'fixture-depth-unprojection';
const INTRINSICS = [2, 0.5, 0, 0, 4, 0, 0, 0, 1];

function makeViews(grid = {width: 5, height: 3}, stride = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);

  const pixelCount = grid.width * grid.height;
  const pointCount = Math.ceil(grid.width / stride) * Math.ceil(grid.height / stride);
  const props = {
    id: IDENTIFIER,
    grid,
    stride,
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: view('depth-values', 'float32', pixelCount)},
      validity: view('depth-mask', 'uint32', pixelCount)
    },
    parameters: view('parameters', 'float32', 25),
    inputComplete: view('input-complete', 'uint32', 1),
    output: {
      positions: view('positions', 'float32x3', pointCount),
      pixelRows: view('pixel-rows', 'uint32', pointCount),
      validity: view('validity', 'uint32', pointCount),
      status: {
        complete: view('complete', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1),
        converged: view('converged', 'uint32', 1),
        iterationLimitReached: view('limit', 'uint32', 1)
      }
    }
  } satisfies GPUDepthUnprojectionProps;
  return {props, graph, view};
}

it('anchors the float64 oracle to known skipped pixels, skew, pose and attribute masks', () => {
  const rows = unprojectDepthReference(makeStridedDepthFixture());
  expect(rows.map(row => row.pixelRow)).toEqual([0, 2, 4, 10, 12, 14]);
  expect(rows.map(row => row.validity)).toEqual([1, 0, 0, 0, 1, 1]);
  expect(rows.map(row => row.position)).toEqual([
    [14, -4, 2],
    [NaN, NaN, NaN],
    [NaN, NaN, NaN],
    [NaN, NaN, NaN],
    [16, 1.25, 5],
    [18, 11, 6]
  ]);
  expect(rows[0].normal).toEqual([0, 1, 0]);
  expect(rows[4].normal).toEqual([-1, 0, 0]);
  expect(rows[5].color).toEqual([0.875, 1, 0.25, 0.5]);
  expect(rows.map(row => row.colorValidity)).toEqual([1, 0, 0, 0, 0, 1]);
  expect(rows.map(row => row.normalValidity)).toEqual([1, 0, 0, 0, 1, 0]);
});

it('independently brackets the optical-axis root distinct from the folded root', () => {
  const bracket = bracketFoldedLensRoot();
  expect(bracket.lower).toBeGreaterThan(0.65);
  expect(bracket.upper).toBeLessThan(0.7);
  expect(bracket.lowerResidual).toBeLessThan(0);
  expect(bracket.upperResidual).toBeGreaterThan(0);
  expect(bracket.foldedRootResidual).toBe(0);
});

it('checks the distorted oracle against a known ray under axial, range and relative depth', () => {
  const fixture = makeDistortedDepthFixture();
  const axial = unprojectDepthReference(fixture)[3];
  const range = unprojectDepthReference({...fixture, depthKind: 'ray-distance'})[3];
  const relative = unprojectDepthReference({...fixture, depthKind: 'relative'});
  for (let axis = 0; axis < 3; axis++) {
    expect(axial.position[axis]).toBeCloseTo(KNOWN_DISTORTED_RAY[axis] * 3, 11);
    expect(range.position[axis]).toBeCloseTo((KNOWN_DISTORTED_RAY[axis] * 3) / Math.sqrt(1.25), 11);
    expect(relative[3].position[axis]).toBeCloseTo(KNOWN_DISTORTED_RAY[axis], 11);
  }
  expect(relative.map(row => row.validity)).toEqual([1, 0, 1, 1]);
  expect(relative[2].position[2]).toBe(11);
});

it('validates raster shape, mode, budget, band semantics and spatial context at construction', () => {
  const {props} = makeViews();
  const refusals: [Partial<GPUDepthUnprojectionProps>, string][] = [
    [{grid: undefined}, 'grid must contain width and height'],
    [{grid: {width: 0, height: 3}}, 'grid.width must be an integer in [1, 16384]'],
    [{grid: {width: 5, height: 1.5}}, 'grid.height must be an integer in [1, 16384]'],
    [
      {grid: {width: 16384, height: 16384}},
      'grid pixel count must be an integer in [1, 268435455]'
    ],
    [{stride: 0}, 'stride must be an integer in [1, 16384]'],
    [{maximumIterations: 33}, 'maximumIterations must be an integer in [0, 32]'],
    [{depthKind: 'disparity' as never}, 'depthKind must be z-depth for the depth port'],
    [{depth: null as never}, 'depth must be a float32 buffer band'],
    [{depth: {...props.depth, format: 'uint32'} as never}, 'depth must be a float32 buffer band'],
    [{depth: {...props.depth, noDataValue: -999}}, 'depth.noDataValue must be undefined'],
    [{depth: {...props.depth, scale: 2}}, 'depth.scale and depth.offset must be 1 and 0'],
    [{output: undefined}, 'output must contain packed destinations'],
    [{output: {...props.output, status: null as never}}, 'output.status must contain complete'],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      'does not support longitude-latitude coordinates'
    ]
  ];
  for (const [overrides, message] of refusals) {
    expect(() => new GPUDepthUnprojection({...props, ...overrides})).toThrow(
      `${IDENTIFIER} ${message}`
    );
  }
});

it('refuses malformed and aliased input, point, attribute and status destinations', () => {
  const {props, view} = makeViews();
  const wrongDepth = view('wrong-depth', 'uint32', 15);
  const shortFloat = view('short-float', 'float32', 2);
  const shortMask = view('short-mask', 'uint32', 2);
  const colors = view('source-colors', 'float32x4', 15);
  const normals = view('source-normals', 'float32x3', 15);
  const painted = view('output-colors', 'float32x4', 6);
  const rotated = view('output-normals', 'float32x3', 6);
  const refusals: [Partial<GPUDepthUnprojectionProps>, string][] = [
    [
      {depth: {...props.depth, storage: {kind: 'buffer', values: wrongDepth as never}}},
      'depth.storage.values must be packed, uint32-aligned float32 GPU data'
    ],
    [{depth: {...props.depth, validity: shortMask}}, 'depth.validity must have 15 rows'],
    [{parameters: shortFloat}, 'parameters must have 25 rows'],
    [{inputComplete: shortMask}, 'inputComplete must have 1 rows'],
    [
      {output: {...props.output, positions: shortFloat as never}},
      'output.positions must be packed, uint32-aligned float32x3 GPU data'
    ],
    [{output: {...props.output, pixelRows: shortMask}}, 'output.pixelRows must have 6 rows'],
    [{output: {...props.output, validity: shortMask}}, 'output.validity must have 6 rows'],
    [{colors}, 'colors and output.colors must be supplied together'],
    [{normals}, 'normals and output.normals must be supplied together'],
    [{colorValidity: shortMask}, 'colorValidity and output.colorValidity require paired colors'],
    [
      {output: {...props.output, normalValidity: shortMask}},
      'normalValidity and output.normalValidity require paired normals'
    ],
    [{colors: painted, output: {...props.output, colors: painted}}, 'colors must have 15 rows'],
    [{colors, output: {...props.output, colors}}, 'output.colors must have 6 rows'],
    [
      {colors, colorValidity: shortMask, output: {...props.output, colors: painted}},
      'colorValidity must have 15 rows'
    ],
    [
      {colors, output: {...props.output, colors: painted, colorValidity: shortMask}},
      'output.colorValidity must have 6 rows'
    ],
    [{normals: rotated, output: {...props.output, normals: rotated}}, 'normals must have 15 rows'],
    [{normals, output: {...props.output, normals}}, 'output.normals must have 6 rows'],
    [
      {normals, normalValidity: shortMask, output: {...props.output, normals: rotated}},
      'normalValidity must have 15 rows'
    ],
    [
      {normals, output: {...props.output, normals: rotated, normalValidity: shortMask}},
      'output.normalValidity must have 6 rows'
    ],
    [
      {output: {...props.output, pixelRows: props.output.validity}},
      'output.pixelRows chunk 0 and output.validity chunk 0 logical byte ranges must not overlap'
    ],
    [
      {output: {...props.output, status: {...props.output.status, complete: props.inputComplete}}},
      'outputs must not share buffers with inputs: output.status.complete conflicts with inputComplete'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, overflow: props.inputComplete}
        } as never
      },
      'output.status.overflow has no writer'
    ]
  ];
  for (const name of ['complete', 'approximation', 'converged', 'iterationLimitReached'] as const) {
    refusals.push([
      {output: {...props.output, status: {...props.output.status, [name]: shortMask}}},
      `output.status.${name} must have 1 rows`
    ]);
  }
  for (const [overrides, message] of refusals) {
    expect(() => new GPUDepthUnprojection({...props, ...overrides})).toThrow(
      `${IDENTIFIER} ${message}`
    );
  }
});

it('allows aligned-prefix sharing across passes and rejects it within one pass', () => {
  const {props, graph, view} = makeViews({width: 1, height: 1}, 1);
  const shared = view('shared-xyz-and-status', 'uint32', 4).buffer;
  const positions = graph.createDataView(shared, {format: 'float32x3', length: 1});
  const trailing = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 12});
  const separate = new GPUDepthUnprojection({
    ...props,
    output: {...props.output, positions, status: {...props.output.status, complete: trailing}}
  });
  expect(separate.getCommandNodes(graph)).toHaveLength(3);
  expect(
    () =>
      new GPUDepthUnprojection({
        ...props,
        output: {...props.output, positions, pixelRows: trailing}
      })
  ).toThrow(
    `${IDENTIFIER} output.positions chunk 0 and output.pixelRows chunk 0 aligned binding byte ranges must not overlap`
  );
});

it('preflights binding counts and bounded dispatches before reserving scratch IDs', () => {
  for (const [limits, message] of [
    [{maxStorageBuffersPerShaderStage: 7}, 'binds 8 storage buffers'],
    [{maxComputeWorkgroupsPerDimension: 1}, 'requires 2 workgroups']
  ] as const) {
    const {props, graph, view} = makeViews({width: 257, height: 1}, 1);
    Object.assign(graph.device.limits, limits);
    const producer = new GPUDepthUnprojection(props);
    expect(() => producer.getCommandNodes(graph)).toThrow(message);
    expect(() => producer.getCommandNodes(graph)).toThrow(message);
    for (const suffix of ['frame-flags', 'inversion-issues']) {
      const name = `${IDENTIFIER}-internal-${suffix}`;
      expect(view(name, 'uint32', 1).buffer.id).toBe(name);
    }
  }
});

it('packs camera words in the documented order and refuses invalid calibrations', () => {
  expect(
    Array.from(
      getGPUDepthUnprojectionParameterValues({
        intrinsics: [2, 0.5, 3, 0, 4, 5, 0, 0, 1],
        depthScale: -2,
        depthShift: 7,
        distortion: {radial: [0.125, 0.25, 0.5], tangential: [-1, 1], tolerance: 1 / 64},
        cameraToWorld: [0, 0, 1, 10, 1, 0, 0, -4, 0, 1, 0, 2]
      })
    )
  ).toEqual([
    2,
    4,
    3,
    5,
    0.5,
    -2,
    7,
    1 / 64,
    0.125,
    0.25,
    0.5,
    -1,
    1,
    0,
    0,
    1,
    10,
    1,
    0,
    0,
    -4,
    0,
    1,
    0,
    2
  ]);
  expect(getGPUDepthUnprojectionLegacyParameterValues({intrinsics: [2, 4, 3, 5]})).toEqual(
    getGPUDepthUnprojectionParameterValues({intrinsics: [2, 0, 3, 0, 4, 5, 0, 0, 1]})
  );
  expect(
    Array.from(
      getGPUDepthUnprojectionOptionsValues({
        skew: 0.5,
        depthScale: -2,
        depthShift: 7,
        distortionTolerance: 1 / 64
      })
    )
  ).toEqual([0.5, -2, 7, 1 / 64]);
  const nearLimit = Math.fround(0.01);
  const rowRotation = (offDiagonal: number) => [
    1,
    offDiagonal,
    0,
    0,
    -offDiagonal,
    1,
    0,
    0,
    0,
    0,
    1,
    0
  ];
  const nearLimitPose = rowRotation(nearLimit);
  expect(
    Array.from(
      getGPUDepthUnprojectionParameterValues({
        intrinsics: INTRINSICS,
        cameraToWorld: nearLimitPose
      }).slice(13)
    )
  ).toEqual(nearLimitPose);
  const refusals: [Partial<GPUDepthUnprojectionParameters>, string][] = [
    [
      {intrinsics: [1]},
      'intrinsics must contain four shared pinhole words or nine row-major K values'
    ],
    [{intrinsics: [...INTRINSICS.slice(0, 8), 2]}, 'intrinsics must be upper triangular'],
    [{intrinsics: [0, ...INTRINSICS.slice(1)]}, 'intrinsics focal column must be a finite number'],
    [{intrinsics: [2, 0, 0, 0, 0, 0, 0, 0, 1]}, 'intrinsics focal row must be a finite number'],
    [
      {intrinsics: [2, 0, Infinity, 0, 4, 0, 0, 0, 1]},
      'intrinsics principal column must be a finite number'
    ],
    [
      {intrinsics: [2, 0, 0, 0, 4, 2 ** 21, 0, 0, 1]},
      'intrinsics principal row must be a finite number'
    ],
    [{intrinsics: [2, Infinity, 0, 0, 4, 0, 0, 0, 1]}, 'intrinsics skew must be a finite number'],
    [{depthScale: Infinity}, 'depthScale must be a finite number'],
    [{depthScale: 0}, 'absolute depthScale must be a finite number'],
    [{depthShift: 2 ** 25}, 'depthShift must be a finite number'],
    [{distortion: {radial: [0] as never}}, 'distortion.radial must contain three coefficients'],
    [
      {distortion: {tangential: [0] as never}},
      'distortion.tangential must contain two coefficients'
    ],
    [{distortion: {radial: [0, 5, 0]}}, 'distortion.radial[1] must be a finite number'],
    [{distortion: {tangential: [NaN, 0]}}, 'distortion.tangential[0] must be a finite number'],
    [{distortion: {tolerance: 0}}, 'distortion.tolerance must be a finite number'],
    [{cameraToWorld: [1, 0]}, 'cameraToWorld must contain twelve'],
    [
      {cameraToWorld: [1, 0, 0, Infinity, 0, 1, 0, 0, 0, 0, 1, 0]},
      'cameraToWorld[3] must be a finite number'
    ],
    [
      {cameraToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0]},
      'cameraToWorld rotation must have determinant +1'
    ],
    [
      {cameraToWorld: rowRotation(0.05)},
      'cameraToWorld rotation must have determinant +1 and orthonormal rows and columns'
    ]
  ];
  for (const [overrides, message] of refusals) {
    expect(() =>
      getGPUDepthUnprojectionParameterValues({
        intrinsics: INTRINSICS,
        ...overrides
      })
    ).toThrow(`depth-unprojection ${message}`);
  }
});

it('uses the shared record lengths and keeps both maximal kernels within eight bindings', () => {
  const {graph, props, view} = makeViews();
  const shared = {
    ...props,
    parameters: undefined,
    intrinsics: view('shared-pinhole', 'float32', 4),
    distortion: view('shared-distortion', 'float32', 5),
    cameraToWorld: view('shared-pose', 'float32', 12),
    unprojectionParameters: view('options', 'float32', 4)
  };
  const nodes = new GPUDepthUnprojection(shared).getCommandNodes(graph);
  expect(nodes).toHaveLength(3);
  const sources = getParsedKernelSources(nodes);
  const frame = sources.get(`${IDENTIFIER}-validate-frame`);
  const points = sources.get(`${IDENTIFIER}-points`);
  for (const {source} of sources.getConfigurations(`${IDENTIFIER}-validate-frame`)) {
    expect(getStorageBindingCount(source)).toBe(8);
  }
  for (const {source} of sources.getConfigurations(`${IDENTIFIER}-points`)) {
    expect(getStorageBindingCount(source)).toBe(8);
  }
  expect(frame).toContain('calibration[calibrationOffset + 10u] = lens[2u]');
  expect(points).toContain('vec3f(parameter(8u), parameter(9u), parameter(12u))');
  expect(points).toContain('vec2f(parameter(10u), parameter(11u))');

  expect(() => new GPUDepthUnprojection({...shared, parameters: props.parameters})).toThrow(
    `${IDENTIFIER} legacy parameters cannot be combined with intrinsics`
  );
  expect(() => new GPUDepthUnprojection({...shared, intrinsics: undefined})).toThrow(
    `${IDENTIFIER} intrinsics or legacy parameters must be supplied`
  );
  const invalidRecords = [
    ['intrinsics', 9, 4],
    ['distortion', 4, 5],
    ['cameraToWorld', 7, 12],
    ['unprojectionParameters', 5, 4]
  ] as const;
  for (const [name, wrongLength, expectedLength] of invalidRecords) {
    const invalid = view(`invalid-${name}`, 'float32', wrongLength);
    expect(() => new GPUDepthUnprojection({...shared, [name]: invalid})).toThrow(
      `${IDENTIFIER} ${name} must have ${expectedLength} rows`
    );
  }
});

it('preflights the resident calibration scratch before reserving graph resources', () => {
  const {graph, props, view} = makeViews({width: 1, height: 1}, 1);
  const producer = new GPUDepthUnprojection({
    ...props,
    parameters: undefined,
    intrinsics: view('resident-pinhole', 'float32', 4)
  });
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 64});
  expect(() => producer.getCommandNodes(graph)).toThrow(
    `${IDENTIFIER} resident calibration scratch needs 100 bytes`
  );
  for (const suffix of ['frame-flags', 'inversion-issues', 'calibration']) {
    const name = `${IDENTIFIER}-internal-${suffix}`;
    expect(view(name, 'uint32', 1).buffer.id).toBe(name);
  }
});

it('snapshots nested ports and bounds the maximal declaration to five dispatches', () => {
  const {graph, props, view} = makeViews();
  const pointProducer = new GPUDepthUnprojection({
    ...props,
    maximumIterations: 32,
    colors: view('input-colors', 'float32x4', 15),
    colorValidity: view('input-color-mask', 'uint32', 15),
    normals: view('input-normals', 'float32x3', 15),
    normalValidity: view('input-normal-mask', 'uint32', 15),
    output: {
      ...props.output,
      colors: view('output-colors', 'float32x4', 6),
      colorValidity: view('output-color-mask', 'uint32', 6),
      normals: view('output-normals', 'float32x3', 6),
      normalValidity: view('output-normal-mask', 'uint32', 6)
    }
  });
  props.grid.width = 1;
  props.depth.storage.values = view('replacement', 'float32', 1);
  props.output.status.complete = makeViews().props.output.status.complete;
  expect(pointProducer.pointCount).toBe(6);
  const nodes = pointProducer.getCommandNodes(graph);
  expect(nodes).toHaveLength(5);
  expect(pointProducer.getCommandNodes(graph)).toBe(nodes);
  const sources = getParsedKernelSources(nodes);
  const points = sources.get(`${IDENTIFIER}-points`);
  for (const {source} of sources.getConfigurations(`${IDENTIFIER}-points`)) {
    expect(getStorageBindingCount(source)).toBe(8);
  }
  expect(points).toContain('pixel.y * WIDTH + pixel.x');
  expect(points).toContain('positionsOutOffset + 3u * index');
  expect(points).toContain('iteration <= MAXIMUM_ITERATIONS');
  expect(points).toContain('reprojection - observed');
  expect(points).toContain('atomicOr(&inversionIssues[inversionIssuesOffset], inverse.issue)');
  expect(sources.get(`${IDENTIFIER}-validate-frame`)).toContain(
    'inversionIssues[inversionIssuesOffset] = 0u'
  );
  expect(() => pointProducer.getCommandNodes(makeViews().graph)).toThrow(
    `${IDENTIFIER} views must belong to the target graph`
  );
});

it('refuses missing or aliased value names in the named graph form', () => {
  const props = {
    grid: {width: 1, height: 1},
    depth: {values: 'depth'},
    parameters: 'parameters',
    output: {
      positions: 'positions',
      pixelRows: 'pixelRows',
      validity: 'validity',
      status: {
        complete: 'complete',
        approximation: 'approximation',
        converged: 'converged',
        iterationLimitReached: 'limit'
      }
    }
  };
  expect(() => new GPUDepthUnprojectionOperation({...props, depth: {values: ''}})).toThrow(
    'depth-unprojection inputs.depth must be a non-empty graph value name'
  );
  expect(
    () =>
      new GPUDepthUnprojectionOperation({
        ...props,
        output: {...props.output, positions: 'depth'}
      })
  ).toThrow(/depth-unprojection.*positions.*depth/);
  expect(() => new GPUDepthUnprojectionOperation({...props, intrinsics: 'intrinsics'})).toThrow(
    'depth-unprojection legacy parameters cannot be combined with intrinsics'
  );
  expect(
    () =>
      new GPUDepthUnprojectionOperation({
        ...props,
        parameters: undefined,
        intrinsics: ''
      })
  ).toThrow('depth-unprojection inputs.intrinsics must be a non-empty graph value name');
});

it('requires one raster under its physical depth interpretation in both graph forms', () => {
  const {props} = makeViews();
  expect(new GPUDepthUnprojection(props).spatialContext.units).toBe('meters');
  expect(() => new GPUDepthUnprojection({...props, depth: undefined})).toThrow(
    'supply exactly one of depth, range or relativeDepth'
  );
  expect(() => new GPUDepthUnprojection({...props, range: props.depth})).toThrow(
    'supply exactly one of depth, range or relativeDepth'
  );
  expect(() => new GPUDepthUnprojection({...props, depthKind: 'ray-distance'})).toThrow(
    'depthKind must be z-depth for the depth port'
  );
  expect(
    () =>
      new GPUDepthUnprojection({
        ...props,
        depth: undefined,
        range: props.depth,
        depthKind: 'relative'
      })
  ).toThrow('depthKind must be ray-distance for the range port');
  const operation = {
    grid: props.grid,
    range: {values: 'range-data'},
    parameters: 'parameters',
    output: {
      positions: 'positions',
      pixelRows: 'pixelRows',
      validity: 'validity',
      status: {
        complete: 'complete',
        approximation: 'approximation',
        converged: 'converged',
        iterationLimitReached: 'limit'
      }
    }
  };
  expect(() => new GPUDepthUnprojectionOperation(operation)).not.toThrow();
  expect(
    () => new GPUDepthUnprojectionOperation({...operation, relativeDepth: operation.range})
  ).toThrow('supply exactly one of depth, range or relativeDepth');
  expect(() => new GPUDepthUnprojectionOperation({...operation, depthKind: 'z-depth'})).toThrow(
    'depthKind must be ray-distance for the range port'
  );
  const spatialContext = {coordinateSpace: 'planar', metric: 'none', units: 'kilometers'} as const;
  expect(() => new GPUDepthUnprojection({...props, spatialContext})).toThrow(
    'spatialContext must use metres'
  );
  expect(() => new GPUDepthUnprojectionOperation({...operation, spatialContext})).toThrow(
    'spatialContext must use metres'
  );
});

it('refuses angular world coordinates in both graph forms', () => {
  const {props} = makeViews();
  const operation = {
    grid: props.grid,
    depth: {values: 'depth'},
    parameters: 'parameters',
    output: {
      positions: 'positions',
      pixelRows: 'pixelRows',
      validity: 'validity',
      status: {
        complete: 'complete',
        approximation: 'approximation',
        converged: 'converged',
        iterationLimitReached: 'limit'
      }
    }
  };
  for (const frame of [
    {id: 'geographic-crs', kind: 'crs', crs: ' epsg:4326 '},
    {id: 'custom-angular', kind: 'crs', unit: {name: 'degree', degreesPerUnit: 1}},
    {id: 'mislabelled-crs', kind: 'crs', crs: 'OGC:CRS84', unit: {name: 'meters', metersPerUnit: 1}}
  ] as const) {
    const spatialContext = {coordinateSpace: 'planar', metric: 'none', frame} as const;
    const message = 'spatialContext.frame must use linear units for world XYZ';
    expect(() => new GPUDepthUnprojection({...props, spatialContext})).toThrow(message);
    expect(() => new GPUDepthUnprojectionOperation({...operation, spatialContext})).toThrow(
      message
    );
  }
  for (const [crs, message] of [
    ['urn:ogc:def:crs:EPSG::4326', 'spatialContext.frame must use linear units for world XYZ'],
    ['+proj=longlat +datum=WGS84', 'spatialContext.frame must use linear units for world XYZ'],
    ['+proj=utm +zone=32 +units=ft', 'spatialContext must use metres']
  ]) {
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame: {id: 'mislabelled-crs', kind: 'crs', crs, unit: {name: 'metre', metersPerUnit: 1}}
    } as const;
    expect.soft(() => new GPUDepthUnprojection({...props, spatialContext}), crs).toThrow(message);
    expect
      .soft(() => new GPUDepthUnprojectionOperation({...operation, spatialContext}), crs)
      .toThrow(message);
  }
  for (const crs of ['EPSG:32632', 'urn:ogc:def:crs:EPSG::32632', '+proj=utm +zone=32 +units=m']) {
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame: {id: 'metric-crs', kind: 'crs', crs, unit: {name: 'metre', metersPerUnit: 1}}
    } as const;
    expect(() => new GPUDepthUnprojection({...props, spatialContext}), crs).not.toThrow();
    expect(
      () => new GPUDepthUnprojectionOperation({...operation, spatialContext}),
      crs
    ).not.toThrow();
  }
});

it('gives the principal ray the same finite XYZ in both pinhole encodings', () => {
  for (const intrinsics of [
    [2, 3, 0, 0],
    [2, 0, 0, 0, 3, 0, 0, 0, 1]
  ]) {
    const [point] = unprojectDepthReference({
      width: 1,
      height: 1,
      depth: Float32Array.of(1),
      parameters: {intrinsics}
    });
    expect.soft(point.position).toEqual([0, 0, 1]);
    expect.soft(point.validity).toBe(1);
  }
});

it('distinguishes axial depth limits from independent attribute limits', () => {
  const points = unprojectDepthReference({
    width: 6,
    height: 1,
    depth: Float32Array.of(2 ** -127, 2 ** -126, 2 ** 48, 2 ** 49, 1, 1),
    parameters: {intrinsics: [1, 0, 0, 0, 1, 0, 0, 0, 1]},
    normals: Float32Array.of(
      1,
      0,
      0,
      0,
      -(2 ** -60),
      0,
      0,
      0,
      2 ** 60,
      1,
      0,
      0,
      2 ** 61,
      0,
      0,
      0,
      0,
      0
    )
  });
  expect.soft(points.map(point => point.validity)).toEqual([0, 1, 1, 0, 1, 1]);
  expect.soft(points.map(point => point.normalValidity)).toEqual([0, 1, 1, 0, 0, 0]);
  expect.soft(points.map(point => point.position)).toEqual([
    [NaN, NaN, NaN],
    [2 ** -126, 0, 2 ** -126],
    [2 ** 49, 0, 2 ** 48],
    [NaN, NaN, NaN],
    [4, 0, 1],
    [5, 0, 1]
  ]);
  expect(points.map(point => point.normal)).toEqual([
    [0, 0, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ]);
});
