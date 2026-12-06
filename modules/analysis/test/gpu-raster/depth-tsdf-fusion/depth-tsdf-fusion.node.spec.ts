// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  GPUDepthTSDFFusion,
  GPUTSDFESDF,
  getGPUDepthTSDFFusionParameterValues,
  getGPUDepthTSDFSurfaceGrid,
  type GPUDepthTSDFFusionProps,
  type GPUDepthTSDFFusionSettings,
  type GPUTSDFESDFProps
} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeSphereESDFOracle,
  createSeededDepthSamples,
  createSeededESDFSamples,
  fuseDepthOnCPU,
  IDENTITY_POSE,
  renderSphereFrame,
  SIDE_POSE,
  type OracleFrame,
  type OracleGrid
} from './depth-tsdf-oracle';

const CAMERA = {intrinsics: [1, 1, 0, 0], cameraToWorld: IDENTITY_POSE} as const;
const SETTINGS = {truncation: 0.5, maximumWeight: 1};

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends VertexFormat>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const distances = graph.createDataView(
    graph.importBuffer({id: 'distances', byteLength: 32, usage: Buffer.STORAGE}),
    {format: 'float32', length: 8}
  );
  const weights = graph.createDataView(
    graph.importBuffer({id: 'weights', byteLength: 32, usage: Buffer.STORAGE}),
    {format: 'float32', length: 8}
  );
  const dimensions: [number, number, number] = [2, 2, 2];
  const props = {
    ...SETTINGS,
    ...CAMERA,
    grid: {dimensions, parameters: view('placement', 'float32', 4)},
    image: {width: 2, height: 1},
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: view('pixels', 'float32', 2)},
      validity: view('depth-validity', 'uint32', 2)
    },
    output: {
      distances,
      weights,
      validity: view('voxel-validity', 'uint32', 8),
      status: {
        count: view('count', 'uint32', 1),
        invalidCount: view('invalid-count', 'uint32', 1),
        invalidParameters: view('invalid-parameters', 'uint32', 1),
        inputIncomplete: view('input-incomplete', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  } satisfies GPUDepthTSDFFusionProps;
  const esdfProps: GPUTSDFESDFProps = {
    grid: props.grid,
    distances,
    validity: props.output.validity,
    maximumDistanceInVoxels: 2,
    output: {
      distances: view('metric-distances', 'float32', 8),
      validity: view('metric-validity', 'uint32', 8),
      status: {
        invalidParameters: view('metric-invalid-parameters', 'uint32', 1),
        inputIncomplete: view('metric-input-incomplete', 'uint32', 1),
        complete: view('metric-complete', 'uint32', 1),
        approximation: view('metric-approximation', 'uint32', 1)
      }
    }
  };
  return {graph, props, dimensions, esdfProps, view};
}

describe('depth TSDF analytic oracles', () => {
  it('integrates the near sphere hit, clips signs and lets new observations change capped state', () => {
    const grid: OracleGrid = {origin: [-0.25, -0.25, 1.25], voxelSize: 0.5, dimensions: [1, 1, 6]};
    const firstFrame = renderSphereFrame(1, 1, CAMERA);
    expect([...firstFrame.depth]).toEqual([2]);
    const first = fuseDepthOnCPU(grid, {...firstFrame, color: new Float32Array([1, 0, 0])}, 0.5, 1);
    expect([...first.distances]).toEqual([1, 0, -1, 1, 1, 1]);
    expect([...first.validity]).toEqual([1, 1, 1, 0, 0, 0]);
    expect(first.count).toBe(3);
    const second = fuseDepthOnCPU(
      grid,
      {
        ...firstFrame,
        depth: new Float32Array([2.5]),
        color: new Float32Array([0, 0, 1])
      },
      0.5,
      1,
      first
    );
    expect([...second.distances]).toEqual([1, 0.5, -0.5, -1, 1, 1]);
    expect([...second.weights]).toEqual([1, 1, 1, 1, 0, 0]);
    expect([...second.color.slice(0, 16)]).toEqual([
      1, 0, 0, 1, 0.5, 0, 0.5, 1, 0.5, 0, 0.5, 1, 0, 0, 1, 1
    ]);
  });

  it('projects calibrated range onto the pixel ray before taking camera-Z distance', () => {
    const grid: OracleGrid = {origin: [2.75, -0.25, 3.25], voxelSize: 0.5, dimensions: [1, 1, 3]};
    const frame: OracleFrame = {
      width: 1,
      height: 1,
      camera: {...CAMERA, intrinsics: [1, 1, -0.75, 0]},
      range: new Float32Array([9]),
      scale: 0.5,
      offset: 0.5
    };
    expect([...fuseDepthOnCPU(grid, frame, 0.5, 1).distances]).toEqual([1, 0, -1]);
  });

  it('matches the encoded nodata sentinel and ignores NaN distance at zero prior weight', () => {
    const grid: OracleGrid = {origin: [-0.5, -0.5, 0.5], voxelSize: 1, dimensions: [1, 1, 1]};
    const frame: OracleFrame = {
      width: 1,
      height: 1,
      camera: CAMERA,
      depth: Float32Array.of(1.1),
      noDataValue: 1.1
    };
    expect(frame.depth[0]).not.toBe(frame.noDataValue);
    const prior = fuseDepthOnCPU(grid, frame, 0.5, 4);
    expect(prior.count).toBe(0);
    expect(prior.validity[0]).toBe(0);
    expect(prior.weights[0]).toBe(0);
    prior.distances[0] = NaN;
    prior.color.fill(NaN, 0, 3);
    const updated = fuseDepthOnCPU(
      grid,
      {
        ...frame,
        depth: Float32Array.of(1.25),
        color: Float32Array.of(1, 0.5, 0)
      },
      0.5,
      4,
      prior
    );
    expect(updated.distances[0]).toBe(0.5);
    expect(updated.weights[0]).toBe(1);
    expect(updated.validity[0]).toBe(1);
    expect([...updated.color]).toEqual([1, 0.5, 0, 1]);
  });

  it('measures Euclidean distance to subvoxel signs and skips unknown or distant queries', () => {
    const grid: OracleGrid = {origin: [0, 0, 0], voxelSize: 0.5, dimensions: [3, 3, 3]};
    const distances = new Float64Array(27).fill(0.75);
    const validity = new Uint32Array(27);
    for (const row of [0, 1, 13, 26]) validity[row] = 1;
    distances[0] = -0.25;
    const metric = computeSphereESDFOracle(grid, {distances, validity}, 2);
    expect(metric.seeds).toEqual([[0.25, 0, 0]]);
    expect(metric.distances[0]).toBe(-0.125);
    expect(metric.distances[1]).toBe(0.375);
    expect(metric.distances[13]).toBeCloseTo(Math.sqrt(0.75 ** 2 + 2) / 2, 12);
    expect(metric.validity[26]).toBe(0);
    expect(metric.validity[3]).toBe(0);
    expect(metric.distances[26]).toBeNaN();
  });
});

describe('depth TSDF construction', () => {
  it('packs only fusion settings and rejects invalid values', () => {
    expect([...getGPUDepthTSDFFusionParameterValues(SETTINGS)]).toEqual([0.5, 1]);
    const refusals: [Partial<GPUDepthTSDFFusionSettings>, string][] = [
      [{truncation: 0}, 'truncation must be a finite number in'],
      [{maximumWeight: 0.5}, 'maximumWeight must be a finite number in [1, 8388608]']
    ];
    for (const [change, message] of refusals) {
      expect(() => getGPUDepthTSDFFusionParameterValues({...SETTINGS, ...change})).toThrow(
        `depth-tsdf-fusion ${message}`
      );
    }
  });

  it('accepts the shared static and resident camera records with separate fusion settings', () => {
    const {props, view} = createFixture();
    const pose = Float32Array.of(1.00001, 0, 0, 3, 0, 1, 0, 0, 0, 0, 1, 4);
    expect(
      new GPUDepthTSDFFusion({
        ...props,
        cameraToWorld: pose,
        intrinsics: [2, 3, 0, 0]
      }).cellCount
    ).toBe(8);
    expect(
      new GPUDepthTSDFFusion({
        ...props,
        cameraToWorld: SIDE_POSE,
        intrinsics: [12, 11, 7.25, 5.125]
      }).cellCount
    ).toBe(8);
    const resident = {
      ...props,
      truncation: undefined,
      maximumWeight: undefined,
      cameraToWorld: view('shared-pose', 'float32', 12),
      intrinsics: view('shared-pinhole', 'float32', 4),
      parameters: view('fusion-settings-only', 'float32', 2)
    };
    expect(new GPUDepthTSDFFusion(resident).cellCount).toBe(8);
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...resident,
          cameraToWorld: view('short-pose', 'float32', 11)
        })
    ).toThrow('depth-tsdf-fusion cameraToWorld must have 12 rows');
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...resident,
          intrinsics: view('short-pinhole', 'float32', 3)
        })
    ).toThrow('depth-tsdf-fusion intrinsics must have 4 rows');
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...resident,
          parameters: view('camera-packed-with-settings', 'float32', 18)
        })
    ).toThrow('depth-tsdf-fusion parameters must have 2 rows');
    const hostRefusals: [Partial<GPUDepthTSDFFusionProps>, string][] = [
      [{intrinsics: [1, 0, 0, 0, 1, 0, 0, 0, 1]}, 'intrinsics must have four values'],
      [{intrinsics: [0, 1, 0, 0]}, 'intrinsics.fx must be a finite number in'],
      [{intrinsics: [1, 1, NaN, 0]}, 'intrinsics.cx must be a finite number in'],
      [
        {cameraToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
        'cameraToWorld must have 12 row-major values'
      ],
      [{cameraToWorld: [NaN, ...IDENTITY_POSE.slice(1)]}, 'pose[0] must be a finite number in'],
      [{cameraToWorld: [-1, ...IDENTITY_POSE.slice(1)]}, 'pose rotation must have determinant +1']
    ];
    for (const [change, message] of hostRefusals) {
      expect(
        () => new GPUDepthTSDFFusion({...props, ...change} as GPUDepthTSDFFusionProps)
      ).toThrow(`depth-tsdf-fusion ${message}`);
    }
  });

  it('uses voxel-centre placement for isosurface sampling', () => {
    expect(getGPUDepthTSDFSurfaceGrid([3, 4, 5], {origin: [-2, 1, 3], voxelSize: 0.5})).toEqual({
      nx: 3,
      ny: 4,
      nz: 5,
      origin: [-1.75, 1.25, 3.25],
      spacing: [0.5, 0.5, 0.5]
    });
    expect(() => getGPUDepthTSDFSurfaceGrid([1, 2, 2], {origin: [0, 0, 0], voxelSize: 1})).toThrow(
      'depth-tsdf-fusion grid.dimensions must be at least 2 on each surface axis'
    );
  });

  it('rejects a corner-to-centre shift lost by float32 rounding', () => {
    const corner = 1_048_576;
    const voxelSize = 0.125;
    expect(Math.fround(corner + voxelSize)).toBe(corner + voxelSize);
    expect(() =>
      getGPUDepthTSDFSurfaceGrid([2, 2, 2], {origin: [corner, 0, 0], voxelSize})
    ).toThrow(
      'depth-tsdf-fusion origin[0] and voxelSize must give an exact float32 half-voxel shift'
    );
  });

  it('refuses a declared foot grid for fusion and metric ESDF', () => {
    const {props, esdfProps} = createFixture();
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'native',
      frame: {id: 'foot-grid', kind: 'crs', unit: {name: 'foot', metersPerUnit: 0.3048}}
    } as const;
    expect(() => new GPUDepthTSDFFusion({...props, spatialContext})).toThrow(
      'depth-tsdf-fusion spatialContext.frame.unit.metersPerUnit must be 1 for a metre grid'
    );
    expect(() => new GPUTSDFESDF({...esdfProps, spatialContext})).toThrow(
      'tsdf-esdf spatialContext.frame.unit.metersPerUnit must be 1 for a metre grid'
    );
  });

  it('rejects unsupported grid sizes, image shapes, band metadata and raster views', () => {
    const {props, view} = createFixture();
    const refusals: [Partial<GPUDepthTSDFFusionProps>, string | RegExp][] = [
      [{grid: undefined}, 'depth-tsdf-fusion grid must be given'],
      [
        {grid: {...props.grid, dimensions: [1, 2] as never}},
        'depth-tsdf-fusion grid.dimensions must have exactly 3 axes'
      ],
      [
        {grid: {...props.grid, dimensions: [0, 2, 2]}},
        'depth-tsdf-fusion grid.dimensions[0] must be an integer in [1, 8192]'
      ],
      [
        {grid: {...props.grid, dimensions: [4096, 1025, 1]}},
        'depth-tsdf-fusion grid cell count must be at most 4194304'
      ],
      [
        {grid: {...props.grid, parameters: view('short-grid', 'float32', 3)}},
        'depth-tsdf-fusion grid.parameters must have 4 rows'
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        'depth-tsdf-fusion does not support longitude-latitude coordinates'
      ],
      [{image: undefined}, 'depth-tsdf-fusion image must declare width and height'],
      [
        {image: {width: 0, height: 1}},
        'depth-tsdf-fusion image.width must be an integer in [1, 8192]'
      ],
      [
        {image: {width: 2, height: 8193}},
        'depth-tsdf-fusion image.height must be an integer in [1, 8192]'
      ],
      [
        {image: {width: 4096, height: 1025}},
        'depth-tsdf-fusion image.width * image.height must be at most 4194304'
      ],
      [{reset: 1 as never}, 'depth-tsdf-fusion reset must be a boolean'],
      [
        {depth: undefined},
        'depth-tsdf-fusion exactly one of depth or range must be a packed float32 raster buffer band'
      ],
      [
        {range: props.depth},
        'depth-tsdf-fusion exactly one of depth or range must be a packed float32 raster buffer band'
      ],
      [{depth: {...props.depth, id: ''}}, 'depth-tsdf-fusion depth.id must be nonempty'],
      [
        {depth: {...props.depth, format: 'uint32' as never}},
        'depth-tsdf-fusion depth.format must be float32'
      ],
      [
        {depth: {...props.depth, storage: {} as never}},
        'depth-tsdf-fusion depth.storage.kind must be buffer'
      ],
      [
        {
          depth: {
            ...props.depth,
            storage: {kind: 'buffer', values: view('wrong-depth', 'uint32', 2) as never}
          }
        },
        /depth-tsdf-fusion depth.storage.values must be packed.*float32/
      ],
      [
        {depth: {...props.depth, validity: view('short-depth-validity', 'uint32', 1)}},
        'depth-tsdf-fusion depth.validity must have 2 rows'
      ],
      [
        {depth: {...props.depth, scale: Infinity}},
        'depth-tsdf-fusion depth.scale must be a finite number in'
      ],
      [
        {depth: {...props.depth, offset: Infinity}},
        'depth-tsdf-fusion depth.offset must be a finite number in'
      ],
      [
        {depth: {...props.depth, noDataValue: Infinity}},
        'depth-tsdf-fusion depth.noDataValue must be a finite number in'
      ],
      [
        {inputComplete: view('bad-input-complete', 'uint32', 2)},
        'depth-tsdf-fusion inputComplete must have 1 rows'
      ],
      [{color: view('bad-pixel-rgb', 'float32x3', 1)}, 'depth-tsdf-fusion color must have 2 rows']
    ];
    for (const [change, message] of refusals) {
      expect(
        () => new GPUDepthTSDFFusion({...props, ...change} as GPUDepthTSDFFusionProps)
      ).toThrow(message);
    }
    expect(new GPUDepthTSDFFusion({...props, depth: undefined, range: props.depth}).cellCount).toBe(
      8
    );
    expect(
      () => new GPUDepthTSDFFusion({...props, depthKind: 'range'} as GPUDepthTSDFFusionProps)
    ).toThrow(
      'depth-tsdf-fusion depthKind is unsupported; use the depth port for axial Z or the range port for ray length'
    );
  });

  it('rejects overlapping ports, transient state, unmatched colour and unsupported statuses', () => {
    const {props, view} = createFixture();
    const make = (change: Partial<GPUDepthTSDFFusionProps['output']>) =>
      new GPUDepthTSDFFusion({...props, output: {...props.output, ...change}});
    expect(() => new GPUDepthTSDFFusion({...props, output: undefined as never})).toThrow(
      'depth-tsdf-fusion output must be given'
    );
    expect(() => make({distances: view('temporary-state', 'float32', 8)})).toThrow(
      'depth-tsdf-fusion output.distances must use an imported nontransient buffer'
    );
    expect(() => make({distances: view('short-distances', 'float32', 7)})).toThrow(
      'depth-tsdf-fusion output.distances must have 8 rows'
    );
    expect(() => make({weights: view('short-weights', 'float32', 7)})).toThrow(
      'depth-tsdf-fusion output.weights must have 8 rows'
    );
    expect(() => make({weights: props.output.distances})).toThrow(
      /depth-tsdf-fusion.*output.distances.*output.weights/
    );
    expect(() => make({validity: view('short-validity', 'uint32', 7)})).toThrow(
      'depth-tsdf-fusion output.validity must have 8 rows'
    );
    expect(() => make({color: view('unpaired-color-state', 'float32x4', 8)})).toThrow(
      'depth-tsdf-fusion color and output.color must be supplied together'
    );
    const color = view('pixel-rgb', 'float32x3', 2);
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...props,
          color,
          output: {...props.output, color: view('short-color-state', 'float32x4', 7)}
        })
    ).toThrow('depth-tsdf-fusion output.color must have 8 rows');
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...props,
          color,
          output: {...props.output, color: view('temporary-color-state', 'float32x4', 8)}
        })
    ).toThrow('depth-tsdf-fusion output.color must use an imported nontransient buffer');
    expect(() => make({status: undefined as never})).toThrow(
      'depth-tsdf-fusion output.status must provide five one-row uint32 views'
    );
    expect(() =>
      make({status: {...props.output.status, complete: view('long-complete', 'uint32', 2)}})
    ).toThrow('depth-tsdf-fusion output.status.complete must have 1 rows');
    expect(() =>
      make({status: {...props.output.status, overflow: props.output.status.count} as never})
    ).toThrow(/depth-tsdf-fusion.*output.status.overflow/);
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...props,
          inputComplete: props.output.status.complete
        })
    ).toThrow(/depth-tsdf-fusion.*output.status.complete conflicts with inputComplete/);
    expect(
      () =>
        new GPUDepthTSDFFusion({
          ...props,
          parameters: view('ambiguous-frame', 'float32', 18)
        } as unknown as GPUDepthTSDFFusionProps)
    ).toThrow('depth-tsdf-fusion parameters must be supplied without truncation or maximumWeight');
  });

  it('snapshots construction fields and binds one writer per voxel', () => {
    const {graph, props, dimensions, view} = createFixture();
    const fusion = new GPUDepthTSDFFusion(props);
    dimensions[0] = 1;
    props.image.width = 4;
    props.depth.validity = view('mutated-depth-validity', 'uint32', 1);
    props.output.status.complete = view('mutated-complete', 'uint32', 2);
    const sources = getParsedKernelSources(fusion.getCommandNodes(graph));
    const integration = 'depth-tsdf-fusion-integrate';
    expect(fusion.cellCount).toBe(8);
    expect(sources.constantsById.get(integration)).toMatchObject({
      WIDTH: 2,
      HEIGHT: 2,
      DEPTH: 2,
      IMAGE_WIDTH: 2,
      INVOCATION_COUNT: 8
    });
    expect(sources.get(integration)).toContain('let distanceWord = distancesOffset + index;');
    expect(sources.get(integration)).toContain(
      'weights[weightWord] = min(nextWeight, maximumWeight);'
    );
    expect(sources.get(integration)).toContain('counters: array<atomic<u32>>');
  });

  it('validates the ESDF radius, work, aliases and status layout', () => {
    const {esdfProps, view} = createFixture();
    expect(() => new GPUTSDFESDF({...esdfProps, maximumDistanceInVoxels: 33})).toThrow(
      'tsdf-esdf maximumDistanceInVoxels must be an integer in [1, 32]'
    );
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          maximumDistanceInVoxels: 32,
          grid: {...esdfProps.grid, dimensions: [128, 128, 128]}
        })
    ).toThrow(
      'tsdf-esdf grid and maximumDistanceInVoxels neighbourhood visits must be at most 268435456'
    );
    expect(
      () => new GPUTSDFESDF({...esdfProps, distances: view('short-tsdf', 'float32', 7)})
    ).toThrow('tsdf-esdf distances must have 8 rows');
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          validity: view('short-esdf-source-validity', 'uint32', 7)
        })
    ).toThrow('tsdf-esdf validity must have 8 rows');
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          inputComplete: view('long-esdf-certificate', 'uint32', 2)
        })
    ).toThrow('tsdf-esdf inputComplete must have 1 rows');
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          output: {...esdfProps.output, distances: esdfProps.distances}
        })
    ).toThrow(
      'tsdf-esdf outputs must not share buffers with inputs: output.distances conflicts with distances'
    );
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          output: {...esdfProps.output, status: undefined as never}
        })
    ).toThrow('tsdf-esdf output.status must provide four one-row uint32 views');
    expect(
      () =>
        new GPUTSDFESDF({
          ...esdfProps,
          output: {
            ...esdfProps.output,
            status: {
              ...esdfProps.output.status,
              approximation: view('long-approximation', 'uint32', 2)
            }
          }
        })
    ).toThrow('tsdf-esdf output.status.approximation must have 1 rows');
  });
});

it('rejects a float32 shear beyond the shared rigidity tolerance on the host route', () => {
  const {props} = createFixture();
  const shear = Float32Array.from(IDENTITY_POSE);
  shear[1] = 0.0020005;
  expect(shear[1]).toBeGreaterThan(0.002);
  expect(() => new GPUDepthTSDFFusion({...props, cameraToWorld: shear})).toThrow(
    /^depth-tsdf-fusion (pose|cameraToWorld) rotation.*orthonormal.*0\.002/
  );
});

it('matches closed-form depth and range samples on 24 reprojected frames per form', () => {
  for (const asRange of [false, true]) {
    for (const {grid, frame, truncation, maximumWeight, expected} of createSeededDepthSamples(
      asRange
    )) {
      const actual = fuseDepthOnCPU(grid, frame, truncation, maximumWeight);
      expect({...actual, distances: expected.distances}).toEqual(expected);
      // The independent fixed-pixel formula and the camera path use fewer than 32 f64
      // roundoff units at the fixture's maximum depth and normalizing scale.
      const tolerance = (32 * Number.EPSILON * 3) / truncation;
      for (const [cell, distance] of actual.distances.entries()) {
        expect(Math.abs(distance - expected.distances[cell])).toBeLessThanOrEqual(tolerance);
      }
      expect([...getGPUDepthTSDFFusionParameterValues({truncation, maximumWeight})]).toEqual([
        truncation,
        maximumWeight
      ]);
    }
  }
});

it('agrees with an analytic single crossing on each axis and skips an unobserved endpoint', () => {
  for (const {grid, radius, distances, validity, expected} of createSeededESDFSamples()) {
    const actual = computeSphereESDFOracle(grid, {distances, validity}, radius);
    expect(actual.validity).toEqual(expected.validity);
    for (const [cell, distance] of actual.distances.entries()) {
      if (expected.validity[cell] === 0) {
        expect(distance).toBeNaN();
      } else {
        // One divide, three squares and their norm at radius at most two voxels.
        expect(Math.abs(distance - expected.distances[cell])).toBeLessThanOrEqual(
          16 * Number.EPSILON
        );
      }
    }
  }
});

it('does not mark malformed nonzero prior state valid in the float64 reference', () => {
  const [fixture] = createSeededDepthSamples(false);
  const grid: OracleGrid = {
    origin: [-0.5, -0.5, 0.5],
    dimensions: [1, 1, 1],
    voxelSize: 1
  };
  const frame: OracleFrame = {
    width: 1,
    height: 1,
    camera: CAMERA,
    depth: Float32Array.of(1.25)
  };
  const prior = {
    distances: Float64Array.of(NaN),
    weights: Float64Array.of(1),
    validity: Uint32Array.of(1),
    color: new Float64Array(4),
    count: 1,
    invalidCount: 0
  };
  expect(fuseDepthOnCPU(grid, frame, fixture.truncation, fixture.maximumWeight, prior)).toEqual({
    ...prior,
    validity: Uint32Array.of(0),
    count: 0,
    invalidCount: 1
  });
});

it('admits the exact fixed TSDF cell and image limits before validating output lengths', () => {
  const {graph, props, view} = createFixture();
  const length = 4194304;
  const persistent = (id: string) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format: 'float32',
      length
    });
  const maximum = {
    ...props,
    grid: {...props.grid, dimensions: [8192, 512, 1] as const},
    image: {width: 8192, height: 512},
    depth: {
      ...props.depth,
      validity: undefined,
      storage: {
        kind: 'buffer' as const,
        values: view('maximum-depth', 'float32', length)
      }
    },
    output: {
      ...props.output,
      distances: persistent('maximum-distances'),
      weights: persistent('maximum-weights'),
      validity: view('maximum-validity', 'uint32', length)
    }
  };
  expect(new GPUDepthTSDFFusion(maximum).cellCount).toBe(length);
  expect(() => new GPUDepthTSDFFusion({...maximum, image: {width: 8193, height: 1}})).toThrow(
    'depth-tsdf-fusion image.width must be an integer in [1, 8192]'
  );
  expect(
    () =>
      new GPUDepthTSDFFusion({
        ...maximum,
        grid: {...maximum.grid, dimensions: [1, 8193, 1]}
      })
  ).toThrow('depth-tsdf-fusion grid.dimensions[1] must be an integer in [1, 8192]');
});

it('maps 24 asymmetric corner grids to their analytic first and last voxel centres', () => {
  let seed = 0x8474a1c9;
  const sample = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed >>> 24;
  };
  for (let sampleIndex = 0; sampleIndex < 24; sampleIndex++) {
    const dimensions = [2 + (sample() % 9), 11 + (sample() % 9), 21 + (sample() % 9)] as const;
    const origin = [-1 - sample() / 16, 1 + sample() / 8, 3 + sample() / 2] as const;
    const voxelSize = 2 ** ((sample() % 6) - 4);
    const surface = getGPUDepthTSDFSurfaceGrid(dimensions, {
      origin,
      voxelSize
    });
    expect([surface.nx, surface.ny, surface.nz]).toEqual([...dimensions]);
    expect(surface.spacing).toEqual([voxelSize, voxelSize, voxelSize]);
    // All placement coordinates and displacements are exactly representable dyadics.
    for (const [axis, count] of dimensions.entries()) {
      expect(surface.origin[axis]).toBe(origin[axis] + voxelSize / 2);
      expect(surface.origin[axis] + surface.spacing[axis] * (count - 1)).toBe(
        origin[axis] + voxelSize * (count - 0.5)
      );
    }
  }
});

it('reports missing output, conflicting parameter forms, and each status word layout', () => {
  const {props, esdfProps, view} = createFixture();
  expect(() => new GPUDepthTSDFFusion({...props, output: undefined as never})).toThrow(
    'depth-tsdf-fusion output must be given'
  );
  expect(
    () =>
      new GPUDepthTSDFFusion({
        ...props,
        parameters: view('conflicting-settings', 'float32', 2) as never
      })
  ).toThrow('depth-tsdf-fusion parameters must be supplied without truncation or maximumWeight');
  expect(() => new GPUTSDFESDF({...esdfProps, output: undefined as never})).toThrow(
    'tsdf-esdf output must be given'
  );
  for (const field of Object.keys(props.output.status)) {
    const status = {...props.output.status, [field]: view(`wide-fusion-${field}`, 'uint32', 2)};
    expect(() => new GPUDepthTSDFFusion({...props, output: {...props.output, status}})).toThrow(
      `depth-tsdf-fusion output.status.${field} must have 1 rows`
    );
  }
  for (const field of Object.keys(esdfProps.output.status)) {
    const status = {...esdfProps.output.status, [field]: view(`wide-esdf-${field}`, 'uint32', 2)};
    expect(() => new GPUTSDFESDF({...esdfProps, output: {...esdfProps.output, status}})).toThrow(
      `tsdf-esdf output.status.${field} must have 1 rows`
    );
  }
});

it('rejects the same encoded Gram-diagonal excess on the host route', () => {
  const {props} = createFixture();
  const offDiagonal = Math.fround(Math.sqrt(0.002));
  const pose = Float32Array.of(1, -offDiagonal, 0, 0, offDiagonal, 1, 0, 0, 0, 0, 1, 0);
  expect(offDiagonal ** 2).toBeGreaterThan(0.002);
  expect(Math.fround(1 + offDiagonal ** 2) - 1).toBeLessThan(0.002);
  expect(() => new GPUDepthTSDFFusion({...props, cameraToWorld: pose})).toThrow(
    /^depth-tsdf-fusion pose rotation.*0\.002/
  );
});

it('keeps a positive squared offset when a transverse axis consumes all of the ESDF radius', () => {
  const grid: OracleGrid = {dimensions: [2, 2, 1], origin: [0, 0, 0], voxelSize: 1};
  const tiny = 2 ** -100;
  const field = {
    distances: Float32Array.of(-tiny, 1, -tiny, 1),
    validity: Uint32Array.of(1, 1, 1, 0)
  };
  const result = computeSphereESDFOracle(grid, field, 1);
  expect(result.validity[2]).toBe(0);
  expect(result.distances[2]).toBeNaN();
});

it('retains a zero surface in the float64 oracle after a common translation', () => {
  const halfSize = 2 ** -62;
  for (const translation of [0, 2 ** 60]) {
    const grid: OracleGrid = {
      dimensions: [1, 1, 1],
      origin: [-halfSize, -halfSize, translation],
      voxelSize: 2 * halfSize
    };
    const frame: OracleFrame = {
      width: 1,
      height: 1,
      camera: {...CAMERA, cameraToWorld: [...IDENTITY_POSE.slice(0, 11), translation]},
      depth: Float32Array.of(halfSize)
    };
    const volume = fuseDepthOnCPU(grid, frame, halfSize, 1);
    expect([...volume.distances]).toEqual([0]);
    expect([...volume.validity]).toEqual([1]);
  }
});
