// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH,
  GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS,
  GPUTerrainTraversabilityCost,
  getGPUTerrainTraversabilityCostParameterValues,
  type GPUTerrainTraversabilityCostProps,
  type GPUTerrainTraversabilityCostSettings
} from '../../../src/gpu-terrain/traversability-cost/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTraversabilityReference,
  PLANE,
  PLANE_GRID,
  STEP,
  STEP_GRID,
  TOBLER_PROFILE,
  WHEELCHAIR_PROFILE
} from './traversability-cost-reference';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = {...PLANE_GRID};
  const count = grid.width * grid.height;
  const values = createTransientView(graph, 'elevation', 'float32', count);
  const elevation: GPURasterBand<'float32'> = {
    id: 'elevation',
    format: 'float32',
    storage: {kind: 'buffer', values},
    validity: createTransientView(graph, 'elevation-validity', 'uint32', count)
  };
  const surfaceClasses: GPURasterBand<'uint32'> = {
    id: 'classes',
    format: 'uint32',
    storage: {kind: 'buffer', values: createTransientView(graph, 'labels', 'uint32', count)}
  };
  const output = {
    isotropicCost: createTransientView(graph, 'isotropic-cost', 'float32', count),
    validity: createTransientView(graph, 'validity', 'uint32', count),
    directionalCosts: createTransientView(graph, 'directional-costs', 'float32', count * 8),
    impassableMask: createTransientView(graph, 'impassable-mask', 'uint32', count),
    status: {invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)}
  };
  const props = {
    id: 'trav-test',
    grid,
    elevation,
    surfaceClasses,
    parameters: createTransientView(
      graph,
      'settings',
      'float32',
      GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH
    ),
    output
  };
  return {device, graph, props, values};
}

it('matches the closed-form eastward time on a flat elevated Web Mercator row', () => {
  const reference = computeTraversabilityReference({
    grid: {
      ...PLANE_GRID,
      width: 2,
      height: 1,
      affine: [100, 0, 0, 0, -200, 8000000],
      pixelInterpretation: 'point'
    },
    elevation: Float32Array.of(0, 0),
    profile: {speedKilometresPerHour: 3.6},
    cellSizeMode: 'web-mercator'
  });
  // At northing 8e6 m, inverse Mercator gives latitude 1.015000451846216 radians.
  // The ellipsoidal ground distance is 100 * cos(latitude) * N(latitude) / a.
  expect(reference.directionalCosts[0]).toBeCloseTo(52.889859131092074, 10);
});

it('allows disjoint output slices in separate passes and rejects true overlap', () => {
  const {device, graph, props} = createFixture();
  try {
    const buffer = graph.createTransientBuffer({
      id: 'shared-outputs',
      byteLength: 512,
      usage: Buffer.STORAGE
    });
    const isotropicCost = graph.createDataView(buffer, {
      format: 'float32',
      length: 20,
      byteOffset: 0
    });
    const mask = (byteOffset: number) =>
      graph.createDataView(buffer, {format: 'uint32', length: 20, byteOffset});
    const create = (byteOffset: number) =>
      new GPUTerrainTraversabilityCost({
        ...props,
        output: {...props.output, isotropicCost, impassableMask: mask(byteOffset)}
      });
    expect(() => create(0)).toThrow(/trav-test .*logical byte ranges must not overlap/);
    expect(() => graph.add(create(256))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('preflights the conversion dispatch and can retry on the same graph with the same ID', () => {
  const {device, graph, props} = createFixture();
  try {
    const count = 524289;
    const wide = new GPUTerrainTraversabilityCost({
      ...props,
      grid: {...props.grid, width: count, height: 1},
      elevation: {
        ...props.elevation,
        storage: {
          kind: 'buffer',
          values: createTransientView(graph, 'wide-elevation', 'float32', count)
        },
        validity: undefined
      },
      surfaceClasses: undefined,
      output: {
        isotropicCost: createTransientView(graph, 'wide-friction', 'float32', count),
        validity: createTransientView(graph, 'wide-validity', 'uint32', count),
        directionalCosts: createTransientView(graph, 'wide-directions', 'float32', count * 8),
        impassableMask: createTransientView(graph, 'wide-mask', 'uint32', count)
      }
    });
    expect(() => graph.add(wide)).toThrow(
      /trav-test grid.width raster conversion workgroups.*65535/
    );
    const corrected = new GPUTerrainTraversabilityCost({
      ...props,
      elevation: {...props.elevation, validity: undefined}
    });
    expect(() => graph.add(corrected)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs metre units and clears the previous class table on each parameter update', () => {
  const pack = getGPUTerrainTraversabilityCostParameterValues;
  const first = pack({classMultipliers: [1, null, 4]}, PLANE_GRID);
  expect([...first.slice(0, 4)]).toEqual([10, 20, 0, -64]);
  expect(first[4]).toBeCloseTo(0.6, 7);
  expect(first[5]).toBe(3.5);
  expect(first[6]).toBeCloseTo(-0.05, 7);
  expect([...first.slice(10, 13)]).toEqual([1, 0, 4]);
  const updated = pack({profile: 'wheelchair', classMultipliers: [2]}, PLANE_GRID, first);
  expect(updated).toBe(first);
  expect(updated[4]).toBeCloseTo(0.9, 7);
  expect(updated[7]).toBeCloseTo(0.0833, 7);
  expect(updated[8]).toBeCloseTo(0.02, 7);
  expect([...updated.slice(10, 13)]).toEqual([2, 0, 0]);
  expect(pack({profile: 'vehicle'}, PLANE_GRID)[7]).toBeCloseTo(0.3, 7);
  expect(pack({profile: 'robot'}, PLANE_GRID)[8]).toBeCloseTo(0.15, 7);
});

it('refuses invalid profile and table parameters with a named bound', () => {
  const pack = getGPUTerrainTraversabilityCostParameterValues;
  const cases: [GPUTerrainTraversabilityCostSettings, string][] = [
    [{profile: 'toString' as never}, 'profile must be'],
    [{profile: {speedKilometresPerHour: 0}}, 'profile.speedKilometresPerHour must be positive'],
    [
      {profile: {speedKilometresPerHour: -4}},
      'profile.speedKilometresPerHour must be a finite number'
    ],
    [
      {profile: {...TOBLER_PROFILE, gradeSensitivity: -1}},
      'profile.gradeSensitivity must be a finite number'
    ],
    [
      {profile: {...TOBLER_PROFILE, preferredGrade: Infinity}},
      'profile.preferredGrade must be a finite number'
    ],
    [
      {profile: {...TOBLER_PROFILE, maximumSlope: -1}},
      'profile.maximumSlope must be a finite number'
    ],
    [
      {profile: {...TOBLER_PROFILE, maximumStepHeight: NaN}},
      'profile.maximumStepHeight must be a finite number'
    ],
    [
      {profile: {...TOBLER_PROFILE, roughnessWeight: -2}},
      'profile.roughnessWeight must be a finite number'
    ],
    [
      {classMultipliers: new Array(257).fill(1)},
      'classMultipliers.length must be an integer in [0, 256]'
    ],
    [{classMultipliers: [Infinity]}, 'classMultipliers[0] must be a finite number'],
    [{classMultipliers: [0]}, 'classMultipliers[0] must be positive']
  ];
  for (const [settings, message] of cases) {
    expect(() => pack(settings, PLANE_GRID)).toThrow(
      `getGPUTerrainTraversabilityCostParameterValues ${message}`
    );
  }
  expect(() => pack({}, PLANE_GRID, new Float32Array(8))).toThrow(
    'getGPUTerrainTraversabilityCostParameterValues target must hold 266 values'
  );
});

it('validates construction shapes, packed formats, status fields and output aliasing', () => {
  const {device, graph, props, values} = createFixture();
  const {grid, elevation, surfaceClasses, output} = props;
  const create = (overrides: Partial<GPUTerrainTraversabilityCostProps>) =>
    new GPUTerrainTraversabilityCost({...props, ...overrides});
  try {
    expect(() => create({})).not.toThrow();
    const cases: [Partial<GPUTerrainTraversabilityCostProps>, string][] = [
      [{grid: undefined as never}, 'grid.affine must contain six values'],
      [{elevation: undefined as never}, 'elevation.storage must be a raster buffer or texture'],
      [{surfaceClasses: {} as never}, 'surfaceClasses.storage must be a raster buffer or texture'],
      [{output: undefined as never}, 'output must supply the four raster views'],
      [{grid: {...grid, width: 0}}, 'grid dimensions must be positive integers'],
      [{grid: {...grid, affine: [NaN, 0, 0, 0, 1, 0]}}, 'grid affine must be six finite values'],
      [{grid: {...grid, width: 536870912, height: 1}}, 'grid cell count for directionalCosts'],
      [
        {grid: {...grid, affine: [0, 0, 0, 0, 0, 0]}},
        'grid.affine pixel-axis lengths must be positive'
      ],
      [
        {grid: {...grid, affine: [1, 0.5, 0, 0, -1, 0]}},
        'grid.affine must have orthogonal pixel axes'
      ],
      [{cellSizeMode: 'geographic'}, 'geographic cell sizes need an axis-aligned grid'],
      [
        {cellSizeMode: 'degrees' as never},
        'cellSizeMode must be uniform, web-mercator, or geographic'
      ],
      [{window: '9x9' as never}, 'window must be 3x3, 5x5, or 7x7'],
      [{elevation: {...elevation, format: 'float64'} as never}, 'elevation.format must be float32'],
      [
        {elevation: {...elevation, storage: {kind: 'image'}} as never},
        'elevation.storage.kind must be buffer or texture'
      ],
      [{elevation: {...elevation, scale: 1e100}}, 'elevation.scale must be a finite number'],
      [{elevation: {...elevation, offset: Infinity}}, 'elevation.offset must be a finite number'],
      [
        {elevation: {...elevation, validity: output.status.invalidCount}},
        'elevation.validity must have 20 rows'
      ],
      [{surfaceClasses: elevation as never}, 'surfaceClasses.format must be uint32'],
      [
        {surfaceClasses: {...surfaceClasses, scale: 2}},
        'surfaceClasses input scale/offset must be identity'
      ],
      [
        {surfaceClasses: {...surfaceClasses, noDataValue: -1}},
        'surfaceClasses input.noDataValue must be an exact uint32 label'
      ],
      [{parameters: values}, 'parameters must have 266 rows'],
      [
        {output: {...output, isotropicCost: output.validity as never}},
        'output.isotropicCost must be packed'
      ],
      [
        {output: {...output, directionalCosts: values}},
        'output.directionalCosts must have 160 rows'
      ],
      [
        {output: {...output, validity: output.status.invalidCount}},
        'output.validity must have 20 rows'
      ],
      [
        {output: {...output, impassableMask: output.status.invalidCount}},
        'output.impassableMask must have 20 rows'
      ],
      [
        {output: {...output, status: {invalidCount: output.validity}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, complete: output.validity} as never}},
        'output.status.complete has no writer'
      ],
      [
        {output: {...output, isotropicCost: values}},
        'output[0] chunk 0 logical byte ranges must not overlap'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => create(overrides)).toThrow(`trav-test ${message}`);
    }
    const otherGraph = new GPUCommandGraph(device);
    expect(() => create({}).getCommandNodes(otherGraph)).toThrow(/trav-test.*graph/);
    const short = createTransientView(graph, 'short-dem', 'float32', 19);
    expect(() =>
      create({elevation: {...elevation, storage: {kind: 'buffer', values: short}}})
    ).toThrow('trav-test elevation.storage.values must have 20 rows');
  } finally {
    device.destroy();
  }
});

it('declares geographic texture canonicalization and a class-free Web Mercator variant', () => {
  const {device, graph, props} = createFixture();
  try {
    const {width, height} = props.grid;
    const createTextureView = <Format extends 'r32float' | 'r32uint'>(
      id: string,
      format: Format,
      usage: number
    ) => graph.createTextureView(graph.createTransientTexture({id, width, height, format, usage}));
    const elevation: GPURasterBand<'float32'> = {
      id: 'texture-dem',
      format: 'float32',
      storage: {kind: 'texture', view: createTextureView('sampled-dem', 'r32float', Texture.SAMPLE)}
    };
    const surfaceClasses: GPURasterBand<'uint32'> = {
      id: 'texture-classes',
      format: 'uint32',
      storage: {
        kind: 'texture',
        view: createTextureView('sampled-classes', 'r32uint', Texture.SAMPLE)
      }
    };
    const geographic = {
      ...props,
      grid: {...props.grid, affine: [0.01, 0, 0, 0, -0.01, 60] as const},
      elevation,
      surfaceClasses,
      cellSizeMode: 'geographic' as const
    };
    const geographicNodes = new GPUTerrainTraversabilityCost(geographic).getCommandNodes(graph);
    const geographicSources = getParsedKernelSources(geographicNodes);
    expect(geographicNodes).toHaveLength(5);
    expect(geographicSources.get('trav-test-classify')).toContain('let latitude = edge');

    const webMercator = new GPUTerrainTraversabilityCost({
      ...props,
      id: 'mercator',
      grid: {...props.grid, affine: [10, 0, 0, 0, -10, 8000000]},
      cellSizeMode: 'web-mercator',
      surfaceClasses: undefined,
      output: {...props.output, status: undefined}
    });
    const mercatorSources = getParsedKernelSources(webMercator.getCommandNodes(graph));
    const classify = mercatorSources.get('mercator-classify') ?? '';
    expect(classify).toContain('let mercatorY = edge');
    expect(getStorageBindingCount(classify)).toBe(6);
    expect(mercatorSources.configurations).toHaveLength(2);

    const storageOnlyElevation: GPURasterBand<'float32'> = {
      ...elevation,
      storage: {
        kind: 'texture',
        view: createTextureView('storage-dem', 'r32float', Texture.STORAGE)
      }
    };
    expect(
      () => new GPUTerrainTraversabilityCost({...geographic, elevation: storageOnlyElevation})
    ).toThrow('trav-test elevation input.storage.view.texture.usage must include Texture.SAMPLE');
  } finally {
    device.destroy();
  }
});

it('captures validated geometry, band maps and output views and emits bounded WGSL', () => {
  const {device, graph, props} = createFixture();
  try {
    const input: GPUTerrainTraversabilityCostProps = {
      ...props,
      window: '7x7',
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          approximation: createTransientView(graph, 'approximate', 'uint32', 1)
        }
      }
    };
    const contributor = new GPUTerrainTraversabilityCost(input);
    input.window = '3x3';
    props.grid.width = 500;
    input.output.directionalCosts = props.output.isotropicCost;
    props.surfaceClasses.storage.values = props.output.validity;
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const own = sources.configurations.filter(
      kernel => kernel.operation === 'GPUTerrainTraversabilityCost'
    );
    expect(own).toHaveLength(3);
    expect(own.map(kernel => getStorageBindingCount(kernel.source))).toEqual([8, 5, 3]);
    expect(own[0].source).toContain('const GRID_WIDTH: u32 = 5u');
    expect(own[0].source).toContain('const WINDOW_RADIUS: i32 = 3');
    expect(own[0].source).toContain('classIndex >= 256u');
    expect(own[1].source).toContain('directionIndex * CELL_COUNT + index');
    expect(own[2].source).toContain('u32(!valid)');
    expect(own[2].source).toContain('approximation[approximationOffset] = u32(valid)');
  } finally {
    device.destroy();
  }
});

it('keeps native integer rises and finite edges even when scalar friction overflows', () => {
  const grid = {...STEP_GRID, width: 2, height: 2, affine: [1, 0, 0, 0, -1, 0] as const};
  const steep = computeTraversabilityReference({
    grid,
    elevation: Float32Array.of(0, 30, 0, 30),
    profile: TOBLER_PROFILE
  });
  expect(steep.isotropicCost).toEqual([NaN, NaN, NaN, NaN]);
  expect(steep.validity).toEqual([0, 0, 0, 0]);
  expect(steep.impassableMask).toEqual([0, 0, 0, 0]);
  expect(steep.directionalCosts[2 * 4]).toBeCloseTo(0.6 * Math.exp(0.175), 12);
  expect(steep.directionalCosts[0]).toBe(Infinity);

  const preciseStep = computeTraversabilityReference({
    grid: {...grid, affine: [100, 0, 0, 0, -1, 0], height: 1},
    elevation: Uint32Array.of(16777216, 16777217),
    elevationOffset: -16777216,
    profile: WHEELCHAIR_PROFILE
  });
  expect(preciseStep.impassableMask).toEqual([1, 1]);

  const flat = computeTraversabilityReference({
    grid,
    elevation: Float32Array.of(0, 0, 0, 0),
    profile: {speedKilometresPerHour: 36, gradeSensitivity: 90, preferredGrade: 1}
  });
  expect(Math.fround(flat.isotropicCost[0])).toBe(Math.fround(0.1 * Math.exp(90)));
  expect(Math.fround(flat.directionalCosts[0])).toBe(Math.fround(0.1 * Math.exp(90)));
});

it('binds integer elevation natively through gather and compiles rise arithmetic', () => {
  const {device, graph, props} = createFixture();
  try {
    const count = props.grid.width * props.grid.height;
    for (const format of ['uint32', 'sint32'] as const) {
      const contributor = new GPUTerrainTraversabilityCost({
        ...props,
        id: format,
        elevation: {
          id: `${format}-dem`,
          format,
          storage: {
            kind: 'buffer',
            values: createTransientView(graph, `${format}-dem`, format, count)
          },
          scale: 2,
          offset: -16777216
        } as GPURasterBand<'uint32' | 'sint32'>
      });
      const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
      const classify = sources.get(`${format}-classify`) ?? '';
      const edges = sources.get(`${format}-edges`) ?? '';
      expect(classify).toContain(`elevationValues: array<${format === 'uint32' ? 'u32' : 'i32'}>`);
      expect(edges).toContain('f32(secondRank - firstRank) * 2.0');
      expect(edges.includes('^ 0x80000000u')).toBe(format === 'sint32');
    }
  } finally {
    device.destroy();
  }
});

it('preserves raw float DEM samples and scales their differences in both storage routes', () => {
  const {device, graph, props} = createFixture();
  try {
    const texture = graph.createTransientTexture({
      id: 'float-dem-texture',
      width: props.grid.width,
      height: props.grid.height,
      format: 'r32float',
      usage: Texture.SAMPLE
    });
    const bufferBand = {...props.elevation, scale: 2, offset: 8192, noDataValue: -9999};
    const textureBand: GPURasterBand<'float32'> = {
      ...bufferBand,
      storage: {kind: 'texture', view: graph.createTextureView(texture)}
    };
    for (const elevation of [bufferBand, textureBand]) {
      const id = `raw-${elevation.storage.kind}`;
      const contributor = new GPUTerrainTraversabilityCost({
        ...props,
        id,
        elevation
      });
      const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
      const preparation = sources.get(`${id}-elevation`) ?? '';
      expect(preparation).toContain('rawSample != -9999.0');
      expect(preparation).toContain('sourceValidity[SOURCE_VALIDITY_OFFSET +');
      expect(preparation).not.toContain('8192.0');
      expect(preparation).not.toContain('f32(rawSample) * 2.0');
      for (const pass of ['classify', 'edges']) {
        expect(sources.get(`${id}-${pass}`)).toContain('return (second - first) * 2.0;');
      }
    }
  } finally {
    device.destroy();
  }
});

it('checks the roughness accumulator before computing the RMS', () => {
  const {device, graph, props} = createFixture();
  try {
    const nodes = new GPUTerrainTraversabilityCost(props).getCommandNodes(graph);
    expect(getParsedKernelSources(nodes).get('trav-test-classify')).toContain(
      'if (!isFiniteValue(squaredResiduals)) { return getQuietNaN(); }'
    );
  } finally {
    device.destroy();
  }
});

it('matches hand-computed planar Tobler pace, opposite moves, and the weighted diagonal', () => {
  const reference = computeTraversabilityReference({
    grid: PLANE_GRID,
    elevation: PLANE,
    profile: TOBLER_PROFILE
  });
  const count = PLANE.length;
  const center = 6;
  const grade = Math.hypot(0.1, 0.05);
  expect(reference.isotropicCost[center]).toBeCloseTo(
    (0.6 * (Math.exp(3.5 * (grade + 0.05)) + Math.exp(3.5 * (grade - 0.05)))) / 2,
    12
  );
  expect(reference.directionalCosts[center]).toBeCloseTo(6 * Math.exp(0.525), 12);
  expect(reference.directionalCosts[4 * count + center + 1]).toBeCloseTo(6 * Math.exp(0.175), 12);
  expect(reference.directionalCosts[count + center]).toBeCloseTo(
    Math.sqrt(500) * 0.6 * Math.exp(0.175),
    12
  );
  expect(reference.directionalCosts[4 * count]).toBe(Infinity);
  expect(GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS).toEqual([
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
    [0, -1],
    [1, -1]
  ]);
});

it('separates a wheelchair step failure from the grade limit and tests endpoint class averaging', () => {
  const slopesOnly = computeTraversabilityReference({
    grid: STEP_GRID,
    elevation: STEP,
    profile: {...WHEELCHAIR_PROFILE, maximumStepHeight: undefined}
  });
  expect(slopesOnly.validity).toEqual(new Array(STEP.length).fill(1));
  const withStep = computeTraversabilityReference({
    grid: STEP_GRID,
    elevation: STEP,
    profile: WHEELCHAIR_PROFILE
  });
  expect(withStep.validity).toEqual([1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1]);
  expect(withStep.isotropicCost[1]).toBeNaN();
  expect(withStep.directionalCosts[0]).toBe(Infinity);

  const classes = computeTraversabilityReference({
    grid: {...STEP_GRID, width: 3, height: 1},
    elevation: Float32Array.of(0, 0, 0),
    profile: {speedKilometresPerHour: 3.6},
    surface: {classes: Uint32Array.of(0, 1, 2), multipliers: [1, 3, null]}
  });
  expect(classes.isotropicCost).toEqual([1, 3, NaN]);
  expect(classes.directionalCosts[0]).toBe(4);
  expect(classes.directionalCosts[1]).toBe(Infinity);
  expect(classes.impassableMask).toEqual([0, 0, 1]);
});

it('uses the selected roughness window and subtracts a planar trend', () => {
  const input = {
    grid: PLANE_GRID,
    elevation: PLANE.slice(),
    profile: {speedKilometresPerHour: 3.6, roughnessWeight: 1}
  };
  expect(computeTraversabilityReference(input).isotropicCost).toEqual(
    new Array(PLANE.length).fill(1)
  );
  input.elevation[8] += 3;
  expect(computeTraversabilityReference(input).isotropicCost[6]).toBe(1);
  expect(computeTraversabilityReference({...input, radius: 2}).isotropicCost[6]).toBeCloseTo(
    1 + 3 / Math.sqrt(16),
    12
  );
});
