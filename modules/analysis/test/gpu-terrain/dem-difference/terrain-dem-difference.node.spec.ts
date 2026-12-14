// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUTerrainDEMDifferenceParameterValues,
  GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
  GPUTerrainDEMDifference,
  type GPUTerrainDEMDifferenceProps
} from '../../../src/gpu-terrain/dem-difference/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  ELLIPSOIDAL_MERCATOR_CRS_FIXTURE,
  getCancellationFixture,
  getConstantFixture,
  getGroundAreaFixture,
  getMixedFixture,
  getThresholdEqualityFixture,
  getWebMercatorUnitGainFixture,
  integrateDEMDifference,
  WEB_MERCATOR_CRS_FIXTURES
} from './terrain-dem-difference-reference';

function setup(width = 4, height = 3, device = createNullWebGPUDevice()) {
  const graph = new GPUCommandGraph(device);
  let resourceCount = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${resourceCount++}`, format, length);
  const cellCount = width * height;
  const props = {
    grid: {...getMixedFixture().grid, width, height},
    before: {
      id: 'before',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    after: {
      id: 'after',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    coverage: view('float32', cellCount),
    parameters: view('float32', GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH),
    output: {
      volume: view('float32', 3),
      validity: view('uint32', 1),
      status: {
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  } satisfies GPUTerrainDEMDifferenceProps;
  return {graph, props, view};
}

it('checks the binary64 oracle against hand-integrated mixed and constant changes', () => {
  expect(integrateDEMDifference(getConstantFixture(3)).volume).toEqual([168, 0, 168]);
  expect(integrateDEMDifference(getConstantFixture(-3)).volume).toEqual([0, 168, -168]);
  expect(integrateDEMDifference(getCancellationFixture()).volume).toEqual([
    2 ** 28 + 8,
    2 ** 28,
    8
  ]);
  expect(integrateDEMDifference(getThresholdEqualityFixture()).volume).toEqual([0, 0, 0]);
  const mixed = getMixedFixture();
  // Fill: 7 * (4 + 3/2). Cut: 7 * (6/2 + 3/4). ±2 exactly equals the detection level.
  expect(integrateDEMDifference(mixed)).toEqual({
    volume: [38.5, 26.25, 12.25],
    validity: 1,
    invalidCount: 3,
    complete: 0,
    approximation: 0
  });
  const gap = {...mixed, beforeValidity: new Uint32Array(12)};
  expect(integrateDEMDifference(gap)).toMatchObject({
    volume: [NaN, NaN, NaN],
    invalidCount: 11,
    validity: 0,
    complete: 0
  });
  expect(integrateDEMDifference({...gap, coverage: new Float32Array(12)})).toMatchObject({
    volume: [0, 0, 0],
    invalidCount: 0,
    validity: 1,
    complete: 1
  });
});

it('packs the absolute determinant, signed row step and a finite nonnegative detection level', () => {
  const {grid} = getConstantFixture(3);
  const target = new Float32Array(5).fill(99);
  expect(getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection: 2}, target)).toBe(
    target
  );
  expect([...target]).toEqual([7, 0, 0, 2, 99]);
  const geographicGrid = {...grid, affine: [0.5, 0, 0, 0, -10, 75] as const};
  expect([
    ...getGPUTerrainDEMDifferenceParameterValues(geographicGrid, {
      levelOfDetection: 1,
      cellSizeMode: 'geographic'
    })
  ]).toEqual([5, 75, -10, 1]);
  for (const levelOfDetection of [-1, NaN, Infinity, 1e-45, 1e40]) {
    expect(() =>
      getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection}, target)
    ).toThrow(
      /^getGPUTerrainDEMDifferenceParameterValues levelOfDetection must be zero or positive normal float32/
    );
  }
  expect([...target]).toEqual([7, 0, 0, 2, 99]);
  expect(() =>
    getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection: 0}, new Float32Array(3))
  ).toThrow(/^getGPUTerrainDEMDifferenceParameterValues target must hold at least 4 float32 words/);
});

it('refuses malformed grids, incompatible band setup, and improperly shaped views', () => {
  const {graph, props, view} = setup();
  const cases: readonly [Partial<GPUTerrainDEMDifferenceProps>, string][] = [
    [{grid: undefined} as unknown as GPUTerrainDEMDifferenceProps, 'grid must be supplied'],
    [{grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers'],
    [
      {grid: {...props.grid, pixelInterpretation: 'unknown'} as unknown as typeof props.grid},
      'grid.pixelInterpretation must be area or point'
    ],
    [
      {grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}},
      'grid.affine must contain six finite values'
    ],
    [
      {grid: {...props.grid, width: 8_388_609, height: 1}},
      'grid cell count must be at most 8388608'
    ],
    [
      {cellSizeMode: 'spherical' as unknown as GPUTerrainDEMDifferenceProps['cellSizeMode']},
      'cellSizeMode must be uniform, web-mercator, or geographic'
    ],
    [
      {grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}},
      'grid.affine absolute determinant must be positive normal float32'
    ],
    [
      {before: undefined} as unknown as GPUTerrainDEMDifferenceProps,
      'before must be an elevation band'
    ],
    [
      {before: {...props.before, format: 'uint32'} as unknown as typeof props.before},
      'before.storage.values must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {before: {...props.before, storage: {kind: 'texture'}} as unknown as typeof props.before},
      'before.storage.view must be a texture view'
    ],
    [{cellSizeMode: 'geographic'}, 'grid.affine must be axis-aligned'],
    [
      {cellSizeMode: 'geographic', grid: {...props.grid, affine: [1, 0, 0, 0, 1, 90]}},
      'grid.affine geographic outer latitude edges must be within [-90, 90] degrees'
    ],
    [
      {cellSizeMode: 'web-mercator', grid: {...props.grid, affine: [1, 0, 0, 0, 1, 1e40]}},
      'grid.affine must give finite float32 row centers and a normal row step'
    ],
    [{after: {...props.after, scale: Infinity}}, 'after.scale must be a finite number'],
    [{before: {...props.before, offset: NaN}}, 'before.offset must be a finite number'],
    [{after: {...props.after, validity: view('uint32', 11)}}, 'after.validity must have 12 rows'],
    [
      {coverage: view('uint32', 12) as unknown as GraphDataView<'float32'>},
      'coverage must be packed, uint32-aligned float32 GPU data'
    ],
    [
      {
        coverage: graph.createDataView(view('float32', 24).buffer, {
          format: 'float32',
          length: 12,
          byteStride: 8
        })
      },
      'coverage must be packed, uint32-aligned float32 GPU data'
    ],
    [{parameters: view('float32', 3)}, 'parameters must have 4 rows'],
    [{output: undefined} as unknown as GPUTerrainDEMDifferenceProps, 'output must be supplied'],
    [
      {output: {...props.output, status: undefined} as unknown as typeof props.output},
      'output.status must be supplied'
    ],
    [{output: {...props.output, volume: view('float32', 2)}}, 'output.volume must have 3 rows'],
    [
      {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    ],
    [
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.validity}
        }
      },
      'output.status.complete must use a distinct buffer from output.validity'
    ],
    [
      {
        output: {
          ...props.output,
          volume: graph.createDataView(props.coverage.buffer, {format: 'float32', length: 3})
        }
      },
      'output.volume must use a distinct buffer from coverage'
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPUTerrainDEMDifference({...props, ...overrides})).toThrow(
      `terrain-dem-difference ${message}`
    );
  }

  const status = {...props.output.status, overflow: view('uint32', 1)};
  expect(() => new GPUTerrainDEMDifference({...props, output: {...props.output, status}})).toThrow(
    'terrain-dem-difference output.status.overflow'
  );
});

it('refuses a null affine with the custom contributor ID before copying the grid', () => {
  const {props} = setup();
  const grid = {...props.grid, affine: null} as unknown as typeof props.grid;
  expect(() => new GPUTerrainDEMDifference({...props, id: 'review-fixture', grid})).toThrow(
    /^review-fixture grid\.affine must contain six finite values/
  );
});

it('compares declared vertical datums before reading the epoch storage views', () => {
  const {props} = setup(1, 1);
  for (const [beforeDatum, afterDatum] of [
    [' EPSG:5773 ', 'epsg:5773'],
    ['ellipsoidal', undefined],
    [undefined, 'EPSG:5773'],
    [undefined, undefined]
  ] as const) {
    expect(
      () =>
        new GPUTerrainDEMDifference({
          ...props,
          before: {...props.before, verticalDatum: beforeDatum},
          after: {...props.after, verticalDatum: afterDatum}
        })
    ).not.toThrow();
  }

  expect(
    () =>
      new GPUTerrainDEMDifference({
        ...props,
        before: {
          ...props.before,
          verticalDatum: 'ellipsoidal',
          storage: {
            kind: 'buffer',
            get values(): GraphDataView<'float32'> {
              throw new Error('read elevation view before checking vertical datums');
            }
          }
        },
        after: {...props.after, verticalDatum: 'EPSG:5773'}
      })
  ).toThrow(/^terrain-dem-difference before heights are ellipsoidal but elevation is EPSG:5773/);
});

it('rejects declared CRS and area-mode contradictions during construction and packing', () => {
  const {props} = setup(2, 2);
  const geographic = getGroundAreaFixture('geographic', 'area').grid;
  const projected = getGroundAreaFixture('web-mercator', 'area').grid;
  const cases = [
    {grid: geographic, cellSizeMode: undefined},
    {grid: geographic, cellSizeMode: 'web-mercator'},
    {grid: projected, cellSizeMode: 'geographic'},
    {grid: projected, cellSizeMode: 'uniform'},
    {
      grid: {...projected, coordinateReferenceSystem: {authority: 'EPSG:32633'}},
      cellSizeMode: 'web-mercator'
    },
    {
      grid: {
        ...geographic,
        coordinateReferenceSystem: {projectionJson: {type: 'GeographicCRS'}}
      },
      cellSizeMode: undefined
    },
    {
      grid: {
        ...geographic,
        coordinateReferenceSystem: {
          wellKnownText:
            'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
        }
      },
      cellSizeMode: undefined
    }
  ] as const;
  for (const {grid, cellSizeMode} of cases) {
    expect(() => new GPUTerrainDEMDifference({...props, grid, cellSizeMode})).toThrow(
      /^terrain-dem-difference grid\.coordinateReferenceSystem must be compatible with cellSizeMode/
    );
    expect(() =>
      getGPUTerrainDEMDifferenceParameterValues(grid, {cellSizeMode, levelOfDetection: 0})
    ).toThrow(
      /^getGPUTerrainDEMDifferenceParameterValues grid\.coordinateReferenceSystem must be compatible with cellSizeMode/
    );
  }
  expect(
    () => new GPUTerrainDEMDifference({...props, grid: geographic, cellSizeMode: 'geographic'})
  ).not.toThrow();
  expect(
    () => new GPUTerrainDEMDifference({...props, grid: projected, cellSizeMode: 'web-mercator'})
  ).not.toThrow();
});

it('resolves equivalent Web Mercator definitions to the same required area mode and words', () => {
  const {props} = setup(1, 1);
  const fixture = getWebMercatorUnitGainFixture();
  const options = {cellSizeMode: 'web-mercator', levelOfDetection: 0} as const;
  const expected = [100, Math.fround(fixture.grid.affine[5]), -10, 0];
  for (const coordinateReferenceSystem of WEB_MERCATOR_CRS_FIXTURES) {
    const grid = {...fixture.grid, coordinateReferenceSystem};
    expect(
      () => new GPUTerrainDEMDifference({...props, grid, cellSizeMode: options.cellSizeMode})
    ).not.toThrow();
    expect([...getGPUTerrainDEMDifferenceParameterValues(grid, options)]).toEqual(expected);
    expect(() => new GPUTerrainDEMDifference({...props, grid})).toThrow(
      /cellSizeMode 'uniform' \(declares web-mercator coordinates\)/
    );
    expect(() => getGPUTerrainDEMDifferenceParameterValues(grid, {levelOfDetection: 0})).toThrow(
      /cellSizeMode 'uniform' \(declares web-mercator coordinates\)/
    );
  }
  const ellipsoidalMercator = {
    ...fixture.grid,
    coordinateReferenceSystem: ELLIPSOIDAL_MERCATOR_CRS_FIXTURE
  };
  expect(() => getGPUTerrainDEMDifferenceParameterValues(ellipsoidalMercator, options)).toThrow(
    /cellSizeMode 'web-mercator' \(declares uniform coordinates\)/
  );
});

it('checks the outer edges of area and point grids in both row directions', () => {
  const {props} = setup(1, 1);
  for (const [pixelInterpretation, origin, step] of [
    ['area', 88.5, 2],
    ['point', 89.5, 2],
    ['area', -88.5, -2],
    ['point', -89.5, -2]
  ] as const) {
    const grid = {...props.grid, pixelInterpretation, affine: [1, 0, 0, 0, step, origin] as const};
    expect(() => new GPUTerrainDEMDifference({...props, grid, cellSizeMode: 'geographic'})).toThrow(
      /^terrain-dem-difference grid\.affine geographic outer latitude edges/
    );
    expect(() =>
      getGPUTerrainDEMDifferenceParameterValues(grid, {
        cellSizeMode: 'geographic',
        levelOfDetection: 0
      })
    ).toThrow(
      /^getGPUTerrainDEMDifferenceParameterValues grid\.affine geographic outer latitude edges/
    );
  }
  const touchesPole = {...props.grid, affine: [1, 0, 0, 0, 2, 88] as const};
  expect(() =>
    getGPUTerrainDEMDifferenceParameterValues(touchesPole, {
      cellSizeMode: 'geographic',
      levelOfDetection: 0
    })
  ).not.toThrow();
});

it('captures grid width for geographic row addressing', () => {
  const {graph, props} = setup(2, 2);
  const grid = {...getGroundAreaFixture('geographic', 'area').grid};
  const contributor = new GPUTerrainDEMDifference({...props, grid, cellSizeMode: 'geographic'});
  grid.width = 1;
  const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
  const integration = sources.configurations.find(kernel => kernel.id.endsWith('-integrate-cells'));
  expect(integration?.source).toContain('f32(index / 2u)');
  expect(integration?.source).toContain('beforeElevation[beforeElevationOffset + index]');
});

it('preflights scratch before declaration and uses aligned bounded reductions', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 767}
  });
  const limited = setup(4, 3, device);
  expect(() => new GPUTerrainDEMDifference(limited.props).getCommandNodes(limited.graph)).toThrow(
    'terrain-dem-difference count scratch planes needs 768 bytes in one binding (limit 767)'
  );

  const {graph, props} = setup(513, 1);
  const contributor = new GPUTerrainDEMDifference(props);
  const originalStatus = {...props.output.status};
  props.output.status.complete = props.output.validity;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.includes('volume-sum-1'))).toBe(true);
  const sources = getParsedKernelSources(nodes);
  const integration = sources.configurations.find(kernel => kernel.id.endsWith('-integrate-cells'));
  expect(integration?.constants).toMatchObject({PLANE_STRIDE: 576, INVOCATION_COUNT: 513});
  const net = sources.configurations.find(kernel => kernel.id.endsWith('-accumulate-net'));
  expect(net?.source).toContain('quantizeFixedPoint(terms[termsOffset + index], unitExponent)');
  expect(net?.constants).toMatchObject({FIXED_POINT_HEADROOM_BITS: 10, MAXIMUM_TERM_EXPONENT: 243});
  const partition = sources.configurations.find(kernel =>
    kernel.id.endsWith('-partition-gross-terms')
  );
  expect(partition?.source).toContain('scale[scaleOffset] <= MAXIMUM_TERM_EXPONENT');
  const publication = nodes.find(node => node.id === 'terrain-dem-difference-publish');
  expect(
    publication?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalStatus.complete &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  for (const {id, source, constants} of sources.configurations) {
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});
