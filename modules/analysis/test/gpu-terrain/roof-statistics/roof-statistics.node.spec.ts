// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  addRoofStatisticsRecipe,
  getGPURoofStatisticsParameterValues,
  type GPURoofStatisticsRecipeProps
} from '../../../src/gpu-terrain/roof-statistics/index';
import {getRoofSlopeValidityNode} from '../../../src/gpu-terrain/roof-statistics/roof-statistics-kernels';
import {resolveRoofSpatialSettings} from '../../../src/gpu-terrain/roof-statistics/roof-statistics-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeRoofStatisticsOnCPU,
  createGeographicRoofScene,
  createMidpointRoofScene,
  createOverflowingDifferenceScene,
  createOverlappingRoofScene,
  createRoofScene,
  createRoofWithoutGroundScene,
  GEOGRAPHIC_GRID,
  GRID,
  linearPercentile,
  MEMBERSHIP_RIGHT_EDGE,
  UNPACKABLE_MEMBERSHIP_GRID
} from './roof-statistics-oracle';

function createProps(graph: GPUCommandGraph, grid = GRID): GPURoofStatisticsRecipeProps {
  const float = (id: string, length = 3) => createTransientView(graph, id, 'float32', length);
  const uint = (id: string, length = 3) => createTransientView(graph, id, 'uint32', length);
  return {
    id: 'test-roofs',
    surfaceGrid: grid,
    terrainGrid: grid,
    surface: {
      id: 'surface',
      format: 'float32',
      storage: {kind: 'buffer', values: float('surface', grid.width * grid.height)}
    },
    terrain: {
      id: 'terrain',
      format: 'float32',
      storage: {kind: 'buffer', values: float('terrain', grid.width * grid.height)}
    },
    footprints: {
      positions: createTransientView(graph, 'positions', 'float32x2', 16),
      featureOffsets: uint('feature-offsets', 4),
      polygonOffsets: uint('polygon-offsets', 4),
      ringOffsets: uint('ring-offsets', 5),
      crossingCapacity: 64
    },
    rasterizationParameters: float('rasterization-parameters', 4),
    derivativeParameters: float('derivative-parameters', 8),
    slopeClassEdges: float('edges', 4),
    heightProbabilities: float('probabilities', 4),
    output: {
      height: {
        median: float('height-median'),
        validCount: uint('height-count'),
        validity: uint('height-validity'),
        quantiles: float('quantiles', 12)
      },
      ground: {
        median: float('ground-median'),
        validCount: uint('ground-count'),
        validity: uint('ground-validity')
      },
      slope: {
        classCounts: uint('class-counts', 9),
        validCount: uint('slope-count'),
        validity: uint('slope-validity')
      },
      status: {
        candidateOverflow: uint('overflow', 1),
        invalidInput: uint('invalid', 1),
        complete: uint('complete', 1)
      }
    }
  };
}

it('packs pixel placement and ground distances from the same north-up affine', () => {
  const packed = getGPURoofStatisticsParameterValues(GRID, 0.5);
  expect(Array.from(packed.rasterization)).toEqual([100, 200, 2, -3]);
  expect(Array.from(packed.derivatives).slice(0, 3)).toEqual([2, 3, 0.5]);
  const pointGrid = {...GRID, pixelInterpretation: 'point'} as const;
  expect(Array.from(getGPURoofStatisticsParameterValues(pointGrid).rasterization)).toEqual([
    99, 201.5, 2, -3
  ]);
  expect(() => getGPURoofStatisticsParameterValues(GRID, 0)).toThrow(
    /roof-statistics zFactor must be positive and finite in float32/
  );
});

type InvalidCase = [
  string,
  (props: GPURoofStatisticsRecipeProps, graph: GPUCommandGraph) => void,
  RegExp
];
const invalidCases: InvalidCase[] = [
  [
    'grid alignment',
    props => {
      props.terrainGrid = {...GRID, affine: [2, 0, 101, 0, -3, 224]};
    },
    /test-roofs surfaceGrid and terrainGrid must have identical dimensions, affine and pixel interpretation/
  ],
  [
    'CRS',
    props => {
      props.terrainGrid = {...GRID, coordinateReferenceSystem: {authority: 'EPSG:3857'}};
    },
    /test-roofs surfaceGrid and terrainGrid must share a coordinate reference system/
  ],
  [
    'axis alignment',
    props => {
      props.surfaceGrid = props.terrainGrid = {...GRID, affine: [2, 1, 100, 0, -3, 224]};
    },
    /test-roofs surfaceGrid.affine must be axis-aligned/
  ],
  [
    'projected float32 placement',
    props => {
      props.surfaceGrid = props.terrainGrid = {
        ...GRID,
        width: 4,
        height: 1,
        affine: [0.25, 0, 5_000_000.25, 0, -1, 1]
      };
    },
    /test-roofs surfaceGrid\.affine polygon placement origin and steps must be exactly representable in float32/
  ],
  [
    'vertical datum',
    props => {
      props.surface.verticalDatum = 'EPSG:5703';
      props.terrain.verticalDatum = 'ellipsoidal';
    },
    /test-roofs surface heights .*convert to one vertical datum/
  ],
  [
    'crossing budget',
    props => {
      props.footprints.crossingCapacity = 1;
    },
    /test-roofs footprints.crossingCapacity.*2/
  ],
  [
    'surface scale',
    props => {
      props.surface.scale = 1e100;
    },
    /test-roofs surface.scale must fit finite float32/
  ],
  [
    'cell size mode',
    props => {
      props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'none'};
      props.cellSizeMode = 'uniform';
    },
    /test-roofs spatialContext.coordinateSpace must be planar for the selected cellSizeMode/
  ],
  [
    'missing quantile destination',
    props => {
      delete props.output.height.quantiles;
    },
    /test-roofs heightProbabilities and output.height.quantiles must be supplied together/
  ],
  [
    'probability budget',
    (props, graph) => {
      props.heightProbabilities = createTransientView(graph, 'too-many', 'float32', 33);
    },
    /test-roofs heightProbabilities.length.*32/
  ],
  [
    'class edges',
    (props, graph) => {
      props.slopeClassEdges = createTransientView(graph, 'too-short', 'float32', 1);
    },
    /test-roofs slopeClassEdges class count.*1/
  ],
  [
    'class table length',
    (props, graph) => {
      props.output.slope.classCounts = createTransientView(
        graph,
        'wrong-class-counts',
        'uint32',
        8
      );
    },
    /test-roofs output.slope.classCounts must have 9 rows/
  ],
  [
    'parameter length',
    (props, graph) => {
      props.derivativeParameters = createTransientView(graph, 'short-derivatives', 'float32', 7);
    },
    /test-roofs derivativeParameters must have 8 rows/
  ],
  [
    'median format',
    props => {
      props.output.ground.median = props.output.ground
        .validity as unknown as GraphDataView<'float32'>;
    },
    /test-roofs output.ground.median.*float32 GPU data/
  ],
  [
    'status scalar shape',
    (props, graph) => {
      props.output.status.complete = createTransientView(graph, 'bad-complete', 'uint32', 2);
    },
    /test-roofs output.status.complete must have 1 rows/
  ],
  [
    'aliased outputs',
    props => {
      props.output.ground.validity = props.output.height.validity;
    },
    /test-roofs .*logical byte ranges must not overlap/
  ]
];

it.each(invalidCases)('refuses invalid construction — %s', (_name, change, message) => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  change(props, graph);
  expect(() => addRoofStatisticsRecipe(graph, props)).toThrow(message);
});

it('resolves declared degree and Web Mercator spacing and rejects contradictory declarations', () => {
  expect(
    resolveRoofSpatialSettings('test-roofs', GEOGRAPHIC_GRID, undefined, undefined)
  ).toMatchObject({
    cellSizeMode: 'geographic',
    spatialContext: {coordinateSpace: 'longitude-latitude', datum: 'EPSG:4326'}
  });
  const webMercator = {...GRID, coordinateReferenceSystem: {authority: 'epsg:3857'}};
  expect(resolveRoofSpatialSettings('test-roofs', webMercator, undefined, undefined)).toMatchObject(
    {
      cellSizeMode: 'web-mercator',
      spatialContext: {coordinateSpace: 'planar'}
    }
  );
  const crs84 = {
    ...GEOGRAPHIC_GRID,
    coordinateReferenceSystem: {projectionJson: {id: {authority: 'OGC', code: 'CRS84'}}}
  };
  expect(resolveRoofSpatialSettings('test-roofs', crs84, undefined, undefined).cellSizeMode).toBe(
    'geographic'
  );
  expect(() => resolveRoofSpatialSettings('test-roofs', webMercator, 'uniform', undefined)).toThrow(
    /test-roofs cellSizeMode must be web-mercator for surfaceGrid.coordinateReferenceSystem EPSG:3857/
  );
  expect(() =>
    resolveRoofSpatialSettings('test-roofs', webMercator, undefined, {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {kind: 'crs', id: 'utm', crs: 'EPSG:32632'}
    })
  ).toThrow(
    /test-roofs spatialContext.frame must describe surfaceGrid.coordinateReferenceSystem EPSG:3857/
  );
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph, GEOGRAPHIC_GRID);
  expect(() => addRoofStatisticsRecipe(graph, {...props, cellSizeMode: 'uniform'})).toThrow(
    /test-roofs cellSizeMode must be geographic for surfaceGrid.coordinateReferenceSystem EPSG:4326/
  );
  expect(() =>
    addRoofStatisticsRecipe(graph, {
      ...props,
      spatialContext: {coordinateSpace: 'planar', metric: 'native'}
    })
  ).toThrow(/test-roofs spatialContext.coordinateSpace must be longitude-latitude for EPSG:4326/);
  expect(() =>
    addRoofStatisticsRecipe(graph, {
      ...props,
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4269'}
    })
  ).toThrow(/test-roofs spatialContext.datum must describe the WGS84 raster datum/);
  expect(computeRoofStatisticsOnCPU(createGeographicRoofScene()).rows[0].slope).toEqual({
    classCounts: [1, 0, 0],
    validCount: 1,
    validity: 1
  });
});

it('refuses rounded placement that would move a center onto an excluded footprint edge', () => {
  const origin = UNPACKABLE_MEMBERSHIP_GRID.affine[2];
  expect(origin + 0.5).toBeLessThan(MEMBERSHIP_RIGHT_EDGE);
  expect(Math.fround(origin) + 0.5).toBe(MEMBERSHIP_RIGHT_EDGE);
  expect(Math.fround(MEMBERSHIP_RIGHT_EDGE)).toBe(MEMBERSHIP_RIGHT_EDGE);
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph, UNPACKABLE_MEMBERSHIP_GRID);
  expect(() => addRoofStatisticsRecipe(graph, props)).toThrow(
    /test-roofs surfaceGrid\.affine polygon placement origin and steps must be exactly representable in float32/
  );
  expect(() =>
    getGPURoofStatisticsParameterValues({...GRID, affine: [0.001, 0, 0, 0, 1, 0]})
  ).toThrow(
    /roof-statistics surfaceGrid\.affine polygon placement origin and steps must be exactly representable in float32/
  );
});

it('keeps the footprint stencil bounded and rejects the halo before indexing neighbors', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const zones = createTransientView(graph, 'zones', 'uint32', 96);
  const derivativeInvalid = createTransientView(graph, 'derivative-invalid', 'uint32', 1);
  const derivativeValidity = createTransientView(graph, 'derivative-validity', 'uint32', 96);
  const slopeValidity = createTransientView(graph, 'slope-validity', 'uint32', 96);
  const [kernel] = getGPUCommandNodeKernelSources([
    getRoofSlopeValidityNode(
      graph,
      'test-roofs',
      GRID,
      zones,
      derivativeInvalid,
      derivativeValidity,
      slopeValidity
    )
  ]);
  expect(kernel.source).toMatch(
    /column == 0u .*column \+ 1u >= WIDTH.*row == 0u.*row \+ 1u >= HEIGHT/
  );
  expect(kernel.source).toContain('neighborRow < 3u');
  expect(kernel.source).toContain('neighborColumn < 3u');
  expect(kernel.source).toContain(
    'zones[zonesOffset + first + neighborRow * WIDTH + neighborColumn] != zone'
  );
  expect(kernel.source).toContain('derivativeInvalid[derivativeInvalidOffset] != 0u');
});

it.each([
  1, 4
])('adds a single reader of the median sort for %i percentile columns', probabilityCount => {
  function describeRecipe(probabilities?: number) {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    const props = createProps(graph);
    if (probabilities === undefined) {
      delete props.heightProbabilities;
      delete props.output.height.quantiles;
    } else if (probabilities !== 4) {
      props.heightProbabilities = createTransientView(
        graph,
        'custom-probabilities',
        'float32',
        probabilities
      );
      props.output.height.quantiles = createTransientView(
        graph,
        'custom-quantiles',
        'float32',
        3 * probabilities
      );
    }
    return captureGraphCommandNodes(graph, () => {
      addRoofStatisticsRecipe(graph, props);
    });
  }
  const nodes = describeRecipe(probabilityCount);
  const quantileId = 'test-roofs-internal-quantiles-publish';
  const publication = nodes.filter(node => node.id === quantileId);
  expect(publication).toHaveLength(1);
  expect(nodes.filter(node => node.id !== quantileId).map(node => node.id)).toEqual(
    describeRecipe().map(node => node.id)
  );
  const summary = nodes.find(node => node.id === 'test-roofs-internal-height-summary-summary');
  for (const suffix of ['segment-offsets', 'sorted-values']) {
    const source = summary?.resources?.find(
      resource =>
        'buffer' in resource &&
        resource.usage === 'storage-read' &&
        'buffer' in resource.buffer &&
        resource.buffer.buffer.id === `test-roofs-internal-height-summary-${suffix}`
    );
    expect(source).toBeDefined();
    expect(
      publication[0].resources?.some(
        resource =>
          'buffer' in resource &&
          source &&
          'buffer' in source &&
          resource.buffer === source.buffer &&
          resource.usage === 'storage-read'
      )
    ).toBe(true);
  }
  const [kernel] = getGPUCommandNodeKernelSources(publication);
  expect(kernel.source).toContain('return getDyadicOrderStatisticProduct(count - 1u, probability)');
  expect(kernel.source).toContain('let rank = getRoofHeightQuantileRank(count, probability)');
  expect(kernel.source).toContain('getDyadicOrderStatisticFraction(rank)');
  expect(kernel.source).toContain(
    'if (probability == 0.5) { return median[medianOffset + footprint]; }'
  );
  const rankNumerator = (2 ** 24 - 1) * 3;
  expect(Math.floor(rankNumerator / 4)).toBe(12_582_911);
  expect(((rankNumerator % 4) * 20) / 4).toBe(5);
});

it('declares the published subtraction with both masks and a separate validity destination', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const nodes = captureGraphCommandNodes(graph, () => {
    addRoofStatisticsRecipe(graph, props);
  });
  const difference = nodes.filter(node => node.id === 'test-roofs-internal-height-difference');
  expect(difference).toHaveLength(1);
  const [kernel] = getGPUCommandNodeKernelSources(difference);
  expect(kernel.source).toContain('let result = leftSample - rightSample;');
  expect(kernel.source).toContain('leftValidity[LEFT_VALIDITY_OFFSET + pixelIndex] != 0u');
  expect(kernel.source).toContain('rightValidity[RIGHT_VALIDITY_OFFSET + pixelIndex] != 0u');
  expect(kernel.source).toContain('outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex]');
});

it('matches hand-derived ranks, ground counts and interior slope support', () => {
  const result = computeRoofStatisticsOnCPU(createRoofScene());
  // On the 8x8 roof, signed differences are column - row - 4. Removing the courtyard and three
  // invalid cells leaves 60 samples. At rank 14.75 the endpoints are -7 and -6.
  expect(result.rows[0]).toEqual({
    height: {median: -4, validCount: 60, validity: 1},
    ground: {median: 117, validCount: 62, validity: 1},
    slope: {classCounts: [0, 0, 25], validCount: 25, validity: 1},
    quantiles: [-11, -6.25, -4, -2, 2]
  });
  expect(result.rows[1].ground).toEqual({median: 122.5, validCount: 12, validity: 1});
  for (const row of result.rows.slice(1)) {
    expect(row.height).toEqual({median: NaN, validCount: 0, validity: 0});
    expect(row.slope).toEqual({classCounts: [0, 0, 0], validCount: 0, validity: 0});
    expect(row.quantiles).toEqual([NaN, NaN, NaN, NaN, NaN]);
  }
  expect(result.rows[2].ground).toEqual({median: NaN, validCount: 0, validity: 0});
  expect(result.complete).toBe(1);
  expect(linearPercentile([2, 10, 22, 30], 0.25)).toBe(8);
});

it('checks independent membership, DSM-only vertical slope, and the float32 height domain', () => {
  const overlap = computeRoofStatisticsOnCPU(createOverlappingRoofScene());
  expect(overlap.rows.map(row => row.height)).toEqual([
    {median: 12, validCount: 1, validity: 1},
    {median: 12, validCount: 1, validity: 1}
  ]);
  const [noGround] = computeRoofStatisticsOnCPU(createRoofWithoutGroundScene()).rows;
  expect(noGround.height).toEqual({median: NaN, validCount: 0, validity: 0});
  expect(noGround.slope).toEqual({classCounts: [0, 0, 1], validCount: 1, validity: 1});
  const [midpoint] = computeRoofStatisticsOnCPU(createMidpointRoofScene()).rows;
  expect(midpoint.height.median).toBe(2 ** -14);
  expect(midpoint.quantiles).toEqual([
    -1024,
    -512 + 2 ** -15,
    2 ** -14,
    512 + 3 * 2 ** -15,
    1024 + 2 ** -13
  ]);
  const [overflowing] = computeRoofStatisticsOnCPU(createOverflowingDifferenceScene()).rows;
  expect(overflowing.height).toEqual({median: NaN, validCount: 0, validity: 0});
  expect(overflowing.ground).toEqual({median: -(2 ** 127), validCount: 1, validity: 1});
});
