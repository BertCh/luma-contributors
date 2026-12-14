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
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUPointCloudGeoidParameterValues,
  GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT,
  GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT,
  GPUPointCloudGroundHeight,
  type GPUPointCloudGeoid,
  type GPUPointCloudGroundHeightProps
} from '../../../src/pointcloud-analysis/ground-interpolation/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  DELAUNAY_GROUND,
  DELAUNAY_QUERIES,
  DELAUNAY_TRIANGLES,
  geoidReference,
  GEOID_GRID,
  GEOID_QUERIES,
  MIDPOINT_GROUND,
  MIDPOINT_QUERY,
  NEAR_TIE_GROUND,
  NEAR_TIE_QUERY,
  nearestGroundReference,
  NEAREST_GROUND,
  NEAREST_MASK,
  NEAREST_QUERIES,
  triangulatedGroundReference
} from './ground-height-reference';

const ID = 'gpu-pointcloud-ground-height';

function withProps(
  run: (
    graph: GPUCommandGraph,
    props: GPUPointCloudGroundHeightProps,
    geoid: GPUPointCloudGeoid
  ) => void
): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props: GPUPointCloudGroundHeightProps = {
      positions: createTransientView(graph, 'positions', 'float32x3', 5),
      groundPositions: createTransientView(graph, 'ground', 'float32x3', 4),
      method: 'nearest',
      output: {
        heights: createTransientView(graph, 'heights', 'float32', 5),
        validity: createTransientView(graph, 'validity', 'uint32', 5),
        pointStatus: createTransientView(graph, 'point-status', 'uint32', 5)
      }
    };
    const geoid: GPUPointCloudGeoid = {
      grid: GEOID_GRID,
      band: {
        id: 'geoid',
        format: 'float32',
        storage: {kind: 'buffer', values: createTransientView(graph, 'undulation', 'float32', 4)},
        validity: createTransientView(graph, 'grid-validity', 'uint32', 4)
      },
      parameters: createTransientView(
        graph,
        'geoid-params',
        'float32',
        GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH
      ),
      direction: 'ellipsoidal-to-orthometric'
    };
    run(graph, props, geoid);
  } finally {
    device.destroy();
  }
}

it('the independent references distinguish ties, two triangle slopes, hull rejection and geoid nodata', () => {
  expect(
    NEAREST_QUERIES.slice(0, 4).map(query =>
      nearestGroundReference(query, NEAREST_GROUND, NEAREST_MASK)
    )
  ).toEqual([11, 11, 90, 130]);
  expect(
    DELAUNAY_QUERIES.slice(0, 5).map(query =>
      triangulatedGroundReference(query, DELAUNAY_GROUND, DELAUNAY_TRIANGLES)
    )
  ).toEqual([15.5, 9, 17, 24, undefined]);
  expect(GEOID_QUERIES.map(point => geoidReference(point, GEOID_GRID, [2, 6, 10, 18]))).toEqual([
    2,
    7.5,
    undefined,
    18,
    undefined
  ]);
  expect(
    GEOID_QUERIES.map(point =>
      geoidReference(point, GEOID_GRID, [2, 6, 10, -9999], undefined, -9999)
    )
  ).toEqual([2, undefined, undefined, undefined, undefined]);
  expect(
    geoidReference(
      [10.5, 19.5],
      {
        ...GEOID_GRID,
        affine: [1, 0, 10, 0, -1, 20],
        pixelInterpretation: 'area'
      },
      [2, 6, 10, 18]
    )
  ).toBe(2);
});

it('packs both inverse axes, retaining the affine row direction and local origin', () => {
  const parameters = getGPUPointCloudGeoidParameterValues(GEOID_GRID, [9, 18], {
    scale: 2,
    offset: -1,
    noDataValue: -9999
  });
  expect(Array.from(parameters)).toEqual([1, 2, 2, 1, 0, -2, 0.5, 0.25, 0, -0.5, 2, -1, -9999]);
});

it('resolves a sub-double distance difference and retains the hand-derived signed midpoint height', () => {
  expect(NEAR_TIE_QUERY[2] - nearestGroundReference(NEAR_TIE_QUERY, NEAR_TIE_GROUND)!).toBe(9);
  expect(
    MIDPOINT_QUERY[2] - triangulatedGroundReference(MIDPOINT_QUERY, MIDPOINT_GROUND, [[0, 1, 2]])!
  ).toBe(-(2 ** -12));
});

type GroundRefusal = [
  string,
  RegExp,
  (
    graph: GPUCommandGraph,
    props: GPUPointCloudGroundHeightProps
  ) => Partial<GPUPointCloudGroundHeightProps>
];

const groundRefusals: GroundRefusal[] = [
  ['missing output', /output must provide three packed views/, () => ({output: undefined})],
  ['unknown method', /method must be nearest or delaunay/, () => ({method: 'idw' as 'nearest'})],
  [
    'query format',
    /positions must be packed, uint32-aligned float32x3/,
    (_graph, props) => ({
      positions: props.output.heights as unknown as GraphDataView<'float32x3'>
    })
  ],
  [
    'site format',
    /groundPositions must be packed, uint32-aligned float32x3/,
    (_graph, props) => ({
      groundPositions: props.output.heights as unknown as GraphDataView<'float32x3'>
    })
  ],
  [
    'mask length',
    /mask must have 4 rows/,
    graph => ({
      mask: createTransientView(graph, 'short-mask', 'uint32', 3)
    })
  ],
  [
    'mask format',
    /mask must be packed, uint32-aligned uint32/,
    (_graph, props) => ({
      mask: props.output.heights as unknown as GraphDataView<'uint32'>
    })
  ],
  ['lower visit limit', /maximumNodeVisits.*\[1, 7\]/, () => ({maximumNodeVisits: 0})],
  ['upper visit limit', /maximumNodeVisits.*\[1, 7\]/, () => ({maximumNodeVisits: 8})],
  [
    'coordinate space',
    /does not support longitude-latitude/,
    () => ({
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
    })
  ],
  [
    'output length',
    /output\.heights must have 5 rows/,
    (graph, props) => ({
      output: {...props.output, heights: createTransientView(graph, 'short-height', 'float32', 1)}
    })
  ],
  [
    'output format',
    /output\.validity must be packed, uint32-aligned uint32/,
    (_graph, props) => ({
      output: {
        ...props.output,
        validity: props.output.heights as unknown as GraphDataView<'uint32'>
      }
    })
  ],
  [
    'output alias',
    /output\.validity.*output\.pointStatus|output\.pointStatus.*output\.validity/,
    (_graph, props) => ({
      output: {...props.output, pointStatus: props.output.validity}
    })
  ],
  [
    'input/output alias',
    /outputs must not share buffers with inputs: output\.heights conflicts with positions/,
    (graph, props) => ({
      output: {
        ...props.output,
        heights: graph.createDataView(props.positions.buffer, {format: 'float32', length: 5})
      }
    })
  ],
  [
    'nearest site limit',
    /groundPositions row count.*1048576/,
    graph => ({
      groundPositions: createTransientView(
        graph,
        'nearest-too-large',
        'float32x3',
        GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT + 1
      )
    })
  ],
  [
    'Delaunay site limit',
    /groundPositions row count.*2048/,
    graph => ({
      method: 'delaunay',
      groundPositions: createTransientView(
        graph,
        'delaunay-too-large',
        'float32x3',
        GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT + 1
      )
    })
  ]
];

it.each(groundRefusals)('refuses %s at construction', (_name, message, getChanges) => {
  withProps((graph, props) => {
    const changes = getChanges(graph, props);
    expect(() => new GPUPointCloudGroundHeight({...props, ...changes})).toThrow(
      new RegExp(`^${ID} (?:${message.source})`)
    );
  });
});

it('refuses malformed geoid grid, raster and parameter views', () => {
  withProps((graph, props, geoid) => {
    const shortValues = createTransientView(graph, 'short-values', 'float32', 3);
    const badBand = {...geoid.band, format: 'uint32'} as unknown as GPUPointCloudGeoid['band'];
    const tests: [Partial<GPUPointCloudGeoid>, RegExp][] = [
      [{direction: 'forward' as GPUPointCloudGeoid['direction']}, /geoid.direction must be/],
      [{grid: {...geoid.grid, width: 0}}, /geoid.grid.width.*\[1, 8388608\]/],
      [{grid: {...geoid.grid, height: 0}}, /geoid.grid.height.*\[1, 8388608\]/],
      [{grid: {...geoid.grid, width: 65536, height: 65536}}, /geoid.grid cell count/],
      [{grid: {...geoid.grid, affine: [1, 2, 0, 2, 4, 0]}}, /geoid grid.affine must be invertible/],
      [{band: badBand}, /geoid.band must be a float32 buffer raster band/],
      [
        {band: {...geoid.band, storage: {kind: 'buffer', values: shortValues}}},
        /geoid.band.storage.values must have 4 rows/
      ],
      [
        {band: {...geoid.band, validity: props.output.validity}},
        /geoid.band.validity must have 4 rows/
      ],
      [
        {band: {...geoid.band, noDataValue: Infinity}},
        /geoid.band.noDataValue must be a finite number/
      ],
      [{band: {...geoid.band, scale: Infinity}}, /geoid.band.scale must be a finite number/],
      [{band: {...geoid.band, offset: Infinity}}, /geoid.band.offset must be a finite number/],
      [{parameters: shortValues}, /geoid.parameters must have 13 rows/],
      [
        {positions: createTransientView(graph, 'short-geoid-positions', 'float32x2', 4)},
        /geoid.positions must have 5 rows/
      ]
    ];
    for (const [changes, message] of tests) {
      expect(
        () => new GPUPointCloudGroundHeight({...props, geoid: {...geoid, ...changes}})
      ).toThrow(new RegExp(`^${ID} (?:${message.source})`));
    }
  });
});

it('refuses a declared geoid CRS conflict only when reusing query XY', () => {
  withProps((graph, props, geoid) => {
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {kind: 'crs', id: 'web-mercator', crs: 'EPSG:3857'}
    } as const;
    const declarations = {
      authority: {authority: 'EPSG:4326'},
      projectionJson: {projectionJson: {id: {authority: 'EPSG', code: 4326}}},
      wellKnownText: {wellKnownText: 'GEOGCS["WGS 84",AUTHORITY["EPSG","4326"]]'}
    };
    const positions = createTransientView(graph, 'transformed', 'float32x2', 5);
    for (const coordinateReferenceSystem of Object.values(declarations)) {
      const grid = {...geoid.grid, coordinateReferenceSystem};
      expect(
        () => new GPUPointCloudGroundHeight({...props, spatialContext, geoid: {...geoid, grid}})
      ).toThrow(
        /^gpu-pointcloud-ground-height geoid\.grid\.coordinateReferenceSystem \(EPSG:4326\) must match spatialContext\.frame\.crs \(EPSG:3857\)/
      );
      expect(
        () =>
          new GPUPointCloudGroundHeight({
            ...props,
            spatialContext,
            geoid: {...geoid, grid, positions}
          })
      ).not.toThrow();
    }
    const matching = {...geoid.grid, coordinateReferenceSystem: {authority: 'epsg:3857'}};
    expect(
      () =>
        new GPUPointCloudGroundHeight({
          ...props,
          spatialContext,
          geoid: {...geoid, grid: matching}
        })
    ).not.toThrow();
    const malformed = {...geoid.grid, coordinateReferenceSystem: {wellKnownText: '['}};
    expect(
      () =>
        new GPUPointCloudGroundHeight({
          ...props,
          spatialContext,
          geoid: {...geoid, grid: malformed}
        })
    ).toThrow(
      /^gpu-pointcloud-ground-height geoid\.grid\.coordinateReferenceSystem\.wellKnownText must be valid WKT/
    );
  });
});

it.each([
  'nearest',
  'delaunay'
] as const)('bounds the %s graph and snapshots nested port maps', method => {
  withProps((graph, props, geoid) => {
    recordWGSLKernelNodes(graph);
    const originalStatus = props.output.pointStatus;
    const contributor = new GPUPointCloudGroundHeight({
      ...props,
      geoid,
      method,
      maximumNodeVisits: 2
    });
    geoid.direction = 'orthometric-to-ellipsoidal';
    props.output.pointStatus = createTransientView(graph, 'replacement-status', 'uint32', 5);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeGreaterThan(1);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getGPUCommandNodeKernelSources(nodes)
      .map(record => record.source)
      .join('\n');
    const publication = getWGSLKernelNodeRecord(graph, `${ID}-publish`);
    expect(publication?.bindings.find(binding => binding.name === 'pointStatus')?.view).toBe(
      originalStatus
    );
    expect(sources).toContain('MAXIMUM_NODE_VISITS: u32 = 2u');
    expect(sources).toContain('sampleGeoid(point)');
    expect(sources).toContain('let signedCorrection = -bitcast<f32>(shifts[shiftWord])');
    expect(sources).toContain('if (!canAddGroundHeights(height, signedCorrection))');
    if (method === 'nearest') {
      expect(sources).toContain('comparison == 0 && row < bestRow');
      expect(sources).toMatch(
        /if \(all\(largest <= magnitudeLimit\)\) \{\s+let firstDifference = first - point/
      );
    } else {
      expect(sources).toContain('groupConverged[groupConvergedOffset] != 1u');
      expect(sources).toContain('index >= triangleCount[triangleCountOffset]');
    }
  });
});
