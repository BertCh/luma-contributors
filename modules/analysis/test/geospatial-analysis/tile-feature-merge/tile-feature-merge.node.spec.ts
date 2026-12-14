// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUTileFeatureMerge,
  type GPUTileFeatureMergeOutput
} from '../../../src/gpu-spatial-analysis/tile-feature-merge/gpu-tile-feature-merge';
import {TileFeatureMergePlan} from '../../../src/geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';
import type {
  DecodedTileFeature,
  TileFeatureMergePlanProps,
  TileFeatureMergeTile
} from '../../../src/geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';
import {materializeTileFeatureMerge} from '../../../src/gpu-spatial-analysis/tile-feature-merge/materialize-tile-feature-merge';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {makeMergeDestinations} from './tile-feature-merge-gpu-fixture';
import {
  CLIPPED_CONCAVE_FOOTPRINT,
  OBLIQUE_HOT_PIXEL_FOOTPRINT,
  WHOLE_FOOTPRINT,
  clippedPartContains,
  makeConcaveTileFixture,
  makeObliqueHotPixelFixture,
  makeObliqueSeamFixture,
  makeRectangleTile,
  makeTileFootprintFixture,
  measureFootprint,
  readLocalMVTFixture,
  readWholeFootprintGeoParquet
} from './tile-feature-merge-reference';

const unitPolygon: DecodedTileFeature = {
  id: 0,
  properties: {layerName: 'buildings'},
  geometry: {
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
        [0, 0]
      ]
    ]
  }
};
const unitTile: TileFeatureMergeTile = {
  provider: 'reference',
  tileId: 'unit',
  coreBounds: [0, 0, 1, 1],
  coordinates: 'planar',
  featureIdIsStable: true,
  data: [unitPolygon]
};

it('clips buffered copies in the common frame and preserves each contributing source row', () => {
  const plan = new TileFeatureMergePlan(makeTileFootprintFixture());
  expect(plan.groups).toHaveLength(1);
  const [group] = plan.groups;
  expect(group.identity).toEqual({
    provider: 'reference',
    layer: 'buildings',
    featureId: 'parcel/42'
  });
  expect(group.sources.map(({tileId, sourceFeatureRow}) => [tileId, sourceFeatureRow])).toEqual([
    ['left', 1],
    ['right', 0],
    ['right', 1]
  ]);
  expect(group.geometry.featureOffsets).toEqual([0, 1, 3, 5]);
  expect(group.geometry.polygonOffsets).toEqual([0, 2, 4, 5, 7, 8]);
  expect(group.geometry.ringOffsets).toEqual([0, 4, 8, 12, 16, 20, 24, 28, 32]);
  for (const [position, expected] of [
    [[5, 6], true],
    [[7, 6], false],
    [[7, 3], true],
    [[9, 3], false]
  ] as const) {
    expect(clippedPartContains(group.geometry, 0, position)).toBe(expected);
  }
  for (const [position, expected] of [
    [[7, 3], false],
    [[9, 6], false],
    [[11, 6], true],
    [[13.5, 2.5], false]
  ] as const) {
    expect(clippedPartContains(group.geometry, 1, position)).toBe(expected);
  }
  expect(clippedPartContains(group.geometry, 2, [13.5, 2.5])).toBe(true);
});

it('preserves both arms when a concave ring is clipped below its connecting strip', () => {
  const {geometry} = new TileFeatureMergePlan(makeConcaveTileFixture()).groups[0];
  expect(clippedPartContains(geometry, 0, [1, 1])).toBe(true);
  expect(clippedPartContains(geometry, 0, [3, 1])).toBe(false);
  expect(clippedPartContains(geometry, 0, [5, 1])).toBe(true);
  expect(clippedPartContains(geometry, 0, [1, 3])).toBe(false);
  let occupiedArea = 0;
  for (let y = 0.5; y < 4; y++) {
    for (let x = 0.5; x < 6; x++) occupiedArea += Number(clippedPartContains(geometry, 0, [x, y]));
  }
  expect(occupiedArea).toBe(measureFootprint(CLIPPED_CONCAVE_FOOTPRINT).area);
});

it('uses provider, layer and typed IDs and leaves each unresolved fragment separate', () => {
  const plan = new TileFeatureMergePlan({
    vertexTolerance: 1 / 16,
    tiles: [
      {
        ...unitTile,
        data: [
          unitPolygon,
          {...unitPolygon, id: '0'},
          {...unitPolygon, properties: {layerName: 'roads'}},
          {...unitPolygon, id: undefined},
          {...unitPolygon, id: Number.MAX_SAFE_INTEGER + 1},
          {...unitPolygon, properties: null},
          {...unitPolygon, id: '   '},
          {
            ...unitPolygon,
            geometry: {
              type: 'Polygon',
              coordinates: [
                [
                  [1, 0],
                  [2, 0],
                  [2, 1],
                  [1, 1],
                  [1, 0]
                ]
              ]
            }
          }
        ]
      },
      {...unitTile, provider: 'other'}
    ]
  });
  expect(plan.groups.map(group => group.identity)).toEqual([
    {provider: 'reference', layer: 'buildings', featureId: 0},
    {provider: 'reference', layer: 'buildings', featureId: '0'},
    {provider: 'reference', layer: 'roads', featureId: 0},
    null,
    null,
    null,
    null,
    {provider: 'other', layer: 'buildings', featureId: 0}
  ]);
  expect(plan.groups.map(group => group.sources[0].sourceFeatureRow)).toEqual([
    0, 1, 2, 3, 4, 5, 6, 0
  ]);
});

it('uses the selected layer and ID fields without coercing a uint64 string', () => {
  const feature = {
    ...unitPolygon,
    properties: {layer: 'buildings', identity: '18446744073709551615'}
  };
  const plan = new TileFeatureMergePlan({
    vertexTolerance: 1 / 16,
    layerProperty: 'layer',
    featureIdProperty: 'identity',
    tiles: [{...unitTile, data: [feature, unitPolygon]}]
  });
  expect(plan.groups.map(group => group.identity)).toEqual([
    {provider: 'reference', layer: 'buildings', featureId: '18446744073709551615'},
    null
  ]);
});

it('retains equal tile-local IDs as unresolved until their cross-tile stability is declared', () => {
  const first = makeRectangleTile('first', 7, [0, 0, 1, 1], false);
  const second = makeRectangleTile('second', 7, [3, 0, 4, 1], false);
  // Omitting the provider declaration is the default at the source boundary.
  const {featureIdIsStable: _declaredStability, ...secondTile} = second;
  const plan = new TileFeatureMergePlan({vertexTolerance: 1, tiles: [first, secondTile]});
  expect(plan.groups.map(group => group.identity)).toEqual([null, null]);
  expect(plan.groups.map(group => group.sources[0].featureId)).toEqual([7, 7]);
  const trusted = new TileFeatureMergePlan({
    vertexTolerance: 1,
    tiles: [
      {...first, featureIdIsStable: true},
      {...second, featureIdIsStable: true}
    ]
  });
  expect(trusted.groups.map(group => group.identity?.featureId)).toEqual([7]);
});

it('projects decoded WGS84 coordinates to Web Mercator before cutting edges', () => {
  const plan = new TileFeatureMergePlan({
    vertexTolerance: 8,
    tiles: [
      {
        ...unitTile,
        coordinates: 'wgs84',
        coreBounds: [0, 0, 1, 61],
        data: [
          {
            ...unitPolygon,
            geometry: {
              type: 'Polygon',
              coordinates: [
                [
                  [0, 0],
                  [2, 60],
                  [0, 60],
                  [0, 0]
                ]
              ]
            }
          }
        ]
      }
    ]
  });
  const {positions} = plan.groups[0].geometry;
  expect(positions.every(Number.isFinite)).toBe(true);
  const east = positions.filter(
    (_, ordinate) => ordinate % 2 === 1 && positions[ordinate - 1] === 111320
  );
  // Y(60°)/2 is 4,199,868.945 m, which snaps to 4,199,872 m on this grid.
  // Cutting the oblique edge in degrees instead would insert Y(30°), about 3,503,550 m.
  expect(east.sort((first, second) => first - second)).toEqual([4199872, 8399736]);
});

it('accepts local coordinates and the emitted layer from a public MVT source', async () => {
  const tile = await readLocalMVTFixture();
  const [group] = new TileFeatureMergePlan({
    tiles: [tile],
    featureIdProperty: 'providerId',
    vertexTolerance: 1
  }).groups;
  expect(group.identity).toEqual({
    provider: 'reference',
    layer: 'buildings',
    featureId: 'parcel/7'
  });
  expect(
    group.geometry.positions
      .filter((_, ordinate) => ordinate % 2 === 0)
      .sort((first, second) => first - second)
  ).toEqual([9, 9, 11, 11]);
  expect(group.geometry.positions.filter((_, ordinate) => ordinate % 2 === 1).sort()).toEqual([
    1, 1, 3, 3
  ]);
});

it('pre-snaps before narrowing to float32 and flags a new half-cell seam vertex', () => {
  const halfCell = new TileFeatureMergePlan({
    vertexTolerance: 1,
    tiles: [makeRectangleTile('half-cell', 7, [10.4999999, 0, 10.75, 2])]
  }).groups[0];
  expect([
    ...new Set(halfCell.geometry.positions.filter((_, ordinate) => ordinate % 2 === 0))
  ]).toEqual([10, 11]);
  expect(halfCell.approximation).toBe(1);
  const whole = new TileFeatureMergePlan(makeObliqueSeamFixture(false)).groups[0];
  const split = new TileFeatureMergePlan(makeObliqueSeamFixture(true)).groups[0];
  expect(whole.approximation).toBe(1);
  expect(split.approximation).toBe(1);
});

it('flags an on-grid oblique ring without relying on clipping or vertex movement', () => {
  const [group] = new TileFeatureMergePlan(makeObliqueHotPixelFixture()).groups;
  const ring = OBLIQUE_HOT_PIXEL_FOOTPRINT[0][0];
  expect(group.geometry.positions).toEqual(ring.slice(0, -1).flat());
  expect(group.sources).toHaveLength(1);
  expect(group.identity?.featureId).toBe('parcel/42');
  expect(group.approximation).toBe(1);
});

it('matches the closed-form area and per-edge oracle to the in-memory GeoParquet extract', async () => {
  const whole = measureFootprint(await readWholeFootprintGeoParquet());
  expect(whole).toEqual(measureFootprint(WHOLE_FOOTPRINT));
  expect(whole.area).toBe(49);
  expect(whole.ringCounts).toEqual([1, 2]);
});

it('rejects the same courtyard attached to the detached component', () => {
  const [[shell, courtyard], [island]] = WHOLE_FOOTPRINT;
  const correct = measureFootprint(WHOLE_FOOTPRINT);
  const swapped = measureFootprint([[shell], [island, courtyard]]);
  expect(swapped.area).toBe(correct.area);
  expect(swapped.ringCounts).toEqual(correct.ringCounts);
  expect(swapped.components).not.toEqual(correct.components);
});

const invalidOptions: readonly [Partial<TileFeatureMergePlanProps>, RegExp][] = [
  [{vertexTolerance: 0.3}, /vertexTolerance must be a power of two in/],
  [{vertexTolerance: 1 + Number.EPSILON}, /vertexTolerance must be a power of two in/],
  [{layerProperty: ''}, /layerProperty must be nonempty/],
  [{featureIdProperty: ' '}, /featureIdProperty must be nonempty/],
  [{tiles: new Array<TileFeatureMergeTile>(4097)}, /tiles length must be at most 4096/],
  [{tiles: [unitTile, unitTile]}, /tiles\[1\]\.tileId must be unique within provider/],
  [{tiles: [{...unitTile, provider: ''}]}, /tiles\[0\]\.provider must be nonempty/],
  [{tiles: [{...unitTile, tileId: ' '}]}, /tiles\[0\]\.tileId must be nonempty/],
  [
    {tiles: [{...unitTile, coreBounds: [1, 0, 0, 1]}]},
    /coreBounds must be four finite ordered XY bounds/
  ],
  [
    {tiles: [{...unitTile, transform: {scale: [0, 1], translation: [0, 0]}}]},
    /transform\.scale must contain two finite nonzero values/
  ],
  [
    {tiles: [{...unitTile, transform: {scale: [1, 1], translation: [0, Infinity]}}]},
    /transform\.translation must contain two finite values/
  ],
  [
    {tiles: [{...unitTile, transform: {scale: [Number.EPSILON / 4, 1], translation: [1, 0]}}]},
    /coreBounds must retain positive area/
  ],
  [
    {
      tiles: [
        {...unitTile, coordinates: undefined as unknown as TileFeatureMergeTile['coordinates']}
      ]
    },
    /coordinates must be planar or wgs84/
  ],
  [
    {tiles: [{...unitTile, featureIdIsStable: 'yes' as unknown as boolean}]},
    /featureIdIsStable must be boolean/
  ],
  [
    {tiles: [{...unitTile, coordinates: 'wgs84', coreBounds: [0, 0, 1, 90]}]},
    /coreBounds latitude must be in/
  ],
  [
    {tiles: [{...unitTile, transform: {scale: [1, 1], translation: [2 ** 18, 0]}}]},
    /clipped XY must be within 2\^21 vertexTolerance cells/
  ],
  [
    {tiles: [{...unitTile, data: new Array<DecodedTileFeature>(16385)}]},
    /tiles total feature count must be at most 16384/
  ],
  [
    {tiles: [{...unitTile, data: [{geometry: {type: 'Polygon', coordinates: null}}]}]},
    /geometry\.coordinates must be a polygon coordinate array/
  ],
  [
    {tiles: [{...unitTile, data: [{geometry: {type: 'MultiPolygon', coordinates: [null]}}]}]},
    /geometry\.coordinates must contain polygon ring arrays/
  ],
  [
    {tiles: [{...unitTile, data: [{geometry: {type: 'Polygon', coordinates: [[[0, 0]]]}}]}]},
    /rings must contain at least three XY positions/
  ],
  [
    {
      tiles: [
        {
          ...unitTile,
          data: [
            {
              geometry: {
                type: 'Polygon',
                coordinates: [
                  [
                    [0, 0],
                    [1, 0],
                    [0, NaN]
                  ]
                ]
              }
            }
          ]
        }
      ]
    },
    /positions must contain two finite XY ordinates/
  ],
  [
    {
      tiles: [
        {
          ...unitTile,
          data: [
            {
              geometry: {
                type: 'Polygon',
                coordinates: [
                  [
                    [0, 0],
                    [1, 0],
                    [0, 0]
                  ]
                ]
              }
            }
          ]
        }
      ]
    },
    /rings must contain at least three positions before closure/
  ],
  [
    {
      tiles: [
        {...unitTile, data: [{geometry: {type: 'Polygon', coordinates: [new Array(262145)]}}]}
      ]
    },
    /tiles input vertex count must be at most 262144/
  ]
];

it.each(
  invalidOptions.map(([overrides, message]) => ({overrides, message: message.source}))
)('refuses an invalid plan with $message', ({overrides, message}) => {
  expect(
    () =>
      new TileFeatureMergePlan({
        id: 'reference-merge',
        vertexTolerance: 1 / 16,
        tiles: [unitTile],
        ...overrides
      })
  ).toThrow(new RegExp(`^reference-merge .*${message}`));
});

it('materializes an empty batch and refuses a missing submission for a live group', async () => {
  const resolveBuffer = () => {
    throw new Error('An empty batch does not read a GPU buffer');
  };
  const empty = await materializeTileFeatureMerge(
    new TileFeatureMergePlan({
      vertexTolerance: 1 / 16,
      tiles: []
    }),
    {merges: [], resolveBuffer}
  );
  expect(empty.table.numRows).toBe(0);
  expect(empty.status).toEqual({
    count: 0,
    complete: 1,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    approximation: 0
  });
  await expect(
    materializeTileFeatureMerge(new TileFeatureMergePlan(makeTileFootprintFixture()), {
      merges: [],
      resolveBuffer
    })
  ).rejects.toThrow(/^tile-feature-merge merges length must equal the plan group count/);
});

it('refuses buffered coordinates that could lose a near-endpoint core intersection', () => {
  const far = -(2 ** 60);
  expect(
    () =>
      new TileFeatureMergePlan({
        vertexTolerance: 1,
        tiles: [
          {
            ...unitTile,
            data: [
              {
                ...unitPolygon,
                geometry: {
                  type: 'Polygon',
                  coordinates: [
                    [
                      [far, far],
                      [1, 1],
                      [1, 0],
                      [far, far]
                    ]
                  ]
                }
              }
            ]
          }
        ]
      })
  ).toThrow(/normalized XY must be finite and within 2\^24 vertexTolerance cells of zero/);
});

it('refuses a group outside the plan before using the caller destinations', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const plan = new TileFeatureMergePlan(makeTileFootprintFixture());
    expect(
      () =>
        new GPUTileFeatureMerge(graph, {
          id: 'reference-merge',
          plan,
          groupIndex: 1,
          capacity: {intersections: 128, nodedSegments: 128},
          output: {} as GPUTileFeatureMergeOutput
        })
    ).toThrow(/^reference-merge groupIndex must be an integer in \[0, 0\]/);
  } finally {
    device.destroy();
  }
});

it('detects a shared physical allocation even with distinct graph handles', async () => {
  const device = createNullWebGPUDevice();
  const buffers = new Map<GraphBufferHandle, Buffer>();
  try {
    const graph = new GPUCommandGraph(device);
    const plan = new TileFeatureMergePlan({
      vertexTolerance: 1,
      tiles: [
        makeRectangleTile('first', 7, [0, 0, 1, 1]),
        makeRectangleTile('second', 8, [3, 0, 4, 1])
      ]
    });
    const first = makeMergeDestinations(graph, buffers, 'first').output;
    const second = makeMergeDestinations(graph, buffers, 'second').output;
    const shared = buffers.get(first.geometry.positions.buffer);
    await expect(
      materializeTileFeatureMerge(plan, {
        merges: [
          {plan, groupIndex: 1, output: second},
          {plan, groupIndex: 0, output: first}
        ],
        resolveBuffer: handle =>
          handle === second.geometry.positions.buffer ? shared : buffers.get(handle)
      })
    ).rejects.toThrow(/merges groups 0 and 1 output ranges must be disjoint/);
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
    device.destroy();
  }
});

it('validates outputs before importing inputs and retains the validated provenance views', () => {
  const device = createNullWebGPUDevice();
  const buffers = new Map<GraphBufferHandle, Buffer>();
  try {
    const graph = new GPUCommandGraph(device);
    const otherGraph = new GPUCommandGraph(device);
    const plan = new TileFeatureMergePlan(makeTileFootprintFixture());
    const {output, allocate} = makeMergeDestinations(graph, buffers, 'retry');
    const foreign = makeMergeDestinations(otherGraph, buffers, 'foreign').output;
    const props = {
      id: 'reference-merge',
      plan,
      groupIndex: 0,
      capacity: {intersections: 128, nodedSegments: 128}
    };
    const construct = (destinations: GPUTileFeatureMergeOutput) =>
      new GPUTileFeatureMerge(graph, {...props, output: destinations});
    const wrongFormat = allocate('wrong-count-format', 'float32', 1);
    expect(() =>
      construct({
        ...output,
        status: {
          ...output.status,
          count: wrongFormat as unknown as typeof output.status.count
        }
      })
    ).toThrow(
      /^reference-merge output\.status\.count must be packed, uint32-aligned uint32 GPU data/
    );
    expect(() =>
      construct({
        ...output,
        status: {
          ...output.status,
          count: allocate('wrong-count-length', 'uint32', 2)
        }
      })
    ).toThrow(/^reference-merge output\.status\.count must contain exactly one row/);
    expect(() =>
      construct({...output, status: {...output.status, count: foreign.status.count}})
    ).toThrow(/^reference-merge views must belong to the target graph/);
    const withSourceIds = {...output.geometry, sourceIds: allocate('source-ids', 'uint32', 16)};
    expect(() => construct({...output, geometry: withSourceIds})).toThrow(
      /^reference-merge output\.geometry\.sourceIds is not written/
    );

    const original = allocate('source-rows', 'uint32', 16);
    const replacement = allocate('replacement', 'uint32', 16);
    const featureSources = {
      sourceRows: original,
      operandIds: allocate('operands', 'uint32', 16),
      mixed: allocate('mixed', 'uint32', 16)
    };
    const merge = construct({...output, featureSources});
    try {
      featureSources.sourceRows = replacement;
      const nodes = merge.getCommandNodes(graph);
      const publisher = nodes.find(node => node.id === 'reference-merge-publish-feature-sources');
      expect(merge.output.featureSources?.sourceRows).toBe(original);
      expect(publisher?.resources?.some(use => 'buffer' in use && use.buffer === original)).toBe(
        true
      );
      expect(publisher?.resources?.some(use => 'buffer' in use && use.buffer === replacement)).toBe(
        false
      );
      expect(nodes.length).toBeGreaterThan(0);
      expect(nodes.length).toBeLessThanOrEqual(merge.estimatedCommandNodeCount);
    } finally {
      merge.destroy();
    }
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
    device.destroy();
  }
});

it('retries on the same graph after allocation fails and skips a collision on the second import', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphBufferHandle, Buffer>();
  const id = 'collision-merge';
  const plan = new TileFeatureMergePlan(makeTileFootprintFixture());
  const {output, allocate} = makeMergeDestinations(graph, buffers, id);
  const occupied = allocate('internal-feature-offsets', 'uint32', 4);
  const props = {
    id,
    plan,
    groupIndex: 0,
    capacity: {intersections: 128, nodedSegments: 128},
    output
  };
  const createBuffer = device.createBuffer.bind(device);
  const staged: Buffer[] = [];
  const registration = vi.spyOn(graph, 'importBuffer');
  try {
    const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(bufferProps => {
      if (staged.length === 2) throw new Error('injected polygon-offsets allocation failure');
      const buffer = createBuffer(bufferProps);
      staged.push(buffer);
      return buffer;
    });
    try {
      expect(() => new GPUTileFeatureMerge(graph, props)).toThrow(
        'injected polygon-offsets allocation failure'
      );
      expect(registration).not.toHaveBeenCalled();
      expect(staged).toHaveLength(2);
      expect(staged.every(buffer => buffer.destroyed)).toBe(true);
    } finally {
      allocation.mockRestore();
    }

    const merge = new GPUTileFeatureMerge(graph, props);
    try {
      expect(registration.mock.calls.map(([descriptor]) => descriptor.id)).toEqual([
        `${id}-internal-positions`,
        occupied.buffer.id,
        `${occupied.buffer.id}-1`,
        `${id}-internal-polygon-offsets`,
        `${id}-internal-ring-offsets`
      ]);
      expect(buffers.get(occupied.buffer)?.destroyed).toBe(false);
      const topology = merge
        .getCommandNodes(graph)
        .find(node => node.id === `${id}-combine-topology`);
      expect(
        topology?.resources?.some(
          use =>
            'buffer' in use &&
            'buffer' in use.buffer &&
            use.buffer.buffer.id === `${occupied.buffer.id}-1`
        )
      ).toBe(true);
    } finally {
      merge.destroy();
    }
  } finally {
    registration.mockRestore();
    for (const buffer of buffers.values()) buffer.destroy();
    device.destroy();
  }
});
