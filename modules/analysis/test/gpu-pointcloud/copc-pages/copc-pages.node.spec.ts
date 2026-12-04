// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {COPCTileContent} from '@loaders.gl/tiles-3d/copc';
import {makeArrowVectorFromArray} from '@luma.gl/graph/arrow';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {projectionEngine} from '@math.gl/geospatial/projection';
import {Float64} from 'apache-arrow';
import {expect, it} from 'vitest';
import type {GPUSpatialFrame} from '../../../src/analysis-core/contracts/spatial-context';
import {
  COPCPointCloudPages,
  GPUCOPCPageOctree,
  type COPCPointCloudPagesProps,
  type GPUCOPCPageOctreeProps
} from '../../../src/pointcloud-analysis/copc-pages/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  FILE_ORIGIN,
  PROJECTED_POSITION_TOLERANCE_METERS,
  PROJECTED_WKT,
  REFERENCE_BOUNDS,
  REFERENCE_PAGES,
  REFERENCE_ROWS,
  SPATIAL_CONTEXT,
  getAbsoluteBounds,
  makeCOPCFixture,
  makeCOPCSource,
  readCOPCRows,
  sortedFixtureRows,
  toAbsolute
} from './copc-page-reference';

it('pages both nodes in the same frame and keeps node ordinals stable across batch sizes', async () => {
  const source = makeCOPCSource();
  try {
    const root = await source.getRootTile();
    const children = await source.getChildren(root);
    expect([root, ...children].map(({id, pointCount}) => [id, pointCount])).toEqual([
      ['0-0-0-0', 2],
      ['1-1-1-1', 3]
    ]);
    expect(await source.getChildren(children[0])).toEqual([]);
    const paging = await COPCPointCloudPages.create({
      source,
      spatialContext: SPATIAL_CONTEXT,
      batchSize: 2
    });
    expect(paging.frame.origin).toEqual(FILE_ORIGIN);
    expect(paging.frame.spatialContext.frame?.id).toMatch(/^las-cartesian:/);
    const pages = [
      ...(await collect(paging.readNode(root))),
      ...(await collect(paging.readNode(children[0])))
    ];
    expect(
      pages.map(({nodeId, nodeRowOffset, cloud}) => ({
        nodeId,
        nodeRowOffset,
        rows: readCOPCRows(cloud.data)
      }))
    ).toEqual(REFERENCE_PAGES);
    expect(pages.map(({cloud}) => [...cloud.data.sourceRows])).toEqual([[0, 1], [0, 1], [2]]);
    for (const page of pages) {
      expect(page.cloud.frame).toEqual(paging.frame);
      expect(page.cloud.gpsTimeEncoding?.globalEncoding).toBe(
        (await source.metadata).formatSpecificMetadata.header.globalEncoding
      );
      expect(page.approximation).toBe(1);
    }
    const ids = pages.flatMap(({nodeId, cloud}) =>
      Array.from(cloud.data.sourceRows, row => `${nodeId}:${row}`)
    );
    expect(new Set(ids).size).toBe(5);
    const absolute = pages.flatMap(({cloud}) =>
      readCOPCRows(cloud.data).map(row => toAbsolute(row, cloud.frame.origin))
    );
    expect(getAbsoluteBounds(absolute)).toEqual(REFERENCE_BOUNDS);
    expect(sortedFixtureRows(absolute)).toEqual(
      sortedFixtureRows(REFERENCE_ROWS.map(row => toAbsolute(row)))
    );

    const alternate = await COPCPointCloudPages.create({
      source,
      spatialContext: SPATIAL_CONTEXT,
      batchSize: 1
    });
    const fromChildFirst = await collect(alternate.readNode(children[0]));
    expect(fromChildFirst.map(page => page.cloud.data.sourceRows[0])).toEqual([0, 1, 2]);
    expect(fromChildFirst.flatMap(page => readCOPCRows(page.cloud.data))).toEqual([
      ...REFERENCE_PAGES[1].rows,
      ...REFERENCE_PAGES[2].rows
    ]);
  } finally {
    await source.close();
  }
});

it.each([
  {
    kind: 'crs',
    anchor: 'relative-origin',
    origin: [FILE_ORIGIN[0] - 1, FILE_ORIGIN[1] - 1],
    expectedXY: [FILE_ORIGIN[0] - 1, FILE_ORIGIN[1] - 1]
  },
  {
    kind: 'local-lambert-equal-area',
    anchor: 'projection-center',
    origin: [-122, 47],
    expectedXY: [0, 0]
  }
] satisfies (Required<Pick<GPUSpatialFrame, 'kind' | 'anchor' | 'origin'>> & {
  expectedXY: readonly [number, number];
})[])('honors the declared $anchor storage frame across pages', async ({
  kind,
  anchor,
  origin,
  expectedXY
}) => {
  const source = makeCOPCSource();
  try {
    const paging = await COPCPointCloudPages.create({
      source,
      batchSize: 1,
      spatialContext: {
        ...SPATIAL_CONTEXT,
        frame: {id: 'declared-copc-frame', kind, anchor, origin}
      }
    });
    const pages = await collect(paging.readNode(await source.getRootTile()));
    expect(pages).toHaveLength(2);
    expect(paging.frame.origin).toEqual([...expectedXY, FILE_ORIGIN[2]]);
    expect(paging.frame.spatialContext.frame?.origin).toEqual(origin);
    for (const page of pages) expect(page.cloud.frame).toEqual(paging.frame);
  } finally {
    await source.close();
  }
});

it('refuses invalid configuration, node shapes and an incomplete decode', async () => {
  const source = makeCOPCSource();
  try {
    const props = {source, spatialContext: SPATIAL_CONTEXT, batchSize: 2};
    const invalid: [object, RegExp][] = [
      [{id: ''}, /^copc-point-cloud-pages id must be a nonempty string/],
      [{batchSize: 0}, /^copc-point-cloud-pages batchSize must be an integer in \[1, 65536\]/],
      [{batchSize: 65537}, /^copc-point-cloud-pages batchSize must be an integer in \[1, 65536\]/],
      [{source: null}, /^copc-point-cloud-pages source must expose COPCTileSource metadata/],
      [{origin: [0, NaN, 0]}, /^copc-point-cloud-pages origin must contain exactly three finite/],
      [
        {unprojectPosition: 'identity'},
        /^copc-point-cloud-pages unprojectPosition must be a function/
      ],
      [
        {spatialContext: {...SPATIAL_CONTEXT, axisMetersPerUnit: [1, 1, 2]}},
        /^copc-point-cloud-pages spatialContext.axisMetersPerUnit must contain three equal/
      ]
    ];
    for (const [patch, message] of invalid) {
      await expect(COPCPointCloudPages.create({...props, ...patch})).rejects.toThrow(message);
    }
    const paging = await COPCPointCloudPages.create(props);
    const metadata = await source.metadata;
    const invalidMetadata = {
      ...metadata,
      formatSpecificMetadata: {
        ...metadata.formatSpecificMetadata,
        header: {
          ...metadata.formatSpecificMetadata.header,
          min: [0, 1, 2] as [number, number, number],
          max: [0, 0, 2] as [number, number, number]
        }
      }
    };
    await expect(
      COPCPointCloudPages.create({
        ...props,
        source: {
          metadata: Promise.resolve(invalidMetadata),
          loadTileContentInBatches: source.loadTileContentInBatches.bind(source)
        }
      })
    ).rejects.toThrow(
      /^copc-point-cloud-pages source metadata bounds must have finite XYZ minima and maxima/
    );
    await expect(collect(paging.readNode({id: '0-00-0-0', pointCount: 1}))).rejects.toThrow(
      /^copc-point-cloud-pages node.id must be a canonical/
    );
    await expect(collect(paging.readNode({id: '32-0-0-0', pointCount: 1}))).rejects.toThrow(
      /^copc-point-cloud-pages node.id depth must be an integer in \[0, 31\]/
    );
    await expect(collect(paging.readNode({id: '1-2-0-0', pointCount: 1}))).rejects.toThrow(
      /^copc-point-cloud-pages node.id x must be an integer in \[0, 1\]/
    );
    await expect(collect(paging.readNode({id: '0-0-0-0', pointCount: -1}))).rejects.toThrow(
      /^copc-point-cloud-pages node.pointCount must be an integer in \[0, 2147483647\]/
    );
    await expect(collect(paging.readNode({id: '0-0-0-0', pointCount: 1}))).rejects.toThrow(
      /^copc-point-cloud-pages node 0-0-0-0 content.pointCount must be at most the remaining declared node count 1; received 2/
    );
    await expect(collect(paging.readNode({id: '0-0-0-0', pointCount: 3}))).rejects.toThrow(
      /^copc-point-cloud-pages node 0-0-0-0 decoded point count must equal 3; received 2/
    );
    await expect(paging.readNode({id: '0-0-0-0', pointCount: 0}).next()).rejects.toThrow(
      /^copc-point-cloud-pages node 0-0-0-0 content.pointCount must be at most the remaining declared node count 0; received 2/
    );
    const controller = new AbortController();
    controller.abort(new Error('fixture cancelled'));
    await expect(
      collect(paging.readNode(await source.getRootTile(), controller.signal))
    ).rejects.toThrow('fixture cancelled');
  } finally {
    await source.close();
  }
});

it('consults the source for an empty node and yields no pages when no records are decoded', async () => {
  const source = makeCOPCSource();
  const emptyNode = {id: '1-0-0-0', pointCount: 0};
  const loadedNodeIds: string[] = [];
  try {
    const paging = await COPCPointCloudPages.create({
      spatialContext: SPATIAL_CONTEXT,
      source: {
        metadata: source.metadata,
        async *loadTileContentInBatches(tile) {
          loadedNodeIds.push(tile.id);
          if (tile.id !== emptyNode.id) yield* source.loadTileContentInBatches(tile);
        }
      }
    });
    expect(await collect(paging.readNode(emptyNode))).toEqual([]);
    expect(loadedNodeIds).toEqual([emptyNode.id]);
  } finally {
    await source.close();
  }
});

it('refuses malformed decoder metadata and columns before yielding a page', async () => {
  const source = makeCOPCSource();
  try {
    const root = await source.getRootTile();
    const dimensions = [
      'classification',
      'intensity',
      'returnNumber',
      'numberOfReturns',
      'GPS_TIME'
    ] as const;
    const [batch] = await collect(source.loadTileContentInBatches(root, {columns: dimensions}));
    const refusals: [object, RegExp][] = [
      [{pointCount: 1}, /content.data.numRows must equal content.pointCount/],
      [
        {data: batch.data.select(['POSITION', ...dimensions.slice(1)])},
        /content.data.classification must be present/
      ],
      [
        {cartographicOrigin: [0, Infinity, 0]},
        /content.cartographicOrigin must contain exactly three finite coordinates/
      ],
      [{coordinateSystem: 'other'}, /content.coordinateSystem must be cartesian or lnglat-offsets/],
      [
        {
          data: batch.data.setChild(
            'POSITION',
            makeArrowVectorFromArray(new Float64Array(6), new Float64(), 3)
          )
        },
        /content.data.POSITION must contain packed non-null float32 XYZ triples/
      ]
    ];
    for (const [patch, message] of refusals) {
      const paging = await COPCPointCloudPages.create({
        spatialContext: SPATIAL_CONTEXT,
        source: {
          metadata: source.metadata,
          loadTileContentInBatches: async function* () {
            yield {...batch, ...patch};
          }
        }
      });
      await expect(paging.readNode(root).next()).rejects.toThrow(message);
    }
  } finally {
    await source.close();
  }
});

it('restores projected tile offsets through a declared inverse and keeps Z offsets native', async () => {
  const source = makeCOPCSource();
  try {
    const root = await source.getRootTile();
    const [batch] = await collect(
      source.loadTileContentInBatches(root, {
        batchSize: 2,
        columns: ['classification', 'intensity', 'returnNumber', 'numberOfReturns', 'GPS_TIME']
      })
    );
    const useContent = (content: COPCTileContent): COPCPointCloudPagesProps['source'] => ({
      metadata: source.metadata,
      loadTileContentInBatches: async function* () {
        yield content;
      }
    });
    const projected = {
      ...batch,
      coordinateSystem: 'lnglat-offsets',
      cartographicOrigin: [12, 46, 500]
    } as const satisfies Omit<COPCTileContent, 'cartographicOrigin'> & {
      cartographicOrigin: readonly number[];
    };
    const props = {
      spatialContext: SPATIAL_CONTEXT,
      source: useContent({...projected, cartographicOrigin: [...projected.cartographicOrigin]})
    };
    const missingInverse = await COPCPointCloudPages.create(props);
    await expect(collect(missingInverse.readNode(root))).rejects.toThrow(
      /unprojectPosition must supply the inverse/
    );
    const invalidInverse = await COPCPointCloudPages.create({
      ...props,
      unprojectPosition: () => [0, 0, NaN]
    });
    await expect(collect(invalidInverse.readNode(root))).rejects.toThrow(
      /unprojectPosition must return three finite native coordinates for content.cartographicOrigin/
    );

    const paging = await COPCPointCloudPages.create({
      ...props,
      unprojectPosition: ([longitude, latitude, height]) => [
        FILE_ORIGIN[0] + 2 * (longitude - 12),
        FILE_ORIGIN[1] + 4 * (latitude - 46),
        FILE_ORIGIN[2] + 8 * (height - 500)
      ]
    });
    const [page] = await collect(paging.readNode(root));
    const positions = REFERENCE_PAGES[0].rows.flatMap(([x, y, z]) => [2 * x, 4 * y, z]);
    expect([...page.cloud.data.positions]).toEqual(positions);
  } finally {
    await source.close();
  }
});

it('round-trips actual projected loader batches to within the fixture precision', async () => {
  const source = makeCOPCSource(makeCOPCFixture(PROJECTED_WKT));
  try {
    const projection = projectionEngine.createProjection({from: 'EPSG:3857', to: 'WGS84'});
    let inverseCalls = 0;
    const paging = await COPCPointCloudPages.create({
      source,
      spatialContext: SPATIAL_CONTEXT,
      batchSize: 2,
      unprojectPosition: position => {
        inverseCalls++;
        return projection.unprojectSync(position);
      }
    });
    expect(paging.frame.sourceWKT).toBe(PROJECTED_WKT);
    const root = await source.getRootTile();
    const [rootContent] = await collect(source.loadTileContentInBatches(root, {batchSize: 2}));
    expect(rootContent.coordinateSystem).toBe('lnglat-offsets');
    const [child] = await source.getChildren(root);
    const pages = [
      ...(await collect(paging.readNode(root))),
      ...(await collect(paging.readNode(child)))
    ];
    expect(pages).toHaveLength(3);
    // Five point inverses and one origin inverse for each of three pages.
    expect(inverseCalls).toBe(8);
    for (const [index, page] of pages.entries()) {
      const rows = readCOPCRows(page.cloud.data);
      const expectedRows = REFERENCE_PAGES[index].rows;
      expect(rows).toHaveLength(expectedRows.length);
      for (const [row, points] of rows.entries()) {
        // The millimetre-scale fixture is well within 0.02 micrometres after loader rounding.
        for (let axis = 0; axis < 3; axis++) {
          expect(Number.isFinite(points[axis])).toBe(true);
          expect(Math.abs(points[axis] - expectedRows[row][axis])).toBeLessThanOrEqual(
            PROJECTED_POSITION_TOLERANCE_METERS
          );
        }
        expect(points.slice(3)).toEqual(expectedRows[row].slice(3));
      }
    }
  } finally {
    await source.close();
  }
});

it('validates packed octree ports and records the status kernel within its command-node estimate', async () => {
  const source = makeCOPCSource();
  const device = createNullWebGPUDevice();
  try {
    const paging = await COPCPointCloudPages.create({
      source,
      spatialContext: SPATIAL_CONTEXT,
      batchSize: 2
    });
    const [page] = await collect(paging.readNode(await source.getRootTile()));
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view = <Format extends 'uint32' | 'float32x3'>(format: Format, length = 1) =>
      createTransientView(graph, `test-copc-${serial++}`, format, length);
    const output = {
      nodes: view('uint32', 16),
      pointIndices: view('uint32', 2),
      status: {
        count: view('uint32'),
        requiredCount: view('uint32'),
        overflow: view('uint32'),
        invalidCount: view('uint32'),
        complete: view('uint32'),
        approximation: view('uint32')
      }
    };
    const props = {
      id: 'test-copc',
      page,
      maximumDepth: 10,
      positions: view('float32x3', 2),
      output
    } satisfies GPUCOPCPageOctreeProps;
    const sharedOutput = view('uint32', 18).buffer;
    const adjacentNodes = graph.createDataView(sharedOutput, {format: 'uint32', length: 16});
    const adjacentPointIndices = graph.createDataView(sharedOutput, {
      format: 'uint32',
      length: 2,
      byteOffset: 64
    });
    expect(
      () =>
        new GPUCOPCPageOctree({
          ...props,
          output: {...output, nodes: adjacentNodes, pointIndices: adjacentPointIndices}
        })
    ).not.toThrow();
    const overlappingPointIndices = graph.createDataView(sharedOutput, {
      format: 'uint32',
      length: 2,
      byteOffset: 60
    });
    const sharedStatus = view('uint32', 2).buffer;
    const alignedStatusOverlap = {
      count: graph.createDataView(sharedStatus, {format: 'uint32', length: 1}),
      complete: graph.createDataView(sharedStatus, {format: 'uint32', length: 1, byteOffset: 4})
    };
    const invalid: [object, RegExp][] = [
      [{id: ''}, /^gpu-copc-page-octree id must be a nonempty string/],
      [{page: null}, /^test-copc page must be a decoded COPC point-cloud page/],
      [
        {page: {...page, cloud: {...page.cloud, pointCount: 65537}}},
        /^test-copc page.cloud.pointCount must be an integer in \[1, 65536\]/
      ],
      [
        {page: {...page, cloud: {...page.cloud, pointCount: 1}}},
        /^test-copc page.cloud.data.positions must contain three coordinates per point/
      ],
      [
        {
          page: {
            ...page,
            cloud: {
              ...page.cloud,
              data: {...page.cloud.data, positions: new Float32Array([3.4e38, 0, 0, -3.4e38, 0, 0])}
            }
          }
        },
        /^test-copc page.cloud.positions must fit a finite positive float32 cube/
      ],
      [{maximumDepth: 11}, /^test-copc maximumDepth must be an integer in \[0, 10\]/],
      [{nodePointLimit: 0}, /^test-copc nodePointLimit must be an integer in \[1, 65536\]/],
      [{samplingLevels: 0}, /^test-copc samplingLevels must be an integer in \[1, 10\]/],
      [{positions: view('uint32', 2)}, /^test-copc positions must be packed.*float32x3/],
      [{positions: view('float32x3')}, /^test-copc positions must have 2 rows/],
      [
        {output: null},
        /^test-copc output must provide nodes, pointIndices and named scalar status views/
      ],
      [
        {output: {...output, nodes: view('float32x3', 16)}},
        /^test-copc output.nodes must be packed.*uint32/
      ],
      [
        {output: {...output, nodes: view('uint32', 15)}},
        /^test-copc output.nodes capacity .*integer in \[1, 65536\]/
      ],
      [
        {output: {...output, pointIndices: view('float32x3', 2)}},
        /^test-copc output.pointIndices must be packed.*uint32/
      ],
      [
        {output: {...output, pointIndices: view('uint32', 3)}},
        /^test-copc output.pointIndices must have 2 rows/
      ],
      [
        {output: {...output, status: {...output.status, converged: view('uint32')}}},
        /^test-copc output.status.converged has no writer/
      ],
      [
        {output: {...output, status: {...output.status, count: undefined}}},
        /^test-copc output.status.count must be one packed view/
      ],
      [
        {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
        /^test-copc output.status.complete must have 1 rows/
      ],
      [
        {output: {...output, status: {...output.status, complete: output.status.count}}},
        /^test-copc .*aligned binding byte ranges must not overlap/
      ],
      [
        {output: {...output, status: {...output.status, ...alignedStatusOverlap}}},
        /^test-copc .*aligned binding byte ranges must not overlap/
      ],
      [
        {output: {...output, nodes: adjacentNodes, pointIndices: overlappingPointIndices}},
        /^test-copc .*logical byte ranges must not overlap/
      ],
      [
        {
          output: {
            ...output,
            pointIndices: graph.createDataView(props.positions.buffer, {
              format: 'uint32',
              length: 2
            })
          }
        },
        /^test-copc outputs must not share buffers with inputs/
      ]
    ];
    for (const [patch, message] of invalid) {
      expect(() => new GPUCOPCPageOctree({...props, ...patch})).toThrow(message);
    }

    const tree = new GPUCOPCPageOctree(props);
    expect(tree.origin).toEqual(REFERENCE_PAGES[0].rows[1].slice(0, 3));
    expect(tree.size).toBeGreaterThan(8 / 1024);

    // The inclusive unpadded interval [0, maxFloat32] would fit, but the documented padded
    // extent is not finite. Keep this as a construction refusal rather than promise GPU results.
    const maximumFloat32 = 2 ** 128 - 2 ** 104;
    const extremePage = {
      ...page,
      cloud: {
        ...page.cloud,
        data: {...page.cloud.data, positions: new Float32Array([0, 0, 0, maximumFloat32, 0, 0])}
      }
    } as typeof page;
    expect(() => new GPUCOPCPageOctree({...props, page: extremePage})).toThrow(
      /^test-copc page.cloud.positions must fit a finite positive float32 cube after padding/
    );
    output.status.complete = view('uint32', 3);
    props.maximumDepth = 0;
    const commands = tree.getCommandNodes(graph);
    expect(commands.length).toBeLessThanOrEqual(tree.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(commands);
    expect(kernels.get('test-copc-publish-status')).toContain('retainedPoints == POINT_COUNT');
    expect(kernels.constantsById.get('test-copc-publish-status')).toMatchObject({
      NODE_CAPACITY: 2,
      POINT_COUNT: 2
    });
    expect(commands.some(command => command.id.includes('advance-10'))).toBe(true);
  } finally {
    device.destroy();
    await source.close();
  }
});

async function collect<Value>(values: AsyncIterable<Value>): Promise<Value[]> {
  const result: Value[] = [];
  for await (const value of values) result.push(value);
  return result;
}
