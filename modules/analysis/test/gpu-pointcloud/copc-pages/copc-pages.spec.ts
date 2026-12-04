// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPU_POINT_CLOUD_OCTREE_NODE_STRIDE} from '@luma.gl/graph/gpu-pointcloud';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {
  COPCPointCloudPages,
  GPUCOPCPageOctree
} from '../../../src/pointcloud-analysis/copc-pages/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {GPURasterSampling} from '../../../src/raster-analysis/raster-sampling/gpu-raster-sampling';
import {getGPURasterSamplingParameterValues} from '../../../src/raster-analysis/raster-sampling/raster-sampling-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  FILE_ORIGIN,
  REFERENCE_BOUNDS,
  REFERENCE_PAGES,
  SPATIAL_CONTEXT,
  getAbsoluteBounds,
  makeCOPCSource,
  readCOPCRows,
  toAbsolute
} from './copc-page-reference';

it('indexes each bounded COPC page with additive ownership and preserves every uploaded column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = makeCOPCSource();
  const ids: string[] = [];
  const absoluteRows: number[][] = [];
  let pageIndex = 0;
  try {
    const paging = await COPCPointCloudPages.create({
      source,
      spatialContext: SPATIAL_CONTEXT,
      batchSize: 2
    });
    const root = await source.getRootTile();
    for (const node of [root, ...(await source.getChildren(root))]) {
      for await (const page of paging.readNode(node)) {
        const expected = REFERENCE_PAGES[pageIndex++];
        expect(page.nodeId).toBe(expected.nodeId);
        expect(page.nodeRowOffset).toBe(expected.nodeRowOffset);
        const pointCount = expected.rows.length;
        const fixture = makeSpatialFixture(device);
        const {graph} = fixture;
        const poison = (length: number) => new Uint32Array(length).fill(0x7fc00000);
        const makeScalar = (length = 1) => fixture.view('uint32', poison(length));
        const gpsTime = device.createBuffer({
          data: poison(pointCount * 2),
          usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
        });
        try {
          const positions = fixture.view('float32x3', poison(pointCount * 3));
          const sourceRows = makeScalar(pointCount);
          const classifications = makeScalar(pointCount);
          const intensity = makeScalar(pointCount);
          const returnNumber = makeScalar(pointCount);
          const numberOfReturns = makeScalar(pointCount);
          const views = page.cloud.addToGraph(graph, {
            positions: positions.view,
            sourceRows: sourceRows.view,
            classifications: classifications.view,
            intensity: intensity.view,
            returnNumber: returnNumber.view,
            numberOfReturns: numberOfReturns.view,
            gpsTime: importGraphBuffer(graph, 'copc-gps-time', gpsTime, 'uint32x2', pointCount)
          });
          const addTree = (id: string, capacity: number) => {
            const nodeWords = capacity * GPU_POINT_CLOUD_OCTREE_NODE_STRIDE;
            const treeData = makeScalar(nodeWords + pointCount);
            const nodes = graph.createDataView(treeData.view.buffer, {
              format: 'uint32',
              length: nodeWords
            });
            const pointIndices = graph.createDataView(treeData.view.buffer, {
              format: 'uint32',
              length: pointCount,
              byteOffset: nodeWords * Uint32Array.BYTES_PER_ELEMENT
            });
            const statusScalars = {
              count: makeScalar(),
              requiredCount: makeScalar(),
              overflow: makeScalar(),
              invalidCount: makeScalar(),
              complete: makeScalar(),
              approximation: makeScalar()
            };
            graph.add(
              new GPUCOPCPageOctree({
                id,
                page,
                positions: views.positions,
                maximumDepth: 1,
                nodePointLimit: 1,
                output: {
                  nodes,
                  pointIndices,
                  status: {
                    count: statusScalars.count.view,
                    requiredCount: statusScalars.requiredCount.view,
                    overflow: statusScalars.overflow.view,
                    invalidCount: statusScalars.invalidCount.view,
                    complete: statusScalars.complete.view,
                    approximation: statusScalars.approximation.view
                  }
                }
              })
            );
            return {
              async read() {
                const words = await readIntegers(treeData.buffer);
                const status = Object.fromEntries(
                  await Promise.all(
                    Object.entries(statusScalars).map(
                      async ([name, {buffer}]) => [name, await readIntegers(buffer)] as const
                    )
                  )
                );
                return {
                  nodeRecords: words.slice(0, nodeWords),
                  pointOrder: words.slice(nodeWords),
                  status
                };
              },
              poisonOutputs() {
                treeData.buffer.write(poison(nodeWords + pointCount));
                for (const {buffer} of Object.values(statusScalars)) buffer.write(poison(1));
              }
            };
          };
          const tree = addTree('copc-test-full', pointCount);
          const isRootPage = pageIndex === 1;
          const limitedTree = isRootPage ? addTree('copc-test-limited', 1) : undefined;
          await fixture.run();

          const treeResult = await tree.read();
          const {nodeRecords, pointOrder, status} = treeResult;
          expect(status).toEqual({
            count: [pointCount],
            requiredCount: [pointCount],
            overflow: [0],
            invalidCount: [0],
            complete: [1],
            approximation: [1]
          });
          const missing = 0xffffffff;
          // The root page arrives in octant order 100, 000. Its root takes the lowest Morton
          // point (row 1), leaving row 0 in octant 100 (prefix 4, child mask 1 << 4).
          if (isRootPage) {
            expect(nodeRecords).toEqual([
              0,
              0,
              missing,
              1,
              16,
              0,
              1,
              2,
              4,
              1,
              0,
              missing,
              0,
              1,
              1,
              1
            ]);
            expect(pointOrder).toEqual([1, 0]);
          } else if (pointCount === 2) {
            expect(nodeRecords).toEqual([
              0,
              0,
              missing,
              1,
              128,
              0,
              1,
              2,
              7,
              1,
              0,
              missing,
              0,
              1,
              1,
              1
            ]);
            expect(pointOrder).toEqual([0, 1]);
          } else {
            expect(nodeRecords).toEqual([0, 0, missing, missing, 0, 0, 1, 1]);
            expect(pointOrder).toEqual([0]);
          }
          const originalRows = await readIntegers(sourceRows.buffer);
          const ownedOrdinals: number[][] = [];
          for (let treeNode = 0; treeNode < pointCount; treeNode++) {
            const recordOffset = treeNode * GPU_POINT_CLOUD_OCTREE_NODE_STRIDE;
            const start = nodeRecords[recordOffset + 5];
            const count = nodeRecords[recordOffset + 6];
            const ordinals = pointOrder
              .slice(start, start + count)
              .map(pointIndex => originalRows[pointIndex]);
            ownedOrdinals.push(ordinals);
            ids.push(...ordinals.map(ordinal => `${page.nodeId}:${ordinal}`));
          }
          const expectedOrdinals = isRootPage ? [[1], [0]] : pointCount === 2 ? [[0], [1]] : [[2]];
          expect(ownedOrdinals).toEqual(expectedOrdinals);
          const rows = readCOPCRows({
            positions: await readFloats(positions.buffer),
            classifications: await readIntegers(classifications.buffer),
            intensity: await readIntegers(intensity.buffer),
            returnNumber: await readIntegers(returnNumber.buffer),
            numberOfReturns: await readIntegers(numberOfReturns.buffer),
            gpsTime: await readIntegers(gpsTime)
          });
          expect(rows).toEqual(expected.rows);
          absoluteRows.push(...rows.map(row => toAbsolute(row, page.cloud.frame.origin)));

          const limitedResult = await limitedTree?.read();
          if (limitedResult) {
            expect(limitedResult.status).toEqual({
              count: [1],
              requiredCount: [2],
              overflow: [1],
              invalidCount: [0],
              complete: [0],
              approximation: [1]
            });
          }
          // The same compiled graph must republish the outputs after all caller-owned words change.
          tree.poisonOutputs();
          limitedTree?.poisonOutputs();
          await fixture.run();
          expect(await tree.read()).toEqual(treeResult);
          if (limitedTree) expect(await limitedTree.read()).toEqual(limitedResult);
        } finally {
          fixture.destroy();
          gpsTime.destroy();
        }
      }
    }
    expect(pageIndex).toBe(3);
    expect(ids).toEqual(['0-0-0-0:1', '0-0-0-0:0', '1-1-1-1:0', '1-1-1-1:1', '1-1-1-1:2']);
    expect(getAbsoluteBounds(absoluteRows)).toEqual(REFERENCE_BOUNDS);
  } finally {
    await source.close();
  }
});

it('samples two COPC pages through coordinate views in the shared LAS frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = makeCOPCSource();
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  try {
    const paging = await COPCPointCloudPages.create({source, spatialContext: SPATIAL_CONTEXT});
    const root = await source.getRootTile();
    const [child] = await source.getChildren(root);
    const cellSize = 1 / 32;
    const grid = makeGPURasterMetadata({
      width: 2,
      height: 2,
      cellSize,
      origin: [FILE_ORIGIN[0] - cellSize, FILE_ORIGIN[1] + cellSize]
    });
    const values = view('float32', Float32Array.of(1, 2, 3, 4)).view;
    const [originX, originY] = paging.frame.origin;
    const parameters = view(
      'float32',
      getGPURasterSamplingParameterValues(
        {
          method: 'nearest',
          localOrigin: [originX, originY]
        },
        grid
      )
    ).view;
    const samples = [];
    for (const node of [root, child]) {
      for await (const {cloud} of paging.readNode(node)) {
        const {pointCount} = cloud;
        expect(cloud.frame).toEqual(paging.frame);
        const column = () => view('uint32', new Uint32Array(pointCount)).view;
        const gpsTimeWords = view('uint32', new Uint32Array(pointCount * 2)).view;
        const inputs = cloud.addToGraph(graph, {
          positions: view('float32x3', new Float32Array(pointCount * 3)).view,
          sourceRows: column(),
          classifications: column(),
          intensity: column(),
          returnNumber: column(),
          numberOfReturns: column(),
          gpsTime: graph.createDataView(gpsTimeWords.buffer, {
            format: 'uint32x2',
            length: pointCount
          })
        });
        const horizontal = view('float32', new Float32Array(pointCount * 2));
        const split = new GPUPointCloudCoordinateViews({
          ...cloud.frame,
          id: `split-${node.id}`,
          positions: inputs.positions,
          output: {
            positions: graph.createDataView(horizontal.view.buffer, {
              format: 'float32x2',
              length: pointCount
            }),
            elevations: view('float32', new Float32Array(pointCount)).view,
            sourceRows: view('uint32', new Uint32Array(pointCount)).view,
            validity: view('uint32', new Uint32Array(pointCount)).view,
            elevationValidity: view('uint32', new Uint32Array(pointCount)).view,
            status: {complete: view('uint32', new Uint32Array(1)).view}
          }
        });
        graph.add(split);
        const sampled = view('float32', new Float32Array(pointCount));
        const validity = view('uint32', new Uint32Array(pointCount));
        graph.add(
          new GPURasterSampling({
            id: `sample-${node.id}`,
            grid,
            values,
            positions: split.output.positions,
            parameters,
            output: {values: sampled.view, validity: validity.view}
          })
        );
        samples.push({sampled, validity});
      }
    }
    expect(samples).toHaveLength(2);
    await fixture.run();
    expect(await Promise.all(samples.map(({sampled}) => readFloats(sampled.buffer)))).toEqual([
      [3, 3],
      [2, 2, 2]
    ]);
    expect(await Promise.all(samples.map(({validity}) => readIntegers(validity.buffer)))).toEqual([
      [1, 1],
      [1, 1, 1]
    ]);
  } finally {
    fixture.destroy();
    await source.close();
  }
});
