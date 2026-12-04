// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COPCTileSource, COPCWriter} from '@loaders.gl/tiles-3d/copc/bundled';
import {
  COPCPointCloudPages,
  GPUCOPCPageOctree,
  type COPCPointCloudPage
} from '@luma-contributors/analysis/pointcloud-analysis';
import {GPU_POINT_CLOUD_OCTREE_NODE_STRIDE} from '@luma.gl/graph/gpu-pointcloud';
import {defineOperationRun} from '../../define-run';
import {createPointIndex} from '../../pick';
import {parameters} from './copc-page-octree.parameters';

const POINT_COUNT = 224;
const FILE_ORIGIN = [800_000, 4_500_000, 120] as const;
const MISSING_LEVEL = 0xffffffff;

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumDepth', 'nodePointLimit'],
  caption: 'Colors show the level that owns each return in its independent synthetic page octree.',
  async createInputs({random, world}) {
    const coordinates = new Float64Array(POINT_COUNT * 3);
    for (let row = 0; row < POINT_COUNT; row++) {
      const angle = row * Math.PI * (3 - Math.sqrt(5));
      const radius = Math.sqrt((row + 1) / POINT_COUNT);
      coordinates.set(
        [
          FILE_ORIGIN[0] + 32 * radius * Math.cos(angle),
          FILE_ORIGIN[1] + 25 * radius * Math.sin(angle),
          FILE_ORIGIN[2] + 5 * Math.sin(angle) + 9 * random()
        ],
        row * 3
      );
    }
    const bytes = COPCWriter.encodeSync(
      {
        schema: {fields: [], metadata: {}},
        topology: 'point-list',
        mode: 0,
        attributes: {
          POSITION: {value: coordinates, size: 3},
          classification: {value: new Uint8Array(POINT_COUNT).fill(2), size: 1},
          intensity: {value: Uint16Array.from({length: POINT_COUNT}, (_, row) => row), size: 1},
          returnNumber: {value: new Uint8Array(POINT_COUNT).fill(1), size: 1},
          numberOfReturns: {value: new Uint8Array(POINT_COUNT).fill(1), size: 1},
          gpsTime: {
            value: Float64Array.from({length: POINT_COUNT}, (_, row) => 350_000 + row),
            size: 1
          }
        }
      },
      {
        copc: {
          pointDataRecordFormat: 6,
          scale: [1 / 1024, 1 / 512, 1 / 256],
          offset: [...FILE_ORIGIN],
          nodePointLimit: 64,
          maximumDepth: 1
        }
      }
    );
    const source = new COPCTileSource(new Blob([bytes]), {});
    const pages: COPCPointCloudPage[] = [];
    try {
      const pager = await COPCPointCloudPages.create({
        source,
        batchSize: 48,
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          units: 'meters',
          axisMetersPerUnit: [1, 1, 1]
        }
      });
      const root = await source.getRootTile();
      for (const node of [root, ...(await source.getChildren(root))]) {
        for await (const page of pager.readNode(node)) pages.push(page);
      }
    } finally {
      await source.close();
    }

    const plan = Float32Array.from(
      pages.flatMap(({cloud}) =>
        Array.from({length: cloud.pointCount}, (_, row) => [
          world.width * (0.5 + cloud.data.positions[3 * row] / 80),
          0.5 + cloud.data.positions[3 * row + 1] / 65
        ]).flat()
      )
    );
    const identities = pages.flatMap(({nodeId, cloud}) =>
      Array.from(cloud.data.sourceRows, ordinal => `${nodeId}:${ordinal}`)
    );
    return {pages, plan, identities, pick: createPointIndex(plan)};
  },
  build(builder, {pages, plan}, {maximumDepth, nodePointLimit}) {
    const trees = pages.map((page, index) => {
      const {pointCount} = page.cloud;
      const scalar = (name: string, length = 1) =>
        builder.allocate(`page-${index}-${name}`, 'uint32', length);
      const positions = builder.allocate(`page-${index}-xyz`, 'float32x3', pointCount);
      const views = page.cloud.addToGraph(builder.graph, {
        positions: positions.view,
        sourceRows: scalar('source-rows', pointCount).view,
        classifications: scalar('classifications', pointCount).view,
        intensity: scalar('intensity', pointCount).view,
        returnNumber: scalar('return-number', pointCount).view,
        numberOfReturns: scalar('number-of-returns', pointCount).view,
        gpsTime: builder.allocate(`page-${index}-gps-time`, 'uint32x2', pointCount).view
      });
      const nodes = scalar('nodes', pointCount * GPU_POINT_CLOUD_OCTREE_NODE_STRIDE);
      const pointIndices = scalar('point-indices', pointCount);
      const count = scalar('count');
      const complete = scalar('complete');
      builder.graph.add(
        new GPUCOPCPageOctree({
          page,
          positions: views.positions,
          maximumDepth,
          nodePointLimit,
          output: {
            nodes: nodes.view,
            pointIndices: pointIndices.view,
            status: {
              count: count.view,
              requiredCount: scalar('required-count').view,
              overflow: scalar('overflow').view,
              invalidCount: scalar('invalid-count').view,
              complete: complete.view,
              approximation: scalar('approximation').view
            }
          }
        })
      );
      return {nodes, pointIndices, count, complete};
    });
    return {outputs: {plan: builder.upload('plan', 'float32x2', plan), trees}};
  },
  async afterRun({inputs, outputs, read, upload}) {
    const pageLevels = await Promise.all(
      outputs.trees.map(async ({nodes, pointIndices, count, complete}) => {
        const [records, indices, counts, completed] = (
          await Promise.all([read(nodes), read(pointIndices), read(count), read(complete)])
        ).map(bytes => new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
        const levels = new Uint32Array(indices.length).fill(MISSING_LEVEL);
        if (completed[0] === 1) {
          for (let node = 0; node < counts[0]; node++) {
            const offset = node * GPU_POINT_CLOUD_OCTREE_NODE_STRIDE;
            const first = records[offset + 5];
            const end = first + records[offset + 6];
            for (let point = first; point < end; point++) {
              levels[indices[point]] = records[offset + 1];
            }
          }
        }
        return levels;
      })
    );
    const levels = Uint32Array.from(pageLevels.flatMap(page => Array.from(page)));
    return {
      levels,
      positions: upload('owned-positions', 'float32x2', inputs.plan),
      colors: upload('owner-levels', 'uint32', levels)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a return',
    resolveAfterRun: true,
    resolve(pointer, {inputs, extra}) {
      const row = inputs.pick.nearest(pointer.x, pointer.y);
      if (row === -1) return {};
      const level = extra?.levels[row] ?? MISSING_LEVEL;
      const at = [inputs.plan[2 * row], inputs.plan[2 * row + 1]] as const;
      const owner = level === MISSING_LEVEL ? 'No owner' : `Level ${level}`;
      return {
        glyphs: [{shape: 'ring', at, radius: 0.034}],
        readout: `${owner} · ${inputs.identities[row]}`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'dots', context: true, positions: outputs.plan, radius: 2},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: extra.positions,
            values: extra.colors,
            ramp: 'categorical' as const,
            radius: 4
          }
        ]
      : [])
  ]
});
