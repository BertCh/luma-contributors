// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {fp64} from '@luma.gl/shaders';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSkylineCameraPoseProps} from './gpu-skyline-camera-pose';
import {
  getSkylineRankBody,
  getSkylineScoreDeclarations,
  SKYLINE_MERGE_BODY,
  SKYLINE_MERGE_DECLARATIONS,
  SKYLINE_PARTIAL_WIDTH,
  SKYLINE_PUBLISH_BODY,
  SKYLINE_PUBLISH_DECLARATIONS,
  SKYLINE_RANK_DECLARATIONS,
  SKYLINE_SCORE_BODY,
  SKYLINE_WORKGROUP_SIZE
} from './skyline-camera-pose-kernels';
import {
  MAXIMUM_SKYLINE_FLOAT32_AZIMUTH_COUNT,
  SKYLINE_CAMERA_POSE_ID
} from './skyline-camera-pose-parameters';

export function createSkylineCameraPoseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSkylineCameraPoseProps,
  cellCount: number,
  tileCounts: readonly number[]
): GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const operation = SKYLINE_CAMERA_POSE_ID;
  const yawKeys = createTransientView(graph, `${id}-yaw-keys`, 'uint32', grid.yawCount);
  const rankKeys = createTransientView(graph, `${id}-rank-keys`, 'uint32', cellCount);
  const rankValues = createTransientView(graph, `${id}-rank-values`, 'uint32', cellCount);
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', cellCount);
  const sortedValues = createTransientView(graph, `${id}-sorted-values`, 'uint32', cellCount);
  const partials = tileCounts.map((tileCount, level) =>
    createTransientView(
      graph,
      `${id}-tile-partials-${level}`,
      'float32',
      cellCount * tileCount * SKYLINE_PARTIAL_WIDTH
    )
  );
  const bind = getWGSLKernelBinding;
  const preciseAzimuth = props.azimuthCount > MAXIMUM_SKYLINE_FLOAT32_AZIMUTH_COUNT;
  const nodes = [
    createFillNode(graph, {
      id: `${id}-initialize-yaw`,
      operation,
      view: yawKeys,
      type: 'u32',
      value: '0xffffffffu'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-score-columns`,
      operation,
      invocationCount: cellCount * tileCounts[0] * SKYLINE_WORKGROUP_SIZE,
      workgroupSize: SKYLINE_WORKGROUP_SIZE,
      guardIndex: false,
      constants: {
        COLUMN_COUNT: props.skylineRows.length,
        TILE_COUNT: tileCounts[0],
        YAW_COUNT: grid.yawCount,
        PITCH_COUNT: grid.pitchCount,
        ROLL_COUNT: grid.rollCount,
        FIELD_OF_VIEW_COUNT: grid.fieldOfViewCount,
        AZIMUTH_COUNT: props.azimuthCount,
        BIN_COUNT: props.horizonAngles.length
      },
      bindings: [
        bind('settings', props.parameters),
        bind('skyline', props.skylineRows),
        bind('horizon', props.horizonAngles),
        bind('partialOutput', partials[0], 'read_write')
      ],
      modules: preciseAzimuth ? [fp64] : [],
      declarations: getSkylineScoreDeclarations(preciseAzimuth),
      body: SKYLINE_SCORE_BODY
    })
  ];
  for (let level = 1; level < tileCounts.length; level++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-merge-tiles-${level}`,
        operation,
        invocationCount: cellCount * tileCounts[level] * SKYLINE_WORKGROUP_SIZE,
        workgroupSize: SKYLINE_WORKGROUP_SIZE,
        guardIndex: false,
        constants: {INPUT_TILE_COUNT: tileCounts[level - 1], OUTPUT_TILE_COUNT: tileCounts[level]},
        bindings: [
          bind('partialInput', partials[level - 1]),
          bind('partialOutput', partials[level], 'read_write')
        ],
        declarations: SKYLINE_MERGE_DECLARATIONS,
        body: SKYLINE_MERGE_BODY
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-rank-grid`,
      operation,
      invocationCount: cellCount,
      constants: {YAW_COUNT: grid.yawCount},
      bindings: [
        bind('partialInput', partials[partials.length - 1]),
        bind('settings', props.parameters),
        bind('yawKeys', yawKeys, 'atomic'),
        bind('rankKeys', rankKeys, 'read_write'),
        bind('rankValues', rankValues, 'read_write'),
        ...(output.scores ? [bind('scores', output.scores, 'read_write')] : [])
      ],
      declarations: SKYLINE_RANK_DECLARATIONS,
      body: getSkylineRankBody(Boolean(output.scores))
    })
  );
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort-grid`,
      keys: rankKeys,
      values: rankValues,
      outputKeys: sortedKeys,
      outputValues: sortedValues
    }).getCommandNodes(graph)
  );
  const {candidates} = output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-shortlist`,
      operation,
      invocationCount: props.maximumCandidates,
      constants: {CAPACITY: candidates.ids.length},
      bindings: [
        bind('sortedKeys', sortedKeys),
        bind('sortedValues', sortedValues),
        bind('candidates', candidates.ids, 'read_write'),
        bind('count', candidates.status.count, 'read_write'),
        bind('requiredCount', candidates.status.requiredCount, 'read_write'),
        bind('overflow', candidates.status.overflow, 'read_write')
      ],
      declarations: SKYLINE_PUBLISH_DECLARATIONS,
      body: SKYLINE_PUBLISH_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-yaw`,
      operation,
      invocationCount: grid.yawCount,
      bindings: [bind('keys', yawKeys), bind('costs', output.yawCosts, 'read_write')],
      body: `
        let key = keys[keysOffset + index];
        costs[costsOffset + index] = bitcast<f32>(select(key, 0x7fc00000u, key == 0xffffffffu));`
    })
  );
  if (output.yawBestIds) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-initialize-yaw-ids`,
        operation,
        view: output.yawBestIds,
        type: 'u32',
        value: '0xffffffffu'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-yaw-ids`,
        operation,
        invocationCount: cellCount,
        constants: {YAW_COUNT: grid.yawCount},
        bindings: [
          bind('rankKeys', rankKeys),
          bind('yawKeys', yawKeys),
          bind('yawBestIds', output.yawBestIds, 'atomic')
        ],
        declarations: SKYLINE_RANK_DECLARATIONS,
        body: `
          let yaw = index % YAW_COUNT;
          let key = rankKeys[rankKeysOffset + index];
          if (key != 0xffffffffu && key == yawKeys[yawKeysOffset + yaw]) {
            atomicMin(&yawBestIds[yawBestIdsOffset + yaw], index);
          }`
      })
    );
  }
  return nodes;
}
