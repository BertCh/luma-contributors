// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  createGPUQueryScene,
  readSpatialPerceptionToolCall,
  type SpatialPerceptionAnswer,
  type SpatialPerceptionToolCall
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {GPUObjectRelations} from '../../../../modules/analysis/src/pointcloud-analysis/object-relations/index';
import {addWalkaroundKernel, getBindings, IMAGE_WGSL} from './kernels';
import {OBJECT_COUNT, OBJECT_RECORD_WGSL} from './object-records';
import type {WalkaroundPipeline} from './pipeline';
import type {WalkaroundColumns, WalkaroundGraph} from './resources';
import {OBJECTS, WALKAROUND_ID} from './scene';

export const QUERY_ANSWER_LAYOUT = {
  centerDepth: 6,
  scale: 7,
  relationComplete: 8,
  relationInvalidCount: 9,
  relationUnresolvedCount: 10,
  length: 11
} as const;

export function addWalkaroundCenterDepthAnswer(
  graph: WalkaroundGraph,
  columns: WalkaroundColumns,
  live: boolean
): void {
  const provenance = live ? (['age', 'depthComplete'] as const) : [];
  addWalkaroundKernel(
    graph,
    'answer-center-depth',
    1,
    getBindings(columns, ['depth', 'validity', ...provenance], ['answer']),
    /* wgsl */ `
  let center = (IMAGE_HEIGHT / 2u) * IMAGE_WIDTH + IMAGE_WIDTH / 2u;
  let metric = validity[center] == 1u ${live ? '&& age[center] == 0u && depthComplete[0] == 1u' : ''};
  answer[${QUERY_ANSWER_LAYOUT.centerDepth}u] = select(-1.0, depth[center], metric);
`,
    IMAGE_WGSL
  );
}

function addWalkaroundRelations<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  boxes: GraphDataView<'uint32'>
) {
  const objectCount = boxes.length / GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
  const pairCount = objectCount ** 2;
  const output = {
    flags: createTransientView(graph, 'walkaround-pair-flags', 'uint32', pairCount),
    distance: createTransientView(graph, 'walkaround-pair-distance', 'float32', pairCount),
    nearestRows: createTransientView(graph, 'walkaround-nearest-rows', 'uint32', pairCount),
    visibility: createTransientView(graph, 'walkaround-visibility', 'uint32', objectCount),
    status: {
      complete: createTransientView(graph, 'walkaround-relation-complete', 'uint32', 1),
      invalidCount: createTransientView(graph, 'walkaround-relation-invalid-count', 'uint32', 1),
      unresolvedCount: createTransientView(
        graph,
        'walkaround-relation-unresolved-count',
        'uint32',
        1
      )
    }
  };
  graph.add(new GPUObjectRelations({boxes, output}));
  return output;
}

export function addWalkaroundQuerySummary(
  graph: WalkaroundGraph,
  columns: WalkaroundColumns,
  live: boolean
): void {
  const boxes = graph.view(columns.objectRecords);
  const {distance, status} = addWalkaroundRelations(graph, boxes);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'inspect-scene',
      operation: WALKAROUND_ID,
      invocationCount: 1,
      declarations: OBJECT_RECORD_WGSL,
      bindings: [
        {name: 'objectRecords', view: boxes, type: 'u32', access: 'read'},
        {name: 'scale', view: graph.view(columns.scale), type: 'f32', access: 'read'},
        {name: 'pairDistances', view: distance, type: 'f32', access: 'read'},
        {name: 'relationComplete', view: status.complete, type: 'u32', access: 'read'},
        {name: 'relationInvalid', view: status.invalidCount, type: 'u32', access: 'read'},
        {name: 'relationUnresolved', view: status.unresolvedCount, type: 'u32', access: 'read'},
        {name: 'answer', view: graph.view(columns.answer), type: 'f32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  for (var object = 0u; object < ${OBJECT_COUNT}u; object++) {
    let recordWord = objectRecordsOffset + object * RECORD_STRIDE;
    answer[answerOffset + object] = select(0.0, 1.0,
      objectRecords[recordWord + RECORD_STATUS] <= ${GPU_OBJECT_BOX_STATUS.partial}u);
  }
  let gaps = vec3f(pairDistances[pairDistancesOffset + 1u], pairDistances[pairDistancesOffset + 2u],
    pairDistances[pairDistancesOffset + 5u]);
  for (var pair = 0u; pair < 3u; pair++) {
    answer[answerOffset + 3u + pair] = select(-1.0, gaps[pair], gaps[pair] >= 0.0);
  }
  answer[answerOffset + ${QUERY_ANSWER_LAYOUT.scale}u] = scale[scaleOffset];
  answer[answerOffset + ${QUERY_ANSWER_LAYOUT.relationComplete}u] = f32(relationComplete[relationCompleteOffset]);
  answer[answerOffset + ${QUERY_ANSWER_LAYOUT.relationInvalidCount}u] = f32(relationInvalid[relationInvalidOffset]);
  answer[answerOffset + ${QUERY_ANSWER_LAYOUT.relationUnresolvedCount}u] =
    f32(relationUnresolved[relationUnresolvedOffset]);
`
    })
  );
  addWalkaroundCenterDepthAnswer(graph, columns, live);
}

type WalkaroundQuerySource = Pick<WalkaroundPipeline, 'device' | 'hasQuerySnapshot' | 'columns'>;
type WalkaroundQueryCall = Extract<
  SpatialPerceptionToolCall,
  {name: 'describeScene' | 'count' | 'measure'}
>;

/** Query resident box membership and metric clearance. Camera-relative relations require a viewpoint. */
export function createWalkaroundQuery(pipeline: WalkaroundQuerySource) {
  const dispatcher = createGPUQueryScene({
    id: 'walkaround-query',
    device: pipeline.device,
    bindScene(graph) {
      const available = pipeline.hasQuerySnapshot;
      const boxes = available
        ? importWalkaroundBoxes(graph, pipeline.columns.objectRecords)
        : createTransientView(graph, 'walkaround-empty-boxes', 'uint32', 0);
      const count = boxes.length / GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
      const identities = createTransientView(
        graph,
        'walkaround-query-identities',
        'uint32x2',
        count
      );
      const approximation = available
        ? createTransientView(graph, 'walkaround-query-approximation', 'uint32', 1)
        : undefined;
      if (approximation) {
        graph.add(
          createWGSLKernelNode(graph, {
            id: 'walkaround-query-observed-boxes',
            operation: WALKAROUND_ID,
            invocationCount: count,
            declarations: OBJECT_RECORD_WGSL,
            bindings: [
              {name: 'records', view: boxes, type: 'u32', access: 'read'},
              {name: 'identities', view: identities, type: 'u32', access: 'read_write'},
              {name: 'approximation', view: approximation, type: 'u32', access: 'read_write'}
            ],
            body: /* wgsl */ `
  let recordWord = recordsOffset + index * RECORD_STRIDE;
  let identityWord = identitiesOffset + index * 2u;
  let usable = records[recordWord + RECORD_STATUS] <= ${GPU_OBJECT_BOX_STATUS.partial}u;
  identities[identityWord] = select(${GPU_BACKGROUND_LABEL}u,
    records[recordWord + ${GPU_OBJECT_BOX_RECORD_LAYOUT.objectId}u], usable);
  identities[identityWord + 1u] = ${GPU_BACKGROUND_LABEL}u;
  if (index == 0u) { approximation[approximationOffset] = 1u; }
`
          })
        );
      }
      return {
        objects: {
          boxes,
          identities,
          classNames: new Map<number, string>(),
          metricFrame: 'walkaround map metres, -Y up',
          status: approximation ? {approximation} : addUnavailableSnapshotStatus(graph)
        },
        // Retain walkaround's whole-scene relation certificate on clearance answers.
        relations: addWalkaroundRelations(graph, boxes)
      };
    }
  });

  function dispatch<Call extends WalkaroundQueryCall>(
    request: Call
  ): Promise<Extract<SpatialPerceptionAnswer, {name: Call['name']}>>;
  function dispatch(request: unknown): Promise<SpatialPerceptionAnswer>;
  async function dispatch(request: unknown): Promise<SpatialPerceptionAnswer> {
    return dispatcher.dispatch(readWalkaroundQueryCall(request));
  }

  return {
    dispatch,
    async dispatchGrounding(request: unknown, options?: {readonly includeMasks?: boolean}) {
      return dispatcher.dispatchGrounding(readWalkaroundQueryCall(request), options);
    }
  };
}

function readWalkaroundQueryCall(request: unknown) {
  const call = readSpatialPerceptionToolCall(request);
  if (
    call.name === 'describeScene' ||
    call.name === 'count' ||
    (call.name === 'measure' &&
      call.arguments.a.kind === 'object' &&
      call.arguments.b.kind === 'object')
  ) {
    return call;
  }
  throw new Error('walkaround-query supports describeScene, count and object-to-object measure');
}

function addUnavailableSnapshotStatus(graph: GPUCommandGraph) {
  const complete = createTransientView(graph, 'walkaround-query-complete', 'uint32', 1);
  const inputIncomplete = createTransientView(
    graph,
    'walkaround-query-input-incomplete',
    'uint32',
    1
  );
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'walkaround-query-unavailable',
      operation: WALKAROUND_ID,
      invocationCount: 1,
      bindings: [
        {name: 'complete', view: complete, type: 'u32', access: 'read_write'},
        {name: 'inputIncomplete', view: inputIncomplete, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  complete[completeOffset] = 0u;
  inputIncomplete[inputIncompleteOffset] = 1u;
`
    })
  );
  return {complete, inputIncomplete};
}

function importWalkaroundBoxes(graph: GPUCommandGraph, boxes: WalkaroundColumns['objectRecords']) {
  const {buffer, format, length} = boxes;
  const handle = graph.importBuffer(
    {
      id: 'walkaround-retained-boxes',
      byteLength: buffer.byteLength,
      usage: buffer.usage
    },
    buffer
  );
  return graph.createDataView(handle, {format, length});
}

export async function askWalkaround(
  pipeline: WalkaroundQuerySource & Pick<WalkaroundPipeline, 'isVideo' | 'query'>,
  tool: string
): Promise<string> {
  if (tool === 'center') {
    const result = await pipeline.query();
    const depth = result[QUERY_ANSWER_LAYOUT.centerDepth];
    return depth >= 0
      ? `Center axial depth is ${depth.toFixed(2)} m.`
      : 'Center depth is unavailable.';
  }

  const dispatcher = createWalkaroundQuery(pipeline);
  if (tool === 'scene') {
    const answer = await dispatcher.dispatch({name: 'describeScene', arguments: {}});
    if (answer.status.inputIncomplete === 1) return 'Scene observations are unavailable.';
    const names = answer.value.objects.map(({objectId}) =>
      pipeline.isVideo
        ? `Obstacle ${objectId + 1}`
        : (OBJECTS[objectId]?.name ?? `Object ${objectId}`)
    );
    return names.join(', ') || 'No usable object boxes observed yet.';
  }
  if (tool === 'gap') {
    const answer = await dispatcher.dispatch({
      name: 'measure',
      arguments: {
        a: {kind: 'object', objectId: 0},
        b: {kind: 'object', objectId: 1}
      }
    });
    if (answer.status.inputIncomplete === 1) return 'Scene observations are unavailable.';
    const distance = answer.value.distanceMeters;
    return distance === null
      ? 'The first two objects need usable observed boxes.'
      : `Observed box separation is ${distance.toFixed(2)} m.${
          answer.status.complete === 0 ? ' Based on partial observations.' : ''
        }`;
  }
  return 'Choose a scene query.';
}
