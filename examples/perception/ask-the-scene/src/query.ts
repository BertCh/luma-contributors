// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUComputationRecorder,
  createGPUComputationRecord,
  describeGPUCommandGraph,
  hashGPUComputationText,
  type GPUCommandGraphDescription,
  type GPUComputationRecord
} from '@luma-contributors/analysis/computation-record';
import {
  createGPUQueryScene,
  readSpatialPerceptionToolCall,
  type GPUQueryScene,
  type GPUQueryStatusViews,
  type SpatialPerceptionAnswer,
  type SpatialPerceptionToolCall
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {CompiledGPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  pixelCentreToEdge,
  pixelEdgeToCentre
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {validateRequirement} from '../../../../modules/analysis/src/analysis-core/kernels/analysis-validation-error';
import type {ObjectScene, SceneClasses} from './object-scene';
import type {ImageSize} from './room';
import {SceneBuffers} from './scene-buffers';

type QueryCamera = NonNullable<NonNullable<GPUQueryScene['objects']>['camera']>;
type TextPointing = ReturnType<NonNullable<GPUQueryScene['textPointing']>>;
export type TextSelection = (
  buffers: SceneBuffers,
  text: string
) => Omit<TextPointing, 'media'> & {
  /** Size of the original-media grid used by these points, when supplied by the producer. */
  sourceSize?: ImageSize;
  sourceSha256?: string;
};
export type QueryExecution = {
  record: GPUComputationRecord;
  call: SpatialPerceptionToolCall;
  answer: SpatialPerceptionAnswer;
};

/** Resize integer-center intrinsics for the native query scene. */
export function originalCamera(
  analysisSize: ImageSize,
  originalSize: ImageSize,
  intrinsics: QueryCamera['intrinsics']
): QueryCamera {
  const scaleX = originalSize.width / analysisSize.width;
  const scaleY = originalSize.height / analysisSize.height;
  const {fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  const packed = packGPUPinholeRecord({
    fx: intrinsics[fx] * scaleX,
    fy: intrinsics[fy] * scaleY,
    cx: pixelEdgeToCentre(pixelCentreToEdge(intrinsics[cx]) * scaleX),
    cy: pixelEdgeToCentre(pixelCentreToEdge(intrinsics[cy]) * scaleY)
  });
  return {
    media: {kind: 'image', mediaIndex: 0, ...originalSize},
    intrinsics: [packed[fx], packed[fy], packed[cx], packed[cy]]
  };
}

export function createSceneQuery({
  owner,
  scene,
  identities,
  observedObjectRows,
  classes,
  mediaSize,
  sourceSha256,
  camera,
  textSelection,
  objectStatus,
  approximation,
  sceneRecord
}: {
  owner: SceneBuffers;
  scene: ObjectScene;
  identities: GraphDataView<'uint32x2'>;
  observedObjectRows: readonly boolean[];
  classes: SceneClasses;
  mediaSize: ImageSize;
  sourceSha256?: string;
  camera?: QueryCamera;
  textSelection?: TextSelection;
  objectStatus?: GPUQueryStatusViews;
  approximation?: GraphDataView<'uint32'>;
  sceneRecord: GPUComputationRecord;
}) {
  const classNames = new Map(Object.entries(classes).map(([id, name]) => [Number(id), name]));
  const retain = [
    identities,
    ...Object.values(objectStatus ?? {}).filter(view => view !== undefined),
    ...(approximation ? [approximation] : [])
  ];

  async function execute(request: SpatialPerceptionToolCall): Promise<QueryExecution> {
    const call = structuredClone(request);
    let described: GPUCommandGraphDescription | undefined;
    const queryResources: {buffers?: SceneBuffers} = {};
    const dispatcher = createGPUQueryScene({
      id: 'ask-the-scene-query',
      device: owner.device,
      bindScene(graph) {
        const queryBuffers = new SceneBuffers(
          owner.device,
          'ask-the-scene-query',
          graph,
          observedObjectRows
        );
        queryResources.buffers = queryBuffers;
        const recorder = new GPUComputationRecorder();
        recorder.recordKernels(graph);
        const compile = graph.compile.bind(graph);
        const compileAsync = graph.compileAsync.bind(graph);
        const capture = (compiled: CompiledGPUCommandGraph) => {
          try {
            described = describeGPUCommandGraph(compiled, {
              recorder,
              graphId: 'ask-the-scene-query-compiled'
            });
            return compiled;
          } catch (error) {
            compiled.destroy();
            throw error;
          }
        };
        graph.compile = options => capture(compile(options));
        graph.compileAsync = async options => capture(await compileAsync(options));

        const borrowed = new Map<GraphDataView, GraphDataView>();
        function borrow<Format extends 'uint32' | 'uint32x2' | 'float32'>(
          name: string,
          view: GraphDataView<Format>
        ): GraphDataView<Format> {
          const prior = borrowed.get(view);
          if (prior) return prior as GraphDataView<Format>;
          const next = queryBuffers.borrow(owner, name, view);
          borrowed.set(view, next);
          return next;
        }
        const readStatus = (prefix: string, status?: GPUQueryStatusViews): GPUQueryStatusViews =>
          Object.fromEntries(
            Object.entries(status ?? {}).flatMap(([name, view]) =>
              view ? [[name, borrow(`${prefix}-${name}`, view)]] : []
            )
          );
        const membershipStatus = readStatus('object-status', objectStatus);
        const approximate = approximation && borrow('photo-approximation', approximation);
        const geometryQuery = call.name === 'relate' || call.name === 'measure';
        return {
          objects: {
            boxes: borrow('scene-boxes', scene.boxes),
            identities: borrow('object-identities', identities),
            status: {
              ...membershipStatus,
              approximation: call.name === 'count' ? undefined : approximate
            },
            classNames,
            camera,
            metricFrame: 'camera'
          },
          ...(geometryQuery && {
            relations: {
              flags: borrow('pair-flags', scene.relations.flags),
              distance: borrow('pair-distance', scene.relations.distance),
              status:
                call.name === 'relate'
                  ? readStatus('relations', scene.relations.status)
                  : undefined,
              pairStatus: {
                complete: scene.inputComplete && borrow('geometry-complete', scene.inputComplete)
              }
            }
          }),
          ...(textSelection && {
            textPointing: (prompt: string) => {
              const {
                sourceSize,
                sourceSha256: pointingSha256,
                ...pointing
              } = textSelection(queryBuffers, prompt);
              validateRequirement(
                'ask-the-scene-query',
                sourceSize === undefined ||
                  (sourceSize.width === mediaSize.width && sourceSize.height === mediaSize.height),
                'textSelection.sourceSize must match the original media grid'
              );
              validateRequirement(
                'ask-the-scene-query',
                sourceSha256 === undefined ||
                  pointingSha256 === undefined ||
                  pointingSha256 === sourceSha256,
                'textSelection.sourceSha256 must match the original photo digest'
              );
              return {...pointing, media: {kind: 'image' as const, mediaIndex: 0, ...mediaSize}};
            }
          })
        };
      }
    });
    let answer: SpatialPerceptionAnswer;
    let groundingInputRevision: string | undefined;
    try {
      answer = await dispatcher.dispatch(call);
      const groundingRevisions = queryResources.buffers?.groundingInputRevisions;
      if (groundingRevisions?.size) {
        groundingInputRevision = hashGPUComputationText(
          JSON.stringify([...groundingRevisions].sort())
        );
      }
    } finally {
      queryResources.buffers?.destroy();
    }
    if (!described) throw new Error('The query did not submit a computation graph.');

    const record = createGPUComputationRecord({
      id: 'ask-the-scene-query',
      adapter: sceneRecord.adapter,
      domains: ['gpu-spatial-analysis'],
      graphs: [described],
      datasetVersion: sceneRecord.datasetVersion ?? sceneRecord.runId,
      implementationRevision: 'ask-the-scene-camera-contract-v4',
      parameters: {
        sceneRunId: sceneRecord.runId,
        tool: call.name,
        arguments: JSON.stringify(call.arguments),
        ...(groundingInputRevision && {groundingInputRevision})
      }
    });
    return {record, call, answer};
  }

  return {
    retain,
    dispatch: async (request: unknown) =>
      (await execute(readSpatialPerceptionToolCall(request))).answer,
    dispatchRecorded: (request: unknown) => execute(readSpatialPerceptionToolCall(request))
  };
}
