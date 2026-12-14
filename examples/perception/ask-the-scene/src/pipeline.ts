// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {CompiledGPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter,
  GPUComputationRecorder
} from '@luma-contributors/analysis/computation-record';
import type {
  GPUComputationCapture,
  GPUCommandGraphDescription
} from '@luma-contributors/analysis/computation-record';
import {
  GPU_BACKGROUND_LABEL,
  pixelEdgeToCentre
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {createWGSLKernelNode} from '../../../../modules/analysis/src/analysis-core/index';
import type {GPUQueryStatusViews} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPU_OBJECT_BOX_FLAGS} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  addObjectScene,
  BOX_LAYOUT,
  isObservedSceneBox,
  readSceneBoxes,
  type SceneClasses
} from './object-scene';
import {addPresentationBuffers, PREVIEW_AREA, PREVIEW_NAMES} from './presentation-buffers';
import {createSceneQuery, originalCamera, type TextSelection} from './query';
import {
  addRoomFrame,
  ROOM_CLASSES,
  getRoomIntrinsics,
  ROOM_OBJECTS,
  ROOM_SIZE,
  type GeometryFrame,
  type ImageSize
} from './room';
import {SceneBuffers, submitGraph} from './scene-buffers';

export type SceneInput = {
  kind: 'synthetic' | 'photo';
  size: ImageSize;
  originalSize?: ImageSize;
  sourceSha256?: string;
  frame: GeometryFrame;
  classIds: GraphDataView<'uint32'>;
  liveObjectCount?: number;
  classes: SceneClasses;
  nameObject: (objectId: number, className?: string) => string;
  complete?: GraphDataView<'uint32'>;
  objectStatus?: GPUQueryStatusViews;
  approximation?: GraphDataView<'uint32'>;
  fieldOfView?: GraphDataView<'float32x2'>;
  textSelection?: TextSelection;
  retained?: readonly GraphDataView[];
  detections?: {boxes: GraphDataView<'float32x4'>; embeddingsComplete?: GraphDataView<'uint32'>};
  revision?: string;
  sourceGraphs?: readonly GPUCommandGraphDescription[];
};

export async function runScene(
  device: Device,
  addInput: (buffers: SceneBuffers) => SceneInput | Promise<SceneInput>
) {
  const buffers = new SceneBuffers(device);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const recorder = new GPUComputationRecorder();
    recorder.recordKernels(buffers.graph);
    const input = await addInput(buffers);
    const originalSize = input.originalSize ?? input.size;
    const classIds = buffers.prefix(input.classIds, input.liveObjectCount ?? input.classIds.length);
    const geometry = addObjectScene(buffers, input.frame, input.size, classIds, input.complete);
    const presentation = addPresentationBuffers(buffers, input.frame, input.size);
    const objectStatus = input.objectStatus ?? {
      complete: buffers.view('object-membership-complete', 'uint32', 1, Uint32Array.of(1))
    };
    const identities = buffers.view(
      'scene-query-identities',
      'uint32x2',
      geometry.objectCount,
      input.kind === 'synthetic'
        ? undefined
        : Uint32Array.from({length: 2 * geometry.objectCount}, (_, word) => Math.floor(word / 2))
    );
    if (input.kind === 'synthetic' && geometry.objectCount > 0) {
      buffers.graph.add(
        createWGSLKernelNode(buffers.graph, {
          id: 'room-observed-object-identities',
          operation: 'ask-the-scene-room',
          invocationCount: geometry.objectCount,
          bindings: [
            {name: 'boxes', view: geometry.boxes, type: 'u32', access: 'read'},
            {name: 'identities', view: identities, type: 'u32', access: 'read_write'}
          ],
          body: /* wgsl */ `
  let flags = boxes[boxesOffset + index * ${BOX_LAYOUT.strideWords}u + ${BOX_LAYOUT.flags}u];
  let occupied = (flags & ${GPU_OBJECT_BOX_FLAGS.occupied}u) != 0u;
  identities[identitiesOffset + index * 2u] = select(${GPU_BACKGROUND_LABEL}u, index, occupied);
  identities[identitiesOffset + index * 2u + 1u] = index;`
        })
      );
    }
    compiled = await buffers.graph.compileAsync();
    const described = describeGPUCommandGraph(compiled, {recorder});
    const record = createGPUComputationRecord({
      id: 'ask-the-scene',
      adapter: getGPUComputationAdapter(device, input.kind),
      domains: ['raster-analysis', 'pointcloud-analysis'],
      graphs: [...(input.sourceGraphs ?? []), described],
      datasetVersion: input.revision,
      implementationRevision: 'ask-the-scene-camera-contract-v3',
      parameters: {
        source: input.kind,
        width: input.size.width,
        height: input.size.height,
        originalWidth: originalSize.width,
        originalHeight: originalSize.height,
        liveObjectCount: geometry.objectCount
      }
    });
    await submitGraph(device, compiled);
    const rawBoxes = await buffers.read(geometry.boxes);
    const rawPreview = await buffers.read(presentation.preview);
    const rawStatus = await buffers.read(geometry.relations.status.complete);
    const nearestRows = new Uint32Array(await buffers.read(geometry.relations.nearestRows));
    const rawFieldOfView = input.fieldOfView && (await buffers.read(input.fieldOfView));
    const detectorBoxes =
      input.detections && new Float32Array(await buffers.read(input.detections.boxes));
    const embeddings =
      input.detections?.embeddingsComplete &&
      new Uint32Array(await buffers.read(input.detections.embeddingsComplete));
    const boxWords = new Uint32Array(rawBoxes);
    const preview = new Uint32Array(rawPreview);
    const boxes = readSceneBoxes(boxWords);
    const snapshots: GPUComputationCapture[] = PREVIEW_NAMES.map((name, index) => ({
      id: `preview-${index}`,
      name,
      graph: described.graph.id,
      elementType: 'u32' as const,
      values: preview.subarray(index * PREVIEW_AREA, (index + 1) * PREVIEW_AREA),
      provenance: 'gpu-readback' as const,
      meaning: 'Nearest-sampled thumbnail, packed RGBA8'
    }));
    if (detectorBoxes?.length)
      snapshots.push({
        id: 'rf-detr-boxes',
        name: 'RF-DETR detections',
        graph: input.sourceGraphs?.[0]?.graph.id ?? described.graph.id,
        elementType: 'f32',
        components: 4,
        values: detectorBoxes,
        provenance: 'gpu-readback',
        meaning: 'Live detector boxes in photo pixels'
      });
    if (embeddings?.length)
      snapshots.push({
        id: 'tinyclip-ready-regions',
        name: 'TinyCLIP regions',
        graph: described.graph.id,
        elementType: 'u32',
        values: embeddings,
        provenance: 'gpu-readback',
        meaning: 'One when the region embedding is usable'
      });
    const captures = createGPUComputationCaptures({
      runId: record.runId,
      executionId: record.executionId,
      snapshots: [
        ...snapshots,
        ...(geometry.objectCount > 0
          ? [
              {
                id: 'relation-nearest-rows',
                name: 'Nearest box rows',
                graph: described.graph.id,
                elementType: 'u32' as const,
                components: geometry.objectCount,
                values: nearestRows,
                provenance: 'gpu-readback' as const,
                meaning: 'Rows sorted by GPU-computed box clearance'
              }
            ]
          : []),
        {
          id: 'box-records',
          name: 'Fitted boxes',
          graph: described.graph.id,
          elementType: 'u32',
          values: boxWords,
          provenance: 'gpu-readback',
          meaning: 'Camera-frame object box records'
        },
        {
          id: 'relations-complete',
          name: 'Relation completeness',
          graph: described.graph.id,
          elementType: 'u32',
          values: new Uint32Array(rawStatus),
          provenance: 'gpu-readback'
        }
      ]
    });
    let camera: ReturnType<typeof originalCamera> | undefined;
    if (input.kind === 'synthetic') {
      camera = originalCamera(input.size, originalSize, getRoomIntrinsics(input.size));
    } else if (rawFieldOfView) {
      const [horizontal, vertical] = new Float32Array(rawFieldOfView);
      if (horizontal > 0 && horizontal < 180 && vertical > 0 && vertical < 180) {
        camera = originalCamera(input.size, originalSize, [
          input.size.width / (2 * Math.tan((horizontal * Math.PI) / 360)),
          input.size.height / (2 * Math.tan((vertical * Math.PI) / 360)),
          pixelEdgeToCentre(input.size.width / 2),
          pixelEdgeToCentre(input.size.height / 2)
        ]);
      }
    }
    const {retain, ...query} = createSceneQuery({
      owner: buffers,
      scene: geometry,
      identities,
      // Mirror the identity writer using the box records already read for the scene.
      observedObjectRows: Object.freeze(
        Array.from(
          {length: geometry.objectCount},
          (_, row) => input.kind === 'photo' || isObservedSceneBox(boxWords, row)
        )
      ),
      classes: input.classes,
      mediaSize: originalSize,
      sourceSha256: input.sourceSha256,
      camera,
      textSelection: input.textSelection,
      objectStatus,
      approximation: input.approximation,
      sceneRecord: record
    });
    // Submissions and all declared readbacks have finished. Imported outputs remain live for Deck
    // and for the query graphs, so the much larger scene graph can release its scratch now.
    compiled.destroy();
    compiled = undefined;
    buffers.releaseExcept([
      geometry.boxes,
      geometry.relations.flags,
      geometry.relations.distance,
      ...Object.values(geometry.relations.status),
      ...retain,
      ...(geometry.inputComplete ? [geometry.inputComplete] : []),
      presentation.positions,
      presentation.colors,
      ...(input.retained ?? [])
    ]);

    return {
      input: {
        kind: input.kind,
        size: input.size,
        originalSize,
        classes: input.classes,
        nameObject: input.nameObject,
        hasTextSearch: Boolean(input.textSelection)
      },
      record,
      captures,
      boxes,
      query,
      relationComplete: new Uint32Array(rawStatus)[0] === 1,
      pointCloud: {
        count: presentation.pixelCount,
        positions: buffers.buffer(presentation.positions),
        colors: buffers.buffer(presentation.colors)
      },
      destroy: () => buffers.destroy()
    };
  } catch (error) {
    compiled?.destroy();
    buffers.destroy();
    throw error;
  }
}

export type SceneRun = Awaited<ReturnType<typeof runScene>>;

export function addSyntheticInput(buffers: SceneBuffers, size = ROOM_SIZE): SceneInput {
  return {
    kind: 'synthetic',
    size,
    revision: 'procedural-room-v1',
    frame: addRoomFrame(buffers, size),
    classIds: buffers.view(
      'room-class-ids',
      'uint32',
      ROOM_OBJECTS.length,
      Uint32Array.from(ROOM_OBJECTS, object => object.classId)
    ),
    classes: ROOM_CLASSES,
    nameObject: (objectId, className) =>
      ROOM_OBJECTS[objectId]?.name ?? className ?? `Object ${objectId + 1}`
  };
}
