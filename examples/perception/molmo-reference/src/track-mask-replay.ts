// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  packGPUFrameStamp,
  packGPUPinholeRecord,
  projectPinhole
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import type {GPUObjectTracks3DProps} from '../../../../modules/analysis/src/pointcloud-analysis/object-tracks-3d/index';
import type {GPUPerceptionMaskLabelStackProps} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {addTrackMaskEvaluation, prepareTrackMaskSlots} from './gpu-track-mask-evaluation';
import {
  prepareMolmoReferenceMasks,
  scoreMolmoReferenceVideoTracks,
  type MolmoReferenceMaskAnnotation
} from './reference-evaluation';
import {
  digestReferenceBytes,
  loadMolmoReferenceAnswer,
  type MolmoReferenceAnswer,
  type MolmoReferenceEntry
} from './reference-loader';

const FRAME_COUNT = 2;
const OBJECT_COUNT = 2;
const WIDTH = 3;
const CELL_COUNT = WIDTH * FRAME_COUNT;
const TRAJECTORY_LENGTH = FRAME_COUNT * OBJECT_COUNT;
const MEDIA = 'synthetic-clip';
const FIRST_OBJECT_ID = 7;
const SECOND_OBJECT_ID = 42;
const timestamps = [0, 2];
const intrinsics = packGPUPinholeRecord({fx: 2, fy: 2, cx: 0, cy: 0});
const timeline = Uint32Array.from([
  ...packGPUFrameStamp({frameIndex: 0xffffffffn, timestampMicroseconds: 0}),
  ...packGPUFrameStamp({frameIndex: 0x100000001n, timestampMicroseconds: 2_000_000})
]);

const entry: MolmoReferenceEntry = {
  media: MEDIA,
  kind: 'video',
  width: WIDTH,
  height: 1,
  sha256: '0'.repeat(64),
  answer: 'answers/000001.json',
  mediaLoadSeconds: 0,
  mediaOrder: [MEDIA],
  timestamps,
  questions: [
    {
      capability: 'video_tracks',
      expectedType: 'video_tracks',
      promptTemplate: 'Track both objects.',
      media: [MEDIA],
      point: null,
      status: 'grounded',
      elementStart: 0,
      elementCount: 1,
      seconds: 0
    }
  ]
};
const answer: MolmoReferenceAnswer = {
  type: 'text',
  text: 'Hand-authored reference for two objects on a 3 × 1 grid.',
  mediaOrder: [MEDIA],
  multi_modal: [
    {
      type: 'video_tracks',
      coordinates: [
        {object_id: 9, mm_ix: 0, time: 0, x: 1.5, y: 0.5},
        {object_id: 5, mm_ix: 0, time: 0, x: 0.25, y: 0.5},
        {object_id: 5, mm_ix: 0, time: 2, x: 2.5, y: 0.5},
        {object_id: 9, mm_ix: 0, time: 2, x: 1.5, y: 0.5}
      ]
    }
  ]
};

async function loadReplayTrackReference() {
  const bytes = new TextEncoder().encode(JSON.stringify(answer));
  const replayEntry = {...entry, answerSha256: await digestReferenceBytes(bytes)};
  return {
    entry: replayEntry,
    answer: await loadMolmoReferenceAnswer(new Blob([bytes]), replayEntry)
  };
}

function prepareReplayReferenceMasks(
  objectIds: Uint32Array,
  annotation?: MolmoReferenceMaskAnnotation | 'unknown-track'
) {
  const firstFrame =
    annotation === 'unknown-track'
      ? {ids: [SECOND_OBJECT_ID], counts: ['21']}
      : {ids: [SECOND_OBJECT_ID, FIRST_OBJECT_ID], counts: ['21', '012']};
  const secondFrame = annotation
    ? {ids: [SECOND_OBJECT_ID], counts: ['012']}
    : {ids: [FIRST_OBJECT_ID, SECOND_OBJECT_ID], counts: ['111', '012']};
  const frames = [firstFrame, secondFrame];
  const stack = new Uint32Array(OBJECT_COUNT * CELL_COUNT);
  const annotationMask = new Uint32Array(stack.length);
  for (const [frame, {ids, counts}] of frames.entries()) {
    const image: MolmoReferenceEntry = {
      ...entry,
      kind: 'image',
      timestamps: undefined,
      questions: [
        {
          ...entry.questions[0],
          capability: 'segmentation',
          expectedType: 'segmentation',
          promptTemplate: 'Segment both objects.'
        }
      ]
    };
    const planes = prepareMolmoReferenceMasks(
      image,
      {
        ...answer,
        multi_modal: [
          {type: 'segmentation', masks: counts.map(counts => ({size: [1, WIDTH], counts}))}
        ]
      },
      0,
      ids,
      objectIds,
      annotation === 'exhaustive' ? 'exhaustive' : 'partial'
    );
    for (let slot = 0; slot < OBJECT_COUNT; slot++) {
      const offset = slot * CELL_COUNT + frame * WIDTH;
      stack.set(planes.masks.subarray(slot * WIDTH, (slot + 1) * WIDTH), offset);
      annotationMask.set(planes.mask.subarray(slot * WIDTH, (slot + 1) * WIDTH), offset);
    }
  }
  return {stack, annotationMask};
}

/** Deterministic WebGPU replay using hand-authored producer views in place of camera/model inference. */
export function createTrackMaskReplay(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function upload<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array,
    length = data.length
  ) {
    const buffer = device.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  }
  const words = (id: string, ...values: number[]) => upload(id, 'uint32', Uint32Array.from(values));
  const floats = (id: string, ...values: number[]) =>
    upload(id, 'float32', Float32Array.from(values));
  function outputWords(id: string, length = TRAJECTORY_LENGTH) {
    return upload(id, 'uint32', new Uint32Array(length));
  }
  function outputTriples(id: string) {
    return upload(id, 'float32x3', new Float32Array(3 * TRAJECTORY_LENGTH), TRAJECTORY_LENGTH);
  }
  function destroy(): void {
    try {
      compiled?.destroy();
    } finally {
      compiled = undefined;
      for (const buffer of buffers.splice(0)) buffer.destroy();
    }
  }

  try {
    const maskReady = words('mask-ready', 1);
    const maskInventoryReady = words('mask-inventory-ready', 1);
    const lastMaskReady = words('last-mask-ready', 1);
    const trackerReady = words('tracker-ready', 1);
    const geometryReady = words('geometry-ready', 1);
    const edgePositions = floats('edge-positions', 2.75, 0.5, 1.5, 0.5, 0.25, 0.5, 2.5, 0.5);
    const queryValidity = words('query-validity', 1, 1, 1, 1);
    const stable = prepareTrackMaskSlots(
      [SECOND_OBJECT_ID, FIRST_OBJECT_ID],
      [
        [
          {
            objectId: FIRST_OBJECT_ID,
            maskLogits: floats('first-seven', 3, 2, 2 ** -149).view,
            complete: maskReady.view
          },
          {
            objectId: SECOND_OBJECT_ID,
            maskLogits: floats('first-forty-two', 1, 2, Infinity).view,
            complete: maskReady.view
          }
        ],
        [
          {
            objectId: SECOND_OBJECT_ID,
            maskLogits: floats('second-forty-two', 4, 1, 5).view,
            complete: lastMaskReady.view
          },
          {
            objectId: FIRST_OBJECT_ID,
            maskLogits: floats('second-seven', 0, 1, 4).view,
            complete: maskReady.view
          }
        ]
      ]
    );
    const labels = outputWords('labels', CELL_COUNT);
    const labelComplete = outputWords('label-complete', 1);
    const trackComplete = outputWords('track-complete', 1);
    const frameStamps = outputWords('track-stamps', timeline.length * OBJECT_COUNT);
    const objectId = outputWords('track-id');
    const validity = outputWords('track-validity');
    const pointCount = outputWords('track-count');
    const xyz = outputTriples('track-xyz');
    const velocity = outputTriples('velocity');
    const iou = floats('mask-iou', 0, 0);
    const originalReference = prepareReplayReferenceMasks(stable.objectIds);
    const reference = upload('reference-masks', 'uint32', originalReference.stack);
    const annotationMask = upload('annotation-mask', 'uint32', originalReference.annotationMask);
    // This is a valid direct tracker configuration. The wrapper generates a new slot raster.
    const legacyTracks: GPUObjectTracks3DProps = {
      labelEncoding: 'object-id',
      labels: outputWords('old-id-labels', CELL_COUNT).view,
      inputComplete: geometryReady.view,
      grid: {width: WIDTH, height: 1},
      frameCount: FRAME_COUNT,
      objectIds: upload('stable-ids', 'uint32', stable.objectIds).view,
      frameStamps: upload('frame-stamps', 'uint32', timeline).view,
      geometry: {
        kind: 'depth',
        depth: floats('depth', 2, 2, 2, 2, 2, 2).view,
        intrinsics: upload(
          'intrinsics',
          'float32x4',
          Float32Array.from([...intrinsics, ...intrinsics]),
          FRAME_COUNT
        ).view
      },
      output: {
        frameStamps: frameStamps.view,
        objectId: objectId.view,
        xyz: xyz.view,
        velocity: velocity.view,
        velocityValidity: outputWords('velocity-valid').view,
        validity: validity.view,
        gap: outputWords('gap').view,
        occlusion: outputWords('occlusion-output').view,
        pointCount: pointCount.view,
        status: {complete: trackComplete.view}
      }
    };
    const legacyLabels: GPUPerceptionMaskLabelStackProps = {
      cellCount: WIDTH,
      objectCount: OBJECT_COUNT,
      frames: stable.frames,
      inputComplete: maskInventoryReady.view,
      output: {labels: labels.view, status: {complete: labelComplete.view}}
    };
    addTrackMaskEvaluation(graph, {
      tracks: legacyTracks,
      labels: legacyLabels,
      pointTracks: {
        objectIds: words('query-object-ids', FIRST_OBJECT_ID, SECOND_OBJECT_ID).view,
        positions: upload('centre-positions', 'float32', new Float32Array(8)).view,
        source: {
          positions: edgePositions.view,
          occlusion: floats('query-occlusion', -1, 1, -1, -1).view,
          validity: queryValidity.view,
          status: {complete: trackerReady.view}
        }
      },
      maskEvaluation: {
        reference: reference.view,
        mask: annotationMask.view,
        prediction: outputWords('prediction-masks', CELL_COUNT * OBJECT_COUNT).view,
        iou: iou.view
      }
    });
    const pipeline = graph.compile();
    compiled = pipeline;
    const readWords = async (buffer: Buffer) => {
      const bytes = await buffer.readAsync();
      return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    const readFloats = async (buffer: Buffer) => {
      const bytes = await buffer.readAsync();
      return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    };
    let verifiedTracks: ReturnType<typeof loadReplayTrackReference> | undefined;
    return {
      async run({
        maskComplete = true,
        maskInventoryComplete = true,
        pointTracksComplete = true,
        geometryComplete = true,
        invalidateFirstQuery = false,
        displacePrediction = false,
        diagnostics = false,
        annotation
      }: {
        maskComplete?: boolean;
        maskInventoryComplete?: boolean;
        pointTracksComplete?: boolean;
        geometryComplete?: boolean;
        invalidateFirstQuery?: boolean;
        displacePrediction?: boolean;
        diagnostics?: boolean;
        annotation?: MolmoReferenceMaskAnnotation | 'unknown-track';
      } = {}) {
        const nextReference = annotation
          ? prepareReplayReferenceMasks(stable.objectIds, annotation)
          : originalReference;
        reference.buffer.write(nextReference.stack);
        annotationMask.buffer.write(nextReference.annotationMask);
        maskInventoryReady.buffer.write(Uint32Array.of(Number(maskInventoryComplete)));
        lastMaskReady.buffer.write(Uint32Array.of(Number(maskComplete)));
        trackerReady.buffer.write(Uint32Array.of(Number(pointTracksComplete)));
        geometryReady.buffer.write(Uint32Array.of(Number(geometryComplete)));
        queryValidity.buffer.write(Uint32Array.of(Number(!invalidateFirstQuery), 1, 1, 1));
        edgePositions.buffer.write(
          Float32Array.of(2.75, 0.5, 1.5, 0.5, displacePrediction ? 1 : 0.25, 0.5, 2.5, 0.5)
        );
        const encoder = device.createCommandEncoder({id: 'track-mask-replay'});
        pipeline.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        // Queue all copies for this submission before allowing another replay to start.
        const diagnosticsReadback = diagnostics
          ? Promise.all([
              readWords(labels.buffer),
              readWords(pointCount.buffer),
              readFloats(velocity.buffer)
            ]).then(([labels, pointCount, velocity]) => ({labels, pointCount, velocity}))
          : undefined;
        const [
          maskIoU,
          [masksCertified],
          [tracksCertified],
          trackIds,
          observed,
          stamps,
          positions,
          evidence
        ] = await Promise.all([
          readFloats(iou.buffer),
          readWords(labelComplete.buffer),
          readWords(trackComplete.buffer),
          readWords(objectId.buffer),
          readWords(validity.buffer),
          readWords(frameStamps.buffer),
          readFloats(xyz.buffer),
          diagnosticsReadback
        ]);
        if (tracksCertified === 1 && !verifiedTracks) verifiedTracks = loadReplayTrackReference();
        const trackReference = tracksCertified === 1 ? await verifiedTracks : undefined;
        const hota = trackReference
          ? scoreMolmoReferenceVideoTracks(
              trackReference.entry,
              trackReference.answer,
              0,
              {
                objectId: trackIds,
                validity: observed,
                frameStamps: stamps,
                timeline,
                complete: tracksCertified
              },
              (reference, frame, slot) => {
                const row = (slot * FRAME_COUNT + frame) * 3;
                const pixel = projectPinhole(
                  [positions[row], positions[row + 1], positions[row + 2]],
                  intrinsics
                );
                return Number(
                  Math.hypot(pixel[0] - reference.pixel[0], pixel[1] - reference.pixel[1]) <= 0.125
                );
              }
            )
          : undefined;
        return {maskIoU, masksCertified, tracksCertified, trackIds, positions, hota, evidence};
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}
