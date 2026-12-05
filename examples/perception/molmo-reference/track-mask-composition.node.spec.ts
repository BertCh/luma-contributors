// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  packGPUFrameStamp
} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../modules/analysis/src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPointTrackPixelCentres} from '../../../modules/analysis/src/pointcloud-analysis/object-tracks-3d/index';
import {
  getPerceptionHOTAFramesFromStampedObjectTracks,
  GPUPerceptionMaskLabelStack,
  type PerceptionHOTAStampedTracks
} from '../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {createNullWebGPUDevice} from '../../../modules/analysis/src/testing/index';
import {
  addTrackMaskEvaluation,
  getMolmoReferencePinhole,
  prepareMolmoReferenceMasks,
  prepareTrackMaskSlots,
  scoreMolmoReferenceVideoTracks,
  selectMolmoReferenceCamera,
  selectMolmoReferenceQuestion,
  type MolmoReferenceAnswer,
  type MolmoReferenceEntry,
  type MolmoReferenceQuestion
} from './src/index';

const MEDIA = 'main';
const IMAGE_ENTRY: MolmoReferenceEntry = {
  media: MEDIA,
  kind: 'image',
  width: 3,
  height: 2,
  sha256: '0'.repeat(64),
  answer: 'answers/000001.json',
  mediaLoadSeconds: 0,
  mediaOrder: [MEDIA, 'peer'],
  questions: []
};

function question(
  capability: string,
  expectedType: MolmoReferenceQuestion['expectedType'],
  elementStart: number,
  overrides: Partial<MolmoReferenceQuestion> = {}
): MolmoReferenceQuestion {
  return {
    capability,
    expectedType,
    elementStart,
    elementCount: 1,
    status: 'grounded',
    media: [MEDIA],
    promptTemplate: 'Synthetic question',
    point: null,
    seconds: 0,
    tokenLimitReached: false,
    ...overrides
  };
}

function makeTracks(
  frames: readonly (readonly [bigint, bigint])[],
  ids: readonly number[],
  validity: number[]
): PerceptionHOTAStampedTracks {
  const timeline = Uint32Array.from(
    frames.flatMap(([frameIndex, timestampMicroseconds]) =>
      Array.from(packGPUFrameStamp({frameIndex, timestampMicroseconds}))
    )
  );
  return {
    timeline,
    frameStamps: Uint32Array.from(ids.flatMap(() => [...timeline])),
    objectId: Uint32Array.from(ids.flatMap(objectId => frames.map(() => objectId))),
    validity,
    complete: 1
  };
}

it('uses exact signed frame stamps, preserves original slots, and keeps one-sided frames', () => {
  const high = 0x20000000000000n;
  const reference = makeTracks(
    [
      [high, -2n],
      [high + 2n, 0n]
    ],
    [9, 2],
    [0, 1, 1, 0]
  );
  const prediction = makeTracks(
    [
      [high + 1n, -1n],
      [high + 2n, 0n]
    ],
    [32, 0],
    [0, 1, 1, 1]
  );
  const calls: number[][] = [];
  const frames = getPerceptionHOTAFramesFromStampedObjectTracks(
    reference,
    prediction,
    (...indices) => {
      calls.push(indices);
      return indices[3] === 0 ? 0.25 : 0.75;
    }
  );
  expect(
    frames.map(frame => [frame.referenceIds, frame.predictionIds, Array.from(frame.similarities)])
  ).toEqual([
    [[2], [], []],
    [[], [0], []],
    [[9], [32, 0], [0.25, 0.75]]
  ]);
  expect(calls).toEqual([
    [1, 1, 0, 0],
    [1, 1, 0, 1]
  ]);
  const wrongTime = makeTracks(
    [
      [high + 1n, -1n],
      [high + 2n, 1n]
    ],
    [],
    []
  );
  expect(() =>
    getPerceptionHOTAFramesFromStampedObjectTracks(reference, wrongTime, () => 1)
  ).toThrow('timestamps must agree for a shared frame index');
  expect(() =>
    getPerceptionHOTAFramesFromStampedObjectTracks(
      reference,
      {...prediction, frameStamps: prediction.frameStamps.reverse()},
      () => 1
    )
  ).toThrow('prediction.frameStamps must match its timeline');
  expect(() =>
    getPerceptionHOTAFramesFromStampedObjectTracks(reference, {...prediction, complete: 0}, () => 1)
  ).toThrow('prediction.complete must be 1');
});

it('aligns wire tracks by sampled time, preserves empty annotated frames, and ignores unsampled GPU frames', () => {
  const entry: MolmoReferenceEntry = {
    ...IMAGE_ENTRY,
    kind: 'video',
    mediaOrder: [MEDIA],
    timestamps: [0, 1, 2],
    questions: [question('video_tracks', 'video_tracks', 0)]
  };
  const answer: MolmoReferenceAnswer = {
    type: 'text',
    text: '',
    mediaOrder: [MEDIA],
    multi_modal: [
      {
        type: 'video_tracks',
        coordinates: [
          {object_id: 0, mm_ix: 0, x: 0.5, y: 1.5, time: 0},
          {object_id: 0, mm_ix: 0, x: 2.5, y: 0.5, time: 2}
        ]
      }
    ]
  };
  const prediction = makeTracks(
    [
      [17n, -10n],
      [18n, 499990n],
      [22n, 999990n],
      [24n, 1999990n]
    ],
    [42],
    [1, 1, 1, 1]
  );
  const calls: unknown[] = [];
  const result = scoreMolmoReferenceVideoTracks(
    entry,
    answer,
    0,
    prediction,
    (point, frame, slot) => {
      calls.push([point, frame, slot]);
      return 1;
    },
    -10n
  );
  expect(calls).toEqual([
    [{objectId: 0, pixel: [0, 1]}, 0, 0],
    [{objectId: 0, pixel: [2, 0]}, 3, 0]
  ]);
  expect(result.hota).toBeCloseTo(2 / 3, 12);
  expect(result.perThreshold[0]).toMatchObject({
    truePositiveCount: 2,
    falsePositiveCount: 1,
    falseNegativeCount: 0
  });
  expect(() => scoreMolmoReferenceVideoTracks(entry, answer, 0, prediction, () => 1)).toThrow(
    'no exact timestamps overlap'
  );
  expect(() =>
    scoreMolmoReferenceVideoTracks(
      {
        ...entry,
        questions: [question('video_tracks', 'video_tracks', 0, {tokenLimitReached: true})]
      },
      answer,
      0,
      prediction,
      () => 1,
      -10n
    )
  ).toThrow('a complete video_tracks question');
});

it('counts a dropped annotated frame as a false negative on a known media clock', () => {
  const entry: MolmoReferenceEntry = {
    ...IMAGE_ENTRY,
    kind: 'video',
    mediaOrder: [MEDIA],
    timestamps: [0, 1],
    questions: [question('video_tracks', 'video_tracks', 0)]
  };
  const answer: MolmoReferenceAnswer = {
    type: 'text',
    text: '',
    mediaOrder: [MEDIA],
    multi_modal: [
      {
        type: 'video_tracks',
        coordinates: [
          {object_id: 9, mm_ix: 0, x: 0.5, y: 0.5, time: 0},
          {object_id: 9, mm_ix: 0, x: 0.5, y: 0.5, time: 1}
        ]
      }
    ]
  };
  const prediction = makeTracks([[123n, 0n]], [42], [1]);
  const result = scoreMolmoReferenceVideoTracks(entry, answer, 0, prediction, () => 1);
  expect(result.hota).toBe(1 / 2);
  expect(result.perThreshold[0]).toMatchObject({
    truePositiveCount: 1,
    falsePositiveCount: 0,
    falseNegativeCount: 1,
    detectionAccuracy: 1 / 2,
    associationAccuracy: 1 / 2
  });
  const noOverlap = makeTracks([[124n, 2_000_000n]], [42], [1]);
  expect(() => scoreMolmoReferenceVideoTracks(entry, answer, 0, noOverlap, () => 1)).toThrow(
    'no exact timestamps overlap'
  );
  const knownClock = scoreMolmoReferenceVideoTracks(entry, answer, 0, noOverlap, () => 1, 0n);
  expect(knownClock.perThreshold[0]).toMatchObject({
    truePositiveCount: 0,
    falsePositiveCount: 0,
    falseNegativeCount: 2
  });
  const emptyPrediction = scoreMolmoReferenceVideoTracks(
    entry,
    answer,
    0,
    makeTracks([], [], []),
    () => 1,
    0n
  );
  expect(emptyPrediction.perThreshold[0]).toEqual(knownClock.perThreshold[0]);
});

it('uses file-wide media order, selected camera provenance and per-question error and truncation evidence', () => {
  const entry: MolmoReferenceEntry = {
    ...IMAGE_ENTRY,
    questions: [
      question('cross_view', 'points', 0, {media: ['main', 'peer']}),
      question('boxes_3d', 'bounding_boxes_3d', 1),
      question('camera_intrinsics', 'camera_intrinsics', 2, {
        status: 'noExpectedGrounding',
        elementCount: 0
      }),
      question('normals', 'points_normal', 2, {
        status: 'error',
        elementCount: 0,
        error: 'fixture failure'
      }),
      question('pointing', 'points', 2, {tokenLimitReached: true})
    ],
    cameraEvaluation: {status: 'grounded', sourceQuestion: 1, elementIndices: [1]}
  };
  const answer: MolmoReferenceAnswer = {
    type: 'text',
    text: '',
    mediaOrder: entry.mediaOrder,
    multi_modal: [
      {type: 'points', coordinates: [{mm_ix: 1, x: 2, y: 1}]},
      {type: 'camera_intrinsics', coordinates: [{mm_ix: 0, hfov: 90, vfov: 90}]},
      {type: 'points', coordinates: [{mm_ix: 0, x: 1, y: 1}]}
    ]
  };
  expect(selectMolmoReferenceQuestion(entry, answer, 0, 'peer')).toMatchObject({
    mediaIndex: 1,
    complete: true
  });
  expect(selectMolmoReferenceQuestion(entry, answer, 0, 'main').complete).toBe(false);
  expect(selectMolmoReferenceQuestion(entry, answer, 2)).toMatchObject({
    question: {status: 'noExpectedGrounding'},
    complete: false
  });
  expect(selectMolmoReferenceQuestion(entry, answer, 3)).toMatchObject({
    question: {status: 'error'},
    elements: [],
    complete: false
  });
  expect(selectMolmoReferenceQuestion(entry, answer, 4)).toMatchObject({
    question: {status: 'grounded'},
    complete: false
  });
  const camera = selectMolmoReferenceCamera(entry, answer);
  expect(camera).toMatchObject({sourceQuestion: 1, status: 'grounded', complete: true});
  expect(selectMolmoReferenceCamera(entry, answer, 'peer')).toMatchObject({
    status: 'unavailable',
    predictions: []
  });
  const pinhole = getMolmoReferencePinhole(camera.predictions[0], entry.width, entry.height);
  expect(pinhole.fx).toBeCloseTo(1.5, 12);
  expect(pinhole.fy).toBeCloseTo(1, 12);
  expect([pinhole.cx, pinhole.cy]).toEqual([1, 0.5]);
});

it('returns only the selected camera rows and keeps normal flags and mask media IDs aligned', () => {
  const source = {mm_ix: 0, x: 1, y: 0};
  const target = {mm_ix: 1, x: 2, y: 1};
  const sourceNormal = {...source, nx: 1, ny: 0, nz: 0};
  const targetNormal = {...target, nx: 0, ny: 1, nz: 0};
  const sourceMask = {size: [1, 1] as const, counts: '01'};
  const targetMask = {size: [1, 1] as const, counts: '1'};
  const media = ['main', 'peer'];
  const entry = {
    ...IMAGE_ENTRY,
    questions: [
      question('cross_view', 'points', 0, {media}),
      question('normals', 'points_normal', 1, {media}),
      question('segmentation', 'segmentation', 2, {media})
    ]
  };
  const answer: MolmoReferenceAnswer = {
    type: 'text',
    text: '',
    mediaOrder: media,
    multi_modal: [
      {type: 'points', coordinates: [source, target]},
      {type: 'points_normal', coordinates: [sourceNormal, targetNormal], flags: [11, 22]},
      {type: 'segmentation', masks: [sourceMask, targetMask], mm_ids: [0, 1]}
    ]
  };
  expect(selectMolmoReferenceQuestion(entry, answer, 0, 'main').elements).toEqual([
    {type: 'points', coordinates: [source]}
  ]);
  expect(selectMolmoReferenceQuestion(entry, answer, 0, 'peer').elements).toEqual([
    {type: 'points', coordinates: [target]}
  ]);
  expect(selectMolmoReferenceQuestion(entry, answer, 1, 'peer').elements).toEqual([
    {type: 'points_normal', coordinates: [targetNormal], flags: [22]}
  ]);
  expect(selectMolmoReferenceQuestion(entry, answer, 2, 'peer').elements).toEqual([
    {type: 'segmentation', masks: [targetMask], mm_ids: [1]}
  ]);
});

it('reorders independent COCO planes by stable ID and keeps overlapping reference pixels', () => {
  const entry = {
    ...IMAGE_ENTRY,
    mediaOrder: [MEDIA],
    questions: [question('segmentation', 'segmentation', 0)]
  };
  const answer: MolmoReferenceAnswer = {
    type: 'text',
    text: '',
    mediaOrder: [MEDIA],
    multi_modal: [
      {
        type: 'segmentation',
        masks: [
          {size: [2, 3], counts: '024'},
          {size: [2, 3], counts: '11101'}
        ]
      }
    ]
  };
  const stack = prepareMolmoReferenceMasks(entry, answer, 0, [42, 0], [0, 42]);
  expect(Array.from(stack)).toEqual([0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0]);
  expect(() => prepareMolmoReferenceMasks(entry, answer, 0, [42, 42], [0, 42])).toThrow(
    'maskObjectIds must be unique'
  );
  expect(() => prepareMolmoReferenceMasks(entry, answer, 0, [42, 0], [42, 0])).toThrow(
    'orderedObjectIds must increase strictly'
  );
});

it('distinguishes known absence from unknown annotation when an object leaves the frame', () => {
  const entry = {
    ...IMAGE_ENTRY,
    width: 2,
    height: 1,
    mediaOrder: [MEDIA],
    questions: [question('segmentation', 'segmentation', 0)]
  };
  const left = {size: [1, 2] as const, counts: '011'};
  const right = {size: [1, 2] as const, counts: '11'};
  const frame = (masks: (typeof left)[]): MolmoReferenceAnswer => ({
    type: 'text',
    text: '',
    mediaOrder: [MEDIA],
    multi_modal: [{type: 'segmentation', masks}]
  });
  const present = prepareMolmoReferenceMasks(
    entry,
    frame([left, right]),
    0,
    [0, 42],
    [0, 42],
    'exhaustive'
  );
  expect(Array.from(present.masks)).toEqual([1, 0, 0, 1]);
  const absent = prepareMolmoReferenceMasks(entry, frame([right]), 0, [42], [0, 42], 'exhaustive');
  const unknown = prepareMolmoReferenceMasks(entry, frame([right]), 0, [42], [0, 42], 'partial');
  expect(Array.from(absent.masks)).toEqual([0, 0, 0, 1]);
  expect(absent.masks).toEqual(unknown.masks);
  expect(Array.from(absent.mask)).toEqual([1, 1, 1, 1]);
  expect(Array.from(unknown.mask)).toEqual([0, 0, 1, 1]);
  expect(() =>
    prepareMolmoReferenceMasks(entry, frame([right]), 0, [99], [0, 42], 'partial')
  ).toThrow('maskObjectIds must be a subset');
});

it('refuses an expanded mask destination that would overwrite the reference before scoring', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32' | 'float32x3'>(
    id: string,
    format: Format,
    length = 1
  ) => createTransientView(graph, id, format, length);
  const reference = view('reference', 'uint32');
  const add = vi.spyOn(graph, 'add');
  expect(() =>
    addTrackMaskEvaluation(graph, {
      tracks: {
        grid: {width: 1, height: 1},
        frameCount: 1,
        objectIds: view('ids', 'uint32'),
        frameStamps: view('stamps', 'uint32', 4),
        geometry: {kind: 'point-map', pointMap: view('point-map', 'float32x3')},
        output: {
          objectId: view('out-ids', 'uint32'),
          frameStamps: view('out-stamps', 'uint32', 4),
          xyz: view('xyz', 'float32x3'),
          velocity: view('velocity', 'float32x3'),
          validity: view('valid', 'uint32'),
          velocityValidity: view('velocity-valid', 'uint32'),
          gap: view('gap', 'uint32'),
          occlusion: view('occlusion', 'uint32'),
          pointCount: view('count', 'uint32'),
          status: {complete: view('tracks-complete', 'uint32')}
        }
      },
      labels: {
        frames: [
          [
            {
              slot: 0,
              maskLogits: view('logit', 'float32'),
              complete: view('logit-complete', 'uint32')
            }
          ]
        ],
        output: {
          labels: view('labels', 'uint32'),
          status: {complete: view('masks-complete', 'uint32')}
        }
      },
      maskEvaluation: {reference, prediction: reference, iou: view('iou', 'float32')}
    })
  ).toThrow(
    /track-mask-evaluation .*maskEvaluation.prediction conflicts with maskEvaluation.reference/
  );
  expect(add).not.toHaveBeenCalled();
});

it('preflights the format boundaries and snapshots the fixed slot plan', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32'>(id: string, format: Format, length: number) =>
    createTransientView(graph, id, format, length);
  const positions = view('positions', 'float32', 4);
  const converted = view('converted', 'float32', 4);
  const maskLogits = view('mask', 'float32', 3);
  const complete = view('mask-ready', 'uint32', 1);
  expect(
    new GPUPointTrackPixelCentres({positions, output: converted}).getCommandNodes(graph)
  ).toHaveLength(1);
  expect(
    () => new GPUPointTrackPixelCentres({positions: view('odd', 'float32', 3), output: converted})
  ).toThrow('gpu-point-track-pixel-centres positions.length / 2');
  expect(() => new GPUPointTrackPixelCentres({positions, output: positions})).toThrow(
    'gpu-point-track-pixel-centres outputs must not share buffers with inputs'
  );

  const stable = prepareTrackMaskSlots(
    [42, 0],
    [
      [
        {objectId: 42, maskLogits, complete},
        {objectId: 0, maskLogits, complete}
      ]
    ]
  );
  expect(Array.from(stable.objectIds)).toEqual([0, 42]);
  expect(stable.frames[0].map(mask => mask.slot)).toEqual([1, 0]);
  expect(() => prepareTrackMaskSlots([GPU_BACKGROUND_LABEL], [])).toThrow(
    'track-mask-evaluation objectIds[]'
  );
  expect(() => prepareTrackMaskSlots([0], [[{objectId: 42, maskLogits, complete}]])).toThrow(
    'each frame mask objectId must appear in objectIds'
  );
  const output = {
    labels: view('labels', 'uint32', 3),
    status: {complete: view('clip-ready', 'uint32', 1)}
  };
  const props = {cellCount: 3, objectCount: 2, frames: stable.frames, output};
  expect(
    () =>
      new GPUPerceptionMaskLabelStack({
        ...props,
        frames: [[stable.frames[0][0], stable.frames[0][0]]]
      })
  ).toThrow('gpu-perception-mask-label-stack frames[0][1].slot must be unique');
  expect(() => new GPUPerceptionMaskLabelStack({...props, cellCount: 2})).toThrow(
    'gpu-perception-mask-label-stack output.labels'
  );
  expect(
    () => new GPUPerceptionMaskLabelStack({...props, inputComplete: output.status.complete})
  ).toThrow('gpu-perception-mask-label-stack outputs must not share buffers with inputs');
  const contributor = new GPUPerceptionMaskLabelStack(props);
  stable.frames[0].length = 0;
  expect(contributor.estimatedCommandNodeCount).toBe(4);
  recordWGSLKernelNodes(graph);
  expect(contributor.getCommandNodes(graph)).toHaveLength(4);
  expect(
    getWGSLKernelNodeRecord(graph, 'gpu-perception-mask-label-stack-frame-0-slot-0')?.source
  ).toContain('logit >= bitcast<f32>(0x00800000u)');
});
