// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {decodeCocoMaskRuns} from '../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';
import {loadMolmoReferenceAnswer, type MolmoReferenceEntry} from './src/index';
import {
  SYNTHETIC_ANSWER,
  SYNTHETIC_HEIGHT,
  SYNTHETIC_MASK,
  SYNTHETIC_WIDTH
} from './src/synthetic-fixture';

function answerFile(value: unknown): File {
  return new File([JSON.stringify(value)], 'answer.json', {type: 'application/json'});
}

describe('Molmo reference browser replay', () => {
  it('loads the exact synthetic box and reconstructs its column-major mask', async () => {
    const decoded = await loadMolmoReferenceAnswer(answerFile(SYNTHETIC_ANSWER));
    const mask = decoded.multi_modal.find(element => element.type === 'segmentation')?.masks[0];
    if (!mask) throw new Error('fixture must contain a mask');
    const columnMajor = decodeCocoMaskRuns(mask).flatMap((length, index) =>
      Array<number>(length).fill(index % 2)
    );
    const rowMajor = Array.from({length: SYNTHETIC_HEIGHT}, (_, row) =>
      Array.from(
        {length: SYNTHETIC_WIDTH},
        (_, column) => columnMajor[column * SYNTHETIC_HEIGHT + row]
      )
    );
    expect(rowMajor).toEqual(SYNTHETIC_MASK);
    expect(
      decoded.multi_modal.find(element => element.type === 'points_3d')?.coordinates[0].depth
    ).toBe(2);
    expect(
      decoded.multi_modal.find(element => element.type === 'points_normal')?.coordinates[0].nz
    ).toBe(-1);
    expect(
      decoded.multi_modal.find(element => element.type === 'bounding_boxes_3d')?.coordinates[0]
        .center
    ).toEqual([0, 0, 2.5]);
  });

  it('preserves decoder sentinels and track identity across an unsampled interval', async () => {
    const pixel = {mm_ix: 0, x: 2, y: 1.5, x_norm: 0.5, y_norm: 0.5};
    const answer = {
      type: 'text',
      text: 'Fixed decoder-shaped edge cases',
      multi_modal: [
        {type: 'points_3d', coordinates: [{...pixel, depth: -1}]},
        {
          type: 'points_normal',
          coordinates: [{...pixel, nx: null, ny: null, nz: null}],
          flags: [1]
        },
        {
          type: 'video_tracks',
          coordinates: [
            {...pixel, time: 0, object_id: 4},
            {...pixel, x: 3, x_norm: 0.75, time: 1.5, object_id: 4}
          ]
        }
      ]
    };
    await expect(loadMolmoReferenceAnswer(answerFile(answer))).resolves.toEqual(answer);
    const invalid = {
      ...answer,
      multi_modal: [{type: 'video_tracks', coordinates: [{...pixel, time: 0}]}]
    };
    await expect(loadMolmoReferenceAnswer(answerFile(invalid))).rejects.toThrow(
      'valid video_tracks fields'
    );
  });

  it('uses the clip manifest to reject valid-looking observations outside the sampled frames', async () => {
    const clip = 'cube.mp4';
    const entry: MolmoReferenceEntry = {
      media: clip,
      kind: 'video',
      width: 4,
      height: 3,
      sha256: '0'.repeat(64),
      answer: 'answers/000001.json',
      mediaLoadSeconds: 0,
      mediaOrder: [clip],
      timestamps: [0, 0.5],
      questions: [
        {
          capability: 'video_tracks',
          expectedType: 'video_tracks',
          promptTemplate: 'Track the cube.',
          media: [clip],
          point: null,
          status: 'grounded',
          elementStart: 0,
          elementCount: 1,
          seconds: 0
        }
      ]
    };
    const observation = {mm_ix: 0, x: 1, y: 1, object_id: 4, time: 0};
    const file = (time: number) =>
      answerFile({
        type: 'text',
        text: 'Track the cube.',
        mediaOrder: [clip],
        multi_modal: [
          {
            type: 'video_tracks',
            coordinates: [observation, {...observation, x: 2, time}]
          }
        ]
      });
    await expect(loadMolmoReferenceAnswer(file(0.5), entry)).resolves.toMatchObject({
      multi_modal: [{coordinates: [observation, {...observation, x: 2, time: 0.5}]}]
    });
    for (const time of [12, 0.25]) {
      await expect(loadMolmoReferenceAnswer(file(time), entry)).rejects.toThrow(
        'video times must match sampled timestamps'
      );
    }
  });
});
