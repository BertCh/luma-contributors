// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  BytePairTokenizer,
  getFlorence2BaseAddedTokens
} from '../../../../modules/analysis/src/analysis-core/neural-kernels/tokenizer/index';
import {decodeFlorence2Boxes} from '../../../../modules/analysis/src/raster-analysis/florence2/index';
import {loadMolmoReferenceAnswer} from '../../molmo-reference/src/reference-loader';
import type {PointReferenceMasks} from '../src/point-reference-comparison';

export const FLORENCE_SOURCE_SIZE = {width: 12, height: 10};
export const FLORENCE_SOURCE_SHA256 = 'a'.repeat(64);

// The chair's 3-by-3 mask spans x=7..9 and y=5..7. Only (8, 6) has distance two
// to background. The unmasked chair uses the edge-box midpoint (3.004, 3.008).
export const FLORENCE_MASK_POINT = [8, 6] as const;
export const FLORENCE_BOX_POINT = [2.504, 2.508] as const;

export function makeCroppedFlorenceProposals(ended = true) {
  const tokenizer = new BytePairTokenizer({
    model: {type: 'BPE', vocab: {l: 3, a: 4, m: 5, p: 6, c: 7, h: 8, i: 9, r: 10}, merges: []},
    added_tokens: getFlorence2BaseAddedTokens(),
    pre_tokenizer: {type: 'ByteLevel', add_prefix_space: false, use_regex: true}
  });
  const locationTokens = (bins: readonly number[]) => bins.map(bin => 50_269 + bin);
  return decodeFlorence2Boxes(
    tokenizer,
    '<CAPTION_TO_PHRASE_GROUNDING>',
    [
      3,
      4,
      5,
      6,
      ...locationTokens([0, 0, 30, 30]),
      7,
      8,
      4,
      9,
      10,
      ...locationTokens([400, 300, 999, 999, 75, 100, 175, 235]),
      ...(ended ? [2] : [])
    ],
    {
      tensorSize: [20, 20],
      cropTransform: {tensorToSource: [0.4, 0.3, 2, 2]}
    }
  );
}

export function makeFlorenceReferenceMasks(shifted = false): PointReferenceMasks {
  const media = 'cropped-proposal-fixture.png';
  const {width, height} = FLORENCE_SOURCE_SIZE;
  return {
    entry: {
      media,
      kind: 'image',
      width,
      height,
      sha256: FLORENCE_SOURCE_SHA256,
      answer: 'fixture.json',
      mediaLoadSeconds: 0,
      mediaOrder: [media],
      questions: [
        {
          capability: 'segmentation',
          expectedType: 'segmentation',
          promptTemplate: 'Segment chairs.',
          media: [media],
          point: null,
          status: 'grounded',
          elementStart: 0,
          elementCount: 1,
          seconds: 0
        }
      ]
    },
    answer: {
      type: 'text',
      text: '<seg id="1">chairs</seg>',
      mediaOrder: [media],
      multi_modal: [
        {
          type: 'segmentation',
          grounding_id: 1,
          label: 'chairs',
          mm_ids: [0, 0],
          // COCO visits columns first. Chair pixels are (8, 6) or (9, 6), and (3, 3).
          masks: [
            {size: [10, 12], counts: shifted ? [96, 1, 23] : [86, 1, 33]},
            {size: [10, 12], counts: [33, 1, 86]}
          ]
        }
      ]
    },
    questionIndex: 0,
    maskObjectIds: [20, 10],
    orderedObjectIds: [10, 20]
  };
}

/** Verify the same fixture as exact file bytes before passing it to the scoring adapter. */
export async function loadFlorenceReferenceMasks(
  shifted = false,
  secondOnly = false
): Promise<PointReferenceMasks> {
  const fixture = makeFlorenceReferenceMasks(shifted);
  if (secondOnly) {
    const [mask] = fixture.answer.multi_modal;
    if (mask.type !== 'segmentation') throw new Error('Expected fixture masks.');
    fixture.answer = {
      ...fixture.answer,
      multi_modal: [{...mask, masks: mask.masks.slice(1), mm_ids: [0]}]
    };
    fixture.maskObjectIds = [10];
    fixture.orderedObjectIds = [10];
  }
  return verifyPointReferenceFixture(fixture);
}

export function loadEmptyPointReference(): Promise<PointReferenceMasks> {
  const fixture = makeFlorenceReferenceMasks();
  return verifyPointReferenceFixture({
    ...fixture,
    answer: {...fixture.answer, multi_modal: [{type: 'segmentation', masks: [], mm_ids: []}]},
    maskObjectIds: [],
    orderedObjectIds: []
  });
}

async function verifyPointReferenceFixture(
  fixture: PointReferenceMasks
): Promise<PointReferenceMasks> {
  const bytes = new TextEncoder().encode(JSON.stringify(fixture.answer));
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  const answerSha256 = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
  const entry = {...fixture.entry, answerSha256};
  const answer = await loadMolmoReferenceAnswer(new Blob([bytes]), entry);
  return {...fixture, entry, answer};
}
