// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  loadMolmoReferenceAnswer,
  loadMolmoReferenceManifest,
  readMolmoReferenceManifest,
  selectMolmoReferenceCamera,
  selectMolmoReferenceQuestion
} from './src/index';
import twoCameraAnswer from './two-camera-answer.json';
import wireElementCases from './wire-element-cases.json';

const pointQuestion = {
  capability: 'cross_view',
  expectedType: 'points',
  promptTemplate: 'Track {point} across both views.',
  prompt: 'Track <points coords="query"/> across both views.',
  media: ['view-a.png', 'view-b.png'],
  point: [0.25, 0.75],
  status: 'grounded',
  elementStart: 0,
  elementCount: 1,
  seconds: 1.25,
  generatedTokens: 8,
  tokenLimitReached: false,
  text: '<points id="1">box</points>'
};

const entry = {
  media: 'view-a.png',
  kind: 'image',
  width: 8,
  height: 4,
  sha256: '0'.repeat(64),
  answer: 'answers/000001.json',
  mediaLoadSeconds: 0.1,
  mediaOrder: ['view-a.png', 'view-b.png'],
  questions: [pointQuestion]
};
const manifest = {
  schemaVersion: 2,
  model: {id: 'allenai/Molmo3-4B', revision: '0'.repeat(40)},
  mediaProvenance: 'Hand-authored fixture',
  modelLoadSeconds: 0.25,
  totalSeconds: 2.5,
  errorCount: 0,
  entries: [
    entry,
    {
      ...entry,
      media: 'view-b.png',
      answer: 'answers/000002.json',
      width: 4,
      mediaOrder: ['view-b.png'],
      questions: [{...pointQuestion, capability: 'pointing', media: ['view-b.png'], point: null}]
    }
  ]
};

const match = {mm_ix: 1, x: 3, y: 1, x_norm: 0.75, y_norm: 0.25};
const answer = {
  type: 'text',
  text: '<points id="1">box</points>',
  mediaOrder: entry.mediaOrder,
  multi_modal: [{type: 'points', grounding_id: 1, coordinates: [match], confidence: null}]
};

function jsonFile(value: unknown): Blob {
  return new Blob([JSON.stringify(value)], {type: 'application/json'});
}

describe('Molmo reference fixture loader', () => {
  it.each(
    wireElementCases
  )('checks shared wire fixture $name in the SP-QUERY-01 reader', async fixture => {
    const document = {type: 'text', text: fixture.name, multi_modal: [fixture.element]};
    const loaded = loadMolmoReferenceAnswer(jsonFile(document));
    if ('field' in fixture) {
      await expect(loaded).rejects.toThrow('spatial-perception-query');
    } else {
      await expect(loaded).resolves.toEqual(document);
    }
  });

  it('loads the manifest and preserves the second view and null confidence', async () => {
    const validated = await loadMolmoReferenceManifest(jsonFile(manifest));
    const document = await loadMolmoReferenceAnswer(jsonFile(answer), validated.entries[0]);
    expect(document).toEqual(answer);
    expect(document.mediaOrder?.[match.mm_ix]).toBe('view-b.png');
    expect(
      selectMolmoReferenceQuestion(validated.entries[0], document, 0, 'view-b.png')
    ).toMatchObject({mediaIndex: 1, complete: true});
    expect(
      selectMolmoReferenceQuestion(validated.entries[0], document, 0, 'view-a.png').complete
    ).toBe(false);
  });

  it('refuses incompatible versions, paths, overlapping ranges and missing views', () => {
    expect(() => readMolmoReferenceManifest({...manifest, schemaVersion: 1})).toThrow(
      'schemaVersion must be 2'
    );
    expect(() =>
      readMolmoReferenceManifest({...manifest, entries: [{...entry, answer: '../elsewhere.json'}]})
    ).toThrow('answer must name a JSON in answers/');
    expect(() =>
      readMolmoReferenceManifest({
        ...manifest,
        entries: [{...entry, questions: [pointQuestion, pointQuestion]}]
      })
    ).toThrow('elementStart must follow the previous range');
    expect(() => readMolmoReferenceManifest({...manifest, entries: [entry]})).toThrow(
      'second image in the manifest'
    );
  });

  it('distinguishes two target views using the same file-wide media order', async () => {
    const files = ['view-a.png', 'view-b.png', 'view-c.png'];
    const secondQuestion = {...pointQuestion, media: [files[0], files[2]], elementStart: 1};
    const threeViewEntry = {
      ...entry,
      mediaOrder: files,
      questions: [pointQuestion, secondQuestion]
    };
    const peerEntry = manifest.entries[1];
    const validated = readMolmoReferenceManifest({
      ...manifest,
      entries: [
        threeViewEntry,
        peerEntry,
        {
          ...peerEntry,
          media: files[2],
          mediaOrder: [files[2]],
          answer: 'answers/000003.json',
          questions: [{...peerEntry.questions[0], media: [files[2]]}]
        }
      ]
    });
    const thirdView = {
      ...answer.multi_modal[0],
      grounding_id: 2,
      coordinates: [{...match, mm_ix: 2}]
    };
    const combined = {
      ...answer,
      mediaOrder: files,
      multi_modal: [answer.multi_modal[0], thirdView]
    };
    await expect(loadMolmoReferenceAnswer(jsonFile(combined))).resolves.toEqual(combined);
    const decoded = await loadMolmoReferenceAnswer(jsonFile(combined), validated.entries[0]);
    expect(decoded.mediaOrder).toEqual(files);
    expect(decoded.multi_modal).toEqual([answer.multi_modal[0], thirdView]);
    const wrong = {...combined, multi_modal: [answer.multi_modal[0], answer.multi_modal[0]]};
    await expect(loadMolmoReferenceAnswer(jsonFile(wrong), validated.entries[0])).rejects.toThrow(
      'media indices must refer to the question'
    );
  });

  it('rejects an answer which does not cover the manifest question range', async () => {
    const validated = readMolmoReferenceManifest(manifest);
    await expect(
      loadMolmoReferenceAnswer(jsonFile({...answer, multi_modal: []}), validated.entries[0])
    ).rejects.toThrow('element range must fit the answer');
  });

  it('rejects the same out-of-range second camera tag as the Python runner', async () => {
    await expect(
      loadMolmoReferenceAnswer(jsonFile({...twoCameraAnswer, mediaOrder: ['view-a.png']}))
    ).rejects.toThrow('answer media indices must refer to the file-wide media order');
  });

  it('selects a box prompt camera and retains the text-only direct answer', async () => {
    const camera = {type: 'camera_intrinsics', coordinates: [{mm_ix: 0, hfov: 70, vfov: 60}]};
    const boxQuestion = {
      ...pointQuestion,
      capability: 'boxes_3d',
      expectedType: 'bounding_boxes_3d',
      point: null,
      media: ['view-a.png'],
      prompt: 'Find the 3D boxes for the cube.',
      elementCount: 2
    };
    const cameraQuestion = {
      ...boxQuestion,
      capability: 'camera_intrinsics',
      expectedType: 'camera_intrinsics',
      text: '70° horizontal, 60° vertical',
      status: 'noExpectedGrounding',
      elementStart: 2,
      elementCount: 0
    };
    const box = {
      type: 'bounding_boxes_3d',
      coordinates: [
        {
          mm_ix: 0,
          center_2d: [4, 2],
          depth: 2,
          size: [1, 1, 1],
          rotation: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
          ]
        }
      ]
    };
    const cameraEvaluation = {status: 'grounded', sourceQuestion: 0, elementIndices: [1]};
    const cameraEntry = {
      ...entry,
      mediaOrder: ['view-a.png'],
      questions: [boxQuestion, cameraQuestion],
      cameraEvaluation
    };
    const validated = readMolmoReferenceManifest({...manifest, entries: [cameraEntry]});
    const file = jsonFile({
      type: 'text',
      text: cameraQuestion.text,
      mediaOrder: cameraEntry.mediaOrder,
      multi_modal: [box, camera]
    });
    const loaded = await loadMolmoReferenceAnswer(file, validated.entries[0]);
    expect(selectMolmoReferenceCamera(validated.entries[0], loaded)).toEqual({
      status: 'grounded',
      sourceQuestion: 0,
      complete: true,
      predictions: camera.coordinates
    });
    expect(selectMolmoReferenceQuestion(validated.entries[0], loaded, 1)).toMatchObject({
      question: {status: 'noExpectedGrounding'},
      complete: false
    });
    expect(
      validated.entries[0].questions[validated.entries[0].cameraEvaluation!.sourceQuestion!].prompt
    ).toBe('Find the 3D boxes for the cube.');
    const wrong = readMolmoReferenceManifest({
      ...manifest,
      entries: [
        {
          ...cameraEntry,
          cameraEvaluation: {...cameraEvaluation, elementIndices: [0]}
        }
      ]
    });
    await expect(loadMolmoReferenceAnswer(file, wrong.entries[0])).rejects.toThrow(
      'originating prompt'
    );
  });
});
