// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {describe, expect, it, vi} from 'vitest';
import {
  getMolmoReferencePinhole,
  loadMolmoReferenceAnswer,
  prepareMolmoReferenceMasks,
  loadMolmoReferenceManifest,
  readMolmoReferenceManifest,
  selectMolmoReferenceCamera,
  selectMolmoReferenceQuestion
} from './src/index';
import {addPointReferenceComparison} from '../ask-the-scene/src/point-reference-comparison';
import {isVerifiedMolmoReferencePair} from './src/reference-loader';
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

  it('checks exact answer bytes against the manifest even when both runs used the same media', async () => {
    const document = (counts: number[]) => ({
      type: 'text',
      text: '',
      mediaOrder: ['frame.png'],
      multi_modal: [{type: 'segmentation', masks: [{size: [1, 2], counts}], mm_ids: [0]}]
    });
    const left = jsonFile(document([0, 1, 1]));
    const right = jsonFile(document([1, 1]));
    const digest = async (file: Blob) =>
      createHash('sha256')
        .update(new Uint8Array(await file.arrayBuffer()))
        .digest('hex');
    const first = {
      ...entry,
      media: 'frame.png',
      mediaOrder: ['frame.png'],
      width: 2,
      height: 1,
      answerSha256: await digest(left),
      questions: [
        {
          ...pointQuestion,
          capability: 'segmentation',
          expectedType: 'segmentation',
          media: ['frame.png'],
          point: null
        }
      ]
    };
    for (const sha256 of [first.sha256, '1'.repeat(64)]) {
      const second = {...first, sha256, answerSha256: await digest(right)};
      const [leftEntry, rightEntry] = [first, second].map(
        value => readMolmoReferenceManifest({...manifest, entries: [value]}).entries[0]
      );
      const decoded = await loadMolmoReferenceAnswer(left, leftEntry);
      expect(prepareMolmoReferenceMasks(leftEntry, decoded, 0, [7], [7])).toEqual(
        Uint32Array.of(1, 0)
      );
      await expect(loadMolmoReferenceAnswer(right, leftEntry)).rejects.toThrow('answerSha256');
      await expect(loadMolmoReferenceAnswer(left, rightEntry)).rejects.toThrow('answerSha256');
    }
  });

  it('reads and hashes one URL response and refuses a malformed manifest answer digest', async () => {
    const file = jsonFile(answer);
    const bytes = await file.arrayBuffer();
    const answerSha256 = createHash('sha256').update(new Uint8Array(bytes)).digest('hex');
    const validated = readMolmoReferenceManifest({
      ...manifest,
      entries: [{...entry, answerSha256}, manifest.entries[1]]
    });
    const url = 'https://reference.test/answers/000001.json';
    const fetchAnswer = vi.fn(async () => new Response(bytes));
    vi.stubGlobal('fetch', fetchAnswer);
    try {
      await expect(loadMolmoReferenceAnswer(url, validated.entries[0])).resolves.toEqual(answer);
      expect(fetchAnswer).toHaveBeenCalledExactlyOnceWith(url);
    } finally {
      vi.unstubAllGlobals();
    }
    expect(() =>
      readMolmoReferenceManifest({
        ...manifest,
        entries: [{...entry, answerSha256: 'f'.repeat(63)}, manifest.entries[1]]
      })
    ).toThrow('answerSha256 must be a lowercase SHA-256 digest');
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

  it('uses a box-prompt pinhole when a grounded direct camera element has no coordinates', async () => {
    const candidate = {
      ...entry,
      width: 2,
      height: 2,
      mediaOrder: ['view-a.png'],
      questions: [
        {
          ...pointQuestion,
          capability: 'boxes_3d',
          expectedType: 'bounding_boxes_3d',
          status: 'noExpectedGrounding',
          media: ['view-a.png'],
          point: null
        },
        {
          ...pointQuestion,
          capability: 'camera_intrinsics',
          expectedType: 'camera_intrinsics',
          media: ['view-a.png'],
          point: null,
          elementStart: 1
        }
      ],
      cameraEvaluation: {status: 'grounded', sourceQuestion: 0, elementIndices: [0]}
    };
    const validated = readMolmoReferenceManifest({...manifest, entries: [candidate]}).entries[0];
    const result = await loadMolmoReferenceAnswer(
      jsonFile({
        type: 'text',
        text: '',
        mediaOrder: candidate.mediaOrder,
        multi_modal: [
          {type: 'camera_intrinsics', coordinates: [{mm_ix: 0, hfov: 90, vfov: 90}]},
          {type: 'camera_intrinsics', coordinates: []}
        ]
      }),
      validated
    );
    const camera = selectMolmoReferenceCamera(validated, result);
    expect(camera).toMatchObject({sourceQuestion: 0, complete: true});
    const {fx, fy, cx, cy} = getMolmoReferencePinhole(camera.predictions[0], 2, 2);
    // tan(pi/4) is mathematically one. Allow two binary64 ulps for pi/4 and the reciprocal.
    expect(Math.abs(fx - 1)).toBeLessThanOrEqual(2 * Number.EPSILON);
    expect(Math.abs(fy - 1)).toBeLessThanOrEqual(2 * Number.EPSILON);
    expect([cx, cy]).toEqual([0.5, 0.5]);
  });

  it('loads the runner manifest when the direct camera is grounded but both camera sources are empty', async () => {
    const cameraQuestion = {
      ...pointQuestion,
      capability: 'camera_intrinsics',
      expectedType: 'camera_intrinsics',
      media: [entry.media],
      point: null,
      elementStart: 1
    };
    const candidate = {
      ...entry,
      mediaOrder: [entry.media],
      questions: [
        {...pointQuestion, capability: 'pointing', media: [entry.media], point: null},
        cameraQuestion
      ],
      cameraEvaluation: {status: 'unavailable', sourceQuestion: null, elementIndices: []}
    };
    const validated = readMolmoReferenceManifest({...manifest, entries: [candidate]}).entries[0];
    const document = await loadMolmoReferenceAnswer(
      jsonFile({
        type: 'text',
        text: '',
        mediaOrder: [entry.media],
        multi_modal: [
          {type: 'points', coordinates: [{mm_ix: 0, x: 3, y: 1}]},
          {type: 'camera_intrinsics', coordinates: []}
        ]
      }),
      validated
    );
    expect(selectMolmoReferenceCamera(validated, document)).toEqual({
      status: 'unavailable',
      complete: false,
      sourceQuestion: null,
      predictions: []
    });
    expect(selectMolmoReferenceQuestion(validated, document, 0)).toMatchObject({
      complete: true,
      elements: [{type: 'points', coordinates: [{mm_ix: 0, x: 3, y: 1}]}]
    });
  });

  it('inspects the HEAD-era empty camera selection and keeps the successful sibling point', async () => {
    const sibling = {
      ...pointQuestion,
      capability: 'pointing',
      expectedType: 'points' as const,
      status: 'grounded' as const,
      media: [entry.media],
      point: null
    };
    const emptyDirect = {
      ...sibling,
      capability: 'camera_intrinsics',
      expectedType: 'camera_intrinsics' as const,
      elementStart: 1
    };
    const stored = {
      ...entry,
      mediaOrder: [entry.media],
      questions: [sibling, emptyDirect],
      cameraEvaluation: {status: 'grounded', sourceQuestion: 1, elementIndices: [1]}
    };
    const wire = {
      type: 'text',
      text: '',
      mediaOrder: stored.mediaOrder,
      multi_modal: [
        {type: 'points', coordinates: [{mm_ix: 0, x: 3, y: 1}]},
        {type: 'camera_intrinsics', coordinates: []}
      ]
    };
    const manifestFile = (candidate: unknown) => jsonFile({...manifest, entries: [candidate]});
    const legacyEntry = (await loadMolmoReferenceManifest(manifestFile(stored))).entries[0];
    const currentEntry = (
      await loadMolmoReferenceManifest(
        manifestFile({
          ...stored,
          cameraEvaluation: {status: 'unavailable', sourceQuestion: null, elementIndices: []}
        })
      )
    ).entries[0];
    for (const [candidate, sourceQuestion] of [
      [legacyEntry, 1],
      [currentEntry, null]
    ] as const) {
      const answer = await loadMolmoReferenceAnswer(jsonFile(wire), candidate);
      expect(selectMolmoReferenceCamera(candidate, answer)).toEqual({
        status: 'unavailable',
        complete: false,
        sourceQuestion,
        predictions: []
      });
      expect(selectMolmoReferenceQuestion(candidate, answer, 0)).toMatchObject({
        complete: true,
        elements: [{type: 'points', coordinates: [{mm_ix: 0, x: 3, y: 1}]}]
      });
      expect(isVerifiedMolmoReferencePair(candidate, answer)).toBe(false);
      expect(() =>
        addPointReferenceComparison(
          {} as Parameters<typeof addPointReferenceComparison>[0],
          {
            sourceSize: {width: candidate.width, height: candidate.height},
            sourceSha256: candidate.sha256
          } as Parameters<typeof addPointReferenceComparison>[1],
          {entry: candidate, answer, questionIndex: 0, maskObjectIds: [], orderedObjectIds: []},
          {} as Parameters<typeof addPointReferenceComparison>[3]
        )
      ).toThrow(
        'reference.answer must be loaded and verified against reference.entry.answerSha256'
      );
    }

    const signedLegacyShape = {
      ...stored,
      answerSha256: createHash('sha256').update(JSON.stringify(wire)).digest('hex')
    };
    const signedEntry = (await loadMolmoReferenceManifest(manifestFile(signedLegacyShape)))
      .entries[0];
    await expect(loadMolmoReferenceAnswer(jsonFile(wire), signedEntry)).rejects.toThrow(
      'cameraEvaluation groundings must exist'
    );

    // Claiming a legacy pointing element as a camera cannot use the compatibility path.
    const forged = {
      ...legacyEntry,
      questions: [
        {...sibling, elementCount: 0, status: 'noExpectedGrounding' as const},
        {...emptyDirect, elementStart: 0, elementCount: 2}
      ],
      cameraEvaluation: {status: 'grounded' as const, sourceQuestion: 1, elementIndices: [0]}
    };
    await expect(loadMolmoReferenceAnswer(jsonFile(wire), forged)).rejects.toThrow(
      'cameraEvaluation groundings must exist'
    );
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
