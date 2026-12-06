// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {JSONLoader, load, parse} from '@loaders.gl/core';
import {validateRequirement} from '../../../../modules/analysis/src/analysis-core/index';
import {
  readMolmoGrounding,
  type MolmoGroundingDocument,
  type MolmoGroundingElement
} from '../../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';

const ID = 'molmo-reference';

export type MolmoReferenceQuestion = {
  readonly capability: string;
  readonly expectedType: MolmoGroundingElement['type'];
  readonly promptTemplate: string;
  readonly prompt?: string;
  /** Media in the order passed to Molmo for this question. */
  readonly media: readonly string[];
  readonly point: readonly [number, number] | null;
  readonly status: 'grounded' | 'noExpectedGrounding' | 'error';
  readonly elementStart: number;
  readonly elementCount: number;
  readonly seconds: number;
  readonly text?: string;
  readonly generatedTokens?: number;
  readonly tokenLimitReached?: boolean;
  readonly error?: string;
};

export type MolmoReferenceCameraEvaluation = {
  readonly status: MolmoReferenceQuestion['status'] | 'unavailable';
  /** Index into the entry's questions when a structured prediction was found. */
  readonly sourceQuestion: number | null;
  readonly elementIndices: readonly number[];
};

export type MolmoReferenceEntry = {
  readonly media: string;
  readonly kind: 'image' | 'video';
  readonly width: number;
  readonly height: number;
  readonly sha256: string;
  readonly answer: string;
  /** SHA-256 of the exact answer file bytes. Legacy entries may omit it for inspection. */
  readonly answerSha256?: string;
  readonly mediaLoadSeconds: number;
  /** The file-wide index for each asset. mm_ix and mm_ids index this array. */
  readonly mediaOrder: readonly string[];
  readonly timestamps?: readonly number[];
  readonly questions: readonly MolmoReferenceQuestion[];
  readonly cameraEvaluation?: MolmoReferenceCameraEvaluation;
};

export type MolmoReferenceAnswer = MolmoGroundingDocument & {
  readonly mediaOrder?: readonly string[];
};

export type MolmoReferenceManifest = {
  readonly schemaVersion: 2;
  readonly model: {readonly id: 'allenai/Molmo3-4B'; readonly revision: string};
  readonly mediaProvenance: string;
  readonly modelLoadSeconds: number;
  readonly totalSeconds: number;
  readonly errorCount: number;
  readonly entries: readonly MolmoReferenceEntry[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function isSeconds(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function isMediaOrder(value: unknown): value is string[] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    Array.from(value).every(name => typeof name === 'string' && name.length > 0) &&
    new Set(value).size === value.length
  );
}

function equalArrays<Value>(first: readonly Value[], second: readonly Value[]): boolean {
  return first.length === second.length && first.every((value, index) => value === second[index]);
}

const EXPECTED_TYPES = {
  pointing: 'points',
  points_3d: 'points_3d',
  normals: 'points_normal',
  segmentation: 'segmentation',
  boxes_3d: 'bounding_boxes_3d',
  camera_intrinsics: 'camera_intrinsics',
  cross_view: 'points',
  video_tracks: 'video_tracks'
} as const;

function validateQuestion(
  question: unknown,
  path: string
): asserts question is MolmoReferenceQuestion {
  validateRequirement(ID, isRecord(question), `${path} must be a question object`);
  const {
    capability,
    expectedType,
    promptTemplate,
    media,
    point,
    elementStart,
    elementCount,
    seconds,
    status
  } = question;
  validateRequirement(
    ID,
    typeof capability === 'string' &&
      Object.hasOwn(EXPECTED_TYPES, capability) &&
      expectedType === EXPECTED_TYPES[capability as keyof typeof EXPECTED_TYPES],
    `${path} must name a supported capability and its expectedType`
  );
  validateRequirement(
    ID,
    typeof promptTemplate === 'string',
    `${path}.promptTemplate must be text`
  );
  validateRequirement(
    ID,
    isMediaOrder(media) && media.length === (capability === 'cross_view' ? 2 : 1),
    `${path}.media must name the ordered, distinct inputs for ${capability}`
  );
  const usesPoint =
    capability === 'points_3d' || capability === 'normals' || capability === 'cross_view';
  validateRequirement(
    ID,
    usesPoint
      ? Array.isArray(point) &&
          point.length === 2 &&
          Array.from(point).every(value => isSeconds(value) && value < 1)
      : point === null,
    `${path}.point must match the capability's input point requirement with coordinates in [0, 1)`
  );
  validateRequirement(
    ID,
    isCount(elementStart) &&
      isCount(elementCount) &&
      Number.isSafeInteger(elementStart + elementCount),
    `${path} must have a nonnegative safe element range`
  );
  validateRequirement(ID, isSeconds(seconds), `${path}.seconds must be finite and nonnegative`);
  validateRequirement(
    ID,
    status === 'error'
      ? typeof question['error'] === 'string' && elementCount === 0
      : (status === 'grounded' || status === 'noExpectedGrounding') &&
          typeof question['text'] === 'string' &&
          typeof question['prompt'] === 'string' &&
          isCount(question['generatedTokens']) &&
          typeof question['tokenLimitReached'] === 'boolean',
    `${path} must contain decoded answer information or an error with an empty range`
  );
}

function validateEntry(entry: unknown, index: number): asserts entry is MolmoReferenceEntry {
  const path = `entries[${index}]`;
  validateRequirement(ID, isRecord(entry), `${path} must be a media object`);
  const {
    media,
    kind,
    width,
    height,
    sha256,
    answer,
    answerSha256,
    mediaLoadSeconds,
    timestamps,
    questions,
    mediaOrder,
    cameraEvaluation
  } = entry;
  validateRequirement(
    ID,
    typeof media === 'string' && media.length > 0,
    `${path}.media must be a nonempty name`
  );
  validateRequirement(
    ID,
    kind === 'image' || kind === 'video',
    `${path}.kind must be image or video`
  );
  validateRequirement(
    ID,
    isCount(width) && width > 0 && isCount(height) && height > 0,
    `${path} dimensions must be positive integers`
  );
  validateRequirement(
    ID,
    typeof sha256 === 'string' && /^[0-9a-f]{64}$/.test(sha256),
    `${path}.sha256 must be a SHA-256 digest`
  );
  validateRequirement(
    ID,
    answerSha256 === undefined ||
      (typeof answerSha256 === 'string' && /^[0-9a-f]{64}$/.test(answerSha256)),
    `${path}.answerSha256 must be a lowercase SHA-256 digest when supplied`
  );
  validateRequirement(
    ID,
    typeof answer === 'string' && /^answers\/[0-9]{6,}\.json$/.test(answer),
    `${path}.answer must name a JSON in answers/`
  );
  validateRequirement(
    ID,
    isSeconds(mediaLoadSeconds),
    `${path}.mediaLoadSeconds must be finite and nonnegative`
  );
  validateRequirement(
    ID,
    kind === 'video'
      ? Array.isArray(timestamps) &&
          timestamps.length > 0 &&
          Array.from(timestamps).every(
            (value, timestampIndex, values) =>
              isSeconds(value) && (timestampIndex === 0 || value > values[timestampIndex - 1])
          )
      : timestamps === undefined,
    `${path}.timestamps must be increasing nonnegative seconds for video`
  );
  validateRequirement(
    ID,
    Array.isArray(questions) && questions.length > 0,
    `${path}.questions must be a nonempty array`
  );
  const orderedInputs = new Set<string>();
  const validatedQuestions: MolmoReferenceQuestion[] = [];
  let elementStart = 0;
  for (const [questionIndex, question] of questions.entries()) {
    const questionPath = `${path}.questions[${questionIndex}]`;
    validateQuestion(question, questionPath);
    validateRequirement(
      ID,
      question.media[0] === media &&
        (question.capability === 'video_tracks') === (kind === 'video'),
      `${questionPath} must use the entry's media first and match its kind`
    );
    validateRequirement(
      ID,
      question.elementStart === elementStart,
      `${questionPath}.elementStart must follow the previous range`
    );
    elementStart += question.elementCount;
    for (const name of question.media) orderedInputs.add(name);
    validatedQuestions.push(question);
  }
  validateRequirement(
    ID,
    isMediaOrder(mediaOrder) && equalArrays(mediaOrder, [...orderedInputs]),
    `${path}.mediaOrder must list the question inputs in first-use order`
  );

  const directCamera = validatedQuestions.find(
    question => question.capability === 'camera_intrinsics'
  );
  if (!directCamera) {
    validateRequirement(
      ID,
      cameraEvaluation === undefined,
      `${path}.cameraEvaluation requires a camera question`
    );
    return;
  }
  const cameraPath = `${path}.cameraEvaluation`;
  validateRequirement(ID, isRecord(cameraEvaluation), `${cameraPath} must be an object`);
  const {status, sourceQuestion, elementIndices} = cameraEvaluation;
  validateRequirement(
    ID,
    Array.isArray(elementIndices),
    `${cameraPath}.elementIndices must be an array`
  );
  if (status === 'grounded') {
    validateRequirement(
      ID,
      isCount(sourceQuestion) && sourceQuestion < validatedQuestions.length,
      `${cameraPath}.sourceQuestion must refer to a question`
    );
    const source = validatedQuestions[sourceQuestion];
    validateRequirement(
      ID,
      source.capability === 'camera_intrinsics' || source.capability === 'boxes_3d',
      `${cameraPath}.sourceQuestion must refer to the camera or 3D-box prompt`
    );
    validateRequirement(
      ID,
      elementIndices.length > 0 &&
        Array.from(elementIndices).every(
          (value, index) =>
            isCount(value) &&
            value >= source.elementStart &&
            value < source.elementStart + source.elementCount &&
            (index === 0 || value > elementIndices[index - 1])
        ),
      `${cameraPath}.elementIndices must be increasing indices within the source question's range`
    );
  } else {
    validateRequirement(
      ID,
      status === (directCamera.status === 'grounded' ? 'unavailable' : directCamera.status) &&
        sourceQuestion === null &&
        elementIndices.length === 0,
      `${cameraPath} without a prediction must have the corresponding unavailable or direct camera status and an empty selection`
    );
  }
}

/** Validate runner metadata, retaining provenance fields that callers may inspect separately. */
export function readMolmoReferenceManifest(value: unknown): MolmoReferenceManifest {
  validateRequirement(ID, isRecord(value), 'manifest must be an object');
  const {
    schemaVersion,
    model,
    mediaProvenance,
    modelLoadSeconds,
    totalSeconds,
    errorCount,
    entries
  } = value;
  validateRequirement(ID, schemaVersion === 2, 'manifest.schemaVersion must be 2');
  validateRequirement(
    ID,
    isRecord(model) &&
      model['id'] === 'allenai/Molmo3-4B' &&
      typeof model['revision'] === 'string' &&
      /^[0-9a-f]{40}$/.test(model['revision']),
    'manifest.model must identify allenai/Molmo3-4B and a full commit SHA'
  );
  validateRequirement(
    ID,
    typeof mediaProvenance === 'string' && mediaProvenance.trim().length > 0,
    'manifest.mediaProvenance must contain text'
  );
  validateRequirement(
    ID,
    isSeconds(modelLoadSeconds) && isSeconds(totalSeconds) && totalSeconds >= modelLoadSeconds,
    'manifest timings must satisfy 0 <= modelLoadSeconds <= totalSeconds'
  );
  validateRequirement(
    ID,
    Array.isArray(entries) && entries.length > 0,
    'manifest.entries must be a nonempty array'
  );

  const validatedEntries: MolmoReferenceEntry[] = [];
  const kindsByMedia = new Map<string, MolmoReferenceEntry['kind']>();
  const answerPaths = new Set<string>();
  for (const [index, entry] of entries.entries()) {
    validateEntry(entry, index);
    validateRequirement(
      ID,
      !kindsByMedia.has(entry.media) && !answerPaths.has(entry.answer),
      'manifest entries must have unique media names and answer paths'
    );
    kindsByMedia.set(entry.media, entry.kind);
    answerPaths.add(entry.answer);
    validatedEntries.push(entry);
  }
  let countedErrors = 0;
  for (const entry of validatedEntries) {
    for (const question of entry.questions) {
      if (question.capability === 'cross_view') {
        validateRequirement(
          ID,
          kindsByMedia.get(question.media[1]) === 'image',
          'cross_view must name a second image in the manifest'
        );
      }
      if (question.status === 'error') countedErrors++;
    }
  }
  validateRequirement(
    ID,
    errorCount === countedErrors,
    'manifest.errorCount must equal the number of failed questions'
  );
  return {
    ...value,
    schemaVersion,
    model: {id: model['id'], revision: model['revision']},
    mediaProvenance,
    modelLoadSeconds,
    totalSeconds,
    errorCount,
    entries: validatedEntries
  };
}

async function loadReferenceJson(source: string | Blob): Promise<unknown> {
  if (typeof source === 'string') return load(source, JSONLoader);

  // Passing a Blob to loaders.gl uses FileReader to sniff the format. The format is already known.
  return parse(await source.arrayBuffer(), JSONLoader);
}

/** Load a runner manifest from a caller-selected URL or local file. */
export async function loadMolmoReferenceManifest(
  source: string | Blob
): Promise<MolmoReferenceManifest> {
  return readMolmoReferenceManifest(await loadReferenceJson(source));
}

function getMediaIndices(element: MolmoGroundingElement): readonly number[] {
  if (element.type === 'segmentation') return element.mm_ids ?? [0];
  return element.coordinates.map(coordinate => coordinate.mm_ix);
}

function validateCameraSelection(
  document: MolmoGroundingDocument,
  entry: MolmoReferenceEntry
): void {
  const selection = entry.cameraEvaluation;
  if (!selection) return;
  for (const capability of ['camera_intrinsics', 'boxes_3d']) {
    for (const [sourceQuestion, question] of entry.questions.entries()) {
      if (question.capability !== capability) continue;
      const elementIndices: number[] = [];
      const end = question.elementStart + question.elementCount;
      for (let index = question.elementStart; index < end; index++) {
        const element = document.multi_modal[index];
        if (element.type === 'camera_intrinsics' && element.coordinates.length > 0)
          elementIndices.push(index);
      }
      if (elementIndices.length === 0) continue;
      validateRequirement(
        ID,
        selection.status === 'grounded' &&
          selection.sourceQuestion === sourceQuestion &&
          equalArrays(selection.elementIndices, elementIndices),
        'cameraEvaluation must select the structured camera answer and its originating prompt'
      );
      return;
    }
  }
  // Older v2 runners selected empty camera elements by type. Keep those selections
  // inspectable, while requiring digest-bearing runs to use the explicit unavailable status.
  const legacyEmptySelection =
    entry.answerSha256 === undefined &&
    selection.sourceQuestion !== null &&
    selection.elementIndices.length > 0 &&
    selection.elementIndices.every(index => {
      const element = document.multi_modal[index];
      return element?.type === 'camera_intrinsics' && element.coordinates.length === 0;
    });
  validateRequirement(
    ID,
    selection.status !== 'grounded' || legacyEmptySelection,
    'cameraEvaluation groundings must exist in the answer'
  );
}

const verifiedEntries = new WeakMap<MolmoReferenceAnswer, string>();

function getEntrySnapshot(entry: MolmoReferenceEntry): string {
  return JSON.stringify(entry, (_key, value: unknown) =>
    isRecord(value)
      ? Object.fromEntries(
          Object.keys(value)
            .sort()
            .map(key => [key, value[key]])
        )
      : value
  );
}

/** True only for an unchanged entry paired with the immutable answer loaded against its digest. */
export function isVerifiedMolmoReferencePair(
  entry: MolmoReferenceEntry,
  answer: MolmoReferenceAnswer
): boolean {
  const snapshot = verifiedEntries.get(answer);
  return snapshot !== undefined && snapshot === getEntrySnapshot(entry);
}

function freezeAnswer(value: unknown): void {
  if (!value || typeof value !== 'object') return;
  for (const child of Object.values(value)) freezeAnswer(child);
  Object.freeze(value);
}

async function readAnswerBytes(source: string | Blob): Promise<ArrayBuffer> {
  if (typeof source !== 'string') return source.arrayBuffer();
  const response = await fetch(source);
  validateRequirement(ID, response.ok, `answer request must succeed (HTTP ${response.status})`);
  return response.arrayBuffer();
}

export async function digestReferenceBytes(bytes: BufferSource): Promise<string> {
  validateRequirement(
    ID,
    globalThis.crypto?.subtle !== undefined,
    'answerSha256 verification requires crypto.subtle'
  );
  const digest = new Uint8Array(await globalThis.crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
}

/** Use the SP-QUERY-01 reader and optionally check the originating manifest entry. */
export async function loadMolmoReferenceAnswer(
  source: string | Blob,
  entry?: MolmoReferenceEntry
): Promise<MolmoReferenceAnswer> {
  let raw: unknown;
  let verifiedEntry: string | undefined;
  if (entry?.answerSha256 !== undefined) {
    // Hash and parse the same snapshot, even if a URL changes between requests.
    const entrySnapshot = getEntrySnapshot(entry);
    const expected = entry.answerSha256;
    const bytes = await readAnswerBytes(source);
    const actual = await digestReferenceBytes(bytes);
    validateRequirement(
      ID,
      actual === expected,
      'answerSha256 must match the exact answer file bytes'
    );
    raw = await parse(bytes, JSONLoader);
    validateRequirement(
      ID,
      getEntrySnapshot(entry) === entrySnapshot,
      'manifest entry changed while loading the answer'
    );
    verifiedEntry = entrySnapshot;
  } else {
    raw = await loadReferenceJson(source);
  }
  const document = readMolmoGrounding(raw);
  let mediaOrder: string[] | undefined;
  if ('mediaOrder' in document) {
    validateRequirement(
      ID,
      isMediaOrder(document.mediaOrder),
      'answer.mediaOrder must list distinct media names'
    );
    mediaOrder = document.mediaOrder;
    const mediaCount = mediaOrder.length;
    for (const element of document.multi_modal) {
      validateRequirement(
        ID,
        getMediaIndices(element).every(index => index < mediaCount) &&
          (element.type !== 'segmentation' || element.mm_ids != null || mediaCount === 1),
        'answer media indices must refer to the file-wide media order'
      );
    }
  }
  if (entry) {
    validateRequirement(
      ID,
      mediaOrder !== undefined && equalArrays(mediaOrder, entry.mediaOrder),
      'answer.mediaOrder must match the manifest entry'
    );
    const sampledTimes = new Set(entry.timestamps);
    let coveredElements = 0;
    for (const question of entry.questions) {
      const end = question.elementStart + question.elementCount;
      validateRequirement(
        ID,
        question.elementStart === coveredElements && end <= document.multi_modal.length,
        `${question.capability} element range must fit the answer`
      );
      const elements = document.multi_modal.slice(question.elementStart, end);
      const grounded = elements.some(element => element.type === question.expectedType);
      validateRequirement(
        ID,
        grounded === (question.status === 'grounded'),
        `${question.capability} grounding status must match the answer`
      );
      for (const element of elements) {
        validateRequirement(
          ID,
          getMediaIndices(element).every(index => question.media.includes(entry.mediaOrder[index])),
          `${question.capability} media indices must refer to the question's inputs`
        );
        if (element.type === 'video_tracks' || element.type === 'video_points') {
          validateRequirement(
            ID,
            element.coordinates.every(coordinate => sampledTimes.has(coordinate.time)),
            `${question.capability} video times must match sampled timestamps`
          );
        }
        if (element.type === 'bounding_boxes_3d') {
          validateRequirement(
            ID,
            element.coordinates.every(
              coordinate => coordinate.time == null || sampledTimes.has(coordinate.time)
            ),
            `${question.capability} video box times must match sampled timestamps`
          );
        }
      }
      coveredElements = end;
    }
    validateRequirement(
      ID,
      coveredElements === document.multi_modal.length,
      'manifest question ranges must cover the answer'
    );
    validateCameraSelection(document, entry);
  }
  const answer = mediaOrder ? {...document, mediaOrder} : document;
  if (verifiedEntry !== undefined) {
    freezeAnswer(answer);
    verifiedEntries.set(answer, verifiedEntry);
  }
  return answer;
}
