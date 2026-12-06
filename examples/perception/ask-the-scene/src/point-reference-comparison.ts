// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {hashGPUComputationText} from '@luma-contributors/analysis/computation-record';
import {validateRequirement} from '../../../../modules/analysis/src/analysis-core/kernels/analysis-validation-error';
import {
  GPUPerceptionMetrics,
  type GPUPerceptionCompactPointRows,
  type GPUPerceptionMetricsProps
} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {prepareMolmoReferenceMasks} from '../../molmo-reference/src/reference-evaluation';
import {
  isVerifiedMolmoReferencePair,
  type MolmoReferenceAnswer,
  type MolmoReferenceEntry
} from '../../molmo-reference/src/reference-loader';
import type {ImageSize} from './room';
import type {SceneBuffers} from './scene-buffers';

type CompactPointMetricsOutput = Extract<
  GPUPerceptionMetricsProps,
  {metric: 'points'; compactPrediction: GPUPerceptionCompactPointRows}
>['output'];

export type PointReferenceMasks = {
  entry: MolmoReferenceEntry;
  answer: MolmoReferenceAnswer;
  questionIndex: number;
  /** Stable object ID for each reference mask in the selected answer's order. */
  maskObjectIds: readonly number[];
  /** Increasing object IDs for the reference stack. */
  orderedObjectIds: ArrayLike<number>;
};

/** Score live GPU points against stored reference mask planes in the original media grid. */
export function addPointReferenceComparison(
  buffers: SceneBuffers,
  prediction: GPUPerceptionCompactPointRows & {sourceSize: ImageSize; sourceSha256: string},
  reference: PointReferenceMasks,
  output: CompactPointMetricsOutput
): void {
  const id = 'ask-the-scene-point-reference';
  const {entry, answer, questionIndex, maskObjectIds, orderedObjectIds} = reference;
  const {width, height} = prediction.sourceSize;
  validateRequirement(
    id,
    entry.kind === 'image' && entry.width === width && entry.height === height,
    'reference.entry must be an image matching prediction.sourceSize'
  );
  validateRequirement(
    id,
    typeof prediction.sourceSha256 === 'string' &&
      /^[0-9a-f]{64}$/.test(prediction.sourceSha256) &&
      entry.sha256 === prediction.sourceSha256,
    'reference.entry.sha256 must match the SHA-256 digest in prediction.sourceSha256'
  );
  validateRequirement(
    id,
    isVerifiedMolmoReferencePair(entry, answer),
    'reference.answer must be loaded and verified against reference.entry.answerSha256'
  );
  const masks = prepareMolmoReferenceMasks(
    entry,
    answer,
    questionIndex,
    maskObjectIds,
    orderedObjectIds
  );
  buffers.graph.add(
    new GPUPerceptionMetrics({
      id,
      metric: 'points',
      width,
      height,
      compactPrediction: prediction,
      reference: buffers.view(`${id}-masks`, 'uint32', masks.length, masks),
      output
    })
  );
  const {elementStart, elementCount} = entry.questions[questionIndex];
  buffers.groundingInputRevisions.set(
    id,
    hashGPUComputationText(
      JSON.stringify([
        entry.sha256,
        width,
        height,
        prediction.coordinateConvention,
        entry.media,
        entry.mediaOrder,
        questionIndex,
        maskObjectIds,
        Array.from(orderedObjectIds),
        answer.multi_modal.slice(elementStart, elementStart + elementCount)
      ])
    )
  );
}
