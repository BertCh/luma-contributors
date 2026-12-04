// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_OBJECT_LINEAGE_OBSERVATION as OBSERVATION} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/index';
import {GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-types';
import type {ObjectHistoryEvidence} from './object-history-reference';

type PosteriorHistory = {
  observationStates: ArrayLike<number>;
  validity: ArrayLike<number>;
  posterior: ArrayLike<number>;
};

/** Scan ordered lists of eligible epochs at the precision of the supplied posterior. */
export function referenceChangeEpochs(
  history: PosteriorHistory,
  epochCount: number,
  parameters: Float32Array
) {
  const seriesCount = history.validity.length / epochCount;
  const onsetEpoch = Array<number>(seriesCount).fill(NO_ROW);
  const reversalEpoch = Array<number>(seriesCount).fill(NO_ROW);
  const [onsetThreshold, reversalThreshold] = parameters;
  if (!(0 <= reversalThreshold && reversalThreshold < onsetThreshold && onsetThreshold <= 1)) {
    return {onsetEpoch, reversalEpoch};
  }

  for (let series = 0; series < seriesCount; series++) {
    const start = series * epochCount;
    const eligibleEpochs = Array.from({length: epochCount}, (_, epoch) => epoch).filter(epoch => {
      const slot = start + epoch;
      return (
        history.validity[slot] !== 0 &&
        (history.observationStates[slot] === OBSERVATION.observed ||
          history.observationStates[slot] === OBSERVATION.missed)
      );
    });
    const changedProbability = (epoch: number) => history.posterior[4 * (start + epoch) + 3];
    const onset = eligibleEpochs.find(epoch => changedProbability(epoch) >= onsetThreshold);
    if (onset === undefined) continue;
    onsetEpoch[series] = onset;
    reversalEpoch[series] =
      eligibleEpochs.find(
        epoch => epoch > onset && changedProbability(epoch) <= reversalThreshold
      ) ?? NO_ROW;
  }
  return {onsetEpoch, reversalEpoch};
}

export function createChangeEpochFixture() {
  const history = [1, 2, 3, 4, 5, 6].map((epoch, observation) => ({
    object: 0,
    epoch,
    observation,
    area: 4,
    perimeter: 8,
    validity: 1
  }));
  const data: ObjectHistoryEvidence = {
    epochCount: 8,
    objectIds: Uint32Array.of(0, 0, 0, 0),
    // The first two series isolate each change hypothesis for exact equality at 1:1 odds.
    // The last uses both change hypotheses and neither component alone clears onset.
    priors: Float32Array.of(1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0.5, 0.5),
    missedLikelihoods: Float32Array.of(
      0.5,
      0.0625,
      0.0625,
      0.5,
      0.0625,
      0.0625,
      0.5,
      0.0625,
      0.0625,
      0.5,
      0.0625,
      0.0625
    ),
    mask: Uint32Array.of(
      1,
      1,
      0,
      1,
      0,
      0,
      0,
      1,
      1,
      0,
      0,
      1,
      1,
      1,
      1,
      1,
      1,
      0,
      0,
      0,
      0,
      0,
      0,
      0,
      1,
      0,
      0,
      1,
      0,
      0,
      0,
      1
    ),
    semanticLabels: new Uint32Array(history.length).fill(NO_ROW),
    semanticLikelihoods: new Float32Array(3 * history.length).fill(1),
    appearanceEvidence: Float32Array.of(
      0.5,
      0.5,
      0.5, // Epoch 1: retain prior odds.
      0.5,
      0.5,
      0.5, // Epoch 2: no survey coverage.
      0.25,
      0.5,
      0.5, // Epoch 3: double the odds of change.
      0.5,
      0.25,
      0.25, // Epoch 4: halve the odds of change for the second series.
      0.5,
      0.25,
      0.25, // Epoch 5: halve them again.
      0.5,
      0.25,
      0.25 // Epoch 6: halve them a third time.
    )
  };
  return {history, data};
}

export function createChangeEpochBoundaryFixture() {
  const history = [0, 1].map(object => ({
    object,
    epoch: 0,
    observation: object,
    area: 4,
    perimeter: 8,
    validity: 1
  }));
  const data: ObjectHistoryEvidence = {
    epochCount: 2,
    objectIds: Uint32Array.of(0, 1),
    priors: Float32Array.of(1, 1, 0, 1, 1, 0),
    missedLikelihoods: Float32Array.of(0, 0, 0, 0, 0.5, 1),
    mask: Uint32Array.of(1, 0, 1, 1),
    semanticLabels: Uint32Array.of(NO_ROW, NO_ROW),
    semanticLikelihoods: new Float32Array(6).fill(1),
    appearanceEvidence: Float32Array.of(1, 1 - 2 ** -20, 1, 1, 0.5, 0)
  };
  return {history, data};
}
