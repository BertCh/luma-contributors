// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_OBJECT_LINEAGE_OBSERVATION as OBSERVATION} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/index';
import {GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-types';
import type {referenceLineage} from './object-lineage-reference';

export type ObjectHistoryEvidence = {
  epochCount: number;
  objectIds: Uint32Array;
  priors: Float32Array;
  missedLikelihoods: Float32Array;
  mask: Uint32Array;
  semanticLabels: Uint32Array;
  semanticLikelihoods: Float32Array;
  appearanceEvidence: Float32Array;
};

type HistoryRow = ReturnType<typeof referenceLineage>['history'][number];

/** Joins by a linear search and accumulates natural log masses in float64. */
export function referenceObjectHistory(
  history: readonly HistoryRow[],
  data: ObjectHistoryEvidence
) {
  const {epochCount} = data;
  const rowCount = data.objectIds.length * epochCount;
  const observationRows = new Uint32Array(rowCount).fill(NO_ROW);
  const observationStates = new Uint32Array(rowCount);
  const semanticLabels = new Uint32Array(rowCount).fill(NO_ROW);
  const appearanceEvidence = new Float32Array(3 * rowCount);
  const likelihoods = new Float32Array(3 * rowCount).fill(NaN);
  const posterior = new Float64Array(4 * rowCount).fill(NaN);
  const validity = new Uint32Array(rowCount);
  const minimumNormalFloat32 = 2 ** -126;
  const isProbability = (value: number) => value >= 0 && value <= 1;

  for (const [series, objectId] of data.objectIds.entries()) {
    if (objectId === NO_ROW) continue;
    const observations = history.filter(row => row.object === objectId);
    const prior = data.priors.slice(3 * series, 3 * series + 3);
    const validPrior = prior.every(isProbability);
    const logMasses = Array.from(prior, Math.log);
    for (let epoch = 0; epoch < epochCount; epoch++) {
      const slot = series * epochCount + epoch;
      if (observations.length === 0) continue;
      const observation = observations.find(row => row.epoch === epoch);
      let factors: readonly (readonly number[])[] = [];
      if (epoch < Math.min(...observations.map(row => row.epoch))) {
        observationStates[slot] = OBSERVATION.beforeBirth;
      } else if (data.mask[slot] === 0) {
        observationStates[slot] = OBSERVATION.occluded;
      } else if (!observation) {
        observationStates[slot] = OBSERVATION.missed;
        factors = [Array.from(data.missedLikelihoods.slice(3 * series, 3 * series + 3))];
      } else {
        const row = observation.observation;
        observationStates[slot] = OBSERVATION.observed;
        observationRows[slot] = row;
        semanticLabels[slot] = data.semanticLabels[row];
        const appearance = data.appearanceEvidence.slice(3 * row, 3 * row + 3);
        appearanceEvidence.set(appearance, 3 * slot);
        factors = [Array.from(appearance)];
        if (semanticLabels[slot] !== NO_ROW) {
          factors = [...factors, Array.from(data.semanticLikelihoods.slice(3 * row, 3 * row + 3))];
        }
      }
      if (factors.some(factor => !factor.every(isProbability))) continue;

      // Check the supported product range in float64. These products also provide the
      // caller-supplied likelihoods for the direct GPU comparison. The posterior below
      // accumulates the logs of the individual factors independently of their products.
      const joint = [0, 1, 2].map(hypothesis =>
        factors.reduce((product, factor) => product * factor[hypothesis], 1)
      );
      if (
        factors.length === 2 &&
        joint.some(value => value > 0 && Math.fround(value) < minimumNormalFloat32)
      )
        continue;
      likelihoods.set(joint, 3 * slot);
      for (let hypothesis = 0; hypothesis < 3; hypothesis++) {
        for (const factor of factors) logMasses[hypothesis] += Math.log(factor[hypothesis]);
      }
      const maximum = Math.max(...logMasses);
      if (!validPrior || maximum === -Infinity) continue;
      const masses = logMasses.map(value => Math.exp(value - maximum));
      const changedMass = masses[1] + masses[2];
      const total = masses[0] + changedMass;
      posterior.set(
        [...masses, changedMass].map(value => value / total),
        4 * slot
      );
      validity[slot] = 1;
    }
  }
  return {
    observationRows,
    observationStates,
    semanticLabels,
    appearanceEvidence,
    likelihoods,
    posterior,
    validity
  };
}
