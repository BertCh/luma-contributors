// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFeatureConflationParameterValues,
  GPU_FEATURE_CONFLATION_CHANGE as CHANGE
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import type {
  GPUObjectLineageChangeOutput,
  GPUObjectLineageChangeProps
} from '../../../src/gpu-spatial-analysis/object-lineage/object-history/index';
import {
  GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW,
  type GPUObjectLineageProps,
  type GPUObjectLineageTransition
} from '../../../src/gpu-spatial-analysis/object-lineage/object-lineage-types';
import type {ObjectHistoryEvidence} from './object-history-reference';
import {
  createEpochs,
  createLineageProps,
  LINKS,
  METRICS,
  type LineageTestInput,
  type LineageTestView
} from './object-lineage-fixture';
import {referenceLineage, type ReferenceMetrics} from './object-lineage-reference';

// The survey becomes geometrically empty at epoch four. At epoch five the geometry of ID 0
// reappears, but the adjacent-epoch lineage contract assigns the new observation row as its ID.
export const HISTORY_METRICS = [...METRICS, [], [[5, 10]]] as const satisfies ReferenceMetrics;
export const HISTORY_LINKS = [...LINKS, [], []] as const;

export function createObjectHistoryEvidence(): ObjectHistoryEvidence {
  const epochCount = HISTORY_METRICS.length;
  const objectIds = Uint32Array.of(15, 6, 0, 1, 7);
  const mask = new Uint32Array(epochCount * objectIds.length).fill(1);
  mask[2 * epochCount + 2] = 0;
  mask[2 * epochCount + 4] = 0;
  const appearanceEvidence = new Float32Array(48).fill(1);
  const semanticLikelihoods = new Float32Array(48).fill(1);
  appearanceEvidence.set([1 / 2, 1 / 4, 1], 3 * 0);
  semanticLikelihoods.set([1 / 2, 1, 1 / 2], 3 * 0);
  appearanceEvidence.set([1, 1 / 4, 1 / 2], 3 * 5);
  semanticLikelihoods.set([1, 1, 1 / 2], 3 * 5);
  appearanceEvidence.set([1 / 2, 1 / 4, 1], 3 * 6);
  semanticLikelihoods.set([1, 1, 1 / 2], 3 * 6);
  appearanceEvidence.set([1, 2 ** -60, 1], 3 * 7);
  semanticLikelihoods.set([1, 2 ** -60, 1], 3 * 7);
  appearanceEvidence.set([NaN, 1, 1], 3 * 9);
  appearanceEvidence.set([2 ** -61, 2 ** -62, 2 ** -61], 3 * 10);
  semanticLikelihoods.set([NaN, 2, -1], 3 * 10);
  appearanceEvidence.set([1 / 2, 1 / 2, 1], 3 * 12);
  appearanceEvidence.set([1, 1 / 2, 1 / 2], 3 * 15);
  semanticLikelihoods.set([2 ** -61, 2 ** -62, 2 ** -62], 3 * 15);
  const missedLikelihoods = Float32Array.from(
    {length: 15},
    (_, index) => [1 / 4, 1, 1 / 2][index % 3]
  );
  missedLikelihoods[3 * 4 + 1] = -0;
  return {
    epochCount,
    objectIds,
    priors: Float32Array.of(1 / 2, 1 / 4, 1 / 4, 1, 1, 1, 1, 1, 1, 1 / 2, 1 / 4, 1 / 4, 1, 1, 1),
    missedLikelihoods,
    mask,
    semanticLabels: Uint32Array.of(8, 11, 9, 10, 11, 12, 21, 31, 10, 12, NO_ROW, 10, 12, 21, 10, 8),
    semanticLikelihoods,
    appearanceEvidence
  };
}

export function createDetectionFixture() {
  const {history} = referenceLineage([[[1, 4]], [[1, 4]], []], [[[0, 0, 1]], []]);
  const data: ObjectHistoryEvidence = {
    epochCount: 3,
    objectIds: Uint32Array.of(0),
    priors: Float32Array.of(1 / 2, 1 / 2, 0),
    missedLikelihoods: Float32Array.of(0.1, 0.9, 0.5),
    mask: Uint32Array.of(0, 1, 1),
    semanticLabels: Uint32Array.of(4, 4),
    semanticLikelihoods: Float32Array.of(1, 1, 1, 1, 1, 1),
    // Both features are uninformative. The surveyed row still carries the detection
    // probabilities, which complement the surveyed-miss likelihoods above.
    appearanceEvidence: Float32Array.of(0.9, 0.1, 0.5, 0.9, 0.1, 0.5)
  };
  return {history, data};
}

function createGapTransition(
  name: string,
  leftCount: number,
  rightCount: number,
  input: LineageTestInput
): GPUObjectLineageTransition {
  const unsigned = (column: string, values: Uint32Array) =>
    input(`${name}-${column}`, 'uint32', values.length, values);
  const features = (side: string, rows: number, change: number) => ({
    matchRows: unsigned(`${side}-matches`, new Uint32Array(rows).fill(NO_ROW)),
    componentRows: unsigned(`${side}-components`, new Uint32Array(rows).fill(NO_ROW)),
    changeClasses: unsigned(`${side}-classes`, new Uint32Array(rows).fill(change)),
    validity: unsigned(`${side}-validity`, new Uint32Array(rows).fill(1))
  });
  const parameters = getGPUFeatureConflationParameterValues({});
  return {
    parameters: input(`${name}-parameters`, 'float32', parameters.length, parameters),
    conflation: {
      leftRows: unsigned('left-pairs', new Uint32Array()),
      rightRows: unsigned('right-pairs', new Uint32Array()),
      scores: input(`${name}-scores`, 'float32x3', 0, new Float32Array()),
      left: features('left', leftCount, CHANGE.removed),
      right: features('right', rightCount, CHANGE.added),
      status: {
        count: unsigned('count', Uint32Array.of(0)),
        requiredCount: unsigned('required-count', Uint32Array.of(0)),
        overflow: unsigned('overflow', Uint32Array.of(0)),
        complete: unsigned('complete', Uint32Array.of(1)),
        approximation: unsigned('approximation', Uint32Array.of(0))
      }
    }
  };
}

export function createHistoryLineageProps(
  input: LineageTestInput,
  output: LineageTestView,
  capacity = 24
): GPUObjectLineageProps {
  const base = createLineageProps(
    input,
    (name, format, length) =>
      output(
        name,
        format,
        name === 'objectIds' || name.startsWith('history-') ? length + 1 : length
      ),
    capacity
  );
  const lateEpochs = createEpochs(HISTORY_METRICS.slice(4), (name, format, length, values) =>
    input(`late-${name}`, format, length, values)
  );
  return {
    epochs: [...base.epochs, ...lateEpochs],
    transitions: [
      ...base.transitions,
      createGapTransition('gap', 3, 0, input),
      createGapTransition('return', 0, 1, input)
    ],
    output: base.output
  };
}

export function createObjectHistoryOutput(
  rowCount: number,
  view: LineageTestView
): GPUObjectLineageChangeOutput {
  return {
    observationRows: view('observationRows', 'uint32', rowCount),
    observationStates: view('observationStates', 'uint32', rowCount),
    semanticLabels: view('semanticLabels', 'uint32', rowCount),
    appearanceEvidence: view('appearanceEvidence', 'float32x3', rowCount),
    posterior: view('posterior', 'float32x4', rowCount),
    validity: view('validity', 'uint32', rowCount),
    status: {
      invalidCount: view('invalidCount', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      inputIncomplete: view('inputIncomplete', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1)
    }
  };
}

export function createObjectHistoryProps(
  lineage: GPUObjectLineageChangeProps['lineage'],
  data: ObjectHistoryEvidence,
  input: LineageTestInput,
  output: LineageTestView
): GPUObjectLineageChangeProps {
  const unsigned = (name: string, values: Uint32Array) =>
    input(name, 'uint32', values.length, values);
  const triples = (name: string, values: Float32Array) =>
    input(name, 'float32x3', values.length / 3, values);
  return {
    epochCount: data.epochCount,
    lineage,
    objectIds: unsigned('objectIds', data.objectIds),
    priors: triples('priors', data.priors),
    missedLikelihoods: triples('missedLikelihoods', data.missedLikelihoods),
    mask: unsigned('mask', data.mask),
    semanticLabels: unsigned('source-labels', data.semanticLabels),
    semanticLikelihoods: triples('semanticLikelihoods', data.semanticLikelihoods),
    appearanceEvidence: triples('source-appearance', data.appearanceEvidence),
    output: createObjectHistoryOutput(data.mask.length, output)
  };
}
