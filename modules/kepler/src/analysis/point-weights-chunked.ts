// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpatialWeightsChunks,
  getGPUSpatialWeightsOrChunksViews,
  isGPUChunkedSpatialWeights,
  type GPUChunkedSpatialWeights,
  type GPUSpatialWeights
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  validateDisjointWritableViews,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {captureKeplerConstructionFields} from './construction-snapshot';
import type {KeplerPointWeightsBinding} from './point-weights';

/** Point weights as one CSR, or as row chunks when the single CSR exceeded the binding limit. */
export type KeplerPointWeightsStorage = GPUSpatialWeights | GPUChunkedSpatialWeights;

type WeightsStatus = NonNullable<GPUSpatialWeights['status']>;
type KeplerWeightsStatus = Required<
  Pick<WeightsStatus, 'overflow' | 'requiredCount' | 'invalidCount'>
>;
type WeightsWithStatus = KeplerPointWeightsStorage & {status: WeightsStatus & KeplerWeightsStatus};

const weightsSnapshots = new WeakSet<WeightsWithStatus>();

const WEIGHTS_STATUS_FIELDS = [
  'overflow',
  'requiredCount',
  'candidateOverflow',
  'invalidCount',
  'complete',
  'count',
  'approximation',
  'uncertainCount',
  'unresolvedCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

/** Capture a caller's point binding before reading its provenance or declaring graph work. */
export function snapshotKeplerPointWeightsBinding(id: string, binding: KeplerPointWeightsBinding) {
  const fields = captureKeplerConstructionFields(binding, [
    'source',
    'settings',
    'coordinateMask',
    'weights',
    'status'
  ]);
  const weights = snapshotKeplerWeights(id, fields.weights, fields.status);
  const source = captureKeplerConstructionFields(fields.source, ['datasetId', 'revision']);
  return Object.freeze({...fields, source, weights, status: weights.status});
}

/** Resolve the port and its companion diagnostics into one immutable view of the weights. */
export function snapshotKeplerWeights(
  id: string,
  weights: GPUSpatialWeights,
  adapterStatus: KeplerWeightsStatus & {candidateOverflow: GraphDataView<'uint32'>}
): GPUSpatialWeights & {
  status: WeightsStatus &
    KeplerWeightsStatus & {
      candidateOverflow: GraphDataView<'uint32'>;
    };
};
export function snapshotKeplerWeights(
  id: string,
  weights: KeplerPointWeightsStorage,
  adapterStatus: KeplerWeightsStatus
): WeightsWithStatus;
export function snapshotKeplerWeights(
  id: string,
  weights: KeplerPointWeightsStorage,
  adapterStatus: KeplerWeightsStatus
): WeightsWithStatus {
  const inputStatus = weights.status;
  if (inputStatus === adapterStatus && weightsSnapshots.has(weights as WeightsWithStatus))
    return weights as WeightsWithStatus;

  const captured = new Map<WeightsStatus, WeightsStatus>();
  const captureStatus = (value: WeightsStatus): WeightsStatus => {
    const prior = captured.get(value);
    if (prior) return prior;
    const snapshot = captureKeplerConstructionFields(value, WEIGHTS_STATUS_FIELDS);
    captured.set(value, snapshot);
    return snapshot;
  };
  const status = captureStatus(adapterStatus) as WeightsStatus & KeplerWeightsStatus;
  const root = inputStatus && captureStatus(inputStatus);
  const merged: WeightsStatus & KeplerWeightsStatus = {...status};
  if (root) {
    for (const name of WEIGHTS_STATUS_FIELDS) {
      const rootView = root[name];
      if (!rootView) continue;
      const adapterView = status[name];
      validateRequirement(
        id,
        adapterView === undefined || isSameKeplerStatusView(rootView, adapterView),
        `weights.status.${name} and topology.status.${name} must share the same view; received ${rootView.buffer.id} and ${adapterView?.buffer.id}`
      );
      merged[name] = rootView;
    }
  }
  const rootStatus = Object.freeze(merged);
  const metadata = snapshotWeightsMetadata(weights);
  const snapshot = isGPUChunkedSpatialWeights(weights)
    ? Object.freeze({
        ...metadata,
        rowCount: weights.rowCount,
        status: rootStatus,
        chunks: Object.freeze(
          weights.chunks.map(chunk => {
            const {
              rowStart,
              rowCount,
              weights: part
            } = captureKeplerConstructionFields(chunk, ['rowStart', 'rowCount', 'weights']);
            const partStatus = part.status;
            return Object.freeze({
              rowStart,
              rowCount,
              weights: Object.freeze({
                ...snapshotPackedWeights(part),
                ...snapshotWeightsMetadata(part),
                ...(partStatus ? {status: captureStatus(partStatus)} : {})
              })
            });
          })
        )
      })
    : Object.freeze({...snapshotPackedWeights(weights), ...metadata, status: rootStatus});
  weightsSnapshots.add(snapshot);
  return snapshot;
}

function snapshotPackedWeights(weights: GPUSpatialWeights) {
  return captureKeplerConstructionFields(
    weights as GPUSpatialWeights & {neighborCounts?: GraphDataView<'uint32'>},
    ['offsets', 'neighbors', 'weights', 'distances', 'neighborCounts']
  );
}

function snapshotWeightsMetadata(weights: KeplerPointWeightsStorage) {
  const {information, spatialContext} = weights;
  if (!information) return {spatialContext};
  const fields = captureKeplerConstructionFields(information, [
    'rowCount',
    'transform',
    'symmetric',
    'hasSelfWeights',
    'provenance'
  ]);
  return {
    spatialContext,
    information: Object.freeze({
      ...fields,
      ...(fields.provenance
        ? {
            provenance: captureKeplerConstructionFields(fields.provenance, [
              'source',
              'criterion',
              'neighborCount',
              'radius',
              'order'
            ])
          }
        : {})
    })
  };
}

export function isSameKeplerStatusView(first: GraphDataView, second: GraphDataView): boolean {
  return (
    first === second ||
    (first.buffer === second.buffer &&
      first.byteOffset === second.byteOffset &&
      first.byteStride === second.byteStride &&
      first.length === second.length &&
      first.format === second.format)
  );
}

/** Protect borrowed weights and masks across all the dispatches of an adapter. */
export function validateKeplerWeightsOutputs(
  id: string,
  weights: WeightsWithStatus,
  outputs: Readonly<Record<string, GraphDataView | undefined>>,
  masks: Readonly<Record<string, GraphDataView>>,
  readOnlyAliases: Readonly<Record<string, GraphDataView | undefined>> = {
    'status.weightsOverflow': weights.status.overflow,
    'status.weightsRequiredCount': weights.status.requiredCount,
    'status.weightsInvalidCount': weights.status.invalidCount
  }
): void {
  const writable = {...outputs};
  for (const [name, source] of Object.entries(readOnlyAliases)) {
    const output = outputs[name];
    if (source && output && isSameKeplerStatusView(output, source)) delete writable[name];
  }
  if (!Object.values(writable).some(Boolean)) return;
  const options = {separateDispatches: true};
  const validateInput = (name: string, input: GraphDataView | undefined) => {
    if (input) validateDisjointWritableViews(id, {...writable, [name]: input}, options);
  };
  for (const [name, input] of Object.entries(masks)) validateInput(name, input);
  const chunks = getGPUSpatialWeightsChunks(weights);
  for (const [index, chunk] of chunks.entries()) {
    const prefix = isGPUChunkedSpatialWeights(weights) ? `weights.chunks[${index}]` : 'weights';
    for (const [field, input] of Object.entries(snapshotPackedWeights(chunk.weights)))
      validateInput(`${prefix}.${field}`, input);
  }
  const statuses = new Set([weights.status, ...chunks.map(chunk => chunk.weights.status)]);
  for (const status of statuses)
    for (const name of WEIGHTS_STATUS_FIELDS)
      validateInput(`weights.status.${name}`, status?.[name]);
}

/** Source rows of either form of point weights. */
export function getKeplerPointWeightsRowCount(weights: KeplerPointWeightsStorage): number {
  return isGPUChunkedSpatialWeights(weights) ? weights.rowCount : weights.offsets.length - 1;
}

/** Every defined view of either form, for graph-membership and overlap checks. */
export function getKeplerPointWeightsViews(
  weights: KeplerPointWeightsStorage,
  readCompleteness = false
): GraphDataView<'uint32' | 'float32'>[] {
  return getGPUSpatialWeightsOrChunksViews(weights, readCompleteness).filter(
    view => view !== undefined
  );
}

/** Narrows to one CSR for consumers that have no chunk-aware kernels. */
export function requireKeplerWholePointWeights(
  weights: KeplerPointWeightsStorage
): GPUSpatialWeights {
  // This analysis needs a single-CSR weights matrix; lower the neighbor capacity so it fits one binding.
  if (isGPUChunkedSpatialWeights(weights))
    throw new Error('Analysis requires single-CSR point weights');
  return weights;
}
