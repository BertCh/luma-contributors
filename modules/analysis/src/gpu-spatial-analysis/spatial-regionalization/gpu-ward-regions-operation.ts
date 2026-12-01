// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type RegionalizationWeightsStatus,
  validateRegionalizationWeightsStatus
} from './adjacency-loss-suppression';
import {
  GPUWardRegions,
  GPU_WARD_STATUS_LAYOUT,
  type GPUWardMergeSchedule
} from './gpu-ward-regions';

/** Whole-CSR Ward graph values, including optional adjacency loss scalars. */
export type WardRegionsOperationProps = {
  id?: string;
  weights: {
    offsets: string;
    neighbors: string;
    weights: string;
    status?: RegionalizationWeightsStatus<string>;
  };
  /** Explicit count normally inferred from offsets. */
  rowCount: number;
  values: string;
  columnCount?: number;
  standardize?: boolean;
  targetRegionCount: number;
  maximumIterations: number;
  mergeSchedule?: GPUWardMergeSchedule;
  /** uint32 words from `getGPUWardRegionsParameterValues`. */
  parameters: string;
  /** Status words: four by default, or five to include the mutual-nearest round count. */
  statusLength?: 4 | 5;
  output: {labels: string; objective: string; status: string};
};

type WardWeightsStatus = RegionalizationWeightsStatus<string> & {
  complete?: unknown;
  converged?: unknown;
  iterationLimitReached?: unknown;
  unresolvedCount?: unknown;
};

const WARD_WEIGHTS_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'requiredCount',
  'complete',
  'converged',
  'iterationLimitReached',
  'unresolvedCount'
] as const satisfies readonly (keyof WardWeightsStatus)[];
type WardWeightsStatusSnapshot<Status> = Status extends WardWeightsStatus
  ? Readonly<Pick<Status, (typeof WARD_WEIGHTS_STATUS_FIELDS)[number]>>
  : never;

// Preserve the correlation between overflow and requiredCount in the captured status.
function snapshotWardWeightsStatus(
  status: WardWeightsStatus
): WardWeightsStatusSnapshot<WardWeightsStatus>;
function snapshotWardWeightsStatus(status: WardWeightsStatus) {
  return captureConstructionFields(status, WARD_WEIGHTS_STATUS_FIELDS);
}

/** @internal Capture declared graph names and fit options, including inherited getters. */
export function snapshotWardOperationProps(props: WardRegionsOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'weights',
    'rowCount',
    'values',
    'columnCount',
    'standardize',
    'targetRegionCount',
    'maximumIterations',
    'mergeSchedule',
    'parameters',
    'statusLength',
    'output'
  ]);
  const weights = captureConstructionFields(snapshot.weights, [
    'offsets',
    'neighbors',
    'weights',
    'status'
  ]);
  const status = weights.status ? snapshotWardWeightsStatus(weights.status) : undefined;
  validateRegionalizationWeightsStatus(snapshot.id ?? 'ward-regions', status);
  for (const name of ['overflow', 'candidateOverflow'] as const) {
    const value = status?.[name];
    validateRequirement(
      snapshot.id ?? 'ward-regions',
      value === undefined || (typeof value === 'string' && value.length > 0),
      `weights.status.${name} must be a non-empty graph value name when supplied`
    );
  }
  return Object.freeze({
    ...snapshot,
    weights: Object.freeze({
      ...weights,
      status
    }),
    output: captureConstructionFields(snapshot.output, ['labels', 'objective', 'status'])
  });
}

/** Ward contributor operation. */
export class GPUWardRegionsOperation extends GPUContributorOperation {
  constructor(props: WardRegionsOperationProps) {
    props = snapshotWardOperationProps(props);
    const id = props.id ?? 'ward-regions';
    super({
      id,
      inputs: {
        offsets: props.weights.offsets,
        neighbors: props.weights.neighbors,
        weights: props.weights.weights,
        ...(props.weights.status?.overflow ? {weightsOverflow: props.weights.status.overflow} : {}),
        ...(props.weights.status?.candidateOverflow
          ? {weightsCandidateOverflow: props.weights.status.candidateOverflow}
          : {}),
        values: props.values,
        parameters: props.parameters
      },
      outputs: {
        labels: {value: props.output.labels, format: 'uint32', length: props.rowCount},
        objective: {value: props.output.objective, format: 'float32', length: 1},
        status: {
          value: props.output.status,
          format: 'uint32',
          length: props.statusLength ?? GPU_WARD_STATUS_LAYOUT.length
        }
      },
      createContributor: getView =>
        new GPUWardRegions({
          ...props,
          id,
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            status: {
              overflow: props.weights.status?.overflow
                ? getView('weightsOverflow', 'uint32')
                : undefined,
              candidateOverflow: props.weights.status?.candidateOverflow
                ? getView('weightsCandidateOverflow', 'uint32')
                : undefined
            }
          },
          values: getView('values', 'float32'),
          parameters: getView('parameters', 'uint32'),
          output: {
            labels: getView<'uint32'>('labels'),
            objective: getView<'float32'>('objective'),
            status: getView<'uint32'>('status')
          }
        })
    });
  }
}
