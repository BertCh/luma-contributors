// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import type {
  GPUFeatureConflationOutput,
  GPUFeatureConflationStatus
} from '../feature-conflation/feature-conflation-types';

/** Event codes in the compact lineage event table. */
export const GPU_OBJECT_LINEAGE_EVENT = Object.freeze({
  appear: 0,
  disappear: 1,
  split: 2,
  merge: 3,
  modify: 4,
  move: 5
} as const);

/** Missing object ID or observation row. */
export const GPU_OBJECT_LINEAGE_NO_ROW = 0xffffffff;

/** Polygon metric columns in the same feature order as conflation, for example from GPUGeometryMeasures. */
export type GPUObjectLineageEpoch = {
  areas: GraphDataView<'float32'>;
  /** Polygon perimeters, including hole boundaries. Use common measurement units across epochs. */
  lengths: GraphDataView<'float32'>;
};

/** Transition k connects epoch k to epoch k + 1. Full GPUFeatureConflation outputs are assignable. */
export type GPUObjectLineageTransition = {
  conflation: Pick<
    GPUFeatureConflationOutput,
    'leftRows' | 'rightRows' | 'scores' | 'left' | 'right'
  > & {
    status: Pick<
      GPUFeatureConflationStatus,
      'count' | 'requiredCount' | 'overflow' | 'complete' | 'approximation'
    >;
  };
  /** The same parameter view that produced this conflation result, including its group IoU threshold. */
  parameters: GraphDataView<'float32'>;
};

/** Scalars rewritten every submission. Cardinality and overflow refer to the event table. */
export type GPUObjectLineageStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'count' | 'requiredCount' | 'overflow' | 'complete' | 'invalidCount' | 'approximation'
  >
> & {
  /** One if conflation evidence is uncertified, malformed or contains conflicting associations. */
  inputIncomplete: GraphDataView<'uint32'>;
};

/** Caller-owned outputs. Observation indices concatenate input feature rows in epoch order. */
export type GPUObjectLineageOutput = {
  /** One stable identity per observation, in input order. */
  objectIds: GraphDataView<'uint32'>;
  /** One row per observation, grouped by object ID and ordered by epoch within each object. */
  history: {
    objectIds: GraphDataView<'uint32'>;
    observationRows: GraphDataView<'uint32'>;
    epochs: GraphDataView<'uint32'>;
    /** (Area, perimeter). Both are NaN when validity is zero. */
    geometryMetrics: GraphDataView<'float32x2'>;
    validity: GraphDataView<'uint32'>;
  };
  /** Compact directed event edges. Each endpoint indexes output.objectIds or is the missing key. */
  events: {
    /** Ordinal of the destination epoch, including for disappearances. */
    epochs: GraphDataView<'uint32'>;
    eventTypes: GraphDataView<'uint32'>;
    sourceObservationRows: GraphDataView<'uint32'>;
    destinationObservationRows: GraphDataView<'uint32'>;
    /** IoU for split/merge, similarity for move/modify, and 1 for certified presence/absence. */
    confidence: GraphDataView<'float32'>;
  };
  /** invalidCount counts observations with unavailable metrics. complete certifies history and events. */
  status: GPUObjectLineageStatus;
};

export type GPUObjectLineageProps = {
  id?: string;
  /** Ordered snapshots. Epochs are ordinal indices and may have zero feature rows. */
  epochs: readonly GPUObjectLineageEpoch[];
  transitions: readonly GPUObjectLineageTransition[];
  output: GPUObjectLineageOutput;
};
