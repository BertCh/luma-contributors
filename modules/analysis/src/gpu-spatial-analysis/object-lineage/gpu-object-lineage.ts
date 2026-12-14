// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_FEATURE_CONFLATION_PARAMETER_LENGTH} from '../feature-conflation/feature-conflation-parameters';
import {validateSpatialJoinBindings} from '../spatial-join/spatial-join-binding-preflight';
import {getObjectLineageNodes} from './object-lineage-nodes';
import {
  CONFLATION_FEATURE_KEYS,
  CONFLATION_INPUT_STATUS_KEYS,
  EVENT_KEYS,
  GLOBAL_NODE_COUNT_ALLOWANCE,
  HISTORY_KEYS,
  MAXIMUM_EPOCH_COUNT,
  MAXIMUM_EVENT_CAPACITY,
  MAXIMUM_EVENT_SLOT_COUNT,
  MAXIMUM_OBSERVATION_COUNT,
  MAXIMUM_STORAGE_BINDINGS_PER_PASS,
  MAXIMUM_TRANSITION_PAIR_CAPACITY,
  OBJECT_LINEAGE_ID,
  OBJECT_LINEAGE_STATUS_KEYS,
  PRIMITIVE_WORKGROUP_SIZE,
  TRANSITION_NODE_COUNT_ALLOWANCE
} from './object-lineage-parameters';
import type {GPUObjectLineageProps, GPUObjectLineageTransition} from './object-lineage-types';

function validateRequiredRecord(id: string, path: string, record: unknown): void {
  validateRequirement(
    id,
    typeof record === 'object' && record !== null && !Array.isArray(record),
    `${path} must be a record`
  );
}

function captureTransition(
  id: string,
  path: string,
  transition: GPUObjectLineageTransition
): GPUObjectLineageTransition {
  validateRequiredRecord(id, path, transition);
  const {conflation, parameters} = captureConstructionFields(transition, [
    'conflation',
    'parameters'
  ]);
  const resultPath = `${path}.conflation`;
  validateRequiredRecord(id, resultPath, conflation);
  const result = captureConstructionFields(conflation, [
    'leftRows',
    'rightRows',
    'scores',
    'left',
    'right',
    'status'
  ]);
  validateRequiredRecord(id, `${resultPath}.left`, result.left);
  validateRequiredRecord(id, `${resultPath}.right`, result.right);
  validateRequiredRecord(id, `${resultPath}.status`, result.status);
  return Object.freeze({
    parameters,
    conflation: Object.freeze({
      ...result,
      left: captureConstructionFields(result.left, CONFLATION_FEATURE_KEYS),
      right: captureConstructionFields(result.right, CONFLATION_FEATURE_KEYS),
      status: captureConstructionFields(result.status, CONFLATION_INPUT_STATUS_KEYS)
    })
  });
}

function getInputViews(props: GPUObjectLineageProps): Readonly<Record<string, GraphDataView>> {
  const entries: [string, GraphDataView][] = [];
  for (const [epoch, {areas, lengths}] of props.epochs.entries()) {
    entries.push([`epochs[${epoch}].areas`, areas], [`epochs[${epoch}].lengths`, lengths]);
  }
  for (const [index, {conflation, parameters}] of props.transitions.entries()) {
    const path = `transitions[${index}]`;
    entries.push([`${path}.parameters`, parameters]);
    for (const key of ['leftRows', 'rightRows', 'scores'] as const) {
      entries.push([`${path}.conflation.${key}`, conflation[key]]);
    }
    for (const side of ['left', 'right'] as const) {
      for (const key of CONFLATION_FEATURE_KEYS) {
        entries.push([`${path}.conflation.${side}.${key}`, conflation[side][key]]);
      }
    }
    for (const key of CONFLATION_INPUT_STATUS_KEYS) {
      entries.push([`${path}.conflation.status.${key}`, conflation.status[key]]);
    }
  }
  return Object.fromEntries(entries);
}

function getOutputViews(output: GPUObjectLineageProps['output']): Record<string, GraphDataView> {
  return {
    'output.objectIds': output.objectIds,
    ...Object.fromEntries(HISTORY_KEYS.map(key => [`output.history.${key}`, output.history[key]])),
    ...Object.fromEntries(EVENT_KEYS.map(key => [`output.events.${key}`, output.events[key]])),
    ...Object.fromEntries(
      OBJECT_LINEAGE_STATUS_KEYS.map(key => [`output.status.${key}`, output.status[key]])
    )
  };
}

function validateColumn(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'uint32' | 'float32' | 'float32x2' | 'float32x3',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: OBJECT_LINEAGE_ID}, path);
  if (length !== undefined) validateViewLength(id, path, view, length);
}

function validateTransition(
  id: string,
  transition: GPUObjectLineageTransition,
  index: number,
  leftCount: number,
  rightCount: number
): void {
  const path = `transitions[${index}]`;
  const {conflation, parameters} = transition;
  validateColumn(
    id,
    `${path}.parameters`,
    parameters,
    'float32',
    GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
  );
  validateColumn(id, `${path}.conflation.leftRows`, conflation.leftRows, 'uint32');
  const capacity = conflation.leftRows.length;
  validateMaximumCount(
    id,
    `${path}.conflation.leftRows.length`,
    capacity,
    MAXIMUM_TRANSITION_PAIR_CAPACITY
  );
  validateColumn(id, `${path}.conflation.rightRows`, conflation.rightRows, 'uint32', capacity);
  validateColumn(id, `${path}.conflation.scores`, conflation.scores, 'float32x3', capacity);
  for (const side of ['left', 'right'] as const) {
    for (const key of CONFLATION_FEATURE_KEYS) {
      validateColumn(
        id,
        `${path}.conflation.${side}.${key}`,
        conflation[side][key],
        'uint32',
        side === 'left' ? leftCount : rightCount
      );
    }
  }
  for (const key of CONFLATION_INPUT_STATUS_KEYS) {
    validateColumn(id, `${path}.conflation.status.${key}`, conflation.status[key], 'uint32', 1);
  }
}

function validateOutput(
  id: string,
  output: GPUObjectLineageProps['output'],
  observationCount: number
): void {
  validateColumn(id, 'output.objectIds', output.objectIds, 'uint32', observationCount);
  for (const key of HISTORY_KEYS) {
    validateColumn(
      id,
      `output.history.${key}`,
      output.history[key],
      key === 'geometryMetrics' ? 'float32x2' : 'uint32',
      observationCount
    );
  }
  validateColumn(id, 'output.events.epochs', output.events.epochs, 'uint32');
  const capacity = output.events.epochs.length;
  validateCapacity(id, 'output.events.epochs.length', capacity, 0, MAXIMUM_EVENT_CAPACITY);
  for (const key of EVENT_KEYS) {
    validateColumn(
      id,
      `output.events.${key}`,
      output.events[key],
      key === 'confidence' ? 'float32' : 'uint32',
      capacity
    );
  }
  for (const key of OBJECT_LINEAGE_STATUS_KEYS) {
    validateColumn(id, `output.status.${key}`, output.status[key], 'uint32', 1);
  }
}

/**
 * Chains adjacent GPUFeatureConflation results into persistent identities, directed events and
 * grouped observation histories. Each parent offers its identity to its lowest-index successor.
 * Each child takes the smallest offered ID, or starts a new ID at its own observation row.
 * IDs are unique within each epoch. A merge keeps the earliest available birth epoch and row.
 *
 * Compile-time: epoch and transition order, view identities, counts and capacities.
 * Per-frame: geometry metrics, conflation outputs and the matching conflation parameter values.
 * Epochs are ordinal: the contributor does not decode timestamps or measure geometries.
 * The caller owns all outputs. An uncertified or conflicting transition withholds identities
 * and events.
 */
export class GPUObjectLineage implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUObjectLineageProps>;
  readonly observationCount: number;
  readonly observationOffsets: readonly number[];
  readonly eventSlotCount: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUObjectLineageProps) {
    validateRequiredRecord(OBJECT_LINEAGE_ID, 'props', props);
    const snapshot = captureConstructionFields(props, ['id', 'epochs', 'transitions', 'output']);
    const id = snapshot.id ?? OBJECT_LINEAGE_ID;
    this.id = id;
    validateRequirement(
      id,
      Array.isArray(snapshot.epochs),
      'epochs must be an array of epoch records'
    );
    validateRequirement(
      id,
      Array.isArray(snapshot.transitions),
      'transitions must be an array of transition records'
    );
    // Save the ordered records before reading any of their nested view getters.
    const epochRecords: GPUObjectLineageProps['epochs'] = snapshot.epochs.slice();
    const transitionRecords: GPUObjectLineageProps['transitions'] = snapshot.transitions.slice();
    const epochCount = epochRecords.length;
    validateCapacity(id, 'epochs.length', epochCount, 1, MAXIMUM_EPOCH_COUNT);
    validateCapacity(
      id,
      'transitions.length',
      transitionRecords.length,
      epochCount - 1,
      epochCount - 1
    );

    validateRequiredRecord(id, 'output', snapshot.output);
    const writable = captureConstructionFields(snapshot.output, [
      'objectIds',
      'history',
      'events',
      'status'
    ]);
    validateRequiredRecord(id, 'output.history', writable.history);
    validateRequiredRecord(id, 'output.events', writable.events);
    validateRequiredRecord(id, 'output.status', writable.status);
    const output = Object.freeze({
      ...writable,
      history: captureConstructionFields(writable.history, HISTORY_KEYS),
      events: captureConstructionFields(writable.events, EVENT_KEYS),
      status: captureWritableStatusFields(id, writable.status, OBJECT_LINEAGE_STATUS_KEYS)
    });
    const epochs = Object.freeze(
      Array.from(epochRecords, (epoch, index) => {
        validateRequiredRecord(id, `epochs[${index}]`, epoch);
        return captureConstructionFields(epoch, ['areas', 'lengths']);
      })
    );
    const transitions = Object.freeze(
      Array.from(transitionRecords, (transition, index) =>
        captureTransition(id, `transitions[${index}]`, transition)
      )
    );
    this.props = Object.freeze({...snapshot, epochs, transitions, output});

    const observationOffsets = [0];
    for (const [epoch, {areas, lengths}] of epochs.entries()) {
      validateColumn(id, `epochs[${epoch}].areas`, areas, 'float32');
      validateColumn(id, `epochs[${epoch}].lengths`, lengths, 'float32', areas.length);
      observationOffsets.push(observationOffsets[epoch] + areas.length);
    }
    this.observationCount = observationOffsets[epochCount];
    this.observationOffsets = Object.freeze(observationOffsets);
    validateMaximumCount(
      id,
      'epochs total observation count',
      this.observationCount,
      MAXIMUM_OBSERVATION_COUNT
    );

    let eventSlotCount = epochs[0].areas.length;
    for (const [index, transition] of transitions.entries()) {
      const leftCount = epochs[index].areas.length;
      const rightCount = epochs[index + 1].areas.length;
      validateTransition(id, transition, index, leftCount, rightCount);
      eventSlotCount += leftCount + rightCount + transition.conflation.leftRows.length;
    }
    this.eventSlotCount = eventSlotCount;
    validateMaximumCount(
      id,
      'transitions total event slot count',
      eventSlotCount,
      MAXIMUM_EVENT_SLOT_COUNT
    );
    this.estimatedCommandNodeCount =
      GLOBAL_NODE_COUNT_ALLOWANCE +
      epochCount +
      transitions.length * TRANSITION_NODE_COUNT_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateOutput(id, output, this.observationCount);
    const outputViews = getOutputViews(output);
    validateGraphOutputsDisjointFromInputs(id, outputViews, getInputViews(this.props));
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, observationCount, eventSlotCount} = this;
    const views = {...getInputViews(props), ...getOutputViews(props.output)};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateMaximumCount(
      id,
      'storage bindings per pass',
      MAXIMUM_STORAGE_BINDINGS_PER_PASS,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    if (eventSlotCount > 0) {
      validateMaximumCount(
        id,
        'sort and scan workgroup size',
        PRIMITIVE_WORKGROUP_SIZE,
        Math.min(
          graph.device.limits.maxComputeWorkgroupSizeX,
          graph.device.limits.maxComputeInvocationsPerWorkgroup
        )
      );
    }
    // All transition allocations are bounded by these maxima. Sort/scan use uint32
    // rows and at most one radix histogram per block; the record envelopes cover them.
    validateSpatialJoinBindings(graph, id, views, {
      'observation metrics and metadata': observationCount * 16,
      'transition feature evidence': observationCount * 16,
      'event records': eventSlotCount * 16
    });
    return getObjectLineageNodes(graph, this);
  }
}
