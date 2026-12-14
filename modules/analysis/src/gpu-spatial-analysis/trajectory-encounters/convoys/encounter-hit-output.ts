// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../../analysis-core/contracts/ports';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateTrajectoryWritableDispatches} from '../../trajectory-analysis/trajectory-binding-validation';
import {TRAJECTORY_MAXIMUM_CANDIDATE_CAPACITY} from '../../trajectory-analysis/trajectory-counts-wgsl';

type WordView = GraphDataView<'uint32'>;

/**
 * Caller-owned encounter observations on the shared clock. Both endpoints are original track
 * rows. The live prefix is sorted by left row, right row, then bucket. The retained subset can
 * vary when the producer's hit scratch overflows. Tail rows are unspecified.
 */
export type GPUTrajectoryEncounterHits = Omit<GPUCompactPairPort, 'status'> & {
  /** One original bucket index per hit. All three packed columns have the same capacity. */
  buckets: WordView;
  status: {
    /** Retained hits written, clamped to the column capacity. */
    count: WordView;
    /** Hits retained by the search before truncating these columns. A lower bound after candidate loss. */
    requiredCount: WordView;
    /** One when the caller's columns cannot hold every retained hit. */
    overflow: WordView;
    /** One on hit scratch or grid index overflow. */
    candidateOverflow: WordView;
    /** One when every qualifying hit of the documented bucket search was published. */
    complete: WordView;
  };
};

const HIT_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete'
] as const;
const OPERATION = 'GPUTrajectoryEncounters';

/** @internal Captures the optional output before validating or preparing a graph. */
export function captureTrajectoryEncounterHits(
  id: string,
  input: GPUTrajectoryEncounterHits
): GPUTrajectoryEncounterHits {
  validateRequirement(
    id,
    input != null && typeof input === 'object',
    'output.hits must supply three packed uint32 columns'
  );
  const fields = captureConstructionFields(input, ['leftRows', 'rightRows', 'buckets', 'status']);
  validateRequirement(
    id,
    fields.status != null && typeof fields.status === 'object',
    'output.hits.status must supply five uint32 scalars'
  );
  return Object.freeze({
    ...fields,
    status: captureWritableStatusFields(id, fields.status, HIT_STATUS_FIELDS, 'output.hits.status')
  });
}

/** @internal Validates the two publication dispatches at encounter construction. */
export function validateTrajectoryEncounterHits(
  id: string,
  hits: GPUTrajectoryEncounterHits
): void {
  const columns = {
    'output.hits.leftRows': hits.leftRows,
    'output.hits.rightRows': hits.rightRows,
    'output.hits.buckets': hits.buckets
  };
  const scalars = Object.fromEntries(
    HIT_STATUS_FIELDS.map(name => [`output.hits.status.${name}`, hits.status[name]] as const)
  );
  const identity = {id, contributor: OPERATION};
  for (const [name, view] of Object.entries(columns)) {
    validateSinglePackedView(view, ['uint32'], identity, name);
    validateViewLength(id, name, view, hits.leftRows.length);
  }
  validateCapacity(
    id,
    'output.hits.leftRows.length',
    hits.leftRows.length,
    0,
    TRAJECTORY_MAXIMUM_CANDIDATE_CAPACITY
  );
  for (const [name, view] of Object.entries(scalars)) {
    validateSinglePackedView(view, ['uint32'], identity, name);
    validateViewLength(id, name, view, 1);
  }
  validateTrajectoryWritableDispatches(id, [columns, scalars]);
}

/** @internal Copies sorted hit rows and publishes coverage independently of pair reduction. */
export function getEncounterHitPublishNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    state: WordView;
    gridOverflow: WordView;
    sortedTracks: WordView;
    sortedPartners: WordView;
    sortedBuckets: WordView;
    output: GPUTrajectoryEncounterHits;
  }
): GPUCommandNode<Parameters>[] {
  const {id, state, gridOverflow, sortedTracks, sortedPartners, sortedBuckets, output} = props;
  const {leftRows, rightRows, buckets, status} = output;
  const capacity = leftRows.length;
  const hitCapacity = sortedTracks.length;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (capacity > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-hit-rows`,
        operation: OPERATION,
        variant: 'publish-hit-rows',
        bindings: [
          getWGSLKernelBinding('state', state),
          getWGSLKernelBinding('sortedTracks', sortedTracks),
          getWGSLKernelBinding('sortedPartners', sortedPartners),
          getWGSLKernelBinding('sortedBuckets', sortedBuckets),
          getWGSLKernelBinding('leftRows', leftRows, 'read_write'),
          getWGSLKernelBinding('rightRows', rightRows, 'read_write'),
          getWGSLKernelBinding('buckets', buckets, 'read_write')
        ],
        invocationCount: Math.min(capacity, hitCapacity),
        body: `if (index >= state[stateOffset]) { return; }
  leftRows[leftRowsOffset + index] = sortedTracks[sortedTracksOffset + index];
  rightRows[rightRowsOffset + index] = sortedPartners[sortedPartnersOffset + index];
  buckets[bucketsOffset + index] = sortedBuckets[sortedBucketsOffset + index];`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-hit-status`,
      operation: OPERATION,
      variant: 'publish-hit-status',
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('gridOverflow', gridOverflow),
        getWGSLKernelBinding('countOut', status.count, 'read_write'),
        getWGSLKernelBinding('requiredCountOut', status.requiredCount, 'read_write'),
        getWGSLKernelBinding('overflowOut', status.overflow, 'read_write'),
        getWGSLKernelBinding('candidateOverflowOut', status.candidateOverflow, 'read_write'),
        getWGSLKernelBinding('completeOut', status.complete, 'read_write')
      ],
      invocationCount: 1,
      body: `let observedCount = state[stateOffset];
  let retainedCount = min(observedCount, ${hitCapacity}u);
  let candidateLoss = observedCount > ${hitCapacity}u || gridOverflow[gridOverflowOffset] != 0u;
  let outputLoss = retainedCount > ${capacity}u;
  countOut[countOutOffset] = min(retainedCount, ${capacity}u);
  requiredCountOut[requiredCountOutOffset] = retainedCount;
  overflowOut[overflowOutOffset] = u32(outputLoss);
  candidateOverflowOut[candidateOverflowOutOffset] = u32(candidateLoss);
  completeOut[completeOutOffset] = u32(!candidateLoss && !outputLoss);`
    })
  );
  return nodes;
}
