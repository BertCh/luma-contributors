// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateAgreementView} from './agreement-view-validation';
import {createObjectAgreementNodes, type ObjectAgreementInputs} from './object-agreement-kernels';
import {
  GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT,
  GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH,
  OBJECT_AGREEMENT_ID
} from './object-agreement-parameters';

export type GPUObjectAgreementOutput = {
  /** One row in order (true positives, false positives, false negatives). */
  counts: GraphDataView<'uint32x3'>;
  /** One row in order (sum of true-positive IoUs, panoptic quality). Empty PQ is NaN. */
  metrics: GraphDataView<'float32x2'>;
  /** Zero withholds the result: counts are zero and both metrics are NaN. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUObjectAgreementProps = {
  id?: string;
  /** Global, single-class reconciliation result. The reference rows need not be bound. */
  reconciliation: {
    prediction: {
      matchRows: GraphDataView<'uint32'>;
      /** (Completeness, correctness, IoU) in reconciliation row order. */
      metrics: GraphDataView<'float32x3'>;
      /** Zero masks the inactive prediction capacity on replay. */
      validity: GraphDataView<'uint32'>;
    };
    summary: {
      /** One row in order (matched, missing, extra), before applying the scoring threshold. */
      counts: GraphDataView<'uint32x3'>;
    };
    status: {complete: GPUStatusScalar};
  };
  /** One packed float32 threshold word from getGPUObjectAgreementParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUObjectAgreementOutput;
};

/**
 * Scores the supplied one-to-one reconciliation for a single class. Each prediction contributes
 * its pair's IoU once. A pair rejected by the scoring threshold adds one FP and one FN.
 *
 * Compile-time: prediction capacity and packed layouts. Per-frame: reconciliation outputs and
 * scoring threshold. An uncertified reconciliation, invalid threshold, out-of-range summary,
 * or disagreement between the summary and the count of readable matches with valid IoU clears
 * output.status.complete and withholds the scores.
 *
 * Scores refer to the supplied pairs. The caller is responsible for upstream matching and
 * class membership, including a reconciliation cutoff permissive enough for the desired score.
 * A certified empty class has zero counts and IoU sum and undefined PQ.
 */
export class GPUObjectAgreement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUObjectAgreementOutput;
  /** Score and publish nodes plus two levels and a finalize node per published reduction. */
  readonly estimatedCommandNodeCount = 11;
  private readonly inputs: ObjectAgreementInputs;

  constructor(props: GPUObjectAgreementProps) {
    const {
      id = OBJECT_AGREEMENT_ID,
      reconciliation,
      parameters,
      output
    } = captureConstructionFields(props, ['id', 'reconciliation', 'parameters', 'output']);
    this.id = id;
    validateRequirement(id, Boolean(reconciliation), 'reconciliation must supply the result ports');
    const {prediction, summary, status} = captureConstructionFields(reconciliation, [
      'prediction',
      'summary',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(prediction),
      'reconciliation.prediction must supply the feature ports'
    );
    validateRequirement(
      id,
      Boolean(summary),
      'reconciliation.summary must supply the global summary'
    );
    validateRequirement(
      id,
      Boolean(status),
      'reconciliation.status must supply the completeness certificate'
    );
    const {matchRows, metrics, validity} = captureConstructionFields(prediction, [
      'matchRows',
      'metrics',
      'validity'
    ]);
    const {counts: summaryCounts} = captureConstructionFields(summary, ['counts']);
    const {complete: sourceComplete} = captureConstructionFields(status, ['complete']);

    validateAgreementView(id, 'reconciliation.prediction.matchRows', matchRows, 'uint32');
    const capacity = matchRows.length;
    validateCapacity(
      id,
      'reconciliation.prediction.matchRows.length',
      capacity,
      0,
      GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT
    );
    validateAgreementView(id, 'reconciliation.prediction.metrics', metrics, 'float32x3', capacity);
    validateAgreementView(id, 'reconciliation.prediction.validity', validity, 'uint32', capacity);
    validateAgreementView(id, 'reconciliation.summary.counts', summaryCounts, 'uint32x3', 1);
    validateAgreementView(id, 'reconciliation.status.complete', sourceComplete, 'uint32', 1);
    validateAgreementView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH
    );
    this.inputs = Object.freeze({
      matchRows,
      overlap: metrics,
      validity,
      summaryCounts,
      sourceComplete,
      parameters
    });

    validateRequirement(id, Boolean(output), 'output must supply the caller-owned result views');
    const {
      counts,
      metrics: scores,
      status: outputStatus
    } = captureConstructionFields(output, ['counts', 'metrics', 'status']);
    validateRequirement(
      id,
      Boolean(outputStatus),
      'output.status must supply the caller-owned status view'
    );
    const capturedStatus = captureWritableStatusFields(id, outputStatus, ['complete']);
    validateAgreementView(id, 'output.counts', counts, 'uint32x3', 1);
    validateAgreementView(id, 'output.metrics', scores, 'float32x2', 1);
    validateAgreementView(id, 'output.status.complete', capturedStatus.complete, 'uint32', 1);
    this.output = Object.freeze({counts, metrics: scores, status: capturedStatus});

    const destinations = this.getDestinations();
    validateDisjointWritableViews(id, destinations, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, destinations, this.inputs);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const {matchRows, overlap, validity, ...publishInputs} = inputs;
    const capacity = matchRows.length;
    const limits = graph.device.limits;
    if (capacity === 0) {
      validateGraphViewsBelongToGraph(id, graph, [matchRows, overlap, validity]);
    }
    validateGraphChunkBindingRanges(graph, id, {
      ...publishInputs,
      ...(capacity > 0 ? {matchRows, overlap, validity} : {}),
      ...this.getDestinations()
    });
    validateMaximumCount(
      id,
      'storage binding count',
      capacity > 0 ? 8 : 6,
      limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    // The published scalar reduction uses 256 threads per workgroup and emits one row per group.
    if (capacity > 0) {
      const workgroupSize = 256;
      validateMaximumCount(
        id,
        'reduction workgroup size',
        workgroupSize,
        limits.maxComputeWorkgroupSizeX,
        'maxComputeWorkgroupSizeX'
      );
      validateMaximumCount(
        id,
        'reduction workgroup size',
        workgroupSize,
        limits.maxComputeInvocationsPerWorkgroup,
        'maxComputeInvocationsPerWorkgroup'
      );
      // The published reduction declares three workgroup arrays of four-byte words.
      validateMaximumCount(
        id,
        'reduction workgroup storage',
        workgroupSize * 3 * 4,
        limits.maxComputeWorkgroupStorageSize,
        'maxComputeWorkgroupStorageSize'
      );
      const scratchByteLength = Math.max(2, capacity) * 4;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'score scratch',
        scratchByteLength,
        'reduce prediction capacity'
      );
      validateMaximumCount(
        id,
        'score scratch byteLength',
        scratchByteLength,
        limits.maxBufferSize,
        'maxBufferSize'
      );
    }
    return createObjectAgreementNodes(graph, id, inputs, output);
  }

  private getDestinations() {
    const {counts, metrics, status} = this.output;
    return {
      'output.counts': counts,
      'output.metrics': metrics,
      'output.status.complete': status.complete
    };
  }
}
