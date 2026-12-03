// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {MAXIMUM_BAYESIAN_CHANGE_ROW_COUNT} from '../../bayesian-change/bayesian-change-parameters';
import type {GPUBayesianChangeAccumulationOutput} from '../../bayesian-change/index';
import {validateSpatialJoinBindings} from '../../spatial-join/spatial-join-binding-preflight';
import {
  MAXIMUM_EPOCH_COUNT,
  MAXIMUM_OBSERVATION_COUNT,
  PRIMITIVE_WORKGROUP_SIZE
} from '../object-lineage-parameters';
import type {GPUObjectLineageOutput} from '../object-lineage-types';
import {createObjectHistoryNodes} from './object-history-nodes';
import {
  BAYESIAN_COMMAND_NODE_ALLOWANCE,
  EMPTY_HISTORY_STORAGE_BINDING_COUNT,
  HISTORY_COMMAND_NODE_ALLOWANCE,
  MAXIMUM_HISTORY_STORAGE_BINDING_COUNT,
  OBJECT_HISTORY_STATUS_FIELDS,
  OBJECT_LINEAGE_CHANGE_ID
} from './object-history-parameters';

export type GPUObjectLineageChangeOutput = {
  /** Concatenated lineage observation row for an observed slot, or 0xffffffff. */
  observationRows: GraphDataView<'uint32'>;
  /** Semantic label for the observed row, or 0xffffffff. */
  semanticLabels: GraphDataView<'uint32'>;
  /** Raw appearance likelihoods for the observed row, or [0, 0, 0] outside observed slots. */
  appearanceEvidence: GraphDataView<'float32x3'>;
  /** One GPU_OBJECT_LINEAGE_OBSERVATION code per slot. See the props for slot order. */
  observationStates: GraphDataView<'uint32'>;
  posterior: GPUBayesianChangeAccumulationOutput['posterior'];
  validity: GPUBayesianChangeAccumulationOutput['validity'];
  status: GPUBayesianChangeAccumulationOutput['status'] & {
    /** One unless lineage.status.complete is exactly 1. This also clears complete. */
    inputIncomplete: GraphDataView<'uint32'>;
  };
};

export type GPUObjectLineageChangeProps = {
  id?: string;
  /** Number of ordinal epochs in the source lineage, 1–64. */
  epochCount: number;
  /** Pass output from GPUObjectLineage declared earlier on the same command graph. */
  lineage: {
    history: Pick<GPUObjectLineageOutput['history'], 'objectIds' | 'observationRows' | 'epochs'>;
    status: Pick<GPUObjectLineageOutput['status'], 'complete'>;
  };
  /** Persistent IDs to query, in series order. A repeated ID requests another independent series. */
  objectIds: GraphDataView<'uint32'>;
  /** One [unchanged, disappearance, modification] prior per series, as in the Bayesian contributor. */
  priors: GraphDataView<'float32x3'>;
  /** One categorical key per lineage observation in original epoch/feature order. */
  semanticLabels: GraphDataView<'uint32'>;
  /** Per-observation likelihoods of the label, conditional on detection and each hypothesis. */
  semanticLikelihoods: GraphDataView<'float32x3'>;
  /** Per-observation detection probability multiplied by the conditional appearance likelihood. */
  appearanceEvidence: GraphDataView<'float32x3'>;
  /** Per-series probability of no detection (1 minus detection probability) under each hypothesis. */
  missedLikelihoods: GraphDataView<'float32x3'>;
  /** Series-major survey coverage. Zero is occluded/non-surveyed, nonzero is surveyed. */
  mask: GraphDataView<'uint32'>;
  /** Caller-owned destinations. Slot row = series row × epochCount + epoch. */
  output: GPUObjectLineageChangeOutput;
};

function validateRecord(id: string, path: string, value: unknown): void {
  validateRequirement(
    id,
    value != null && typeof value === 'object' && !Array.isArray(value),
    `${path} must be a record`
  );
}

/**
 * Joins live lineage history to selected object/epoch slots, then computes the Bayesian prefix
 * posterior. For each hypothesis, appearanceEvidence includes the detection probability times
 * the conditional appearance likelihood. The label factor is conditional on detection and
 * independent of appearance given the hypothesis and detection. A missing label (0xffffffff)
 * passes the appearance evidence through. Factors are in [0, 1]. When two positive factors
 * are multiplied, the float32 product must be normal (at least 2^-126) or the slot is invalid.
 * An occluded or pre-birth slot adds no evidence. A surveyed miss after birth uses the
 * caller-supplied complement of the detection probability.
 * Split and merge edges never copy evidence between series. Reappearance on a different lineage
 * ID starts its own series. An unknown ID invalidates all its slots.
 *
 * Compile-time: id, epochCount, view identities and shapes. Per-frame: all view contents.
 * Malformed likelihoods and products below the supported range invalidate their slot without
 * contributing to subsequent posteriors.
 * An incomplete lineage clears the output completeness certificate. Any posteriors still defined
 * in that case are provisional. The prior, posterior, validity and numerical approximation use
 * the GPUBayesianChangeAccumulation contract.
 */
export class GPUObjectLineageChange implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUObjectLineageChangeProps>;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(source: GPUObjectLineageChangeProps) {
    validateRecord(OBJECT_LINEAGE_CHANGE_ID, 'props', source);
    const fields = captureConstructionFields(source, [
      'id',
      'epochCount',
      'lineage',
      'objectIds',
      'priors',
      'semanticLabels',
      'semanticLikelihoods',
      'appearanceEvidence',
      'missedLikelihoods',
      'mask',
      'output'
    ]);
    const id = fields.id ?? OBJECT_LINEAGE_CHANGE_ID;
    const identity = {id, contributor: OBJECT_LINEAGE_CHANGE_ID};
    validateCapacity(id, 'epochCount', fields.epochCount, 1, MAXIMUM_EPOCH_COUNT);
    validateRecord(id, 'lineage', fields.lineage);
    const lineageFields = captureConstructionFields(fields.lineage, ['history', 'status']);
    validateRecord(id, 'lineage.history', lineageFields.history);
    validateRecord(id, 'lineage.status', lineageFields.status);
    const history = captureConstructionFields(lineageFields.history, [
      'objectIds',
      'observationRows',
      'epochs'
    ]);
    const lineageStatus = captureConstructionFields(lineageFields.status, ['complete']);
    const lineage = Object.freeze({history, status: lineageStatus});

    validateRecord(id, 'output', fields.output);
    const outputFields = captureConstructionFields(fields.output, [
      'observationRows',
      'semanticLabels',
      'appearanceEvidence',
      'observationStates',
      'posterior',
      'validity',
      'status'
    ]);
    validateRecord(id, 'output.status', outputFields.status);
    const status = captureWritableStatusFields(
      identity,
      outputFields.status,
      OBJECT_HISTORY_STATUS_FIELDS
    );
    const output = Object.freeze({...outputFields, status});

    const validateColumn = (
      name: string,
      view: GraphDataView,
      format: 'uint32' | 'float32x3' | 'float32x4',
      length?: number
    ) => {
      validateSinglePackedView(view, [format], identity, name);
      if (length !== undefined) validateViewLength(id, name, view, length);
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    };

    validateColumn('lineage.history.objectIds', history.objectIds, 'uint32');
    const observationCount = history.objectIds.length;
    validateMaximumCount(
      id,
      'lineage.history.objectIds.length',
      observationCount,
      MAXIMUM_OBSERVATION_COUNT
    );
    validateColumn(
      'lineage.history.observationRows',
      history.observationRows,
      'uint32',
      observationCount
    );
    validateColumn('lineage.history.epochs', history.epochs, 'uint32', observationCount);
    validateColumn('lineage.status.complete', lineageStatus.complete, 'uint32', 1);

    validateColumn('objectIds', fields.objectIds, 'uint32');
    const objectCount = fields.objectIds.length;
    const rowCount = objectCount * fields.epochCount;
    validateMaximumCount(
      id,
      'objectIds.length × epochCount',
      rowCount,
      MAXIMUM_BAYESIAN_CHANGE_ROW_COUNT
    );
    validateColumn('priors', fields.priors, 'float32x3', objectCount);
    validateColumn('missedLikelihoods', fields.missedLikelihoods, 'float32x3', objectCount);
    validateColumn('mask', fields.mask, 'uint32', rowCount);
    validateColumn('semanticLabels', fields.semanticLabels, 'uint32', observationCount);
    validateColumn('semanticLikelihoods', fields.semanticLikelihoods, 'float32x3', observationCount);
    validateColumn('appearanceEvidence', fields.appearanceEvidence, 'float32x3', observationCount);
    validateColumn('output.observationRows', output.observationRows, 'uint32', rowCount);
    validateColumn('output.semanticLabels', output.semanticLabels, 'uint32', rowCount);
    validateColumn('output.appearanceEvidence', output.appearanceEvidence, 'float32x3', rowCount);
    validateColumn('output.observationStates', output.observationStates, 'uint32', rowCount);
    validateColumn('output.posterior', output.posterior, 'float32x4', rowCount);
    validateColumn('output.validity', output.validity, 'uint32', rowCount);
    for (const name of OBJECT_HISTORY_STATUS_FIELDS) {
      validateColumn(`output.status.${name}`, status[name], 'uint32', 1);
    }

    const inputs = {
      'lineage.history.objectIds': history.objectIds,
      'lineage.history.observationRows': history.observationRows,
      'lineage.history.epochs': history.epochs,
      'lineage.status.complete': lineageStatus.complete,
      objectIds: fields.objectIds,
      priors: fields.priors,
      missedLikelihoods: fields.missedLikelihoods,
      mask: fields.mask,
      semanticLabels: fields.semanticLabels,
      semanticLikelihoods: fields.semanticLikelihoods,
      appearanceEvidence: fields.appearanceEvidence
    };
    const gatheredOutputs = {
      'output.semanticLabels': output.semanticLabels,
      'output.appearanceEvidence': output.appearanceEvidence
    };
    const statusOutputs = {
      'output.status.invalidCount': status.invalidCount,
      'output.status.approximation': status.approximation,
      'output.status.complete': status.complete,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    const outputs = {
      ...gatheredOutputs,
      'output.observationRows': output.observationRows,
      'output.observationStates': output.observationStates,
      'output.posterior': output.posterior,
      'output.validity': output.validity,
      ...statusOutputs
    };
    const activeOutputs = rowCount === 0 ? statusOutputs : outputs;
    const activeInputs = rowCount === 0
      ? {'lineage.status.complete': lineageStatus.complete}
      : inputs;
    validateGraphOutputsDisjointFromInputs(id, activeOutputs, activeInputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (rowCount === 0) {
      validateDisjointWritableViews(id, statusOutputs, {strictAlignedBindings: true});
    } else {
      validateGraphOutputsDisjointFromInputs(id, gatheredOutputs, {
        'output.observationRows': output.observationRows
      });
      // Lookup, Bayesian posterior/status, and the combined certificate write in separate passes.
      const writableGroups = [
        {
          'output.observationRows': output.observationRows,
          'output.observationStates': output.observationStates
        },
        {'output.posterior': output.posterior, 'output.validity': output.validity},
        {
          'output.status.invalidCount': status.invalidCount,
          'output.status.approximation': status.approximation
        },
        {
          'output.status.complete': status.complete,
          'output.status.inputIncomplete': status.inputIncomplete
        }
      ];
      for (const group of writableGroups) {
        validateDisjointWritableViews(id, group, {strictAlignedBindings: true});
      }
    }
    validateWritableImportHandles(id, activeOutputs, activeInputs);

    this.id = id;
    this.props = Object.freeze({...fields, lineage, output});
    this.views = Object.freeze({...inputs, ...outputs});
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 1 : HISTORY_COMMAND_NODE_ALLOWANCE + BAYESIAN_COMMAND_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, views} = this;
    const rowCount = props.mask.length;
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateMaximumCount(
      id,
      'storage bindings per pass',
      rowCount === 0 ? EMPTY_HISTORY_STORAGE_BINDING_COUNT : MAXIMUM_HISTORY_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device.limits.maxStorageBuffersPerShaderStage'
    );
    if (rowCount > 0) {
      validateMaximumCount(
        id,
        'gather and scan workgroup size',
        PRIMITIVE_WORKGROUP_SIZE,
        Math.min(
          graph.device.limits.maxComputeWorkgroupSizeX,
          graph.device.limits.maxComputeInvocationsPerWorkgroup
        ),
        'device compute workgroup limits'
      );
    }
    const activeViews = Object.fromEntries(Object.entries(views).filter(([name, view]) =>
      rowCount === 0
        ? name === 'lineage.status.complete' || name.startsWith('output.status.')
        : view.length > 0
    ));
    validateSpatialJoinBindings(
      graph,
      id,
      activeViews,
      rowCount === 0 ? {} : {
        'history key scratch': props.lineage.history.objectIds.length * Uint32Array.BYTES_PER_ELEMENT,
        'Bayesian likelihood scratch': rowCount * 3 * Float32Array.BYTES_PER_ELEMENT
      }
    );
    return createObjectHistoryNodes(graph, id, props);
  }
}
