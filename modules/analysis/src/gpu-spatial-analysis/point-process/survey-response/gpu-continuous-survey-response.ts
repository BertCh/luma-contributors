// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCompactOutput,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialOutputViews} from '../../spatial-clustering/spatial-output-validation';
import {validatePointProcessView} from '../point-process-utils';
import {
  CONTINUOUS_SURVEY_RESPONSE_ID,
  SURVEY_RESPONSE_STATUS_FIELDS,
  type SurveyResponseStatusField,
  validateSurveyResponseShape
} from './continuous-survey-response-layout';
import {createContinuousSurveyResponseNodes} from './continuous-survey-response-nodes';

export type GPUContinuousSurveyResponseOutput = {
  /** Linear input slots in primary-first draw order. Unwritten slots contain 0xffffffff. */
  sourceRows: GraphDataView<'uint32'>;
  /** Dense stratum of each selected random site. Legacy and unwritten rows contain 0xffffffff. */
  strata: GraphDataView<'uint32'>;
  /** Supplied finite-frame probabilities. NaN for unavailable, truncated, legacy or unwritten rows. */
  inclusionProbabilities: GraphDataView<'float32'>;
  status: Record<SurveyResponseStatusField, GPUStatusScalar>;
};

export type GPUContinuousSurveyResponseProps = {
  id?: string;
  /** Number of sampler waves, including the primary. */
  waves: number;
  /** Fixed input slots per wave, as declared on GPUContinuousSpatialSample. */
  capacity: number;
  /** Dense random-site stratum IDs range from zero through stratumCount - 1. */
  stratumCount: number;
  /** Unmodified GPUContinuousSpatialSample output.provenance, in wave-major order. */
  provenance: GraphDataView<'uint32x4'>;
  /** Unmodified GPUContinuousSpatialSample output.status. */
  waveStatus: GraphDataView<'uint32x4'>;
  strata: GraphDataView<'uint32'>;
  /** One uint32 per input slot. Nonzero marks a responding random site. */
  mask: GraphDataView<'uint32'>;
  /** Stable finite-unit IDs within stratum. The value 0xffffffff is reserved for missing IDs. */
  frameIds?: GraphDataView<'uint32'>;
  /**
   * Optional marginal inclusion probability of each finite unit under the complete response design,
   * including reserve exhaustion. Repeat it at every occurrence of that unit. Requires frameIds.
   * Unknown or unusable probabilities publish NaN. Continuous intensity weights are separate.
   */
  inclusionProbabilities?: GraphDataView<'float32'>;
  output: GPUContinuousSurveyResponseOutput;
};

/**
 * Ordered response-dependent substitution over the waves of GPUContinuousSpatialSample.
 * Preserve responding primary sites and primary legacy rows, then visit reserves in the original
 * wave/slot order. Fill each stratum only up to its primary random count. The output source rows
 * retain all original geometry and provenance by index. With finite identities, a duplicate
 * random unit in the primary wave makes the input incomplete, and a reserve occurrence of an
 * already selected unit is skipped.
 *
 * Status scalars are rewritten on every execution. count is the stored prefix, requiredCount
 * is its size before storage truncation, and overflow reports that truncation. unresolvedCount
 * counts unfilled primary random slots after the usable wave prefix. inputIncomplete marks a
 * flagged or malformed wave, invalid live role, stratum or finite ID, or duplicate primary unit.
 * An unusable primary publishes no rows or counts. An unusable reserve stops the ordered scan
 * and keeps the rows already selected. If any quota remains unfilled at that point, the result
 * withholds probabilities. complete certifies usable input, filled quotas and enough output
 * storage. Probability availability is checked separately.
 *
 * Reference tier: at most 1024 combined wave slots and 64 strata. Compile-time: shapes and
 * optional input presence. Per-frame: contents of all views. This operator reads no coordinates.
 */
export class GPUContinuousSurveyResponse implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUContinuousSurveyResponseProps>;

  constructor(inputProps: GPUContinuousSurveyResponseProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'waves',
      'capacity',
      'stratumCount',
      'provenance',
      'waveStatus',
      'strata',
      'mask',
      'frameIds',
      'inclusionProbabilities',
      'output'
    ]);
    const id = captured.id ?? CONTINUOUS_SURVEY_RESPONSE_ID;
    const output = captureConstructionFields(captured.output, [
      'sourceRows',
      'strata',
      'inclusionProbabilities',
      'status'
    ]);
    const status = captureWritableStatusFields(id, output.status, SURVEY_RESPONSE_STATUS_FIELDS);
    const props = Object.freeze({...captured, output: Object.freeze({...output, status})});
    validateCompactOutput(id, {ids: output.sourceRows, status});
    const outputCapacity = output.sourceRows.length;
    validateSurveyResponseShape(
      id,
      {...props, outputCapacity},
      props.frameIds !== undefined,
      props.inclusionProbabilities !== undefined,
      'gpu'
    );
    const rowCount = props.waves * props.capacity;
    validatePointProcessView(id, 'provenance', props.provenance, ['uint32x4'], rowCount);
    validatePointProcessView(id, 'waveStatus', props.waveStatus, ['uint32x4'], props.waves);
    validatePointProcessView(id, 'strata', props.strata, ['uint32'], rowCount);
    validatePointProcessView(id, 'mask', props.mask, ['uint32'], rowCount);
    if (props.frameIds !== undefined) {
      validatePointProcessView(id, 'frameIds', props.frameIds, ['uint32'], rowCount);
    }
    if (props.inclusionProbabilities !== undefined) {
      validatePointProcessView(
        id,
        'inclusionProbabilities',
        props.inclusionProbabilities,
        ['float32'],
        rowCount
      );
    }
    validatePointProcessView(id, 'output.strata', output.strata, ['uint32'], outputCapacity);
    validatePointProcessView(
      id,
      'output.inclusionProbabilities',
      output.inclusionProbabilities,
      ['float32'],
      outputCapacity
    );
    for (const field of SURVEY_RESPONSE_STATUS_FIELDS) {
      validatePointProcessView(id, `output.status.${field}`, status[field], ['uint32'], 1);
    }
    const outputs = {
      'output.sourceRows': output.sourceRows,
      'output.strata': output.strata,
      'output.inclusionProbabilities': output.inclusionProbabilities,
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow,
      'output.status.complete': status.complete,
      'output.status.unresolvedCount': status.unresolvedCount,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, getSurveyResponseInputs(props));
    validateSpatialOutputViews(id, outputs, [
      [output.sourceRows],
      {read: [output.sourceRows], write: [output.strata, output.inclusionProbabilities]},
      Object.values(status)
    ]);
    this.id = id;
    this.props = props;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const views = {
      ...getSurveyResponseInputs(props),
      sourceRows: props.output.sourceRows,
      selectedStrata: props.output.strata,
      selectedProbabilities: props.output.inclusionProbabilities,
      ...props.output.status
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'selection status scratch',
      SURVEY_RESPONSE_STATUS_FIELDS.length * Uint32Array.BYTES_PER_ELEMENT,
      'requires one uint32 per named status field'
    );
    return createContinuousSurveyResponseNodes(graph, id, props);
  }
}

function getSurveyResponseInputs(props: GPUContinuousSurveyResponseProps) {
  return {
    provenance: props.provenance,
    waveStatus: props.waveStatus,
    strata: props.strata,
    mask: props.mask,
    frameIds: props.frameIds,
    inclusionProbabilities: props.inclusionProbabilities
  };
}
