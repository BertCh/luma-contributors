// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import type {GPUSplatFeatureLiftingOutput} from '../gpu-splat-feature-lifting';
import {getSplatCodebookEncodeNodes} from './splat-codebook-kernels';
import {
  SPLAT_CODEBOOK_ENCODE_ID,
  getSplatCodebookWordCount,
  preflightSplatCodebook,
  snapshotSplatCodebookInputStatus,
  snapshotSplatCodebookStatus,
  validateSplatCodebookFeatureWords,
  validateSplatCodebookPorts,
  validateSplatCodebookRecord,
  validateSplatCodebookShape,
  validateSplatCodebookView,
  type GPUSplatCodebookShape,
  type GPUSplatCodebookStatus
} from './splat-codebook-parameters';

const INPUT_STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'precisionCullCount',
  'inputIncomplete',
  'approximation'
] as const;

/** Completeness and optional loss evidence, compatible with GPUSplatFeatureLifting output. */
export type GPUSplatCodebookEncodeInputStatus = Pick<
  GPUSplatFeatureLiftingOutput['status'],
  'complete'
> &
  Partial<Omit<GPUSplatFeatureLiftingOutput['status'], 'complete'>>;

/** Caller-owned code storage in original scene order. */
export type GPUSplatCodebookEncodeOutput = {
  /**
   * Exactly ceil(rowCount / 2) uint32 words. Even scene rows use bits 0–15 and odd rows
   * use bits 16–31. The missing index and the unused odd half-word are both 0xffff.
   */
  codes: GraphDataView<'uint32'>;
  /**
   * Complete certifies assignment of the eligible features using the supplied codebook.
   * It clears on invalid codebook rows, an unresolved assignment or inherited loss.
   * Approximation is one because codebook assignment replaces the original vector.
   */
  status: GPUSplatCodebookStatus;
};

export type GPUSplatCodebookEncodeProps = GPUSplatCodebookShape & {
  id?: string;
  /** Packed row-major features, for example GPUSplatFeatureLifting's output.mean. */
  features: GraphDataView<'float32'>;
  /** Optional scene mask. Nonzero keeps the scene row. */
  mask?: GraphDataView<'uint32'>;
  /** Optional feature validity in scene order, such as GPUSplatFeatureLifting output.validity. */
  validity?: GraphDataView<'uint32'>;
  /**
   * Optional visibility weight, such as GPUSplatFeatureLifting output.weightSum.
   * A positive finite weight admits the row.
   */
  weightSum?: GraphDataView<'float32'>;
  /** Optional certificate and loss evidence for the supplied feature rows. */
  inputStatus?: GPUSplatCodebookEncodeInputStatus;
  output: GPUSplatCodebookEncodeOutput;
};

/**
 * Assigns each eligible Gaussian to the codeword of greatest float32 cosine similarity, using
 * published GPUSimilaritySearch. Ties at float32 precision choose the smallest codebook row.
 * Masked, unseen, zero-validity, nonfinite, zero and entirely subnormal features are no-data.
 * Invalid codewords are excluded from the search; an incomplete stage retains usable codes.
 * The original feature matrix and scene row order are preserved.
 *
 * Compile-time: id, rowCount, featureCount, codebookCount, all view layouts and optional ports.
 * Per-frame: the contents of the feature, codebook, mask, validity, visibility and status views.
 */
export class GPUSplatCodebookEncode implements GPUCommandNodeProducer {
  readonly id: string;
  /** One bounded search with three upstream commands, plus five analysis commands. */
  readonly estimatedCommandNodeCount = 8;
  private readonly plan: GPUSplatCodebookEncodeProps & {id: string};
  private readonly graphViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(sourceProps: GPUSplatCodebookEncodeProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'rowCount',
      'featureCount',
      'codebookCount',
      'codebook',
      'features',
      'mask',
      'validity',
      'weightSum',
      'inputStatus',
      'output'
    ]);
    const id = props.id ?? SPLAT_CODEBOOK_ENCODE_ID;
    this.id = id;
    const {rowCount, featureCount, codebook, features, mask, validity, weightSum} = props;
    validateSplatCodebookShape(id, props);
    validateSplatCodebookFeatureWords(id, rowCount, featureCount);
    validateSplatCodebookView(id, 'features', features, 'float32', rowCount * featureCount);
    if (mask !== undefined) {
      validateSplatCodebookView(id, 'mask', mask, 'uint32', rowCount);
    }
    if (validity !== undefined) {
      validateSplatCodebookView(id, 'validity', validity, 'uint32', rowCount);
    }
    if (weightSum !== undefined) {
      validateSplatCodebookView(id, 'weightSum', weightSum, 'float32', rowCount);
    }

    const inputs: Record<string, GraphDataView | undefined> = {
      codebook,
      features,
      mask,
      validity,
      weightSum
    };
    const inputStatus = snapshotSplatCodebookInputStatus(
      id,
      props.inputStatus,
      INPUT_STATUS_FIELDS
    );
    for (const name of INPUT_STATUS_FIELDS) {
      inputs[`inputStatus.${name}`] = inputStatus?.[name];
    }
    validateSplatCodebookRecord(id, 'output', props.output);
    const suppliedOutput = captureConstructionFields(props.output, ['codes', 'status']);
    const status = snapshotSplatCodebookStatus(id, suppliedOutput.status);
    const {codes} = suppliedOutput;
    validateSplatCodebookView(
      id,
      'output.codes',
      codes,
      'uint32',
      getSplatCodebookWordCount(rowCount)
    );
    this.graphViews = validateSplatCodebookPorts(id, inputs, {'output.codes': codes}, status);
    this.plan = {...props, id, inputStatus, output: {codes, status}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    preflightSplatCodebook(
      graph,
      this.id,
      this.graphViews,
      Math.max(this.plan.rowCount, this.plan.codebookCount)
    );
    return getSplatCodebookEncodeNodes(graph, this.plan);
  }
}
