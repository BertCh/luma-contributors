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
import {
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatCodebookQueryNodes} from './splat-codebook-kernels';
import {
  SPLAT_CODEBOOK_QUERY_ID,
  getSplatCodebookWordCount,
  preflightSplatCodebook,
  snapshotSplatCodebookInputStatus,
  snapshotSplatCodebookStatus,
  validateSplatCodebookPorts,
  validateSplatCodebookRecord,
  validateSplatCodebookShape,
  validateSplatCodebookView,
  type GPUSplatCodebookShape,
  type GPUSplatCodebookStatus
} from './splat-codebook-parameters';
import {getSplatRayCodebookNodes} from './splat-ray-codebook-kernels';
import {
  getSplatCodebookRayInputs,
  snapshotSplatCodebookRayHits,
  snapshotSplatCodebookRayOutput,
  type GPUSplatCodebookRayHits,
  type GPUSplatCodebookRayOutput
} from './splat-ray-codebook-parameters';

const INPUT_STATUS_FIELDS = ['complete', 'inputIncomplete', 'approximation'] as const;

/** Status accompanying the codes, for example from GPUSplatCodebookEncode. */
export type GPUSplatCodebookQueryInputStatus = Pick<GPUSplatCodebookStatus, 'complete'> &
  Partial<Omit<GPUSplatCodebookStatus, 'complete'>>;

/** Caller-owned decoded retrieval evidence in original scene order. */
export type GPUSplatCodebookQueryOutput = {
  /** Float32 cosine in [-1, 1], or NaN where validity is zero. */
  scores: GraphDataView<'float32'>;
  /** One where a usable code and query yield a score. */
  validity: GraphDataView<'uint32'>;
  /** Opaque input IDs copied by scene row, including rows without scores. */
  sourceIds: GraphDataView<'uint32'>;
  /**
   * Complete certifies scores for all nonmissing codes, with a usable query and codebook
   * and no inherited loss. Approximation carries the encoder flag and defaults to one.
   */
  status: GPUSplatCodebookStatus;
  /** Optional results indexed by ray row. Supply together with the `rayHits` input. */
  rayHits?: GPUSplatCodebookRayOutput;
};

export type GPUSplatCodebookQueryProps = GPUSplatCodebookShape & {
  id?: string;
  /** Packed codes from GPUSplatCodebookEncode or an identically laid-out caller buffer. */
  codes: GraphDataView<'uint32'>;
  /** One packed float32 query in the codebook's feature basis. */
  query: GraphDataView<'float32'>;
  /** One caller-assigned uint32 identity per scene row. Any uint32 word is preserved. */
  sourceIds: GraphDataView<'uint32'>;
  /** Optional upstream code completeness, inherited loss and approximation. */
  inputStatus?: GPUSplatCodebookQueryInputStatus;
  /** Optional selected raycast hits. Their Gaussian rows must use the codebook's scene order. */
  rayHits?: GPUSplatCodebookRayHits;
  output: GPUSplatCodebookQueryOutput;
};

/**
 * Evaluates one query against a resident codebook in float32 with published GPUSimilaritySearch,
 * then gathers each valid codeword's score in scene order. A query or codeword must contain a
 * finite vector with at least one normal component. Missing codes give ordinary no-data.
 * Out-of-range codes and unusable codewords clear completeness and give no-data to affected rows.
 * The codebook must use the same row-to-code mapping as the encoder.
 * Optionally gathers those same scene scores by the row selected by each ray. The gathered
 * validity only describes score availability. A partial raycast may still supply a usable score
 * for its provisional hit, with the loss reported in the ray result's separate scalar status.
 *
 * Compile-time: id, rowCount, featureCount, codebookCount, ray count, view layouts and optional ports.
 * Per-frame: the contents of the code, codebook, source ID, query, selected hit and status views.
 */
export class GPUSplatCodebookQuery implements GPUCommandNodeProducer {
  readonly id: string;
  /** At most eight commands for the scene query and six for the optional ray gather. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: GPUSplatCodebookQueryProps & {id: string};
  private readonly graphViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(sourceProps: GPUSplatCodebookQueryProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'rowCount',
      'featureCount',
      'codebookCount',
      'codebook',
      'codes',
      'query',
      'sourceIds',
      'inputStatus',
      'rayHits',
      'output'
    ]);
    const id = props.id ?? SPLAT_CODEBOOK_QUERY_ID;
    this.id = id;
    const {rowCount, featureCount, codebook, codes, query, sourceIds} = props;
    validateSplatCodebookShape(id, props);
    validateSplatCodebookView(id, 'codes', codes, 'uint32', getSplatCodebookWordCount(rowCount));
    validateSplatCodebookView(id, 'query', query, 'float32', featureCount);
    validateSplatCodebookView(id, 'sourceIds', sourceIds, 'uint32', rowCount);

    const inputs: Record<string, GraphDataView | undefined> = {codebook, codes, query, sourceIds};
    const inputStatus = snapshotSplatCodebookInputStatus(
      id,
      props.inputStatus,
      INPUT_STATUS_FIELDS
    );
    for (const name of INPUT_STATUS_FIELDS) {
      inputs[`inputStatus.${name}`] = inputStatus?.[name];
    }
    validateSplatCodebookRecord(id, 'output', props.output);
    const outputFields = captureConstructionFields(props.output, [
      'scores',
      'validity',
      'sourceIds',
      'status',
      'rayHits'
    ]);
    const status = snapshotSplatCodebookStatus(id, outputFields.status);
    validateSplatCodebookView(id, 'output.scores', outputFields.scores, 'float32', rowCount);
    validateSplatCodebookView(id, 'output.validity', outputFields.validity, 'uint32', rowCount);
    validateSplatCodebookView(id, 'output.sourceIds', outputFields.sourceIds, 'uint32', rowCount);
    validateRequirement(
      id,
      (props.rayHits === undefined) === (outputFields.rayHits === undefined),
      'rayHits and output.rayHits must be supplied together'
    );
    const rayHits =
      props.rayHits === undefined ? undefined : snapshotSplatCodebookRayHits(id, props.rayHits);
    const sceneViews = validateSplatCodebookPorts(
      id,
      rayHits ? {...inputs, ...getSplatCodebookRayInputs(rayHits)} : inputs,
      {
        'output.scores': outputFields.scores,
        'output.validity': outputFields.validity,
        'output.sourceIds': outputFields.sourceIds
      },
      status
    );
    const rayOutput =
      rayHits && outputFields.rayHits !== undefined
        ? snapshotSplatCodebookRayOutput(
            id,
            outputFields.rayHits,
            rayHits.hitRows.length,
            sceneViews
          )
        : undefined;
    this.graphViews = rayOutput ? {...sceneViews, ...rayOutput.views} : sceneViews;
    this.plan = {
      ...props,
      id,
      inputStatus,
      rayHits,
      output: {...outputFields, status, rayHits: rayOutput?.output}
    };
    this.estimatedCommandNodeCount = 8 + (rayHits ? (rayHits.hitRows.length > 0 ? 6 : 2) : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    preflightSplatCodebook(graph, this.id, this.graphViews, this.plan.codebookCount);
    const {rayHits, output} = this.plan;
    const sceneNodes = getSplatCodebookQueryNodes(graph, this.plan);
    if (rayHits && output.rayHits) {
      sceneNodes.push(...getSplatRayCodebookNodes(graph, this.id, output, rayHits, output.rayHits));
    }
    return sceneNodes;
  }
}
