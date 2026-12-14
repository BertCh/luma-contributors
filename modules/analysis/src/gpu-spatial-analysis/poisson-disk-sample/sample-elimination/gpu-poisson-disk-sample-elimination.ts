// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialOutputViews} from '../../spatial-clustering/spatial-output-validation';
import {POISSON_STATUS_FIELDS, validatePoissonStatusFields} from '../gpu-poisson-disk-sample';
import {POISSON_MAXIMUM_CELL_COUNT} from '../poisson-disk-sample-parameters';
import {SAMPLE_ELIMINATION_SCORE_WORD_COUNT} from './sample-elimination-kernels';
import {getSampleEliminationNodes} from './sample-elimination-nodes';
import {
  POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT,
  POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH,
  resolveSampleEliminationSettings,
  SAMPLE_ELIMINATION_ID
} from './sample-elimination-parameters';

const ELIMINATION_CARDINALITY_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;
const ELIMINATION_PROGRESS_FIELDS = [
  'unresolvedCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

/**
 * Each field is one uint32 row.
 * - requiredCount is the retained count before capacity clipping; count is the published length.
 * - overflow indicates capacity clipping, even if a budget exit left extra survivors.
 * - complete certifies that the full requested count was computed and published.
 * - unresolvedCount is the absolute difference between the retained and requested counts.
 * - iterationCount is the number of weighted removals performed.
 * - converged indicates that the internal count equals the request with usable parameters.
 * - iterationLimitReached indicates usable parameters and a remaining surplus.
 * - approximation is one for the greedy spacing objective.
 */
export type GPUPoissonDiskSampleEliminationStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof POISSON_STATUS_FIELDS)[number]>
>;

/** Caller-owned compact outputs in ascending candidate row order. */
export type GPUPoissonDiskSampleEliminationOutput = {
  /** Original zero-based row indices in candidatePositions. */
  ids: GraphDataView<'uint32'>;
  /** Original x/y values. The row capacity must match ids. */
  positions: GraphDataView<'float32x2'>;
  status: GPUPoissonDiskSampleEliminationStatus;
};

export type GPUPoissonDiskSampleEliminationProps = {
  /** Graph node and scratch prefix. Defaults to 'poisson-disk-sample-elimination'. */
  id?: string;
  /** Euclidean planar coordinates only. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Packed planar x/y rows. Rows with a nonfinite axis are excluded. */
  candidatePositions: GraphDataView<'float32x2'>;
  /** Area represented by the candidates, in squared native units. */
  domainArea: number;
  /** Desired survivor count before output clipping. Zero selects the empty set. */
  sampleCount: number;
  /** Maximum weighted removals. Defaults to the largest possible surplus for the input shape. */
  maximumIterations?: number;
  /** Initial uint32 seed for exact score ties. Defaults to 0. */
  seed?: number;
  /** Optional resident packed seed and domain area. It takes precedence over the defaults. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUPoissonDiskSampleEliminationOutput;
};

/**
 * Reference-tier planar weighted sample elimination (Yuksel 2015, equations 1–2 and 4–5).
 * Each round removes the highest current crowding score. Ties remove the largest Philox
 * priority, then the largest original row index. The bounded dense route supports 128
 * candidates. Prefer the CPU twin when candidates already reside on the CPU.
 *
 * With too few eligible rows, publishes all of them and reports the deficit. At an iteration
 * limit, publishes the survivors with the surplus still present. A malformed resident area
 * publishes an empty, incomplete result. Only the compact prefix is written. The spacing
 * objective depends on input coverage and weights; exact cardinality is the certificate.
 * Scores preserve all bits of each computed pair weight. The float32 distance and weight
 * evaluation can merge near ties or round weights close to the cutoff to zero.
 *
 * Compile-time: id, spatialContext, sampleCount, maximumIterations, view shapes and bindings,
 * and domainArea/seed defaults. Per-frame: candidate coordinates and resident parameters.
 */
export class GPUPoissonDiskSampleElimination implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly candidatePositions: GraphDataView<'float32x2'>;
  private readonly settings: ReturnType<typeof resolveSampleEliminationSettings>;
  private readonly parameters?: GraphDataView<'uint32'>;
  private readonly roundCount: number;
  private readonly output: GPUPoissonDiskSampleEliminationOutput;

  constructor(props: GPUPoissonDiskSampleEliminationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'candidatePositions',
      'domainArea',
      'sampleCount',
      'maximumIterations',
      'seed',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? SAMPLE_ELIMINATION_ID;
    this.id = id;
    const maximum = POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT;
    this.settings = resolveSampleEliminationSettings(id, captured, maximum);
    this.spatialContext = this.settings.spatialContext;
    const identity = {id, contributor: 'GPUPoissonDiskSampleElimination'};
    this.candidatePositions = captured.candidatePositions;
    this.parameters = captured.parameters;
    validateSinglePackedView(
      this.candidatePositions,
      ['float32x2'],
      identity,
      'candidatePositions'
    );
    validateCapacity(id, 'candidatePositions rows', this.candidatePositions.length, 0, maximum);
    if (this.parameters !== undefined) {
      validateSinglePackedView(this.parameters, ['uint32'], identity, 'parameters');
      validateViewLength(
        id,
        'parameters',
        this.parameters,
        POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH
      );
    }

    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must contain positions, ids and status'
    );
    const output = captureConstructionFields(captured.output, ['ids', 'positions', 'status']);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must contain the named uint32 scalars'
    );
    validatePoissonStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, POISSON_STATUS_FIELDS);
    this.output = Object.freeze({...output, status});
    validateSinglePackedView(output.ids, ['uint32'], identity, 'output.ids');
    validateCapacity(id, 'output.ids capacity', output.ids.length, 0, POISSON_MAXIMUM_CELL_COUNT);
    validateSinglePackedView(output.positions, ['float32x2'], identity, 'output.positions');
    validateViewLength(
      id,
      'output.positions',
      output.positions,
      output.ids.length,
      'output.ids capacity'
    );
    for (const field of POISSON_STATUS_FIELDS) {
      validateSinglePackedView(status[field], ['uint32'], identity, `output.status.${field}`);
      validateViewLength(id, `output.status.${field}`, status[field], 1);
    }
    const outputs = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputs, this.getInputViews());
    validateSpatialOutputViews(id, outputs, [
      [output.ids, output.positions],
      ELIMINATION_CARDINALITY_FIELDS.map(field => status[field]),
      ELIMINATION_PROGRESS_FIELDS.map(field => status[field])
    ]);

    const maximumSurplus = Math.max(0, this.candidatePositions.length - this.settings.sampleCount);
    this.roundCount =
      this.settings.sampleCount === 0
        ? 0
        : Math.min(maximumSurplus, this.settings.maximumIterations ?? maximumSurplus);
    // Seven fixed kernels and up to six nodes for a single-block reduction and scan.
    this.estimatedCommandNodeCount = 13 + 2 * this.roundCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, candidatePositions, roundCount, output} = this;
    const views = {...this.getInputViews(), ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    const readsCandidates = candidatePositions.length > 0 && this.settings.sampleCount > 0;
    const writesSamples = readsCandidates && output.ids.length > 0;
    validateGraphChunkBindingRanges(graph, id, {
      ...views,
      candidatePositions: readsCandidates ? candidatePositions : undefined,
      'output.ids': writesSamples ? output.ids : undefined,
      'output.positions': writesSamples ? output.positions : undefined
    });
    if (roundCount > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'candidatePositions pair weight matrix',
        candidatePositions.length ** 2 * Uint32Array.BYTES_PER_ELEMENT,
        'reduce candidatePositions rows'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'candidatePositions elimination scores',
        candidatePositions.length *
          SAMPLE_ELIMINATION_SCORE_WORD_COUNT *
          Uint32Array.BYTES_PER_ELEMENT,
        'reduce candidatePositions rows'
      );
    }
    return getSampleEliminationNodes(graph, {
      id,
      candidatePositions,
      parameters: this.parameters,
      output: this.output,
      roundCount,
      domainArea: this.settings.domainArea,
      sampleCount: this.settings.sampleCount,
      seed: this.settings.seed
    });
  }

  private getInputViews() {
    return {candidatePositions: this.candidatePositions, parameters: this.parameters};
  }

  private getOutputViews() {
    const {ids, positions, status} = this.output;
    return {
      'output.ids': ids,
      'output.positions': positions,
      ...Object.fromEntries(
        POISSON_STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])
      )
    };
  }
}
