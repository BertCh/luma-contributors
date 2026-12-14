// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUGeneratedGeometryStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  getVariationalLCSRankingBindings,
  MAXIMUM_RANKING_COMMAND_NODES,
  preflightVariationalLCSRanking
} from './ranking/variational-lcs-ranking-nodes';
import {
  captureVariationalLCSRanking,
  validateVariationalLCSRanking,
  type GPUVariationalLCSRanking
} from './ranking/variational-lcs-ranking-parameters';
import {getVariationalLCSCallerBindings, getVariationalLCSNodes} from './variational-lcs-nodes';
import {
  GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH,
  MAXIMUM_SEED_COUNT,
  MAXIMUM_TRACE_WORD_COUNT,
  resolveVariationalLCSSpatialContext,
  validateVariationalLCSGridShape,
  VARIATIONAL_LCS_ID
} from './variational-lcs-parameters';

export const VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'vertexCount',
  'requiredVertexCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'validity'
] as const;
export const VARIATIONAL_LCS_OPTIONAL_STATUS_FIELDS = ['complete', 'unresolvedCount'] as const;
export const VARIATIONAL_LCS_STATUS_FIELDS = [
  ...VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS,
  ...VARIATIONAL_LCS_OPTIONAL_STATUS_FIELDS
] as const;

/** Eigensystem, mask, offset init, trace, flags, two scatter passes, and three status passes. */
const MAXIMUM_LCS_LOCAL_COMMAND_NODES = 10;
/** The installed packed scans and reductions summarize 256 input rows per block at each level. */
const LCS_PACKED_PRIMITIVE_BLOCK_ROWS = 256;
/** A local scan plus a carry pass per level. */
const LCS_SCAN_COMMAND_ALLOWANCE_PER_LEVEL = 2;
/** One reduction pass per level and one final publication command per reduction. */
const LCS_REDUCTION_PUBLICATION_COMMAND_ALLOWANCE = 1;

/** One-row uint32 status views, rewritten on every submission. */
export type GPUVariationalHyperbolicLCSStatus = Required<
  Pick<
    GPUGeneratedGeometryStatusPort,
    Exclude<(typeof VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS)[number], 'validity'>
  >
> & {
  /** One if packed affine and tracing settings are usable, including for an empty seed set. */
  validity: GPUStatusScalar;
  /** One when settings are usable, every eligible trace finished, and all line records fit. */
  complete?: GPUGeneratedGeometryStatusPort['complete'];
  /** Number of seeds with at least one branch unable to advance in float32. */
  unresolvedCount?: GPUGeneratedGeometryStatusPort['unresolvedCount'];
};

/** Caller-owned raster diagnostics and compact candidate polylines. */
export type GPUVariationalHyperbolicLCSOutput = {
  /** One float32x2 per grid cell, [lambda1, lambda2], in ascending order. NaN for invalid stencils. */
  eigenvalues: GraphDataView<'float32x2'>;
  /** One float32x4 per grid cell, [xi1.x, xi1.y, xi2.x, xi2.y]. NaN for invalid or degenerate axes. */
  eigenvectors: GraphDataView<'float32x4'>;
  /** One uint32 per cell. One passes the positive-definite, distinct-stretch and normal ridge tests. */
  conditionMask: GraphDataView<'uint32'>;
  /** One uint32 per cell. One means the condition was evaluable, including a definite spectral rejection. */
  validity: GraphDataView<'uint32'>;
  lines: {
    /** Contiguous vertices in the planar seed frame, readable up to status.vertexCount. */
    positions: GraphDataView<'float32x2'>;
    /** One more row than sourceFeatureRows. Prefix [0, status.count] indexes positions. */
    offsets: GraphDataView<'uint32'>;
    /** Row in seeds for each retained line, in input order. Readable up to status.count. */
    sourceFeatureRows: GraphDataView<'uint32'>;
  };
  /**
   * Counts describe complete polyline records with at least two vertices. Required counts are
   * measured after bounded tracing, before output capacity. iterationCount is the
   * maximum number of accepted RK2 steps over all individual seed directions.
   * iterationLimitReached is one if any branch could take another step at its budget.
   * converged is one for valid settings when all branches finished with neither a budget nor a
   * numerical stop, independently of output overflow. approximation is one for valid settings.
   */
  status: GPUVariationalHyperbolicLCSStatus;
};

/** Properties for a regular, planar grid of sampled flow-map endpoints. */
export type GPUVariationalHyperbolicLCSProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Affine and pixel interpretation of the initial seed grid. */
  grid: GPURasterMetadata;
  /** Only uniform planar lengths are supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** GPULagrangianFlowMap-compatible final positions, one float32x2 per grid cell, row-major. */
  positions: GraphDataView<'float32x2'>;
  /** Optional flow-map validity. Both missing flags and nonfinite endpoints reject stencil samples. */
  validity?: GraphDataView<'uint32'>;
  /** Caller start points in the initial plane. Zero rows compute diagnostics only. */
  seeds: GraphDataView<'float32x2'>;
  /** Maximum accepted RK2 steps per seed and direction. Defaults to 64. */
  maximumIterations?: number;
  /** Packed using getGPUVariationalHyperbolicLCSParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUVariationalHyperbolicLCSOutput;
  /** Optional reference-tier ranking and deduplication of completed traces. */
  ranking?: GPUVariationalLCSRanking;
};

/**
 * Extracts candidate repelling strainlines of a supplied 2D flow map. A backward flow map
 * gives candidates attracting over the corresponding forward interval, at the backward start time.
 * Central differences form J = D(flow map), then C = transpose(J) * J in an orthonormal planar
 * frame. The two-cell halo of the normal ridge test is invalid. The finite-difference gradient
 * and Hessian of lambda2 approximate the strict pointwise tests of Farazmand and Haller (2012).
 * Positive-definite classification requires finite float32 eigenvalues and a representable
 * scaled determinant. A GPU that flushes subnormals can lose a smaller eigenvalue at extreme
 * stretch ratios even when the final eigenvalues would both be normal float32 values.
 *
 * A bounded midpoint step follows the smaller-eigenvalue direction with local sign alignment.
 * Every accepted endpoint and midpoint must satisfy the interpolated tests. Opposite branches
 * are joined at the seed; capacity retains a seed-ordered prefix of whole lines.
 *
 * Optional `ranking` takes completed traces before seed-ordered compaction, orders by descending
 * smallest sampled lambda2, and suppresses a curve when an earlier representative lies within
 * the configured distance at every normalized arc length, in either orientation. Zero tolerance
 * uses exact corner matching after ignoring certified redundant vertices. Equal scores are ordered
 * by ascending seed row. This reference path is limited to 128 seeds.
 *
 * Per-frame inputs are endpoint, validity, seed and parameter contents. Compile-time inputs
 * are dimensions, pixel interpretation, coordinate model, iteration budget, view shapes and
 * the presence of ranking.
 */
export class GPUVariationalHyperbolicLCS implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUVariationalHyperbolicLCSProps & {maximumIterations: number}>;
  /** Construction-time upper bound including the packed scan and reduction hierarchies. */
  readonly estimatedCommandNodeCount: number;
  private readonly views: readonly (readonly [string, GraphDataView])[];

  constructor(inputProps: GPUVariationalHyperbolicLCSProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'grid',
      'cellSizeMode',
      'positions',
      'validity',
      'seeds',
      'maximumIterations',
      'parameters',
      'output',
      'ranking'
    ]);
    const id = captured.id ?? VARIATIONAL_LCS_ID;
    const spatialContext = resolveVariationalLCSSpatialContext(id, captured.spatialContext);
    validateRequirement(id, captured.grid != null, 'grid must supply dimensions and an affine');
    const grid = snapshotRasterGrid(captured.grid);
    const maximumIterations = captured.maximumIterations ?? 64;
    const cellCount = validateVariationalLCSGridShape(
      id,
      grid,
      captured.cellSizeMode,
      maximumIterations
    );
    validateRequirement(
      id,
      captured.output != null,
      'output must supply raster diagnostics, lines and status'
    );
    const fields = captureConstructionFields(captured.output, [
      'eigenvalues',
      'eigenvectors',
      'conditionMask',
      'validity',
      'lines',
      'status'
    ]);
    validateRequirement(
      id,
      fields.lines != null,
      'output.lines must supply positions, offsets and sourceFeatureRows'
    );
    const lines = captureConstructionFields(fields.lines, [
      'positions',
      'offsets',
      'sourceFeatureRows'
    ]);
    validateRequirement(
      id,
      fields.status != null,
      'output.status must supply the ten scalar views'
    );
    validateStatusFields(
      id,
      fields.status,
      VARIATIONAL_LCS_STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; accepted fields are ${VARIATIONAL_LCS_STATUS_FIELDS.join(', ')}`
    );
    const status = captureConstructionFields(fields.status, VARIATIONAL_LCS_STATUS_FIELDS);
    const output = Object.freeze({...fields, lines, status});
    const ranking = captured.ranking && captureVariationalLCSRanking(id, captured.ranking);
    const props = Object.freeze({
      ...captured,
      spatialContext,
      grid,
      maximumIterations,
      output,
      ...(ranking ? {ranking} : {})
    });

    validateSinglePackedView(props.seeds, ['float32x2'], `${id} seeds`);
    const seedCount = props.seeds.length;
    validateCapacity(id, 'seeds length', seedCount, 0, MAXIMUM_SEED_COUNT);
    validateMaximumCount(
      id,
      'seeds length * (4 * maximumIterations + 4) trace words',
      seedCount * (4 * maximumIterations + 4),
      MAXIMUM_TRACE_WORD_COUNT
    );
    const levels =
      seedCount > 0
        ? Math.max(1, Math.ceil(Math.log(seedCount) / Math.log(LCS_PACKED_PRIMITIVE_BLOCK_ROWS)))
        : 0;
    const primitiveAllowance =
      seedCount > 0
        ? 2 * levels * LCS_SCAN_COMMAND_ALLOWANCE_PER_LEVEL +
          2 * (levels + LCS_REDUCTION_PUBLICATION_COMMAND_ALLOWANCE)
        : 0;
    this.estimatedCommandNodeCount =
      MAXIMUM_LCS_LOCAL_COMMAND_NODES +
      primitiveAllowance +
      (ranking ? MAXIMUM_RANKING_COMMAND_NODES : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    const inputViews = [
      ['positions', props.positions, 'float32x2', cellCount],
      ['parameters', props.parameters, 'float32', GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH],
      ...(props.validity ? [['validity', props.validity, 'uint32', cellCount] as const] : [])
    ] as const;
    const outputViews = [
      ['output.eigenvalues', output.eigenvalues, 'float32x2', cellCount],
      ['output.eigenvectors', output.eigenvectors, 'float32x4', cellCount],
      ['output.conditionMask', output.conditionMask, 'uint32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.lines.positions', lines.positions, 'float32x2', undefined],
      ['output.lines.sourceFeatureRows', lines.sourceFeatureRows, 'uint32', undefined],
      ['output.lines.offsets', lines.offsets, 'uint32', undefined],
      ...VARIATIONAL_LCS_REQUIRED_STATUS_FIELDS.map(
        name => [`output.status.${name}`, status[name], 'uint32', 1] as const
      ),
      ...VARIATIONAL_LCS_OPTIONAL_STATUS_FIELDS.flatMap(name => {
        const view = status[name];
        return view === undefined ? [] : [[`output.status.${name}`, view, 'uint32', 1] as const];
      })
    ] as const;
    for (const [name, view, format, length] of [...inputViews, ...outputViews]) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (length !== undefined) validateViewLength(id, name, view, length);
    }
    validateCapacity(
      id,
      'output.lines.sourceFeatureRows length',
      lines.sourceFeatureRows.length,
      0,
      MAXIMUM_SEED_COUNT
    );
    validateCapacity(
      id,
      'output.lines.positions length',
      lines.positions.length,
      0,
      MAXIMUM_TRACE_WORD_COUNT / 2
    );
    validateViewLength(
      id,
      'output.lines.offsets',
      lines.offsets,
      lines.sourceFeatureRows.length + 1
    );

    const rankingViews = ranking && validateVariationalLCSRanking(id, ranking, seedCount);
    const allInputs = [...inputViews, ...(rankingViews ? rankingViews.inputs : [])];
    const allOutputs = [...outputViews, ...(rankingViews ? rankingViews.outputs : [])];
    const rankingBindings = ranking
      ? Object.values(getVariationalLCSRankingBindings(props, ranking))
      : [];
    const dispatches = [
      ...Object.values(getVariationalLCSCallerBindings(props)),
      ...rankingBindings
    ].map(bindings => ({
      inputs: bindings.filter(binding => binding.access === 'read').map(binding => binding.view),
      outputs: bindings
        .filter(binding => binding.access === 'read_write')
        .map(binding => binding.view)
    }));
    validateRasterWritableDispatches(
      id,
      [props.seeds, ...allInputs.map(([, view]) => view)],
      allOutputs.map(([, view]) => view),
      dispatches
    );
    this.views = [
      ['seeds', props.seeds],
      ...[...allInputs, ...allOutputs].map(([name, view]) => [name, view] as const)
    ];
    this.id = id;
    this.props = props;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphViewsBelongToGraph(
      id,
      graph,
      this.views.map(([, view]) => view)
    );
    for (const [name, view] of this.views) {
      if (view.length > 0) {
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          4 * getViewElementOffset(view) + view.length * view.rowByteLength,
          'use a smaller packed view'
        );
      }
    }
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid cell count (derivative scratch)',
      props.grid.width * props.grid.height * 20,
      'use a smaller grid'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'seeds and maximumIterations (trace scratch)',
      props.seeds.length * (4 * props.maximumIterations + 4) * 4,
      'use fewer seeds or a smaller maximumIterations'
    );
    if (props.ranking) preflightVariationalLCSRanking(graph, id, props.seeds.length);
    return getVariationalLCSNodes(graph, id, props);
  }
}
