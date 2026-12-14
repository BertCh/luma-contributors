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
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {
  getPoissonSampleLayout,
  POISSON_DEFAULT_ATTEMPTS_PER_ROUND,
  POISSON_MAXIMUM_ATTEMPTS_PER_ROUND,
  POISSON_MAXIMUM_CELL_COUNT,
  POISSON_MAXIMUM_PHASE_COUNT,
  POISSON_MAXIMUM_ROUNDS,
  POISSON_PHASE_STRIDE,
  POISSON_RASTER_PARAMETER_LENGTH,
  POISSON_SEED_PARAMETER_LENGTH,
  type GPUPoissonDiskSampleDomain,
  type PoissonSampleLayout
} from './poisson-disk-sample-parameters';
import {
  getPoissonReductionDispatchShapes,
  getPoissonSampleNodes,
  POISSON_SCAN_NODE_ALLOWANCE
} from './poisson-disk-sample-nodes';

const CARDINALITY_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;
const PROGRESS_FIELDS = [
  'unresolvedCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;
export const POISSON_STATUS_FIELDS = [...CARDINALITY_FIELDS, ...PROGRESS_FIELDS] as const;

/** Checks even non-enumerable or inherited ports without invoking their getters. @internal */
export function validatePoissonStatusFields(id: string, status: object): void {
  for (
    let owner: object | null = status;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const field of Reflect.ownKeys(owner)) {
      if (owner !== status && field === 'constructor') continue;
      validateRequirement(
        id,
        POISSON_STATUS_FIELDS.some(supported => supported === field),
        `output.status.${String(field)} is unsupported; allowed fields are ${POISSON_STATUS_FIELDS.join(', ')}`
      );
    }
  }
}

/**
 * One uint32 row per field. Required count includes every sampled point before truncation.
 * Unresolved count is the number of enabled sampling cells with an uncovered probe.
 * Converged and iterationLimitReached describe the internal sample. Complete also requires no overflow.
 * Approximation is one because the coverage certificate allows a documented spatial tolerance.
 */
export type GPUPoissonDiskSampleStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof POISSON_STATUS_FIELDS)[number]>
>;

/** Caller-owned compact point output, ordered by row-major sampling cell ID. */
export type GPUPoissonDiskSampleOutput = Pick<GPUCompactOutput, 'ids'> & {
  /** Packed x/y coordinates, with the same capacity as ids. */
  positions: GraphDataView<'float32x2'>;
  /** Every field is rewritten on each encoding. */
  status: GPUPoissonDiskSampleStatus;
};

export type GPUPoissonDiskSampleProps = {
  /** Graph node and scratch prefix. Defaults to 'poisson-disk-sample'. */
  id?: string;
  /** Euclidean planar coordinates only. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  domain: GPUPoissonDiskSampleDomain;
  /** Minimum Euclidean separation, in coordinate units. This determines the grid shape. */
  radius: number;
  /** Fixed number of randomized dart attempts per enabled, unoccupied cell and round. Default 8. */
  attemptsPerRound?: number;
  /** Maximum number of sampling rounds. Default 16. Zero publishes only the initial diagnostics. */
  maximumIterations?: number;
  /** Initial uint32 seed. Defaults to 0. The resident parameters view takes precedence. */
  seed?: number;
  /** Optional one-row uint32 seed view, typically from a GPUParameterBuffer. */
  parameters?: GraphDataView<'uint32'>;
  /** Optional resident raster geometry, packed with getGPUPoissonDiskSampleRasterParameterValues. */
  rasterParameters?: GraphDataView<'float32'>;
  output: GPUPoissonDiskSampleOutput;
};

/**
 * Seeded Poisson-disk dart throwing with one point per cell and spatially separated phases.
 * Eight-by-eight probes certify coverage of the eligible domain within 1.0703125 times radius.
 * The fallback schedule visits every probe in at most 16 rounds. Accepted points are separated
 * by at least radius, including on nonconverged and capacity-truncated runs. Only
 * status.complete certifies coverage by the published prefix. IDs index the sampling grid,
 * whose row and column orientations follow the domain, and no tail rows are written.
 *
 * Compile-time: id, spatialContext, domain geometry and optional views, radius, attempt and
 * round budgets, seed default, and output bindings/capacity. Per-frame: seed, resident
 * shape-preserving raster affine, and mask/validity contents. Raster distances use the supplied planar affine in native units.
 */
export class GPUPoissonDiskSample implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound including the published reduction and scan nodes. */
  readonly estimatedCommandNodeCount: number;
  /** Sampling-grid dimensions as [column count, row count]. */
  readonly gridSize: readonly [number, number];

  private readonly layout: PoissonSampleLayout;
  private readonly seed: number;
  private readonly rasterParameters?: GraphDataView<'float32'>;
  private readonly parameters?: GraphDataView<'uint32'>;
  private readonly attemptsPerRound: number;
  private readonly maximumIterations: number;
  private readonly output: GPUPoissonDiskSampleOutput;

  constructor(props: GPUPoissonDiskSampleProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'domain',
      'radius',
      'attemptsPerRound',
      'maximumIterations',
      'seed',
      'parameters',
      'rasterParameters',
      'output'
    ]);
    const id = captured.id ?? 'poisson-disk-sample';
    this.id = id;
    // Radius measures Euclidean spacing in the supplied plane, including equal-area frames.
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      metricsByCoordinateSpace: {planar: ['native']}
    });
    this.layout = getPoissonSampleLayout(id, captured.domain, captured.radius, this.spatialContext);
    this.gridSize = Object.freeze([this.layout.column.cellCount, this.layout.row.cellCount]);
    this.attemptsPerRound = captured.attemptsPerRound ?? POISSON_DEFAULT_ATTEMPTS_PER_ROUND;
    this.maximumIterations = captured.maximumIterations ?? POISSON_MAXIMUM_ROUNDS;
    this.seed = captured.seed ?? 0;
    this.parameters = captured.parameters;
    this.rasterParameters = captured.rasterParameters;

    validateCapacity(
      id,
      'attemptsPerRound',
      this.attemptsPerRound,
      1,
      POISSON_MAXIMUM_ATTEMPTS_PER_ROUND
    );
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, POISSON_MAXIMUM_ROUNDS);
    validateCapacity(id, 'seed', this.seed, 0, 0xffffffff);
    const identity = {id, contributor: 'GPUPoissonDiskSample'};
    if (this.parameters !== undefined) {
      validateSinglePackedView(this.parameters, ['uint32'], identity, 'parameters');
      validateViewLength(id, 'parameters', this.parameters, POISSON_SEED_PARAMETER_LENGTH);
    }

    if (this.rasterParameters !== undefined) {
      validateRequirement(
        id,
        this.layout.mask !== undefined,
        'rasterParameters require a raster domain'
      );
      validateSinglePackedView(this.rasterParameters, ['float32'], identity, 'rasterParameters');
      validateViewLength(
        id,
        'rasterParameters',
        this.rasterParameters,
        POISSON_RASTER_PARAMETER_LENGTH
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
      CARDINALITY_FIELDS.map(field => status[field]),
      PROGRESS_FIELDS.map(field => status[field])
    ]);

    const phaseCount = this.gridSize.reduce(
      (count, axisCells) => count * Math.min(axisCells, POISSON_PHASE_STRIDE),
      1
    );
    validateCapacity(id, 'sampling phases', phaseCount, 1, POISSON_MAXIMUM_PHASE_COUNT);
    const reductionNodes = getPoissonReductionDispatchShapes(this.layout.cellCount).length;
    // Two initializations, at most one initial gate, two publications, and at most one scatter.
    this.estimatedCommandNodeCount =
      6 +
      POISSON_SCAN_NODE_ALLOWANCE +
      reductionNodes +
      this.maximumIterations * (phaseCount + 2 + reductionNodes);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, layout} = this;
    const views = {...this.getInputViews(), ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'sampling grid positions',
      layout.cellCount * 8,
      'increase radius or reduce domain extent'
    );
    return getPoissonSampleNodes(graph, {
      id,
      layout,
      seed: this.seed,
      parameters: this.parameters,
      rasterParameters: this.rasterParameters,
      attemptsPerRound: this.attemptsPerRound,
      maximumIterations: this.maximumIterations,
      output: this.output
    });
  }

  private getInputViews() {
    return {
      parameters: this.parameters,
      rasterParameters: this.rasterParameters,
      'domain.mask.storage.values': this.layout.mask?.storage.values,
      'domain.mask.validity': this.layout.mask?.validity
    };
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
