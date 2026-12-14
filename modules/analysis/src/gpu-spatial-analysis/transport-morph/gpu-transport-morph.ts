// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUApproximationStatusPort,
  type GPUCardinalityPort,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUOverflowStatusPort,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT,
  GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT,
  GPU_TRANSPORT_MORPH_PARAMETER_LENGTH,
  GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH,
  TRANSPORT_MORPH_OPERATION,
  validateTransportMorphGrid
} from './transport-morph-parameters';
import {getTransportMorphNodes} from './transport-morph-nodes';

type Scalar = GraphDataView<'float32'>;
type Coordinates = GraphDataView<'float32x2'>;
type StatusScalar = GraphDataView<'uint32'>;

export type GPUTransportMorphPointDistribution = {
  /** Positions in the common planar frame. Quantile mode requires ascending x and y = 0. */
  positions: Coordinates;
  /**
   * One non-negative mass per position, in common units between source and target. Quantile
   * mode excludes subnormal values and counts them in status.invalidCount.
   */
  mass: Scalar;
};

export type GPUTransportMorphPointInput = {
  kind: 'points';
  source: GPUTransportMorphPointDistribution;
  target: GPUTransportMorphPointDistribution;
  plan:
    | {kind: 'quantile'}
    | {
        kind: 'dense';
        /** Source-major mass matrix, with target row as the fastest-changing index. */
        values: Scalar;
        /** Optional completeness certificate from the producer of the coupling. */
        complete?: StatusScalar;
        /** Optional upstream approximation flag, forwarded to output status. */
        approximation?: StatusScalar;
      };
};

export type GPUTransportMorphRasterInput = {
  kind: 'sinkhorn-grid';
  /** Shared planar raster grid. Orthogonal rotated and north-up affines are supported. */
  grid: GPURasterMetadata;
  /**
   * Normalized log masses of the cross problem. Supply identity-calibrated float32 buffer bands.
   * Their optional validity and raw no-data value mask cells; Sinkhorn's finite masked logs are
   * also treated as zero. Equal physical cell areas cancel in density normalization.
   */
  source: GPURasterBufferBand<'float32'>;
  target: GPURasterBufferBand<'float32'>;
  /** Cross dual potential f, one per source cell. */
  sourcePotential: Scalar;
  /** Cross dual potential g, one per target cell. */
  targetPotential: Scalar;
  /** Epsilon of the current cross-plan state, including intermediate schedule values. */
  epsilon: Scalar;
  /** Solver parameters. Their first two words must match the affine axis lengths within four float32 ULPs. */
  sinkhornParameters: Scalar;
  /** Per-axis cutoff used by the solver. Omit for full support. */
  transportRadius?: number;
  /** Optional upstream convergence and invalid-input words. Supplied loss clears completeness. */
  converged?: StatusScalar;
  invalidCount?: StatusScalar;
};

export type GPUTransportMorphStatus = Required<
  Pick<GPUCardinalityPort, 'count' | 'requiredCount'> &
    GPUOverflowStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUApproximationStatusPort
>;

export type GPUTransportMorphOutput = {
  /** Packed atom positions, readable on [0, status.count). */
  positions: Coordinates;
  /** Positive mass of each published atom. Its length defines compact capacity. */
  mass: Scalar;
  /** Caller row of each atom's source and target. */
  sourceRows: StatusScalar;
  targetRows: StatusScalar;
  /** Conditional target mean per source row, NaN on rows with zero or unusable plan mass. */
  barycentricPositions: Coordinates;
  /** Source vertices displaced towards barycentricPositions, in the common projected frame. */
  projectedPositions: Coordinates;
  /** Validity of each source row in both maps. */
  validity: StatusScalar;
  /**
   * One float32x4 row: [full atom mass, observed source L1 error, observed target L1 error,
   * raster integral]. Completeness also accounts for a conservative marginal roundoff bound.
   */
  massDiagnostics: GraphDataView<'float32x4'>;
  /**
   * Required for sinkhorn-grid. A probability density per square native unit on the input grid.
   * Validity is zero with NaN density when the parameters are unusable or transported mass is zero.
   */
  raster?: {density: Scalar; validity: StatusScalar};
  /**
   * Count and overflow describe the atom prefix. Complete also checks marginal and raster closure,
   * usable parameters, nonzero transported mass, all local input rows and supplied upstream
   * certificates. Quantile completeness also requires equal uint64 CDF totals. Approximation marks
   * the entropic/raster route or an inherited approximation.
   */
  status: GPUTransportMorphStatus;
};

export type GPUTransportMorphProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  input: GPUTransportMorphPointInput | GPUTransportMorphRasterInput;
  /** Packed values from getGPUTransportMorphParameterValues, typically in a GPUParameterBuffer. */
  parameters: Scalar;
  output: GPUTransportMorphOutput;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount',
  'approximation'
] as const;
// Budget for up to four upstream sorts, each with at most five radix digits at the declared
// source and target counts, plus quantile scans, segment reductions, compaction and fixed kernels.
const COMMAND_NODE_ALLOWANCE = 512;

function captureRasterBand(
  id: string,
  path: string,
  band: GPURasterBufferBand<'float32'>
): GPURasterBufferBand<'float32'> {
  validateRequirement(
    id,
    band != null && typeof band === 'object',
    `${path} must be a float32 buffer band`
  );
  const fields = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    fields.storage != null && typeof fields.storage === 'object',
    `${path}.storage must provide a packed float32 view`
  );
  return Object.freeze({
    ...fields,
    storage: captureConstructionFields(fields.storage, ['kind', 'values'])
  });
}

function captureInput(
  id: string,
  input: GPUTransportMorphProps['input']
): GPUTransportMorphProps['input'] {
  validateRequirement(
    id,
    input != null && typeof input === 'object',
    'input.kind must be points or sinkhorn-grid'
  );
  const {kind} = input;
  if (kind === 'points') {
    const fields = captureConstructionFields(input, ['source', 'target', 'plan']);
    validateRequirement(
      id,
      fields.source != null && typeof fields.source === 'object',
      'input.source must supply positions and mass views'
    );
    validateRequirement(
      id,
      fields.target != null && typeof fields.target === 'object',
      'input.target must supply positions and mass views'
    );
    const {plan} = fields;
    validateRequirement(
      id,
      plan != null && typeof plan === 'object',
      'input.plan must supply a dense or quantile plan'
    );
    const {kind: planKind} = plan;
    validateRequirement(
      id,
      planKind === 'dense' || planKind === 'quantile',
      'input.plan.kind must be dense or quantile'
    );
    return Object.freeze({
      kind,
      source: captureConstructionFields(fields.source, ['positions', 'mass']),
      target: captureConstructionFields(fields.target, ['positions', 'mass']),
      plan: Object.freeze(
        planKind === 'dense'
          ? {
              kind: planKind,
              ...captureConstructionFields(plan, ['values', 'complete', 'approximation'])
            }
          : {kind: planKind}
      )
    });
  }
  validateRequirement(id, kind === 'sinkhorn-grid', 'input.kind must be points or sinkhorn-grid');
  const fields = captureConstructionFields(input, [
    'grid',
    'source',
    'target',
    'sourcePotential',
    'targetPotential',
    'epsilon',
    'sinkhornParameters',
    'transportRadius',
    'converged',
    'invalidCount'
  ]);
  validateRequirement(
    id,
    fields.grid != null && typeof fields.grid === 'object',
    'input.grid must supply dimensions and a six-value affine'
  );
  const grid = captureConstructionFields(fields.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    Array.isArray(grid.affine) && grid.affine.length === 6,
    'input.grid.affine must hold six finite values'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  return Object.freeze({
    kind,
    ...fields,
    grid: Object.freeze({
      ...grid,
      affine: Object.freeze([columnX, rowX, originX, columnY, rowY, originY] as const),
      ...(grid.levelZeroOrigin && {
        levelZeroOrigin: Object.freeze([...grid.levelZeroOrigin] as const)
      })
    }),
    transportRadius: fields.transportRadius ?? Math.max(grid.width, grid.height) - 1,
    source: captureRasterBand(id, 'input.source', fields.source),
    target: captureRasterBand(id, 'input.target', fields.target)
  });
}

function getOutputViews(output: GPUTransportMorphOutput) {
  return {
    'output.positions': output.positions,
    'output.mass': output.mass,
    'output.sourceRows': output.sourceRows,
    'output.targetRows': output.targetRows,
    'output.barycentricPositions': output.barycentricPositions,
    'output.projectedPositions': output.projectedPositions,
    'output.validity': output.validity,
    'output.massDiagnostics': output.massDiagnostics,
    'output.raster.density': output.raster?.density,
    'output.raster.validity': output.raster?.validity,
    ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]]))
  };
}

function getInputViews({input, parameters}: GPUTransportMorphProps) {
  return input.kind === 'points'
    ? {
        parameters,
        'input.source.positions': input.source.positions,
        'input.source.mass': input.source.mass,
        'input.target.positions': input.target.positions,
        'input.target.mass': input.target.mass,
        'input.plan.values': input.plan.kind === 'dense' ? input.plan.values : undefined,
        'input.plan.complete': input.plan.kind === 'dense' ? input.plan.complete : undefined,
        'input.plan.approximation':
          input.plan.kind === 'dense' ? input.plan.approximation : undefined
      }
    : {
        parameters,
        'input.source.values': input.source.storage.values,
        'input.source.validity': input.source.validity,
        'input.target.values': input.target.storage.values,
        'input.target.validity': input.target.validity,
        'input.sourcePotential': input.sourcePotential,
        'input.targetPotential': input.targetPotential,
        'input.epsilon': input.epsilon,
        'input.sinkhornParameters': input.sinkhornParameters,
        'input.converged': input.converged,
        'input.invalidCount': input.invalidCount
      };
}

/**
 * Maps source positions to their conditional target means, and advects each positive coupling
 * entry along its own straight segment (McCann interpolation for optimal couplings). Splits stay
 * split in the atom stream; projectedPositions is the separate source-row rendering path.
 *
 * Quantile mode computes the monotone coupling on sorted point supports. The sum on the shared
 * mass lattice must fit uint64, and subnormal intervals are excluded and counted as invalid.
 * Dense mode consumes a caller-supplied point plan. The grid mode reconstructs the cross coupling from Sinkhorn's dual
 * state at its current epsilon. It deposits each interpolated cell-center atom with bilinear
 * weights, using the shared affine and returning density on that grid.
 *
 * Per-frame: all GPU view contents, including time, tolerance and plan diagnostics.
 * Compile-time: IDs, input kind, layout, counts, grid, transportRadius and optional ports.
 * Graph transients are owned by the graph. Inputs and outputs are caller-owned packed views.
 */
export class GPUTransportMorph implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUTransportMorphProps;
  readonly output: GPUTransportMorphOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly sourceCount: number;
  readonly targetCount: number;
  /** Upper bound on candidate slots and on the atom capacity needed to avoid overflow. */
  readonly maximumPairCount: number;
  readonly estimatedCommandNodeCount = COMMAND_NODE_ALLOWANCE;

  constructor(props: GPUTransportMorphProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'input',
      'output',
      'parameters',
      'spatialContext'
    ]);
    const id = fields.id ?? TRANSPORT_MORPH_OPERATION;
    this.id = id;
    const input = captureInput(id, fields.input);
    validateRequirement(
      id,
      fields.output != null && typeof fields.output === 'object',
      'output must be a caller-owned port map'
    );
    const destinations = captureConstructionFields(fields.output, [
      'positions',
      'mass',
      'sourceRows',
      'targetRows',
      'barycentricPositions',
      'projectedPositions',
      'validity',
      'massDiagnostics',
      'status',
      'raster'
    ]);
    validateRequirement(
      id,
      destinations.status != null && typeof destinations.status === 'object',
      'output.status must supply all six status views'
    );
    validateRequirement(
      id,
      destinations.raster === undefined ||
        (destinations.raster !== null && typeof destinations.raster === 'object'),
      'output.raster must provide density and validity views'
    );
    const status = captureWritableStatusFields(
      id,
      destinations.status,
      STATUS_FIELDS,
      'output.status'
    );
    const output: GPUTransportMorphOutput = Object.freeze({
      ...destinations,
      status,
      raster:
        destinations.raster &&
        captureConstructionFields(destinations.raster, ['density', 'validity'])
    });
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: input.kind === 'sinkhorn-grid' ? 'area' : 'distance'
    });
    this.output = output;
    this.props = Object.freeze({...fields, input, output, spatialContext: this.spatialContext});
    const check = (
      path: string,
      view: GraphDataView,
      format: 'float32' | 'float32x2' | 'float32x4' | 'uint32',
      length: number
    ) => {
      validateSinglePackedView(view, [format], {id, contributor: TRANSPORT_MORPH_OPERATION}, path);
      validateViewLength(id, path, view, length);
    };
    if (input.kind === 'points') {
      const identity = {id, contributor: TRANSPORT_MORPH_OPERATION};
      validateSinglePackedView(
        input.source.positions,
        ['float32x2'],
        identity,
        'input.source.positions'
      );
      validateSinglePackedView(
        input.target.positions,
        ['float32x2'],
        identity,
        'input.target.positions'
      );
      this.sourceCount = input.source.positions.length;
      this.targetCount = input.target.positions.length;
      for (const [name, count, distribution] of [
        ['source', this.sourceCount, input.source],
        ['target', this.targetCount, input.target]
      ] as const) {
        validateCapacity(
          id,
          `input.${name}.positions length`,
          count,
          1,
          GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT
        );
        check(`input.${name}.mass`, distribution.mass, 'float32', count);
      }
      this.maximumPairCount =
        input.plan.kind === 'quantile'
          ? this.sourceCount + this.targetCount - 1
          : this.sourceCount * this.targetCount;
      if (input.plan.kind === 'dense') {
        validateMaximumCount(
          id,
          'input.plan.values pair count',
          this.maximumPairCount,
          GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT
        );
        check('input.plan.values', input.plan.values, 'float32', this.maximumPairCount);
        if (input.plan.complete) check('input.plan.complete', input.plan.complete, 'uint32', 1);
        if (input.plan.approximation)
          check('input.plan.approximation', input.plan.approximation, 'uint32', 1);
      }
    } else {
      const cellCount = validateTransportMorphGrid(id, input.grid);
      this.sourceCount = cellCount;
      this.targetCount = cellCount;
      this.maximumPairCount = cellCount * cellCount;
      validateMaximumCount(
        id,
        'input.grid Cartesian pair count',
        this.maximumPairCount,
        GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT
      );
      if (input.transportRadius !== undefined) {
        validateCapacity(
          id,
          'input.transportRadius',
          input.transportRadius,
          0,
          GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT
        );
      }
      for (const [name, band] of [
        ['source', input.source],
        ['target', input.target]
      ] as const) {
        validateRequirement(
          id,
          band.storage.kind === 'buffer' && band.format === 'float32',
          `input.${name} must be a float32 buffer band`
        );
        validateRequirement(
          id,
          (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
          `input.${name} log-mass band must have scale 1 and offset 0`
        );
        check(`input.${name}.values`, band.storage.values, 'float32', cellCount);
        if (band.validity) check(`input.${name}.validity`, band.validity, 'uint32', cellCount);
      }
      check('input.sourcePotential', input.sourcePotential, 'float32', cellCount);
      check('input.targetPotential', input.targetPotential, 'float32', cellCount);
      check('input.epsilon', input.epsilon, 'float32', 1);
      validateSinglePackedView(
        input.sinkhornParameters,
        ['float32'],
        {id, contributor: TRANSPORT_MORPH_OPERATION},
        'input.sinkhornParameters'
      );
      validateRequirement(
        id,
        input.sinkhornParameters.length >= 2,
        'input.sinkhornParameters must hold at least 2 float32 values for cell width and height'
      );
      if (input.converged) check('input.converged', input.converged, 'uint32', 1);
      if (input.invalidCount) check('input.invalidCount', input.invalidCount, 'uint32', 1);
    }
    validateSinglePackedView(
      fields.parameters,
      ['float32'],
      {id, contributor: TRANSPORT_MORPH_OPERATION},
      'parameters'
    );
    const parameterLength =
      input.kind === 'sinkhorn-grid'
        ? GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH
        : GPU_TRANSPORT_MORPH_PARAMETER_LENGTH;
    validateRequirement(
      id,
      fields.parameters.length >= parameterLength,
      `parameters must hold at least ${parameterLength} float32 values`
    );
    const capacity = output.mass?.length ?? 0;
    validateCapacity(id, 'output.mass length', capacity, 1, this.maximumPairCount);
    check('output.mass', output.mass, 'float32', capacity);
    check('output.positions', output.positions, 'float32x2', capacity);
    check('output.sourceRows', output.sourceRows, 'uint32', capacity);
    check('output.targetRows', output.targetRows, 'uint32', capacity);
    check(
      'output.barycentricPositions',
      output.barycentricPositions,
      'float32x2',
      this.sourceCount
    );
    check('output.projectedPositions', output.projectedPositions, 'float32x2', this.sourceCount);
    check('output.validity', output.validity, 'uint32', this.sourceCount);
    check('output.massDiagnostics', output.massDiagnostics, 'float32x4', 1);
    for (const name of STATUS_FIELDS)
      check(`output.status.${name}`, output.status[name], 'uint32', 1);
    if (input.kind === 'sinkhorn-grid') {
      validateRequirement(
        id,
        output.raster !== undefined,
        'output.raster is required for sinkhorn-grid'
      );
      check('output.raster.density', output.raster!.density, 'float32', this.sourceCount);
      check('output.raster.validity', output.raster!.validity, 'uint32', this.sourceCount);
    } else {
      validateRequirement(id, !output.raster, 'output.raster requires sinkhorn-grid input');
    }
    validateGraphOutputsDisjointFromInputs(id, getOutputViews(output), getInputViews(this.props));
    validateDisjointWritableViews(id, getOutputViews(output), {strictAlignedBindings: true});
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumPairCount} = this;
    validateGraphChunkBindingRanges(graph, id, {
      ...getInputViews(props),
      ...getOutputViews(this.output)
    });
    const largestScratch =
      props.input.kind === 'sinkhorn-grid'
        ? 4 * maximumPairCount
        : Math.max(maximumPairCount, 2 * this.sourceCount, 2 * this.targetCount, 4);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'pair scratch',
      largestScratch * 4,
      'reduce the support size'
    );
    validateMaximumCount(
      id,
      'pair scratch byteLength',
      largestScratch * 4,
      graph.device.limits.maxBufferSize
    );
    return getTransportMorphNodes(graph, this);
  }
}
