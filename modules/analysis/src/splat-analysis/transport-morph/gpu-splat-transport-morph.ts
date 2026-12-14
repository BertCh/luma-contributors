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
  resolveGPUSecondarySpatialContext,
  resolveGPUSpatialContext,
  type GPUSpatialContext,
  type GPUSpatialContextSupport
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from '../operations/splat-scene';
import {createSplatTransportMorphNodes} from './splat-transport-morph-nodes';
import {
  GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS,
  GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS,
  GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH,
  SPLAT_TRANSPORT_MORPH_ID
} from './splat-transport-morph-parameters';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;

const DISTANCE_SUPPORT = {
  coordinateSpaces: ['planar'],
  metrics: ['native'],
  measure: 'distance'
} as const satisfies GPUSpatialContextSupport;

/** @internal */
export function resolveSplatTransportSpatialContext(
  id: string,
  spatialContext?: GPUSpatialContext,
  destinationSpatialContext?: GPUSpatialContext
): GPUSpatialContext {
  const resolved = resolveGPUSpatialContext(id, spatialContext, DISTANCE_SUPPORT);
  const destinationContext = resolveGPUSecondarySpatialContext(
    id,
    'destination',
    destinationSpatialContext,
    resolved
  );
  if (destinationSpatialContext !== undefined) {
    resolveGPUSpatialContext(
      `${id} destinationSpatialContext`,
      destinationContext,
      DISTANCE_SUPPORT
    );
  }
  return resolved;
}

const OUTPUT_FIELDS = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'transportMass',
  'validity',
  'sourceRows',
  'destinationRows',
  'barycentricPositions',
  'maximumMarginalError',
  'status'
] as const;

export type GPUSplatTransportMorphOutput = {
  /** One centre per pair, ordered by source row then destination row. */
  positions: GraphDataView<'float32x3'>;
  /** One set of linear one-sigma lengths per pair. */
  scales: GraphDataView<'float32x3'>;
  /** One local-to-scene unit quaternion [w, x, y, z] per pair. */
  rotations: GraphDataView<'float32x4'>;
  /** Linear endpoint opacities split by transport mass, blended at t and clamped to [0, 1]. */
  opacities: GraphDataView<'float32'>;
  /** Linear interpolation of the supplied RGBA components. */
  colors: GraphDataView<'float32x4'>;
  /** Discrete coupling probability per pair. Float32 subnormal probabilities are written as zero. */
  transportMass: GraphDataView<'float32'>;
  /** One for a live pair with positive published mass. Can be passed to another splat stage as mask. */
  validity: GraphDataView<'uint32'>;
  /** Source row of each live pair, or 0xffffffff in an inactive slot. */
  sourceRows: GraphDataView<'uint32'>;
  /** Destination row of each live pair, or 0xffffffff in an inactive slot. */
  destinationRows: GraphDataView<'uint32'>;
  /**
   * Conditional destination centre per source row, or three NaNs without published mass.
   * Float32 weighted coordinate terms that are subnormal can flush to zero on the backend.
   */
  barycentricPositions: GraphDataView<'float32x3'>;
  /** Largest absolute marginal error of the published probabilities, NaN without a plan. */
  maximumMarginalError: GraphDataView<'float32'>;
  /**
   * Each field holds one uint32. Convergence certifies the marginal tolerance. complete also
   * requires zero invalid and unresolved rows/pairs. approximation is one when a plan is present.
   * invalidCount excludes masked rows. unresolvedCount counts eligible pairs outside the
   * numerical envelope or with a failed factorization; any such failure suppresses the plan.
   */
  status: Required<
    GPUIterationStatusPort &
      GPUInvalidStatusPort &
      Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
      GPUCompletenessStatusPort &
      GPUApproximationStatusPort
  >;
};

export type GPUSplatTransportMorphProps = {
  id?: string;
  /** Opt in to a dense all-pairs transport plan. */
  search: 'exhaustive';
  /** Both scenes require colors and contain 1 to 64 packed rows each. */
  source: GPUSplatScene;
  destination: GPUSplatScene;
  /** Native planar metric; coordinates and scales share a local Cartesian frame in all three axes. */
  spatialContext?: GPUSpatialContext;
  /** When supplied, must describe the same frame as spatialContext. */
  destinationSpatialContext?: GPUSpatialContext;
  /** Packed [t, epsilon, tolerance], normally created with the parameter packer. */
  parameters: GraphDataView<'float32'>;
  /** Full Sinkhorn sweeps, 0 through 256. Default 64. Zero publishes the independent coupling. */
  maximumIterations?: number;
  output: GPUSplatTransportMorphOutput;
};

/**
 * Research prototype for balanced, entropic transport between small decoded Gaussian splat
 * scenes. Each eligible splat has equal mass within its scene. Each positive coupling entry
 * produces a splat on the Gaussian W2 geodesic. Pair row is
 * `sourceRow * destination.positions.length + destinationRow`.
 *
 * Compile-time: search, view shapes and identities, spatial contexts, maximumIterations.
 * Per-frame: contents of the scene and parameter views. Positions/scales/rotations/opacities/colors
 * of inactive pair rows are reset to zero (identity quaternion for rotations).
 */
export class GPUSplatTransportMorph implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUSplatTransportMorphOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly source: GPUSplatScene;
  private readonly destination: GPUSplatScene;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly maximumIterations: number;
  private readonly bindingViews: Record<string, GraphDataView | undefined>;

  constructor(props: GPUSplatTransportMorphProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'search',
      'source',
      'destination',
      'spatialContext',
      'destinationSpatialContext',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = fields.id ?? SPLAT_TRANSPORT_MORPH_ID;
    this.id = id;
    validateRequirement(id, fields.search === 'exhaustive', "search must be 'exhaustive'");
    this.spatialContext = resolveSplatTransportSpatialContext(
      id,
      fields.spatialContext,
      fields.destinationSpatialContext
    );

    validateRequirement(id, fields.source != null, 'source must be given');
    validateRequirement(id, fields.destination != null, 'destination must be given');
    const source = snapshotSplatScene(fields.source);
    const destination = snapshotSplatScene(fields.destination);
    const sourceCount = validateSplatScene(`${id} source`, source, {colors: true});
    const destinationCount = validateSplatScene(`${id} destination`, destination, {colors: true});
    for (const [name, count] of [
      ['source.positions.length', sourceCount],
      ['destination.positions.length', destinationCount]
    ] as const) {
      validateCapacity(id, name, count, 1, GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS);
    }
    const pairCount = sourceCount * destinationCount;
    const maximumIterations = fields.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS
    );
    this.maximumIterations = maximumIterations;
    this.estimatedCommandNodeCount = 19 + 5 * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const {parameters} = fields;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH);
    validateRequirement(id, fields.output != null, 'output must be given');
    const capturedOutput = captureConstructionFields(fields.output, OUTPUT_FIELDS);
    validateSplatWritableStatus(id, capturedOutput.status, STATUS_FIELDS);
    const status = captureConstructionFields(capturedOutput.status, STATUS_FIELDS);
    const output = Object.freeze({...capturedOutput, status});
    const layouts = [
      ['output.positions', output.positions, 'float32x3', pairCount],
      ['output.scales', output.scales, 'float32x3', pairCount],
      ['output.rotations', output.rotations, 'float32x4', pairCount],
      ['output.opacities', output.opacities, 'float32', pairCount],
      ['output.colors', output.colors, 'float32x4', pairCount],
      ['output.transportMass', output.transportMass, 'float32', pairCount],
      ['output.validity', output.validity, 'uint32', pairCount],
      ['output.sourceRows', output.sourceRows, 'uint32', pairCount],
      ['output.destinationRows', output.destinationRows, 'uint32', pairCount],
      ['output.barycentricPositions', output.barycentricPositions, 'float32x3', sourceCount],
      ['output.maximumMarginalError', output.maximumMarginalError, 'float32', 1],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const)
    ] as const;
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const outputs = Object.fromEntries(layouts.map(([name, view]) => [name, view]));
    const inputs = Object.fromEntries([
      ...Object.entries(source).map(([name, view]) => [`source.${name}`, view] as const),
      ...Object.entries(destination).map(([name, view]) => [`destination.${name}`, view] as const),
      ['parameters', parameters] as const
    ]);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    const attributes = {
      'output.positions': output.positions,
      'output.opacities': output.opacities,
      'output.colors': output.colors
    };
    const shape = {
      'output.scales': output.scales,
      'output.rotations': output.rotations,
      'output.validity': output.validity,
      'output.sourceRows': output.sourceRows,
      'output.destinationRows': output.destinationRows
    };
    validateDisjointWritableViews(id, attributes);
    validateDisjointWritableViews(id, shape);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {...attributes, ...shape, 'output.barycentricPositions': output.barycentricPositions},
      {'output.transportMass': output.transportMass}
    );
    // Scalar status fields are published separately, so they may share a packed backing buffer.
    this.bindingViews = {...inputs, ...outputs};
    this.parameters = parameters;
    this.source = source;
    this.destination = destination;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return createSplatTransportMorphNodes(
      graph,
      this.id,
      this.source,
      this.destination,
      this.parameters,
      this.maximumIterations,
      this.output
    );
  }
}
