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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  type GPUSplatNeighborsPort
} from './splat-neighbors-port';
import type {GPUSplatDensityPort} from './gpu-splat-density';
import {snapshotSplatNeighborsPort} from './splat-overlap-neighbor-snapshot';
import {getSplatOutlierNodes} from './splat-outlier-nodes';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

export {
  GPU_SPLAT_OUTLIER_REASON_FAINT,
  GPU_SPLAT_OUTLIER_REASON_ISOLATED,
  GPU_SPLAT_OUTLIER_REASON_NEEDLE,
  GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP,
  GPU_SPLAT_OUTLIER_REASON_OVERSIZED,
  GPU_SPLAT_OUTLIER_REASON_SPARSE,
  GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED,
  GPU_SPLAT_OUTLIER_STATUS_DISTANCE_UNAVAILABLE,
  GPU_SPLAT_OUTLIER_STATUS_FIELD_UNAVAILABLE,
  GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD,
  GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE,
  GPU_SPLAT_OUTLIER_STATUS_TRUNCATED
} from './splat-outlier-nodes';

/** Maximum scene rows, keeping each nearest-64 list column within one 128 MiB storage binding. */
export const GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS = 524288;
/** Packed float32 parameter length, with word order documented by the parameter packer. */
export const GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH = 8;

const IDENTIFIER = 'gpu-splat-outlier-detection';
const MAXIMUM_FLOAT32 = 3.4028234663852886e38;
// At the row cap a 256-way GPUReduction needs at most three levels plus a result publication.
const MAXIMUM_REDUCTION_NODES = 4;
const CRITERIA_FIELDS = [
  'isolated',
  'sparse',
  'unsupported',
  'oversized',
  'faint',
  'needle',
  'noOverlap'
] as const;
const SETTINGS_FIELDS = [
  'minimumNeighbors',
  'neighborCount',
  'multiplier',
  'minimumFieldDensity',
  'maximumScale',
  'scaleMultiplier',
  'minimumOpacity',
  'minimumAxisRatio'
] as const;
const STATUS_FIELDS = ['flaggedCount', 'invalidCount', 'candidateOverflow'] as const;

/** Independent compile-time criteria. Omitted switches are false. */
export type GPUSplatOutlierDetectionCriteria = {
  /** Compare the radius query count with minimumNeighbors. */
  isolated?: boolean;
  /** Compare mean distance to its population threshold and emit z scores. */
  sparse?: boolean;
  /** Compare the surrounding Gaussian field with minimumFieldDensity. */
  unsupported?: boolean;
  /** Check the largest absolute and neighbor-relative scales. */
  oversized?: boolean;
  /** Compare the opacity with minimumOpacity. */
  faint?: boolean;
  /** Compare the middle-to-largest scale ratio with minimumAxisRatio. */
  needle?: boolean;
  /** Compare the largest listed Bhattacharyya coefficient with minimumOverlap. */
  noOverlap?: boolean;
};

/** Numeric thresholds for enabled criteria. All inequalities are strict. */
export type GPUSplatOutlierDetectionSettings = {
  /** Minimum eligible radius count for ISOLATED. Defaults to 1. */
  minimumNeighbors?: number;
  /** How many usable retained neighbors to average. Defaults to 4. */
  neighborCount?: number;
  /** Nonnegative population standard-deviation multiplier. Defaults to 2. */
  multiplier?: number;
  /** Minimum field of the other Gaussians. Defaults to 0.01. */
  minimumFieldDensity?: number;
  /** Largest allowed one-sigma length in scene units. Defaults to the largest finite float32. */
  maximumScale?: number;
  /** Largest allowed scale as a multiple of the mean neighbor distance. Defaults to 8. */
  scaleMultiplier?: number;
  /** Minimum linear opacity in [0, 1]. Defaults to 0.05. */
  minimumOpacity?: number;
  /** Minimum middle-to-largest one-sigma length ratio in [0, 1]. Defaults to 0.1. */
  minimumAxisRatio?: number;
};

/**
 * Packs eight per-frame float32 words in this order: minimumNeighbors, neighborCount, multiplier,
 * minimumFieldDensity, maximumScale, scaleMultiplier, minimumOpacity and minimumAxisRatio.
 * Use the returned array to initialize or update an optional GPUParameterBuffer.
 */
export function getGPUSplatOutlierDetectionParameterValues(
  settings: GPUSplatOutlierDetectionSettings = {}
): Float32Array {
  return packParameters(IDENTIFIER, settings);
}

/** Packs the one-word NO_OVERLAP threshold, defaulting to 0.01 on both input routes. */
export function getGPUSplatOutlierOverlapParameterValues(
  settings: {minimumOverlap?: number} = {}
): Float32Array {
  return packOverlapParameters(IDENTIFIER, settings.minimumOverlap);
}

function packOverlapParameters(id: string, minimumOverlap = 0.01): Float32Array {
  validateFiniteNumber(id, 'minimumOverlap', minimumOverlap, 0, 1);
  return new Float32Array([minimumOverlap]);
}

function packParameters(id: string, settings: GPUSplatOutlierDetectionSettings): Float32Array {
  const {
    minimumNeighbors = 1,
    neighborCount = 4,
    multiplier = 2,
    minimumFieldDensity = 0.01,
    maximumScale = MAXIMUM_FLOAT32,
    scaleMultiplier = 8,
    minimumOpacity = 0.05,
    minimumAxisRatio = 0.1
  } = settings;
  validateCapacity(
    id,
    'minimumNeighbors',
    minimumNeighbors,
    0,
    GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS,
    'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS'
  );
  validateCapacity(
    id,
    'neighborCount',
    neighborCount,
    1,
    GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'
  );
  validateFiniteNumber(id, 'multiplier', multiplier, 0);
  validateFiniteNumber(id, 'minimumFieldDensity', minimumFieldDensity, 0);
  validateFiniteNumber(id, 'maximumScale', maximumScale, 0);
  validateFiniteNumber(id, 'scaleMultiplier', scaleMultiplier, 0);
  validateFiniteNumber(id, 'minimumOpacity', minimumOpacity, 0, 1);
  validateFiniteNumber(id, 'minimumAxisRatio', minimumAxisRatio, 0, 1);
  return new Float32Array([
    minimumNeighbors,
    neighborCount,
    multiplier,
    minimumFieldDensity,
    maximumScale,
    scaleMultiplier,
    minimumOpacity,
    minimumAxisRatio
  ]);
}

/** Caller-owned row results and one-word status views, all rewritten on every run. */
export type GPUSplatOutlierDetectionOutput = {
  /** uint32 reason mask per scene row, using GPU_SPLAT_OUTLIER_REASON_* bits. */
  reasons: GraphDataView<'uint32'>;
  /** 1 for a valid unmasked row with no decisive outlier reason, including undecided rows. */
  mask: GraphDataView<'uint32'>;
  /** Signed SPARSE z score, zero when unavailable or when the population has zero spread. */
  scores: GraphDataView<'float32'>;
  /** Bits 1 and 2 indicate list truncation and incomplete search coverage. Bits 4, 8 and 16
   * indicate unusable supplied field, distance and overlap evidence respectively. */
  rowStatus: GraphDataView<'uint32'>;
  /** Scalar diagnostics for the classified scene. */
  status: {
    /** Number of rows with at least one outlier reason. */
    flaggedCount: GPUStatusScalar;
    /** Number of invalid unmasked scene rows. */
    invalidCount: GPUStatusScalar;
    /** 1 when any row reports candidate loss or unusable evidence, 0 otherwise. */
    candidateOverflow: GPUStatusScalar;
  };
};

/** Construction shapes and per-frame inputs for {@link GPUSplatOutlierDetection}. */
export type GPUSplatOutlierDetectionProps = GPUSplatOutlierDetectionSettings & {
  /** Graph resource and validation ID prefix. */
  id?: string;
  /** Single packed views in local Cartesian coordinates. */
  scene: GPUSplatScene;
  /** Linear planar/native spatial context, defaulting to the local native frame. */
  spatialContext?: GPUSpatialContext;
  /** Scene-row-aligned lists, including an identity-order neighborhood result. Sparse and oversized require squaredDistances. */
  neighbors: GPUSplatNeighborsPort;
  /** Compile-time criterion switches. */
  criteria: GPUSplatOutlierDetectionCriteria;
  /** Independently validated surrounding field excluding self. Mutually exclusive with density. */
  fieldDensities?: GraphDataView<'float32'>;
  /** Precomputed surrounding field with row evidence from GPUSplatDensity on the same scene,
   * mask and lists. Set includeSelf to false on every density submission. */
  density?: GPUSplatDensityPort;
  /** Unweighted GPUSplatOverlap maximums for the same scene, mask and lists. Required for noOverlap. */
  maximumOverlaps?: GraphDataView<'float32'>;
  /** Minimum accepted overlap in [0, 1] when overlapParameters is omitted. Defaults to 0.01. */
  minimumOverlap?: number;
  /** Optional one-word threshold packed by getGPUSplatOutlierOverlapParameterValues. */
  overlapParameters?: GraphDataView<'float32'>;
  /** Per-frame settings view, overriding the literal settings on these props. */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned result views. */
  output: GPUSplatOutlierDetectionOutput;
};

/**
 * Identifies Gaussian reconstruction debris in a local Cartesian scene using float32 evidence.
 * ISOLATED checks the eligible radius count. SPARSE checks `m > mean(m) + multiplier * stddev(m)`,
 * where `m` averages the distance (square root of the listed squared distance) to the first
 * `neighborCount` usable neighbors, or all usable ones if there are fewer. Global moments include every
 * valid unmasked row with an available mean and use population standard deviation.
 * UNSUPPORTED checks `sum_j opacity_j * exp(-0.5 * (mu_i - mu_j)^T Sigma_j^-1 (mu_i - mu_j))`
 * over other retained Gaussians, or uses a supplied field. OVERSIZED compares the largest scale
 * with maximumScale and with scaleMultiplier times `m` when available. FAINT compares opacity
 * with minimumOpacity. NEEDLE compares the middle scale divided by the largest with minimumAxisRatio.
 * NO_OVERLAP checks whether the largest Bhattacharyya coefficient (from GPUSplatOverlap) is
 * below minimumOverlap. A complete list with no eligible neighbors has maximum overlap zero.
 *
 * Per-frame: scene, neighbors, density (or fieldDensities) and maximumOverlaps contents,
 * the eight settings in parameters and the one threshold in overlapParameters. Omitted
 * parameter views are initialized from the corresponding literal props as GPU data.
 * Compile-time: id, spatialContext, criteria, all view identities and shapes (including which
 * optional views exist), and neighbors.capacity.
 * Up to GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS = 524288 rows fit the widest accepted packed
 * list column in 128 MiB. GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY = 64 bounds each row's list walk,
 * and neighborCount stays within 1 through 64. The eight-word parameter view uses
 * GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH. Device storage-binding limits also apply.
 *
 * Masked and invalid queries get zero reasons, mask and score. Only unmasked rows failing
 * Gaussian validation increment invalidCount. Masked and invalid neighbors contribute
 * nothing. Truncation sets rowStatus bit 1. Invalid queries or incomplete coverage from the
 * neighbor producer set bit 2 and suppress list-dependent decisions for that query. Either loss
 * sets candidateOverflow. With truncation, ISOLATED uses the upper bound from eligible retained
 * entries plus omitted entries, distance decisions require neighborCount usable retained neighbors, and
 * UNSUPPORTED and NO_OVERLAP are suppressed. Invalid or incomplete density fields also
 * suppress UNSUPPORTED and report unusable evidence, as do negative or nonfinite supplied
 * field values. SPARSE scores can still rank available means when some are missing due to
 * candidate loss, but the population cannot support a SPARSE decision in that case. Scores
 * are zero for zero spread. flaggedCount is the number of rows with a decisive reason.
 * The mask keeps undecided rows unless an independent criterion decides to exclude them.
 * Carry candidateOverflow as an outlier-stage diagnostic when composing with another stage.
 *
 * Use GPUSplatTransform to keep coordinates near a local origin. This class uses supplied lists
 * and produces no image. GPUSplatContribution (never-visible splats) and GPUSplatDepthVariance
 * (FLOATER pixels) provide image-space evidence. Map FLOATER evidence to the responsible scene rows,
 * then logically AND the row-aligned keep masks before feeding the combined mask into another stage.
 */
export class GPUSplatOutlierDetection implements GPUCommandNodeProducer {
  /** ID used for validation messages and graph resources. */
  readonly id: string;
  /** Upper bound on the number of declared nodes, including published reduction passes. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local planar/native coordinate context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly configuration: Readonly<GPUSplatOutlierDetectionProps>;
  private readonly literals?: Float32Array;
  private readonly overlapDefaults?: Float32Array;

  /** Snapshots the view maps and validates their packed shapes and buffer separation. */
  constructor(props: GPUSplatOutlierDetectionProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'spatialContext',
      'neighbors',
      'criteria',
      'fieldDensities',
      'density',
      'maximumOverlaps',
      'minimumOverlap',
      'overlapParameters',
      'parameters',
      'output',
      ...SETTINGS_FIELDS
    ]);
    const id = fields.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(id, fields.scene != null, 'scene must be given');
    validateRequirement(id, fields.neighbors != null, 'neighbors must be given');
    validateRequirement(id, fields.criteria != null, 'criteria must be given');
    validateRequirement(id, fields.output != null, 'output must be given');
    const scene = snapshotSplatScene(fields.scene);
    const rowCount = validateSplatScene(id, scene);
    validateCapacity(
      id,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS,
      'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS'
    );
    const criteria = captureConstructionFields(fields.criteria, CRITERIA_FIELDS);
    for (const name of CRITERIA_FIELDS) {
      validateRequirement(
        id,
        criteria[name] === undefined || typeof criteria[name] === 'boolean',
        `criteria.${name} must be boolean`
      );
    }
    const neighbors = snapshotSplatNeighborsPort(id, fields.neighbors, rowCount, {
      scenePositions: scene.positions,
      squaredDistances: criteria.sparse || criteria.oversized
    });
    validateRequirement(
      id,
      fields.density === undefined ||
        (fields.density != null && fields.fieldDensities === undefined),
      'density must be a field port supplied without fieldDensities'
    );
    const density =
      fields.density && captureConstructionFields(fields.density, ['fieldDensities', 'rowStatus']);
    const outputFields = captureConstructionFields(fields.output, [
      'reasons',
      'mask',
      'scores',
      'rowStatus',
      'status'
    ]);
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const status = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    this.configuration = Object.freeze({...fields, scene, neighbors, criteria, density, output});
    const {parameters, fieldDensities, maximumOverlaps, overlapParameters} = fields;
    if (!parameters) this.literals = packParameters(id, fields);
    if (criteria.noOverlap && !overlapParameters) {
      this.overlapDefaults = packOverlapParameters(id, fields.minimumOverlap);
    }
    const outputs = {
      'output.reasons': output.reasons,
      'output.mask': output.mask,
      'output.scores': output.scores,
      'output.rowStatus': output.rowStatus,
      'output.status.flaggedCount': status.flaggedCount,
      'output.status.invalidCount': status.invalidCount,
      'output.status.candidateOverflow': status.candidateOverflow
    };
    for (const [name, view, format, length, required] of [
      ['parameters', parameters, 'float32', GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH, false],
      ['fieldDensities', fieldDensities, 'float32', rowCount, false],
      ['density.fieldDensities', density?.fieldDensities, 'float32', rowCount, Boolean(density)],
      ['density.rowStatus', density?.rowStatus, 'uint32', rowCount, Boolean(density)],
      ['maximumOverlaps', maximumOverlaps, 'float32', rowCount, criteria.noOverlap],
      ['overlapParameters', overlapParameters, 'float32', 1, false],
      ...Object.entries(outputs).map(
        ([name, view]) =>
          [
            name,
            view,
            name === 'output.scores' ? 'float32' : 'uint32',
            name.startsWith('output.status.') ? 1 : rowCount,
            true
          ] as const
      )
    ] as const) {
      if (!required && view === undefined) continue;
      validateRequirement(id, view != null, `${name} must be given`);
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, getOutlierInputs(this.configuration));
    const precedingOutputs: Record<string, GraphDataView> = {};
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, precedingOutputs);
      precedingOutputs[name] = view;
    }
    this.estimatedCommandNodeCount =
      rowCount === 0
        ? 3
        : 4 +
          3 * MAXIMUM_REDUCTION_NODES +
          Number(Boolean(criteria.unsupported)) +
          Number(Boolean(criteria.unsupported && !fieldDensities && !density)) +
          Number(Boolean(criteria.noOverlap)) +
          Number(Boolean(criteria.noOverlap && !overlapParameters)) +
          Number(Boolean(!parameters)) +
          Number(Boolean(criteria.oversized)) +
          (criteria.sparse ? 5 + 6 * MAXIMUM_REDUCTION_NODES : 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the evidence, fixed-tree moment reductions, classification and status passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration} = this;
    const {scene, neighbors, criteria, output} = configuration;
    const inputs = getOutlierInputs(configuration);
    const status = {
      'output.status.flaggedCount': output.status.flaggedCount,
      'output.status.invalidCount': output.status.invalidCount,
      'output.status.candidateOverflow': output.status.candidateOverflow
    };
    const rowOutputs = {
      'output.reasons': output.reasons,
      'output.mask': output.mask,
      'output.scores': output.scores,
      'output.rowStatus': output.rowStatus
    };
    validateGraphViewsBelongToGraph(
      id,
      graph,
      Object.values({...inputs, ...rowOutputs, ...status})
    );
    const useDistances = criteria.sparse || criteria.oversized;
    const readIndices =
      criteria.isolated || useDistances || (criteria.unsupported && !inputs.fieldDensities);
    validateGraphChunkBindingRanges(
      graph,
      id,
      scene.positions.length
        ? {
            ...status,
            ...rowOutputs,
            'scene.positions': scene.positions,
            'scene.scales': scene.scales,
            'scene.rotations': scene.rotations,
            'scene.opacities': scene.opacities,
            'scene.mask': scene.mask,
            'neighbors.counts': neighbors.counts,
            'neighbors.status': neighbors.status,
            'neighbors.indices': readIndices ? neighbors.indices : undefined,
            'neighbors.squaredDistances': useDistances ? neighbors.squaredDistances : undefined,
            parameters:
              useDistances ||
              criteria.isolated ||
              criteria.unsupported ||
              criteria.faint ||
              criteria.needle
                ? inputs.parameters
                : undefined,
            fieldDensities: criteria.unsupported ? inputs.fieldDensities : undefined,
            'density.rowStatus': criteria.unsupported ? inputs['density.rowStatus'] : undefined,
            maximumOverlaps: criteria.noOverlap ? inputs.maximumOverlaps : undefined,
            overlapParameters: criteria.noOverlap ? inputs.overlapParameters : undefined
          }
        : status
    );
    return getSplatOutlierNodes(graph, id, configuration, this.literals, this.overlapDefaults);
  }
}

function getOutlierInputs({
  scene,
  neighbors,
  parameters,
  fieldDensities,
  density,
  maximumOverlaps,
  overlapParameters
}: GPUSplatOutlierDetectionProps) {
  return {
    'scene.positions': scene.positions,
    'scene.scales': scene.scales,
    'scene.rotations': scene.rotations,
    'scene.opacities': scene.opacities,
    'scene.mask': scene.mask,
    'scene.colors': scene.colors,
    'scene.semanticIds': scene.semanticIds,
    'neighbors.indices': neighbors.indices,
    'neighbors.counts': neighbors.counts,
    'neighbors.squaredDistances': neighbors.squaredDistances,
    'neighbors.status': neighbors.status,
    parameters,
    fieldDensities: density?.fieldDensities ?? fieldDensities,
    'density.rowStatus': density?.rowStatus,
    maximumOverlaps,
    overlapParameters
  };
}
