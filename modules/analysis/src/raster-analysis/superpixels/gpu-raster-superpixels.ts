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
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getComponentFlattenPassCount} from '../../analysis-core/kernels/raster-component-forest';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  DEFAULT_SUPERPIXEL_REFINEMENT_ITERATIONS,
  getSuperpixelRefinementNodeCount,
  MAXIMUM_SUPERPIXEL_REFINEMENT_CLASS_COUNT,
  MAXIMUM_SUPERPIXEL_REFINEMENT_ITERATIONS,
  SUPERPIXEL_REFINEMENT_GATE_BYTES,
  SUPERPIXEL_REFINEMENT_REDUCTION_STORAGE_BYTES,
  SUPERPIXEL_REFINEMENT_REDUCTION_WORKGROUP_SIZE,
  SUPERPIXEL_REFINEMENT_REGION_WORDS,
  SUPERPIXEL_REFINEMENT_STATE_WORDS
} from './superpixel-refinement-parameters';
import {SUPERPIXEL_COMPONENT_STATE_WORDS} from './superpixels-connectivity';
import {getRasterSuperpixelNodes} from './superpixels-nodes';
import {
  DEFAULT_SUPERPIXEL_CONNECTIVITY_ITERATIONS,
  DEFAULT_SUPERPIXEL_ITERATIONS,
  GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH,
  MAXIMUM_SUPERPIXEL_CELL_COUNT,
  MAXIMUM_SUPERPIXEL_FEATURE_COUNT,
  MAXIMUM_SUPERPIXEL_ITERATIONS,
  MAXIMUM_SUPERPIXEL_SEED_SPACING,
  SUPERPIXEL_CENTER_WORDS,
  SUPERPIXEL_STATE_WORDS,
  SUPERPIXEL_WORKGROUP_SIZE,
  SUPERPIXEL_WORKGROUP_STORAGE_BYTES
} from './superpixels-parameters';

const OPERATION = 'GPURasterSuperpixels';
const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'approximation'
] as const;
const REFINEMENT_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'unresolvedCount',
  'invalidCount'
] as const;

export type GPURasterSuperpixelsStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort
>;

export type GPURasterSuperpixelRefinement = {
  /** Per-cell seed classes in [0, classCount), or 0xffffffff for no seed. */
  seeds: GraphDataView<'uint32'>;
  /**
   * Per-cell [right, down] face affinities. Finite nonnegative float32, with zero disabling a
   * face. Only faces between valid cells in different regions are used. A face works both ways.
   */
  weights: GraphDataView<'float32x2'>;
  /** Number of classes, 1 through 8. */
  classCount: number;
  /** Propagation rounds, 0 through 64, default 32. */
  maximumIterations?: number;
};

export type GPURasterSuperpixelRefinementStatus = Required<
  GPUIterationStatusPort &
    GPUCompletenessStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
    GPUInvalidStatusPort
>;

export type GPURasterSuperpixelRefinementOutput = {
  /** Row-major classes, or 0xffffffff for missing and unresolved cells. */
  classLabels: GraphDataView<'uint32'>;
  /** One where the class raster contains a class, including provisional winners on budget exit. */
  validity: GraphDataView<'uint32'>;
  /** Per-cell codes from GPU_RASTER_SUPERPIXEL_CLASS_DIAGNOSTICS. */
  diagnostics: GraphDataView<'uint32'>;
  /**
   * converged certifies a fixed point on the current partition. complete additionally requires
   * complete SLIC, zero unresolved regions and zero rejected input rows. unresolvedCount counts
   * valid regions without a class. invalidCount counts valid cells with an out-of-range seed or
   * a nonfinite or negative affinity on an owned cross-region face. Each cell counts once.
   * With invalid SLIC parameters all six words are zero.
   */
  status: GPURasterSuperpixelRefinementStatus;
};

export type GPURasterSuperpixelsOutput = {
  /** Row-major seed IDs or minimum-cell component IDs. Missing is 0xffffffff. */
  labels: GraphDataView<'uint32'>;
  /** One for every usable, labeled cell and zero for missing cells. */
  validity: GraphDataView<'uint32'>;
  /**
   * iterationCount sums executed clustering and (if selected) component rounds.
   * converged and complete certify both selected stages. iterationLimitReached is one if either
   * selected stage spent its budget without converging. approximation identifies bounded SLIC.
   * With invalid runtime compactness all five words are zero and the raster is entirely missing.
   */
  status: GPURasterSuperpixelsStatus;
  /** Required exactly when refinement is supplied. */
  refinement?: GPURasterSuperpixelRefinementOutput;
};

export type GPURasterSuperpixelsProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** One to four packed float32 bands with identity calibration. Pack nodata in parameters. */
  bands: readonly GPURasterBufferBand<'float32'>[];
  /** Tile width and height in cells, 1 through 32. */
  seedSpacing: number;
  /** Packed float32 compactness and per-band nodata, see getGPURasterSuperpixelsParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Four-connected component splitting (default) or raw seed labels. */
  connectivity?: 4 | 'none';
  /** Clustering rounds, 1 through 64, default 10. */
  maximumIterations?: number;
  /** Four-connectivity rounds, 1 through 64, default 32. */
  maximumConnectivityIterations?: number;
  /** Optional seeded class propagation over the four-connected partition. */
  refinement?: GPURasterSuperpixelRefinement;
  output: GPURasterSuperpixelsOutput;
};

type RasterSuperpixelNodeProps = GPURasterSuperpixelsProps & {
  connectivity: 4 | 'none';
  maximumIterations: number;
  refinement?: Required<GPURasterSuperpixelRefinement>;
};

/**
 * Bounded SLIC on the pixel grid. Tiles start at row/column zero, each seed starts at
 * floor(seedSpacing / 2) inside its tile, clamped at the raster edge. It takes that cell's
 * feature vector (zero if missing). Empty clusters keep their previous center. Each pixel
 * considers seeds from its tile and its eight neighboring tiles. Lower seed IDs win ties.
 *
 * The squared distance is squared feature distance plus (compactness / seedSpacing)^2 times
 * squared pixel-index distance. The grid affine locates result cells in the source raster.
 * Feature values must be finite in [-2^50, 2^50]. Bands can declare validity. Set raw nodata
 * in the parameter packer's noDataValues and omit the bands' noDataValue metadata.
 * A cell needs all bands. No color conversion, normalization or image resampling is applied.
 *
 * With connectivity 4, each equal-label region is split into four-connected components.
 * Component IDs are minimum row-major cell indices. Connectivity budget exit retains the
 * four-connected groups joined so far. Clustering budget exit retains its last assignment.
 * With connectivity 'none', labels are zero-based row-major seed IDs and may be disconnected.
 *
 * Optional refinement holds each consistently seeded region at its seed class. Other regions
 * take the unique class with the strongest path from a seed. A path starts in a consistently
 * seeded region and every subsequent region must be unseeded. Path strength is the least face
 * affinity on the path, maximized over those paths. Equal positive strengths leave a region
 * unclassified. Regions with conflicting or out-of-range seeds block propagation. Missing cells
 * and disabled or rejected faces carry no influence. Budget exit publishes the current classes
 * and reports exhaustion. The semantic raster and its status are separate from the SLIC outputs.
 *
 * Compile-time: grid, band metadata and view layouts, seedSpacing, connectivity, both budgets.
 * Refinement also fixes its class count and round budget at construction.
 * Per-frame: feature, validity, parameter, seed and face affinity contents. Outputs are caller-owned.
 */
export class GPURasterSuperpixels implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: RasterSuperpixelNodeProps;
  private readonly cellCount: number;
  private readonly seedCount: number;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPURasterSuperpixelsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'bands',
      'seedSpacing',
      'parameters',
      'connectivity',
      'maximumIterations',
      'maximumConnectivityIterations',
      'refinement',
      'output'
    ]);
    const id = captured.id ?? 'raster-superpixels';
    this.id = id;
    validateRequirement(id, captured.grid != null, 'grid must supply raster dimensions and affine');
    const gridFields = captureConstructionFields(captured.grid, [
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
      Array.isArray(gridFields.affine),
      'grid affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_SUPERPIXEL_CELL_COUNT);
    const {
      seedSpacing,
      parameters,
      connectivity = 4,
      maximumIterations = DEFAULT_SUPERPIXEL_ITERATIONS
    } = captured;
    validateCapacity(id, 'seedSpacing', seedSpacing, 1, MAXIMUM_SUPERPIXEL_SEED_SPACING);
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_SUPERPIXEL_ITERATIONS);
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 'none',
      "connectivity must be 4 or 'none'"
    );
    validateRequirement(
      id,
      connectivity === 4 || captured.maximumConnectivityIterations === undefined,
      'maximumConnectivityIterations requires connectivity 4'
    );
    const maximumConnectivityIterations =
      captured.maximumConnectivityIterations ?? DEFAULT_SUPERPIXEL_CONNECTIVITY_ITERATIONS;
    if (connectivity === 4) {
      validateCapacity(
        id,
        'maximumConnectivityIterations',
        maximumConnectivityIterations,
        1,
        MAXIMUM_SUPERPIXEL_ITERATIONS
      );
    }

    const sourceBands = captured.bands;
    validateRequirement(id, Array.isArray(sourceBands), 'bands must be an array');
    const bandCount = sourceBands.length;
    validateCapacity(id, 'bands length', bandCount, 1, MAXIMUM_SUPERPIXEL_FEATURE_COUNT);
    const bands = Array.from({length: bandCount}, (_, bandIndex) =>
      captureFeatureBand(id, sourceBands[bandIndex], bandIndex, cellCount)
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH);

    validateRequirement(
      id,
      captured.output != null,
      'output must contain labels, validity and status'
    );
    const ports = captureConstructionFields(captured.output, [
      'labels',
      'validity',
      'status',
      'refinement'
    ]);
    validateRequirement(
      id,
      ports.status != null,
      'output.status must contain one-row uint32 views'
    );
    const status = captureWritableStatusFields(id, ports.status, STATUS_FIELDS);
    const {refinement, refinementOutput, refinementRasters, refinementStatusOutputs} =
      captureRefinement(id, captured.refinement, ports.refinement, connectivity, cellCount);
    const output = {...ports, status, refinement: refinementOutput};
    const rasterOutputs = {'output.labels': output.labels, 'output.validity': output.validity};
    const statusOutputs = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    for (const [path, view] of Object.entries({...rasterOutputs, ...statusOutputs})) {
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, path.startsWith('output.status.') ? 1 : cellCount);
    }
    const bandInputs = Object.fromEntries([
      ['parameters', parameters],
      ...bands.flatMap((band, index) => [
        [`bands[${index}].storage.values`, band.storage.values],
        [`bands[${index}].validity`, band.validity]
      ])
    ]) as Record<string, GraphDataView | undefined>;
    const inputs = refinement
      ? {
          ...bandInputs,
          'refinement.seeds': refinement.seeds,
          'refinement.weights': refinement.weights
        }
      : bandInputs;
    const outputs = {
      ...rasterOutputs,
      ...statusOutputs,
      ...refinementRasters,
      ...refinementStatusOutputs
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, rasterOutputs, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, statusOutputs, {strictAlignedBindings: true});
    if (refinement) {
      validateDisjointWritableViews(id, refinementRasters, {strictAlignedBindings: true});
      validateDisjointWritableViews(id, refinementStatusOutputs, {strictAlignedBindings: true});
    }

    this.cellCount = cellCount;
    this.seedCount = Math.ceil(grid.width / seedSpacing) * Math.ceil(grid.height / seedSpacing);
    // Gather bands, seed, initialize control, three passes per round, then two publications.
    // Connectivity adds initialization, four nodes per round and bounded pointer doubling.
    this.estimatedCommandNodeCount =
      bands.length +
      4 +
      maximumIterations * 3 +
      (connectivity === 4
        ? 1 + 4 * maximumConnectivityIterations + getComponentFlattenPassCount(cellCount)
        : 0) +
      (refinement ? getSuperpixelRefinementNodeCount(refinement.maximumIterations) : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.props = {
      grid,
      bands,
      seedSpacing,
      parameters,
      connectivity,
      maximumIterations,
      maximumConnectivityIterations: connectivity === 4 ? maximumConnectivityIterations : undefined,
      refinement,
      output
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, seedCount, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    const refinementScoreCount = props.refinement ? cellCount * props.refinement.classCount : 0;
    validateRasterStorageBindings(graph, id, views, {
      'packed feature raster': cellCount * props.bands.length * 4,
      'raster cell plane': cellCount * 4,
      'seed centers': seedCount * SUPERPIXEL_CENTER_WORDS * 4,
      'iteration state': SUPERPIXEL_STATE_WORDS * 4,
      'indirect gates': 24,
      ...(props.connectivity === 4
        ? {'component state': SUPERPIXEL_COMPONENT_STATE_WORDS * 4, 'component gate': 12}
        : {}),
      ...(props.refinement
        ? {
            'refinement seed or result plane': cellCount * SUPERPIXEL_REFINEMENT_REGION_WORDS * 4,
            'refinement score or proposal plane': refinementScoreCount * 4,
            'refinement state': SUPERPIXEL_REFINEMENT_STATE_WORDS * 4,
            'refinement gate': SUPERPIXEL_REFINEMENT_GATE_BYTES
          }
        : {})
    });
    const {limits} = graph.device;
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      props.connectivity === 4 ? 7 : 6,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'centroid workgroup storage bytes',
      SUPERPIXEL_WORKGROUP_STORAGE_BYTES,
      limits.maxComputeWorkgroupStorageSize
    );
    const preflight = (invocationCount: number, workgroupSize = SUPERPIXEL_WORKGROUP_SIZE) =>
      preflightWGSLKernelNode(graph, {
        id,
        operation: id,
        bindings: [],
        invocationCount,
        workgroupSize
      });
    preflight(cellCount);
    preflight(seedCount * SUPERPIXEL_WORKGROUP_SIZE);
    if (props.refinement) {
      validateMaximumCount(
        id,
        'refinement reduction workgroup storage bytes',
        SUPERPIXEL_REFINEMENT_REDUCTION_STORAGE_BYTES,
        limits.maxComputeWorkgroupStorageSize
      );
      preflight(refinementScoreCount);
      preflight(cellCount, SUPERPIXEL_REFINEMENT_REDUCTION_WORKGROUP_SIZE);
    }
    return getRasterSuperpixelNodes(graph, id, OPERATION, props, cellCount, seedCount);
  }
}

function captureRefinement(
  id: string,
  refinementInput: GPURasterSuperpixelRefinement | undefined,
  outputInput: GPURasterSuperpixelRefinementOutput | undefined,
  connectivity: 4 | 'none',
  cellCount: number
) {
  if (refinementInput === undefined) {
    validateRequirement(id, outputInput === undefined, 'output.refinement requires refinement');
    return {};
  }
  validateRequirement(
    id,
    refinementInput !== null && typeof refinementInput === 'object',
    'refinement must be an object with seeds, weights and classCount'
  );
  validateRequirement(id, connectivity === 4, 'refinement requires connectivity 4');
  const fields = captureConstructionFields(refinementInput, [
    'seeds',
    'weights',
    'classCount',
    'maximumIterations'
  ]);
  const {
    seeds,
    weights,
    classCount,
    maximumIterations = DEFAULT_SUPERPIXEL_REFINEMENT_ITERATIONS
  } = fields;
  validateCapacity(
    id,
    'refinement.classCount',
    classCount,
    1,
    MAXIMUM_SUPERPIXEL_REFINEMENT_CLASS_COUNT
  );
  validateCapacity(
    id,
    'refinement.maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_SUPERPIXEL_REFINEMENT_ITERATIONS
  );
  validateSinglePackedView(seeds, ['uint32'], `${id} refinement.seeds`);
  validateViewLength(id, 'refinement.seeds', seeds, cellCount);
  validateSinglePackedView(weights, ['float32x2'], `${id} refinement.weights`);
  validateViewLength(id, 'refinement.weights', weights, cellCount);
  validateRequirement(
    id,
    outputInput !== null && typeof outputInput === 'object',
    'output.refinement must be an object with classLabels, validity, diagnostics and status'
  );
  const ports = captureConstructionFields(outputInput, [
    'classLabels',
    'validity',
    'diagnostics',
    'status'
  ]);
  validateRequirement(
    id,
    ports.status !== null && typeof ports.status === 'object',
    'output.refinement.status must be an object with one-row uint32 views'
  );
  const status = captureWritableStatusFields(
    id,
    ports.status,
    REFINEMENT_STATUS_FIELDS,
    'output.refinement.status'
  );
  const refinementRasters = {
    'output.refinement.classLabels': ports.classLabels,
    'output.refinement.validity': ports.validity,
    'output.refinement.diagnostics': ports.diagnostics
  };
  const refinementStatusOutputs = Object.fromEntries(
    REFINEMENT_STATUS_FIELDS.map(name => [`output.refinement.status.${name}`, status[name]])
  );
  for (const [path, view] of Object.entries({...refinementRasters, ...refinementStatusOutputs})) {
    validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
    validateViewLength(
      id,
      path,
      view,
      path.startsWith('output.refinement.status.') ? 1 : cellCount
    );
  }
  return {
    refinement: {seeds, weights, classCount, maximumIterations},
    refinementOutput: {...ports, status},
    refinementRasters,
    refinementStatusOutputs
  };
}

function captureFeatureBand(
  id: string,
  band: GPURasterBufferBand<'float32'>,
  bandIndex: number,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  const path = `bands[${bandIndex}]`;
  validateRequirement(id, band != null, `${path} must be a buffer-backed float32 band`);
  const captured = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  const storage =
    captured.storage && captureConstructionFields(captured.storage, ['kind', 'values']);
  validateRequirement(id, storage?.kind === 'buffer', `${path}.storage.kind must be buffer`);
  validateRequirement(id, captured.format === 'float32', `${path}.format must be float32`);
  validateRequirement(
    id,
    (captured.scale ?? 1) === 1 && (captured.offset ?? 0) === 0,
    `${path}.scale and offset must be identity (1 and 0)`
  );
  validateRequirement(
    id,
    captured.noDataValue === undefined,
    `${path}.noDataValue must be omitted; pack raw sentinels with noDataValues`
  );
  const {values} = storage;
  validateSinglePackedView(values, ['float32'], `${id} ${path}.storage.values`);
  validateViewLength(id, `${path}.storage.values`, values, cellCount);
  if (captured.validity !== undefined) {
    validateSinglePackedView(captured.validity, ['uint32'], `${id} ${path}.validity`);
    validateViewLength(id, `${path}.validity`, captured.validity, cellCount);
  }
  return {
    id: captured.id,
    format: 'float32',
    storage: {kind: 'buffer', values},
    validity: captured.validity
  };
}
