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
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  COMPONENT_DENSE_WORKGROUP_DIMENSION,
  COMPONENT_WORKGROUP_SIZE,
  getComponentCommandNodeEstimate,
  validateComponentValueScale
} from '../connected-components/connected-components-parameters';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getContourBoxplotNodes, getContourBoxplotShape} from './contour-boxplot-kernels';
import {
  DEFAULT_CONTOUR_BOXPLOT_ITERATIONS,
  GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH,
  MAXIMUM_CONTOUR_BOXPLOT_CELLS,
  MAXIMUM_CONTOUR_BOXPLOT_ITERATIONS,
  MAXIMUM_CONTOUR_BOXPLOT_MEMBERS,
  MINIMUM_CONTOUR_BOXPLOT_MEMBERS
} from './contour-boxplot-parameters';

const RASTER_FIELDS = [
  'median',
  'centralLower',
  'centralUpper',
  'nonOutlierLower',
  'nonOutlierUpper',
  'validity'
] as const;
const MEMBER_FIELDS = ['depth', 'rank', 'outliers'] as const;
const TOPOLOGY_FIELDS = ['componentCounts', 'holeCounts', 'validity'] as const;
const STATUS_FIELDS = [
  'validCount',
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached'
] as const;
/** Two 16 × 16 float32 tiles in the published matrix multiply. */
const MATRIX_WORKGROUP_STORAGE_BYTES = 2048;

/** Packed one-row uint32 destinations. */
export type GPUContourBoxplotStatus = Required<
  GPUCompletenessStatusPort & GPUIterationStatusPort
> & {
  /** Number of cells observed in every member with valid settings. */
  validCount: GPUStatusScalar;
};

/** Caller-owned destinations. Member columns follow the input member order. */
export type GPUContourBoxplotOutput = {
  /** Fraction of the other-member pairs that contain each member under epsilon. */
  depth: GraphDataView<'float32'>;
  /** Zero-based depth order, descending, with ties resolved by ascending input index. */
  rank: GraphDataView<'uint32'>;
  /** One per zero-depth member with a nonempty common observation domain. */
  outliers: GraphDataView<'uint32'>;
  /** One uint32 row containing the deepest member's input index. */
  medianMember: GraphDataView<'uint32'>;
  /** Binary raster of the deepest member's iso-region. Its boundary is the median contour. */
  median: GraphDataView<'uint32'>;
  /** Intersection and union of the deepest ceil(retainedCount / 2) non-outlier regions. */
  centralLower: GraphDataView<'uint32'>;
  centralUpper: GraphDataView<'uint32'>;
  /** Intersection and union of all non-outlier regions. */
  nonOutlierLower: GraphDataView<'uint32'>;
  nonOutlierUpper: GraphDataView<'uint32'>;
  /** Common observation mask for all five result rasters. */
  validity: GraphDataView<'uint32'>;
  topology: {
    /** Counts of four-connected foreground groups in the current partitions. */
    componentCounts: GraphDataView<'uint32'>;
    /** Counts of eight-connected background groups touching neither an edge nor missing cells. */
    holeCounts: GraphDataView<'uint32'>;
    /** One where both counts are exact on a nonempty common domain. */
    validity: GraphDataView<'uint32'>;
  };
  status: GPUContourBoxplotStatus;
};

export type GPUContourBoxplotProps = {
  id?: string;
  /** Shared lattice for all members and result masks. */
  grid: GPURasterMetadata;
  /** 3–16 packed float32 bands in input and output row order. Scales must be zero or normal float32. */
  members: readonly GPURasterBufferBand<'float32'>[];
  /** Two float32 words from getGPUContourBoxplotParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Connected-component rounds per solve, 1–64. Defaults to 16. */
  maximumIterations?: number;
  output: GPUContourBoxplotOutput;
};

type ContourBoxplotSource = {
  grid: Readonly<GPURasterMetadata>;
  output: GPUContourBoxplotOutput;
  inputViews: Readonly<Record<string, GraphDataView | undefined>>;
};

// Both package entry conditions share the validated source records in this realm.
const CONTOUR_BOXPLOT_SOURCE_KEY = Symbol.for(
  '@luma-contributors/analysis/contour-boxplot-sources/v1'
);
const sharedContourBoxplotRegistry = globalThis as typeof globalThis & {
  [CONTOUR_BOXPLOT_SOURCE_KEY]?: WeakMap<object, ContourBoxplotSource>;
};
sharedContourBoxplotRegistry[CONTOUR_BOXPLOT_SOURCE_KEY] ??= new WeakMap<
  object,
  ContourBoxplotSource
>();
const contourBoxplotSources = sharedContourBoxplotRegistry[CONTOUR_BOXPLOT_SOURCE_KEY];

/** Returns the validated lattice and ports used by the vector recipe. @internal */
export function getContourBoxplotSource(boxplot: unknown): ContourBoxplotSource | undefined {
  return boxplot != null && typeof boxplot === 'object'
    ? contourBoxplotSources.get(boxplot)
    : undefined;
}

/**
 * Set band depth with j=2 and an explicit epsilon, following Whitaker, Mirzargar and Kirby (2013).
 * Containment uses separate directional mismatches relative to the pair intersection and the
 * candidate's own area. Empty denominators impose no condition. Integer cross-products compare
 * nonzero mismatch fractions against the exact value of the packed float32 epsilon.
 *
 * Per-frame: member values and validity contents, isovalue and epsilon in parameters.
 * Compile-time: id, grid, member order and calibration metadata, view bindings and shapes,
 * and the per-solve maximumIterations. All rasters retain the input affine and row order.
 *
 * Calibration uses the high float32 word of luma.gl's integer-backed double-single product
 * plus offset. A nonfinite product or calibrated high word marks the cell missing. Threshold
 * comparison uses binary32 order with the two signed zeros treated as equal.
 *
 * The common domain excludes any cell missing in at least one member. Missing or unobserved
 * cells contribute no area and open adjacent background to the exterior for hole counting.
 * Empty selections publish zero for both band bounds. With no usable common domain the result
 * has zero raster masks, topology counts, and outlier flags, NaN depths, and 0xffffffff ranks
 * and medianMember. Status.converged is one when every topology solve settles on a usable
 * domain. Status.iterationCount is the maximum rounds executed by any solve, including the
 * stabilization round for an empty domain.
 * On exhaustion, topology counts describe the current partitions and topology.validity
 * identifies the exact rows. Status.complete certifies all output, including topology.
 */
export class GPUContourBoxplot implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUContourBoxplotProps;
  private readonly cellCount: number;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUContourBoxplotProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'members',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'contour-boxplot';
    this.id = id;
    validateRequirement(id, captured.grid != null, 'grid must describe a raster lattice');
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_CONTOUR_BOXPLOT_CELLS);
    const maximumIterations = captured.maximumIterations ?? DEFAULT_CONTOUR_BOXPLOT_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      MAXIMUM_CONTOUR_BOXPLOT_ITERATIONS
    );

    validateRequirement(id, Array.isArray(captured.members), 'members must be an array of bands');
    // Snapshot the sequence before reading any band getters that could mutate the caller's array.
    const memberReferences = Array.from(captured.members);
    const memberCount = memberReferences.length;
    validateCapacity(
      id,
      'members length',
      memberCount,
      MINIMUM_CONTOUR_BOXPLOT_MEMBERS,
      MAXIMUM_CONTOUR_BOXPLOT_MEMBERS
    );
    const members = memberReferences.map((band, index) => {
      const path = `members[${index}]`;
      validateRequirement(id, band != null, `${path} must be a buffer-backed band`);
      const fields = captureConstructionFields(band, [
        'id',
        'format',
        'storage',
        'validity',
        'noDataValue',
        'scale',
        'offset'
      ]);
      validateRequirement(id, fields.storage != null, `${path} must be a buffer-backed band`);
      const storage = captureConstructionFields(fields.storage, ['kind', 'values']);
      validateRequirement(id, storage.kind === 'buffer', `${path}.storage.kind must be buffer`);
      validateRequirement(id, fields.format === 'float32', `${path}.format must be float32`);
      const member = {...fields, storage};
      validateSinglePackedView(member.storage.values, ['float32'], `${id} ${path}.storage.values`);
      validateViewLength(id, `${path}.storage.values`, member.storage.values, cellCount);
      if (member.validity !== undefined) {
        validateSinglePackedView(member.validity, ['uint32'], `${id} ${path}.validity`);
        validateViewLength(id, `${path}.validity`, member.validity, cellCount);
      }
      validateComponentValueScale(id, `${path}.scale`, member.scale ?? 1);
      validateFiniteNumber(id, `${path}.offset`, member.offset ?? 0);
      if (member.noDataValue !== undefined && !Number.isNaN(member.noDataValue)) {
        validateFiniteNumber(id, `${path}.noDataValue`, member.noDataValue);
      }
      new GPURaster({id: `${id} ${path}`, metadata: grid, bands: [member]});
      return member;
    });

    const {parameters} = captured;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, GPU_CONTOUR_BOXPLOT_PARAMETER_LENGTH);
    const sourceOutput = captured.output;
    validateRequirement(
      id,
      sourceOutput != null,
      'output must contain boxplot and topology destinations'
    );
    const outputFields = captureConstructionFields(sourceOutput, [
      ...RASTER_FIELDS,
      ...MEMBER_FIELDS,
      'medianMember',
      'topology',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.topology != null,
      'output.topology must contain member count and validity views'
    );
    validateRequirement(
      id,
      outputFields.status != null,
      'output.status must contain one-row uint32 views'
    );
    const topology = captureConstructionFields(outputFields.topology, TOPOLOGY_FIELDS);
    const status = captureWritableStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      'output.status'
    );
    const output = {...outputFields, topology, status};

    const outputs: Record<string, GraphDataView> = {};
    const validateOutput = (
      path: string,
      view: GraphDataView,
      length: number,
      format: 'uint32' | 'float32' = 'uint32'
    ) => {
      validateSinglePackedView(view, [format], `${id} ${path}`);
      validateViewLength(id, path, view, length);
      outputs[path] = view;
    };
    for (const field of RASTER_FIELDS) validateOutput(`output.${field}`, output[field], cellCount);
    for (const field of MEMBER_FIELDS) {
      validateOutput(
        `output.${field}`,
        output[field],
        memberCount,
        field === 'depth' ? 'float32' : 'uint32'
      );
    }
    validateOutput('output.medianMember', output.medianMember, 1);
    for (const field of TOPOLOGY_FIELDS)
      validateOutput(`output.topology.${field}`, topology[field], memberCount);
    for (const field of STATUS_FIELDS) validateOutput(`output.status.${field}`, status[field], 1);

    const inputs: Record<string, GraphDataView | undefined> = {parameters};
    for (const [index, member] of members.entries()) {
      inputs[`members[${index}].storage.values`] = member.storage.values;
      inputs[`members[${index}].validity`] = member.validity;
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});

    // Two no-table component solves per member. Sixteen extra member-local nodes cover
    // mask generation, hole marking and hierarchical reduction, and publication of solver state.
    const solveEstimate = getComponentCommandNodeEstimate(
      cellCount,
      maximumIterations,
      false,
      false
    );
    this.estimatedCommandNodeCount = 11 + memberCount * (1 + 2 * solveEstimate + 16);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.cellCount = cellCount;
    this.inputs = inputs;
    this.outputs = outputs;
    this.props = {id, grid, members, parameters, maximumIterations, output};
    contourBoxplotSources.set(this, {grid, output, inputViews: inputs});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const views = [...Object.values(this.inputs), ...Object.values(this.outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    const shape = getContourBoxplotShape(props.members.length, cellCount);
    validateRasterStorageBindings(graph, id, views, {
      'pair indicator matrix': shape.pairIndicatorLength * 4,
      'member indicator matrix': shape.memberIndicatorLength * 4,
      'overlap matrix': shape.pairRows * shape.memberColumns * 4,
      'contour membership bitset': cellCount * 4,
      'component adjacency offsets': (cellCount + 1) * 4,
      'component adjacency neighbors': cellCount * 4 * 4
    });
    const {limits} = graph.device;
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= COMPONENT_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= COMPONENT_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeY >= 16,
      'device must support 256-thread linear and 16 × 16 matrix workgroups'
    );
    validateMaximumCount(
      id,
      'matrix workgroup storage bytes',
      MATRIX_WORKGROUP_STORAGE_BYTES,
      limits.maxComputeWorkgroupStorageSize
    );
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      8,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'grid width',
      props.grid.width,
      COMPONENT_DENSE_WORKGROUP_DIMENSION * limits.maxComputeWorkgroupsPerDimension
    );
    validateMaximumCount(
      id,
      'grid height',
      props.grid.height,
      COMPONENT_DENSE_WORKGROUP_DIMENSION * limits.maxComputeWorkgroupsPerDimension
    );
    preflightWGSLKernelNode(graph, {
      id,
      operation: id,
      bindings: [],
      invocationCount: shape.pairIndicatorLength,
      workgroupSize: COMPONENT_WORKGROUP_SIZE
    });
    return getContourBoxplotNodes(graph, id, props, cellCount, shape);
  }
}
