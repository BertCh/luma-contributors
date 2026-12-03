// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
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

export type GPURasterSuperpixelsStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort
>;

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
  output: GPURasterSuperpixelsOutput;
};

type RasterSuperpixelNodeProps = GPURasterSuperpixelsProps & {
  connectivity: 4 | 'none';
  maximumIterations: number;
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
 * Compile-time: grid, band metadata and view layouts, seedSpacing, connectivity, both budgets.
 * Per-frame: feature, validity and parameter contents. Outputs are caller-owned.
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
    validateRequirement(id, Array.isArray(gridFields.affine), 'grid affine must be six finite values');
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
    const ports = captureConstructionFields(captured.output, ['labels', 'validity', 'status']);
    validateRequirement(id, ports.status != null, 'output.status must contain one-row uint32 views');
    const status = captureWritableStatusFields(id, ports.status, STATUS_FIELDS);
    const output = {...ports, status};
    const rasterOutputs = {'output.labels': output.labels, 'output.validity': output.validity};
    const statusOutputs = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    const outputs = {...rasterOutputs, ...statusOutputs};
    for (const [path, view] of Object.entries(outputs)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, path.startsWith('output.status.') ? 1 : cellCount);
    }
    const inputs = Object.fromEntries([
      ['parameters', parameters],
      ...bands.flatMap((band, index) => [
        [`bands[${index}].storage.values`, band.storage.values],
        [`bands[${index}].validity`, band.validity]
      ])
    ]) as Record<string, GraphDataView | undefined>;
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, rasterOutputs, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, statusOutputs, {strictAlignedBindings: true});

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
        : 0);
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
      output
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, seedCount, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    validateRasterStorageBindings(graph, id, views, {
      'packed feature raster': cellCount * props.bands.length * 4,
      'raster cell plane': cellCount * 4,
      'seed centers': seedCount * SUPERPIXEL_CENTER_WORDS * 4,
      'iteration state': SUPERPIXEL_STATE_WORDS * 4,
      'indirect gates': 24,
      ...(props.connectivity === 4
        ? {'component state': SUPERPIXEL_COMPONENT_STATE_WORDS * 4, 'component gate': 12}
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
    const preflight = (invocationCount: number) =>
      preflightWGSLKernelNode(graph, {
        id,
        operation: id,
        bindings: [],
        invocationCount,
        workgroupSize: SUPERPIXEL_WORKGROUP_SIZE
      });
    preflight(cellCount);
    preflight(seedCount * SUPERPIXEL_WORKGROUP_SIZE);
    return getRasterSuperpixelNodes(graph, id, OPERATION, props, cellCount, seedCount);
  }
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
