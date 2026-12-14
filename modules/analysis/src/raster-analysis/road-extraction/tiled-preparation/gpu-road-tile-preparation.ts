// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getRasterJacobiLoopNodeCount} from '../../raster-expansion-utils';
import {
  getRasterIterationSlotByteLength,
  validateRasterStorageBindings
} from '../../raster-grid/raster-storage-preflight';
import {
  DEFAULT_MAXIMUM_HYSTERESIS_ITERATIONS,
  GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS,
  ROAD_EXTRACTION_THRESHOLD_COUNT
} from '../road-extraction-parameters';
import {getRoadTilePreparationNodes} from './road-tile-preparation-kernels';
import {
  GPU_ROAD_TILE_PREPARATION_MAXIMUM_ITERATIONS,
  planRoadTilePreparation,
  type GPURoadTilePreparationTile,
  type RoadPreparationWindow
} from './road-tile-preparation-layout';

const CONTRIBUTOR = 'road-tile-preparation';
const STATUS_FIELDS = [
  'complete',
  'validity',
  'converged',
  'iterationCount',
  'iterationLimitReached'
] as const;
/** Published threshold, morphology and core-extraction passes use 8 × 8 workgroups. */
const RASTER_WORKGROUP_SIZE = 8;

export type GPURoadTilePreparationMask = {
  /** Binary strong-connected weak mask before closing, one word per core cell. */
  hysteresis: GraphDataView<'uint32'>;
  /** Closed binary mask consumed by road tracing, one word per core cell. */
  values: GraphDataView<'uint32'>;
  /** Shared observation validity for both masks. Zero for missing cells. */
  validity: GraphDataView<'uint32'>;
};

export type GPURoadTilePreparationOutput = {
  /** Caller-owned core-sized destinations, in the order of the input tiles. */
  tiles: readonly GPURoadTilePreparationMask[];
  status: Required<GPUCompletenessStatusPort & GPUIterationStatusPort> & {
    /** One if the two probability thresholds form a usable ordered interval. */
    validity: GPUStatusScalar;
  };
};

export type GPURoadTilePreparationProps = {
  id?: string;
  /** Shared overview-level grid dimensions. Preparation uses pixel distances only. */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  tiles: readonly GPURoadTilePreparationTile[];
  /** Two float32 values, lowThreshold then highThreshold. */
  thresholds: GraphDataView<'float32'>;
  /** Square closing radius in pixels, 0 through 8. Default 1. */
  closingRadius?: number;
  /** Propagation rounds per window, 1 through 1024. Defaults to 64. */
  maximumIterations?: number;
  output: GPURoadTilePreparationOutput;
};

/**
 * Prepares probability tile cores for road tracing without readback. Hysteresis crosses side and
 * corner seams only at the same grade. Closing uses both passes' full halo and treats unowned
 * cells as missing. Clamping applies at the actual dataset edge.
 *
 * Per-frame: probability samples, source validity and both thresholds. Compile-time: grid extent,
 * tile and output layouts, grade, source calibration, closing radius and maximumIterations.
 * Complete certifies all tile masks. On budget exhaustion, closing consumes the current
 * reconstruction, including every strong seed and the weak cells reached within the budget.
 * iterationCount is the maximum executed round count across windows, including verification.
 * An invalid threshold pair publishes zero masks with source observation validity and clears
 * complete, validity, converged and iterationLimitReached.
 */
export class GPURoadTilePreparation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly windows: readonly RoadPreparationWindow[];
  private readonly thresholds: GraphDataView<'float32'>;
  private readonly closingRadius: number;
  private readonly maximumIterations: number;
  private readonly output: GPURoadTilePreparationOutput;
  private readonly views: readonly GraphDataView[];

  constructor(original: GPURoadTilePreparationProps) {
    const props = captureConstructionFields(original, [
      'id',
      'grid',
      'tiles',
      'thresholds',
      'closingRadius',
      'maximumIterations',
      'output'
    ]);
    const id = props.id ?? CONTRIBUTOR;
    const identity = {id, contributor: CONTRIBUTOR};
    const closingRadius = props.closingRadius ?? 1;
    const maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_HYSTERESIS_ITERATIONS;
    validateCapacity(
      id,
      'closingRadius',
      closingRadius,
      0,
      GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      GPU_ROAD_TILE_PREPARATION_MAXIMUM_ITERATIONS
    );
    const windows = planRoadTilePreparation(id, props.grid, props.tiles, closingRadius);
    const thresholds = props.thresholds;
    validateSinglePackedView(thresholds, ['float32'], identity, 'thresholds');
    validateViewLength(id, 'thresholds', thresholds, ROAD_EXTRACTION_THRESHOLD_COUNT);

    validateRequirement(
      id,
      props.output != null,
      'output must contain tile destinations and status'
    );
    const outputFields = captureConstructionFields(props.output, ['tiles', 'status']);
    // Check the container without narrowing away the declared destination element type.
    const hasTileDestinations: boolean = Array.isArray(outputFields.tiles);
    validateRequirement(
      id,
      hasTileDestinations,
      'output.tiles must be an array of core destinations'
    );
    const tiles = windows.flatMap(window => window.tiles);
    validateCapacity(
      id,
      'output.tiles.length',
      outputFields.tiles.length,
      tiles.length,
      tiles.length
    );
    validateRequirement(
      id,
      outputFields.status != null,
      'output.status must contain five uint32 scalars'
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const inputs: Record<string, GraphDataView | undefined> = {thresholds};
    const outputs: Record<string, GraphDataView> = {};
    const outputTiles: GPURoadTilePreparationMask[] = [];
    for (const {tileIndex, width, height, input} of tiles) {
      const cellCount = width * height;
      const inputPath = `tiles[${tileIndex}].input`;
      validateSinglePackedView(
        input.storage.values,
        ['float32'],
        identity,
        `${inputPath}.storage.values`
      );
      validateViewLength(id, `${inputPath}.storage.values`, input.storage.values, cellCount);
      inputs[`${inputPath}.storage.values`] = input.storage.values;
      if (input.validity !== undefined) {
        validateSinglePackedView(input.validity, ['uint32'], identity, `${inputPath}.validity`);
        validateViewLength(id, `${inputPath}.validity`, input.validity, cellCount);
        inputs[`${inputPath}.validity`] = input.validity;
      }

      const path = `output.tiles[${tileIndex}]`;
      const destination = outputFields.tiles[tileIndex];
      validateRequirement(
        id,
        destination != null,
        `${path} must contain hysteresis, values and validity`
      );
      const captured = captureConstructionFields(destination, ['hysteresis', 'values', 'validity']);
      for (const name of ['hysteresis', 'values', 'validity'] as const) {
        const view = captured[name];
        validateSinglePackedView(view, ['uint32'], identity, `${path}.${name}`);
        validateViewLength(id, `${path}.${name}`, view, cellCount);
        outputs[`${path}.${name}`] = view;
      }
      const validityBuffer = getGraphViewBufferIdentity(captured.validity);
      validateRequirement(
        id,
        [captured.hysteresis, captured.values].every(
          view => getGraphViewBufferIdentity(view) !== validityBuffer
        ),
        `${path}.validity must use a separate buffer from hysteresis and values`
      );
      outputTiles[tileIndex] = captured;
    }
    const statusViews: Record<string, GraphDataView> = {};
    for (const field of STATUS_FIELDS) {
      const path = `output.status.${field}`;
      const view = status[field];
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
      statusViews[path] = view;
    }
    Object.assign(outputs, statusViews);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});

    // Three fills, reconstruction initialization/publication, two adapters and up to two closing
    // nodes per window, plus the gated reconstruction loop. Each tile needs six passes.
    const windowNodes = 9 + getRasterJacobiLoopNodeCount(maximumIterations + 1);
    this.estimatedCommandNodeCount = 2 + 6 * tiles.length + windowNodes * windows.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.windows = windows;
    this.thresholds = thresholds;
    this.closingRadius = closingRadius;
    this.maximumIterations = maximumIterations;
    this.output = {tiles: outputTiles, status};
    this.views = [
      ...Object.values(inputs).filter(view => view !== undefined),
      ...Object.values(outputs)
    ];
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const id = this.id;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must be WebGPU');
    const limits = graph.device.limits;
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= 7,
      'graph.device maxStorageBuffersPerShaderStage must be at least 7'
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= RASTER_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeY >= RASTER_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= RASTER_WORKGROUP_SIZE ** 2,
      'graph.device must support 8 × 8 raster workgroups'
    );
    const maximumAxis = RASTER_WORKGROUP_SIZE * limits.maxComputeWorkgroupsPerDimension;
    const maximumWidth = Math.max(...this.windows.map(window => window.width));
    const maximumHeight = Math.max(...this.windows.map(window => window.height));
    validateCapacity(id, 'tiles padded window width', maximumWidth, 1, maximumAxis);
    validateCapacity(id, 'tiles padded window height', maximumHeight, 1, maximumAxis);
    validateRasterStorageBindings(graph, id, this.views, {
      'road reconstruction plane':
        4 * Math.max(...this.windows.map(window => window.width * window.height)),
      'road reconstruction iteration gates': getRasterIterationSlotByteLength(
        this.maximumIterations + 1
      ),
      'road preparation state': 16
    });
    return getRoadTilePreparationNodes(
      graph,
      id,
      this.windows,
      this.thresholds,
      this.closingRadius,
      this.maximumIterations,
      this.output
    );
  }
}
