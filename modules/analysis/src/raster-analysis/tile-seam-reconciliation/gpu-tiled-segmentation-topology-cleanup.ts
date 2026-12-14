// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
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
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  CLEANUP_STATUS_FIELDS,
  snapshotCleanupProbability,
  snapshotCleanupShape,
  type GPUSegmentationTopologyCleanupOutput,
  type GPUSegmentationTopologyCleanupProps
} from '../segmentation-topology-cleanup/gpu-segmentation-topology-cleanup';
import {getCleanupComponentNodeCount} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-components';
import {GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-parameters';
import {captureTileBounds} from './gpu-tile-seam-reconciliation';
import {
  captureTileSeamEvidence,
  type GPUTileSeamEvidence,
  validateSeamEvidenceModes
} from './tile-seam-evidence';
import {getSeamSegments, type SeamTileLayout, validateDisjointSeamTiles} from './tile-seam-layout';
import {getSeamCommandNodeEstimate, MAXIMUM_SEAM_TILE_COUNT} from './tile-seam-parameters';
import {getTiledSegmentationCleanupNodes} from './tiled-segmentation-cleanup-nodes';

const ID = 'tiled-segmentation-topology-cleanup';
const OPERATION = 'GPUTiledSegmentationTopologyCleanup';

/** Inherited cleanup allowance, rounded up for the two persistence graphs and four solvers. */
const GLOBAL_CLEANUP_COMMAND_NODE_ALLOWANCE = 6144;
/** Two fills, four preparation nodes and four status publications. */
const MOSAIC_FIXED_NODE_COUNT = 10;
/** Tile masking, prepared labels, dense assembly and tile status accumulation. */
const MOSAIC_NODE_COUNT_PER_TILE = 4;
const CLEANUP_PLANES = ['classes', 'instanceIds', 'validity'] as const;

export type GPUTiledSegmentationTopologyCleanupTile = {
  /** Half-open core bounds in global pixel coordinates, excluding any halo. */
  pixelBounds: GPURasterPixelBounds;
  /** Output of a tile-local GPUSegmentationTopologyCleanup. */
  cleanup: GPUSegmentationTopologyCleanupOutput;
  /** Required on every tile in a multi-tile run. Use one common mode. */
  seamEvidence?: GPUTileSeamEvidence;
};

/** Caller-owned dense global planes and the corresponding four scalar status destinations. */
export type GPUTiledSegmentationTopologyCleanupOutput = GPUSegmentationTopologyCleanupOutput;

export type GPUTiledSegmentationTopologyCleanupProps = Pick<
  GPUSegmentationTopologyCleanupProps,
  'id' | 'grid' | 'probability' | 'parameters' | 'maximumIterations' | 'forbiddenAdjacencies'
> & {
  tiles: readonly GPUTiledSegmentationTopologyCleanupTile[];
  output: GPUTiledSegmentationTopologyCleanupOutput;
};

type PlannedCleanupTile = SeamTileLayout & GPUTiledSegmentationTopologyCleanupTile;

/** @internal */
export type TiledSegmentationCleanupPlan = {
  id: string;
  operation: string;
  shape: ReturnType<typeof snapshotCleanupShape>;
  probability: GPUSegmentationTopologyCleanupProps['probability'];
  parameters: GraphDataView<'float32'>;
  tiles: readonly PlannedCleanupTile[];
  output: GPUTiledSegmentationTopologyCleanupOutput;
};

/**
 * Reconciles tile-local foreground instances and evaluates cleanup on the global grid.
 *
 * Per-frame: cleanup planes and status, evidence, the global probability band and settings.
 * Compile-time: id, grid and bounds, probability metadata, evidence mode, forbidden adjacency
 * table, maximumIterations (1–64 for each local, seam and cleanup solve), and view layouts.
 * Tile count and iteration budget together must fit the graph command limit.
 *
 * Global missing observations are excluded before recomputing four-connected components within
 * each tile instance. A local instance can contain several classes. Only equal-class foreground
 * edges with explicit evidence can join components at a seam. An exhausted local solve submits
 * eligible cells as singleton labels and clears completeness. Valid background remains zero and
 * uncovered cells are missing. In a multi-tile result, surviving foreground IDs are one plus
 * their reconciled minimum global cell index. Hole fills
 * inherit their donor's ID. The assembled scores preserve original probabilities consistent with
 * the tile mask and project other valid scores to the closest admissible side of the global cut.
 * At a zero cut, multi-tile cleanup uses the smallest positive normal float32 as the effective
 * cut so valid background and foreground are both representable. Local decisions are already
 * applied and can affect global persistence relative to a fresh run on the original proposals.
 *
 * One tile copies labels, validity and all status words exactly. Across multiple tiles,
 * iterationCount is the greatest stage count, converged is the conjunction, and
 * iterationLimitReached is the disjunction. Complete requires complete tiles, complete
 * reconciliation and complete global cleanup. An incomplete stage still publishes its result.
 */
export class GPUTiledSegmentationTopologyCleanup implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: TiledSegmentationCleanupPlan;
  private readonly pairCount: number;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(input: GPUTiledSegmentationTopologyCleanupProps) {
    const props = captureConstructionFields(input, [
      'id',
      'grid',
      'probability',
      'parameters',
      'tiles',
      'maximumIterations',
      'forbiddenAdjacencies',
      'output'
    ]);
    const id = props.id ?? ID;
    const shape = snapshotCleanupShape(id, {
      ...props,
      // The global solve gets one addressable ID per cell after reading the captured grid shape.
      instanceCount: 1
    });
    const {grid, cellCount, maximumIterations} = shape;
    const probability = snapshotCleanupProbability(id, props.probability);
    validatePackedView(
      id,
      'probability.storage.values',
      probability.storage.values,
      'float32',
      cellCount
    );
    if (probability.validity !== undefined) {
      validatePackedView(id, 'probability.validity', probability.validity, 'uint32', cellCount);
    }
    validatePackedView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH
    );
    validateRequirement(id, Array.isArray(props.tiles), 'tiles must be an array of tile cores');
    const tiles = Array.from(props.tiles);
    validateCapacity(id, 'tiles.length', tiles.length, 1, MAXIMUM_SEAM_TILE_COUNT);

    const inputs: Record<string, GraphDataView | undefined> = {
      'probability.storage.values': probability.storage.values,
      'probability.validity': probability.validity,
      parameters: props.parameters
    };
    let tileCellCount = 0;
    const plannedTiles = tiles.map((tile, tileIndex): PlannedCleanupTile => {
      const path = `tiles[${tileIndex}]`;
      validateRequirement(
        id,
        tile != null && typeof tile === 'object',
        `${path} must describe a tile core`
      );
      const captured = captureConstructionFields(tile, ['pixelBounds', 'cleanup', 'seamEvidence']);
      const pixelBounds = captureTileBounds(id, path, captured.pixelBounds, grid);
      const width = pixelBounds[2] - pixelBounds[0];
      const height = pixelBounds[3] - pixelBounds[1];
      const length = width * height;
      const cellOffset = tileCellCount;
      tileCellCount += length;
      const cleanup = captureCleanupPorts(id, `${path}.cleanup`, captured.cleanup, length);
      validateRequirement(
        id,
        tiles.length === 1 || captured.seamEvidence !== undefined,
        `${path}.seamEvidence is required for multiple tiles`
      );
      const seamEvidence =
        captured.seamEvidence === undefined
          ? undefined
          : captureTileSeamEvidence(id, `${path}.seamEvidence`, captured.seamEvidence, length);
      Object.assign(inputs, getCleanupViews(`${path}.cleanup`, cleanup));
      inputs[`${path}.seamEvidence.values`] = seamEvidence?.values;
      return {tileIndex, pixelBounds, width, height, cellOffset, cleanup, seamEvidence};
    });
    validateSeamEvidenceModes(id, plannedTiles);
    validateDisjointSeamTiles(id, plannedTiles);
    const output = captureCleanupPorts(id, 'output', props.output, cellCount);
    const outputs = getCleanupViews('output', output);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateRasterWritableDispatches(id, [], Object.values(outputs), [
      // The existing global cleanup publishes these two planes together.
      {inputs: [], outputs: tiles.length === 1 ? [] : [output.classes, output.instanceIds]}
    ]);

    const seams = tiles.length > 1 ? getSeamSegments(plannedTiles, 4) : [];
    this.pairCount = seams.reduce((count, seam) => count + seam.length, 0);
    this.estimatedCommandNodeCount =
      tiles.length === 1
        ? 2 * CLEANUP_PLANES.length + CLEANUP_STATUS_FIELDS.length
        : GLOBAL_CLEANUP_COMMAND_NODE_ALLOWANCE +
          MOSAIC_FIXED_NODE_COUNT +
          (MOSAIC_NODE_COUNT_PER_TILE + getCleanupComponentNodeCount(maximumIterations)) *
            tiles.length +
          getSeamCommandNodeEstimate(
            tileCellCount,
            tiles.length,
            tiles.length,
            seams.length,
            maximumIterations
          );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.plan = {
      id,
      operation: OPERATION,
      shape,
      probability,
      parameters: props.parameters,
      tiles: plannedTiles,
      output
    };
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
  }

  /** Declares graph-owned scratch and writes only the caller's supplied output views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    const {cellCount, paddedGrid} = plan.shape;
    const multiTile = plan.tiles.length > 1;
    if (multiTile) {
      const {limits} = graph.device;
      validateMaximumCount(
        id,
        'storage bindings per shader stage',
        8,
        limits.maxStorageBuffersPerShaderStage
      );
      validateRequirement(
        id,
        limits.maxComputeWorkgroupSizeX >= 256 && limits.maxComputeInvocationsPerWorkgroup >= 256,
        'device must support a 256-thread linear workgroup'
      );
    }
    validateRasterStorageBindings(
      graph,
      id,
      this.views,
      multiTile
        ? {
            'dense segmentation plane': cellCount * Uint32Array.BYTES_PER_ELEMENT,
            'seam candidate pairs': this.pairCount * 2 * Uint32Array.BYTES_PER_ELEMENT,
            // The inherited persistence scratch holds up to five two-child tree nodes per cell.
            'padded persistence merge tree':
              paddedGrid.width * paddedGrid.height * 5 * 2 * Uint32Array.BYTES_PER_ELEMENT
          }
        : {}
    );
    return getTiledSegmentationCleanupNodes(graph, plan);
  }
}

function validatePackedView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: OPERATION}, path);
  validateViewLength(id, path, view, length);
}

function captureCleanupPorts(
  id: string,
  path: string,
  source: GPUSegmentationTopologyCleanupOutput,
  length: number
): GPUSegmentationTopologyCleanupOutput {
  validateRequirement(
    id,
    source != null && typeof source === 'object',
    `${path} must supply classes, instanceIds, validity and status`
  );
  const output = captureConstructionFields(source, [
    'classes',
    'instanceIds',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    output.status != null && typeof output.status === 'object',
    `${path}.status must supply iterationCount, converged, iterationLimitReached and complete`
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    CLEANUP_STATUS_FIELDS,
    `${path}.status`
  );
  for (const field of CLEANUP_PLANES) {
    validatePackedView(id, `${path}.${field}`, output[field], 'uint32', length);
  }
  for (const field of CLEANUP_STATUS_FIELDS) {
    validatePackedView(id, `${path}.status.${field}`, status[field], 'uint32', 1);
  }
  return {...output, status};
}

function getCleanupViews(
  path: string,
  output: GPUSegmentationTopologyCleanupOutput
): Record<string, GraphDataView> {
  return Object.fromEntries([
    ...CLEANUP_PLANES.map(field => [`${path}.${field}`, output[field]] as const),
    ...CLEANUP_STATUS_FIELDS.map(
      field => [`${path}.status.${field}`, output.status[field]] as const
    )
  ]);
}
