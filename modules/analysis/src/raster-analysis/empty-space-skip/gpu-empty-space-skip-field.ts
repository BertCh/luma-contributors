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
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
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
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {createEmptySpaceSkipNodes} from './empty-space-skip-kernels';
import {
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS,
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT,
  getEmptySpaceSkipPlan,
  type EmptySpaceSkipDimensions,
  type EmptySpaceSkipPlan
} from './empty-space-skip-parameters';

export type GPUEmptySpaceSkipFieldStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;

export type GPUEmptySpaceSkipFieldOutput = {
  /**
   * Packed uint32 words in cell-major order: [-x, +x, -y, +y] in 2D, followed by [-z, +z]
   * in 3D. Entries are zero at occupied cells and 0xffffffff if the ray finds no occupied
   * cell in the grid. Otherwise the value is the distance in whole cells along that axis.
   */
  directionalDistances: GraphDataView<'uint32'>;
  /**
   * Optional uint32 distance to the nearest occupied cell in the Chebyshev metric.
   * 0xffffffff means the grid contains no occupied cells. For a finite positive distance d,
   * the centered box of radius d - 1, clipped to the grid, is empty.
   */
  chebyshevDistance?: GraphDataView<'uint32'>;
  /**
   * complete is one when the fields describe the full supplied occupancy. If volume
   * completeness is unknown or unconfirmed, complete and every distance are zero.
   */
  status: GPUEmptySpaceSkipFieldStatus;
};

export type GPUEmptySpaceSkipFieldProps = {
  id?: string;
  input:
    | {
        kind: 'raster';
        grid: Pick<GPURasterMetadata, 'width' | 'height'>;
        /** Zero is empty. Nonzero values and zero validity words block traversal. */
        band: GPURasterBufferBand<'uint32'>;
      }
    | {
        kind: 'volume';
        /** Storage order is x + width * (y + height * z). */
        dimensions: readonly [width: number, height: number, depth: number];
        /** Packed occupancy bits, low bit first, as emitted by GPUVolumeVoxelization. */
        occupancy: GraphDataView<'uint32'>;
        /**
         * Set to true only for an independently known complete bitmap. Omit when forwarding
         * a producer's status. With neither declaration nor status, completeness is unknown.
         */
        authoritative?: boolean;
        /** Forward the producing volume's completeness certificate, when available. */
        status?: GPUEmptySpaceSkipFieldStatus;
      };
  /** Caller-owned packed destinations, on distinct buffers disjoint from the inputs. */
  output: GPUEmptySpaceSkipFieldOutput;
};

/** @internal Normalized storage shared by the field kernels. */
export type EmptySpaceSkipStorage = {
  occupancy: GraphDataView<'uint32'>;
  authoritative: boolean;
  validity?: GraphDataView<'uint32'>;
  complete?: GraphDataView<'uint32'>;
};

/**
 * Exact directional occupancy distances for raster and voxel line-of-sight queries. Directions
 * are lattice indices. A raster follows its source affine and storage order, including decreasing
 * world y; +y means the next stored row. World-space rays must be mapped into that grid first.
 *
 * Parallel segmented scans reset at each line boundary and occupied cell. The optional
 * Chebyshev field extends the X-axis distances in separable Y and Z passes. Box skipping
 * uses the largest empty centered equal-radius box; the directional distances cover axis lines.
 *
 * Compile-time: ID, input kind, volume authority, grid shape and all view layouts.
 * Per-frame: occupancy, optional validity/certificate contents, and all destination contents.
 */
export class GPUEmptySpaceSkipField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly input: EmptySpaceSkipStorage;
  private readonly output: GPUEmptySpaceSkipFieldOutput;
  private readonly plan: EmptySpaceSkipPlan;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPUEmptySpaceSkipFieldProps) {
    const captured = captureConstructionFields(props, ['id', 'input', 'output']);
    const id = captured.id ?? 'empty-space-skip-field';
    this.id = id;
    validateRequirement(id, captured.input != null, 'input must be a raster or volume');
    validateRequirement(id, captured.output != null, 'output must be given');
    const source = captured.input;
    const kind = source.kind;
    validateOption(id, 'input.kind', kind, ['raster', 'volume']);
    const {dimensions, storage} =
      kind === 'raster' ? captureRasterInput(id, source) : captureVolumeInput(id, source);
    const dimensionPaths =
      kind === 'raster'
        ? ['input.grid.width', 'input.grid.height']
        : ['input.dimensions[0]', 'input.dimensions[1]', 'input.dimensions[2]'];
    for (const [axis, path] of dimensionPaths.entries()) {
      validateCapacity(
        id,
        path,
        dimensions[axis],
        1,
        GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS,
        'GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS'
      );
    }
    const directionCount = kind === 'raster' ? 4 : 6;
    const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
    validateMaximumCount(
      id,
      'input grid cellCount',
      cellCount,
      GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT,
      'GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT'
    );
    this.cellCount = cellCount;
    this.input = storage;
    const inputViews = {
      [kind === 'raster' ? 'input.band.storage.values' : 'input.occupancy']: storage.occupancy,
      'input.band.validity': storage.validity,
      'input.status.complete': storage.complete
    };
    validateUintView(
      id,
      kind === 'raster' ? 'input.band.storage.values' : 'input.occupancy',
      storage.occupancy,
      kind === 'raster' ? cellCount : Math.ceil(cellCount / 32)
    );
    if (storage.validity !== undefined) {
      validateUintView(id, 'input.band.validity', storage.validity, cellCount);
    }
    if (storage.complete !== undefined) {
      validateUintView(id, 'input.status.complete', storage.complete, 1);
    }

    const output = captureConstructionFields(captured.output, [
      'directionalDistances',
      'chebyshevDistance',
      'status'
    ]);
    validateRequirement(id, output.status != null, 'output.status must supply complete');
    const status = captureWritableStatusFields(id, output.status, ['complete']);
    validateUintView(
      id,
      'output.directionalDistances',
      output.directionalDistances,
      directionCount * cellCount
    );
    if (output.chebyshevDistance !== undefined) {
      validateUintView(id, 'output.chebyshevDistance', output.chebyshevDistance, cellCount);
    }
    validateUintView(id, 'output.status.complete', status.complete, 1);
    this.output = Object.freeze({...output, status});
    const outputViews = {
      'output.directionalDistances': output.directionalDistances,
      'output.chebyshevDistance': output.chebyshevDistance,
      'output.status.complete': status.complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const destinations = Object.values(outputViews).filter(view => view !== undefined);
    validateRequirement(
      id,
      new Set(destinations.map(getGraphViewBufferIdentity)).size === destinations.length,
      'output.directionalDistances, output.chebyshevDistance and output.status.complete must use distinct buffers'
    );
    validateWritableImportHandles(id, outputViews, inputViews);
    this.views = [...Object.values(inputViews), ...destinations];
    this.plan = getEmptySpaceSkipPlan(dimensions, directionCount, !!output.chebyshevDistance);
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, output, plan, views} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      'directional scan binding': plan.usesScan ? plan.cellCount * 4 : 0,
      'Chebyshev line tree': plan.treeLength * 4
    });
    return createEmptySpaceSkipNodes(graph, id, input, output, plan);
  }
}

function validateUintView(
  id: string,
  path: string,
  view: GraphDataView<'uint32'>,
  length: number
): void {
  validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

function captureRasterInput(
  id: string,
  source: Extract<GPUEmptySpaceSkipFieldProps['input'], {kind: 'raster'}>
): {dimensions: EmptySpaceSkipDimensions; storage: EmptySpaceSkipStorage} {
  const {grid, band} = captureConstructionFields(source, ['grid', 'band']);
  validateRequirement(id, grid != null, 'input.grid must supply width and height');
  validateRequirement(id, band != null, 'input.band must be a packed uint32 buffer band');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  const fields = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    fields.format === 'uint32' && fields.storage?.kind === 'buffer',
    'input.band must be a packed uint32 buffer band'
  );
  validateRequirement(
    id,
    fields.noDataValue === undefined,
    'input.band.noDataValue must be omitted; use input.band.validity'
  );
  validateRequirement(
    id,
    fields.scale === undefined || fields.scale === 1,
    'input.band.scale must be 1 or omitted'
  );
  validateRequirement(
    id,
    fields.offset === undefined || fields.offset === 0,
    'input.band.offset must be 0 or omitted'
  );
  const {values} = captureConstructionFields(fields.storage, ['values']);
  return {
    dimensions: [width, height, 1],
    storage: {occupancy: values, authoritative: true, validity: fields.validity}
  };
}

function captureVolumeInput(
  id: string,
  source: Extract<GPUEmptySpaceSkipFieldProps['input'], {kind: 'volume'}>
): {dimensions: EmptySpaceSkipDimensions; storage: EmptySpaceSkipStorage} {
  const {dimensions, occupancy, authoritative, status} = captureConstructionFields(source, [
    'dimensions',
    'occupancy',
    'authoritative',
    'status'
  ]);
  validateRequirement(id, dimensions?.length === 3, 'input.dimensions must have exactly 3 axes');
  const snapshot: EmptySpaceSkipDimensions = [dimensions[0], dimensions[1], dimensions[2]];
  validateRequirement(
    id,
    authoritative === undefined || typeof authoritative === 'boolean',
    'input.authoritative must be a boolean when given'
  );
  validateRequirement(
    id,
    authoritative !== true || status === undefined,
    'input.authoritative may be true only when input.status is omitted'
  );
  if (status === undefined) {
    return {dimensions: snapshot, storage: {occupancy, authoritative: authoritative === true}};
  }
  validateRequirement(id, status != null, 'input.status must supply complete when given');
  const {complete} = captureConstructionFields(status, ['complete']);
  validateRequirement(id, complete != null, 'input.status.complete must be one packed uint32 view');
  return {dimensions: snapshot, storage: {occupancy, authoritative: false, complete}};
}
