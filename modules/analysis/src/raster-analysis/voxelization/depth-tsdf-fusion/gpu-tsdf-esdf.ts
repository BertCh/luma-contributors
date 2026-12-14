// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import type {GPUVolumeVoxelizationGrid} from '../voxelization-parameters';
import {
  captureDepthTSDFGrid,
  resolveDepthTSDFSpatialContext,
  validateDepthTSDFView
} from './depth-tsdf-fusion-parameters';
import {createTSDFESDFNodes, type TSDFESDFConfiguration} from './tsdf-esdf-kernels';

const IDENTIFIER = 'tsdf-esdf';
const STATUS_FIELDS = [
  'invalidParameters',
  'inputIncomplete',
  'complete',
  'approximation'
] as const;

/** Caps each one-dimensional search at 65 candidate positions per voxel. */
export const GPU_TSDF_ESDF_MAXIMUM_RADIUS = 32;
/** Caps the combined work of the nine neighbourhood passes, independent of the device. */
export const GPU_TSDF_ESDF_MAXIMUM_VISITS = 256 * 1024 * 1024;

export type GPUTSDFESDFStatus = Required<GPUCompletenessStatusPort & GPUApproximationStatusPort> & {
  /** One for invalid live grid placement. */
  invalidParameters: GPUStatusScalar;
  /** One for a supplied input certificate other than one. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUTSDFESDFOutput = {
  /** Metric signed distance to the nearest zero-crossing seed within the radius, or NaN. */
  distances: GraphDataView<'float32'>;
  /** One for an observed query with a representable distance to a seed within the radius. */
  validity: GraphDataView<'uint32'>;
  /** Four one-row uint32 views. */
  status: GPUTSDFESDFStatus;
};

export type GPUTSDFESDFProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  grid: GPUVolumeVoxelizationGrid;
  /** Normalized TSDF, X then Y then Z. */
  distances: GraphDataView<'float32'>;
  /** Nonzero admits the corresponding finite TSDF sample in [-1, 1]. */
  validity: GraphDataView<'uint32'>;
  /** Inclusive radius in voxel units. Determines the maximum work per invocation. */
  maximumDistanceInVoxels: number;
  /** Optional one-row certificate. Bind fusion.status.complete only to require a clean latest frame. */
  inputComplete?: GPUStatusScalar;
  output: GPUTSDFESDFOutput;
};

/**
 * Computes a bounded 3D signed Euclidean distance transform on the fused voxel lattice.
 * Seeds are observed zero centres and linearly interpolated sign changes on edges joining two
 * observed centres. Distances are exact to this discrete seed set in real arithmetic. The GPU
 * evaluates them in float32. The sign comes from the query cell's TSDF. Straight-line distances
 * may cross unknown space. Unknown query cells and cells without a seed in range get NaN and zero
 * validity. For a cell with a negative TSDF that is an interior query, distance is negative.
 * Zero is reserved for observed zero centres. A nonzero query whose distance underflows to
 * zero during the squared search or metre conversion also gets NaN and zero validity.
 * Subvoxel distances below 2^-63 voxel units may underflow when squared.
 *
 * This is a sampled approximation to the continuous surface. The complete certificate applies
 * to the bounded discrete result and its validity classification, including fields with no
 * seeds. Bad grid placement or a supplied certificate other than one invalidates every row and clears
 * both complete and approximation. Otherwise approximation is one.
 *
 * Per-frame: grid parameter, distance, validity, and input certificate contents.
 * Compile-time: id, spatialContext, radius, dimensions, and view identities and shapes.
 */
export class GPUTSDFESDF implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  private readonly configuration: TSDFESDFConfiguration;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(sourceProps: GPUTSDFESDFProps) {
    const {
      id = IDENTIFIER,
      spatialContext,
      grid: suppliedGrid,
      distances,
      validity,
      maximumDistanceInVoxels,
      inputComplete,
      output
    } = captureConstructionFields(sourceProps, [
      'id',
      'spatialContext',
      'grid',
      'distances',
      'validity',
      'maximumDistanceInVoxels',
      'inputComplete',
      'output'
    ]);
    this.id = id;
    this.spatialContext = resolveDepthTSDFSpatialContext(id, spatialContext);
    const {grid, cellCount} = captureDepthTSDFGrid(id, suppliedGrid);
    validateCapacity(
      id,
      'maximumDistanceInVoxels',
      maximumDistanceInVoxels,
      1,
      GPU_TSDF_ESDF_MAXIMUM_RADIUS
    );
    const windowSize = 2 * maximumDistanceInVoxels + 1;
    const visitsPerVoxel = grid.dimensions.reduce(
      (total, length) => total + Math.min(length, windowSize),
      0
    );
    validateMaximumCount(
      id,
      'grid and maximumDistanceInVoxels neighbourhood visits',
      3 * cellCount * visitsPerVoxel,
      GPU_TSDF_ESDF_MAXIMUM_VISITS
    );
    validateDepthTSDFView(id, 'distances', distances, 'float32', cellCount);
    validateDepthTSDFView(id, 'validity', validity, 'uint32', cellCount);
    if (inputComplete !== undefined)
      validateDepthTSDFView(id, 'inputComplete', inputComplete, 'uint32', 1);

    validateRequirement(id, output != null, 'output must be given');
    const destination = captureConstructionFields(output, ['distances', 'validity', 'status']);
    validateDepthTSDFView(id, 'output.distances', destination.distances, 'float32', cellCount);
    validateDepthTSDFView(id, 'output.validity', destination.validity, 'uint32', cellCount);
    validateRequirement(
      id,
      destination.status != null,
      'output.status must provide four one-row uint32 views'
    );
    const status = captureWritableStatusFields(id, destination.status, STATUS_FIELDS);
    const statusOutputs = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    for (const [path, view] of Object.entries(statusOutputs)) {
      validateDepthTSDFView(id, path, view, 'uint32', 1);
    }

    const inputs = {'grid.parameters': grid.parameters, distances, validity, inputComplete};
    const fields = {
      'output.distances': destination.distances,
      'output.validity': destination.validity
    };
    const outputs = {...fields, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, fields);
    validateDisjointWritableViews(id, statusOutputs);
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.configuration = {
      grid,
      cellCount,
      distances,
      validity,
      maximumDistanceInVoxels,
      inputComplete,
      output: {distances: destination.distances, validity: destination.validity, status}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRasterStorageBindings(graph, id, this.views, {
      'axis minima plane': configuration.cellCount * 8,
      'best distance plane': configuration.cellCount * 8,
      'prepared placement': 12
    });
    validateMaximumCount(
      id,
      'ESDF storage bindings',
      6,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    return createTSDFESDFNodes(graph, id, configuration);
  }
}
