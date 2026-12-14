// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUVectorFormat} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUSpatialContext,
  type GPUStatusScalar
} from '../../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {
  getOccupiedVolumeRegionNodes,
  prepareOccupiedVolumeRegions,
  type GPUOccupiedVolumeRegionsOutput
} from '../occupied-volume-regions';
import {
  GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
  type GPUVolumeVoxelizationGrid
} from '../voxelization-parameters';
import {createOccupancyFusionNodes} from './occupancy-fusion-kernels';
import {
  MAXIMUM_OCCUPANCY_CELLS,
  MAXIMUM_OCCUPANCY_CELL_VISITS,
  MAXIMUM_OCCUPANCY_RAYS,
  OCCUPANCY_PARAMETER_WORDS
} from './occupancy-fusion-parameters';

const STATUS_FIELDS = ['invalidCount', 'invalidParameters', 'complete'] as const;

export type GPUVolumeOccupancyFusionStatus = Required<
  GPUInvalidStatusPort & GPUCompletenessStatusPort
> & {
  /** One if live grid placement or inverse-sensor settings are invalid. */
  invalidParameters: GPUStatusScalar;
};

export type GPUVolumeOccupancyFusionOutput = {
  /** Imported signed log odds in units of 1/1024, x fastest. Pair an XY slice with validity for frontiers. */
  logOdds: GraphDataView<'sint32'>;
  /**
   * Imported persistent observed mask. Zero is unobserved. For observed cells, negative log
   * odds means free and zero or positive means occupied.
   */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per field. Rewritten on every submission. */
  status: GPUVolumeOccupancyFusionStatus;
  /** Optional components of observed nonnegative log odds. Frame completeness remains separate. */
  regions?: GPUOccupiedVolumeRegionsOutput;
};

export type GPUVolumeOccupancyFusionProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  grid: GPUVolumeVoxelizationGrid;
  /** One ray origin per row in local Cartesian scene coordinates. */
  origins: GraphDataView<'float32x3'>;
  /** One measured surface point or no-return limit in the same frame per row. */
  endpoints: GraphDataView<'float32x3'>;
  /** When supplied, nonzero rows have a surface return and zero rows supply free evidence only. */
  hits?: GraphDataView<'uint32'>;
  /** Optional ray filter. Zero skips the row even if its coordinates are invalid. */
  mask?: GraphDataView<'uint32'>;
  /** Three live uint32 words from getGPUVolumeOccupancyFusionParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Start each valid submission from the unobserved grid. Defaults to false. */
  reset?: boolean;
  output: GPUVolumeOccupancyFusionOutput;
};

/**
 * Fuses one frame of unprojected depth or range rays into a persistent dense volume.
 * Both outputs use half-open cubic cells and the voxelization grid's x-fastest layout.
 * A hit contributes occupied evidence to its endpoint cell. The preceding positive-length
 * segment contributes free evidence to traversed cells other than its hit cell. The endpoint
 * of a no-return ray supplies no occupied evidence. All tied face crossings advance together.
 *
 * The caller imports both state views and initializes them to zero or requests reset on the
 * first submission.
 * Keep the grid placement fixed while accumulating, and reset before reusing state at a new
 * placement. Untouched cells retain both words. A cell with opposing evidence that sums to zero
 * stays observed and is classified as occupied. Each batch is summed before applying saturation.
 * A touched prior is constrained to the format's supported interval of +/-32 log-odds units
 * before adding the batch evidence.
 *
 * invalidCount counts unmasked nonfinite or zero-length rays skipped in this frame. Rays that
 * miss the grid are valid. Invalid parameters leave the persistent state untouched, including
 * on a reset submission, and suppress ray evaluation. complete certifies this submission when
 * its parameters are valid and it has no rejected rays. It does not certify prior frames.
 *
 * Per-frame: all view contents, including grid placement and inverse-sensor settings.
 * Compile-time: ID, spatial context, dimensions, reset, and port identities and shapes.
 */
export class GPUVolumeOccupancyFusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly regions: ReturnType<typeof prepareOccupiedVolumeRegions>;
  private readonly configuration: Readonly<GPUVolumeOccupancyFusionProps>;
  private readonly views: readonly (GraphDataView | undefined)[];
  private readonly maximumCellVisitsPerRay: number;

  constructor(props: GPUVolumeOccupancyFusionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'origins',
      'endpoints',
      'hits',
      'mask',
      'parameters',
      'reset',
      'output'
    ]);
    const id = captured.id ?? 'volume-occupancy-fusion';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['none', 'native']
    });
    validateRequirement(id, captured.grid != null, 'grid must be given');
    const {dimensions, parameters: gridParameters} = captureConstructionFields(captured.grid, [
      'dimensions',
      'parameters'
    ]);
    validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
    const gridDimensions = Object.freeze([dimensions[0], dimensions[1], dimensions[2]] as const);
    for (const [axis, dimension] of gridDimensions.entries()) {
      validateCapacity(
        id,
        `grid.dimensions[${axis}]`,
        dimension,
        1,
        GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS
      );
    }
    const [width, height, depth] = gridDimensions;
    this.cellCount = width * height * depth;
    validateMaximumCount(id, 'grid cell count', this.cellCount, MAXIMUM_OCCUPANCY_CELLS);
    // A ray can cross at most width - 1 + height - 1 + depth - 1 interior planes.
    this.maximumCellVisitsPerRay = width + height + depth - 2;
    validateOccupancyView(id, 'grid.parameters', gridParameters, 'float32', 4);

    const {origins, endpoints, hits, mask, parameters, reset = false} = captured;
    validateOccupancyView(id, 'origins', origins, 'float32x3');
    validateMaximumCount(id, 'origins.length', origins.length, MAXIMUM_OCCUPANCY_RAYS);
    validateOccupancyView(id, 'endpoints', endpoints, 'float32x3', origins.length);
    if (hits !== undefined) validateOccupancyView(id, 'hits', hits, 'uint32', origins.length);
    if (mask !== undefined) validateOccupancyView(id, 'mask', mask, 'uint32', origins.length);
    validateMaximumCount(
      id,
      'origins.length * (grid width + height + depth - 2)',
      origins.length * this.maximumCellVisitsPerRay,
      MAXIMUM_OCCUPANCY_CELL_VISITS
    );
    validateOccupancyView(id, 'parameters', parameters, 'uint32', OCCUPANCY_PARAMETER_WORDS);
    validateRequirement(id, typeof reset === 'boolean', 'reset must be a boolean');

    validateRequirement(id, captured.output != null, 'output must be given');
    const {logOdds, validity, status, regions} = captureConstructionFields(captured.output, [
      'logOdds',
      'validity',
      'status',
      'regions'
    ]);
    validateRequirement(id, status != null, 'output.status must be given');
    const outputStatus = captureWritableStatusFields(id, status, STATUS_FIELDS);
    validateOccupancyView(id, 'output.logOdds', logOdds, 'sint32', this.cellCount);
    validateOccupancyView(id, 'output.validity', validity, 'uint32', this.cellCount);
    validateRequirement(
      id,
      !logOdds.buffer.transient,
      'output.logOdds must use an imported nontransient buffer for replay'
    );
    validateRequirement(
      id,
      !validity.buffer.transient,
      'output.validity must use an imported nontransient buffer for replay'
    );
    for (const name of STATUS_FIELDS) {
      validateOccupancyView(id, `output.status.${name}`, outputStatus[name], 'uint32', 1);
    }
    const inputs = {'grid.parameters': gridParameters, origins, endpoints, hits, mask, parameters};
    const outputs = {
      'output.logOdds': logOdds,
      'output.validity': validity,
      'output.status.invalidCount': outputStatus.invalidCount,
      'output.status.invalidParameters': outputStatus.invalidParameters,
      'output.status.complete': outputStatus.complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    this.regions = prepareOccupiedVolumeRegions(id, this.cellCount, regions, {
      ...inputs,
      ...outputs
    });
    this.views = [
      ...Object.values(inputs),
      ...Object.values(outputs),
      ...Object.values(this.regions?.views ?? {})
    ];
    // Prepare, clear, optional traversal, integration and status publication.
    this.estimatedCommandNodeCount = 5 + (this.regions?.estimatedCommandNodeCount ?? 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.configuration = {
      origins,
      endpoints,
      hits,
      mask,
      parameters,
      reset,
      grid: {dimensions: gridDimensions, parameters: gridParameters},
      output: {logOdds, validity, status: outputStatus}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration, cellCount, maximumCellVisitsPerRay} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRasterStorageBindings(
      graph,
      id,
      this.views.filter(view => view && view.length > 0),
      {evidence: cellCount * 8, diagnostics: 8}
    );
    validateMaximumCount(
      id,
      'occupancy fusion storage binding count',
      configuration.origins.length > 0
        ? 5 + Number(Boolean(configuration.mask)) + Number(Boolean(configuration.hits))
        : 5,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    return [
      ...createOccupancyFusionNodes(graph, id, configuration, cellCount, maximumCellVisitsPerRay),
      ...getOccupiedVolumeRegionNodes(
        graph,
        id,
        configuration.grid.dimensions,
        configuration.output,
        this.regions
      )
    ];
  }
}

function validateOccupancyView(
  id: string,
  path: string,
  view: GraphDataView,
  format: GPUVectorFormat,
  length?: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  if (length !== undefined) validateViewLength(id, path, view, length);
}
