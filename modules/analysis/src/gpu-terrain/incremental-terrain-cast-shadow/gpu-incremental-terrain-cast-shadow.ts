// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  GPUDirtyRegionInvalidation,
  GPU_DIRTY_REGION_TILE_SIZE,
  type GPUDirtyRasterBinding
} from '../../analysis-core/dirty-region/index';
import {DIRTY_REGION_CELLS_PER_TILE} from '../../analysis-core/dirty-region/dirty-region-parameters';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getAutomaticWGSLKernelWorkgroupSize,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateReactionDiffusionGridUnits} from '../../raster-analysis/reaction-diffusion/reaction-diffusion-grid';
import {resolveTerrainNoiseGrid} from '../noise-propagation/terrain-noise-parameters';
import {resolveTerrainRowDirection} from '../terrain-curvature/terrain-geomorphometry-utils';
import {GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH} from '../terrain-illumination/gpu-terrain-cast-shadow';
import {TERRAIN_SWEEP_MAXIMUM_EXTENT} from '../terrain-illumination/terrain-horizon-sweep';
import {
  createShadowFootprintNode,
  getShadowCellWGSL
} from './incremental-terrain-cast-shadow-kernels';
import {
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH,
  GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS,
  INCREMENTAL_TERRAIN_CAST_SHADOW_ID,
  INCREMENTAL_TERRAIN_CAST_SHADOW_OPERATION,
  SHADOW_PLAN_DIRTY_WORD_COUNT,
  SHADOW_PLAN_WORD_COUNT
} from './incremental-terrain-cast-shadow-parameters';

const STATUS_FIELDS = ['complete', 'invalidCount', 'count'] as const;
/** Each cache and elevation binding holds one four-byte scalar per cell. */
const MAXIMUM_SHADOW_CELL_COUNT = getCoreBindingElementLimit(4);

export type GPUIncrementalTerrainCastShadowStatus = Required<
  Pick<
    GPUCardinalityPort & GPUCompletenessStatusPort & GPUInvalidStatusPort,
    (typeof STATUS_FIELDS)[number]
  >
>;

export type GPUIncrementalTerrainCastShadowOutput = {
  /** Persistent row-major float32 cache: 1 in sun, 0 in shadow/night, NaN at invalid centers. */
  sunVisibility: GraphDataView<'float32'>;
  /** Persistent row-major uint32 cache: 1 at valid centers, 0 elsewhere. */
  validity: GraphDataView<'uint32'>;
  /** Four half-open affected bounds before tile rounding, or four zeros for an empty plan. */
  pixelBounds: GraphDataView<'uint32'>;
  /** One uint32 flag per 8×8 tile in row-major order, including partial edge tiles. */
  tileMask: GraphDataView<'uint32'>;
  /**
   * `count` is the number of selected tiles. `complete` certifies the plan for the supplied
   * digital ray after checking the edit order, finite settings, grid spacing, zero disk radius,
   * and agreement of the packed line fields within float32 rounding tolerances.
   * `invalidCount` is one when any of those checks fails, else zero.
   */
  status: GPUIncrementalTerrainCastShadowStatus;
};

export type GPUIncrementalTerrainCastShadowProps = {
  id?: string;
  /**
   * Axis-aligned, east-advancing grid with either row direction and constant spacing in metres.
   * A declared CRS must establish metre units for both horizontal axes.
   */
  grid: GPURasterMetadata;
  /** Whole-grid float32 buffer band, with optional validity and raw nodata/calibration. */
  elevation: GPURasterBufferBand<'float32'>;
  /** Half-open edit rectangle: [minimum column, minimum row, maximum column, maximum row]. */
  editBounds: GraphDataView<'uint32'>;
  /**
   * Standard 16-float cast-shadow settings for this grid, packed by
   * `getGPUTerrainCastShadowParameterValues` with `angularRadiusDegrees: 0`. The caller supplies
   * a coherent packet from the packer, including agreement of the stored azimuth and direction.
   */
  parameters: GraphDataView<'float32'>;
  /** Inclusive search radius in pixels on the digital line, an integer in [1, 256]. */
  maximumRadius: number;
  /** Constant projected ground distances in meters. Defaults to `uniform`. */
  cellSizeMode?: 'uniform';
  output: GPUIncrementalTerrainCastShadowOutput;
};

function validateShadowView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
) {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

/**
 * Maintains a hard solar shadow cache using the standard terrain sweep's digital sun line
 * geometry. Reads the whole DEM through a buffer, so selected cells can see beyond their tile.
 * Each selected cell traces its own bounded ray; a single GPU plan expands the edit in the
 * reverse direction before handing it to `GPUDirtyRegionInvalidation`.
 *
 * Seed both caches by submitting the full grid on the first run. Subsequent edit rectangles
 * must cover all changes to elevation and its validity since the last successful run. Submit
 * the full grid when solar parameters change. Cache contents on unselected tiles are retained.
 *
 * Compile-time: grid, radius, band metadata and view bindings. Per-frame: edit rectangle,
 * packed solar settings, elevation and validity contents. Search clips to the supplied DEM.
 * The numerical domain requires finite float32 intermediate rises and cross-products. The
 * bounded scan and full-grid hull can resolve near-degenerate rankings differently if rounding
 * changes the ordering across several almost tied samples.
 */
export class GPUIncrementalTerrainCastShadow implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 5;
  private readonly props: Readonly<GPUIncrementalTerrainCastShadowProps>;
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly rowDirection;
  private readonly cellSize: readonly [number, number];
  private readonly tileCount: number;

  constructor(inputProps: GPUIncrementalTerrainCastShadowProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'elevation',
      'editBounds',
      'parameters',
      'maximumRadius',
      'cellSizeMode',
      'output'
    ]);
    this.id = props.id ?? INCREMENTAL_TERRAIN_CAST_SHADOW_ID;
    const {id} = this;

    const gridFields =
      props.grid &&
      captureConstructionFields(props.grid, [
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
      Array.isArray(gridFields?.affine),
      'grid.affine must be six finite values'
    );
    const {width, height} = gridFields;
    validateCapacity(id, 'grid.width', width, 1, TERRAIN_SWEEP_MAXIMUM_EXTENT);
    validateCapacity(id, 'grid.height', height, 1, TERRAIN_SWEEP_MAXIMUM_EXTENT);
    const {grid, cellCount, georeference} = resolveTerrainNoiseGrid(id, gridFields, 'uniform');
    validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters'
    });
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_SHADOW_CELL_COUNT);
    validateRequirement(
      id,
      grid.affine[0] > 0 && grid.affine[1] === 0 && grid.affine[3] === 0,
      'grid.affine must be axis-aligned with columns advancing east'
    );
    this.rowDirection = resolveTerrainRowDirection(id, grid, undefined);
    this.cellSize = georeference.cellSize;
    validateRequirement(
      id,
      (props.cellSizeMode ?? 'uniform') === 'uniform',
      'cellSizeMode must be uniform'
    );
    validateCapacity(
      id,
      'maximumRadius',
      props.maximumRadius,
      1,
      GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_MAXIMUM_RADIUS
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(
      id,
      Boolean(props.elevation),
      'elevation must supply a float32 buffer band'
    );
    const band = captureConstructionFields(props.elevation, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const storage = band.storage && captureConstructionFields(band.storage, ['kind', 'values']);
    validateRequirement(
      id,
      band.format === 'float32' && storage?.kind === 'buffer',
      'elevation must be a float32 buffer band'
    );
    const elevation = Object.freeze({...band, storage});
    validateRequirement(
      id,
      Boolean(elevation.id),
      'elevation.id must be a nonempty band identifier'
    );
    const {noDataValue, scale = 1, offset = 0} = elevation;
    validateRequirement(
      id,
      Number.isFinite(Math.fround(scale)) && Number.isFinite(Math.fround(offset)),
      'elevation.scale and elevation.offset must be finite as float32'
    );
    validateRequirement(
      id,
      noDataValue === undefined ||
        Number.isNaN(noDataValue) ||
        Number.isFinite(Math.fround(noDataValue)),
      'elevation.noDataValue must be finite as float32 or NaN'
    );
    validateShadowView(
      id,
      'elevation.storage.values',
      elevation.storage.values,
      'float32',
      cellCount
    );
    if (elevation.validity !== undefined) {
      validateShadowView(id, 'elevation.validity', elevation.validity, 'uint32', cellCount);
    }
    validateShadowView(
      id,
      'editBounds',
      props.editBounds,
      'uint32',
      GPU_INCREMENTAL_TERRAIN_CAST_SHADOW_EDIT_LENGTH
    );
    validateShadowView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply caches, bounds, mask and status'
    );
    const outputFields = captureConstructionFields(props.output, [
      'sunVisibility',
      'validity',
      'pixelBounds',
      'tileMask',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must supply complete, invalidCount and count'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      validateShadowView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }
    const output = Object.freeze({...outputFields, status});
    this.tileCount =
      Math.ceil(width / GPU_DIRTY_REGION_TILE_SIZE) *
      Math.ceil(height / GPU_DIRTY_REGION_TILE_SIZE);
    validateShadowView(id, 'output.sunVisibility', output.sunVisibility, 'float32', cellCount);
    validateShadowView(id, 'output.validity', output.validity, 'uint32', cellCount);
    validateShadowView(id, 'output.pixelBounds', output.pixelBounds, 'uint32', 4);
    validateShadowView(id, 'output.tileMask', output.tileMask, 'uint32', this.tileCount);
    validateRequirement(
      id,
      !output.sunVisibility.buffer.transient && !output.validity.buffer.transient,
      'output.sunVisibility and output.validity must use imported persistent raster caches'
    );

    const inputs = {
      editBounds: props.editBounds,
      parameters: props.parameters,
      'elevation.storage.values': elevation.storage.values,
      'elevation.validity': elevation.validity
    };
    const caches = {
      'output.sunVisibility': output.sunVisibility,
      'output.validity': output.validity
    };
    const planning = {
      'output.pixelBounds': output.pixelBounds,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.count': status.count
    };
    const tileMask = {'output.tileMask': output.tileMask};
    const outputs = {...caches, ...planning, ...tileMask};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, {...planning, ...tileMask}, caches);
    validateDisjointWritableViews(id, caches, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, planning, {strictAlignedBindings: true});
    validateWritableBuffersDisjointFromReadOnly(id, tileMask, {
      'output.pixelBounds': output.pixelBounds
    });
    validateWritableImportHandles(id, outputs, inputs);

    this.boundViews = Object.freeze({...inputs, ...outputs});
    this.props = Object.freeze({...props, grid, elevation, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {
      grid: {width, height},
      elevation,
      editBounds,
      parameters,
      maximumRadius,
      output
    } = props;
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    const limits = graph.device.limits;
    const rayPlanByteLength = SHADOW_PLAN_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
    validateMaximumCount(id, 'shadow ray plan byteLength', rayPlanByteLength, limits.maxBufferSize);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'shadow ray plan',
      rayPlanByteLength,
      'use a device that supports the shadow ray plan'
    );
    // Recompute has the most storage bindings and workgroups. The mask can use a wider
    // automatic workgroup than recompute. Check both limits before adding any transient.
    validateMaximumCount(
      id,
      'dirty tile storage bindings',
      elevation.validity ? 7 : 6,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'dirty tile workgroup size',
      Math.max(DIRTY_REGION_CELLS_PER_TILE, getAutomaticWGSLKernelWorkgroupSize(this.tileCount)),
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    preflightWGSLKernelNode(graph, {
      id,
      operation: INCREMENTAL_TERRAIN_CAST_SHADOW_OPERATION,
      invocationCount: this.tileCount * DIRTY_REGION_CELLS_PER_TILE,
      workgroupSize: DIRTY_REGION_CELLS_PER_TILE,
      bindings: []
    });
    const rayPlan = createTransientView(graph, `${id}-ray-plan`, 'uint32', SHADOW_PLAN_WORD_COUNT);
    const dirtyParameters = graph.createDataView(rayPlan.buffer, {
      format: 'uint32',
      length: SHADOW_PLAN_DIRTY_WORD_COUNT
    });
    const bindings: GPUDirtyRasterBinding[] = [
      {name: 'rayPlan', view: rayPlan, kind: 'auxiliary', access: 'read'},
      {name: 'solarParameters', view: parameters, kind: 'auxiliary', access: 'read'},
      {name: 'elevationValues', view: elevation.storage.values, kind: 'raster', access: 'read'},
      {name: 'visibilityValues', view: output.sunVisibility, kind: 'raster', access: 'read_write'},
      {name: 'validityValues', view: output.validity, kind: 'raster', access: 'read_write'}
    ];
    if (elevation.validity) {
      bindings.push({
        name: 'elevationValidity',
        view: elevation.validity,
        kind: 'raster',
        access: 'read'
      });
    }
    const dirtyRegion = new GPUDirtyRegionInvalidation({
      id: `${id}-dirty-region`,
      width,
      height,
      parameters: dirtyParameters,
      stages: [{radius: 0, source: getShadowCellWGSL(elevation), bindings}],
      output: {
        stages: [
          {
            pixelBounds: output.pixelBounds,
            tileMask: output.tileMask,
            status: {count: output.status.count}
          }
        ],
        status: {complete: output.status.complete, invalidCount: output.status.invalidCount}
      }
    });
    const dirtyNodes = dirtyRegion.getCommandNodes(graph);
    return [
      createShadowFootprintNode(graph, {
        id,
        width,
        height,
        maximumRadius,
        rowDirection: this.rowDirection,
        cellSize: this.cellSize,
        editBounds,
        parameters,
        rayPlan
      }),
      ...dirtyNodes
    ];
  }
}
