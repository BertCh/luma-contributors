// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  type GPURasterCellSizeMode,
  validateRasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import type {
  GPUApproximationStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getGraphOutputViews,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  getRasterLabelBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal,
  validateRasterLabelBand,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../../raster-analysis/raster-grid/raster-view-validation';
import {
  GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS,
  createTraversabilityCostNodes,
  TRAVERSABILITY_STATUS_FIELDS
} from './traversability-cost-kernels';
import {GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH} from './traversability-cost-parameters';

const WINDOW_RADII = {'3x3': 1, '5x5': 2, '7x7': 3} as const;

/** The published GPURasterNeighborhood and GPURasterTextureToBuffer use 8×8 workgroups. */
const RASTER_CONVERSION_TILE_WIDTH = 8;

/** Packed cell indices for eight output planes must fit a uint32. */
const MAXIMUM_CELL_COUNT = Math.floor(0xffffffff / GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS.length);

export type GPUTerrainTraversabilityWindow = keyof typeof WINDOW_RADII;

export type GPUTerrainTraversabilityCostOutput = {
  /**
   * Seconds per ground metre, or NaN for barriers or an unrepresentable scalar cost. As
   * GPUCostDistance friction this approximates directed routing and can admit profile-forbidden
   * edges. Use directionalCosts for hard move limits.
   */
  isotropicCost: GraphDataView<'float32'>;
  /** Nonzero where the isotropic friction is usable. */
  validity: GraphDataView<'uint32'>;
  /** Eight planes in direction order, each in raster order. Units are seconds per move. */
  directionalCosts: GraphDataView<'float32'>;
  /** One for a physical cell barrier or unusable input. A scalar-only overflow does not set it. */
  impassableMask: GraphDataView<'uint32'>;
  /**
   * Optional one-row words. invalidCount is 1 for a malformed parameter header. approximation
   * is 1 for a valid header because scalar routing approximates the directed movement model.
   */
  status?: GPUInvalidStatusPort & GPUApproximationStatusPort;
};

export type GPUTerrainTraversabilityCostProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** DEM, calibrated to metres. Buffer and sampled texture storage are supported. */
  elevation: GPURasterBand;
  /** Co-registered unsigned classes with identity calibration. Invalid and unlisted classes block travel. */
  surfaceClasses?: GPURasterBand<'uint32'>;
  /** Per-frame affine, profile and class table packed by getGPUTerrainTraversabilityCostParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Default uniform. Geographic and Web Mercator modes require axis-aligned grids. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Square, centred window for active roughness or step metrics. Default 3x3. */
  window?: GPUTerrainTraversabilityWindow;
  output: GPUTerrainTraversabilityCostOutput;
};

function snapshotProps(input: GPUTerrainTraversabilityCostProps) {
  const captured = captureConstructionFields(input, [
    'id',
    'grid',
    'elevation',
    'surfaceClasses',
    'parameters',
    'cellSizeMode',
    'window',
    'output'
  ]);
  const id = captured.id ?? 'terrain-traversability-cost';
  validateRequirement(id, Boolean(captured.grid?.affine), 'grid.affine must contain six values');
  validateRequirement(
    id,
    Boolean(captured.elevation?.storage),
    'elevation.storage must be a raster buffer or texture'
  );
  validateRequirement(
    id,
    captured.surfaceClasses === undefined || Boolean(captured.surfaceClasses?.storage),
    'surfaceClasses.storage must be a raster buffer or texture when supplied'
  );
  validateRequirement(id, Boolean(captured.output), 'output must supply the four raster views');
  const output = captureConstructionFields(captured.output, [
    'isotropicCost',
    'validity',
    'directionalCosts',
    'impassableMask',
    'status'
  ]);
  return Object.freeze({
    ...captured,
    id,
    grid: snapshotRasterGrid(captured.grid),
    elevation: Object.freeze(snapshotRasterBand(captured.elevation)),
    surfaceClasses:
      captured.surfaceClasses && Object.freeze(snapshotRasterBand(captured.surfaceClasses)),
    output: Object.freeze({
      ...output,
      status:
        output.status &&
        captureWritableStatusFields(id, output.status, TRAVERSABILITY_STATUS_FIELDS)
    })
  });
}

function validateBandViews(id: string, name: string, band: GPURasterBand, count: number): void {
  validateRequirement(
    id,
    ['float32', 'uint32', 'sint32'].includes(band.format),
    `${name}.format must be float32, uint32, or sint32`
  );
  validateRequirement(
    id,
    band.storage.kind === 'buffer' || band.storage.kind === 'texture',
    `${name}.storage.kind must be buffer or texture`
  );
  if (band.storage.kind === 'buffer') {
    validateSinglePackedView(
      band.storage.values,
      [band.format],
      `${id} ${name}.storage.values`,
      id
    );
    validateViewLength(id, `${name}.storage.values`, band.storage.values, count);
  }
  if (band.validity) {
    validateSinglePackedView(band.validity, ['uint32'], `${id} ${name}.validity`, id);
    validateViewLength(id, `${name}.validity`, band.validity, count);
  }
  if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
}

function usesDirectFloatElevation(elevation: GPURasterBand): boolean {
  return (
    elevation.format === 'float32' &&
    elevation.storage.kind === 'buffer' &&
    Boolean(elevation.validity) &&
    elevation.scale === undefined &&
    elevation.offset === undefined &&
    elevation.noDataValue === undefined
  );
}

function validateConversionDispatch(
  device: Device,
  id: string,
  grid: GPURasterMetadata,
  floatBufferConversion: boolean
): void {
  const limits = device.limits;
  const tileWidth = RASTER_CONVERSION_TILE_WIDTH;
  for (const [axis, length] of [
    ['width', grid.width],
    ['height', grid.height]
  ] as const) {
    validateMaximumCount(
      id,
      `grid.${axis} raster conversion workgroups`,
      Math.ceil(length / tileWidth),
      limits.maxComputeWorkgroupsPerDimension,
      'maxComputeWorkgroupsPerDimension'
    );
  }
  validateMaximumCount(
    id,
    'raster conversion workgroup width',
    tileWidth,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'raster conversion workgroup height',
    tileWidth,
    limits.maxComputeWorkgroupSizeY
  );
  validateMaximumCount(
    id,
    'raster conversion workgroup invocations',
    tileWidth ** 2,
    limits.maxComputeInvocationsPerWorkgroup
  );
  if (floatBufferConversion) {
    // Radius zero uses one f32 elevation and one uint32 validity word per invocation.
    validateMaximumCount(
      id,
      'elevation raster conversion workgroup bytes',
      tileWidth ** 2 * 2 * Float32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize
    );
  }
}

/**
 * Builds a cell friction raster and eight outgoing movement costs per cell. Local slope comes
 * from central or one-sided differences. Isotropic pace averages ascent and descent at that
 * grade magnitude. A directed move uses its signed rise and midpoint ground distance, weighted
 * by the mean endpoint surface/roughness factor. Closed or missing links carry positive infinity.
 *
 * For active roughness and step metrics the square window is clipped to the raster. Missing
 * samples are skipped. Roughness is the RMS height residual from the local tangent plane; step
 * height is the maximum absolute rise across adjacent sample centres in the window. The step
 * metric is resolution-dependent. A directed move also checks its own grade and rise limits.
 * Missing orthogonal neighbors use a one-sided difference, or zero when neither is usable.
 * DEM rise is computed by subtracting raw samples and applying the scale to the difference.
 * The offset cancels. For a float DEM with nonzero scale, the raw difference must fit float32.
 * With roughness enabled, a nonfinite float32 sum of squared residuals makes the cell unusable
 * and sets its impassable mask, even if the weighted RMS would fit.
 * On a unit-spaced vehicle DEM [0, 1, 0, 1], the two interior cells
 * have zero central grade and scalar routing can cross between them. The directional grade is
 * 1 and exceeds the vehicle limit. Use the directional stack when route feasibility matters.
 *
 * Per-frame: parameter buffer contents (agent, class multipliers and grid georeference), band
 * values and band validity. Compile-time: raster dimensions, cellSizeMode, window, band
 * metadata and which views are bound. Rows and direction offsets follow the input affine.
 */
export class GPUTerrainTraversabilityCost implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: ReturnType<typeof snapshotProps>;
  private readonly windowRadius: number;
  private readonly directFloatElevation: boolean;
  private readonly inputViews: readonly GraphDataView[];
  private readonly outputViews: readonly GraphDataView[];

  constructor(input: GPUTerrainTraversabilityCostProps) {
    const props = snapshotProps(input);
    const {id, grid, elevation, surfaceClasses, output} = props;
    this.id = id;
    this.props = props;
    const count = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count for directionalCosts', count, MAXIMUM_CELL_COUNT);
    validateRasterCellSizeMode(id, props.cellSizeMode);
    validateRasterGridAxisAligned(id, grid, props.cellSizeMode);
    validateRasterGridOrthogonal(id, grid);
    const window = props.window ?? '3x3';
    validateRequirement(id, Object.hasOwn(WINDOW_RADII, window), 'window must be 3x3, 5x5, or 7x7');
    this.windowRadius = WINDOW_RADII[window];
    this.directFloatElevation = usesDirectFloatElevation(elevation);

    validateBandViews(id, 'elevation', elevation, count);
    if (elevation.storage.kind === 'texture') {
      validateRasterTextureBand(`${id} elevation`, elevation, grid);
    } else {
      new GPURaster({id: `${id} elevation`, metadata: grid, bands: [elevation]});
    }
    if (surfaceClasses) {
      validateRequirement(
        id,
        surfaceClasses.format === 'uint32',
        'surfaceClasses.format must be uint32'
      );
      validateBandViews(id, 'surfaceClasses', surfaceClasses, count);
      validateRasterTextureBand(`${id} surfaceClasses`, surfaceClasses, grid);
      validateRasterLabelBand(`${id} surfaceClasses`, surfaceClasses, grid);
    }
    const directionCount = GPU_TERRAIN_TRAVERSABILITY_DIRECTIONS.length;
    const views = [
      ['parameters', props.parameters, 'float32', GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH],
      ['output.isotropicCost', output.isotropicCost, 'float32', count],
      ['output.directionalCosts', output.directionalCosts, 'float32', count * directionCount],
      ['output.validity', output.validity, 'uint32', count],
      ['output.impassableMask', output.impassableMask, 'uint32', count],
      ...TRAVERSABILITY_STATUS_FIELDS.flatMap(field => {
        const view = output.status?.[field];
        return view === undefined ? [] : [[`output.status.${field}`, view, 'uint32', 1] as const];
      })
    ] as const;
    for (const [name, view, format, length] of views) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    this.inputViews = [
      ...getRasterBandViews(elevation),
      ...(surfaceClasses ? getRasterBandViews(surfaceClasses) : []),
      props.parameters
    ];
    this.outputViews = getGraphOutputViews(output);
    const directElevationViews = this.directFloatElevation ? getRasterBandViews(elevation) : [];
    validateRasterWritableDispatches(id, this.inputViews, this.outputViews, [
      {
        inputs: [props.parameters, ...directElevationViews],
        outputs: [output.isotropicCost, output.validity]
      },
      {
        inputs: [props.parameters, ...directElevationViews.slice(0, 1)],
        outputs: [output.directionalCosts, output.impassableMask]
      },
      {
        inputs: [props.parameters],
        outputs: TRAVERSABILITY_STATUS_FIELDS.flatMap(field => output.status?.[field] ?? [])
      }
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {elevation, grid, surfaceClasses} = props;
    validateRasterBandBelongsToGraph(id, graph, elevation, []);
    if (surfaceClasses) validateRasterBandBelongsToGraph(id, graph, surfaceClasses, []);
    validateGraphViewsBelongToGraph(id, graph, [props.parameters, ...this.outputViews]);
    const floatBufferConversion =
      elevation.format === 'float32' &&
      elevation.storage.kind === 'buffer' &&
      !this.directFloatElevation;
    if (
      floatBufferConversion ||
      elevation.storage.kind === 'texture' ||
      surfaceClasses?.storage.kind === 'texture'
    ) {
      validateConversionDispatch(graph.device, id, grid, floatBufferConversion);
    }
    validateMaximumCount(
      id,
      'cell classification storage bindings',
      surfaceClasses ? 8 : 6,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateRasterStorageBindings(graph, id, [...this.inputViews, ...this.outputViews], {
      'canonical band and per-cell factor planes':
        grid.width * grid.height * Float32Array.BYTES_PER_ELEMENT
    });

    // Resolve raw nodata and validity without applying the DEM's vertical calibration.
    const heightSource =
      elevation.format === 'float32'
        ? getRasterBufferBandNodes(
            graph,
            id,
            {...elevation, scale: undefined, offset: undefined},
            grid,
            !this.directFloatElevation
          )
        : getRasterLabelBandNodes(graph, `${id}-elevation`, elevation, grid);
    const classSource =
      surfaceClasses && getRasterLabelBandNodes(graph, `${id}-surface`, surfaceClasses, grid);
    return [
      ...heightSource.nodes,
      ...(classSource?.nodes ?? []),
      ...createTraversabilityCostNodes(graph, props, this.windowRadius, heightSource, classSource)
    ];
  }
}
