// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier} from '@math.gl/geospatial/crs';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {validateRasterWritableDispatches} from '../../raster-analysis/raster-grid/raster-view-validation';
import {
  GPUTerrainHorizon,
  GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT,
  GPU_TERRAIN_HORIZON_MINIMUM_DIRECTION_COUNT,
  type GPUTerrainHorizonFormat,
  type GPUTerrainHorizonProps
} from '../terrain-illumination/gpu-terrain-horizon';
import {getTerrainHorizonStorageLength} from '../terrain-illumination/terrain-illumination-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  createSkyVisibilityDilutionNodes,
  GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS,
  GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES,
  getSkyVisibilityGeometryLength
} from './sky-visibility-dilution-kernels';
import {GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH} from './sky-visibility-dilution-parameters';

/** Terrain source for the visibility calculation. Both routes use the GPUTerrainHorizon layout. */
export type GPUSkyVisibilityDilutionTerrain = {
  /** Compass sectors centered at sector * 360 / directionCount degrees. An integer in [4, 64]. */
  directionCount: number;
  /** Storage format of horizon. Defaults to float32. */
  horizonFormat?: GPUTerrainHorizonFormat;
  /**
   * Pixel-major horizon from GPUTerrainHorizon, or a caller-owned destination for the DEM route.
   * Float32 stores one degree value per sector. Unorm16 stores two codes per uint32 word.
   */
  horizon: GraphDataView<'float32'> | GraphDataView<'uint32'>;
} & (
  | {
      kind: 'horizon';
      /**
       * Defaults to 'terrain-grid', the GPUTerrainHorizon convention. It requires an axis-aligned
       * grid with east-increasing columns and true north along positive world y. Choose 'compass'
       * for a supplied horizon already expressed in true compass sectors, independent of the grid.
       */
      sectorFrame?: 'terrain-grid' | 'compass';
      /** Optional per-cell validity from the horizon producer. A zero marks the cell unavailable. */
      validity?: GraphDataView<'uint32'>;
    }
  | ({
      /** The DEM route needs a compass-aligned grid and an axis-aligned, east-increasing affine. */
      kind: 'dem';
    } & Pick<GPUTerrainHorizonProps, 'elevation' | 'maximumRadius' | 'stepGrowth'> & {
        /** Inferred from a supported CRS. Without CRS metadata this defaults to local metres. */
        cellSizeMode?: GPURasterCellSizeMode;
        /** Standard GPUTerrainHorizon settings, packed for the same grid. */
        parameters: GPUTerrainHorizonProps['parameters'];
      })
);

/** Caller-owned packed output views. Each raster view has one row per grid cell. */
export type GPUSkyVisibilityDilutionOutput = {
  /** Count even when DOP is unavailable. A zero with INPUT_INCOMPLETE marks an unknown count. */
  visibleSatelliteCount: GraphDataView<'uint32'>;
  /** float32x4 channels are GDOP, PDOP, HDOP, VDOP in that order. Invalid rows are all NaN. */
  dilution: GraphDataView<'float32x4'>;
  /** One where all four DOP values are available, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /**
   * Per cell: zero on success, or a flag from {@link GPU_SKY_VISIBILITY_DILUTION_CELL_FLAGS}.
   * INSUFFICIENT_SATELLITES (1) means fewer than four visible rows. SINGULAR_GEOMETRY (2) means
   * four or more visible rows, but an unsafe inverse. INPUT_INCOMPLETE (4) means invalid mask,
   * directions or necessary horizon data; it takes precedence over the other flags.
   */
  cellFlags: GraphDataView<'uint32'>;
  /** The scalar approximation flag is one because visibility samples discrete terrain sectors. */
  status: Required<Pick<GPUApproximationStatusPort, 'approximation'>>;
};

/** Properties of {@link GPUSkyVisibilityDilution}. */
export type GPUSkyVisibilityDilutionProps = {
  /** Graph node ID prefix. Defaults to sky-visibility-dilution. */
  id?: string;
  /** Output raster grid; cells are written in its existing affine order. */
  grid: GPURasterMetadata;
  /** Obstruction horizon or the elevation and settings used to calculate it. */
  terrain: GPUSkyVisibilityDilutionTerrain;
  /**
   * Packed float32x2 rows [compass azimuth, elevation] in degrees. Azimuth is clockwise from
   * local north in [0, 360] (360 equals 0). Elevation is in [-90, 90]. Zero rows are supported.
   */
  satelliteDirections: GraphDataView<'float32x2'>;
  /** Packed mask, as returned by getGPUSkyVisibilityDilutionParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUSkyVisibilityDilutionOutput;
};

const CELL_OUTPUT_FIELDS = ['visibleSatelliteCount', 'dilution', 'validity', 'cellFlags'] as const;
const STATUS_FIELDS = ['approximation'] as const;
// A uint32 index also needs room for up to 63 leading storage-alignment words.
const MAXIMUM_HORIZON_ELEMENT_COUNT = 0xffffffff - 63;
// The march emits at most one node per sector plus uploads and elevation canonicalization.
const HORIZON_AUXILIARY_NODE_ALLOWANCE = 8;
// Both raster primitives used to canonicalize DEM bands dispatch 8×8 workgroups.
const ELEVATION_CONVERSION_WORKGROUP_EDGE = 8;

function getCompassGridCellSizeMode(
  id: string,
  referenceSystem: GPURasterMetadata['coordinateReferenceSystem']
): GPURasterCellSizeMode | undefined {
  // Unlabelled grids use the caller's local east/north axes, with units set by cellSizeMode.
  if (referenceSystem === undefined) return undefined;
  const authority = normalizeCRSIdentifier(referenceSystem.authority ?? '');
  if (authority === 'EPSG:4326' || authority === 'OGC:CRS84') return 'geographic';
  if (authority === 'EPSG:3857') return 'web-mercator';
  validateRequirement(
    id,
    false,
    'grid.coordinateReferenceSystem must identify a supported compass-aligned CRS (EPSG:4326, OGC:CRS84, or EPSG:3857); use a supplied compass horizon for other grids'
  );
}

/**
 * Maps satellite visibility and unweighted geometric dilution of precision in a common local
 * east/north/up frame. The caller computes satellite directions in float64 on the CPU; orbit
 * propagation and position-dependent directions within a tile are outside this operation.
 *
 * Visibility uses the nearest circular horizon sector, choosing the higher sector on an exact
 * half-sector tie before wraparound. A satellite must meet both the elevation mask and the
 * sampled horizon (inclusive). Packed angles are compared to their exact encoded thresholds.
 * Counts and DOP use one receiver clock term for all satellites.
 * The fixed 4x4 float32 inverse uses its centered spatial block and a conditioning bound. Each
 * cell visits at most GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES rows.
 *
 * Compile-time: grid, view shapes and identities, terrain route and its horizon settings
 * other than parameter contents. Per-frame: satellite directions, elevation mask and either
 * the horizon and its validity or the DEM and its horizon parameters. Raster distances and
 * row direction on the DEM route are handled by GPUTerrainHorizon using the input affine.
 * For DEM and terrain-grid horizons, declared CRS authorities are limited to EPSG:4326,
 * OGC:CRS84 and EPSG:3857. Raster x and y must represent longitude/easting and latitude/northing,
 * respectively. Without CRS metadata the caller supplies an east/north grid in the units of
 * the selected cell size mode.
 */
export class GPUSkyVisibilityDilution implements GPUCommandNodeProducer {
  readonly id: string;
  /** Upper bound on the command nodes, including the optional terrain march. */
  readonly estimatedCommandNodeCount: number;

  private readonly pixelCount: number;
  private readonly props: Readonly<GPUSkyVisibilityDilutionProps>;
  private readonly horizonProducer?: GPUTerrainHorizon;

  constructor(input: GPUSkyVisibilityDilutionProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'grid',
      'terrain',
      'satelliteDirections',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'sky-visibility-dilution';
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    this.pixelCount = validateRasterGrid(id, grid);
    const inputTerrain = captured.terrain;
    const kind = inputTerrain.kind;
    const terrainFields = captureConstructionFields(inputTerrain, [
      'directionCount',
      'horizonFormat',
      'horizon'
    ]);
    const {directionCount, horizonFormat = 'float32', horizon} = terrainFields;
    validateRequirement(
      id,
      kind === 'horizon' || kind === 'dem',
      'terrain.kind must be horizon or dem'
    );
    validateCapacity(
      id,
      'terrain.directionCount',
      directionCount,
      GPU_TERRAIN_HORIZON_MINIMUM_DIRECTION_COUNT,
      GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT
    );
    validateRequirement(
      id,
      horizonFormat === 'float32' || horizonFormat === 'unorm16',
      'terrain.horizonFormat must be float32 or unorm16'
    );
    validateMaximumCount(
      id,
      'grid cell count times terrain.directionCount',
      this.pixelCount * directionCount,
      MAXIMUM_HORIZON_ELEMENT_COUNT
    );
    validateSinglePackedView(
      horizon,
      [horizonFormat === 'float32' ? 'float32' : 'uint32'],
      `${id} terrain.horizon`,
      id
    );
    validateViewLength(
      id,
      'terrain.horizon',
      horizon,
      getTerrainHorizonStorageLength(horizonFormat, this.pixelCount, directionCount)
    );

    const terrain: GPUSkyVisibilityDilutionTerrain =
      kind === 'dem'
        ? Object.freeze({
            ...terrainFields,
            ...captureConstructionFields(inputTerrain, [
              'parameters',
              'maximumRadius',
              'stepGrowth',
              'cellSizeMode'
            ]),
            kind: 'dem',
            elevation: Object.freeze(snapshotRasterBand(inputTerrain.elevation))
          })
        : Object.freeze({
            ...terrainFields,
            ...captureConstructionFields(inputTerrain, ['validity', 'sectorFrame']),
            kind: 'horizon'
          });
    if (terrain.kind === 'horizon') {
      validateRequirement(
        id,
        terrain.sectorFrame === undefined ||
          terrain.sectorFrame === 'terrain-grid' ||
          terrain.sectorFrame === 'compass',
        'terrain.sectorFrame must be terrain-grid or compass'
      );
    }
    let gridCellSizeMode: GPURasterCellSizeMode | undefined;
    if (terrain.kind === 'dem' || terrain.sectorFrame !== 'compass') {
      const [columnEast, rowEast, , columnNorth, rowNorth] = grid.affine;
      validateRequirement(
        id,
        columnEast > 0 && rowEast === 0 && columnNorth === 0 && rowNorth !== 0,
        `${terrain.kind === 'dem' ? 'terrain.kind dem' : 'terrain.sectorFrame terrain-grid'} requires grid.affine to have axis-aligned, east-increasing columns and nonzero rows`
      );
      gridCellSizeMode = getCompassGridCellSizeMode(id, grid.coordinateReferenceSystem);
    }

    const outputFields = captureConstructionFields(captured.output, [
      ...CELL_OUTPUT_FIELDS,
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must supply approximation'
    );
    validateStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported; only approximation is writable`
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureConstructionFields(outputFields.status, STATUS_FIELDS)
    });
    const {satelliteDirections, parameters} = captured;
    validateSinglePackedView(satelliteDirections, ['float32x2'], `${id} satelliteDirections`, id);
    validateCapacity(
      id,
      'satelliteDirections.length',
      satelliteDirections.length,
      0,
      GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH);
    for (const field of CELL_OUTPUT_FIELDS) {
      validateSinglePackedView(
        output[field],
        [field === 'dilution' ? 'float32x4' : 'uint32'],
        `${id} output.${field}`,
        id
      );
      validateViewLength(id, `output.${field}`, output[field], this.pixelCount);
    }
    validateSinglePackedView(
      output.status.approximation,
      ['uint32'],
      `${id} output.status.approximation`,
      id
    );
    validateViewLength(id, 'output.status.approximation', output.status.approximation, 1);
    if (terrain.kind === 'horizon' && terrain.validity !== undefined) {
      validateSinglePackedView(terrain.validity, ['uint32'], `${id} terrain.validity`, id);
      validateViewLength(id, 'terrain.validity', terrain.validity, this.pixelCount);
    }
    const outputs = [
      ...CELL_OUTPUT_FIELDS.map(field => output[field]),
      output.status.approximation
    ];
    const preparationInputs = satelliteDirections.length
      ? [parameters, satelliteDirections]
      : [parameters];
    const measurementInputs =
      terrain.kind === 'horizon' && terrain.validity ? [horizon, terrain.validity] : [horizon];
    const terrainInputs =
      terrain.kind === 'dem'
        ? [...getRasterBandViews(terrain.elevation), terrain.parameters]
        : measurementInputs;
    validateRasterWritableDispatches(
      id,
      [...preparationInputs, ...terrainInputs],
      terrain.kind === 'dem' ? [...outputs, horizon] : outputs,
      [
        ...(terrain.kind === 'dem' ? [{inputs: terrainInputs, outputs: [horizon]}] : []),
        {inputs: preparationInputs, outputs: []},
        {inputs: measurementInputs, outputs}
      ]
    );
    this.props = Object.freeze({...captured, grid, terrain, output});
    this.estimatedCommandNodeCount =
      2 + (terrain.kind === 'dem' ? directionCount + HORIZON_AUXILIARY_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (terrain.kind === 'dem') {
      if (gridCellSizeMode !== undefined) {
        validateRequirement(
          id,
          terrain.cellSizeMode === undefined || terrain.cellSizeMode === gridCellSizeMode,
          `terrain.cellSizeMode must be ${gridCellSizeMode} for grid.coordinateReferenceSystem`
        );
      }
      if (terrain.elevation.storage.kind === 'texture') {
        validateRasterTextureBand(`${id} terrain.elevation`, terrain.elevation, grid);
      } else {
        for (const field of ['scale', 'offset'] as const) {
          const value = terrain.elevation[field];
          if (value !== undefined) validateFiniteNumber(id, `terrain.elevation.${field}`, value);
        }
        new GPURaster({id: `${id} terrain.elevation`, metadata: grid, bands: [terrain.elevation]});
      }
      this.horizonProducer = new GPUTerrainHorizon({
        id: `${id} terrain`,
        grid,
        elevation: terrain.elevation,
        parameters: terrain.parameters,
        maximumRadius: terrain.maximumRadius,
        stepGrowth: terrain.stepGrowth,
        cellSizeMode: terrain.cellSizeMode ?? gridCellSizeMode,
        directionCount,
        horizonFormat,
        output: {horizon}
      });
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {grid, terrain, satelliteDirections, parameters, output} = props;
    const views = {
      'terrain.horizon': terrain.horizon,
      'terrain.validity': terrain.kind === 'horizon' ? terrain.validity : undefined,
      satelliteDirections: satelliteDirections,
      parameters,
      'output.visibleSatelliteCount': output.visibleSatelliteCount,
      'output.dilution': output.dilution,
      'output.validity': output.validity,
      'output.cellFlags': output.cellFlags,
      'output.status.approximation': output.status.approximation
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateTerrainBindings(
      graph,
      id,
      {
        ...views,
        satelliteDirections: satelliteDirections.length === 0 ? undefined : satelliteDirections
      },
      {'satellite geometry': getSkyVisibilityGeometryLength(satelliteDirections.length) * 4}
    );
    validateMaximumCount(
      id,
      'visibility storage bindings',
      views['terrain.validity'] ? 8 : 7,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    if (terrain.kind === 'dem') {
      validateMaximumCount(
        id,
        'terrain.elevation conversion workgroups per dispatch dimension',
        Math.ceil(Math.max(grid.width, grid.height) / ELEVATION_CONVERSION_WORKGROUP_EDGE),
        graph.device.limits.maxComputeWorkgroupsPerDimension
      );
    }
    return [
      ...(this.horizonProducer?.getCommandNodes(graph) ?? []),
      ...createSkyVisibilityDilutionNodes(graph, id, this.pixelCount, props)
    ];
  }
}
