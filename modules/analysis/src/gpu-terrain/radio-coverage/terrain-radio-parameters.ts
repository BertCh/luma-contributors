// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPURasterCellSizeMode,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, type ReadonlyCRSDefinition} from '@math.gl/geospatial/crs';
import {
  normalizeCRS,
  type NormalizedCRS,
  projJSONCRSParser,
  TypeScriptCRSError,
  wktCRSParser
} from '@math.gl/geospatial/projection';
import {
  getRasterGridGeoreference,
  validateRasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  GPU_EARTH_MEAN_RADIUS_METERS,
  GPU_WGS84_SEMI_MAJOR_AXIS_METERS
} from '../../analysis-core/contracts/earth';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateParameterTarget,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';

/** Keeps one receiver's transmitter segment within a single reduction workgroup. */
export const GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT = 256;
/** Bounds the exhaustive receiver/transmitter dispatch and its one-word-per-pair scratch views. */
export const GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT = 1_048_576;
/** Caps the number of interior elevations inspected by one profile scan. */
export const GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES = 256;
/** Supported carrier range for this terrestrial coverage model, in Hz. */
export const GPU_TERRAIN_RADIO_MINIMUM_FREQUENCY_HZ = 30_000_000;
export const GPU_TERRAIN_RADIO_MAXIMUM_FREQUENCY_HZ = 100_000_000_000;
/** Distance floor for the free-space term and upper bound for the local profile model, in metres. */
export const GPU_TERRAIN_RADIO_MINIMUM_DISTANCE_METERS = 1;
export const GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS = 500_000;

/** Number of packed float32 words in the settings view. */
export const GPU_TERRAIN_RADIO_PARAMETER_LENGTH = 7;

export type GPUTerrainRadioCoverageSettings = {
  /** Receiver antenna height above the DEM in metres, 0–10,000. Defaults to 1.5. */
  receiverHeight?: number;
  /** Effective Earth radius divided by mean Earth radius, at least 0.1. Defaults to 4/3. */
  effectiveEarthRadiusFactor?: number;
  /** Must match the contributor's cell-size mode. Declared angular grids require geographic mode. */
  cellSizeMode?: GPURasterCellSizeMode;
};

/** Mode tag prevents replaying settings for the wrong distance model. @internal */
export const TERRAIN_RADIO_CELL_SIZE_MODES = {
  uniform: 0,
  geographic: 1,
  'web-mercator': 2
} as const;

/** Both antennas are specified above local terrain. @internal */
export const TERRAIN_RADIO_MAXIMUM_ANTENNA_HEIGHT = 10_000;
/** Lower bound for the effective Earth radius factor. @internal */
const MINIMUM_EFFECTIVE_EARTH_RADIUS_FACTOR = 0.1;
/** Largest admissible curvature coefficient. @internal */
export const TERRAIN_RADIO_MAXIMUM_CURVATURE = Math.fround(
  1 / (2 * GPU_EARTH_MEAN_RADIUS_METERS * MINIMUM_EFFECTIVE_EARTH_RADIUS_FACTOR)
);

/** Checks an authority identifier when a caller declares one for a scaled raster mode. @internal */
export function validateTerrainRadioCRS(
  id: string,
  name: string,
  authority: string,
  cellSizeMode: Exclude<GPURasterCellSizeMode, 'uniform'>
): void {
  const accepted = cellSizeMode === 'geographic' ? ['EPSG:4326', 'OGC:CRS84'] : ['EPSG:3857'];
  validateRequirement(
    id,
    typeof authority === 'string' && accepted.includes(normalizeCRSIdentifier(authority)),
    `${name} must identify ${accepted.join(' or ')} for ${cellSizeMode} cell sizes`
  );
}

function validateTerrainRadioGridCRS(
  id: string,
  crs: GPURasterMetadata['coordinateReferenceSystem'],
  cellSizeMode: GPURasterCellSizeMode
): void {
  if (!crs) return;
  const prop = 'grid.coordinateReferenceSystem';
  const {authority, wellKnownText, projectionJson} = crs;
  if (cellSizeMode !== 'uniform' && authority !== undefined) {
    validateTerrainRadioCRS(id, `${prop}.authority`, authority, cellSizeMode);
  }
  const validateKind = (kind: NormalizedCRS['kind']) => {
    validateRequirement(
      id,
      kind !== 'geographic' || cellSizeMode === 'geographic',
      `cellSizeMode must be geographic for angular ${prop} coordinates`
    );
    validateRequirement(
      id,
      cellSizeMode !== 'geographic' || kind === 'geographic',
      `cellSizeMode geographic requires angular ${prop} coordinates`
    );
  };
  const validateDefinition = (definition: NormalizedCRS) => {
    validateKind(definition.kind);
    if (cellSizeMode === 'geographic') {
      validateRequirement(
        id,
        Math.abs(definition.angularUnit / (Math.PI / 180) - 1) <= 1e-12,
        `${prop} horizontal units must be degrees for geographic cell sizes`
      );
    } else {
      validateRequirement(
        id,
        definition.toMeter === 1,
        `${prop} horizontal units must be metres for ${cellSizeMode} cell sizes`
      );
      if (cellSizeMode === 'web-mercator') {
        const {parameters, ellipsoid} = definition;
        validateRequirement(
          id,
          definition.projection === 'merc' &&
            ellipsoid.semiMajorAxis === GPU_WGS84_SEMI_MAJOR_AXIS_METERS &&
            ellipsoid.eccentricitySquared === 0 &&
            definition.primeMeridian === 0 &&
            ['lon_0', 'lat_0', 'lat_ts', 'x_0', 'y_0'].every(
              parameter => Number(parameters[parameter] ?? 0) === 0
            ) &&
            Number(parameters['k_0'] ?? parameters['k'] ?? 1) === 1,
          `${prop} must describe EPSG:3857 for web-mercator cell sizes`
        );
      }
    }
  };
  if (typeof authority === 'string') {
    const identifier = normalizeCRSIdentifier(authority);
    if (identifier === 'OGC:CRS84' || identifier === 'OGC:CRS84h') {
      validateKind('geographic');
    } else {
      let definition: NormalizedCRS | undefined;
      try {
        definition = normalizeCRS(identifier);
      } catch (error) {
        // The provider-free resolver leaves unknown authority identifiers opaque.
        if (!(error instanceof TypeScriptCRSError)) throw error;
      }
      if (definition) validateDefinition(definition);
    }
  }
  for (const [field, definition] of [
    ['wellKnownText', wellKnownText],
    ['projectionJson', projectionJson]
  ] as const) {
    if (definition === undefined) continue;
    // Some grids declare only their geographic type, with no axis units to check.
    if (
      typeof definition === 'object' &&
      definition?.['type'] === 'GeographicCRS' &&
      Object.keys(definition).every(key => key === 'type' || key === 'name')
    ) {
      validateKind('geographic');
      continue;
    }
    let normalized: NormalizedCRS;
    try {
      normalized = normalizeCRS(definition as ReadonlyCRSDefinition, {
        parsers: [wktCRSParser, projJSONCRSParser]
      });
    } catch {
      validateRequirement(id, false, `${prop}.${field} must describe a supported CRS and units`);
    }
    validateDefinition(normalized);
  }
}

/** Checks and snapshots the grid geometry used by the contributor and parameter packer. @internal */
export function resolveTerrainRadioGrid(
  id: string,
  grid: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
) {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  const fields = captureConstructionFields(grid, [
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
    Array.isArray(fields.affine),
    'grid.affine must contain six finite values'
  );
  const captured = snapshotRasterGrid(fields);
  const cellCount = validateRasterGrid(id, captured);
  validateRequirement(
    id,
    captured.pixelInterpretation === 'area' || captured.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  validateRasterCellSizeMode(id, cellSizeMode);
  validateTerrainRadioGridCRS(id, captured.coordinateReferenceSystem, cellSizeMode);
  validateRasterGridAxisAligned(id, captured, cellSizeMode);
  validateRasterGridOrthogonal(id, captured);

  const georeference = getRasterGridGeoreference(captured);
  // Geographic row scales use latitude directly. Web Mercator scales are only defined here
  // on the standard EPSG:3857 map extent. Uniform kernels do not use the row edges.
  const edgeLimit = cellSizeMode === 'geographic' ? 90 : 20_037_508.342789244;
  if (cellSizeMode !== 'uniform') {
    validateFiniteNumber(id, 'grid first row edge', georeference.northEdge, -edgeLimit, edgeLimit);
    validateFiniteNumber(id, 'grid last row edge', georeference.southEdge, -edgeLimit, edgeLimit);
  }
  return {grid: captured, cellCount, cellSizeMode, georeference};
}

/**
 * Packs receiver height, inverse twice the effective Earth radius, two cell sizes, two
 * affine row edges, and the cell-size mode tag. Use Infinity for flat Earth. Repack with the
 * matching affine and mode when updating the parameter buffer between submissions.
 */
export function getGPUTerrainRadioCoverageParameterValues(
  settings: GPUTerrainRadioCoverageSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_TERRAIN_RADIO_PARAMETER_LENGTH)
): Float32Array {
  const id = 'terrain-radio-coverage';
  validateParameterTarget(id, target, GPU_TERRAIN_RADIO_PARAMETER_LENGTH);
  const {receiverHeight = 1.5, effectiveEarthRadiusFactor = 4 / 3} = settings;
  const {cellSizeMode, georeference} = resolveTerrainRadioGrid(id, grid, settings.cellSizeMode);
  validateFiniteNumber(
    id,
    'receiverHeight',
    receiverHeight,
    0,
    TERRAIN_RADIO_MAXIMUM_ANTENNA_HEIGHT
  );
  if (effectiveEarthRadiusFactor !== Infinity) {
    validateFiniteNumber(
      id,
      'effectiveEarthRadiusFactor',
      effectiveEarthRadiusFactor,
      MINIMUM_EFFECTIVE_EARTH_RADIUS_FACTOR
    );
  }
  target.set([
    receiverHeight,
    1 / (2 * GPU_EARTH_MEAN_RADIUS_METERS * effectiveEarthRadiusFactor),
    ...georeference.cellSize,
    cellSizeMode === 'uniform' ? 0 : georeference.northEdge,
    cellSizeMode === 'uniform' ? 0 : georeference.southEdge,
    TERRAIN_RADIO_CELL_SIZE_MODES[cellSizeMode]
  ]);
  return target;
}
