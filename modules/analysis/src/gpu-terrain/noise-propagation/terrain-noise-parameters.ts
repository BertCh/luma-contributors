// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import {normalizeCRS, TypeScriptCRSError} from '@math.gl/geospatial/projection';
import {
  getRasterGridGeoreference,
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateParameterTarget,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';

/** Nominal octave-band centers, in Hz, in the order of the spectral inputs. */
export const GPU_TERRAIN_NOISE_OCTAVE_BANDS = Object.freeze([
  63, 125, 250, 500, 1000, 2000, 4000, 8000
] as const);

/** Standard octave-band A-weighting corrections, in dB, in spectral input order. @internal */
export const TERRAIN_NOISE_A_WEIGHTING = [-26.2, -16.1, -8.6, -3.2, 0, 1.2, 1, -1.1] as const;

/** One parallel reduction workgroup handles all the sources of a receiver. */
export const GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT = 256;
/** Bounds the exhaustive receiver/source dispatch and its pair-sized scratch buffers. */
export const GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT = 1_048_576;
/** Slant distances above this value are extrapolations of the model. @internal */
export const TERRAIN_NOISE_MODEL_DISTANCE_METERS = 1000;
/** Caps the local terrain and ground-factor samples along each ray. */
export const GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES = 256;
/** Packed mode tags let the shader refuse parameters written for a different grid metric. @internal */
export const TERRAIN_NOISE_CELL_SIZE_MODES = {
  uniform: 0,
  geographic: 1,
  'web-mercator': 2
} as const;
/** Number of float32 words in the per-frame settings view. */
export const GPU_TERRAIN_NOISE_PARAMETER_LENGTH = 7 + GPU_TERRAIN_NOISE_OCTAVE_BANDS.length;

/** Values packed into the caller's per-frame parameter buffer. */
export type GPUTerrainNoisePropagationSettings = {
  /** Match the contributor's construction-time cellSizeMode. Defaults to uniform. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Receiver height in metres above the DEM. Defaults to 1.5. */
  receiverHeight?: number;
  /** Path ground factor in [0, 1]. Defaults to hard ground (0). A ground raster overrides it. */
  groundFactor?: number;
  /** One nonnegative absorption coefficient (dB/km) per nominal octave band. */
  atmosphericAbsorption: ArrayLike<number>;
};

/** Checks an explicit CRS identifier against the coordinate model used by the ray. @internal */
export function validateTerrainNoiseCRS(
  id: string,
  prop: string,
  cellSizeMode: Exclude<GPURasterCellSizeMode, 'uniform'>,
  identifier: string
): void {
  const accepted = cellSizeMode === 'web-mercator' ? ['EPSG:3857'] : ['EPSG:4326', 'OGC:CRS84'];
  validateRequirement(
    id,
    typeof identifier === 'string' && accepted.includes(normalizeCRSIdentifier(identifier)),
    `${prop} must identify ${accepted.join(' or ')} for ${cellSizeMode} cell sizes`
  );
}

function isAngularCRSIdentifier(identifier: unknown): boolean {
  if (typeof identifier !== 'string') return false;
  const normalized = normalizeCRSIdentifier(identifier);
  if (['OGC:CRS84', 'OGC:CRS84h', 'OGC:CRS83', 'OGC:CRS27'].includes(normalized)) return true;
  try {
    return normalizeCRS(normalized).kind === 'geographic';
  } catch (error) {
    // Unknown authority codes have no unit information in the local resolver.
    if (!(error instanceof TypeScriptCRSError)) throw error;
    return false;
  }
}

/** Validates explicit raster CRS metadata using its root type and authority identifiers. */
function validateTerrainNoiseRasterCRS(
  id: string,
  cellSizeMode: GPURasterCellSizeMode,
  crs: GPURasterMetadata['coordinateReferenceSystem']
): void {
  if (!crs) return;
  const prop = 'grid.coordinateReferenceSystem';
  const identifiers = [];
  if (crs.authority !== undefined) identifiers.push(crs.authority);
  const jsonIdentifier = crs.projectionJson?.['id'];
  if (
    jsonIdentifier &&
    typeof jsonIdentifier === 'object' &&
    'authority' in jsonIdentifier &&
    typeof jsonIdentifier.authority === 'string' &&
    'code' in jsonIdentifier &&
    ['number', 'string'].includes(typeof jsonIdentifier.code)
  ) {
    identifiers.push(`${jsonIdentifier.authority}:${jsonIdentifier.code}`);
  }
  let root: WKTCRSNode | undefined;
  if (crs.wellKnownText !== undefined) {
    try {
      root = parseWKTCRS(crs.wellKnownText).root;
    } catch {
      validateRequirement(
        id,
        cellSizeMode === 'uniform',
        `${prop}.wellKnownText must contain valid CRS syntax`
      );
    }
    for (const node of root?.values ?? []) {
      if (node.type !== 'node' || !['ID', 'AUTHORITY'].includes(node.keyword.toUpperCase()))
        continue;
      const [authority, code] = node.values;
      if (authority?.type === 'string' && (code?.type === 'string' || code?.type === 'number')) {
        identifiers.push(`${authority.value}:${code.value}`);
      }
    }
  }
  if (cellSizeMode === 'uniform') {
    const wktKind = root?.keyword.toUpperCase();
    const jsonKind = crs.projectionJson?.['type'];
    const jsonCoordinateSystem = crs.projectionJson?.['coordinate_system'];
    const hasEllipsoidalAxes =
      (jsonCoordinateSystem &&
        typeof jsonCoordinateSystem === 'object' &&
        'subtype' in jsonCoordinateSystem &&
        jsonCoordinateSystem.subtype === 'ellipsoidal') ||
      root?.values.some(
        node =>
          node.type === 'node' &&
          node.keyword.toUpperCase() === 'CS' &&
          node.values[0]?.type === 'enumeration' &&
          node.values[0].value.toLowerCase() === 'ellipsoidal'
      );
    validateRequirement(
      id,
      !['GEOGCS', 'GEOGCRS', 'GEOGRAPHICCRS'].includes(wktKind ?? '') &&
        jsonKind !== 'GeographicCRS' &&
        jsonKind !== 'DerivedGeographicCRS' &&
        !hasEllipsoidalAxes &&
        !identifiers.some(isAngularCRSIdentifier),
      `${prop} declares angular coordinates; uniform cell sizes require metres. Use geographic cell sizes for WGS84 degree grids`
    );
    return;
  }
  if (crs.wellKnownText !== undefined || crs.projectionJson !== undefined) {
    validateRequirement(
      id,
      identifiers.length !== 0,
      `${prop} must supply a root authority identifier for ${cellSizeMode} cell sizes`
    );
  }
  for (const identifier of identifiers) validateTerrainNoiseCRS(id, prop, cellSizeMode, identifier);
}

/** Captures and validates grid geometry equally for construction and parameter replay. @internal */
export function resolveTerrainNoiseGrid(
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
  validateRasterCellSizeMode(id, cellSizeMode);
  validateRasterGridAxisAligned(id, captured, cellSizeMode);
  validateRasterGridOrthogonal(id, captured);
  validateRequirement(
    id,
    captured.pixelInterpretation === 'area' || captured.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  validateTerrainNoiseRasterCRS(id, cellSizeMode, captured.coordinateReferenceSystem);
  const georeference = getRasterGridGeoreference(captured);
  const latitudeLimit = cellSizeMode === 'geographic' ? 90 : Infinity;
  validateFiniteNumber(
    id,
    'grid north edge',
    georeference.northEdge,
    -latitudeLimit,
    latitudeLimit
  );
  validateFiniteNumber(
    id,
    'grid south edge',
    georeference.southEdge,
    -latitudeLimit,
    latitudeLimit
  );
  return {grid: captured, cellCount, cellSizeMode, georeference};
}

/**
 * Packs `[receiverHeight, groundFactor, cellSizeX, cellSizeY, northEdge, southEdge, ...absorption, mode]`.
 * Repack if an affine changes, retaining its dimensions and the contributor's cell-size mode.
 */
export function getGPUTerrainNoisePropagationParameterValues(
  settings: GPUTerrainNoisePropagationSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_TERRAIN_NOISE_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUTerrainNoisePropagationParameterValues';
  validateParameterTarget(id, target, GPU_TERRAIN_NOISE_PARAMETER_LENGTH);
  const {receiverHeight = 1.5, groundFactor = 0, atmosphericAbsorption} = settings;
  const {
    cellSizeMode,
    georeference: {cellSize, northEdge, southEdge}
  } = resolveTerrainNoiseGrid(id, grid, settings.cellSizeMode);
  validateFiniteNumber(id, 'receiverHeight', receiverHeight, 0);
  validateFiniteNumber(id, 'groundFactor', groundFactor, 0, 1);
  validateRequirement(
    id,
    atmosphericAbsorption?.length === GPU_TERRAIN_NOISE_OCTAVE_BANDS.length,
    'atmosphericAbsorption must contain exactly 8 coefficients (dB/km)'
  );
  const coefficients = Array.from(atmosphericAbsorption);
  for (const [band, coefficient] of coefficients.entries()) {
    validateFiniteNumber(id, `atmosphericAbsorption[${band}]`, coefficient, 0);
  }
  target.set([
    receiverHeight,
    groundFactor,
    ...cellSize,
    northEdge,
    southEdge,
    ...coefficients,
    TERRAIN_NOISE_CELL_SIZE_MODES[cellSizeMode]
  ]);
  return target;
}
