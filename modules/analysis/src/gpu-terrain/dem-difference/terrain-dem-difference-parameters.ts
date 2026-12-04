// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, type PROJJSONCRS} from '@math.gl/geospatial/crs';
import {normalizeCRS, projJSONCRSParser, wktCRSParser} from '@math.gl/geospatial/projection';
import {GPU_WGS84_SEMI_MAJOR_AXIS_METERS} from '../../analysis-core/contracts/earth';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../../raster-analysis/raster-band-utils';

/** Maximum grid size, keeping the three count planes within one portable storage binding. */
export const GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT = 8_388_608;
/** Word count of the packed affine-derived area, row coordinates and detection threshold. */
export const GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH = 4;

export const DEM_DIFFERENCE_PARAMETER = {
  cellArea: 0,
  originY: 1,
  rowStepY: 2,
  levelOfDetection: 3
} as const;

const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPUTerrainDEMDifferenceParameterOptions = {
  /** Absolute elevation-change threshold in the common vertical unit. */
  levelOfDetection: number;
  /** Must match the contributor. Defaults to uniform affine units. */
  cellSizeMode?: GPURasterCellSizeMode;
};

type DeclaredAreaMode =
  | GPURasterCellSizeMode
  | 'non-degree-geographic'
  | 'projected'
  | 'geocentric';

function getDeclaredAreaMode(definition: string | PROJJSONCRS): DeclaredAreaMode | undefined {
  const normalized =
    typeof definition === 'string' ? normalizeCRSIdentifier(definition) : definition;
  if (typeof normalized === 'string') {
    if (['EPSG:3857', 'EPSG:3785', 'EPSG:900913', 'EPSG:102113'].includes(normalized)) {
      return 'web-mercator';
    }
    if (
      ['OGC:CRS84', 'OGC:CRS84H', 'OGC:CRS83', 'OGC:CRS27', 'EPSG:4258'].includes(
        normalized.toUpperCase()
      )
    ) {
      return 'geographic';
    }
  }
  try {
    const crs = normalizeCRS(normalized, {
      mode: 'horizontal',
      parsers: [wktCRSParser, projJSONCRSParser]
    });
    if (crs.kind === 'geographic') {
      return Math.abs(crs.angularUnit - Math.PI / 180) < 1e-12
        ? 'geographic'
        : 'non-degree-geographic';
    }
    if (crs.kind === 'geocentric') return 'geocentric';
    if (crs.kind === 'projected') {
      const {parameters, ellipsoid} = crs;
      // The structured math.gl parsers normalize pseudo-Mercator to spherical `merc`.
      const isWebMercator =
        crs.projection === 'merc' &&
        crs.toMeter === 1 &&
        ellipsoid.semiMajorAxis === GPU_WGS84_SEMI_MAJOR_AXIS_METERS &&
        ellipsoid.eccentricitySquared === 0 &&
        crs.primeMeridian === 0 &&
        ['lon_0', 'lat_0', 'lat_ts', 'x_0', 'y_0'].every(
          parameter => Number(parameters[parameter] ?? 0) === 0
        ) &&
        Number(parameters['k_0'] ?? parameters['k'] ?? 1) === 1;
      return isWebMercator ? 'web-mercator' : 'uniform';
    }
  } catch {
    // Even without a resolved datum or projection, a structured CRS can declare its axes.
    if (typeof normalized === 'string') {
      if (/^\s*(GEOGCS|GEOGCRS|GEOGRAPHICCRS)\s*[[(]/i.test(normalized)) return 'geographic';
      if (/^\s*(PROJCS|PROJCRS|PROJECTEDCRS)\s*[[(]/i.test(normalized)) return 'projected';
      if (/^\s*GEOCCS\s*[[(]/i.test(normalized)) return 'geocentric';
    } else {
      if (normalized.type === 'GeographicCRS' || normalized.type === 'DerivedGeographicCRS')
        return 'geographic';
      if (normalized.type === 'ProjectedCRS') return 'projected';
    }
  }
  return undefined;
}

function validateTerrainDEMDifferenceCRS(
  id: string,
  crs: GPURasterMetadata['coordinateReferenceSystem'],
  cellSizeMode: GPURasterCellSizeMode
): void {
  if (!crs) return;
  const json = crs.projectionJson as PROJJSONCRS | undefined;
  const jsonIdentifier = json?.id;
  const jsonAuthority =
    jsonIdentifier !== null &&
    typeof jsonIdentifier === 'object' &&
    'authority' in jsonIdentifier &&
    typeof jsonIdentifier.authority === 'string' &&
    'code' in jsonIdentifier &&
    (typeof jsonIdentifier.code === 'number' || typeof jsonIdentifier.code === 'string')
      ? `${jsonIdentifier.authority}:${jsonIdentifier.code}`
      : undefined;
  const definitions = [crs.authority, crs.wellKnownText, json, jsonAuthority];
  for (const definition of definitions) {
    if (definition === undefined) continue;
    const declaredMode = getDeclaredAreaMode(definition);
    validateRequirement(
      id,
      declaredMode === undefined ||
        declaredMode === cellSizeMode ||
        (declaredMode === 'projected' && cellSizeMode !== 'geographic'),
      `grid.coordinateReferenceSystem must be compatible with cellSizeMode '${cellSizeMode}' (declares ${declaredMode} coordinates)`
    );
  }
}

export function resolveTerrainDEMDifferenceGrid(
  id: string,
  input: GPURasterMetadata,
  cellSizeMode: GPURasterCellSizeMode
) {
  validateRequirement(id, input != null, 'grid must be supplied');
  const fields = captureConstructionFields(input, [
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
    Array.isArray(fields.affine) &&
      fields.affine.length === 6 &&
      fields.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const grid = snapshotRasterGrid(fields);
  const cellCount = validateRasterGrid(id, grid);
  validateRasterCellSizeMode(id, cellSizeMode);
  validateTerrainDEMDifferenceCRS(id, grid.coordinateReferenceSystem, cellSizeMode);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const [columnX, rowX, , columnY, rowY, affineOriginY] = grid.affine;
  const cellArea = Math.fround(Math.abs(columnX * rowY - rowX * columnY));
  validateRequirement(
    id,
    Number.isFinite(cellArea) && cellArea >= MINIMUM_NORMAL_FLOAT32,
    'grid.affine absolute determinant must be positive normal float32'
  );
  if (cellSizeMode === 'uniform') {
    return {grid, cellCount, cellArea, originY: 0, rowStepY: 0};
  }

  validateRequirement(
    id,
    rowX === 0 && columnY === 0,
    'grid.affine must be axis-aligned for geographic or web-mercator cellSizeMode'
  );
  const originY = Math.fround(affineOriginY);
  const rowStepY = Math.fround(rowY);
  const firstEdgeRow = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  const lastEdgeRow = grid.height + firstEdgeRow;
  const firstCenter = Math.fround(originY + (firstEdgeRow + 0.5) * rowStepY);
  const lastCenter = Math.fround(originY + (lastEdgeRow - 0.5) * rowStepY);
  validateRequirement(
    id,
    Number.isFinite(firstCenter) &&
      Number.isFinite(lastCenter) &&
      Math.abs(rowStepY) >= MINIMUM_NORMAL_FLOAT32,
    'grid.affine must give finite float32 row centers and a normal row step'
  );
  if (cellSizeMode === 'geographic') {
    for (const [origin, step] of [
      [affineOriginY, rowY],
      [originY, rowStepY]
    ]) {
      const firstEdge = origin + firstEdgeRow * step;
      const lastEdge = origin + lastEdgeRow * step;
      validateRequirement(
        id,
        Math.abs(firstEdge) <= 90 && Math.abs(lastEdge) <= 90,
        'grid.affine geographic outer latitude edges must be within [-90, 90] degrees'
      );
    }
    validateRequirement(
      id,
      Math.abs(firstCenter) < 90 && Math.abs(lastCenter) < 90,
      'grid.affine packed geographic row centers must be strictly between -90 and 90 degrees'
    );
  }
  return {grid, cellCount, cellArea, originY, rowStepY};
}

/**
 * Packs `[abs(affine determinant), originY, rowStepY, levelOfDetection]` as float32. For
 * uniform areas both row-coordinate words are zero. Repack with the same dimensions, pixel
 * interpretation and cell-size mode as the contributor and align both epochs and coverage to
 * the new affine before replay. An optional destination must hold at least four words.
 */
export function getGPUTerrainDEMDifferenceParameterValues(
  grid: GPURasterMetadata,
  options: GPUTerrainDEMDifferenceParameterOptions,
  target: Float32Array = new Float32Array(GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUTerrainDEMDifferenceParameterValues';
  const {cellArea, originY, rowStepY} = resolveTerrainDEMDifferenceGrid(
    id,
    grid,
    options.cellSizeMode ?? 'uniform'
  );
  const levelOfDetection = Math.fround(options.levelOfDetection);
  validateRequirement(
    id,
    options.levelOfDetection >= 0 &&
      Number.isFinite(levelOfDetection) &&
      (options.levelOfDetection === 0 || levelOfDetection >= MINIMUM_NORMAL_FLOAT32),
    'levelOfDetection must be zero or positive normal float32'
  );
  validateRequirement(
    id,
    target.length >= GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
    `target must hold at least ${GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH} float32 words`
  );
  target.set([cellArea, originY, rowStepY, levelOfDetection]);
  return target;
}
