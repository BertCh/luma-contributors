// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {
  getGPUDatumKey,
  GPU_LINEAR_EDGE_MODELS,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getGPUPolygonRasterizationParameterValues} from '../../raster-analysis/polygon-rasterization/index';
import {getGPUTerrainDerivativesParameterValues} from '../terrain-analysis/gpu-terrain-derivatives';

export const ROOF_STATISTICS_ID = 'roof-statistics';
/** Limit the spacing of representable footprint positions relative to a pixel step. */
const MAXIMUM_POSITION_SPACING_IN_CELLS = 0.25;

function normalizeRoofCRSIdentifier(identifier: string): string {
  const normalized = normalizeCRSIdentifier(identifier);
  return normalized.toUpperCase() === 'OGC:CRS84' ? 'EPSG:4326' : normalized;
}

function getRoofGridCRSIdentifier(
  id: string,
  reference: GPURasterMetadata['coordinateReferenceSystem']
): string | undefined {
  const {authority, wellKnownText, projectionJson} = reference ?? {};
  let wktIdentifier: string | undefined;
  if (wellKnownText) {
    let root: ReturnType<typeof parseWKTCRS>['root'];
    try {
      root = parseWKTCRS(wellKnownText).root;
    } catch {
      throw new Error(
        `${id} surfaceGrid.coordinateReferenceSystem.wellKnownText must be valid WKT`
      );
    }
    // A root ID names the raster CRS. A child ID can instead name its datum or base CRS.
    const idNode = root.values.find(
      value => value.type === 'node' && ['ID', 'AUTHORITY'].includes(value.keyword.toUpperCase())
    );
    if (idNode?.type === 'node') {
      const [wktAuthority, wktCode] = idNode.values;
      if (
        wktAuthority?.type === 'string' &&
        (wktCode?.type === 'string' || wktCode?.type === 'number')
      ) {
        wktIdentifier = `${wktAuthority.value}:${wktCode.value}`;
      }
    }
  }
  const jsonId = projectionJson?.['id'];
  const jsonIdentifier =
    jsonId &&
    typeof jsonId === 'object' &&
    'authority' in jsonId &&
    typeof jsonId.authority === 'string' &&
    'code' in jsonId &&
    (typeof jsonId.code === 'number' || typeof jsonId.code === 'string')
      ? `${jsonId.authority}:${jsonId.code}`
      : undefined;
  const identifiers = [authority, wktIdentifier, jsonIdentifier]
    .filter((value): value is string => Boolean(value))
    .map(normalizeRoofCRSIdentifier);
  const [identifier] = identifiers;
  validateRequirement(
    id,
    identifiers.every(value => value === identifier),
    'surfaceGrid.coordinateReferenceSystem authority, WKT and PROJJSON identifiers must agree'
  );
  return identifier;
}

/** Resolves one ground-distance model and footprint coordinate context for the shared grid. */
export function resolveRoofSpatialSettings(
  id: string,
  grid: GPURasterMetadata,
  mode: GPURasterCellSizeMode | undefined,
  context: GPUSpatialContext | undefined
): {cellSizeMode: GPURasterCellSizeMode; spatialContext: GPUSpatialContext} {
  validateRasterCellSizeMode(id, mode);
  const identifier = getRoofGridCRSIdentifier(id, grid.coordinateReferenceSystem);
  const unit = identifier === undefined ? undefined : getKnownGPUSpatialFrameUnit(identifier);
  const gridMode =
    unit?.degreesPerUnit !== undefined
      ? 'geographic'
      : identifier === 'EPSG:3857'
        ? 'web-mercator'
        : unit?.metersPerUnit !== undefined
          ? 'uniform'
          : undefined;
  validateRequirement(
    id,
    mode === undefined || gridMode === undefined || mode === gridMode,
    `cellSizeMode must be ${gridMode} for surfaceGrid.coordinateReferenceSystem ${identifier}`
  );
  const cellSizeMode =
    gridMode ??
    mode ??
    (context?.coordinateSpace === 'longitude-latitude' ? 'geographic' : 'uniform');
  const coordinateSpace = cellSizeMode === 'geographic' ? 'longitude-latitude' : 'planar';
  const spatialContext = resolveGPUSpatialContext(
    id,
    context ?? {
      coordinateSpace,
      metric: coordinateSpace === 'longitude-latitude' ? 'none' : 'native',
      ...(identifier === 'EPSG:4326' ? {datum: 'EPSG:4326'} : {})
    },
    {
      coordinateSpaces: ['planar', 'longitude-latitude'],
      metrics: ['none', 'native'],
      edgeModels: GPU_LINEAR_EDGE_MODELS
    }
  );
  validateRequirement(
    id,
    spatialContext.coordinateSpace === coordinateSpace,
    `spatialContext.coordinateSpace must be ${coordinateSpace} for ${identifier ?? 'the selected cellSizeMode'}`
  );
  const datum = spatialContext.datum;
  validateRequirement(
    id,
    identifier !== 'EPSG:4326' ||
      datum === undefined ||
      getGPUDatumKey(normalizeRoofCRSIdentifier(datum)) === 'EPSG:4326',
    'spatialContext.datum must describe the WGS84 raster datum'
  );
  const frame = spatialContext.frame;
  if (identifier && coordinateSpace === 'planar' && frame) {
    validateRequirement(
      id,
      frame.kind === 'crs' &&
        (frame.crs === undefined || normalizeRoofCRSIdentifier(frame.crs) === identifier),
      `spatialContext.frame must describe surfaceGrid.coordinateReferenceSystem ${identifier}`
    );
    validateRequirement(
      id,
      !unit ||
        !frame.unit ||
        (frame.unit.metersPerUnit === unit.metersPerUnit &&
          frame.unit.degreesPerUnit === unit.degreesPerUnit),
      'spatialContext.frame.unit must match surfaceGrid.coordinateReferenceSystem'
    );
  }
  return {cellSizeMode, spatialContext};
}

/** Packs the two parameter views from the same raster affine. `zFactor` converts height to ground-distance units. */
export function getGPURoofStatisticsParameterValues(
  grid: GPURasterMetadata,
  zFactor = 1
): {rasterization: Float32Array; derivatives: Float32Array} {
  return packRoofStatisticsParameters(ROOF_STATISTICS_ID, grid, zFactor);
}

export function packRoofStatisticsParameters(
  id: string,
  grid: GPURasterMetadata,
  zFactor = 1
): {rasterization: Float32Array; derivatives: Float32Array} {
  validateRequirement(
    id,
    Number.isFinite(Math.fround(zFactor)) && Math.fround(zFactor) > 0,
    'zFactor must be positive and finite in float32'
  );
  const rasterization = getGPUPolygonRasterizationParameterValues(grid);
  const [columnStep, , originX, , rowStep, originY] = grid.affine;
  const cornerShift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  const left = originX + columnStep * cornerShift;
  const rowStart = originY + rowStep * cornerShift;
  const bottom = Math.min(rowStart, rowStart + rowStep * grid.height);
  // A subcell shift can still change ownership when a center lies close to a footprint edge.
  validateRequirement(
    id,
    rasterization[0] === left &&
      rasterization[1] === bottom &&
      rasterization[2] === columnStep &&
      rasterization[3] === rowStep,
    'surfaceGrid.affine polygon placement origin and steps must be exactly representable in float32; use a common local coordinate frame'
  );
  for (const [axis, origin, step, count] of [
    ['x', left, columnStep, grid.width],
    ['y', bottom, Math.abs(rowStep), grid.height]
  ] as const) {
    const farthest = Math.max(Math.abs(origin), Math.abs(origin + step * count));
    const [bits] = new Uint32Array(Float32Array.of(farthest).buffer);
    const spacing = 2 ** (Math.max(1, bits >>> 23) - 150);
    validateRequirement(
      id,
      Number.isFinite(farthest) && spacing <= step * MAXIMUM_POSITION_SPACING_IN_CELLS,
      `surfaceGrid.affine ${axis} float32 position spacing must be at most one quarter cell; use a common local coordinate frame`
    );
  }
  return {
    rasterization,
    derivatives: getGPUTerrainDerivativesParameterValues({zFactor}, grid)
  };
}
