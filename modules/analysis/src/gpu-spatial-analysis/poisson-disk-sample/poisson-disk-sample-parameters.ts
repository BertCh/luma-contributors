// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  linearUnits,
  normalizeCRSIdentifier,
  parseWKTCRS,
  type WKTCRSNode
} from '@math.gl/geospatial/crs';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateExtent,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Rectangle edges in native planar coordinates, supplied as [minX, minY, maxX, maxY]. */
export type GPUPoissonDiskSampleRectangle = {
  kind: 'rectangle';
  bounds: readonly [number, number, number, number];
};

/** The union of enabled pixels of a planar, axis-aligned buffer raster. */
export type GPUPoissonDiskSampleRaster = {
  kind: 'raster';
  grid: GPURasterMetadata;
  /** Nonzero values enable pixels, except no-data values and pixels with zero validity. */
  mask: GPURasterBufferBand<'uint32'>;
};

/** Domain from which the sampler draws continuous points. */
export type GPUPoissonDiskSampleDomain = GPUPoissonDiskSampleRectangle | GPUPoissonDiskSampleRaster;

/** Limits worst-case scratch to 20 MiB for the four grid-sized planes, including positions. */
export const POISSON_MAXIMUM_CELL_COUNT = 2 ** 20;
/** Four fallback probes per round visit all 64 centres in sixteen rounds. */
export const POISSON_MAXIMUM_ROUNDS = 16;
/** Caps Philox draws and the neighbourhood work of each lane in one phase. */
export const POISSON_MAXIMUM_ATTEMPTS_PER_ROUND = 32;
export const POISSON_DEFAULT_ATTEMPTS_PER_ROUND = 8;
export const POISSON_PHASE_STRIDE = 5;
/** At most five column colours by five row colours. */
export const POISSON_MAXIMUM_PHASE_COUNT = 25;
export const POISSON_PROBE_AXIS_COUNT = 8;
export const POISSON_FALLBACK_PROBES_PER_ROUND = 4;
/** Covers the probe half-diagonal and the float32 distance and cell-edge rounding guards. */
export const POISSON_COVERAGE_FACTOR = 1 + 1 / 16 + 1 / 128;
export const POISSON_SEED_PARAMETER_LENGTH = 1;
/** Float32 [originX, originY, columnStep, rowStep, terminalX, terminalY]. */
export const POISSON_RASTER_PARAMETER_LENGTH = 6;
/**
 * At the 4096-radius endpoint bound, each parent-span rounding contributes at most 8192r × 2⁻²⁴.
 * The rounded origin and sum each contribute at most 4096r × 2⁻²⁴. Reserve one more endpoint
 * rounding when adding the inset. The total stays below r / 512 even with unfused multiply-add.
 */
export const POISSON_RASTER_INSET_FACTOR = 1 / 512;
/** Limits float32 coordinate rounding relative to radius, including at mask and cell edges. */
export const MAXIMUM_COORDINATE_RADIUS_RATIO = 4096;
/** Keeps a single narrow rectangle cell wide enough to represent interior samples. */
const MINIMUM_RECTANGLE_EXTENT_RATIO = 1 / 256;
/** Supports a bounded ±4 neighbourhood for pixels that are smaller than a sampling cell. */
export const MINIMUM_RASTER_PIXEL_RADIUS_RATIO = 1 / 3;
/** Reserve enough room for rounding so a sampling cell's world-coordinate diameter stays below r. */
export const CELL_SIZE_FACTOR = (1 - 1 / 64) / Math.SQRT2;
/** Keeps distance normalization and its reciprocal safely inside the normal float32 range. */
const MINIMUM_RADIUS = 2 ** -50;
const MAXIMUM_RADIUS = 2 ** 50;

type PoissonAxis = {
  origin: number;
  terminal: number;
  parentStep: number;
  subdivisions: number;
  cellCount: number;
};

export type PoissonSampleLayout = {
  column: PoissonAxis;
  row: PoissonAxis;
  cellCount: number;
  radius: number;
  mask?: GPUPoissonDiskSampleRaster['mask'];
};

/** Packs the seed for a one-row uint32 GPUParameterBuffer. */
export function getGPUPoissonDiskSampleParameterValues(seed: number): Uint32Array {
  validateCapacity('poisson-disk-sample', 'seed', seed, 0, 0xffffffff);
  return Uint32Array.of(seed);
}

function getAxis(
  id: string,
  name: string,
  origin: number,
  terminal: number,
  parentStep: number,
  parentCount: number,
  radius: number
): PoissonAxis {
  const maximumCoordinate = radius * MAXIMUM_COORDINATE_RADIUS_RATIO;
  validateFiniteNumber(id, name + ' origin', origin, -maximumCoordinate, maximumCoordinate);
  validateFiniteNumber(id, name + ' terminal', terminal, -maximumCoordinate, maximumCoordinate);
  const subdivisions = Math.ceil(Math.abs(parentStep) / (radius * CELL_SIZE_FACTOR));
  const cellCount = parentCount * subdivisions;
  validateCapacity(id, name + ' sampling cells', cellCount, 1, POISSON_MAXIMUM_CELL_COUNT);
  return {origin, terminal, parentStep, subdivisions, cellCount};
}

function getRectangleAxis(
  id: string,
  name: string,
  origin: number,
  terminal: number,
  radius: number
): PoissonAxis {
  const extent = terminal - origin;
  validateRequirement(
    id,
    extent >= radius * MINIMUM_RECTANGLE_EXTENT_RATIO,
    `${name} extent must be at least radius / ${1 / MINIMUM_RECTANGLE_EXTENT_RATIO}`
  );
  return getAxis(id, name, origin, terminal, extent, 1, radius);
}

function getRasterAxis(
  id: string,
  name: string,
  origin: number,
  step: number,
  parentCount: number,
  radius: number
): PoissonAxis {
  validateRequirement(
    id,
    Number.isFinite(step) && Math.abs(step) >= radius * MINIMUM_RASTER_PIXEL_RADIUS_RATIO,
    `${name} absolute pixel size must be finite and at least radius / 3`
  );
  return getAxis(id, name, origin, origin + parentCount * step, step, parentCount, radius);
}

type RasterAxisUnit = number | 'angular' | undefined;

function getPositiveUnitScale(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined;
}

function getProjectionJsonAxisUnit(axis: unknown): RasterAxisUnit {
  const unit = axis && typeof axis === 'object' && 'unit' in axis ? axis.unit : undefined;
  if (unit && typeof unit === 'object' && 'type' in unit) {
    if (unit.type === 'AngularUnit') return 'angular';
    return unit.type === 'LinearUnit' && 'conversion_factor' in unit
      ? getPositiveUnitScale(unit.conversion_factor)
      : undefined;
  }
  if (typeof unit !== 'string') return undefined;
  const name = unit.toLowerCase();
  if (['metre', 'meter'].includes(name)) return 1;
  if (['degree', 'radian', 'grad'].includes(name)) return 'angular';
  if (name === 'foot') return linearUnits['ft'].metersPerUnit;
  return Object.values(linearUnits).find(candidate => candidate.name === name)?.metersPerUnit;
}

function getProjectionJsonAxisUnits(
  projectionJson: Readonly<Record<string, unknown>> | undefined
): RasterAxisUnit[] {
  const system = projectionJson?.['coordinate_system'];
  if (!system || typeof system !== 'object' || !('axis' in system)) return [];
  const axes = Array.isArray(system.axis) ? system.axis : [];
  return [getProjectionJsonAxisUnit(axes[0]), getProjectionJsonAxisUnit(axes[1])];
}

function getWktAxisUnits(text: string): RasterAxisUnit[] {
  let root: WKTCRSNode;
  try {
    ({root} = parseWKTCRS(text));
  } catch {
    return [undefined];
  }
  const children = root.values.filter(value => value.type === 'node');
  const isUnit = (node: WKTCRSNode) => ['LENGTHUNIT', 'UNIT', 'ANGLEUNIT'].includes(node.keyword);
  const sharedUnit = children.find(isUnit);
  const axes = children.filter(node => node.keyword === 'AXIS');
  if (axes.length === 0 && !sharedUnit) return [];
  return [axes[0], axes[1]].map(axis => {
    const unit = axis?.values.find(value => value.type === 'node' && isUnit(value)) ?? sharedUnit;
    if (unit?.type !== 'node') return undefined;
    if (unit.keyword === 'ANGLEUNIT') return 'angular';
    const scale = unit.values[1];
    return scale?.type === 'number' ? getPositiveUnitScale(scale.value) : undefined;
  });
}

/** Sort PROJJSON object keys while preserving the order of arrays such as coordinate axes. */
function stringifyRasterCRS(value: unknown): string {
  return JSON.stringify(value, (_key, entry: unknown) =>
    entry && typeof entry === 'object' && !Array.isArray(entry)
      ? Object.fromEntries(
          Object.keys(entry)
            .sort()
            .map(key => [key, (entry as Record<string, unknown>)[key]])
        )
      : entry
  );
}

function validatePoissonRasterCRS(
  id: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem'],
  context?: GPUSpatialContext
): string | undefined {
  const name = 'domain.grid.coordinateReferenceSystem';
  const contextCRS = context?.frame?.crs;
  const frameAuthority = contextCRS === undefined ? undefined : normalizeCRSIdentifier(contextCRS);
  const frameScale =
    context?.frame?.unit?.metersPerUnit ??
    (frameAuthority ? getKnownGPUSpatialFrameUnit(frameAuthority)?.metersPerUnit : undefined);
  const meterScale = context?.units === 'meters' ? 1 : undefined;
  if (!metadata) {
    validateRequirement(
      id,
      meterScale === undefined || frameScale === meterScale,
      `${name} or spatialContext.frame must establish the raster's metre scale`
    );
    return undefined;
  }
  const {authority, wellKnownText, projectionJson} = captureConstructionFields(metadata, [
    'authority',
    'wellKnownText',
    'projectionJson'
  ]);
  const jsonIdentifier = projectionJson?.['id'];
  const jsonAuthority =
    jsonIdentifier &&
    typeof jsonIdentifier === 'object' &&
    'authority' in jsonIdentifier &&
    typeof jsonIdentifier.authority === 'string' &&
    'code' in jsonIdentifier &&
    (typeof jsonIdentifier.code === 'string' || typeof jsonIdentifier.code === 'number')
      ? normalizeCRSIdentifier(`${jsonIdentifier.authority}:${jsonIdentifier.code}`)
      : undefined;
  const declared = authority === undefined ? undefined : normalizeCRSIdentifier(authority);
  validateRequirement(
    id,
    !declared || !jsonAuthority || declared === jsonAuthority,
    `${name} authority identifiers must agree`
  );
  const authorityName = declared ?? jsonAuthority;
  const authorityUnit = authorityName && getKnownGPUSpatialFrameUnit(authorityName);
  const jsonType = projectionJson?.['type'];
  const geographicText = /^\s*(?:GEOGCS|GEOGCRS|GEODCRS|GEODETICCRS|GEOGRAPHICCRS)\s*[[(]/i;
  const projectedText =
    /^\s*(?:PROJCS|PROJCRS|PROJECTEDCRS|LOCAL_CS|ENGCRS|ENGINEERINGCRS)\s*[[(]/i;
  const axisUnits = [
    ...getProjectionJsonAxisUnits(projectionJson),
    ...(wellKnownText && projectedText.test(wellKnownText) ? getWktAxisUnits(wellKnownText) : [])
  ];
  validateRequirement(
    id,
    !(authorityUnit && authorityUnit.degreesPerUnit) &&
      !(wellKnownText && geographicText.test(wellKnownText)) &&
      jsonType !== 'GeographicCRS' &&
      jsonType !== 'GeodeticCRS' &&
      !axisUnits.includes('angular'),
    `${name} must use planar linear coordinates; project geographic rasters first`
  );
  validateRequirement(
    id,
    !authorityName || !context?.frame || context.frame.kind === 'crs',
    `${name}.authority must agree with the kind of spatialContext.frame`
  );
  validateRequirement(
    id,
    !authorityName || !frameAuthority || authorityName === frameAuthority,
    `${name}.authority must match spatialContext.frame.crs`
  );
  validateRequirement(
    id,
    Boolean(
      authorityUnit ||
        (wellKnownText && projectedText.test(wellKnownText)) ||
        jsonType === 'ProjectedCRS' ||
        jsonType === 'EngineeringCRS'
    ),
    `${name} must identify a supported projected or engineering CRS`
  );
  const authorityScale = authorityUnit ? authorityUnit.metersPerUnit : undefined;
  const expectedScale = meterScale ?? frameScale ?? authorityScale;
  if (expectedScale !== undefined) {
    validateRequirement(
      id,
      (authorityScale !== undefined || axisUnits.length > 0) && !axisUnits.includes(undefined),
      `${name} must establish a linear unit scale for both horizontal axes`
    );
    validateRequirement(
      id,
      (authorityScale === undefined || authorityScale === expectedScale) &&
        (frameScale === undefined || frameScale === expectedScale) &&
        axisUnits.every(unit => unit === expectedScale),
      `${name} linear units must match spatialContext units`
    );
  }
  return stringifyRasterCRS([authorityName, wellKnownText, projectionJson]);
}

function getPoissonRasterGeometry(
  id: string,
  grid: GPURasterMetadata,
  radius: number,
  spatialContext?: GPUSpatialContext
) {
  const snapshot = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  const affine = Array.isArray(snapshot.affine) ? [...snapshot.affine] : [];
  validateRequirement(
    id,
    affine.length === 6 && affine.every(Number.isFinite) && affine[1] === 0 && affine[3] === 0,
    'domain.grid.affine must be a finite, axis-aligned six-element transform'
  );
  const [columnStep, , originX, , rowStep, originY] = affine;
  validateRequirement(
    id,
    snapshot.pixelInterpretation === 'area',
    'domain.grid.pixelInterpretation must be area'
  );
  const {width, height} = snapshot;
  validateCapacity(id, 'domain.grid.width', width, 1, POISSON_MAXIMUM_CELL_COUNT);
  validateCapacity(id, 'domain.grid.height', height, 1, POISSON_MAXIMUM_CELL_COUNT);
  const crsKey = validatePoissonRasterCRS(id, snapshot.coordinateReferenceSystem, spatialContext);
  const column = getRasterAxis(id, 'domain.grid.affine x', originX, columnStep, width, radius);
  const row = getRasterAxis(id, 'domain.grid.affine y', originY, rowStep, height, radius);
  return {column, row, width, height, crsKey};
}

/**
 * Packs shape-preserving raster georeference for a float32 GPUParameterBuffer.
 * Pass the construction grid as template when a replay changes its affine.
 * The caller keeps the same declared linear coordinate frame.
 */
export function getGPUPoissonDiskSampleRasterParameterValues(
  grid: GPURasterMetadata,
  radius: number,
  template: GPURasterMetadata = grid
): Float32Array {
  const id = 'poisson-disk-sample';
  validateFiniteNumber(id, 'radius', radius, MINIMUM_RADIUS, MAXIMUM_RADIUS);
  const encodedRadius = Math.fround(radius);
  const {column, row, width, height, crsKey} = getPoissonRasterGeometry(id, grid, encodedRadius);
  validateCapacity(
    id,
    'domain sampling cells',
    column.cellCount * row.cellCount,
    1,
    POISSON_MAXIMUM_CELL_COUNT
  );
  if (template !== grid) {
    const reference = getPoissonRasterGeometry(id, template, encodedRadius);
    validateRequirement(
      id,
      width === reference.width &&
        height === reference.height &&
        column.subdivisions === reference.column.subdivisions &&
        row.subdivisions === reference.row.subdivisions,
      'rasterParameters grid must preserve raster dimensions and sampling subdivisions'
    );
    validateRequirement(
      id,
      crsKey === reference.crsKey,
      'rasterParameters grid must preserve the declared CRS'
    );
  }
  return Float32Array.of(
    column.origin,
    row.origin,
    column.parentStep,
    row.parentStep,
    column.terminal,
    row.terminal
  );
}

/** Captures derived geometry from the caller's domain without retaining its mutable maps. */
export function getPoissonSampleLayout(
  id: string,
  domain: GPUPoissonDiskSampleDomain,
  inputRadius: number,
  spatialContext?: GPUSpatialContext
): PoissonSampleLayout {
  validateFiniteNumber(id, 'radius', inputRadius, MINIMUM_RADIUS, MAXIMUM_RADIUS);
  const radius = Math.fround(inputRadius);
  const kind = domain?.kind;
  validateRequirement(
    id,
    kind === 'rectangle' || kind === 'raster',
    'domain.kind must be rectangle or raster'
  );

  let column: PoissonAxis;
  let row: PoissonAxis;
  let mask: PoissonSampleLayout['mask'];
  if (kind === 'rectangle') {
    const rectangle = captureConstructionFields(domain, ['bounds']);
    validateRequirement(
      id,
      Array.isArray(rectangle.bounds),
      'domain.bounds must have four planar edges'
    );
    const bounds = rectangle.bounds.map(value =>
      typeof value === 'number' ? Math.fround(value) : NaN
    );
    validateExtent(id, bounds, 'domain.bounds in float32');
    column = getRectangleAxis(id, 'domain.bounds x', bounds[0], bounds[2], radius);
    row = getRectangleAxis(id, 'domain.bounds y', bounds[1], bounds[3], radius);
  } else {
    const raster = captureConstructionFields(domain, ['grid', 'mask']);
    validateRequirement(
      id,
      raster.grid && typeof raster.grid === 'object',
      'domain.grid must be raster metadata'
    );
    validateRequirement(
      id,
      raster.mask && typeof raster.mask === 'object',
      'domain.mask must be a uint32 buffer raster band'
    );
    const rasterGeometry = getPoissonRasterGeometry(id, raster.grid, radius, spatialContext);
    ({column, row} = rasterGeometry);
    const {width, height} = rasterGeometry;
    const band = captureConstructionFields(raster.mask, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const storage =
      band.storage && typeof band.storage === 'object'
        ? captureConstructionFields(band.storage, ['kind', 'values'])
        : undefined;
    validateRequirement(
      id,
      band.format === 'uint32' && storage?.kind === 'buffer',
      'domain.mask must be a uint32 buffer raster band'
    );
    validateRequirement(
      id,
      (band.scale ?? 1) === 1 && (band.offset ?? 0) === 0,
      'domain.mask calibration must have scale 1 and offset 0'
    );
    if (band.noDataValue !== undefined)
      validateCapacity(id, 'domain.mask.noDataValue', band.noDataValue, 0, 0xffffffff);
    const identity = {id, contributor: 'GPUPoissonDiskSample'};
    validateSinglePackedView(storage.values, ['uint32'], identity, 'domain.mask.storage.values');
    validateViewLength(id, 'domain.mask.storage.values', storage.values, width * height);
    if (band.validity !== undefined) {
      validateSinglePackedView(band.validity, ['uint32'], identity, 'domain.mask.validity');
      validateViewLength(id, 'domain.mask.validity', band.validity, width * height);
    }
    mask = Object.freeze({...band, storage});
  }

  const cellCount = column.cellCount * row.cellCount;
  validateCapacity(id, 'domain sampling cells', cellCount, 1, POISSON_MAXIMUM_CELL_COUNT);
  return {column, row, cellCount, radius, mask};
}
