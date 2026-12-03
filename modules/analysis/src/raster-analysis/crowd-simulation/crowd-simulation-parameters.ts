// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS, type WKTCRSNode} from '@math.gl/geospatial/crs';
import type {GPUSpatialFrame} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../raster-band-utils';

export const CROWD_SIMULATION_ID = 'crowd-simulation';
/** Bounds the number of grid rebuilds and neighbor-ordering passes scheduled in one graph. */
export const GPU_CROWD_SIMULATION_MAXIMUM_STEPS = 16;
/** Bounds index and ordered-neighbor scratch and keeps occupancy and arrival counts exact. */
export const GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT = 65_535;
/** Bounds raster and grid-index storage. The axis limit also protects subcell precision. */
export const CROWD_MAXIMUM_CELL_COUNT = 1_048_576;
export const CROWD_MAXIMUM_AXIS_LENGTH = 4_096;
/** Bounds the number of fields examined per cell when publishing shared density validity. */
export const GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT = 16;
/** Caps each packed cost, validity or normalized field allocation at 16 MiB. */
export const GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT = 4_194_304;
/** Bounds the per-agent force gather to at most nine times this many rows. */
export const GPU_CROWD_SIMULATION_MAXIMUM_NEIGHBORS_PER_CELL = 32;
/** Caps movement for the swept grid wall check. */
export const CROWD_MAXIMUM_CELL_DISPLACEMENT = 0.5;
/** Command-node allowance for the public GPUGridIndex per rebuild. */
export const CROWD_INDEX_COMMAND_NODE_ALLOWANCE = 1024;
/** Keeps divisions, velocity conversion and density arithmetic within normal float32 ranges. */
export const CROWD_MINIMUM_SCALE = 2 ** -12;
export const CROWD_MAXIMUM_SCALE = 2 ** 20;
export const CROWD_MINIMUM_JAM_DENSITY = 2 ** -60;
export const CROWD_MAXIMUM_JAM_DENSITY = 2 ** 45;
/** Largest raster coordinate magnitude in cell widths at which float32 can resolve a cell. */
export const CROWD_MAXIMUM_ORIGIN_IN_CELLS = 2 ** 23 - 1;

export const CROWD_PARAMETER_SLOTS = {
  originX: 0,
  originY: 1,
  columnStep: 2,
  rowStep: 3,
  timeStep: 4,
  freeSpeed: 5,
  relaxationTime: 6,
  interactionRadius: 7,
  avoidanceStrength: 8,
  jamDensity: 9,
  arrivalTolerance: 10
} as const;

export type CrowdGridAffine = readonly [number, number, number, number];

/** Checks the destination-major navigation shape shared by both graph forms. @internal */
export function validateCrowdDestinationCount(
  id: string,
  destinationCount: number,
  cellCount: number
): void {
  validateCapacity(
    id,
    'navigation.count',
    destinationCount,
    1,
    GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT
  );
  validateMaximumCount(
    id,
    'navigation.count * grid cell count',
    destinationCount * cellCount,
    GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT
  );
}

/** Number of float32 values in one parameter record. */
export const GPU_CROWD_SIMULATION_PARAMETER_LENGTH = 11;

/** Numeric controls in native planar distance units and seconds. */
export type GPUCrowdSimulationParameterOptions = {
  /** Duration of a step in seconds. */
  timeStep: number;
  /** Free walking speed and hard velocity cap, in native distance units per second. */
  freeSpeed: number;
  /** Time constant for adapting velocity to steering, in seconds. Defaults to timeStep. */
  relaxationTime?: number;
  /** Repulsion radius, at most one cell width. Defaults to one cell width. Zero disables it. */
  interactionRadius?: number;
  /** Desired-speed correction at zero separation, per neighbor. Defaults to freeSpeed. */
  avoidanceStrength?: number;
  /** Density at which preferred walking speed is zero. Defaults to four agents per cell area. */
  jamDensity?: number;
  /** Goal arrival radius, at most one cell width. Defaults to a quarter cell. */
  arrivalTolerance?: number;
};

/** Packs controls and the signed affine axes from the same grid supplied to the contributor. */
export function getGPUCrowdSimulationParameterValues(
  options: GPUCrowdSimulationParameterOptions,
  grid: GPURasterMetadata
): Float32Array {
  const id = CROWD_SIMULATION_ID;
  const [originX, originY, columnStep, rowStep] = getCrowdGridAffine(id, grid);
  const cellSize = Math.abs(columnStep);
  const {
    timeStep,
    freeSpeed,
    relaxationTime = timeStep,
    interactionRadius = cellSize,
    avoidanceStrength = freeSpeed,
    jamDensity = 4 / (cellSize * cellSize),
    arrivalTolerance = cellSize / 4
  } = options;
  validateFiniteNumber(id, 'timeStep', timeStep, CROWD_MINIMUM_SCALE, CROWD_MAXIMUM_SCALE);
  validateFiniteNumber(id, 'freeSpeed', freeSpeed, 0, CROWD_MAXIMUM_SCALE);
  validateFiniteNumber(
    id,
    'relaxationTime',
    relaxationTime,
    CROWD_MINIMUM_SCALE,
    CROWD_MAXIMUM_SCALE
  );
  validateFiniteNumber(id, 'interactionRadius', interactionRadius, 0, cellSize);
  validateFiniteNumber(id, 'avoidanceStrength', avoidanceStrength, 0, CROWD_MAXIMUM_SCALE);
  validateFiniteNumber(
    id,
    'jamDensity',
    jamDensity,
    CROWD_MINIMUM_JAM_DENSITY,
    CROWD_MAXIMUM_JAM_DENSITY
  );
  validateFiniteNumber(id, 'arrivalTolerance', arrivalTolerance, 0, cellSize);
  const packedTravel = Math.fround(
    Math.fround(Math.fround(freeSpeed) / cellSize) * Math.fround(timeStep)
  );
  validateRequirement(
    id,
    packedTravel <= CROWD_MAXIMUM_CELL_DISPLACEMENT,
    `freeSpeed * timeStep / cellSize must be <= ${CROWD_MAXIMUM_CELL_DISPLACEMENT} in float32`
  );
  return Float32Array.of(
    originX,
    originY,
    columnStep,
    rowStep,
    timeStep,
    freeSpeed,
    relaxationTime,
    interactionRadius,
    avoidanceStrength,
    jamDensity,
    arrivalTolerance
  );
}

/** Validates the raster domain and returns its float32 edge origin and signed spacing. @internal */
export function getCrowdGridAffine(id: string, grid: GPURasterMetadata): CrowdGridAffine {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  validateRequirement(id, Array.isArray(grid.affine), 'grid.affine must contain six finite values');
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(id, 'grid.width', grid.width, 1, CROWD_MAXIMUM_AXIS_LENGTH);
  validateCapacity(id, 'grid.height', grid.height, 1, CROWD_MAXIMUM_AXIS_LENGTH);
  validateCapacity(id, 'grid cell count', cellCount, 1, CROWD_MAXIMUM_CELL_COUNT);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const [columnStep, columnSkew, originX, rowSkew, rowStep, originY] = grid.affine;
  validateRequirement(
    id,
    columnSkew === 0 && rowSkew === 0 && Math.abs(columnStep) === Math.abs(rowStep),
    'grid.affine must describe an axis-aligned square grid'
  );
  validateFiniteNumber(
    id,
    'grid.affine cell size',
    Math.abs(columnStep),
    CROWD_MINIMUM_SCALE,
    CROWD_MAXIMUM_SCALE
  );
  const packedColumnStep = Math.fround(columnStep);
  const packedRowStep = Math.fround(rowStep);
  const pixelShift = grid.pixelInterpretation === 'point' ? -0.5 : 0;
  const packedOriginX = Math.fround(originX + pixelShift * columnStep);
  const packedOriginY = Math.fround(originY + pixelShift * rowStep);
  const columnOriginInCells = Math.fround(packedOriginX / packedColumnStep);
  const rowOriginInCells = Math.fround(packedOriginY / packedRowStep);
  validateRequirement(
    id,
    Math.max(
      Math.abs(columnOriginInCells),
      Math.abs(Math.fround(columnOriginInCells + grid.width)),
      Math.abs(rowOriginInCells),
      Math.abs(Math.fround(rowOriginInCells + grid.height))
    ) <= CROWD_MAXIMUM_ORIGIN_IN_CELLS,
    `grid.affine corners must be within ${CROWD_MAXIMUM_ORIGIN_IN_CELLS} cell widths of the coordinate origin`
  );
  return [packedOriginX, packedOriginY, packedColumnStep, packedRowStep];
}

/** Checks explicit raster CRS descriptions and compares normalized raster and agent identifiers. */
export function validateCrowdGridCRS(
  id: string,
  grid: GPURasterMetadata,
  frame?: GPUSpatialFrame
): void {
  const frameIdentifier = frame?.crs === undefined ? undefined : normalizeCRSIdentifier(frame.crs);
  validateRequirement(
    id,
    !isAngularIdentifier(frameIdentifier),
    'spatialContext.frame.crs must identify planar linear coordinates'
  );
  const metadata = grid.coordinateReferenceSystem;
  if (!metadata) return;
  const {authority, wellKnownText, projectionJson} = metadata;
  const path = 'grid.coordinateReferenceSystem';
  let root: WKTCRSNode | undefined;
  if (wellKnownText !== undefined) {
    try {
      root = parseWKTCRS(wellKnownText).root;
    } catch {
      validateRequirement(id, false, `${path}.wellKnownText must contain valid CRS syntax`);
    }
  }
  const wktId = root?.values.find(
    value => value.type === 'node' && ['AUTHORITY', 'ID'].includes(value.keyword)
  );
  const [wktAuthority, wktCode] = wktId?.type === 'node' ? wktId.values : [];
  const jsonId = projectionJson?.['id'] as {authority?: unknown; code?: unknown} | undefined;
  const jsonSystem = projectionJson?.['coordinate_system'] as
    | {
        subtype?: unknown;
        axis?: readonly {unit?: unknown}[];
      }
    | undefined;
  const identifiers = [
    authority === undefined ? undefined : normalizeCRSIdentifier(authority),
    normalizeAuthorityCode(
      wktAuthority?.type === 'string' ? wktAuthority.value : undefined,
      wktCode?.type === 'string' || wktCode?.type === 'number' ? wktCode.value : undefined
    ),
    normalizeAuthorityCode(jsonId?.authority, jsonId?.code)
  ].filter(identifier => identifier !== undefined);
  validateRequirement(
    id,
    identifiers.every(identifier => !isAngularIdentifier(identifier)) &&
      (!root ||
        (['PROJCS', 'PROJCRS', 'PROJECTEDCRS', 'LOCAL_CS', 'ENGCRS', 'ENGINEERINGCRS'].includes(
          root.keyword
        ) &&
          !root.values.some(
            value =>
              value.type === 'node' &&
              (value.keyword === 'ANGLEUNIT' ||
                (value.keyword === 'AXIS' &&
                  value.values.some(
                    axisValue => axisValue.type === 'node' && axisValue.keyword === 'ANGLEUNIT'
                  )))
          ))) &&
      (!projectionJson ||
        ['ProjectedCRS', 'EngineeringCRS'].includes(String(projectionJson['type']))) &&
      jsonSystem?.subtype !== 'ellipsoidal' &&
      !(Array.isArray(jsonSystem?.axis) && jsonSystem.axis.some(axis => isAngularUnit(axis?.unit))),
    `${path} must describe planar linear coordinates`
  );
  const [gridIdentifier] = identifiers;
  validateRequirement(
    id,
    identifiers.every(identifier => identifier === gridIdentifier),
    `${path} authority identifiers must agree`
  );
  validateRequirement(
    id,
    gridIdentifier === undefined ||
      frameIdentifier === undefined ||
      gridIdentifier === frameIdentifier,
    `${path} authority must match spatialContext.frame.crs`
  );
}

function normalizeAuthorityCode(authority: unknown, code: unknown): string | undefined {
  return typeof authority === 'string' && (typeof code === 'string' || typeof code === 'number')
    ? normalizeCRSIdentifier(`${authority}:${code}`)
    : undefined;
}

function isAngularUnit(unit: unknown): boolean {
  return typeof unit === 'string'
    ? /^(degree|radian|grad|gon)s?$/i.test(unit)
    : unit !== null && typeof unit === 'object' && 'type' in unit && unit.type === 'AngularUnit';
}

function isAngularIdentifier(identifier: string | undefined): boolean {
  return (
    identifier !== undefined &&
    (getKnownGPUSpatialFrameUnit(identifier)?.degreesPerUnit !== undefined ||
      [
        'EPSG:4258',
        'EPSG:4267',
        'EPSG:4269',
        'EPSG:4979',
        'OGC:CRS83',
        'OGC:CRS27',
        'OGC:CRS84h'
      ].includes(identifier))
  );
}
