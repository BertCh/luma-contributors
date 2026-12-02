// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_FIELD_AXIS,
  GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_STEP_COUNT
} from '../lagrangian-diagnostics/gpu-lagrangian-flow-map';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';

export const LAGRANGIAN_VORTEX_ID = 'lagrangian-vortex-boundaries';

/** Each snapshot contributes graph nodes. Bound the snapshot stack as well as its byte size. */
export const GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT = 256;
/** Velocity and vorticity together occupy four float32 words per cell per slice. */
export const GPU_LAGRANGIAN_VORTEX_MAXIMUM_STACKED_CELL_COUNT = getCoreBindingElementLimit(16);
/** One invocation traces one seed, using the same per-seed work ceiling as the flow map. */
export const GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS = GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_STEP_COUNT;
// Four inverse coefficients and four header words, then first, interior and last span records.
export const VORTEX_THRESHOLD_SLOT = 7;
export const VORTEX_SPAN_BASE = 8;
export const VORTEX_SPAN_WORDS = 5;
/** Length of the packed parameter view. */
export const GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH = VORTEX_SPAN_BASE + 3 * VORTEX_SPAN_WORDS;

const TEMPORAL_SUPPORT = {
  encodings: ['float32-relative'],
  axisKinds: ['regular']
} as const satisfies GPUTemporalContextSupport;

/** Per-frame integration window, step size and optional centre threshold. */
export type GPULagrangianVortexBoundariesSettings = {
  /** Start offset in temporal ticks from the first snapshot, which is at the context epoch. */
  startTime: number;
  /** Forward integration duration in temporal ticks. Zero evaluates IVD only and writes zero LAVD. */
  duration: number;
  /** Positive nominal integration step in temporal ticks. Steps are equal within each snapshot span. */
  timeStep: number;
  /** Centres must be strictly above this nonnegative threshold. Defaults to zero. */
  minimumLagrangianDeviation?: number;
};

export function validateLagrangianVortexShape(
  id: string,
  grid: GPURasterMetadata,
  sliceCount: number
) {
  validateCapacity(id, 'slices.length', sliceCount, 2, GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT);
  validateRequirement(id, grid && typeof grid === 'object', 'grid must be raster metadata');
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  validateRequirement(
    id,
    Array.isArray(captured.affine) &&
      captured.affine.length === 6 &&
      captured.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  validateCapacity(id, 'grid.width', captured.width, 2, GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_FIELD_AXIS);
  validateCapacity(
    id,
    'grid.height',
    captured.height,
    2,
    GPU_LAGRANGIAN_FLOW_MAP_MAXIMUM_FIELD_AXIS
  );
  const cellCount = captured.width * captured.height;
  validateCapacity(
    id,
    'grid cell count times slices.length',
    cellCount * sliceCount,
    1,
    GPU_LAGRANGIAN_VORTEX_MAXIMUM_STACKED_CELL_COUNT
  );
  // The seed and integration positions are local grid coordinates. Translation cancels from
  // both the velocity transform and the curl; don't narrow the absolute raster origin.
  const gridSnapshot = snapshotRasterGrid(captured);
  validateVortexGridCRS(id, gridSnapshot.coordinateReferenceSystem);
  validateRequirement(
    id,
    gridSnapshot.pixelInterpretation === 'area' || gridSnapshot.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  // Only the inverse is read by the GPU. Invert the declared axes before rounding them.
  const [columnX, rowX, , columnY, rowY] = gridSnapshot.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must be invertible (finite nonzero determinant)'
  );
  const inverse = Float32Array.of(
    rowY / determinant,
    -rowX / determinant,
    -columnY / determinant,
    columnX / determinant
  );
  validateRequirement(
    id,
    inverse.every(Number.isFinite),
    'grid.affine inverse must have four finite float32 coefficients'
  );
  const inverseDeterminant = inverse[0] * inverse[3] - inverse[1] * inverse[2];
  validateRequirement(
    id,
    Math.sign(inverseDeterminant) === Math.sign(determinant),
    'grid.affine inverse must remain nonsingular and keep its orientation after float32 packing'
  );
  return {cellCount, grid: gridSnapshot, inverse};
}

/** Known geographic identifiers without needing a CRS provider at construction. */
export function isKnownVortexAngularCRS(identifier: string): boolean {
  const normalized = normalizeCRSIdentifier(identifier);
  return (
    getKnownGPUSpatialFrameUnit(normalized)?.degreesPerUnit !== undefined ||
    ['EPSG:4258', 'EPSG:4269', 'EPSG:4979'].includes(normalized)
  );
}

function validateVortexGridCRS(
  id: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem']
) {
  if (!metadata) return;
  const path = 'grid.coordinateReferenceSystem';
  const {authority, wellKnownText, projectionJson} = metadata;
  const jsonIdentifier = projectionJson?.['id'] as
    | {authority?: unknown; code?: unknown}
    | undefined;
  const jsonAuthority =
    typeof jsonIdentifier?.authority === 'string' &&
    (typeof jsonIdentifier.code === 'string' || typeof jsonIdentifier.code === 'number')
      ? `${jsonIdentifier.authority}:${jsonIdentifier.code}`
      : undefined;
  const angularAuthority = [authority, jsonAuthority].some(
    identifier => identifier !== undefined && isKnownVortexAngularCRS(identifier)
  );
  const system = projectionJson?.['coordinate_system'] as
    | {subtype?: unknown; axis?: unknown}
    | undefined;
  const angularAxis =
    Array.isArray(system?.axis) &&
    system.axis.some(axis => {
      const unit: unknown = axis?.unit;
      return typeof unit === 'string'
        ? /^(degree|radian|grad|gon)s?$/i.test(unit)
        : unit !== null &&
            typeof unit === 'object' &&
            'type' in unit &&
            unit.type === 'AngularUnit';
    });
  let angularWkt = false;
  if (wellKnownText !== undefined) {
    try {
      const root = parseWKTCRS(wellKnownText).root;
      angularWkt =
        ['GEOGCS', 'GEOGCRS', 'GEOGRAPHICCRS'].includes(root.keyword) ||
        root.values.some(
          value =>
            value.type === 'node' &&
            (value.keyword === 'ANGLEUNIT' ||
              (value.keyword === 'CS' &&
                value.values[0]?.type === 'enumeration' &&
                value.values[0].value.toLowerCase() === 'ellipsoidal'))
        );
    } catch {
      validateRequirement(id, false, `${path}.wellKnownText must contain valid CRS syntax`);
    }
  }
  validateRequirement(
    id,
    !angularAuthority &&
      !angularWkt &&
      !angularAxis &&
      projectionJson?.['type'] !== 'GeographicCRS' &&
      system?.subtype !== 'ellipsoidal',
    `${path} must identify planar linear coordinates; project geographic rasters first`
  );
}

export function getLagrangianVortexSliceSpacing(
  id: string,
  temporalContext: GPUTemporalContext
): number {
  validateRequirement(
    id,
    temporalContext && typeof temporalContext === 'object',
    'temporalContext must declare a float32-relative regular time axis'
  );
  const resolved = resolveGPUTemporalContext(
    `${id} temporalContext`,
    temporalContext,
    TEMPORAL_SUPPORT
  );
  const spacing = resolved.axis.kind === 'regular' ? resolved.axis.step : undefined;
  validateRequirement(
    id,
    typeof spacing === 'number' && Number.isFinite(spacing) && spacing > 0,
    'temporalContext.axis.step must be a positive finite number of ticks'
  );
  return spacing;
}

/**
 * Packs the inverse axes, snapshot span schedule and centre threshold. The nominal step and span
 * lengths determine the interval counts before narrowing to float32. Use the contributor's grid
 * dimensions, pixel interpretation, time axis and slice count.
 * Repack to change the affine, integration window, step or centre threshold for a later submission.
 */
export function getGPULagrangianVortexBoundariesParameterValues(
  settings: GPULagrangianVortexBoundariesSettings,
  grid: GPURasterMetadata,
  temporalContext: GPUTemporalContext,
  sliceCount: number
): Float32Array {
  const id = LAGRANGIAN_VORTEX_ID;
  const {inverse} = validateLagrangianVortexShape(id, grid, sliceCount);
  const spacing = getLagrangianVortexSliceSpacing(id, temporalContext);
  const {startTime, duration, timeStep, minimumLagrangianDeviation = 0} = settings;
  validateRequirement(
    id,
    Number.isFinite(startTime) && startTime >= 0,
    'startTime must be finite and nonnegative'
  );
  validateFiniteNumber(id, 'duration', duration, 0);
  validateFiniteNumber(id, 'timeStep', timeStep, 0);
  validateRequirement(id, Math.fround(timeStep) > 0, 'timeStep must be positive in float32');
  validateFiniteNumber(id, 'minimumLagrangianDeviation', minimumLagrangianDeviation, 0);
  const start = snapNearInteger(startTime / spacing);
  // Keep the duration relative until after adding it to the starting snapshot coordinate.
  const end = duration === 0 ? start : snapNearInteger(startTime / spacing + duration / spacing);
  validateRequirement(
    id,
    duration >= 0 && start <= sliceCount - 1 && end <= sliceCount - 1,
    `startTime + duration must lie in the sampled time range [0, ${sliceCount - 1} × temporalContext.axis.step]`
  );
  const parameters = new Float32Array(GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH);
  const firstSnapshot = Math.floor(start);
  const lastSpan = duration === 0 ? firstSnapshot : Math.max(firstSnapshot, Math.ceil(end) - 1);
  const startFraction = start - firstSnapshot;
  const endFraction = end - lastSpan;
  parameters.set(inverse);
  parameters.set([firstSnapshot, lastSpan, 0, minimumLagrangianDeviation], 4);
  if (duration === 0) {
    parameters[VORTEX_SPAN_BASE] = startFraction;
    return parameters;
  }

  validateRequirement(
    id,
    Math.fround(duration) > 0 &&
      end > start &&
      (firstSnapshot === lastSpan
        ? Math.fround(endFraction) > Math.fround(startFraction)
        : Math.fround(startFraction) < 1 && Math.fround(endFraction) > 0),
    'positive duration must remain positive in float32 ticks and span distinct float32 snapshot coordinates'
  );

  const first = packSpan(
    startFraction,
    firstSnapshot === lastSpan ? endFraction : 1,
    firstSnapshot === lastSpan ? duration : (1 - startFraction) * spacing,
    timeStep
  );
  parameters.set(first, VORTEX_SPAN_BASE);
  let requiredIntervals = first[4];
  if (lastSpan > firstSnapshot) {
    const last = packSpan(0, endFraction, endFraction * spacing, timeStep);
    parameters.set(last, VORTEX_SPAN_BASE + 2 * VORTEX_SPAN_WORDS);
    requiredIntervals += last[4];
    const interiorCount = lastSpan - firstSnapshot - 1;
    if (interiorCount > 0) {
      const interior = packSpan(0, 1, spacing, timeStep);
      parameters.set(interior, VORTEX_SPAN_BASE + VORTEX_SPAN_WORDS);
      requiredIntervals += interiorCount * interior[4];
    }
  }
  parameters[6] = Math.min(requiredIntervals, GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS + 1);
  return parameters;
}

// Round only binary64 arithmetic noise near integer snapshot coordinates and step counts.
function snapNearInteger(value: number): number {
  const nearest = Math.round(value);
  return Number.isFinite(value) &&
    nearest > 0 &&
    Math.abs(value - nearest) <= 4 * Number.EPSILON * Math.abs(value)
    ? nearest
    : value;
}

function packSpan(lower: number, upper: number, duration: number, nominalStep: number) {
  const intervalCount = Math.max(1, Math.ceil(snapNearInteger(duration / nominalStep)));
  return [
    lower,
    upper,
    (upper - lower) / intervalCount,
    duration / intervalCount,
    Math.min(intervalCount, GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS + 1)
  ] as const;
}
