// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGridAxisAligned} from '../raster-band-utils';
import type {GPURasterFractionalZonalDistributionOutput} from '../gpu-raster-fractional-zonal-distribution';

/** Optional zone-major uint32 diagnostics. Each requested column contains only 0 or 1. */
export type RasterFractionalZonalDistributionZoneStatus<Destination = GraphDataView<'uint32'>> = {
  /** Coverage evidence is incomplete, or the effective ground-area frame is unsupported. */
  incompleteCoverage?: Destination;
  /** Invalid tuple, duplicate source cell, or out-of-range zone ID. */
  invalidInput?: Destination;
  /** No finite observation with positive combined weight. */
  noValidSupport?: Destination;
  /** The reliability-weighted sample variance has insufficient support. */
  insufficientSampleSupport?: Destination;
  /** A nonfinite result, or a variance residual lost at the GPU precision limit. */
  nonFiniteResult?: Destination;
};

/** Legacy masks, shared by packed status and the optional zone columns. @internal */
export const FRACTIONAL_DISTRIBUTION_ZONE_STATUS_MASKS = {
  incompleteCoverage: 1,
  invalidInput: 2,
  noValidSupport: 4,
  insufficientSampleSupport: 8,
  nonFiniteResult: 16
} as const satisfies Record<keyof RasterFractionalZonalDistributionZoneStatus, number>;

const ZONE_STATUS_FIELDS = [
  'incompleteCoverage',
  'invalidInput',
  'noValidSupport',
  'insufficientSampleSupport',
  'nonFiniteResult'
] as const satisfies readonly (keyof RasterFractionalZonalDistributionZoneStatus)[];

/** Entries for requested destinations in stable publication order. @internal */
export function getRasterFractionalDistributionZoneStatusEntries<Destination>(
  zoneStatus?: RasterFractionalZonalDistributionZoneStatus<Destination>
) {
  return ZONE_STATUS_FIELDS.flatMap(field => {
    const destination = zoneStatus?.[field];
    return destination === undefined ? [] : [[field, destination] as const];
  });
}

type PackedOutputField = Exclude<keyof GPURasterFractionalZonalDistributionOutput, 'zoneStatus'>;

/** Capture all destinations, including inherited getters. @internal */
export function snapshotRasterFractionalDistributionOutput<
  PackedOutput extends Record<PackedOutputField, unknown>,
  Destination
>(
  id: string,
  output: PackedOutput & {zoneStatus?: RasterFractionalZonalDistributionZoneStatus<Destination>}
) {
  const zoneStatus = output.zoneStatus;
  if (zoneStatus !== undefined) {
    validateRequirement(
      id,
      zoneStatus !== null && typeof zoneStatus === 'object',
      'output.zoneStatus must be a map of named diagnostic destinations'
    );
    validateStatusFields(
      id,
      zoneStatus,
      ZONE_STATUS_FIELDS,
      field => `output.zoneStatus.${String(field)} must be one of ${ZONE_STATUS_FIELDS.join(', ')}`
    );
  }
  const packedOutput = {
    mean: output.mean,
    populationVariance: output.populationVariance,
    sampleVariance: output.sampleVariance,
    effectiveSampleSizes: output.effectiveSampleSizes,
    weightSum: output.weightSum,
    squaredWeightSum: output.squaredWeightSum,
    coveredArea: output.coveredArea,
    validArea: output.validArea,
    quantiles: output.quantiles,
    quantileValidity: output.quantileValidity,
    validity: output.validity,
    status: output.status
  } as Pick<PackedOutput, PackedOutputField>;
  return Object.freeze({
    ...packedOutput,
    ...(zoneStatus !== undefined
      ? {zoneStatus: captureConstructionFields(zoneStatus, ZONE_STATUS_FIELDS)}
      : {})
  });
}

/** Capture the coverage evidence used by both declaration and dispatch. @internal */
export function snapshotRasterFractionalDistributionCoverage<
  Coverage extends {
    zoneIds: unknown;
    cellIds: unknown;
    fractions: unknown;
    zoneValidity: unknown;
    status: {
      count: unknown;
      requiredCount: unknown;
      overflow: unknown;
      candidateOverflow?: unknown;
    };
  }
>(coverage: Coverage): Coverage {
  const status = coverage.status;
  return Object.freeze({
    zoneIds: coverage.zoneIds,
    cellIds: coverage.cellIds,
    fractions: coverage.fractions,
    zoneValidity: coverage.zoneValidity,
    status: Object.freeze({
      count: status.count,
      requiredCount: status.requiredCount,
      overflow: status.overflow,
      candidateOverflow: status.candidateOverflow
    })
  }) as Coverage;
}

/** Shared construction-time options for CPU and GPU operation forms. @internal */
export function validateRasterFractionalDistributionOptions(
  id: string,
  options: {
    grid: GPURasterMetadata;
    zoneCount: number;
    cellSizeMode?: 'uniform' | 'geographic' | 'web-mercator';
    quantileMethod?: 'exactextract' | 'inverse-cdf';
  },
  hasCellAreas: boolean
): void {
  validateCapacity(id, 'zoneCount', options.zoneCount, 0);
  validateRequirement(
    id,
    ['uniform', 'geographic', 'web-mercator'].includes(options.cellSizeMode ?? 'uniform'),
    `cellSizeMode must be uniform, geographic or web-mercator; received ${String(options.cellSizeMode)}`
  );
  validateRasterGridAxisAligned(id, options.grid, options.cellSizeMode);
  validateRequirement(
    id,
    !hasCellAreas || (options.cellSizeMode ?? 'uniform') === 'uniform',
    'cellSizeMode must be uniform when cellAreas is given (cellAreas already declares the areas)'
  );
  validateRequirement(
    id,
    ['exactextract', 'inverse-cdf'].includes(options.quantileMethod ?? 'exactextract'),
    `quantileMethod must be 'exactextract' or 'inverse-cdf'; received ${String(options.quantileMethod)}`
  );
  const [columnX, rowX, , columnY, rowY] = options.grid.affine;
  validateRequirement(
    id,
    Number.isFinite(columnX * rowY - rowX * columnY) && columnX * rowY - rowX * columnY !== 0,
    'grid.affine must have a finite nonzero determinant'
  );
}
