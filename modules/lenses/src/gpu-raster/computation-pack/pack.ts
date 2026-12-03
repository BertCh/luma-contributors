// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_CONTRAST_EQUALIZATION_OPERATORS} from './operators/contrast-equalization';
import {RASTER_EMBEDDING_CODEC_OPERATORS} from './operators/embedding-codecs';
import {RASTER_RECONSTRUCTION_ERROR_OPERATORS} from './reconstruction-error/operators';
import {RASTER_SPECTRAL_FILTER_OPERATORS} from './operators/spectral-filter';
import {RASTER_EXPANSION_OPERATORS} from './operators/expansion';
import {RASTER_COVERAGE_TRANCHE_ONE_OPERATORS} from './operators/coverage-tranche-one';
import {RASTER_COVERAGE_EXPANSION_OPERATORS} from './operators/coverage-expansion';
import {registerDefaultViewPack} from '../../computation-views/registry/default-registry';
import type {ViewPackRegistration} from '../../computation-views/registry/view-registration';
import {createRasterViewPack, mergeRasterOperatorTables} from './create-raster-pack';
import {RASTER_ALGEBRA_OPERATORS} from './operators/algebra';
import {RASTER_COST_DISTANCE_OPERATORS} from './operators/cost-distance';
import {RASTER_ISOLINES_OPERATORS} from './operators/isolines';
import {RASTER_REGIONS_OPERATORS} from './operators/regions';
import {RASTER_SAMPLING_OPERATORS} from './operators/sampling';
import {RASTER_VECTOR_FIELD_OPERATORS} from './operators/vector-field';
import {RASTER_ZONES_OPERATORS} from './operators/zones';
import type {RasterOperatorEntry} from './types';

/** Pack id; also the lens scenario entry. */
export const RASTER_COMPUTATION_PACK_ID = 'gpu-raster';

/** Every family table, in docs order. Each family file is filled by one implementer batch. */
export const RASTER_FAMILY_OPERATORS = [
  RASTER_SPECTRAL_FILTER_OPERATORS,
  RASTER_CONTRAST_EQUALIZATION_OPERATORS,
  RASTER_EMBEDDING_CODEC_OPERATORS,
  RASTER_RECONSTRUCTION_ERROR_OPERATORS,
  RASTER_COVERAGE_EXPANSION_OPERATORS,
  RASTER_COVERAGE_TRANCHE_ONE_OPERATORS,
  RASTER_EXPANSION_OPERATORS,
  RASTER_COST_DISTANCE_OPERATORS,
  RASTER_ZONES_OPERATORS,
  RASTER_ALGEBRA_OPERATORS,
  RASTER_ISOLINES_OPERATORS,
  RASTER_SAMPLING_OPERATORS,
  RASTER_VECTOR_FIELD_OPERATORS,
  RASTER_REGIONS_OPERATORS
] as const;

/** All gpu-raster analysis contributor entries keyed by exported class name. */
export function getRasterOperatorEntries(): Readonly<Record<string, RasterOperatorEntry>> {
  return mergeRasterOperatorTables(RASTER_COMPUTATION_PACK_ID, RASTER_FAMILY_OPERATORS);
}

/** The gpu-raster view pack (plain data plus domain views). */
export function getRasterViewPack(): ViewPackRegistration {
  return createRasterViewPack(RASTER_COMPUTATION_PACK_ID, getRasterOperatorEntries());
}

registerDefaultViewPack(getRasterViewPack());
