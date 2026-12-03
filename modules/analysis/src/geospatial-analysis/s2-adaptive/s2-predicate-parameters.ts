// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {snapshotConstructionSpatialContext} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SPHERICAL_DEFAULT_SPATIAL_CONTEXT,
  GPU_SPHERICAL_SPATIAL_CONTEXT_SUPPORT
} from '../../analysis-core/contracts/spherical-limits';

/** Orientation of three points or interior crossing of two arcs. */
export type AdaptiveS2PredicateKind = 'orientation' | 'crossing';

/** Geometric predicates or S2's lexicographic symbolic perturbation of distinct points. */
export type AdaptiveS2SignConvention = 'geometric' | 's2-symbolic';

/** Bounds the packed inputs and temporary CPU snapshots of one mixed-execution batch. */
export const MAXIMUM_S2_PREDICATE_ROWS = 262_144;

/**
 * Absolute f32 roundoff guard with components in [-1, 1]. The determinant has six signed
 * products of magnitude at most one. Even allowing seven rounded operations along a
 * product-to-sum path, 6 * ((1 + 2^-23)^7 - 1) < 2^-17.
 */
export const S2_PREDICATE_ERROR_BAND = 2 ** -17;
export const S2_PREDICATE_UNCERTAIN = 2;
export const S2_PREDICATE_INVALID = 3;

export function validateAdaptiveS2SignConvention(
  id: string,
  signConvention: AdaptiveS2SignConvention = 'geometric'
): AdaptiveS2SignConvention {
  validateRequirement(
    id,
    signConvention === 'geometric' || signConvention === 's2-symbolic',
    "signConvention must be 'geometric' or 's2-symbolic'",
    {
      code: 'INVALID_OPTION',
      path: 'signConvention',
      received: signConvention,
      expected: {values: ['geometric', 's2-symbolic']}
    }
  );
  return signConvention;
}

export function validateAdaptiveS2PredicateOptions(
  id: string,
  rowCount: number,
  predicate: AdaptiveS2PredicateKind,
  hasFourth: boolean,
  spatialContext: GPUSpatialContext = GPU_SPHERICAL_DEFAULT_SPATIAL_CONTEXT
): GPUSpatialContext {
  validateCapacity(id, 'rowCount', rowCount, 1, MAXIMUM_S2_PREDICATE_ROWS);
  validateRequirement(
    id,
    predicate === 'orientation' || predicate === 'crossing',
    "predicate must be 'orientation' or 'crossing'"
  );
  validateRequirement(
    id,
    hasFourth === (predicate === 'crossing'),
    'fourth is required only for crossing'
  );
  validateRequirement(
    id,
    spatialContext !== null && typeof spatialContext === 'object',
    'spatialContext must be a longitude-latitude context with great-circle edges'
  );
  const context = snapshotConstructionSpatialContext(spatialContext);
  validateRequirement(
    id,
    context.coordinateSpace === 'longitude-latitude',
    "spatialContext.coordinateSpace must be 'longitude-latitude'"
  );
  validateRequirement(
    id,
    context.metric === 'none' || context.metric === 'great-circle',
    "spatialContext.metric must be 'none' or 'great-circle'"
  );
  validateRequirement(
    id,
    context.edgeModel === 'great-circle',
    "spatialContext.edgeModel must be 'great-circle'"
  );
  return resolveGPUSpatialContext(id, context, GPU_SPHERICAL_SPATIAL_CONTEXT_SUPPORT);
}
