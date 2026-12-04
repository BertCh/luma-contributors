// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** 96 MiB of packed positions leaves room for an aligned binding prefix on a default device. */
export const GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT = 2 ** 23;
/** Bounds sort work and limits the largest edge flag binding to 36 MiB. */
export const GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT = 2 ** 20;
/** Leaves float32 headroom for cross products, signed determinants and their reductions. */
export const GPU_MESH_MEASURES_MAXIMUM_ABSOLUTE_COORDINATE = 2 ** 30;
/** Keeps the reciprocal in the scaled normal length within normal float32 range. */
export const GPU_MESH_MEASURES_MINIMUM_NORMAL_SCALE = 2 ** -120;
/** A product with this lower-bound exponent stays normal after division by six. */
export const GPU_MESH_MEASURES_MINIMUM_VOLUME_PRODUCT_EXPONENT = -123;

export const MESH_MEASURES_INPUT_STATUS_FIELDS = [
  'vertexCount',
  'count',
  'requiredVertexCount',
  'requiredCount',
  'overflow',
  'complete',
  'iterationLimitReached'
] as const;
export const MESH_MEASURES_OPTIONAL_STATUS_FIELDS = [
  'converged',
  'iterationLimitReached',
  'unresolvedCount'
] as const;
export const MESH_MEASURES_OUTPUT_STATUS_FIELDS = [
  'complete',
  'inputIncomplete',
  'invalidCount',
  ...MESH_MEASURES_OPTIONAL_STATUS_FIELDS
] as const;
export const MESH_MEASURES_GEOMETRY_PLANES = [
  'area',
  'minimum-x',
  'minimum-y',
  'minimum-z',
  'maximum-x',
  'maximum-y',
  'maximum-z'
] as const;
/** Seven reduction planes followed by the three retained normal components. */
export const MESH_MEASURES_FACE_WORD_COUNT = MESH_MEASURES_GEOMETRY_PLANES.length + 3;
export const MESH_MEASURES_EDGE_PLANES = [
  'boundary',
  'non-manifold',
  'inconsistent-winding'
] as const;
