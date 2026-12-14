// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/**
 * Decoded Gaussian splat columns of one scene. The layout matches the published
 * `GPUSplatData` (`@luma.gl/engine/splats`). For a batch prepared by the engine, import each
 * `GPUVector` with `graph.importGPUVector(name, vector).data[0]` and pass the resulting graph
 * views. The graph borrows the existing buffers.
 *
 * Every column is one packed view with the same row count; chunked input is not supported. The
 * covariance of a row is `R diag(scales)^2 R^T`, with `R` the rotation matrix of the normalized
 * quaternion. A row is invalid when a position, scale, rotation or opacity is not finite, a scale
 * is not positive, the quaternion has zero length, or the opacity is outside `[0, 1]`; invalid
 * rows contribute nothing. Contributors apply the mask before counting unmasked invalid
 * rows in `status.invalidCount`. Output-specific numerical failures are reported separately.
 *
 * Coordinates are in a local Cartesian scene frame with one length unit on all three axes.
 */
export type GPUSplatScene = {
  /** Gaussian centres in the scene frame. */
  positions: GraphDataView<'float32x3'>;
  /** Linear one-sigma lengths along the local axes (not log scales). */
  scales: GraphDataView<'float32x3'>;
  /** Local-to-scene quaternions in `[w, x, y, z]` order; normalized in the kernel. */
  rotations: GraphDataView<'float32x4'>;
  /** Linear opacity in `[0, 1]` (not a logit). */
  opacities: GraphDataView<'float32'>;
  /** Optional RGBA per splat, read only by the contributors that document it. */
  colors?: GraphDataView<'float32x4'> | GraphDataView<'unorm8x4'>;
  /** Optional class per splat; `0xffffffff` is "no class". */
  semanticIds?: GraphDataView<'uint32'>;
  /**
   * Optional input row filter. Nonzero keeps the row. Zero skips the row before scene validity
   * checks. The mask carries no producer status. Derived masks keep rows where candidate loss or
   * unusable evidence prevents a decision and disclose that loss in the producing stage.
   * Compact scene producers rewrite all capacity rows of this mask on every submission,
   * with one on the live prefix `[0, status.count)` and zero in the tail.
   * Downstream scene statistics describe the retained rows that meet the consumer's eligibility
   * rules. Each eligible representative occupies one row in that population.
   */
  mask?: GraphDataView<'uint32'>;
};

const CANONICAL_WRITABLE_STATUS_FIELDS = {
  approximation: true,
  candidateOverflow: true,
  complete: true,
  converged: true,
  count: true,
  invalidCount: true,
  iterationCount: true,
  iterationLimitReached: true,
  overflow: true,
  precisionCullCount: true,
  requiredCount: true,
  uncertainCount: true,
  unresolvedCount: true
} satisfies Record<keyof GPUBoundedResultStatusPort | 'precisionCullCount', true>;
const CANONICAL_WRITABLE_STATUS_NAMES = Object.keys(CANONICAL_WRITABLE_STATUS_FIELDS);

/**
 * Checks the original caller-owned output status map against the names the contributor writes.
 * Rejects all unsupported own names and inherited canonical splat status names, including
 * non-enumerable names and explicitly undefined properties. Does not invoke status accessors.
 * Call before snapshotting; the contributor still validates required fields and scalar views.
 *
 * @internal
 */
export function validateSplatWritableStatus(
  id: string,
  status: unknown,
  supportedFields: readonly string[]
): asserts status is object {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must be given as an object'
  );
  const names = new Set([
    ...Object.getOwnPropertyNames(status),
    ...CANONICAL_WRITABLE_STATUS_NAMES.filter(name => name in status)
  ]);
  for (const name of names) {
    validateRequirement(
      id,
      supportedFields.includes(name),
      `output.status.${name} is unsupported; accepted fields are ${supportedFields.join(', ')}`
    );
  }
}

/** Optional columns a contributor can require of a scene. */
export type GPUSplatSceneRequirements = {
  /** The contributor reads `colors`. */
  colors?: boolean;
  /** The contributor reads `semanticIds`. */
  semanticIds?: boolean;
};

const SPLAT_SCENE_FIELDS = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'semanticIds',
  'mask'
] as const;

/**
 * Copies the port map of a scene once, keeping the identity of every view, so later mutation of the
 * caller's object cannot change validated shapes or bindings.
 *
 * @internal
 */
export function snapshotSplatScene(scene: GPUSplatScene) {
  const captured = captureConstructionFields(scene, SPLAT_SCENE_FIELDS);
  type MissingSceneField = Exclude<keyof GPUSplatScene, keyof typeof captured>;
  return Object.freeze(captured) satisfies Record<MissingSceneField, never>;
}

/**
 * Checks formats, packing and equal row counts of a scene at construction and returns the row
 * count. Row contents are not read: an invalid row is a GPU result, not a construction error.
 *
 * @param id Contributor ID, for the message.
 * @param scene Scene to check.
 * @param requirements Optional columns the contributor reads.
 */
export function validateSplatScene(
  id: string,
  scene: GPUSplatScene,
  requirements: GPUSplatSceneRequirements = {}
): number {
  validateRequirement(id, scene !== undefined && scene !== null, 'scene must be given');
  validateRequirement(
    id,
    scene.positions !== undefined && scene.positions !== null,
    'scene.positions must be given'
  );
  validateSinglePackedView(scene.positions, ['float32x3'], `${id} scene.positions`);
  const rowCount = scene.positions.length;
  validateSinglePackedView(scene.scales, ['float32x3'], `${id} scene.scales`);
  validateSinglePackedView(scene.rotations, ['float32x4'], `${id} scene.rotations`);
  validateSinglePackedView(scene.opacities, ['float32'], `${id} scene.opacities`);
  validateViewLength(id, 'scene.scales', scene.scales, rowCount);
  validateViewLength(id, 'scene.rotations', scene.rotations, rowCount);
  validateViewLength(id, 'scene.opacities', scene.opacities, rowCount);
  if (requirements.colors) {
    validateRequirement(id, scene.colors !== undefined, 'scene.colors must be given');
  }
  if (scene.colors !== undefined) {
    validateSinglePackedView(scene.colors, ['float32x4', 'unorm8x4'], `${id} scene.colors`);
    validateViewLength(id, 'scene.colors', scene.colors, rowCount);
  }
  if (requirements.semanticIds) {
    validateRequirement(id, scene.semanticIds !== undefined, 'scene.semanticIds must be given');
  }
  if (scene.semanticIds !== undefined) {
    validateSinglePackedView(scene.semanticIds, ['uint32'], `${id} scene.semanticIds`);
    validateViewLength(id, 'scene.semanticIds', scene.semanticIds, rowCount);
  }
  if (scene.mask !== undefined) {
    validateSinglePackedView(scene.mask, ['uint32'], `${id} scene.mask`);
    validateViewLength(id, 'scene.mask', scene.mask, rowCount);
  }
  return rowCount;
}
