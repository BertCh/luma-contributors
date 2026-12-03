// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SEGMENTATION_TOPOLOGY_CLEANUP_ID = 'segmentation-topology-cleanup';
export const GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH = 2;

/** Bounds graph growth from the unrolled, GPU-gated component rounds. */
export const MAXIMUM_CLEANUP_ITERATIONS = 64;
export const DEFAULT_CLEANUP_ITERATIONS = 32;
const MINIMUM_NORMAL_PROBABILITY = 2 ** -126;

/** Bounds the number of comparisons per adjacent class pair. */
export const MAXIMUM_FORBIDDEN_ADJACENCIES = 32;

/** Zero denotes background. The maximum uint32 is the missing-category sentinel. */
export const MAXIMUM_CLEANUP_CLASS = 0xfffffffe;

/** An unordered pair of foreground classes, with a caller-supplied diagnostic name. */
export type GPUSegmentationTopologyAdjacency = {
  name: string;
  firstClass: number;
  secondClass: number;
};

/** Packs [probabilityThreshold, persistenceThreshold] for a float32 GPUParameterBuffer. */
export function getGPUSegmentationTopologyCleanupParameterValues(
  probabilityThreshold = 0.5,
  persistenceThreshold = 0
): Float32Array {
  const id = SEGMENTATION_TOPOLOGY_CLEANUP_ID;
  validateFiniteNumber(id, 'probabilityThreshold', probabilityThreshold, 0, 1);
  validateFiniteNumber(id, 'persistenceThreshold', persistenceThreshold, 0, 1);
  for (const [name, value] of [
    ['probabilityThreshold', probabilityThreshold],
    ['persistenceThreshold', persistenceThreshold]
  ] as const) {
    const packed = Math.fround(value);
    validateRequirement(
      id,
      packed === 0 || packed >= MINIMUM_NORMAL_PROBABILITY,
      `${name} must pack to zero or a normal float32 in [0, 1]`
    );
  }
  return new Float32Array([probabilityThreshold, persistenceThreshold]);
}

/** Captures the bounded rule table before building its WGSL predicate. @internal */
export function snapshotForbiddenAdjacencies(
  id: string,
  rules: readonly GPUSegmentationTopologyAdjacency[] = []
): readonly GPUSegmentationTopologyAdjacency[] {
  validateRequirement(id, Array.isArray(rules), 'forbiddenAdjacencies must be an array');
  const count = rules.length;
  validateCapacity(id, 'forbiddenAdjacencies.length', count, 0, MAXIMUM_FORBIDDEN_ADJACENCIES);
  const names = new Set<string>();
  const pairs = new Set<string>();
  return Array.from({length: count}, (_, index) => {
    const rule = rules[index];
    const path = `forbiddenAdjacencies[${index}]`;
    validateRequirement(
      id,
      rule != null && typeof rule === 'object',
      `${path} must be a named class pair`
    );
    const captured = captureConstructionFields(rule, ['name', 'firstClass', 'secondClass']);
    const {name, firstClass, secondClass} = captured;
    validateRequirement(
      id,
      typeof name === 'string' && name.trim().length > 0 && !names.has(name),
      `${path}.name must be a nonempty unique name`
    );
    validateCapacity(id, `${path}.firstClass`, firstClass, 1, MAXIMUM_CLEANUP_CLASS);
    validateCapacity(id, `${path}.secondClass`, secondClass, 1, MAXIMUM_CLEANUP_CLASS);
    const pair = `${Math.min(firstClass, secondClass)}:${Math.max(firstClass, secondClass)}`;
    validateRequirement(id, !pairs.has(pair), `${path} must name a unique unordered class pair`);
    names.add(name);
    pairs.add(pair);
    return captured;
  });
}

/** Applies the unit-interval layout to both caller-written parameters and probability samples. */
export const CLEANUP_PROBABILITY_WGSL = /* wgsl */ `
fn isProbability(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Reject subnormals before float comparisons. Either signed zero is valid.
  return (bits & 0x7fffffffu) == 0u || (bits >= 0x00800000u && bits <= 0x3f800000u);
}

fn hasValidParameters() -> bool {
  return isProbability(settings[settingsOffset]) && isProbability(settings[settingsOffset + 1u]);
}`;
