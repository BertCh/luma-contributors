// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {validateSplatWritableStatus, type GPUSplatScene} from './splat-scene';

/** Portable packed-row limit: 16 bytes per quaternion fit the default 128 MiB storage binding. */
export const GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS = 8_388_608;

/** Validates the status map supplied by the SkyViewFactor caller. @internal */
export function validateSplatTransformStatus(
  id: string,
  status: object,
  supportedFields: readonly string[]
): void {
  validateSplatWritableStatus(id, status, supportedFields);
}

/** Counts passes for a nonempty, packed GPUReduction using its documented 256-row levels. */
export function getSplatTransformReductionNodeCount(rowCount: number): number {
  return 1 + Math.max(1, Math.ceil(Math.log2(rowCount) / 8));
}

function getSplatTransformQuaternionMagnitude(
  id: string,
  name: string,
  rotation: readonly [number, number, number, number]
): number {
  validateRequirement(
    id,
    rotation?.length === 4 && rotation.every(Number.isFinite),
    `${name} must have four finite quaternion components`
  );
  const largest = Math.max(...rotation.map(Math.abs));
  validateRequirement(id, largest > 0, `${name} must have nonzero quaternion length`);
  return largest;
}

/** Normalizes a quaternion in host precision for the registration helpers. @internal */
export function getSplatTransformUnitQuaternion(
  id: string,
  name: string,
  rotation: readonly [number, number, number, number]
): number[] {
  const largest = getSplatTransformQuaternionMagnitude(id, name, rotation);
  const scaled = rotation.map(component => component / largest);
  const length = Math.hypot(...scaled);
  return scaled.map(component => component / length);
}

/** Validates and scales a quaternion for float32 without rounding its ratios during normalization. */
export function getSplatTransformQuaternionWords(
  id: string,
  name: string,
  rotation: readonly [number, number, number, number]
): number[] {
  const largest = getSplatTransformQuaternionMagnitude(id, name, rotation);
  // Binary scaling accommodates the full finite JavaScript range without introducing
  // rounding that spoils cancellation between the encoded quaternion terms.
  const exponent = Math.min(1023, Math.max(-1022, Math.floor(Math.log2(largest))));
  const divisor = 2 ** exponent;
  return rotation.map(component => component / divisor);
}

/** Writes unmasked invalid flags and, for Transform, whether the row can be transformed. */
export function createSplatTransformValidityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  scene: GPUSplatScene,
  invalidRows: GraphDataView<'uint32'>,
  eligibleRows?: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation,
    variant: 'scene-validity',
    invocationCount: scene.positions.length,
    bindings: [
      {name: 'positions', view: scene.positions, type: 'f32', access: 'read'},
      {name: 'scales', view: scene.scales, type: 'f32', access: 'read'},
      {name: 'rotations', view: scene.rotations, type: 'f32', access: 'read'},
      {name: 'opacities', view: scene.opacities, type: 'f32', access: 'read'},
      {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'},
      ...(eligibleRows
        ? [{name: 'eligibleRows', view: eligibleRows, type: 'u32', access: 'read_write'} as const]
        : []),
      ...(scene.mask
        ? [{name: 'sceneMask', view: scene.mask, type: 'u32', access: 'read'} as const]
        : [])
    ],
    declarations: SPLAT_COVARIANCE_WGSL,
    body: `${
      scene.mask
        ? `if (sceneMask[sceneMaskOffset + index] == 0u) {
  invalidRows[invalidRowsOffset + index] = 0u;
  ${eligibleRows ? 'eligibleRows[eligibleRowsOffset + index] = 0u;' : ''}
  return;
}
`
        : ''
    }let positionIndex = positionsOffset + 3u * index;
let scaleIndex = scalesOffset + 3u * index;
let rotationIndex = rotationsOffset + 4u * index;
let position = vec3f(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u], rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
let valid = isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index]);
invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
${eligibleRows ? 'eligibleRows[eligibleRowsOffset + index] = u32(valid);' : ''}`
  });
}
