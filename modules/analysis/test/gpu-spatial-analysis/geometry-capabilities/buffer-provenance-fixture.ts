// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUBufferSurfaceWithMembershipOutput} from '../../../src/gpu-spatial-analysis/geometry-capabilities/buffer-provenance/gpu-buffer-surface-with-membership';
import {makeOverlayOutput, type AllocateView} from './geometry-capabilities-fixtures';

export function makeBufferMembershipOutput(
  allocate: AllocateView,
  pairCapacity = 16,
  boundaryCapacity = 128
): GPUBufferSurfaceWithMembershipOutput {
  const existing = makeOverlayOutput(allocate, pairCapacity, false, boundaryCapacity);
  const scalar = (name: string) => allocate(name, 'uint32', 1);
  const ringCapacity = existing.geometry.ringOffsets.length - 1;
  return {
    ...existing,
    status: {
      ...existing.status,
      ringCount: scalar('output-ring-count'),
      requiredRingCount: scalar('output-required-ring-count'),
      uncertainCount: scalar('output-uncertain-count'),
      nodedSegmentRequiredCount: scalar('output-noded-required')
    },
    boundary: {
      ...existing.boundary,
      sourceFeatureRows: allocate('boundary-source-rows', 'uint32', boundaryCapacity)
    },
    featureSources: {
      sourceRows: allocate('representative-source', 'uint32', ringCapacity),
      operandIds: allocate('representative-operand', 'uint32', ringCapacity),
      mixed: allocate('representative-mixed', 'uint32', ringCapacity)
    },
    membership: existing.membership.left
  };
}
