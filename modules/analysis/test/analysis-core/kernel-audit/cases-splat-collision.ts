// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildCollisionQuery(
  {graph, view}: KernelAuditContext,
  sceneCount: number,
  usePackedParameters: boolean
) {
  const poseCount = GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS / sceneCount;
  graph.add(
    new GPUSplatCollisionQuery({
      search: 'exhaustive',
      scene: {
        positions: view('float32x3', sceneCount),
        scales: view('float32x3', sceneCount),
        rotations: view('float32x4', sceneCount),
        opacities: view('float32', sceneCount),
        mask: view('uint32', sceneCount)
      },
      queries: {
        positions: view('float32x3', poseCount),
        radii: view('float32x3', poseCount),
        rotations: view('float32x4', poseCount)
      },
      parameters: usePackedParameters
        ? view('float32', GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH)
        : undefined,
      output: {
        collides: view('uint32', poseCount),
        collisionCount: view('uint32', poseCount),
        nearestMargin: view('float32', poseCount),
        validity: view('uint32', poseCount),
        status: {
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    })
  );
}

export const SPLAT_COLLISION_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatCollisionQuery',
    name: 'maximum pairs with packed runtime parameters',
    build: context => buildCollisionQuery(context, 256, true)
  },
  {
    exportName: 'GPUSplatCollisionQuery',
    name: 'maximum scene rows and pairs with default parameters',
    build: context => buildCollisionQuery(context, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS, false)
  }
];
