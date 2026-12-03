// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatCollisionQuery,
  GPUSplatWalkableSurface,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS,
  GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH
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
  },
  {
    exportName: 'GPUSplatWalkableSurface',
    name: 'maximum layers, reach and capsule pairs with packed frame and lattice views',
    build: ({graph, view}) => {
      const sceneCount = 256;
      const capsuleCount = GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS / sceneCount;
      const width = 16;
      const height = 16;
      const cellCount = width * height;
      const layerCount = GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS;
      graph.add(
        new GPUSplatWalkableSurface({
          scene: {
            positions: view('float32x3', sceneCount),
            scales: view('float32x3', sceneCount),
            rotations: view('float32x4', sceneCount),
            opacities: view('float32', sceneCount),
            mask: view('uint32', sceneCount)
          },
          grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
          minimumElevation: 0,
          layerHeight: 0.5,
          layerCount,
          maximumReachCells: GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS,
          parameters: view('float32', GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH),
          latticeParameters: view('float32', GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH),
          capsules: {
            search: 'exhaustive',
            positions: view('float32x3', capsuleCount),
            radii: view('float32', capsuleCount),
            halfLengths: view('float32', capsuleCount)
          },
          output: {
            occupancy: view('uint32', cellCount * layerCount),
            elevation: view('float32', cellCount),
            slowness: view('float32', cellCount),
            validity: view('uint32', cellCount),
            regionLabels: view('uint32', cellCount),
            status: {
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              approximation: view('uint32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              complete: view('uint32', 1)
            },
            collisions: {
              collides: view('uint32', capsuleCount),
              validity: view('uint32', capsuleCount),
              status: {
                invalidCount: view('uint32', 1),
                unresolvedCount: view('uint32', 1),
                complete: view('uint32', 1)
              }
            }
          }
        })
      );
    }
  }
];
