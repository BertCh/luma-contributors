// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUMeshExpansion,
  GPUMeshWeld,
  GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES,
  GPU_MESH_CONVERSION_MAXIMUM_VERTICES,
  GPU_MESH_WELD_PARAMETER_LENGTH,
  GPUSplatToMesh,
  GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES,
  GPU_SPLAT_TO_MESH_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
  type GPUSplatToMeshProps
} from '@luma-contributors/analysis/splat-analysis';
import {
  getDeclaredNodes,
  type KernelAuditCase,
  type KernelAuditContext
} from './kernel-audit-context';

/** Maximum grid volume, maximum voxel axis and maximum triangle capacity with all ports. */
export function createSplatMeshAuditProps({view}: KernelAuditContext): GPUSplatToMeshProps {
  const capacity = GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES;
  return {
    grid: {
      origin: [0, 0, 0],
      cellSize: 1,
      dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 64, 64]
    },
    orientation: 'increasing',
    field: view('float32', GPU_SPLAT_MAXIMUM_VOXEL_CELLS),
    weights: view('float32', GPU_SPLAT_MAXIMUM_VOXEL_CELLS),
    parameters: view('float32', GPU_SPLAT_TO_MESH_PARAMETER_LENGTH),
    fieldStatus: {
      overflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      approximation: view('uint32', 1),
      unresolvedCount: view('uint32', 1),
      complete: view('uint32', 1)
    },
    output: {
      positions: view('float32x3', capacity * 3),
      normals: view('float32x3', capacity * 3),
      extractionCellIndices: view('uint32', capacity),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        approximation: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
}

/** Maximal mesh declaration and one case just above each implemented shape cap. */
export const SPLAT_MESH_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUMeshWeld',
    name: 'maximum triangle and vertex capacities, radix sort and all supplied status ports',
    build(context) {
      const {view} = context;
      const faceCapacity = GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES;
      const vertexCapacity = GPU_MESH_CONVERSION_MAXIMUM_VERTICES;
      const word = () => view('uint32', 1);
      const contributor = context.construct(GPUMeshWeld, {
        input: {
          positions: view('float32x3', 3 * faceCapacity),
          status: {
            count: word(),
            requiredCount: word(),
            overflow: word(),
            complete: word(),
            candidateOverflow: word(),
            unresolvedCount: word(),
            precisionCullCount: word(),
            approximation: word()
          }
        },
        frame: {id: 'mesh-audit', axes: ['x', 'y', 'z'], units: ['m', 'm', 'm']},
        parameters: view('float32', GPU_MESH_WELD_PARAMETER_LENGTH),
        output: {
          positions: view('float32x3', vertexCapacity),
          triangles: view('uint32x3', faceCapacity),
          vertexSourceRows: view('uint32', vertexCapacity),
          triangleSourceRows: view('uint32', faceCapacity),
          status: {
            count: word(),
            requiredCount: word(),
            overflow: word(),
            complete: word(),
            vertexCount: word(),
            requiredVertexCount: word(),
            invalidCount: word(),
            approximation: word()
          }
        }
      });
      context.graph.add(contributor);
      const nodeCount = getDeclaredNodes(context).length;
      if (nodeCount > contributor.estimatedCommandNodeCount) {
        throw new Error(
          `${contributor.id} declared ${nodeCount} nodes, estimated at most ${contributor.estimatedCommandNodeCount}`
        );
      }
    }
  },
  {
    exportName: 'GPUMeshExpansion',
    name: 'maximum triangle and vertex capacities with smoothing status',
    build(context) {
      const {view} = context;
      const faceCapacity = GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES;
      const vertexCapacity = GPU_MESH_CONVERSION_MAXIMUM_VERTICES;
      const word = () => view('uint32', 1);
      const contributor = context.construct(GPUMeshExpansion, {
        input: {
          frame: {id: 'mesh-audit', axes: ['x', 'y', 'z'], units: ['m', 'm', 'm']},
          positions: view('float32x3', vertexCapacity),
          triangles: view('uint32x3', faceCapacity),
          normals: view('float32x3', vertexCapacity),
          vertexSourceRows: view('uint32', vertexCapacity),
          triangleSourceRows: view('uint32', faceCapacity),
          status: {
            count: word(),
            requiredCount: word(),
            overflow: word(),
            complete: word(),
            vertexCount: word(),
            requiredVertexCount: word(),
            iterationCount: word(),
            converged: word(),
            iterationLimitReached: word()
          }
        },
        output: {
          positions: view('float32x3', 3 * faceCapacity),
          triangleSourceRows: view('uint32', faceCapacity),
          status: {
            count: word(),
            requiredCount: word(),
            overflow: word(),
            complete: word(),
            invalidCount: word()
          }
        }
      });
      context.graph.add(contributor);
      const nodeCount = getDeclaredNodes(context).length;
      if (nodeCount > contributor.estimatedCommandNodeCount) {
        throw new Error(
          `${contributor.id} declared ${nodeCount} nodes, estimated at most ${contributor.estimatedCommandNodeCount}`
        );
      }
    }
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'maximum axis, voxel volume and triangle capacity',
    build(context) {
      const contributor = context.construct(GPUSplatToMesh, createSplatMeshAuditProps(context));
      context.graph.add(contributor);
      const nodeCount = getDeclaredNodes(context).length;
      if (nodeCount > contributor.estimatedCommandNodeCount) {
        throw new Error(
          `${contributor.id} declared ${nodeCount} nodes, estimated at most ${contributor.estimatedCommandNodeCount}`
        );
      }
    }
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'voxel axis one above maximum',
    build(context) {
      const props = createSplatMeshAuditProps(context);
      props.grid.dimensions = [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 2, 2];
      context.graph.add(context.construct(GPUSplatToMesh, props));
    }
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'voxel volume one above maximum',
    build(context) {
      const props = createSplatMeshAuditProps(context);
      // 33 * 251 * 4051 = 33,554,433, with each dimension in range.
      props.grid.dimensions = [33, 251, 4051];
      context.graph.add(context.construct(GPUSplatToMesh, props));
    }
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'triangle capacity one above maximum',
    build(context) {
      const props = createSplatMeshAuditProps(context);
      props.output.positions = context.view(
        'float32x3',
        (GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES + 1) * 3
      );
      context.graph.add(context.construct(GPUSplatToMesh, props));
    }
  }
];
