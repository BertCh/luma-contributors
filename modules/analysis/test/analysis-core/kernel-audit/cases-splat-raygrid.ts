// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatRayGrid,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT,
  GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT,
  GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS,
  GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  type GPUSplatRayGridProps
} from '@luma-contributors/analysis/splat-analysis';
import {
  getDeclaredNodes,
  type KernelAuditCase,
  type KernelAuditContext
} from './kernel-audit-context';

type GridAuditShape = {
  dimensions: GPUSplatRayGridProps['dimensions'];
  rowCount: number;
  pairCapacity: number;
  maximumRowCells: number;
};

const maximumAxis = GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS;
const maximumShape: GridAuditShape = {
  dimensions: [maximumAxis, 4095, 1],
  rowCount: GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT,
  pairCapacity: GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT,
  maximumRowCells: GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS
};

/** Makes packed graph views of the requested shape without allocating scene or output arrays. */
export function createSplatRayGridAuditProps(
  {view}: Pick<KernelAuditContext, 'view'>,
  {dimensions, rowCount, pairCapacity, maximumRowCells}: GridAuditShape
): GPUSplatRayGridProps {
  const [columns, rows, layers] = dimensions;
  return {
    dimensions,
    maximumRowCells,
    parameters: view('float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
    scene: {
      positions: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      scales: view('float32x3', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    output: {
      cellOffsets: view('uint32', columns * rows * layers + 1),
      sceneRows: view('uint32', pairCapacity),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
}

function makeCase(name: string, shape: Partial<GridAuditShape> = {}): KernelAuditCase {
  return {
    exportName: 'GPUSplatRayGrid',
    name,
    build(context) {
      const props = createSplatRayGridAuditProps(context, {...maximumShape, ...shape});
      const contributor = context.construct(GPUSplatRayGrid, props);
      context.graph.add(contributor);
      const nodeCount = getDeclaredNodes(context).length;
      if (nodeCount > contributor.estimatedCommandNodeCount) {
        throw new Error(
          `${contributor.id} declared ${nodeCount} nodes above the estimate ${contributor.estimatedCommandNodeCount}`
        );
      }
    }
  };
}

/** Maximum packed ray-grid configurations and one construction refusal above each shape cap. */
export const SPLAT_RAYGRID_CASES: KernelAuditCase[] = [
  makeCase('maximum-axis-rows-pairs-and-row-cell-cap'),
  makeCase('maximum-cell-grid', {dimensions: [31, 601, 1801]}),
  makeCase('columns-above-maximum', {dimensions: [maximumAxis + 1, 1, 1]}),
  makeCase('rows-above-maximum', {dimensions: [1, maximumAxis + 1, 1]}),
  makeCase('layers-above-maximum', {dimensions: [1, 1, maximumAxis + 1]}),
  makeCase('cell-count-above-maximum', {
    dimensions: [maximumAxis, (GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT + 1) / maximumAxis, 1]
  }),
  makeCase('scene-rows-above-maximum', {rowCount: maximumShape.rowCount + 1}),
  makeCase('pair-capacity-above-maximum', {pairCapacity: maximumShape.pairCapacity + 1}),
  makeCase('row-cell-cap-above-maximum', {maximumRowCells: maximumShape.maximumRowCells + 1})
];
