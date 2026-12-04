// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addPointCloudTreeCrownsRecipe,
  getGPUPointCloudTreeCrownsParameterValues,
  GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './pointcloud-tree-crowns.parameters';

const GRID = {origin: [20, 30], cellSize: 1, width: 14, height: 7, rowDirection: 'south'} as const;
const CELL_COUNT = GRID.width * GRID.height;
const UNASSIGNED = 0xffffffff;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic classified returns with two unequal crowns separated by a nodata moat.',
  createInputs({world}) {
    // Extend the headless plot's flat-topped left and lower right profiles into adjacent rows.
    const profile = [0, 2, 4, 14, 14, 4, 2, 0, 2, 4, 10, 4, 2, 0];
    const positions: number[] = [];
    const classifications: number[] = [];
    const displayPositions: number[] = [];
    const bounds = [0, 0, world.width, world.height] as const;
    const centers = new Float32Array(CELL_COUNT * 2);
    const addReturn = (column: number, row: number, elevation: number, classification: number) => {
      const offset = classification === 2 ? 0.25 : 0.65;
      positions.push(
        GRID.origin[0] + column + offset,
        GRID.origin[1] + GRID.height - row - 0.5,
        elevation
      );
      classifications.push(classification);
      displayPositions.push(
        ((column + offset) / GRID.width) * world.width,
        1 - (row + 0.5) / GRID.height
      );
    };
    for (let row = 0; row < GRID.height; row++) {
      const shoulder = [1, 0.7, 0.35, 0][Math.abs(row - 3)];
      for (let column = GRID.width - 1; column >= 0; column--) {
        centers.set(
          getRasterCellCenter(GRID.width, GRID.height, bounds, column, row),
          (row * GRID.width + column) * 2
        );
        const height = profile[column] * shoulder;
        if (height === 0) continue;
        const ground = 100 + column;
        addReturn(column, row, ground + height, 5);
        addReturn(column, row, ground, 2);
      }
    }
    addReturn(7, 3, 120, 5); // No ground return in the moat.
    return {
      positions: Float32Array.from(positions),
      classifications: Uint32Array.from(classifications),
      displayPositions: Float32Array.from(displayPositions),
      centers: createPointIndex(centers),
      bounds,
      probeCell: -1
    };
  },
  build(builder, inputs) {
    const pointCount = inputs.classifications.length;
    const positions = builder.upload('positions', 'float32x3', inputs.positions);
    const displayPositions = builder.upload(
      'display-positions',
      'float32x2',
      inputs.displayPositions
    );
    const classifications = builder.upload('classifications', 'uint32', inputs.classifications);
    const groundClass = builder.upload('ground-class', 'uint32', Uint32Array.of(2));
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH
    );
    const unsigned = (name: string, length: number) => builder.allocate(name, 'uint32', length);
    const word = (name: string) => unsigned(name, 1).view;
    const crowns = unsigned('crown-labels', CELL_COUNT);
    const points = unsigned('point-labels', pointCount);
    const treeIds = unsigned('tree-ids', CELL_COUNT);
    const treeCount = unsigned('tree-count', 1);
    const treePoints = unsigned('tree-point-count', CELL_COUNT);
    addPointCloudTreeCrownsRecipe(builder.graph, {
      positions: positions.view,
      classifications: classifications.view,
      groundClass: groundClass.view,
      grid: GRID,
      parameters: settings.view,
      maximumRadiusPixels: 4,
      output: {
        crowns: {labels: crowns.view, validity: unsigned('crown-validity', CELL_COUNT).view},
        points: {labels: points.view, validity: unsigned('point-validity', pointCount).view},
        trees: {
          ids: treeIds.view,
          positions: builder.allocate('tree-positions', 'float32x3', CELL_COUNT).view,
          cellCount: unsigned('tree-cell-count', CELL_COUNT).view,
          pointCount: treePoints.view,
          maximum: builder.allocate('tree-maximum', 'float32', CELL_COUNT).view,
          status: {
            count: treeCount.view,
            requiredCount: word('required-count'),
            overflow: word('overflow')
          }
        },
        status: {
          code: word('code'),
          radiusClamped: word('radius-clamped'),
          converged: word('converged'),
          iterationLimitReached: word('iteration-limit-reached'),
          complete: word('complete')
        }
      }
    });
    return {
      outputs: {displayPositions, crowns, points, treeIds, treePoints, treeCount},
      update: ({minimumHeight, radius}) =>
        settings.write(getGPUPointCloudTreeCrownsParameterValues({minimumHeight, radius}))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a crown',
    rest: [0.25, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const cell = chooseSticky(inputs.centers, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const center = (index: number) =>
        getRasterCellCenter(
          GRID.width,
          GRID.height,
          inputs.bounds,
          index % GRID.width,
          Math.floor(index / GRID.width)
        );
      const glyph = {shape: 'crosshair' as const, at: center(cell)};
      const label = peek(outputs.crowns)?.[cell];
      const count = peek(outputs.treeCount)?.[0] ?? 0;
      const treeRow =
        peek(outputs.treeIds)
          ?.subarray(0, count)
          .indexOf(label ?? UNASSIGNED) ?? -1;
      const pointCounts = peek(outputs.treePoints);
      if (label === undefined) return {glyphs: [glyph], readout: 'Labelling crowns'};
      if (label === UNASSIGNED) return {glyphs: [glyph], readout: 'No crown'};
      const returns = pointCounts?.[treeRow];
      return {
        focus: label,
        glyphs: [glyph, {shape: 'dot', at: center(label - 1)}],
        readout: returns === undefined ? `Crown ${label}` : `Crown ${label} · ${returns} returns`
      };
    }
  },
  draw: ({outputs, interaction}) => {
    const raster = {
      layer: 'raster' as const,
      values: outputs.crowns,
      columns: GRID.width,
      rows: GRID.height
    };
    return [
      {layer: 'dots', context: true, positions: outputs.displayPositions, radius: 1.6},
      {...raster, alpha: 0.65},
      {
        ...raster,
        highlight: {
          id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
          ids: outputs.crowns,
          color: [1, 1, 1, 0.35]
        }
      },
      {layer: 'dots', positions: outputs.displayPositions, values: outputs.points, radius: 2.1}
    ];
  }
});
