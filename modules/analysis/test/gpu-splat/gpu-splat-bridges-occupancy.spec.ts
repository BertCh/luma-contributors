// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUCostDistanceParameterValues,
  getGPURasterConditionalParameterValues,
  GPUCostDistance,
  GPURasterConditional
} from '@luma-contributors/analysis/raster-analysis';
import {
  getSplatVoxelCellIndex,
  GPUSplatToMesh,
  GPUSplatToVoxelGrid,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it('routes cost distance through the single gap in a splat occupancy wall', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 7;
    const height = 7;
    const cellSize = 0.5;
    const voxelGrid = {
      origin: [2, 3, 5],
      cellSize,
      dimensions: [width, height, 1]
    } satisfies GPUSplatVoxelGrid;
    const [west, south, bottom] = voxelGrid.origin;
    const cells = width * height;
    const grid = {
      width,
      height,
      affine: [cellSize, 0, west, 0, cellSize, south],
      pixelInterpretation: 'area'
    } as const;
    const wallColumn = 3;
    const gapRow = 5;
    const wallRows = [0, 1, 2, 3, 4, 6];
    const wallCells = wallRows.map(row =>
      getSplatVoxelCellIndex(voxelGrid.dimensions, wallColumn, row, 0)
    );
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [...wallRows, gapRow, gapRow].flatMap(row => [
        west + (wallColumn + 0.5) * cellSize,
        south + (row + 0.5) * cellSize,
        bottom + 0.5 * cellSize
      ]),
      scales: Array((wallRows.length + 2) * 3).fill(0.1),
      rotations: [...wallRows, gapRow, gapRow].flatMap(() => [1, 0, 0, 0]),
      opacities: [...wallRows.map(() => 0.9), 0.27, 0.27]
    });
    const occupancy = bridgeFloat(fixture, cells);
    const candidateOverflow = bridgeUint(fixture);
    const complete = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene,
        grid: voxelGrid,
        output: {
          occupancy: occupancy.view,
          status: {
            invalidCount: bridgeUint(fixture).view,
            candidateOverflow: candidateOverflow.view,
            approximation: bridgeUint(fixture).view,
            unresolvedCount: bridgeUint(fixture).view,
            complete: complete.view
          }
        }
      })
    );
    const friction = bridgeFloat(fixture, cells);
    fixture.graph.add(
      new GPURasterConditional({
        cellCount: cells,
        conditionValues: occupancy.view,
        parameters: fixture.view(
          'float32',
          getGPURasterConditionalParameterValues({
            comparison: '>=',
            threshold: 0.5,
            constantA: -1,
            constantB: 1
          })
        ).view,
        output: {values: friction.view}
      })
    );
    const costs = bridgeFloat(fixture, cells);
    const converged = bridgeUint(fixture);
    const iterationLimitReached = bridgeUint(fixture);
    const source = width;
    const target = width + width - 1;
    const gap = gapRow * width + wallColumn;
    fixture.graph.add(
      new GPUCostDistance({
        grid,
        parameters: fixture.view('float32', getGPUCostDistanceParameterValues({}, grid)).view,
        maximumIterations: 32,
        sources: fixture.view('uint32', Uint32Array.of(source)).view,
        friction: {
          id: 'occupancy-friction',
          format: 'float32',
          storage: {kind: 'buffer', values: friction.view}
        },
        output: {
          costs: costs.view,
          status: {converged: converged.view, iterationLimitReached: iterationLimitReached.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(complete.buffer), 'complete voxel field').toEqual([1]);
    expect(await readIntegers(candidateOverflow.buffer), 'no truncated wall splats').toEqual([0]);
    expect(await readIntegers(converged.buffer), 'costs converged around the wall').toEqual([1]);
    expect(
      await readIntegers(iterationLimitReached.buffer),
      'relaxation reached a fixpoint'
    ).toEqual([0]);
    // Summed density is 0.54 and would block the only gap. Composite occupancy stays open.
    expectBridgeNear(
      (await readFloats(occupancy.buffer))[gap],
      1 - 0.73 ** 2,
      3e-6,
      'overlapping gap occupancy'
    );
    const frictionCells = await readFloats(friction.buffer);
    expect(frictionCells, 'only six splat centres are barriers').toEqual(
      Array.from({length: cells}, (_, cell) => (wallCells.includes(cell) ? -1 : 1))
    );
    const accumulated = await readFloats(costs.buffer);
    for (const wallCell of wallCells)
      expect(accumulated[wallCell], `blocked cell ${wallCell}`).toBe(Infinity);
    // Each leg via (3,5) spans three columns and four rows. The D8 optimum uses three
    // diagonals and one straight move on either side of the wall. Direct traversal gives 3 m.
    const leg = cellSize * (3 * Math.SQRT2 + 1);
    expectBridgeNear(accumulated[source], 0, 0, 'source cost');
    expectBridgeNear(accumulated[gap], leg, 2e-6, 'cost at the gap');
    expectBridgeNear(accumulated[target], 2 * leg, 4e-6, 'cost on the far side');
    mask.buffer.write(new Uint32Array(wallRows.length + 2));
    await fixture.run();
    expect(await readIntegers(converged.buffer), 'replay convergence').toEqual([1]);
    expect(await readFloats(friction.buffer), 'masked wall becomes free space').toEqual(
      Array(cells).fill(1)
    );
    expectBridgeNear(
      (await readFloats(costs.buffer))[target],
      (width - 1) * cellSize,
      0,
      'straight path after wall removal'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves voxel footprint loss separately from mesh capacity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 2, 2]} as const;
    const {scene, mask} = makeBridgeScene(fixture, {
      positions: [0.5, 0.5, 0.5],
      scales: [4, 4, 4],
      rotations: [1, 0, 0, 0],
      opacities: [0.9]
    });
    const density = bridgeFloat(fixture, 12);
    const voxelLoss = bridgeUint(fixture);
    const complete = bridgeUint(fixture);
    const fieldStatus = {
      candidateOverflow: voxelLoss.view,
      complete: complete.view,
      invalidCount: bridgeUint(fixture).view,
      approximation: bridgeUint(fixture).view,
      unresolvedCount: bridgeUint(fixture).view
    };
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene,
        grid,
        maximumReachCells: 1,
        output: {
          density: density.view,
          status: fieldStatus
        }
      })
    );
    const triangleCount = bridgeUint(fixture);
    const requiredCount = bridgeUint(fixture);
    const meshOverflow = bridgeUint(fixture);
    const meshLoss = bridgeUint(fixture);
    const meshComplete = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatToMesh({
        grid,
        isovalue: 0.5,
        field: density.view,
        fieldStatus,
        output: {
          positions: fixture.view('float32x3', new Float32Array(18)).view,
          status: {
            count: triangleCount.view,
            requiredCount: requiredCount.view,
            overflow: meshOverflow.view,
            candidateOverflow: meshLoss.view,
            approximation: bridgeUint(fixture).view,
            unresolvedCount: bridgeUint(fixture).view,
            complete: meshComplete.view
          }
        }
      })
    );

    async function check(triangles: number, loss: number) {
      await fixture.run();
      expect(await readIntegers(voxelLoss.buffer), 'voxel footprint loss').toEqual([loss]);
      expect(await readIntegers(complete.buffer), 'voxel certificate').toEqual([1 - loss]);
      expect(await readIntegers(meshComplete.buffer), 'mesh certificate').toEqual([1 - loss]);
      expect(await readIntegers(triangleCount.buffer), 'published triangles').toEqual([triangles]);
      expect(
        await readIntegers(requiredCount.buffer),
        'required triangles on the given field'
      ).toEqual([triangles]);
      expect(await readIntegers(meshOverflow.buffer), 'triangle capacity overflow').toEqual([0]);
      expect(await readIntegers(meshLoss.buffer), 'mesh retains field loss').toEqual([loss]);
    }

    // The full field stays above 0.5 even at the far corner: 0.9 * exp(-6/32).
    // Reach one leaves x=2 empty. The resulting spurious quad gives two triangles and a loss word.
    await check(2, 1);
    mask.buffer.write(Uint32Array.of(0));
    await check(0, 0);
  } finally {
    fixture.destroy();
  }
});
