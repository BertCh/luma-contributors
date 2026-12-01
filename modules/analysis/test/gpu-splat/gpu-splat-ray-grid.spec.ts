// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatRayGridParameterValues,
  GPUSplatRayGrid,
  type GPUSplatRayGridProps,
  type GPUSplatRayGridSettings
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {WebGPUDevice} from '@luma.gl/core/webgpu';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../spatial-test-utils';
import obliqueOracle from './gpu-splat-ray-grid-oracle.json';
import {computeSplatRayGridOnCPU} from './reference/splat-ray-reference';
import type {SplatReferenceScene} from './reference/splat-reference';

type Dimensions = GPUSplatRayGridProps['dimensions'];
type SceneRow = {
  position: readonly [number, number, number];
  scale: number | readonly [number, number, number];
  rotation?: readonly [number, number, number, number];
  opacity?: number;
  mask?: number;
};

function packScene(sceneRows: SceneRow[]) {
  return {
    positions: new Float32Array(sceneRows.flatMap(row => row.position)),
    scales: new Float32Array(
      sceneRows.flatMap(({scale}) => (typeof scale === 'number' ? [scale, scale, scale] : scale))
    ),
    rotations: new Float32Array(sceneRows.flatMap(row => row.rotation ?? [1, 0, 0, 0])),
    opacities: new Float32Array(sceneRows.map(row => row.opacity ?? 0.75)),
    mask: new Uint32Array(sceneRows.map(row => row.mask ?? 1))
  } satisfies SplatReferenceScene;
}

const UNIT_GRID = {origin: [0, 0, 0], cellSize: 1, supportSigma: 1} as const;

function makeRayGridFixture(
  device: WebGPUDevice,
  scene: ReturnType<typeof packScene>,
  settings: GPUSplatRayGridSettings,
  dimensions: Dimensions,
  pairCapacity: number,
  maximumRowCells?: number,
  includeUnresolvedCount = true
) {
  const fixture = makeSpatialFixture(device);
  const {view, graph} = fixture;
  const rowCount = scene.opacities.length;
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const rotations = view(
    'float32',
    scene.rotations.length ? scene.rotations : new Float32Array(4),
    12
  );
  const parameters = view('float32', getGPUSplatRayGridParameterValues(settings), 8);
  const poisoned = (length: number) => new Uint32Array(length).fill(0xffffffff);
  const offsets = view('uint32', poisoned(cellCount + 1), 4);
  const pairs = view('uint32', poisoned(pairCapacity), 8);
  const status = {
    count: view('uint32', poisoned(1), 4),
    requiredCount: view('uint32', poisoned(1), 8),
    overflow: view('uint32', poisoned(1), 12),
    invalidCount: view('uint32', poisoned(1), 16),
    candidateOverflow: view('uint32', poisoned(1), 20),
    unresolvedCount: includeUnresolvedCount ? view('uint32', poisoned(1), 24) : undefined,
    complete: view('uint32', poisoned(1), 28)
  };
  const mask = view('uint32', scene.mask, 4);
  const opacities = view('float32', scene.opacities, 4);
  graph.add(
    new GPUSplatRayGrid({
      scene: {
        positions: view('float32x3', scene.positions, 4).view,
        scales: view('float32x3', scene.scales, 8).view,
        rotations: graph.createDataView(rotations.view.buffer, {
          format: 'float32x4',
          byteOffset: 12,
          length: rowCount
        }),
        opacities: opacities.view,
        mask: mask.view
      },
      dimensions,
      parameters: parameters.view,
      maximumRowCells,
      output: {
        cellOffsets: offsets.view,
        sceneRows: pairs.view,
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          overflow: status.overflow.view,
          invalidCount: status.invalidCount.view,
          candidateOverflow: status.candidateOverflow.view,
          unresolvedCount: status.unresolvedCount?.view,
          complete: status.complete.view
        }
      }
    })
  );
  return {
    ...fixture,
    parameters,
    mask,
    opacities,
    async run() {
      const gpu = device.handle;
      const errors: Promise<GPUError | null>[] = [];
      const popErrorScope = gpu.popErrorScope.bind(gpu);
      // The graph can pop its own nested scopes before the fixture reads back.
      // Capture those errors as well so an invalid pipeline cannot look like stale output.
      const scopeSpy = vi.spyOn(gpu, 'popErrorScope').mockImplementation(() => {
        const pending = popErrorScope();
        errors.push(pending);
        return pending;
      });
      gpu.pushErrorScope('internal');
      gpu.pushErrorScope('validation');
      try {
        await fixture.run();
      } finally {
        void gpu.popErrorScope();
        void gpu.popErrorScope();
        scopeSpy.mockRestore();
      }
      const messages = (await Promise.all(errors)).flatMap(error => (error ? [error.message] : []));
      expect(messages, messages.join('\n')).toEqual([]);
    },
    async readGrid() {
      const [
        cellOffsets,
        sceneRows,
        counts,
        requiredCounts,
        overflows,
        invalidCounts,
        candidateOverflows,
        unresolvedCounts,
        completes
      ] = await Promise.all([
        readIntegers(offsets.buffer, 4),
        readIntegers(pairs.buffer, 8),
        readIntegers(status.count.buffer, 4),
        readIntegers(status.requiredCount.buffer, 8),
        readIntegers(status.overflow.buffer, 12),
        readIntegers(status.invalidCount.buffer, 16),
        readIntegers(status.candidateOverflow.buffer, 20),
        status.unresolvedCount ? readIntegers(status.unresolvedCount.buffer, 24) : undefined,
        readIntegers(status.complete.buffer, 28)
      ]);
      const count = counts[0];
      return {
        cellOffsets,
        sceneRows: sceneRows.slice(0, count),
        count,
        requiredCount: requiredCounts[0],
        overflow: overflows[0],
        invalidCount: invalidCounts[0],
        candidateOverflow: candidateOverflows[0],
        unresolvedCount: unresolvedCounts?.[0],
        complete: completes[0]
      };
    }
  };
}

type GridReadback = Awaited<ReturnType<ReturnType<typeof makeRayGridFixture>['readGrid']>>;

function expectExactGrid(
  actual: GridReadback,
  reference: ReturnType<typeof computeSplatRayGridOnCPU>,
  label: string,
  {candidateOverflow = 0, unresolvedCount = 0} = {}
): void {
  // All outputs are uint32. Every comparison is exact, with zero tolerance.
  const {cellOffsets, sceneRows, ...status} = actual;
  expect(status, `${label}: ${JSON.stringify(status)}`).toEqual({
    count: reference.count,
    requiredCount: reference.requiredCount,
    overflow: reference.overflow,
    invalidCount: reference.invalidCount,
    candidateOverflow,
    unresolvedCount,
    complete: Number(reference.overflow === 0 && candidateOverflow === 0)
  });
  expect(cellOffsets, `${label} CSR offsets`).toEqual([...reference.cellOffsets]);
  expect(sceneRows, `${label} live CSR rows`).toEqual([
    ...reference.sceneRows.subarray(0, reference.count)
  ]);
}

function cellsForRow({cellOffsets, sceneRows}: GridReadback, row: number): number[] {
  const cells: number[] = [];
  for (let cell = 0; cell < cellOffsets.length - 1; cell++) {
    if (sceneRows.slice(cellOffsets[cell], cellOffsets[cell + 1]).includes(row)) cells.push(cell);
  }
  return cells;
}

function cellIndex(dimensions: Dimensions, column: number, row: number, layer: number): number {
  return column + dimensions[0] * (row + dimensions[1] * layer);
}

it('counts one and 27 isotropic cells and rotates a broad flat disc into the xz plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [8, 7, 9] as const;
  const centre = [3.5, 3.5, 4.5] as const;
  const scene = packScene([
    {position: centre, scale: 0.25},
    {position: centre, scale: 0.75},
    {position: centre, scale: [3, 3, 0.01]},
    {position: centre, scale: [3, 3, 0.01], rotation: [Math.SQRT1_2, Math.SQRT1_2, 0, 0]},
    {position: [10.5, 3.5, 4.5], scale: 0.25},
    {position: [3.5, 3.5, 4.5], scale: -1},
    {position: [NaN, 3.5, 4.5], scale: 1, mask: 0}
  ]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 400);
  try {
    await fixture.run();
    const grid = await fixture.readGrid();
    expectExactGrid(
      grid,
      computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions),
      'discs and isotropic splats'
    );
    // An ellipsoid-intersection test in place of box binning would lose corner cells.
    const cube = [3, 4, 5].flatMap(layer =>
      [2, 3, 4].flatMap(row => [2, 3, 4].map(column => cellIndex(dimensions, column, row, layer)))
    );
    expect(cellsForRow(grid, 0), 'radius 0.25 reaches only its centre cell').toEqual([
      cellIndex(dimensions, 3, 3, 4)
    ]);
    expect(cellsForRow(grid, 1), 'radius 0.75 reaches a 3×3×3 box').toEqual(cube);
    const broadAxis = [0, 1, 2, 3, 4, 5, 6];
    // Using the local variances as scene variances would leave the second disc flat in xy.
    expect(cellsForRow(grid, 2), 'xy disc covers a 7×7 square in z cell 4').toEqual(
      broadAxis.flatMap(row => broadAxis.map(column => cellIndex(dimensions, column, row, 4)))
    );
    expect(cellsForRow(grid, 3), 'xz disc covers a 7×7 square in y cell 3').toEqual(
      broadAxis.flatMap(layer =>
        broadAxis.map(column => cellIndex(dimensions, column, 3, layer + 1))
      )
    );
    expect(cellsForRow(grid, 4), 'off-grid row').toEqual([]);
    expect(grid.invalidCount, 'only the unmasked invalid row is counted').toBe(1);
    const shared = cellIndex(dimensions, 3, 3, 4);
    expect(
      grid.sceneRows.slice(grid.cellOffsets[shared], grid.cellOffsets[shared + 1]),
      'shared cell row order'
    ).toEqual([0, 1, 2, 3]);
  } finally {
    fixture.destroy();
  }
});

it('matches independent NumPy and SciPy cell intersections for oblique clipped boxes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {dimensions, settings} = obliqueOracle as typeof obliqueOracle & {
    dimensions: Dimensions;
    settings: GPUSplatRayGridSettings;
  };
  const scene = {
    positions: new Float32Array(obliqueOracle.positions),
    scales: new Float32Array(obliqueOracle.scales),
    rotations: new Float32Array(obliqueOracle.rotations),
    opacities: new Float32Array([1, 0, 1]),
    mask: new Uint32Array([2, 1, 1])
  };
  const fixture = makeRayGridFixture(device, scene, settings, dimensions, 64);
  try {
    await fixture.run();
    const grid = await fixture.readGrid();
    expectExactGrid(
      grid,
      computeSplatRayGridOnCPU(scene, settings, dimensions),
      'oblique float64 reference'
    );
    expect(grid.cellOffsets, 'oblique CSR offsets from independent cell intersections').toEqual(
      obliqueOracle.cellOffsets
    );
    expect(grid.sceneRows, 'oblique CSR rows include the valid zero-opacity support').toEqual(
      obliqueOracle.sceneRows
    );
  } finally {
    fixture.destroy();
  }
});

it('drops entire over-cap rows and keeps the deterministic pair prefix at one below capacity needed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [7, 6, 5] as const;
  const scene = packScene([
    {position: [5.5, 4.5, 3.5], scale: 0.2},
    {position: [3.5, 3.5, 2.5], scale: 10},
    {position: [2.5, 3.5, 2.5], scale: 0.2},
    {position: [2.5, 3.5, 2.5], scale: 0.75}
  ]);
  const cappedReferenceScene = {...scene, mask: new Uint32Array([1, 0, 1, 1])};
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 28, 27);
  try {
    await fixture.run();
    const grid = await fixture.readGrid();
    expectExactGrid(
      grid,
      computeSplatRayGridOnCPU(cappedReferenceScene, UNIT_GRID, dimensions, {pairCapacity: 28}),
      'per-row and final capacity',
      {candidateOverflow: 1, unresolvedCount: 1}
    );
    expect(grid.requiredCount, '1 + 1 + 27 accepted pairs').toBe(29);
    expect(cellsForRow(grid, 1), 'large row excluded before pair truncation').toEqual([]);
    expect(cellsForRow(grid, 0), 'lower row index survives even in a later cell').toEqual([
      cellIndex(dimensions, 5, 4, 3)
    ]);
    expect(cellsForRow(grid, 3), 'last slot omitted from the last surviving row').toHaveLength(26);
    expect(cellsForRow(grid, 3), 'highest-indexed cell of the last row is dropped').not.toContain(
      cellIndex(dimensions, 3, 4, 3)
    );

    // Same graph, clear both types of loss by masking the oversized and broad rows.
    const revisedMask = new Uint32Array([1, 0, 1, 0]);
    fixture.mask.buffer.write(revisedMask, 4);
    await fixture.run();
    expectExactGrid(
      await fixture.readGrid(),
      computeSplatRayGridOnCPU({...scene, mask: revisedMask}, UNIT_GRID, dimensions),
      'replay clears the two overflow flags and unresolved count'
    );
  } finally {
    fixture.destroy();
  }
});

it('replays after moving the origin by one cell and after changing validity and settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [6, 5, 4] as const;
  const scene = packScene([
    {position: [2.5, 2.5, 2.5], scale: 0.75},
    {position: [3.5, 2.5, 2.5], scale: 0.3},
    {position: [2.5, 2.5, 2.5], scale: 0.3, opacity: 2}
  ]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 300);
  try {
    await fixture.run();
    const initial = await fixture.readGrid();
    expectExactGrid(
      initial,
      computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions),
      'initial origin'
    );
    const shifted = {...UNIT_GRID, origin: [1, 0, 0] as const};
    fixture.parameters.buffer.write(getGPUSplatRayGridParameterValues(shifted), 8);
    await fixture.run();
    const replay = await fixture.readGrid();
    expectExactGrid(replay, computeSplatRayGridOnCPU(scene, shifted, dimensions), 'shifted origin');
    for (let row = 0; row < scene.opacities.length; row++) {
      expect(cellsForRow(replay, row), `scene row ${row} moves one cell toward x=0`).toEqual(
        cellsForRow(initial, row).map(cell => cell - 1)
      );
    }

    const repairedOpacity = new Float32Array([0.75, 0.75, 0.6]);
    fixture.opacities.buffer.write(repairedOpacity, 4);
    const invalidSettings = getGPUSplatRayGridParameterValues(shifted);
    invalidSettings[3] = 0;
    fixture.parameters.buffer.write(invalidSettings, 8);
    await fixture.run();
    const emptyScene = packScene([]);
    expectExactGrid(
      await fixture.readGrid(),
      computeSplatRayGridOnCPU(emptyScene, shifted, dimensions),
      'invalid settings publish empty offsets and clear invalid count',
      {candidateOverflow: 1}
    );

    fixture.parameters.buffer.write(getGPUSplatRayGridParameterValues(shifted), 8);
    await fixture.run();
    expectExactGrid(
      await fixture.readGrid(),
      computeSplatRayGridOnCPU({...scene, opacities: repairedOpacity}, shifted, dimensions),
      'valid settings recover the complete grid'
    );
  } finally {
    fixture.destroy();
  }
});

it('writes all statuses and zero offsets for an empty scene and for zero capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 3] as const;
  for (const {scene, pairCapacity} of [
    {scene: packScene([]), pairCapacity: 16},
    {scene: packScene([{position: [1.5, 1.5, 1.5], scale: 0.75}]), pairCapacity: 0}
  ]) {
    const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, pairCapacity);
    try {
      await fixture.run();
      expectExactGrid(
        await fixture.readGrid(),
        computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions, {pairCapacity}),
        `rows ${scene.opacities.length}, capacity ${pairCapacity}`
      );
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps support strictly inside the last cell when rounded intermediates reach the upper edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const {scene, settings, dimensions, label} of [
    {
      // Exact world-space lower x is -1/4096. Rounding the translated centre first
      // moves it onto the grid's excluded upper face at x=0.
      scene: packScene([{position: [3 / 4096, 0.5, 0.5], scale: 1 / 1024, opacity: 1}]),
      settings: {...UNIT_GRID, origin: [-8192, 0, 0] as const, cellSize: 4096},
      dimensions: [2, 1, 1] as const,
      label: 'translated centre loses the lower-face residual'
    },
    {
      // The exact lower x is 4.5, below 15 times the packed cell size. Dividing
      // 4.5 by 15 first rounds to cellSize and would reject the row.
      scene: packScene([{position: [5, 0.125, 0.125], scale: 0.5, opacity: 1}]),
      settings: {...UNIT_GRID, cellSize: Math.fround(0.3)},
      dimensions: [15, 1, 1] as const,
      label: 'rounded inverse upper-edge check rejects a valid quotient'
    },
    {
      // The lower x is 2^-38 inside the grid. Adding the two face corrections
      // in one word rounds away that difference before comparison with the plane.
      scene: packScene([
        {position: [2 ** -14 - 2 ** -38, 0.5, 0.5], scale: 1.24932861328125, opacity: 1}
      ]),
      settings: {...UNIT_GRID, origin: [-8192, 0, 0] as const, cellSize: 2730.250244140625},
      dimensions: [3, 1, 1] as const,
      label: 'the sum of both face corrections has a significant low part'
    }
  ]) {
    const packed = getGPUSplatRayGridParameterValues(settings);
    const encoded = {
      origin: [packed[0], packed[1], packed[2]] as const,
      cellSize: packed[3],
      supportSigma: packed[4]
    };
    const fixture = makeRayGridFixture(device, scene, settings, dimensions, 1);
    try {
      await fixture.run();
      const result = await fixture.readGrid();
      expectExactGrid(result, computeSplatRayGridOnCPU(scene, encoded, dimensions), label);
      expect(result.cellOffsets, `${label}: last cell is the only populated cell`).toEqual([
        ...new Array<number>(dimensions[0]).fill(0),
        1
      ]);
      expect(result.sceneRows, label).toEqual([0]);
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves packed scale–sigma products on both sides of the exact cell planes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const defaultSupport = getGPUSplatRayGridParameterValues({origin: [0, 0, 0], cellSize: 1})[4];
  for (const {scene, settings, dimensions, pairCapacity, maximumRowCells, offsets, label} of [
    {
      scene: packScene([{position: [2, 0.5, 0.5], scale: Math.fround(1 / 3), opacity: 1}]),
      settings: {...UNIT_GRID, supportSigma: 3},
      dimensions: [1, 1, 1] as const,
      pairCapacity: 1,
      maximumRowCells: undefined,
      offsets: [0, 1],
      label: 'radius just above one reaches the last cell'
    },
    {
      scene: packScene([
        {position: [0, 0.5, 0.5], scale: Math.fround(1 / defaultSupport), opacity: 1}
      ]),
      settings: {origin: [0, 0, 0] as const, cellSize: 1},
      dimensions: [2, 1, 1] as const,
      pairCapacity: 2,
      maximumRowCells: 1,
      offsets: [0, 1, 1],
      label: 'radius just below one keeps the row within its one-cell cap'
    }
  ]) {
    const encoded = {...settings, supportSigma: getGPUSplatRayGridParameterValues(settings)[4]};
    const fixture = makeRayGridFixture(
      device,
      scene,
      settings,
      dimensions,
      pairCapacity,
      maximumRowCells
    );
    try {
      await fixture.run();
      const result = await fixture.readGrid();
      expectExactGrid(result, computeSplatRayGridOnCPU(scene, encoded, dimensions), label);
      expect(result.cellOffsets, label).toEqual(offsets);
      expect(result.sceneRows, label).toEqual([0]);
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps the rotation-axis extent exact at both half-open edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [1, 1, 1] as const;
  const shape = {scale: [1, 0.25, 0.25] as const, rotation: [1, 1, 0, 0] as const, opacity: 1};
  const scene = packScene([
    {...shape, position: [-1, 0.5, 0.5]},
    {...shape, position: [2, 0.5, 0.5]}
  ]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 2);
  try {
    await fixture.run();
    const result = await fixture.readGrid();
    expectExactGrid(
      result,
      computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions),
      'exact x invariant axis'
    );
    expect(result.cellOffsets, 'lower-edge touch is the only cell entry').toEqual([0, 1]);
    expect(result.sceneRows, 'only row 0 touches an included edge').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('bins thin rotated support using exact zero diagonals from unequal squared terms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const thin = 2 ** -20;
  const edgeOffset = 2 ** -34;
  const dimensions = [1, 1, 1] as const;
  // In both rotations, 1² + 7² = 5² + 5². The zero diagonal projects the two thin
  // local scales to an exact radius of `thin` on the tested scene axis. A spurious
  // diagonal from normalized quaternion words leaks the unit local scale onto that axis.
  const scene = packScene([
    {position: [0.5, 0.5, -thin - edgeOffset], scale: [thin, thin, 1], rotation: [1, 5, 5, 7]},
    {position: [0.5, 0.5, -thin + edgeOffset], scale: [thin, thin, 1], rotation: [1, 5, 5, 7]},
    {position: [-thin - edgeOffset, 0.5, 0.5], scale: [1, thin, thin], rotation: [1, 7, 5, 5]},
    {position: [-thin + edgeOffset, 0.5, 0.5], scale: [1, thin, thin], rotation: [1, 7, 5, 5]}
  ]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 4);
  try {
    await fixture.run();
    const grid = await fixture.readGrid();
    expectExactGrid(
      grid,
      computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions),
      'thin rotated support'
    );
    expect(grid.cellOffsets).toEqual([0, 2]);
    expect(grid.sceneRows, 'only the two support boxes that reach the included edge').toEqual([
      1, 3
    ]);
  } finally {
    fixture.destroy();
  }
});

it('publishes more than one workgroup of live pairs and skips 256 zero counts on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [1, 1, 1] as const;
  const rowCount = 257;
  const scene = packScene(
    Array.from({length: rowCount}, () => ({position: [0.5, 0.5, 0.5], scale: 0.25, opacity: 1}))
  );
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, rowCount);
  try {
    await fixture.run();
    const result = await fixture.readGrid();
    expectExactGrid(
      result,
      computeSplatRayGridOnCPU(scene, UNIT_GRID, dimensions),
      '257 live pairs'
    );
    expect(result.cellOffsets, 'all 257 pairs are live').toEqual([0, 257]);
    expect(result.sceneRows, 'stable row order across the workgroup boundary').toEqual(
      Array.from({length: rowCount}, (_, row) => row)
    );
    const lastRowMask = new Uint32Array(rowCount);
    lastRowMask[rowCount - 1] = 1;
    fixture.mask.buffer.write(lastRowMask, 4);
    await fixture.run();
    const replay = await fixture.readGrid();
    expectExactGrid(
      replay,
      computeSplatRayGridOnCPU({...scene, mask: lastRowMask}, UNIT_GRID, dimensions),
      '257-row replay'
    );
    expect(replay.cellOffsets, 'only the last pair is live after masking').toEqual([0, 1]);
    expect(replay.sceneRows, 'row lookup skips 256 zero-count rows').toEqual([256]);
  } finally {
    fixture.destroy();
  }
});

it('keeps row loss and invalid input separate from a provably zero pair demand on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = packScene([
    {position: [0.5, 0.5, 0.5], scale: 0.25},
    {position: [0.5, 0.5, 0.5], scale: -1},
    {position: [0.5, 0.5, 0.5], scale: -1, mask: 0}
  ]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, [1, 1, 1], 0, 0);
  try {
    for (const hasActiveRows of [true, false]) {
      if (!hasActiveRows) fixture.mask.buffer.write(new Uint32Array(3), 4);
      await fixture.run();
      expect(await fixture.readGrid()).toEqual({
        cellOffsets: [0, 0],
        sceneRows: [],
        count: 0,
        requiredCount: 0,
        overflow: 0,
        invalidCount: Number(hasActiveRows),
        candidateOverflow: Number(hasActiveRows),
        unresolvedCount: Number(hasActiveRows),
        complete: Number(!hasActiveRows)
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('reports per-row candidate loss alone and clears it on replay without an unresolved-count output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [2, 1, 1] as const;
  const scene = packScene([{position: [1, 0.5, 0.5], scale: 0.75, opacity: 1}]);
  const fixture = makeRayGridFixture(device, scene, UNIT_GRID, dimensions, 2, 1, false);
  const emptyGrid = {
    cellOffsets: [0, 0, 0],
    sceneRows: [],
    count: 0,
    requiredCount: 0,
    overflow: 0,
    invalidCount: 0,
    unresolvedCount: undefined
  };
  try {
    await fixture.run();
    // An implementation that couples candidate loss to final capacity would certify this grid.
    expect(await fixture.readGrid(), 'only the per-row limit prevented listing both cells').toEqual(
      {...emptyGrid, candidateOverflow: 1, complete: 0}
    );
    fixture.mask.buffer.write(new Uint32Array([0]), 4);
    await fixture.run();
    expect(await fixture.readGrid(), 'masked replay clears the internal diagnostic').toEqual({
      ...emptyGrid,
      candidateOverflow: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('forms representable support without squaring extremely large or small scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const ordinaryDimensions = [4, 3, 2] as const;
  const smallCell = 2 ** -127;
  const smallestNormalScale = 2 ** -126;
  for (const {scene, settings, dimensions, pairCapacity, expectedCells, label} of [
    {
      scene: packScene([
        {position: [2.5 * smallCell, 1.5 * smallCell, 0.5 * smallCell], scale: 0.25 * smallCell}
      ]),
      settings: {...UNIT_GRID, cellSize: smallCell},
      dimensions: ordinaryDimensions,
      pairCapacity: 8,
      expectedCells: [cellIndex(ordinaryDimensions, 2, 1, 0)],
      label: 'subnormal cell size, centre components and scales'
    },
    {
      scene: packScene([{position: [2.5, 1.5, 0.5], scale: 2 ** 126}]),
      settings: {...UNIT_GRID, supportSigma: 2 ** -128},
      dimensions: ordinaryDimensions,
      pairCapacity: 8,
      expectedCells: [cellIndex(ordinaryDimensions, 2, 1, 0)],
      label: 'huge scale and subnormal sigma with a radius of 0.25 cell'
    },
    {
      // About z, the weighted x/y terms are 0.6s and 0.8s even though all s are
      // normal. The exact x/y norm is s, so sigma*s=1 reaches all nine cells.
      scene: packScene([
        {
          position: [1.5, 1.5, 0.5],
          scale: [smallestNormalScale, smallestNormalScale, 2 * smallestNormalScale],
          rotation: [1, 0, 0, 2],
          opacity: 1
        }
      ]),
      settings: {...UNIT_GRID, supportSigma: 2 ** 126},
      dimensions: [3, 3, 1] as const,
      pairCapacity: 9,
      expectedCells: [0, 1, 2, 3, 4, 5, 6, 7, 8],
      label: 'rotated normal scales with subnormal weighted components'
    }
  ]) {
    const fixture = makeRayGridFixture(device, scene, settings, dimensions, pairCapacity);
    try {
      await fixture.run();
      const grid = await fixture.readGrid();
      expectExactGrid(grid, computeSplatRayGridOnCPU(scene, settings, dimensions), label);
      expect(cellsForRow(grid, 0), label).toEqual(expectedCells);
    } finally {
      fixture.destroy();
    }
  }
});
