// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUDelaunayTessellation} from '../../../../src/analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {
  getGPUTINGridParameterValues,
  GPUTINGrid,
  GPUTINGridOperation
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/tin-grid/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  computeTinGridOracle,
  MALFORMED_POSITIONS,
  MALFORMED_TRIANGLES,
  MALFORMED_VALUES,
  PIECEWISE_EXPECTED,
  PIECEWISE_VALUES,
  PLANE_EXPECTED,
  PLANE_VALUES,
  ROUNDED_HULL_GRID,
  ROUNDED_HULL_POSITIONS,
  SINGLE_TRIANGLE_EXPECTED,
  SLENDER_GRID,
  SLENDER_POSITIONS,
  SLENDER_VALUES,
  TIN_GRID,
  TIN_POSITIONS,
  TIN_TRIANGLES
} from './tin-grid-oracle';

type SourceStatus = {
  count: number;
  requiredCount: number;
  overflow: number;
  invalidCount: number;
  converged: number;
  iterationLimitReached: number;
  approximation: number;
  candidateOverflow: number;
  unresolvedCount: number;
};
type Result = {
  values: number[];
  validity: number[];
  complete: number;
  inputIncomplete: number;
  invalidCount: number;
  unresolvedCount: number;
};
type TinFrame = {
  grid: GPURasterMetadata;
  points: Float32Array;
  values: Float32Array;
  triangles: Uint32Array;
  count?: number;
  tessellate?: boolean;
};

async function withTinGrid(
  frame: TinFrame,
  check: (
    run: (updates?: {
      values?: Float32Array;
      parameters?: Float32Array;
      sourceStatus?: Partial<SourceStatus>;
    }) => Promise<Result>
  ) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  const allocate = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x3'>(
    id: string,
    format: Format,
    length: number,
    wordsPerRow: number,
    offsetWords = 0,
    initial?: Float32Array | Uint32Array
  ) => {
    const buffer = createOutputBuffer(device, offsetWords + length * wordsPerRow);
    buffers.push(buffer);
    if (initial?.length) buffer.write(initial, offsetWords * 4);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {format, length, byteOffset: offsetWords * 4})
    };
  };
  try {
    const {grid, points, values, triangles, count = 0} = frame;
    const cells = grid.width * grid.height;
    // Nonzero packed offsets exercise scalar components rather than vec3 storage strides.
    const position = allocate('points', 'float32x2', points.length / 2, 2, 2, points);
    const value = allocate('source-values', 'float32', values.length, 1, 1, values);
    const triangle = allocate('triangles', 'uint32x3', triangles.length / 3, 3, 1, triangles);
    const parameters = getGPUTINGridParameterValues(grid);
    const parametersPort = allocate('parameters', 'float32', parameters.length, 1, 1, parameters);
    const inputScalar = (name: string, word: number) =>
      allocate(`source-${name}`, 'uint32', 1, 1, 1, Uint32Array.of(word));
    const source = {
      count: inputScalar('count', count),
      requiredCount: inputScalar('required-count', count),
      overflow: inputScalar('overflow', 0),
      invalidCount: inputScalar('invalid-count', 0),
      converged: inputScalar('converged', 1),
      iterationLimitReached: inputScalar('iteration-limit-reached', 0),
      approximation: inputScalar('approximation', 0),
      candidateOverflow: inputScalar('candidate-overflow', 0),
      unresolvedCount: inputScalar('unresolved-count', 0)
    };
    const triangulation = {
      triangles: triangle.view,
      status: {
        count: source.count.view,
        requiredCount: source.requiredCount.view,
        overflow: source.overflow.view,
        invalidCount: source.invalidCount.view,
        converged: source.converged.view,
        iterationLimitReached: source.iterationLimitReached.view,
        approximation: source.approximation.view
      }
    };
    if (frame.tessellate) {
      graph.add(new GPUDelaunayTessellation({positions: position.view, output: triangulation}));
    }
    const outValues = allocate('values', 'float32', cells, 1);
    const validity = allocate('validity', 'uint32', cells, 1);
    const complete = allocate('complete', 'uint32', 1, 1);
    const inputIncomplete = allocate('input-incomplete', 'uint32', 1, 1);
    const invalidCount = allocate('invalid-count', 'uint32', 1, 1);
    const unresolvedCount = allocate('unresolved-count', 'uint32', 1, 1);
    const contributor = new GPUTINGrid({
      grid,
      triangulation: frame.tessellate
        ? triangulation
        : {
            ...triangulation,
            status: {
              ...triangulation.status,
              candidateOverflow: source.candidateOverflow.view,
              unresolvedCount: source.unresolvedCount.view
            }
          },
      parameters: parametersPort.view,
      positions: position.view,
      values: value.view,
      output: {
        values: outValues.view,
        validity: validity.view,
        status: {
          complete: complete.view,
          inputIncomplete: inputIncomplete.view,
          invalidCount: invalidCount.view,
          unresolvedCount: unresolvedCount.view
        }
      }
    });
    graph.add(contributor);
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    await check(async (updates = {}) => {
      if (updates.values) value.buffer.write(updates.values, 4);
      if (updates.parameters) parametersPort.buffer.write(updates.parameters, 4);
      for (const name of Object.keys(source) as (keyof SourceStatus)[]) {
        const word = updates.sourceStatus?.[name];
        if (word !== undefined) source[name].buffer.write(Uint32Array.of(word), 4);
      }
      submitGraph(device, compiledGraph);
      const [
        resultValues,
        resultValidity,
        [resultComplete],
        [resultIncomplete],
        [rejected],
        [unresolved]
      ] = await Promise.all([
        readFloat32(outValues.buffer),
        readUint32(validity.buffer),
        readUint32(complete.buffer),
        readUint32(inputIncomplete.buffer),
        readUint32(invalidCount.buffer),
        readUint32(unresolvedCount.buffer)
      ]);
      return {
        values: resultValues,
        validity: resultValidity,
        complete: resultComplete,
        inputIncomplete: resultIncomplete,
        invalidCount: rejected,
        unresolvedCount: unresolved
      };
    });
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectRaster(
  actual: Result,
  expected: readonly (number | null)[],
  status: Partial<Omit<Result, 'values' | 'validity'>> = {}
): void {
  expect(actual.complete).toBe(status.complete ?? 1);
  expect(actual.inputIncomplete).toBe(status.inputIncomplete ?? 0);
  expect(actual.invalidCount).toBe(status.invalidCount ?? 0);
  expect(actual.unresolvedCount).toBe(status.unresolvedCount ?? 0);
  expect(actual.validity).toEqual(expected.map(item => Number(item !== null)));
  expect(actual.values).toHaveLength(expected.length);
  for (const [cell, value] of expected.entries()) {
    if (value === null) {
      expect(actual.values[cell], `cell ${cell}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual.values[cell]), `cell ${cell}`).toBe(true);
      expect(Math.abs(actual.values[cell] - value), `cell ${cell}`).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(value))
      );
    }
  }
}

it('samples live Delaunay triangles with source-row values and a north-up area affine', async () => {
  // Eight slots for two live triangles; poison any row the tessellator does not overwrite.
  const triangles = new Uint32Array(24).fill(0xffffffff);
  await withTinGrid(
    {
      grid: TIN_GRID,
      points: TIN_POSITIONS,
      values: PLANE_VALUES,
      triangles,
      tessellate: true
    },
    async run => {
      const plane = computeTinGridOracle(TIN_GRID, TIN_POSITIONS, PLANE_VALUES, TIN_TRIANGLES, 2);
      expect(plane.values).toEqual(PLANE_EXPECTED);
      expectRaster(await run(), plane.values);
      const piecewise = computeTinGridOracle(
        TIN_GRID,
        TIN_POSITIONS,
        PIECEWISE_VALUES,
        TIN_TRIANGLES,
        2
      );
      expect(piecewise.values).toEqual(PIECEWISE_EXPECTED);
      expectRaster(await run({values: PIECEWISE_VALUES}), piecewise.values);
    }
  );
});

it('skips unusable triangles, overwrites on replay and never samples the spare tail', async () => {
  const missing = PLANE_EXPECTED.map(() => null);
  await withTinGrid(
    {
      grid: TIN_GRID,
      points: MALFORMED_POSITIONS,
      values: MALFORMED_VALUES,
      triangles: MALFORMED_TRIANGLES,
      count: 7
    },
    async run => {
      const oracle = computeTinGridOracle(
        TIN_GRID,
        MALFORMED_POSITIONS,
        MALFORMED_VALUES,
        MALFORMED_TRIANGLES,
        7
      );
      expect(oracle.values).toEqual(SINGLE_TRIANGLE_EXPECTED);
      expectRaster(await run(), oracle.values, {complete: 0, invalidCount: oracle.invalidCount});

      const oneTriangle = {count: 1, requiredCount: 1};
      expectRaster(await run({sourceStatus: oneTriangle}), oracle.values);
      for (const [badStatus, repairedStatus] of [
        [{requiredCount: 2}, {requiredCount: 1}],
        [{overflow: 1}, {overflow: 0}],
        [{count: 9, requiredCount: 9}, oneTriangle],
        [{invalidCount: 1}, {invalidCount: 0}],
        [{converged: 0}, {converged: 1}],
        [{iterationLimitReached: 1}, {iterationLimitReached: 0}],
        [{approximation: 1}, {approximation: 0}],
        [{candidateOverflow: 1}, {candidateOverflow: 0}],
        [{unresolvedCount: 1}, {unresolvedCount: 0}]
      ] as const) {
        expectRaster(await run({sourceStatus: badStatus}), missing, {
          complete: 0,
          inputIncomplete: 1
        });
        expectRaster(await run({sourceStatus: repairedStatus}), oracle.values);
      }
      const movedGrid = {...TIN_GRID, affine: [1, 0.25, 0.375, 0.5, -1, 3.25] as const};
      expectRaster(
        await run({parameters: getGPUTINGridParameterValues(movedGrid)}),
        computeTinGridOracle(
          movedGrid,
          MALFORMED_POSITIONS,
          MALFORMED_VALUES,
          MALFORMED_TRIANGLES,
          1
        ).values
      );
      const singular = getGPUTINGridParameterValues(TIN_GRID);
      singular[5] = 0;
      expectRaster(await run({parameters: singular}), missing, {
        complete: 0,
        unresolvedCount: missing.length
      });
      expectRaster(
        await run({
          parameters: getGPUTINGridParameterValues(TIN_GRID),
          sourceStatus: {count: 0, requiredCount: 0}
        }),
        missing
      );
    }
  );
});

it('remaps Morton-sorted leaves back to reversed source triangle rows', async () => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [-3, 0, 3.5, 3, 1, 0.5],
    pixelInterpretation: 'point'
  };
  const triangles = Uint32Array.of(...TIN_TRIANGLES.slice(3), ...TIN_TRIANGLES.slice(0, 3));
  // Centers (3.5, 0.5) and (0.5, 3.5) lie outside the opposite triangles' bounding boxes.
  const oracle = computeTinGridOracle(grid, TIN_POSITIONS, PIECEWISE_VALUES, triangles, 2);
  expect(oracle.values).toEqual([6, 9]);
  await withTinGrid(
    {
      grid,
      points: TIN_POSITIONS,
      values: PIECEWISE_VALUES,
      triangles,
      count: 2
    },
    async run => {
      expectRaster(await run(), oracle.values);
    }
  );
});

it('uses the same triangle and band contract in a named graph operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = SLENDER_GRID;
  const triangles = Uint32Array.of(0, 1, 2);
  for (const sourceComplete of [1, 0]) {
    const operation = new GPUTINGridOperation({
      grid,
      parameters: 'parameters',
      positions: 'sites',
      values: 'heights',
      triangulation: {
        triangles: 'triangles',
        status: {
          count: 'count',
          requiredCount: 'required',
          overflow: 'overflow',
          complete: 'source-complete'
        }
      },
      output: {
        values: 'values',
        validity: 'validity',
        status: {
          complete: 'complete',
          inputIncomplete: 'input-incomplete',
          invalidCount: 'invalid',
          unresolvedCount: 'unresolved'
        }
      }
    });
    try {
      const result = await runOperationGraph(device, {
        inputs: {
          parameters: {format: 'float32', values: getGPUTINGridParameterValues(grid)},
          sites: {format: 'float32x2', values: SLENDER_POSITIONS},
          heights: {format: 'float32', values: SLENDER_VALUES},
          triangles: {format: 'uint32x3', values: triangles},
          count: {format: 'uint32', values: Uint32Array.of(1)},
          required: {format: 'uint32', values: Uint32Array.of(1)},
          overflow: {format: 'uint32', values: Uint32Array.of(0)},
          'source-complete': {format: 'uint32', values: Uint32Array.of(sourceComplete)}
        },
        operations: [operation],
        outputs: ['values', 'validity', 'complete', 'input-incomplete', 'invalid', 'unresolved']
      });
      const expected = sourceComplete
        ? computeTinGridOracle(grid, SLENDER_POSITIONS, SLENDER_VALUES, triangles, 1).values
        : [null, null];
      expectRaster(
        {
          values: Array.from(result['values']),
          validity: Array.from(result['validity']),
          complete: result['complete'][0],
          inputIncomplete: result['input-incomplete'][0],
          invalidCount: result['invalid'][0],
          unresolvedCount: result['unresolved'][0]
        },
        expected,
        {complete: sourceComplete, inputIncomplete: 1 - sourceComplete}
      );
    } finally {
      operation.destroy();
    }
  }
});

it('retains the unit column term after cancellation in the original affine', async () => {
  const translation = 2 ** 24;
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1, translation, -translation, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const expected = computeTinGridOracle(grid, TIN_POSITIONS, PIECEWISE_VALUES, TIN_TRIANGLES, 2);
  expect(expected.values).toEqual([null, null, 3, 0]);
  await withTinGrid(
    {
      grid,
      points: TIN_POSITIONS,
      values: PIECEWISE_VALUES,
      triangles: TIN_TRIANGLES,
      count: 2
    },
    async run => {
      expectRaster(await run(), expected.values);
    }
  );
});

it('certifies the correct side of a hull edge when opposite centers round to that edge', async () => {
  const grid = ROUNDED_HULL_GRID;
  const points = ROUNDED_HULL_POSITIONS;
  const values = Float32Array.of(3, 3, 3);
  const triangles = Uint32Array.of(0, 1, 2);
  const interior = {...grid, affine: [-1 / 32, 0, 1_000_000, 0, 1, 0] as const};
  await withTinGrid({grid, points, values, triangles, count: 1}, async run => {
    expectRaster(await run(), [null]);
    expectRaster(await run({parameters: getGPUTINGridParameterValues(interior)}), [3]);
  });
});

it('classifies an inexact cell outside an oblique edge that crosses its adjacent-float bounds', async () => {
  const grid = {
    ...ROUNDED_HULL_GRID,
    affine: [3 / 64, 0, 999_999.75, 0, 15 / 16, 0] as const
  };
  const points = Float32Array.of(999_999, 0, 1_000_000, 0, 999_999, 2);
  const values = Float32Array.of(3, 3, 3);
  const triangles = Uint32Array.of(0, 1, 2);
  // y = 0.46875 puts the edge at x = 999999.765625, inside the one-ULP enclosure.
  expect(computeTinGridOracle(grid, points, values, triangles, 1).values).toEqual([null]);
  await withTinGrid({grid, points, values, triangles, count: 1}, async run => {
    expectRaster(await run(), [null]);
  });
});

it('recovers a plane from affine centers between float32 coordinates at a projected origin', async () => {
  const origin = 524_288;
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [1 / 16, 0, origin, 0, 1 / 16, 0],
    pixelInterpretation: 'area'
  };
  const points = Float32Array.of(origin, 0, origin + 1 / 8, 0, origin, 1 / 8);
  const values = Float32Array.of(0, 2, 0);
  const triangles = Uint32Array.of(0, 1, 2);
  const oracle = computeTinGridOracle(grid, points, values, triangles, 1);
  // z = 16 * (x - origin). The second center is on the sloping hull edge.
  expect(oracle.values).toEqual([0.5, 1.5]);
  await withTinGrid({grid, points, values, triangles, count: 1}, async run => {
    const result = await run();
    expectRaster(result, oracle.values);
    expect(result.values[0]).toBe(0.5);
  });
});

it('covers an inexact affine center on a shared diagonal in either triangle order', async () => {
  const origin = 524_288;
  const farEdge = origin + 1 / 8;
  const grid: GPURasterMetadata = {
    width: 1,
    height: 1,
    affine: [1 / 16, 0, origin, 0, 1 / 16, origin],
    pixelInterpretation: 'area'
  };
  const points = Float32Array.of(
    origin,
    origin,
    farEdge,
    origin,
    farEdge,
    farEdge,
    origin,
    farEdge
  );
  const values = Float32Array.of(2, 100, 10, -50);
  // Both triangles have identical bounds and thus equal Morton keys. Stable sorting
  // preserves the order presented here. Each triangle must accept the same diagonal point.
  for (const triangles of [Uint32Array.of(0, 1, 2, 0, 2, 3), Uint32Array.of(0, 2, 3, 0, 1, 2)]) {
    const oracle = computeTinGridOracle(grid, points, values, triangles, 2);
    expect(oracle.values).toEqual([4]);
    await withTinGrid({grid, points, values, triangles, count: 2}, async run => {
      expectRaster(await run(), oracle.values);
    });
  }
});

it('preserves tiny exact site and edge values next to an extreme height', async () => {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [0.5, 0, 0, 0, 0.5, 0],
    pixelInterpretation: 'point'
  };
  const points = Float32Array.of(0, 0, 1, 0, 0, 1);
  const tiny = 2 ** -40;
  const large = 2 ** 127;
  const values = Float32Array.of(tiny, large, 0);
  const triangles = Uint32Array.of(0, 1, 2);
  await withTinGrid({grid, points, values, triangles, count: 1}, async run => {
    const result = await run();
    expectRaster(result, [tiny, null, tiny / 2, large / 2], {complete: 0, unresolvedCount: 1});
    expect(result.values[0]).toBe(tiny);
    expect(result.values[2]).toBe(tiny / 2);
    expect(result.values[3]).toBe(large / 2);
  });
});

it('publishes a complete no-data band with zero sites and zero triangle slots', async () => {
  const points = new Float32Array(0);
  const triangles = new Uint32Array(0);
  const values = new Float32Array(0);
  const expected = computeTinGridOracle(TIN_GRID, points, values, triangles, 0);
  await withTinGrid({grid: TIN_GRID, points, values, triangles}, async run => {
    expectRaster(await run(), expected.values);
  });
});
