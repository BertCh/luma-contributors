// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {cellToBoundary, cellToLatLng, latLngToCell} from 'h3-js';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUH3ToRaster,
  GPURasterToH3,
  getGPURasterCellExchangeParameterValues
} from '../../../src/gpu-spatial-analysis/raster-cell-exchange/index';
import {createRasterWinnerPublicationNode} from '../../../src/gpu-spatial-analysis/raster-cell-exchange/publish-raster-winner-rows';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import fixture from './projected-h3-fixture.json';
import {
  cellWords,
  projectedCell,
  projectedGrid,
  projectedOrigin,
  rectangle,
  shearedPointGrid,
  spatialContext
} from './raster-cell-exchange-fixtures';
import {
  aggregatePolygon,
  burnPolygonRows,
  sampleCenter,
  toWorld,
  type Position
} from './raster-cell-exchange-reference';

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  let compiled: Awaited<ReturnType<typeof graph.compileAsync>> | undefined;
  const buffers: Buffer[] = [];
  let identifier = 0;
  const input = <Format extends 'float32' | 'float32x2' | 'sint32' | 'uint32' | 'uint32x2'>(
    format: Format,
    values: Float32Array | Int32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, `input-${identifier++}`, buffer, format)};
  };
  const output = <Format extends 'float32' | 'uint32'>(format: Format, count = 1) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `output-${identifier++}`, buffer, format, count)
    };
  };
  const geometry = (
    rings: readonly (readonly Position[])[],
    keys: readonly string[],
    wordOrder: 'little-endian' | 'high-low' = 'little-endian'
  ) => {
    const boundaryStride = 11;
    const vertices = new Float32Array(rings.length * boundaryStride * 2).fill(NaN);
    for (const [index, ring] of rings.entries()) {
      vertices.set(ring.flat(), index * boundaryStride * 2);
    }
    return {
      wordOrder,
      boundaryStride,
      cells: input('uint32x2', cellWords(keys, wordOrder)).view,
      boundaryCounts: input(
        'uint32',
        Uint32Array.from(rings, ring => ring.length)
      ).view,
      boundaries: input('float32x2', vertices).view
    };
  };
  const forwardOutput = (rows: number) => {
    const mean = output('float32', rows);
    const cellArea = output('float32', rows);
    const coveredArea = output('float32', rows);
    const validArea = output('float32', rows);
    const validity = output('uint32', rows);
    const complete = output('uint32');
    const candidateOverflow = output('uint32');
    const indexedOverflow = output('uint32');
    const tupleOverflow = output('uint32');
    const approximation = output('uint32');
    const unresolvedCount = output('uint32');
    return {
      mean,
      cellArea,
      coveredArea,
      validArea,
      validity,
      complete,
      candidateOverflow,
      indexedOverflow,
      tupleOverflow,
      approximation,
      unresolvedCount,
      output: {
        mean: mean.view,
        cellArea: cellArea.view,
        coveredArea: coveredArea.view,
        validArea: validArea.view,
        validity: validity.view,
        status: {
          complete: complete.view,
          candidateOverflow: candidateOverflow.view,
          approximation: approximation.view,
          unresolvedCount: unresolvedCount.view
        },
        coverage: {status: {candidateOverflow: indexedOverflow.view, overflow: tupleOverflow.view}}
      }
    };
  };
  const reverseOutput = (pixels: number) => {
    const values = output('float32', pixels);
    const validity = output('uint32', pixels);
    const cellRows = output('uint32', pixels);
    const complete = output('uint32');
    const candidateOverflow = output('uint32');
    const unresolvedCount = output('uint32');
    return {
      values,
      validity,
      cellRows,
      complete,
      candidateOverflow,
      unresolvedCount,
      output: {
        values: values.view,
        validity: validity.view,
        cellRows: cellRows.view,
        status: {
          complete: complete.view,
          candidateOverflow: candidateOverflow.view,
          unresolvedCount: unresolvedCount.view
        }
      }
    };
  };
  return {
    graph,
    input,
    output,
    geometry,
    forwardOutput,
    reverseOutput,
    compile: async () => {
      compiled = await graph.compileAsync();
      return compiled;
    },
    destroy: () => {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

async function withFixture(
  device: Device,
  exercise: (rig: ReturnType<typeof createFixture>) => Promise<void>
): Promise<void> {
  const rig = createFixture(device);
  try {
    await exercise(rig);
  } finally {
    rig.destroy();
  }
}

function expectFloat(actual: number, expected: number, absoluteTolerance = 0): void {
  if (Number.isNaN(expected)) expect(actual).toBeNaN();
  else expect(Math.abs(actual - expected)).toBeLessThanOrEqual(absoluteTolerance);
}

it('matches the fixed exactextract comparison polygon and conserves a constant band on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const [columnX, rowX, originX, columnY, rowY, originY] = projectedGrid.affine;
    const grid: GPURasterMetadata = {
      ...projectedGrid,
      affine: [
        columnX,
        rowX,
        originX + projectedOrigin[0],
        columnY,
        rowY,
        originY + projectedOrigin[1]
      ]
    };
    const parameters = rig.input(
      'float32',
      getGPURasterCellExchangeParameterValues(grid, projectedOrigin)
    );
    const raster = rig.input('float32', Float32Array.from(fixture.values));
    const bandValidity = rig.input('uint32', Uint32Array.from(fixture.validity));
    const smallCell = latLngToCell(37.35, -121.95, 9);
    const project = ([latitude, longitude]: number[]): Position => {
      const radius = 6378137;
      return [
        Math.fround((radius * longitude * Math.PI) / 180 - projectedOrigin[0]),
        Math.fround(
          radius * Math.log(Math.tan(Math.PI / 4 + (latitude * Math.PI) / 360)) - projectedOrigin[1]
        )
      ];
    };
    const smallCenter = project(cellToLatLng(smallCell));
    const smallPolygon = cellToBoundary(smallCell).map(project);
    // Explicit closure and NaN padding exercise the published H3 boundary slot convention.
    const geometry = rig.geometry(
      [[...projectedCell, projectedCell[0]], smallPolygon],
      [fixture.cell, smallCell]
    );
    const forward = rig.forwardOutput(2);
    const reverse = rig.reverseOutput(grid.width * grid.height);
    rig.graph.add(
      new GPURasterToH3({
        id: 'projected-forward',
        grid,
        spatialContext,
        geometry,
        parameters: parameters.view,
        input: {
          id: 'band',
          format: 'float32',
          storage: {kind: 'buffer', values: raster.view},
          validity: bandValidity.view
        },
        centerSampling: {
          positions: rig.input('float32x2', Float32Array.of(NaN, NaN, ...smallCenter)).view,
          mask: rig.input('uint32', Uint32Array.of(0, 1)).view
        },
        tupleCapacity: 16,
        output: forward.output
      })
    );
    rig.graph.add(
      new GPUH3ToRaster({
        id: 'projected-reverse',
        grid,
        spatialContext,
        geometry,
        parameters: parameters.view,
        values: forward.mean.view,
        mask: forward.validity.view,
        inputComplete: forward.complete.view,
        crossingCapacity: 16,
        output: reverse.output
      })
    );
    const compiled = await rig.compile();
    submitGraph(device, compiled);
    const reference = aggregatePolygon(
      projectedGrid,
      projectedCell,
      fixture.values,
      fixture.validity
    );
    const [coarseMean, centerValue] = await readFloat32(forward.mean.buffer);
    expectFloat(coarseMean, fixture.expected.mean, 2e-4);
    expectFloat(
      centerValue,
      sampleCenter(projectedGrid, smallCenter, fixture.values, fixture.validity)
    );
    for (const field of ['cellArea', 'coveredArea', 'validArea'] as const) {
      const [coarseArea, sampledArea] = await readFloat32(forward[field].buffer);
      expectFloat(coarseArea, reference[field], 1280);
      expect(sampledArea).toBeNaN();
    }
    expect(await readUint32(forward.validity.buffer)).toEqual([1, 1]);
    expect(await readUint32(forward.complete.buffer)).toEqual([1]);
    expect(await readUint32(forward.candidateOverflow.buffer)).toEqual([0]);
    expect(await readUint32(forward.tupleOverflow.buffer)).toEqual([0]);
    expect(await readUint32(forward.approximation.buffer)).toEqual([1]);

    const constant = 13;
    raster.buffer.write(new Float32Array(9).fill(constant));
    bandValidity.buffer.write(new Uint32Array(9).fill(1));
    submitGraph(device, compiled);
    expect(await readFloat32(forward.mean.buffer)).toEqual([constant, constant]);
    const [coveredArea] = await readFloat32(forward.coveredArea.buffer);
    const [validArea] = await readFloat32(forward.validArea.buffer);
    expectFloat(coveredArea, reference.coveredArea, 1280);
    expectFloat(validArea * constant, reference.coveredArea * constant, 1280 * constant);
    const expectedBurn = burnPolygonRows(
      projectedGrid,
      [projectedCell, smallPolygon],
      [constant, constant],
      [1, 1]
    );
    expect(expectedBurn.validity).toContain(1);
    expect(await readUint32(reverse.cellRows.buffer)).toEqual(expectedBurn.cellRows);
    expect(await readUint32(reverse.validity.buffer)).toEqual(expectedBurn.validity);
    expect(await readFloat32(reverse.values.buffer)).toEqual(expectedBurn.values);
    expect(await readUint32(reverse.complete.buffer)).toEqual([1]);
    expect(await readUint32(reverse.candidateOverflow.buffer)).toEqual([0]);
  });
});

it.each([
  {
    name: 'complete',
    candidateCapacity: 36,
    tupleCapacity: 12,
    candidateOverflow: 0,
    tupleOverflow: 0
  },
  {
    name: 'tuple overflow',
    candidateCapacity: 36,
    tupleCapacity: 1,
    candidateOverflow: 0,
    tupleOverflow: 1
  },
  {
    name: 'candidate exhaustion',
    candidateCapacity: 0,
    tupleCapacity: 12,
    candidateOverflow: 1,
    tupleOverflow: 0
  }
])('keeps sampled original rows independent of $name', async scenario => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid = shearedPointGrid;
    const parameters = rig.input('float32', getGPURasterCellExchangeParameterValues(grid));
    const source = Int32Array.of(2, 10, 6, 18, 34, 66);
    const bandMask = [1, 1, 1, 0, 1, 1];
    // Row 3 repeats a valid center with an invalid key; row 4 samples a masked pixel.
    const centers = [
      [0, 0],
      [1, 1],
      [3, 1],
      [1, 1],
      [0.5, 1.5],
      [0, 0],
      [1.125, 0.5]
    ] as const;
    const positions = centers.map(center => toWorld(grid, center));
    const polygon = rectangle(grid, -0.5, 0.25, 1.25, 1.25);
    const outside = rectangle(grid, 4, 4, 5, 5);
    const geometry = rig.geometry(
      [polygon, [], [], polygon, [], outside, []],
      [
        fixture.cell,
        '8928308280fffff',
        '8928308280fffff',
        '0',
        '8928308280fffff',
        fixture.cell,
        fixture.cell
      ],
      'high-low'
    );
    const output = rig.forwardOutput(7);
    const raw = rig.input('sint32', source);
    const mask = rig.input('uint32', Uint32Array.from(bandMask));
    const centerMask = rig.input('uint32', Uint32Array.of(0, 1, 1, 1, 1, 0, 1));
    rig.graph.add(
      new GPURasterToH3({
        grid,
        spatialContext,
        geometry,
        parameters: parameters.view,
        input: {
          id: 'calibrated',
          format: 'sint32',
          storage: {kind: 'buffer', values: raw.view},
          validity: mask.view,
          noDataValue: 10,
          scale: 2,
          offset: -4
        },
        centerSampling: {
          positions: rig.input('float32x2', Float32Array.from(positions.flat())).view,
          mask: centerMask.view
        },
        tupleCapacity: scenario.tupleCapacity,
        candidateCapacity: scenario.candidateCapacity,
        output: output.output
      })
    );
    const compiled = await rig.compile();
    const values = Array.from(source, value => (value === 10 ? NaN : 2 * value - 4));
    const fractional = aggregatePolygon(grid, polygon, values, bandMask);
    const complete = Number(scenario.candidateOverflow === 0 && scenario.tupleOverflow === 0);
    submitGraph(device, compiled);
    const actual = await readFloat32(output.mean.buffer);
    expectFloat(actual[0], complete ? fractional.mean : NaN, 1e-5);
    expectFloat(actual[1], sampleCenter(grid, positions[1], values, bandMask));
    expect(actual.slice(2)).toEqual([NaN, NaN, NaN, NaN, NaN]);
    expect(await readUint32(output.validity.buffer)).toEqual([complete, 1, 0, 0, 0, 0, 0]);
    expect(await readFloat32(output.cellArea.buffer)).toEqual([7, NaN, NaN, NaN, NaN, 4, NaN]);
    expect(await readFloat32(output.coveredArea.buffer)).toEqual([
      complete ? 5 : NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      0,
      NaN
    ]);
    expect(await readFloat32(output.validArea.buffer)).toEqual([
      complete ? 3.25 : NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      0,
      NaN
    ]);
    expect(await readUint32(output.complete.buffer)).toEqual([complete]);
    expect(await readUint32(output.candidateOverflow.buffer)).toEqual([1 - complete]);
    expect(await readUint32(output.indexedOverflow.buffer)).toEqual([scenario.candidateOverflow]);
    expect(await readUint32(output.tupleOverflow.buffer)).toEqual([scenario.tupleOverflow]);
    expect(await readUint32(output.approximation.buffer)).toEqual([1]);
    expect(await readUint32(output.unresolvedCount.buffer)).toEqual([0]);

    // Replacing the sentinel changes both routes without changing geometry or the validity mask.
    raw.buffer.write(Int32Array.of(2, 6, 6, 18, 34, 66));
    submitGraph(device, compiled);
    expect((await readFloat32(output.mean.buffer))[6]).toBe(8);
    if (complete) {
      expect((await readFloat32(output.coveredArea.buffer))[0]).toBe(5);
      expect((await readFloat32(output.validArea.buffer))[0]).toBe(4);
    }

    // Valid buffer layouts with an invalid runtime affine withdraw both routes and reset status.
    parameters.buffer.write(new Float32Array(8));
    submitGraph(device, compiled);
    expect(await readFloat32(output.mean.buffer)).toEqual(new Array<number>(7).fill(NaN));
    expect(await readUint32(output.validity.buffer)).toEqual([0, 0, 0, 0, 0, 0, 0]);
    expect(await readUint32(output.complete.buffer)).toEqual([0]);
    expect(await readUint32(output.candidateOverflow.buffer)).toEqual([0]);
    expect(await readUint32(output.tupleOverflow.buffer)).toEqual([0]);
    expect(await readUint32(output.approximation.buffer)).toEqual([0]);
  });
});

it('burns a sheared point grid with half-open ownership and withdraws masked or incomplete rows on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid = shearedPointGrid;
    const parameters = rig.input('float32', getGPURasterCellExchangeParameterValues(grid));
    const polygons = [
      rectangle(grid, 0, 0, 1.5, 2),
      rectangle(grid, 1.5, 0, 3, 2),
      rectangle(grid, 0, 0, 3, 2)
    ];
    const geometry = rig.geometry(polygons, [fixture.cell, '8928308280fffff', '8928308280fffff']);
    const values = rig.input('float32', Float32Array.of(11, 22, 33));
    const mask = rig.input('uint32', Uint32Array.of(1, 1, 1));
    const upstream = rig.input('uint32', Uint32Array.of(1));
    const output = rig.reverseOutput(6);
    const limited = rig.reverseOutput(6);
    for (const [id, crossingCapacity, result] of [
      ['burn', 16, output],
      ['burn-limited', 2, limited]
    ] as const) {
      rig.graph.add(
        new GPUH3ToRaster({
          id,
          grid,
          spatialContext,
          geometry,
          parameters: parameters.view,
          values: values.view,
          mask: mask.view,
          inputComplete: upstream.view,
          crossingCapacity,
          output: result.output
        })
      );
    }
    const compiled = await rig.compile();
    submitGraph(device, compiled);
    expect(await readUint32(output.cellRows.buffer)).toEqual([0, 1, 1, 0, 1, 1]);
    expect(await readFloat32(output.values.buffer)).toEqual([11, 22, 22, 11, 22, 22]);
    expect(await readUint32(output.complete.buffer)).toEqual([1]);
    expect(await readUint32(limited.complete.buffer)).toEqual([0]);
    expect(await readUint32(limited.candidateOverflow.buffer)).toEqual([1]);
    expect(await readUint32(limited.cellRows.buffer)).toEqual(
      new Array<number>(6).fill(0xffffffff)
    );
    expect(await readFloat32(limited.values.buffer)).toEqual(new Array<number>(6).fill(NaN));

    mask.buffer.write(Uint32Array.of(1, 0, 1));
    values.buffer.write(Float32Array.of(NaN, 22, 33));
    submitGraph(device, compiled);
    const expected = burnPolygonRows(grid, polygons, [NaN, 22, 33], [1, 0, 1]);
    expect(await readUint32(output.cellRows.buffer)).toEqual(expected.cellRows);
    expect(await readFloat32(output.values.buffer)).toEqual(expected.values);
    expect(await readUint32(output.validity.buffer)).toEqual(expected.validity);

    upstream.buffer.write(Uint32Array.of(0));
    submitGraph(device, compiled);
    expect(await readUint32(output.complete.buffer)).toEqual([0]);
    expect(await readUint32(limited.candidateOverflow.buffer)).toEqual([0]);
    expect(await readUint32(output.cellRows.buffer)).toEqual(new Array<number>(6).fill(0xffffffff));
    expect(await readUint32(output.validity.buffer)).toEqual(new Array<number>(6).fill(0));
    expect(await readFloat32(output.values.buffer)).toEqual(new Array<number>(6).fill(NaN));
  });
});

function unitGrid(width: number, height: number): GPURasterMetadata {
  return {...projectedGrid, width, height, affine: [1, 0, 0, 0, 1, 0]};
}

it('retains projected cell area when a replay moves the raster away from a narrow polygon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid = unitGrid(1, 1);
    const polygon = rectangle(grid, 0, 0, 1 / 64, 1);
    const geometry = rig.geometry([polygon], [fixture.cell]);
    const parameters = rig.input('float32', getGPURasterCellExchangeParameterValues(grid));
    const values = rig.input('float32', Float32Array.of(11));
    const result = rig.forwardOutput(1);
    rig.graph.add(
      new GPURasterToH3({
        grid,
        spatialContext,
        geometry,
        parameters: parameters.view,
        tupleCapacity: 2,
        input: {
          id: 'area-replay-band',
          format: 'float32',
          storage: {kind: 'buffer', values: values.view}
        },
        output: result.output
      })
    );
    const compiled = await rig.compile();

    submitGraph(device, compiled);
    expect(await readFloat32(result.cellArea.buffer)).toEqual([1 / 64]);
    expect(await readFloat32(result.coveredArea.buffer)).toEqual([1 / 64]);
    expect(await readFloat32(result.validArea.buffer)).toEqual([1 / 64]);
    expect(await readFloat32(result.mean.buffer)).toEqual([11]);

    parameters.buffer.write(
      getGPURasterCellExchangeParameterValues({
        ...grid,
        affine: [1, 0, 1_000_000, 0, 1, 0]
      })
    );
    submitGraph(device, compiled);
    expect(await readFloat32(result.cellArea.buffer)).toEqual([1 / 64]);
    expect(await readFloat32(result.coveredArea.buffer)).toEqual([0]);
    expect(await readFloat32(result.validArea.buffer)).toEqual([0]);
    expect(await readFloat32(result.mean.buffer)).toEqual([NaN]);
    expect(await readUint32(result.validity.buffer)).toEqual([0]);
    expect(await readUint32(result.complete.buffer)).toEqual([1]);
    expect(await readUint32(result.unresolvedCount.buffer)).toEqual([0]);
  });
});

it.each([
  {
    name: 'area pixels with two columns',
    grid: {...unitGrid(2, 1), affine: [2, 0, 0, 0, 1, 0]} satisfies GPURasterMetadata,
    y: 0.5,
    centers: [2 - 2 ** -22, 2 - 2 ** -23, 2, 2 + 2 ** -22, 4 - 2 ** -22, 4, 4 + 2 ** -21],
    expected: [10, 10, 90, 90, 90, NaN, NaN]
  },
  {
    name: 'area pixels with one column',
    grid: {...unitGrid(1, 1), affine: [2, 0, 0, 0, 1, 0]} satisfies GPURasterMetadata,
    y: 0.5,
    centers: [2 - 2 ** -22, 2 - 2 ** -23, 2, 2 + 2 ** -22],
    expected: [10, 10, NaN, NaN]
  },
  {
    name: 'point pixels with two columns',
    grid: {...unitGrid(2, 1), pixelInterpretation: 'point'} satisfies GPURasterMetadata,
    y: 0,
    centers: [0.5 - 2 ** -25, 0.5, 0.5 + 2 ** -24, 1.5 - 2 ** -23, 1.5, 1.5 + 2 ** -23],
    expected: [10, 90, 90, 90, NaN, NaN]
  }
])('samples float32 neighbors on either side of pixel edges for $name', async ({
  grid,
  y,
  centers,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const count = centers.length;
    const result = rig.forwardOutput(count);
    const geometry = rig.geometry(
      centers.map(() => []),
      centers.map(() => fixture.cell)
    );
    rig.graph.add(
      new GPURasterToH3({
        grid,
        spatialContext,
        geometry,
        tupleCapacity: 1,
        candidateCapacity: 0,
        parameters: rig.input('float32', getGPURasterCellExchangeParameterValues(grid)).view,
        input: {
          id: 'edge-sample-band',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: rig.input('float32', Float32Array.of(10, 90).slice(0, grid.width)).view
          }
        },
        centerSampling: {
          positions: rig.input('float32x2', Float32Array.from(centers.flatMap(x => [x, y]))).view,
          mask: rig.input('uint32', new Uint32Array(count).fill(1)).view
        },
        output: result.output
      })
    );
    const compiled = await rig.compile();
    submitGraph(device, compiled);
    expect(await readFloat32(result.mean.buffer)).toEqual(expected);
    expect(await readUint32(result.validity.buffer)).toEqual(
      expected.map(value => Number(Number.isFinite(value)))
    );
    expect(await readUint32(result.complete.buffer)).toEqual([1]);
  });
});

it('rejects a self-crossing projected ring with nonzero shoelace area in both directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid = unitGrid(3, 3);
    const selfCrossing = [
      [0, 0],
      [3, 3],
      [0, 3],
      [2, 0]
    ] as const;
    // An unchecked even-odd rasterization would burn the upper lobe at (1.5, 2.5).
    expect(burnPolygonRows(grid, [selfCrossing], [19], [1]).values[7]).toBe(19);
    const geometry = rig.geometry([selfCrossing], [fixture.cell]);
    const parameters = rig.input('float32', getGPURasterCellExchangeParameterValues(grid)).view;
    const forward = rig.forwardOutput(1);
    const reverse = rig.reverseOutput(9);
    rig.graph.add(
      new GPURasterToH3({
        grid,
        spatialContext,
        geometry,
        parameters,
        tupleCapacity: 9,
        input: {
          id: 'invalid-ring-band',
          format: 'float32',
          storage: {kind: 'buffer', values: rig.input('float32', new Float32Array(9).fill(19)).view}
        },
        output: forward.output
      })
    );
    rig.graph.add(
      new GPUH3ToRaster({
        grid,
        spatialContext,
        geometry,
        parameters,
        crossingCapacity: 16,
        values: rig.input('float32', Float32Array.of(19)).view,
        output: reverse.output
      })
    );
    const compiled = await rig.compile();
    submitGraph(device, compiled);
    expect(await readFloat32(forward.cellArea.buffer)).toEqual([NaN]);
    expect(await readFloat32(forward.coveredArea.buffer)).toEqual([NaN]);
    expect(await readFloat32(forward.validArea.buffer)).toEqual([NaN]);
    expect(await readFloat32(forward.mean.buffer)).toEqual([NaN]);
    expect(await readUint32(forward.validity.buffer)).toEqual([0]);
    expect(await readUint32(forward.complete.buffer)).toEqual([1]);
    expect(await readUint32(reverse.complete.buffer)).toEqual([1]);
    expect(await readUint32(reverse.cellRows.buffer)).toEqual(
      new Array<number>(9).fill(0xffffffff)
    );
    expect(await readUint32(reverse.validity.buffer)).toEqual(new Array<number>(9).fill(0));
    expect(await readFloat32(reverse.values.buffer)).toEqual(new Array<number>(9).fill(NaN));
  });
});

it('reports a withheld mean when the inherited variance overflows and clears the status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid = unitGrid(2, 1);
    const values = Float32Array.of(-(2 ** 70), 2 ** 70);
    const polygon = rectangle(grid, 0, 0, 2, 1);
    expect(aggregatePolygon(grid, polygon, values, [1, 1]).mean).toBe(0);
    const geometry = rig.geometry([polygon], [fixture.cell]);
    const source = rig.input('float32', values);
    const result = rig.forwardOutput(1);
    rig.graph.add(
      new GPURasterToH3({
        grid,
        spatialContext,
        geometry,
        tupleCapacity: 2,
        parameters: rig.input('float32', getGPURasterCellExchangeParameterValues(grid)).view,
        input: {
          id: 'extreme-range-band',
          format: 'float32',
          storage: {kind: 'buffer', values: source.view}
        },
        output: result.output
      })
    );
    const compiled = await rig.compile();

    submitGraph(device, compiled);
    expect(await readFloat32(result.coveredArea.buffer)).toEqual([2]);
    expect(await readFloat32(result.validArea.buffer)).toEqual([2]);
    expect(await readFloat32(result.mean.buffer)).toEqual([NaN]);
    expect(await readUint32(result.validity.buffer)).toEqual([0]);
    expect(await readUint32(result.unresolvedCount.buffer)).toEqual([1]);
    expect(await readUint32(result.complete.buffer)).toEqual([0]);
    expect(await readUint32(result.candidateOverflow.buffer)).toEqual([0]);

    source.buffer.write(Float32Array.of(4, 8));
    submitGraph(device, compiled);
    expect(await readFloat32(result.mean.buffer)).toEqual([6]);
    expect(await readUint32(result.validity.buffer)).toEqual([1]);
    expect(await readUint32(result.unresolvedCount.buffer)).toEqual([0]);
    expect(await readUint32(result.complete.buffer)).toEqual([1]);
  });
});

it('releases caller buffers when fixture compilation throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const destroyed = vi.fn();
  await expect(
    withFixture(device, async rig => {
      const {buffer} = rig.input('float32', Float32Array.of(2));
      const destroy = buffer.destroy.bind(buffer);
      vi.spyOn(buffer, 'destroy').mockImplementation(() => {
        destroyed();
        destroy();
      });
      vi.spyOn(rig.graph, 'compileAsync').mockRejectedValue(new Error('fixture compile rejected'));
      await rig.compile();
    })
  ).rejects.toThrow('fixture compile rejected');
  expect(destroyed).toHaveBeenCalledTimes(1);
});

it('withdraws every pixel when affine subtraction collapses the first covering H3 ring', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const grid: GPURasterMetadata = {
      ...unitGrid(16385, 1),
      affine: [1024, 0, -(2 ** 24), 0, 1024, 0]
    };
    // Both centers of the last two pixels are covered by the later row. The last center
    // is also covered by row zero, whose x coordinates collapse when rounded after rebasing.
    const narrow = [
      [511.25, 512],
      [511.625, 511.5],
      [512.375, 511.5],
      [512.75, 512],
      [512.375, 512.5],
      [511.625, 512.5]
    ] as const;
    const wide = [
      [-1024, 0],
      [1024, 0],
      [1024, 1024],
      [-1024, 1024]
    ] as const;
    const polygons = [narrow, wide];
    expect(narrow.map(([x]) => Math.fround(x + 2 ** 24))).toEqual(
      new Array<number>(6).fill(16777728)
    );
    expect(burnPolygonRows(grid, polygons, [7, 19], [1, 1]).cellRows.slice(-2)).toEqual([1, 0]);

    const geometry = rig.geometry(polygons, [fixture.cell, '8928308280fffff']);
    const parameters = rig.input('float32', getGPURasterCellExchangeParameterValues(grid));
    const values = rig.input('float32', Float32Array.of(7, 19));
    const mask = rig.input('uint32', Uint32Array.of(0, 1));
    const result = rig.reverseOutput(grid.width);
    const withoutDiagnostic = rig.reverseOutput(grid.width);
    const props = {
      grid,
      spatialContext,
      geometry,
      values: values.view,
      mask: mask.view,
      parameters: parameters.view,
      crossingCapacity: 8
    };
    rig.graph.add(new GPUH3ToRaster({...props, output: result.output}));
    rig.graph.add(
      new GPUH3ToRaster({
        ...props,
        id: 'burn-without-ring-diagnostic',
        output: {
          ...withoutDiagnostic.output,
          status: {
            complete: withoutDiagnostic.complete.view,
            candidateOverflow: withoutDiagnostic.candidateOverflow.view
          }
        }
      })
    );
    const compiled = await rig.compile();

    submitGraph(device, compiled);
    expect(await readUint32(result.complete.buffer)).toEqual([1]);
    expect((await readUint32(result.cellRows.buffer)).slice(-2)).toEqual([1, 1]);
    expect((await readFloat32(result.values.buffer)).slice(-2)).toEqual([19, 19]);

    mask.buffer.write(Uint32Array.of(1, 1));
    submitGraph(device, compiled);
    expect(await readUint32(result.complete.buffer)).toEqual([0]);
    expect(await readUint32(result.candidateOverflow.buffer)).toEqual([0]);
    expect(await readUint32(result.unresolvedCount.buffer)).toEqual([1]);
    expect(await readUint32(withoutDiagnostic.complete.buffer)).toEqual([0]);
    expect((await readUint32(withoutDiagnostic.cellRows.buffer)).slice(-2)).toEqual([
      0xffffffff, 0xffffffff
    ]);
    expect((await readUint32(result.cellRows.buffer)).every(row => row === 0xffffffff)).toBe(true);
    expect((await readUint32(result.validity.buffer)).every(value => value === 0)).toBe(true);
    expect((await readFloat32(result.values.buffer)).every(Number.isNaN)).toBe(true);

    mask.buffer.write(Uint32Array.of(0, 1));
    submitGraph(device, compiled);
    expect(await readUint32(result.complete.buffer)).toEqual([1]);
    expect(await readUint32(result.unresolvedCount.buffer)).toEqual([0]);
    expect((await readUint32(result.cellRows.buffer)).slice(-2)).toEqual([1, 1]);
  });
});

it('publishes winner values with explicit NaN or zero fill and honors completeness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withFixture(device, async rig => {
    const sourceRows = Uint32Array.of(0, 1, 2, 3, 99);
    const attributes = rig.input('float32', Float32Array.of(7, NaN, -0, 11));
    const mask = rig.input('uint32', Uint32Array.of(1, 1, 1, 0));
    const complete = rig.input('uint32', Uint32Array.of(1));
    const outputs = (['nan', 'zero'] as const).map(missingValue => {
      const winnerRows = rig.output('uint32', sourceRows.length);
      const values = rig.output('float32', sourceRows.length);
      const validity = rig.output('uint32', sourceRows.length);
      winnerRows.buffer.write(sourceRows);
      rig.graph.add(
        createRasterWinnerPublicationNode(rig.graph, {
          id: `publish-${missingValue}`,
          operation: 'RasterWinnerPublication',
          attributes: attributes.view,
          mask: mask.view,
          complete: complete.view,
          winnerRows: winnerRows.view,
          values: values.view,
          validity: validity.view,
          missingValue,
          invalidateWinnerRows: missingValue === 'nan'
        })
      );
      return {winnerRows, values, validity, missingValue};
    });
    const compiled = await rig.compile();
    submitGraph(device, compiled);
    for (const {values, validity, winnerRows, missingValue} of outputs) {
      const missingWord = missingValue === 'nan' ? 0x7fc00000 : 0;
      expect(await readUint32(values.buffer)).toEqual([
        0x40e00000,
        missingWord,
        0x80000000,
        missingWord,
        missingWord
      ]);
      expect(await readUint32(validity.buffer)).toEqual([1, 0, 1, 0, 0]);
      expect(await readUint32(winnerRows.buffer)).toEqual(
        missingValue === 'nan' ? [0, 0xffffffff, 2, 0xffffffff, 0xffffffff] : Array.from(sourceRows)
      );
    }

    complete.buffer.write(Uint32Array.of(0));
    for (const {winnerRows} of outputs) winnerRows.buffer.write(sourceRows);
    submitGraph(device, compiled);
    for (const {values, validity, winnerRows, missingValue} of outputs) {
      expect(await readUint32(values.buffer)).toEqual(
        new Array<number>(5).fill(missingValue === 'nan' ? 0x7fc00000 : 0)
      );
      expect(await readUint32(validity.buffer)).toEqual([0, 0, 0, 0, 0]);
      expect(await readUint32(winnerRows.buffer)).toEqual(
        missingValue === 'nan' ? new Array<number>(5).fill(0xffffffff) : Array.from(sourceRows)
      );
    }
  });
});
