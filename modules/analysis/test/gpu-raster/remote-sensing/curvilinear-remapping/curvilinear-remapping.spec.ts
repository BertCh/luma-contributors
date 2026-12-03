// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterCurvilinearConservativeRemappingParameterValues,
  GPURasterCurvilinearConservativeRemapping,
  type GPURasterCurvilinearConservativeRemappingProps
} from '../../../../src/raster-analysis/remote-sensing/curvilinear-remapping/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  CANCELLATION_STRIPS,
  CONCAVE_CELLS,
  CORNER_CONTACT,
  NARROW_OVERLAP,
  remapCurvilinearOnCPU,
  SLANTED_CELLS,
  SLANTED_VALUES,
  SLIVER_SHIFT,
  THIN_PARALLELOGRAM
} from './curvilinear-remapping-reference';

type ReferenceProps = Parameters<typeof remapCurvilinearOnCPU>[0];
type Options = Pick<
  GPURasterCurvilinearConservativeRemappingProps,
  'normalization' | 'weightMode' | 'maximumNodeVisits'
>;

function createFixture(
  device: Device,
  cells: ReferenceProps['cells'],
  initialValues: readonly number[],
  {
    width = 2,
    height = 2,
    maximumCandidates = 2,
    spacing = [2, 3]
  }: {
    width?: number;
    height?: number;
    maximumCandidates?: number;
    spacing?: readonly [number, number];
  } = {}
) {
  const sourceCount = initialValues.length;
  const destinationCount = width * height;
  const weightCount = destinationCount * maximumCandidates;
  const packCorners = (quads: ReferenceProps['cells']) => Float32Array.of(777, ...quads.flat(2));
  const cornerBuffer = createInputBuffer(device, packCorners(cells));
  const observationBuffer = createInputBuffer(device, Float32Array.from(initialValues));
  const maskBuffer = createInputBuffer(device, new Uint32Array(sourceCount).fill(1));
  const indexBuffer = createOutputBuffer(device, weightCount);
  const overlapBuffer = createOutputBuffer(device, 2 * weightCount + 1);
  const geometryStatusBuffer = createOutputBuffer(device, 2 * destinationCount);
  const resultBuffer = createOutputBuffer(device, destinationCount + 1);
  const areaBuffer = createOutputBuffer(device, destinationCount);
  const statusBuffer = createOutputBuffer(device, destinationCount);
  const destination = {width, height, origin: [2 ** 50, -(2 ** 50)] as const, spacing};
  const areaParameters = new GPUParameterBuffer(device, {
    id: 'curvilinear-parameters',
    format: 'float32',
    length: 1,
    values: getGPURasterCurvilinearConservativeRemappingParameterValues(destination)
  });
  const buffers = [
    cornerBuffer,
    observationBuffer,
    maskBuffer,
    indexBuffer,
    overlapBuffer,
    geometryStatusBuffer,
    resultBuffer,
    areaBuffer,
    statusBuffer
  ];
  const compiledGraphs: CompiledGPUCommandGraph<undefined>[] = [];
  return {
    areaParameters,
    observationBuffer,
    maskBuffer,
    resultBuffer,
    cornerBuffer,
    indexBuffer,
    overlapBuffer,
    geometryStatusBuffer,
    packCorners,
    compile(options: Options, {includeMask = true, retainWeights = true} = {}) {
      const graph = new GPUCommandGraph<undefined>(device);
      const importView = <Format extends 'float32' | 'uint32' | 'float32x2' | 'uint32x2'>(
        id: string,
        buffer: Buffer,
        format: Format,
        length: number,
        byteOffset = 0
      ) => {
        const handle = graph.importBuffer(
          {id, byteLength: buffer.byteLength, usage: buffer.usage},
          buffer
        );
        return graph.createDataView(handle, {format, length, byteOffset});
      };
      graph.add(
        new GPURasterCurvilinearConservativeRemapping({
          ...options,
          source: {
            width: sourceCount,
            height: 1,
            corners:
              options.weightMode === 'reuse'
                ? undefined
                : importView('corners', cornerBuffer, 'float32x2', sourceCount * 4, 4)
          },
          destination,
          parameters: areaParameters.importToGraph(graph),
          values: importView('observations', observationBuffer, 'float32', sourceCount),
          mask: includeMask ? importView('mask', maskBuffer, 'uint32', sourceCount) : undefined,
          maximumCandidates,
          preparedWeights: retainWeights
            ? {
                indices: importView('indices', indexBuffer, 'uint32', weightCount),
                areas: importView('overlaps', overlapBuffer, 'float32x2', weightCount, 4),
                status: importView(
                  'geometry-status',
                  geometryStatusBuffer,
                  'uint32x2',
                  destinationCount
                )
              }
            : undefined,
          output: {
            values: importView('result', resultBuffer, 'float32', destinationCount + 1),
            coveredArea: importView('covered-area', areaBuffer, 'float32', destinationCount),
            status: importView('status', statusBuffer, 'uint32', destinationCount)
          }
        })
      );
      const compiled = graph.compile();
      compiledGraphs.push(compiled);
      return async () => {
        submitGraph(device, compiled);
        return {
          values: await readFloat32(resultBuffer, destinationCount),
          coveredArea: await readFloat32(areaBuffer),
          status: await readUint32(statusBuffer)
        };
      };
    },
    destroy() {
      for (const compiled of compiledGraphs) compiled.destroy();
      areaParameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectMatchesReference(
  actual: ReturnType<typeof remapCurvilinearOnCPU>,
  expected: ReturnType<typeof remapCurvilinearOnCPU>
) {
  expect(actual.status).toEqual(expected.status);
  for (const field of ['values', 'coveredArea'] as const) {
    expect(actual[field]).toHaveLength(expected[field].length);
    expected[field].forEach((value, index) => {
      if (Number.isNaN(value)) {
        expect(actual[field][index]).toBeNaN();
      } else {
        expect(actual[field][index]).toBeCloseTo(value, 5);
      }
    });
  }
}

it('clips slanted cells, retains weights and rereads valid observations on a separate reuse graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, SLANTED_CELLS, SLANTED_VALUES);
  const reference = {cells: SLANTED_CELLS, width: 2, height: 2, destinationArea: 6};
  try {
    const prepare = fixture.compile({normalization: 'destination-area'});
    const reuse = fixture.compile({normalization: 'covered-area', weightMode: 'reuse'});
    fixture.resultBuffer.write(Float32Array.of(-999, -999, -999, -999, 17));
    fixture.overlapBuffer.write(Float32Array.of(23));
    expectMatchesReference(
      await prepare(),
      remapCurvilinearOnCPU({
        ...reference,
        values: SLANTED_VALUES,
        normalization: 'destination-area'
      })
    );
    expect(await readUint32(fixture.geometryStatusBuffer)).toEqual([2, 0, 2, 0, 0, 0, 1, 0]);
    const indices = await readUint32(fixture.indexBuffer);
    expect(indices.slice(0, 4)).toEqual([0, 1, 0, 1]);
    expect(indices[6]).toBe(2);
    const [prefix, ...overlapWords] = await readFloat32(fixture.overlapBuffer, 9);
    expect(prefix).toBe(23);
    const expectedWords = [0.875, 0.875, 0.125, 0.125, 0.125, 0.125, 0.875, 0.875];
    expectedWords.forEach((value, index) => expect(overlapWords[index]).toBeCloseTo(value, 6));
    expect((await readFloat32(fixture.resultBuffer))[4]).toBe(17);

    const values = [8, 99, NaN];
    const mask = [7, 0, 1];
    fixture.observationBuffer.write(Float32Array.from(values));
    fixture.maskBuffer.write(Uint32Array.from(mask));
    expectMatchesReference(
      await reuse(),
      remapCurvilinearOnCPU({...reference, values, mask, normalization: 'covered-area'})
    );
    fixture.areaParameters.write(
      getGPURasterCurvilinearConservativeRemappingParameterValues({spacing: [4, 3]})
    );
    expectMatchesReference(
      await reuse(),
      remapCurvilinearOnCPU({
        ...reference,
        destinationArea: 12,
        values,
        mask,
        normalization: 'covered-area'
      })
    );
    fixture.areaParameters.write(Float32Array.of(0));
    expect(await reuse()).toEqual({
      values: [NaN, NaN, NaN, NaN],
      coveredArea: [NaN, NaN, 0, 0],
      status: [2, 2, 1, 1]
    });
  } finally {
    fixture.destroy();
  }
});

it('conserves an extensive total for a concave quad and discards a cell touching only the outer edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = [12, 100];
  const fixture = createFixture(device, CONCAVE_CELLS, values, {height: 1, maximumCandidates: 1});
  try {
    const run = fixture.compile({normalization: 'extensive'});
    const actual = await run();
    expectMatchesReference(
      actual,
      remapCurvilinearOnCPU({
        cells: CONCAVE_CELLS,
        width: 2,
        height: 1,
        destinationArea: 6,
        values,
        normalization: 'extensive'
      })
    );
    expect(actual.values[0] + actual.values[1]).toBeCloseTo(12, 5);
    expect(await readUint32(fixture.geometryStatusBuffer)).toEqual([1, 0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('publishes candidate or visit exhaustion without leaking a partial accumulation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, SLANTED_CELLS, SLANTED_VALUES, {maximumCandidates: 1});
  try {
    const run = fixture.compile({normalization: 'destination-area', maximumNodeVisits: 7});
    expect(await run()).toEqual({
      values: [NaN, NaN, NaN, 20],
      coveredArea: [NaN, NaN, 0, 6],
      status: [3, 3, 1, 0]
    });
    const limited = fixture.compile({normalization: 'destination-area', maximumNodeVisits: 1});
    expect(await limited()).toEqual({
      values: [NaN, NaN, NaN, NaN],
      coveredArea: [NaN, NaN, NaN, NaN],
      status: [3, 3, 3, 3]
    });
    expect(await readUint32(fixture.geometryStatusBuffer)).toEqual([0, 3, 0, 3, 0, 3, 0, 3]);
  } finally {
    fixture.destroy();
  }
});

it('reprepares changed corners and clears the invalid-geometry flag on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, SLANTED_CELLS, SLANTED_VALUES);
  try {
    const run = fixture.compile({normalization: 'destination-area'});
    expect((await run()).status).toEqual([0, 0, 1, 0]);
    const [first, second, third] = SLANTED_CELLS;
    const bowTie = [first[0], first[2], first[1], first[3]] as const;
    fixture.cornerBuffer.write(fixture.packCorners([bowTie, second, third]));
    expect(await run()).toEqual({
      values: [NaN, NaN, NaN, NaN],
      coveredArea: [NaN, NaN, NaN, NaN],
      status: [4, 4, 4, 4]
    });
    const nonfinite = [[NaN, 0], first[1], first[2], first[3]] as const;
    fixture.cornerBuffer.write(fixture.packCorners([nonfinite, second, third]));
    expect((await run()).status).toEqual([4, 4, 4, 4]);
    const moved = [
      [
        [0, 1],
        [1, 1],
        [1, 2],
        [0, 2]
      ],
      second,
      first
    ] as const;
    fixture.cornerBuffer.write(fixture.packCorners(moved));
    expectMatchesReference(
      await run(),
      remapCurvilinearOnCPU({
        cells: moved,
        width: 2,
        height: 2,
        destinationArea: 6,
        values: SLANTED_VALUES,
        normalization: 'destination-area'
      })
    );
  } finally {
    fixture.destroy();
  }
});

it('refuses an overflowing extensive sum before addition and keeps the valid covered area', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cells = [
    [
      [0, 0],
      [0.5, 0],
      [0.5, 1],
      [0, 1]
    ],
    [
      [0.5, 0],
      [1, 0],
      [1, 1],
      [0.5, 1]
    ]
  ] as const;
  const fixture = createFixture(device, cells, [3e38, 3e38], {width: 1, height: 1});
  try {
    const run = fixture.compile({normalization: 'extensive'});
    expect(await run()).toEqual({values: [NaN], coveredArea: [6], status: [2]});
  } finally {
    fixture.destroy();
  }
});

it('flags a potentially underflowing weighted product instead of publishing a successful zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 2 ** -70;
  const value = 2 ** -90;
  const cells = [
    [
      [0, 0],
      [width, 0],
      [width, 1],
      [0, 1]
    ]
  ] as const;
  const fixture = createFixture(device, cells, [value], {width: 1, height: 1, spacing: [1, 1]});
  try {
    const run = fixture.compile({normalization: 'covered-area'});
    expect(
      remapCurvilinearOnCPU({
        cells,
        width: 1,
        height: 1,
        destinationArea: 1,
        values: [value],
        normalization: 'covered-area'
      })
    ).toEqual({values: [value], coveredArea: [width], status: [0]});
    expect(await run()).toEqual({values: [NaN], coveredArea: [width], status: [2]});
  } finally {
    fixture.destroy();
  }
});

it('preserves a tiny parallelogram and an unrelated cell using scratch and unmasked apply', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const neighbor = [
    [1, 0],
    [2, 0],
    [2, 1],
    [1, 1]
  ] as const;
  const fixture = createFixture(device, [THIN_PARALLELOGRAM, neighbor], [13, 37], {
    height: 1,
    spacing: [1, 1]
  });
  try {
    const run = fixture.compile(
      {normalization: 'extensive'},
      {includeMask: false, retainWeights: false}
    );
    expect(await run()).toEqual({values: [13, 37], coveredArea: [2 ** -28, 1], status: [0, 0]});
  } finally {
    fixture.destroy();
  }
});

it('distinguishes oblique corner contact from a narrow positive overlap on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, [CORNER_CONTACT], [7], {
    width: 1,
    height: 1,
    spacing: [1, 1]
  });
  try {
    const run = fixture.compile({normalization: 'covered-area'});
    expect(await run()).toEqual({values: [NaN], coveredArea: [0], status: [1]});
    fixture.cornerBuffer.write(fixture.packCorners([NARROW_OVERLAP]));
    const result = await run();
    expect(result.status).toEqual([0]);
    expect(result.values[0]).toBeCloseTo(7, 5);
    // The legs of the clipped right triangle are each SLIVER_SHIFT. Check relative error.
    expect(result.coveredArea[0] / (SLIVER_SHIFT ** 2 / 2)).toBeCloseTo(1, 2);
  } finally {
    fixture.destroy();
  }
});

it('conserves a signed sum whose middle term is below the largest term’s float32 spacing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, CANCELLATION_STRIPS, [16777216, 1, -16777216], {
    width: 1,
    height: 1,
    maximumCandidates: 3,
    spacing: [1, 1]
  });
  try {
    const run = fixture.compile({normalization: 'extensive'});
    expect(await run()).toEqual({values: [1], coveredArea: [1], status: [0]});
  } finally {
    fixture.destroy();
  }
});

it('clips negative coordinates against the destination origin using the level-built BVH', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const diamond = [
    [-1, 0],
    [0, -1],
    [1, 0],
    [0, 1]
  ] as const;
  const outside = Array.from({length: 127}, (_, index) => {
    const left = 3 + index;
    return [
      [left, 0],
      [left + 1, 0],
      [left + 1, 1],
      [left, 1]
    ] as const;
  });
  const lateCell = [
    [1, 1],
    [2, 1],
    [2, 2],
    [1, 2]
  ] as const;
  const cells = [diamond, ...outside, lateCell];
  const values = [8, ...outside.map(() => 99), 27];
  const fixture = createFixture(device, cells, values, {maximumCandidates: 1});
  try {
    const run = fixture.compile({normalization: 'destination-area'});
    const expected = remapCurvilinearOnCPU({
      cells,
      width: 2,
      height: 2,
      destinationArea: 6,
      values,
      normalization: 'destination-area'
    });
    expect(expected).toEqual({
      values: [4, NaN, NaN, 27],
      coveredArea: [3, 0, 0, 6],
      status: [0, 1, 1, 0]
    });
    expectMatchesReference(await run(), expected);
    const indices = await readUint32(fixture.indexBuffer);
    expect([indices[0], indices[3]]).toEqual([0, 128]);
  } finally {
    fixture.destroy();
  }
});
