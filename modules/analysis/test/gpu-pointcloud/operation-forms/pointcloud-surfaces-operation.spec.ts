// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CPUAnalysisOperation} from '../../../src/analysis-core/operations/cpu-analysis-operation';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/api';
import {GPUVector, getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../src/analysis-core/operations/cpu-operation-rows';
import {GPUPointCloudSurfacesOperation} from '../../../src/pointcloud-analysis/operation-forms/index';
import {
  GPUPointCloudHeight,
  GPU_POINT_CLOUD_HEIGHT_STATUS_VALID
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-height';
import {
  getGPUPointCloudSurfacesParameterValues,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  GPUPointCloudSurfaces,
  type PointCloudRasterGrid
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-surfaces';
import {getGPUPointCloudGridParameterValues} from '../../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {runOperationGraph, type OperationGraphRows} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  computeSurfacesReference,
  SURFACE_CLASSIFICATIONS,
  SURFACE_GRID,
  SURFACE_POSITIONS
} from './pointcloud-surfaces-reference';

const OUTPUT = {terrain: 'dtm', surface: 'dsm', canopy: 'chm', coverage: 'cloud-coverage'};
const VALIDITY = {terrain: 'dtm-valid', surface: 'dsm-valid', canopy: 'chm-valid'};
const ALL_OUTPUTS = {
  ...OUTPUT,
  terrainValidity: VALIDITY.terrain,
  surfaceValidity: VALIDITY.surface,
  canopyValidity: VALIDITY.canopy
};
const CELL_COUNT = 6;
const CLOUD_INPUTS = {
  cloud: {format: 'float32x3', values: SURFACE_POSITIONS},
  classes: {format: 'uint32', values: SURFACE_CLASSIFICATIONS}
} as const;

type SurfaceRows = ReturnType<typeof computeSurfacesReference>;

function expectSurfaceRows(rows: Record<string, OperationGraphRows>, expected: SurfaceRows) {
  for (const port of Object.keys(ALL_OUTPUTS) as (keyof SurfaceRows)[]) {
    expect(rows[ALL_OUTPUTS[port]], port).toEqual(expected[port]);
  }
}

// All fixture coordinates and results are exactly representable in float32 (tolerance zero).
it.each([
  {name: 'default class', runtimeClass: false, groundClass: undefined},
  {name: 'fixed groundClass', runtimeClass: false, groundClass: 5},
  {name: 'runtime class', runtimeClass: true, groundClass: undefined}
])('feeds named terrain and canopy ports with $name', async ({runtimeClass, groundClass}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = runtimeClass ? {...SURFACE_GRID, rowDirection: 'north' as const} : SURFACE_GRID;
  const operation = new GPUPointCloudSurfacesOperation({
    positions: 'cloud',
    classifications: 'classes',
    grid,
    groundClass,
    parameters: runtimeClass ? 'class-setting' : undefined,
    output: {...OUTPUT, validity: VALIDITY}
  });
  const consumer = new CPUAnalysisOperation({
    id: 'recover-covered-elevation',
    inputs: {terrain: OUTPUT.terrain, canopy: OUTPUT.canopy, validity: VALIDITY.canopy},
    outputs: {coveredElevation: gpuGraph.vector('float32', {length: CELL_COUNT})},
    execute: ({inputs}) => {
      const terrain = getCPUOperationFloat32Rows('recover-covered-elevation', inputs, 'terrain');
      const canopy = getCPUOperationFloat32Rows('recover-covered-elevation', inputs, 'canopy');
      const validity = getCPUOperationUint32Rows('recover-covered-elevation', inputs, 'validity');
      return {
        coveredElevation: Float32Array.from(terrain, (value, index) =>
          validity[index] ? value + canopy[index] : -9999
        )
      };
    }
  });
  const rows = await runOperationGraph(device, {
    inputs: {
      ...CLOUD_INPUTS,
      ...(runtimeClass
        ? {
            'class-setting': {
              format: 'uint32' as const,
              values: getGPUPointCloudSurfacesParameterValues({groundClass: 5})
            }
          }
        : {})
    },
    operations: [operation, consumer],
    outputs: [...Object.values(ALL_OUTPUTS), 'coveredElevation']
  });
  const expected = computeSurfacesReference(
    SURFACE_POSITIONS,
    SURFACE_CLASSIFICATIONS,
    grid,
    runtimeClass ? 5 : groundClass
  );
  expectSurfaceRows(rows, expected);
  if (groundClass === 5) {
    expect([rows[OUTPUT.terrain][0], rows[OUTPUT.surface][0], rows[OUTPUT.canopy][0]]).toEqual([
      3, 10, 7
    ]);
  }
  expect(rows['coveredElevation']).toEqual(
    Float32Array.from(expected.surface, (value, index) =>
      expected.canopyValidity[index] ? value : -9999
    )
  );
});

it('writes six missing cells for zero uploaded point rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = new Float32Array();
  const classifications = new Uint32Array();
  const operation = new GPUPointCloudSurfacesOperation({
    positions: 'cloud',
    classifications: 'classes',
    grid: SURFACE_GRID,
    output: {...OUTPUT, validity: VALIDITY}
  });
  const rows = await runOperationGraph(device, {
    inputs: {
      cloud: {format: 'float32x3', values: positions},
      classes: {format: 'uint32', values: classifications}
    },
    operations: [operation],
    outputs: Object.values(ALL_OUTPUTS)
  });
  expectSurfaceRows(rows, computeSurfacesReference(positions, classifications, SURFACE_GRID));
});

const SINGLE_CELL_GRID: PointCloudRasterGrid = {origin: [0, 0], cellSize: 1, width: 1, height: 1};
const FACE_CASES = [
  {
    name: 'point just inside the upper face after a rounded displacement',
    grid: {...SINGLE_CELL_GRID, origin: [-2, 0] as const, width: 3},
    positions: Float32Array.of(1 - 2 ** -24, 0.5, 7, 1, 0.5, 99),
    terrain: Float32Array.of(0, 0, 7),
    coverage: Uint32Array.of(0, 0, 3)
  },
  {
    name: 'lower face at the uploaded float32 origin',
    grid: {...SINGLE_CELL_GRID, origin: [1 + 2 ** -25, 0] as const, cellSize: 1 + 2 ** -25},
    positions: Float32Array.of(1, 0.5, 7, 2, 0.5, 99),
    terrain: Float32Array.of(7),
    coverage: Uint32Array.of(3)
  }
];

it.each(FACE_CASES)('uses half-open world-space faces for $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const classifications = Uint32Array.of(2, 2);
  const grid: PointCloudRasterGrid = {...fixture.grid, cellMembership: 'exact'};
  const rows = await runOperationGraph(device, {
    inputs: {
      cloud: {format: 'float32x3', values: fixture.positions},
      classes: {format: 'uint32', values: classifications}
    },
    operations: [
      new GPUPointCloudSurfacesOperation({
        positions: 'cloud',
        classifications: 'classes',
        grid,
        output: {...OUTPUT, validity: VALIDITY}
      })
    ],
    outputs: Object.values(ALL_OUTPUTS)
  });
  expectSurfaceRows(rows, computeSurfacesReference(fixture.positions, classifications, grid));
  expect(rows[OUTPUT.terrain]).toEqual(fixture.terrain);
  expect(rows[OUTPUT.coverage]).toEqual(fixture.coverage);
});

const COMPOSED_CASES: {
  name: string;
  grid: PointCloudRasterGrid;
  horizontal: number;
  vertical: number;
  column: number;
}[] = [
  {
    name: 'exact upper face',
    grid: {...SINGLE_CELL_GRID, origin: [-2, 0], width: 3, cellMembership: 'exact'},
    horizontal: 1 - 2 ** -24,
    vertical: 0.5,
    column: 2
  },
  {
    name: 'default rounded interior face',
    grid: {...SINGLE_CELL_GRID, cellSize: 0.1, width: 6},
    horizontal: 0.5,
    vertical: 0.05,
    column: 5
  },
  {
    name: 'exact interior face',
    grid: {...SINGLE_CELL_GRID, cellSize: 0.1, width: 6, cellMembership: 'exact'},
    horizontal: 0.5,
    vertical: 0.05,
    column: 4
  }
];

it.each(COMPOSED_CASES)('samples a Surfaces terrain return in its own $name cell', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, horizontal, vertical, column} = scene;
    const positions = fixture.view('float32x3', Float32Array.of(horizontal, vertical, 7)).view;
    const classifications = fixture.view('uint32', Uint32Array.of(2)).view;
    const terrain = fixture.view('float32', new Float32Array(grid.width));
    const coverage = fixture.view('uint32', new Uint32Array(grid.width));
    const heights = fixture.view('float32', Float32Array.of(99));
    const status = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudSurfaces({
        positions,
        classifications,
        grid,
        output: {
          terrain: terrain.view,
          surface: fixture.view('float32', new Float32Array(grid.width)).view,
          canopy: fixture.view('float32', new Float32Array(grid.width)).view,
          coverage: coverage.view
        }
      })
    );
    fixture.graph.add(
      new GPUPointCloudHeight({
        positions,
        grid,
        terrain: terrain.view,
        coverage: coverage.view,
        coverageBit: GPU_POINT_CLOUD_COVERAGE_GROUND,
        output: {heights: heights.view, status: status.view}
      })
    );
    await fixture.run();
    expect(await readFloats(terrain.buffer)).toEqual(
      Array.from({length: grid.width}, (_, index) => (index === column ? 7 : 0))
    );
    expect(await readIntegers(coverage.buffer)).toEqual(
      Array.from({length: grid.width}, (_, index) => (index === column ? 3 : 0))
    );
    expect(await readFloats(heights.buffer)).toEqual([0]);
    expect(await readIntegers(status.buffer)).toEqual([GPU_POINT_CLOUD_HEIGHT_STATUS_VALID]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'dense cell',
  'canopy overflow'
] as const)('publishes exact coverage and extrema for %s', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dense = fixture === 'dense cell';
  const pointCount = dense ? 4096 : 2;
  const positions = new Float32Array(pointCount * 3).fill(0.5);
  const classifications = new Uint32Array(pointCount).fill(2);
  const minimum = dense ? -4 : Math.fround(-2e38);
  const maximum = dense ? 19 : Math.fround(2e38);
  positions[(pointCount - 2) * 3 + 2] = minimum;
  positions[(pointCount - 1) * 3 + 2] = maximum;
  classifications[pointCount - 1] = 5;
  const rows = await runOperationGraph(device, {
    inputs: {
      cloud: {format: 'float32x3', values: positions},
      classes: {format: 'uint32', values: classifications}
    },
    operations: [
      new GPUPointCloudSurfacesOperation({
        positions: 'cloud',
        classifications: 'classes',
        grid: SINGLE_CELL_GRID,
        output: {...OUTPUT, validity: VALIDITY}
      })
    ],
    outputs: Object.values(ALL_OUTPUTS)
  });
  expectSurfaceRows(rows, computeSurfacesReference(positions, classifications, SINGLE_CELL_GRID));
  expect(rows[OUTPUT.terrain]).toEqual(Float32Array.of(minimum));
  expect(rows[OUTPUT.surface]).toEqual(Float32Array.of(maximum));
  expect(rows[OUTPUT.canopy]).toEqual(Float32Array.of(dense ? 23 : 0));
  expect(rows[OUTPUT.coverage]).toEqual(Uint32Array.of(dense ? 3 : 7));
  expect(rows[VALIDITY.terrain]).toEqual(Uint32Array.of(1));
  expect(rows[VALIDITY.surface]).toEqual(Uint32Array.of(1));
  expect(rows[VALIDITY.canopy]).toEqual(Uint32Array.of(dense ? 1 : 0));
});

it.each([
  'empty cloud',
  'runtime replay'
] as const)('writes into guarded caller targets for %s', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const empty = fixture === 'empty cloud';
  // This row is outside the initial and shifted grids, and starts on the lower face of zeroGrid.
  const positions = empty ? new Float32Array() : Float32Array.of(...SURFACE_POSITIONS, 0, 0, 7);
  const classifications = empty ? new Uint32Array() : Uint32Array.of(...SURFACE_CLASSIFICATIONS, 2);
  const operation = new GPUPointCloudSurfacesOperation({
    positions: 'cloud',
    classifications: 'classes',
    parameters: empty ? undefined : 'class-setting',
    gridParameters: empty ? undefined : 'grid-setting',
    grid: SURFACE_GRID,
    output: empty ? {...OUTPUT, validity: VALIDITY} : OUTPUT
  });
  const graph = new GPUGraph();
  const inputBuffers: Record<string, Buffer> = {};
  const outputBuffers: Record<string, Buffer> = {};
  const inputs: Record<string, GPUVector> = {};
  const outputTargets: Record<string, GPUVector> = {};
  const guard = 777;
  try {
    const parameterInputs = {
      'class-setting': {
        format: 'uint32',
        values: getGPUPointCloudSurfacesParameterValues(),
        length: 1
      },
      'grid-setting': {
        format: 'float32',
        values: getGPUPointCloudGridParameterValues(SURFACE_GRID),
        length: 4
      }
    } as const;
    for (const [name, {format, values, length}] of Object.entries({
      cloud: {format: 'float32x3' as const, values: positions, length: classifications.length},
      classes: {format: 'uint32' as const, values: classifications, length: classifications.length},
      ...(empty ? {} : parameterInputs)
    })) {
      graph.addInput(name, gpuGraph.vector(format, {length}));
      const buffer = device.createBuffer({
        ...(length ? {data: values} : {byteLength: getGPUVectorFormatInfo(format).byteLength}),
        usage: Buffer.STORAGE | Buffer.COPY_DST
      });
      inputBuffers[name] = buffer;
      inputs[name] = new GPUVector({
        type: 'buffer',
        name,
        buffer,
        format,
        length,
        ownsBuffer: false
      });
    }
    for (const {value: name, format, length} of Object.values(operation.outputs)) {
      const data = format === 'uint32' ? new Uint32Array(length + 2) : new Float32Array(length + 2);
      data.fill(guard);
      const buffer = device.createBuffer({data, usage: Buffer.STORAGE | Buffer.COPY_SRC});
      outputBuffers[name] = buffer;
      outputTargets[name] = new GPUVector({
        type: 'buffer',
        name,
        format,
        buffer,
        length,
        byteOffset: 4,
        ownsBuffer: false
      });
    }
    graph.add(operation);
    const names = empty ? ALL_OUTPUTS : OUTPUT;
    const compiled = graph.compile(device, {outputs: Object.values(names)});
    const shiftedGrid = {...SURFACE_GRID, origin: [12, -2] as const};
    const zeroGrid = {...SURFACE_GRID, origin: [0, 0] as const};
    const checkTargets = async (expected: SurfaceRows) => {
      for (const port of Object.keys(names) as (keyof SurfaceRows)[]) {
        const buffer = outputBuffers[ALL_OUTPUTS[port]];
        expect(buffer.destroyed).toBe(false);
        const bytes = await buffer.readAsync();
        const rows =
          expected[port] instanceof Uint32Array
            ? new Uint32Array(bytes.buffer, bytes.byteOffset, CELL_COUNT + 2)
            : new Float32Array(bytes.buffer, bytes.byteOffset, CELL_COUNT + 2);
        expect(Array.from(rows)).toEqual([guard, ...expected[port], guard]);
      }
    };
    try {
      if (empty) {
        // The logical ranges are disjoint, but output targets cannot share a physical buffer.
        const sharedBuffer = device.createBuffer({
          byteLength: 256 + CELL_COUNT * 4,
          usage: Buffer.STORAGE
        });
        try {
          const target = (name: string, byteOffset: number) =>
            new GPUVector({
              type: 'buffer',
              name,
              format: 'float32',
              buffer: sharedBuffer,
              length: CELL_COUNT,
              byteOffset
            });
          await expect(
            compiled.run({
              inputs,
              outputTargets: {
                ...outputTargets,
                [OUTPUT.terrain]: target(OUTPUT.terrain, 0),
                [OUTPUT.surface]: target(OUTPUT.surface, 256)
              }
            })
          ).rejects.toThrow('Expression output targets must not alias inputs or earlier outputs');
        } finally {
          sharedBuffer.destroy();
        }
      }
      const result = await compiled.run({inputs, outputTargets});
      for (const name of Object.values(names)) expect(result[name]).toBe(outputTargets[name]);
      if (!empty) {
        await checkTargets(computeSurfacesReference(positions, classifications, SURFACE_GRID));
        inputBuffers['class-setting'].write(
          getGPUPointCloudSurfacesParameterValues({groundClass: 5})
        );
        inputBuffers['grid-setting'].write(getGPUPointCloudGridParameterValues(shiftedGrid));
        await compiled.run({inputs, outputTargets});
        await checkTargets(computeSurfacesReference(positions, classifications, shiftedGrid, 5));

        inputBuffers['class-setting'].write(getGPUPointCloudSurfacesParameterValues());
        inputBuffers['grid-setting'].write(getGPUPointCloudGridParameterValues(zeroGrid));
        await compiled.run({inputs, outputTargets});
        await checkTargets(computeSurfacesReference(positions, classifications, zeroGrid));

        // A graph vector can contain invalid words without passing the host packer.
        inputBuffers['grid-setting'].write(Float32Array.of(0, 0, 0, 0));
        await compiled.run({inputs, outputTargets});
      }
    } finally {
      compiled.destroy();
      operation.destroy();
    }
    await checkTargets(
      computeSurfacesReference(new Float32Array(), new Uint32Array(), SURFACE_GRID)
    );
  } finally {
    for (const buffer of [...Object.values(inputBuffers), ...Object.values(outputBuffers)]) {
      buffer.destroy();
    }
  }
});
