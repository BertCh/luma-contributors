// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPUTensorFieldEigenParameterValues,
  GPUTensorFieldEigen,
  GPUTensorFieldEigenOperation,
  GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS,
  GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS as VALIDITY_FLAGS
} from '../../../src/raster-analysis/tensor-field/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  computeStructureTensorOracle,
  GRADED_COUPLED_EIGENVALUES,
  GRADED_COUPLED_SMALL_DIRECTIONS,
  GRADED_COUPLED_TENSOR,
  packRotatedTensor,
  solveTensorOracle,
  THREE_DIMENSIONAL_FRAME
} from './tensor-field-eigen-oracle';

const OUTPUT_NAMES = {
  eigenvalues: 'eigenvalues',
  eigenvectors: 'eigenvectors',
  axes: 'axes',
  anisotropy: 'anisotropy',
  superquadric: 'superquadric',
  validity: 'validity'
} as const;

type TensorResult = {[Name in keyof typeof OUTPUT_NAMES]: ArrayLike<number>};

/** Default solver tolerance is 1e-6. The residual and orthogonality checks allow float32 roundoff. */
function expectWithin(actual: number, expected: number, allowance: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(allowance);
}

function dot(first: readonly number[], second: readonly number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function expectTensorRows(
  result: TensorResult,
  inputs: readonly (ArrayLike<number> | null)[],
  dimension: 2 | 3
): void {
  for (const [row, triangle] of inputs.entries()) {
    const values = Array.from(result.eigenvalues).slice(row * dimension, (row + 1) * dimension);
    const axes = Array.from(result.axes).slice(row * dimension, (row + 1) * dimension);
    const vectors = Array.from(result.eigenvectors).slice(
      row * dimension ** 2,
      (row + 1) * dimension ** 2
    );
    const anisotropy = Array.from(result.anisotropy).slice(row * 4, (row + 1) * 4);
    const superquadric = Array.from(result.superquadric).slice(row * 4, (row + 1) * 4);
    const status = result.validity[row];
    if (triangle === null) {
      expect(status).toBe(0);
      expect(
        [...values, ...axes, ...vectors, ...anisotropy, ...superquadric].every(Number.isNaN)
      ).toBe(true);
      continue;
    }
    const expected = solveTensorOracle(triangle, dimension);
    const scale = Math.max(...Array.from(triangle, Math.abs));
    const iterationCount =
      (status & VALIDITY_FLAGS.iterationCountMask) >>> VALIDITY_FLAGS.iterationCountShift;
    expect(iterationCount).toBeLessThanOrEqual(GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS);
    expect(status).toBe(
      (iterationCount << VALIDITY_FLAGS.iterationCountShift) |
        VALIDITY_FLAGS.validity |
        VALIDITY_FLAGS.converged
    );
    const columns = Array.from({length: dimension}, (_, axis) =>
      vectors.slice(axis * dimension, (axis + 1) * dimension)
    );
    for (let axis = 0; axis < dimension; axis++) {
      expectWithin(values[axis], expected.eigenvalues[axis], 2e-5 * scale);
      expectWithin(axes[axis], expected.axes[axis], 3e-4 * Math.sqrt(scale));
      if (axis > 0) expect(values[axis]).toBeLessThanOrEqual(values[axis - 1]);
      const eigenvector = columns[axis];
      if (axis + 1 < dimension) {
        const dominant = eigenvector.reduce((selected, value) =>
          Math.abs(value) > Math.abs(selected) ? value : selected
        );
        expect(dominant).toBeGreaterThan(0);
      }
      for (let column = 0; column < dimension; column++) {
        expectWithin(dot(eigenvector, columns[column]), axis === column ? 1 : 0, 3e-6);
      }
      for (let component = 0; component < dimension; component++) {
        const matrixRow = Array.from(
          expected.matrix.subarray(component * dimension, (component + 1) * dimension)
        );
        expectWithin(
          dot(matrixRow, eigenvector),
          values[axis] * eigenvector[component],
          2e-5 * scale
        );
      }
    }
    const [first, second, third] = columns;
    const determinant =
      dimension === 2
        ? first[0] * second[1] - first[1] * second[0]
        : dot(third, [
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0]
          ]);
    expectWithin(determinant, 1, 3e-6);
    for (let measure = 0; measure < 4; measure++) {
      expectWithin(anisotropy[measure], expected.anisotropy[measure], 2e-5);
    }
  }
}

async function runPackedTensorRows(
  device: Device,
  dimension: 2 | 3,
  inputs: readonly number[][],
  maximumIterations?: number,
  convergenceTolerance?: number
): Promise<TensorResult> {
  const operation = new GPUTensorFieldEigenOperation({
    dimension,
    tensorCount: inputs.length,
    maximumIterations,
    tensors: 'tensors',
    parameters: 'parameters',
    output: OUTPUT_NAMES
  });
  const result = await runOperationGraph(device, {
    inputs: {
      tensors: {format: 'float32', values: Float32Array.from(inputs.flat())},
      parameters: {
        format: 'float32',
        values: getGPUTensorFieldEigenParameterValues({convergenceTolerance})
      }
    },
    operations: [operation],
    outputs: Object.values(OUTPUT_NAMES)
  });
  return {
    eigenvalues: result['eigenvalues'],
    eigenvectors: result['eigenvectors'],
    axes: result['axes'],
    anisotropy: result['anisotropy'],
    superquadric: result['superquadric'],
    validity: result['validity']
  };
}

it.each([
  2, 3
] as const)('matches float64 eigenpairs, glyphs and anisotropy for %iD tensors', async dimension => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs =
    dimension === 2
      ? [
          [3, -2, 3],
          [-2, 1, -2],
          [1, 0, 1],
          [0, 0, 0],
          [3e-35, -2e-35, 3e-35],
          [8e37, 7e37, 8e37],
          [2e20, 0, -1e-25],
          [3e38, 3e38, 3e38],
          [1, NaN, 1]
        ]
      : [
          packRotatedTensor([9, 4, 1], THREE_DIMENSIONAL_FRAME),
          packRotatedTensor([7, 2, -5], THREE_DIMENSIONAL_FRAME),
          packRotatedTensor([5, 5, 1], THREE_DIMENSIONAL_FRAME),
          packRotatedTensor([5, 2.000002, 2], THREE_DIMENSIONAL_FRAME),
          [3, 0, 0, 3, 0, 3],
          [9, 0, 0, 4, 0, 1],
          [0, 0, 0, 0, 0, 0]
        ];
  const result = await runPackedTensorRows(device, dimension, inputs);
  const expected = inputs.map(input => Float32Array.from(input));
  expectTensorRows(
    result,
    expected.map((triangle, index) => (dimension === 2 && index >= 7 ? null : triangle)),
    dimension
  );
  if (dimension === 2) {
    // A norm-scaled residual alone would pass if this small but normal eigenvalue flushed to zero.
    expect(result.eigenvalues[13]).toBe(Math.fround(-1e-25));
  } else {
    // Same packed order as GPUPointCloudFeatures and GPUSplatPrincipalAxes.
    expect(Array.from(result.eigenvalues).slice(15, 18)).toEqual([9, 4, 1]);
  }
});

const ONE_SWEEP = 1 << VALIDITY_FLAGS.iterationCountShift;

it.each([
  0,
  2 ** -100
])('keeps the unit eigenpairs of a graded tensor at tolerance %s', async tolerance => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = [2 ** 90, 0, 0, 0, 1, 0];
  const result = await runPackedTensorRows(device, 3, [input], undefined, tolerance);
  expect(Array.from(result.validity)).toEqual([
    ONE_SWEEP | VALIDITY_FLAGS.validity | VALIDITY_FLAGS.converged
  ]);
  expect(result.eigenvalues[0]).toBe(2 ** 90);
  expectWithin(result.eigenvalues[1], 1, 2e-6);
  expectWithin(result.eigenvalues[2], -1, 2e-6);
  expectWithin(result.axes[1], 1, 2e-6);
  expectWithin(result.axes[2], 1, 2e-6);
  expectTensorRows(result, [input], 3);
});

it('resolves both small eigenpairs in a coupled graded tensor at zero tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runPackedTensorRows(device, 3, [GRADED_COUPLED_TENSOR], undefined, 0);
  expect(result.validity[0] & (VALIDITY_FLAGS.validity | VALIDITY_FLAGS.converged)).toBe(3);
  for (const [axis, value] of GRADED_COUPLED_EIGENVALUES.entries()) {
    if (axis === 0) {
      expect(result.eigenvalues[axis]).toBe(value);
      continue;
    }
    expectWithin(result.eigenvalues[axis], value, 2e-6);
    expectWithin(result.axes[axis], 1, 2e-6);
    const vector = Array.from(result.eigenvectors).slice(3 * axis, 3 * axis + 3);
    expectWithin(dot(vector, vector), 1, 2e-6);
    expectWithin(Math.abs(dot(vector, GRADED_COUPLED_SMALL_DIRECTIONS[axis - 1])), 1, 2e-6);
    // The last two rows of Av = lambda v, in units of the small block.
    const [first, second, third] = vector;
    expectWithin(first + third, value * second, 2e-6);
    expectWithin(second, value * third, 2e-6);
  }
});

it('preserves an isolated normal eigenvalue and semiaxis beside extreme entries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const tiny = -(2 ** -126);
  const huge = 2 ** 126;
  const diagonal = await runPackedTensorRows(device, 2, [[huge, 0, tiny]], 0, 0);
  expect(diagonal.validity[0]).toBe(3);
  expect(diagonal.eigenvalues[1]).toBe(tiny);
  expectWithin(diagonal.axes[1], 2 ** -63, 2e-6 * 2 ** -63);

  // The large block needs scaling, but the isolated entry still belongs in the original units.
  const blocked = await runPackedTensorRows(device, 3, [[huge, huge / 2, 0, huge, 0, tiny]], 1, 0);
  expect(blocked.validity[0]).toBe(ONE_SWEEP | 3);
  expectWithin(blocked.eigenvalues[0], huge * 1.5, 3e-6 * huge);
  expectWithin(blocked.eigenvalues[1], huge * 0.5, 3e-6 * huge);
  expect(blocked.eigenvalues[2]).toBe(tiny);
  expectWithin(blocked.axes[2], 2 ** -63, 2e-6 * 2 ** -63);
});

it('publishes superquadric exponents and pole axes from the signed spectrum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixtures = [
    // Kindlmann Eq. 7, gamma = 1. The first row has equal linear and planar coefficients.
    [
      [4, 2, 1],
      [5 / 7, 5 / 7, 5 / 7, 0]
    ],
    [
      [-1, -2, -5],
      [3 / 4, 5 / 8, 5 / 8, 2]
    ],
    // Schultz and Kindlmann Fig. 5(d). Exercise all three positive-dominant triangles,
    // sign reversal and the central hybrid superquadric.
    [
      [4, 2, -1],
      [0.5, 2.5, 2.5, 2]
    ],
    [
      [4, 1, -2],
      [0.25, 3, 2.5, 2]
    ],
    [
      [4, -1, -2],
      [0.75, 3, 2.5, 0]
    ],
    [
      [1, -2, -4],
      [0.5, 2.5, 2.5, 0]
    ],
    [
      [4, 0, -4],
      [0, 4, 2, 2]
    ],
    [
      [0, 0, 0],
      [1, 1, 1, 0]
    ]
  ];
  const result = await runPackedTensorRows(
    device,
    3,
    fixtures.map(([[major, middle, minor]]) => [major, 0, 0, middle, 0, minor]),
    0,
    0
  );
  expect(Array.from(result.validity)).toEqual(fixtures.map(() => 3));
  for (const [index, expected] of fixtures.flatMap(([, shape]) => shape).entries()) {
    expectWithin(result.superquadric[index], expected, 3e-6);
  }
  const planar = await runPackedTensorRows(device, 2, [
    [4, 0, 2],
    [4, 0, -2],
    [4, 0, 4]
  ]);
  expect(Array.from(planar.superquadric)).toEqual([0.5, 0.5, 0.5, 0, 3, 3, 3, 0, 1, 1, 1, 0]);
});

it('preserves large finite anisotropy and detects spectral overflow before tolerance exit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumFloat32 = Math.fround((2 - 2 ** -23) * 2 ** 127);
  const inputs = [
    [2 ** 126, 0, 0],
    [maximumFloat32, 0, maximumFloat32],
    [maximumFloat32, 2 ** 107, maximumFloat32],
    [-maximumFloat32, 2 ** 107, -maximumFloat32]
  ];
  const result = await runPackedTensorRows(device, 2, inputs);
  expect(Array.from(result.validity)).toEqual([3, 3, 0, 0]);
  expect(Array.from(result.eigenvalues).slice(0, 4)).toEqual([
    2 ** 126,
    0,
    maximumFloat32,
    maximumFloat32
  ]);
  for (const [index, expected] of [1, 1, 0, 0, 0, 0, 1, 0].entries()) {
    expectWithin(result.anisotropy[index], expected, 2e-6);
  }
  expectTensorRows(result, [inputs[0], inputs[1], null, null], 2);
});

it('counts a converged sweep in 2D and publishes the partially diagonalized 3D iterate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const noWork = await runPackedTensorRows(device, 2, [[1, 1, 1]], 0, 0);
  expect(noWork.validity[0]).toBe(VALIDITY_FLAGS.validity | VALIDITY_FLAGS.iterationLimitReached);
  expect(Array.from(noWork.eigenvalues)).toEqual([1, 1]);
  const planar = await runPackedTensorRows(device, 2, [[3, -2, 3]], 1);
  expect(Array.from(planar.validity)).toEqual([
    ONE_SWEEP | VALIDITY_FLAGS.validity | VALIDITY_FLAGS.converged
  ]);
  expectTensorRows(planar, [[3, -2, 3]], 2);
  const dense = await runPackedTensorRows(device, 3, [[3, 1, 2, 5, -1, 7]], 1);
  expect(Array.from(dense.validity)).toEqual([
    ONE_SWEEP | VALIDITY_FLAGS.validity | VALIDITY_FLAGS.iterationLimitReached
  ]);
  // Float64 similarities Pᵀ A P for planes (0,1), (0,2), (1,2) using atan angles.
  // The first off-diagonal survives at about 0.06094, so one sweep is deliberately insufficient.
  const firstDiagonal = [7.939232883960057, 5.405738470102853, 1.6550286459370898];
  const firstColumns = [
    [0.3330672344313676, -0.20056421802966373, 0.9213252475615709],
    [0.40262132188349303, 0.9138090524857364, 0.05337683729773911],
    [0.8526208351389433, -0.3531671134764251, -0.385111284495405]
  ];
  for (const [axis, expected] of firstDiagonal.entries()) {
    expectWithin(dense.eigenvalues[axis], expected, 5e-6);
    expectWithin(dense.axes[axis], Math.sqrt(expected), 3e-6);
    const vector = Array.from(dense.eigenvectors).slice(3 * axis, 3 * axis + 3);
    expectWithin(Math.abs(dot(vector, firstColumns[axis])), 1, 3e-6);
  }
});

const PREFIX = 3;
const SENTINEL = 123;

function makeBufferFixture(device: Device, count: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
  function port<Format extends 'float32' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    values: readonly number[]
  ) {
    const components = format === 'float32x4' ? 4 : 1;
    const packed = [...Array(PREFIX).fill(SENTINEL), ...values, SENTINEL];
    const data = format === 'uint32' ? Uint32Array.from(packed) : Float32Array.from(packed);
    const buffer = device.createBuffer({id, data, usage});
    buffers.push(buffer);
    const handle = graph.importBuffer({id, usage, byteLength: buffer.byteLength}, buffer);
    return {
      buffer,
      view: graph.createDataView(handle, {
        format,
        byteOffset: PREFIX * 4,
        length: values.length / components
      })
    };
  }
  const scratch = (length: number) => Array(length).fill(SENTINEL) as number[];
  const eigenvalues = port('eigenvalues', 'float32', scratch(count * 2));
  const eigenvectors = port('eigenvectors', 'float32', scratch(count * 4));
  const axes = port('axes', 'float32', scratch(count * 2));
  const anisotropy = port('anisotropy', 'float32x4', scratch(count * 4));
  const superquadric = port('superquadric', 'float32x4', scratch(count * 4));
  const validity = port('validity', 'uint32', scratch(count));
  const parameters = port(
    'parameters',
    'float32',
    Array.from(getGPUTensorFieldEigenParameterValues())
  );
  async function read(): Promise<TensorResult> {
    const packed = await Promise.all([
      readFloat32(eigenvalues.buffer),
      readFloat32(eigenvectors.buffer),
      readFloat32(axes.buffer),
      readFloat32(anisotropy.buffer),
      readFloat32(superquadric.buffer),
      readUint32(validity.buffer)
    ]);
    const [valueRows, vectorRows, axisRows, measureRows, shapeRows, validityRows] = packed.map(
      result => {
        expect(result.slice(0, PREFIX)).toEqual(scratch(PREFIX));
        expect(result.at(-1)).toBe(SENTINEL);
        return result.slice(PREFIX, -1);
      }
    );
    return {
      eigenvalues: valueRows,
      eigenvectors: vectorRows,
      axes: axisRows,
      anisotropy: measureRows,
      superquadric: shapeRows,
      validity: validityRows
    };
  }
  return {
    graph,
    port,
    read,
    parameters,
    output: {
      eigenvalues: eigenvalues.view,
      eigenvectors: eigenvectors.view,
      axes: axes.view,
      anisotropy: anisotropy.view,
      superquadric: superquadric.view,
      validity: validity.view
    },
    destroy: () => buffers.forEach(buffer => buffer.destroy())
  };
}

it('publishes the last iterate at zero sweeps and rewrites every output on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeBufferFixture(device, 2);
  const {graph, port, parameters, output, read} = fixture;
  const tensors = port('tensors', 'float32', [4, 0.001, 2, 2, 0, 1]);
  const mask = port('mask', 'uint32', [1, 7]);
  graph.add(
    new GPUTensorFieldEigen({
      dimension: 2,
      tensorCount: 2,
      maximumIterations: 0,
      tensors: tensors.view,
      mask: mask.view,
      output,
      parameters: parameters.view
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    const limited = await read();
    expect(limited.validity).toEqual([
      VALIDITY_FLAGS.validity | VALIDITY_FLAGS.iterationLimitReached,
      VALIDITY_FLAGS.validity | VALIDITY_FLAGS.converged
    ]);
    expect(limited.eigenvalues).toEqual([4, 2, 2, 1]);
    for (const [index, component] of [1, 0, 0, 1, 1, 0, 0, 1].entries()) {
      expectWithin(limited.eigenvectors[index], component, 3e-6);
    }
    parameters.buffer.write(
      getGPUTensorFieldEigenParameterValues({convergenceTolerance: 1e-3}),
      PREFIX * 4
    );
    mask.buffer.write(new Uint32Array([1, 0]), PREFIX * 4);
    submitGraph(device, compiled);
    const converged = await read();
    expect(converged.validity).toEqual([3, 0]);
    expectTensorRows(converged, [[4, 0, 2], null], 2);
    parameters.buffer.write(new Float32Array([NaN]), PREFIX * 4);
    submitGraph(device, compiled);
    expectTensorRows(await read(), [null, null], 2);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('smooths calibrated raster gradient outer products with clipped bounds and nodata', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeBufferFixture(device, 6);
  const {graph, port, output, parameters, read} = fixture;
  const columnValues = port('column', 'float32', [2, 0, 1, -99, 1, 3]);
  const rowValues = port('row', 'float32', [2, -2, 3, 20, 4, -1]);
  const rowValidity = port('row-validity', 'uint32', [1, 1, 0, 1, 1, 1]);
  graph.add(
    new GPUTensorFieldEigen({
      dimension: 2,
      gradient: {
        grid: makeGPURasterMetadata({width: 3, height: 2}),
        smoothingRadius: 1,
        column: {
          id: 'column',
          format: 'float32',
          storage: {kind: 'buffer', values: columnValues.view},
          scale: 2,
          offset: -2,
          noDataValue: -99
        },
        row: {
          id: 'row',
          format: 'float32',
          storage: {kind: 'buffer', values: rowValues.view},
          validity: rowValidity.view
        }
      },
      parameters: parameters.view,
      output
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    const oracle = computeStructureTensorOracle(
      3,
      2,
      1,
      [2, -2, 0, NaN, 0, 4],
      [2, -2, NaN, 20, 4, -1]
    );
    expectTensorRows(await read(), oracle, 2);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('rejects a one-cell raster gradient whose outer product exceeds float32 range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeBufferFixture(device, 1);
  const {graph, port, output, parameters, read} = fixture;
  const column = port('column', 'float32', [2 ** 126]);
  const row = port('row', 'float32', [0]);
  const validity = port('gradient-validity', 'uint32', [1]);
  graph.add(
    new GPUTensorFieldEigen({
      dimension: 2,
      gradient: {
        grid: makeGPURasterMetadata({width: 1, height: 1}),
        column: {
          id: 'column',
          format: 'float32',
          storage: {kind: 'buffer', values: column.view},
          validity: validity.view
        },
        row: {
          id: 'row',
          format: 'float32',
          storage: {kind: 'buffer', values: row.view},
          validity: validity.view
        }
      },
      parameters: parameters.view,
      output
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    expectTensorRows(await read(), [null], 2);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});
