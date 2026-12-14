// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPUTensorFieldEigenParameterValues,
  GPUTensorFieldEigen,
  GPUTensorFieldEigenOperation,
  GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT,
  type GPUTensorFieldEigenProps,
  type GPUTensorFieldEigenRasterGradient
} from '../../../src/raster-analysis/tensor-field/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeStructureTensorOracle,
  GRADED_COUPLED_EIGENVALUES,
  GRADED_COUPLED_SMALL_DIRECTIONS,
  GRADED_COUPLED_TENSOR,
  packRotatedTensor,
  solveTensorOracle,
  THREE_DIMENSIONAL_FRAME
} from './tensor-field-eigen-oracle';

function makeFixture(dimension: 2 | 3, tensorCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let counter = 0;
  const view = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `test-${counter++}`, format, length);
  const props = {
    dimension,
    tensorCount,
    tensors: view('float32', (tensorCount * dimension * (dimension + 1)) / 2),
    parameters: view('float32', 1),
    mask: view('uint32', tensorCount),
    output: {
      eigenvalues: view('float32', dimension * tensorCount),
      eigenvectors: view('float32', dimension ** 2 * tensorCount),
      axes: view('float32', dimension * tensorCount),
      anisotropy: view('float32x4', tensorCount),
      superquadric: view('float32x4', tensorCount),
      validity: view('uint32', tensorCount)
    }
  } satisfies GPUTensorFieldEigenProps;
  return {device, graph, view, props};
}

it('checks all packed layouts, bounds, required views and aliasing before declaring nodes', () => {
  const {device, props, view} = makeFixture(3);
  try {
    const {output} = props;
    const refusals: [Partial<GPUTensorFieldEigenProps>, RegExp][] = [
      [{dimension: 4 as 3}, /^tensor-field-eigen dimension must be an integer in \[2, 3\]/],
      [{tensorCount: -1}, /^tensor-field-eigen tensorCount must be an integer in \[0,/],
      [
        {tensorCount: GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT + 1},
        /tensor-field-eigen tensorCount/
      ],
      [
        {maximumIterations: 11},
        /^tensor-field-eigen maximumIterations must be an integer in \[0, 10\]/
      ],
      [
        {tensors: undefined},
        /^tensor-field-eigen tensors or gradient must supply exactly one input/
      ],
      [{tensors: view('float32', 11)}, /^tensor-field-eigen tensors must have 12 rows/],
      [
        {parameters: view('uint32', 1) as unknown as GraphDataView<'float32'>},
        /^tensor-field-eigen parameters must be packed.*float32/
      ],
      [{parameters: view('float32', 2)}, /^tensor-field-eigen parameters must have 1 rows/],
      [{mask: view('uint32', 1)}, /^tensor-field-eigen mask must have 2 rows/],
      [{output: undefined}, /^tensor-field-eigen output must supply the six result views/],
      [
        {output: {...output, eigenvalues: view('float32', 5)}},
        /^tensor-field-eigen output.eigenvalues must have 6 rows/
      ],
      [
        {output: {...output, eigenvectors: view('float32', 17)}},
        /^tensor-field-eigen output.eigenvectors must have 18 rows/
      ],
      [
        {output: {...output, axes: view('float32', 5)}},
        /^tensor-field-eigen output.axes must have 6 rows/
      ],
      [
        {
          output: {
            ...output,
            anisotropy: view('float32', 8) as unknown as GraphDataView<'float32x4'>
          }
        },
        /^tensor-field-eigen output.anisotropy must be packed.*float32x4/
      ],
      [
        {output: {...output, superquadric: view('float32x4', 1)}},
        /^tensor-field-eigen output.superquadric must have 2 rows/
      ],
      [
        {output: {...output, superquadric: output.anisotropy}},
        /^tensor-field-eigen .*output\.(anisotropy|superquadric).*output\.(anisotropy|superquadric)/
      ],
      [
        {output: {...output, validity: view('uint32', 1)}},
        /^tensor-field-eigen output.validity must have 2 rows/
      ],
      [
        {output: {...output, validity: props.mask}},
        /^tensor-field-eigen outputs must not share buffers with inputs: output.validity conflicts with mask/
      ],
      [
        {output: {...output, axes: output.eigenvalues}},
        /^tensor-field-eigen .*output\.(axes|eigenvalues).*output\.(axes|eigenvalues)/
      ]
    ];
    for (const [changes, message] of refusals) {
      expect(
        () => new GPUTensorFieldEigen({...props, ...changes} as GPUTensorFieldEigenProps)
      ).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('snaps construction shape, supports empty tensor batches and emits a bounded solve and shape pass', () => {
  const {device, graph, props} = makeFixture(3);
  const empty = makeFixture(2, 0);
  try {
    const mutableProps = {...props, maximumIterations: 3};
    const contributor = new GPUTensorFieldEigen(mutableProps);
    const originalOutput = props.output.eigenvalues;
    mutableProps.dimension = 2;
    mutableProps.maximumIterations = 9;
    mutableProps.output.eigenvalues = props.tensors;
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    const source = sources.get('tensor-field-eigen-solve')!;
    expect(contributor.estimatedCommandNodeCount).toBe(2);
    expect(nodes).toHaveLength(2);
    expect(source).toContain('fn getSymmetricEigen_3(');
    expect(source).toContain('if (hasTensorJacobiConverged(matrix, tolerance))');
    // Keep the original isolated diagonal even on implementations that flush scaled subnormals.
    expect(source).toContain('result.values[index] = originalDiagonal[index]');
    expect(source.indexOf('result.values[index] = originalDiagonal[index]')).toBeLessThan(
      source.indexOf('// Selection sort')
    );
    expect(source).not.toContain('tolerance * tolerance * diagonal');
    expect(sources.constantsById.get('tensor-field-eigen-solve')?.['MAXIMUM_ITERATIONS']).toBe(3);
    for (const configuration of sources.getConfigurations('tensor-field-eigen-solve')) {
      expect(getStorageBindingCount(configuration.source)).toBe(8);
    }
    for (const configuration of sources.getConfigurations('tensor-field-eigen-superquadric')) {
      expect(getStorageBindingCount(configuration.source)).toBe(3);
    }
    expect(nodes[1].resources).toContainEqual(expect.objectContaining({buffer: originalOutput}));
    expect(nodes[1].resources).toContainEqual(
      expect.objectContaining({buffer: props.output.superquadric})
    );
    expect(nodes[0].resources).toContainEqual(expect.objectContaining({buffer: originalOutput}));
    expect(() => contributor.getCommandNodes(empty.graph)).toThrow(
      /^tensor-field-eigen views must belong to the target graph/
    );
    const emptyContributor = new GPUTensorFieldEigen(empty.props);
    expect(emptyContributor.estimatedCommandNodeCount).toBe(0);
    expect(emptyContributor.getCommandNodes(empty.graph)).toEqual([]);
  } finally {
    device.destroy();
    empty.device.destroy();
  }
});

it('preflights the actual binding lengths on the target device', () => {
  const {device, graph, props} = makeFixture(3);
  try {
    const contributor = new GPUTensorFieldEigen(props);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 48});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^tensor-field-eigen eigenvectors chunk 0 needs 72 bytes in one binding \(limit 48\)/
    );
  } finally {
    device.destroy();
  }
});

it('validates gradient bands and radius, and compiles a bounded local smoothing pass', () => {
  const {device, graph, props, view} = makeFixture(2, 6);
  try {
    const gradient: GPUTensorFieldEigenRasterGradient = {
      grid: makeGPURasterMetadata({width: 3, height: 2}),
      smoothingRadius: 4,
      column: {
        id: 'column',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 6)}
      },
      row: {id: 'row', format: 'float32', storage: {kind: 'buffer', values: view('float32', 6)}}
    };
    const gradientProps = {
      dimension: 2 as const,
      parameters: props.parameters,
      output: props.output,
      gradient
    };
    expect(
      () =>
        new GPUTensorFieldEigen({
          ...gradientProps,
          tensors: props.tensors
        } as unknown as GPUTensorFieldEigenProps)
    ).toThrow(/^tensor-field-eigen tensors or gradient must supply exactly one input/);
    expect(
      () =>
        new GPUTensorFieldEigen({
          ...gradientProps,
          dimension: 3
        } as unknown as GPUTensorFieldEigenProps)
    ).toThrow(/^tensor-field-eigen dimension must be 2 for gradient input/);
    const refusals: [Partial<GPUTensorFieldEigenRasterGradient>, RegExp][] = [
      [
        {column: {...gradient.column, storage: {kind: 'buffer'}} as GPURasterBand},
        /^tensor-field-eigen gradient.column.storage.values must supply a packed raster view/
      ],
      [
        {row: {...gradient.row, storage: {kind: 'texture'}} as GPURasterBand},
        /^tensor-field-eigen gradient.row.storage.view must supply a raster texture view/
      ],
      [{grid: undefined}, /^tensor-field-eigen gradient.grid must provide raster metadata/],
      [{row: undefined}, /^tensor-field-eigen gradient.row must be a raster band with storage/],
      [
        {column: {...gradient.column, scale: 1e40}},
        /^tensor-field-eigen gradient.column.scale must fit in finite float32/
      ],
      [
        {row: {...gradient.row, offset: -1e40}},
        /^tensor-field-eigen gradient.row.offset must fit in finite float32/
      ],
      [
        {smoothingRadius: 5},
        /^tensor-field-eigen gradient.smoothingRadius must be an integer in \[0, 4\]/
      ],
      [
        {grid: {...gradient.grid, height: 0}},
        /^tensor-field-eigen gradient grid dimensions must be positive integers/
      ],
      [
        {column: undefined},
        /^tensor-field-eigen gradient.column must be a raster band with storage/
      ],
      [
        {row: {...gradient.row, validity: view('uint32', 5)}},
        /^tensor-field-eigen gradient.row.validity must have 6 rows/
      ]
    ];
    for (const [changes, message] of refusals) {
      expect(
        () => new GPUTensorFieldEigen({...gradientProps, gradient: {...gradient, ...changes}})
      ).toThrow(message);
    }
    const contributor = new GPUTensorFieldEigen(gradientProps);
    gradient.smoothingRadius = 0;
    gradient.grid.width = 1;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(5);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    // The published band conversions contribute the first two nodes.
    const sources = getParsedKernelSources(nodes.slice(2));
    expect(sources.constantsById.get('tensor-field-eigen-structure')).toMatchObject({
      WIDTH: 3,
      HEIGHT: 2,
      RADIUS: 4
    });
    expect(sources.get('tensor-field-eigen-solve')).toContain('fn getSymmetricEigen_2(');
  } finally {
    device.destroy();
  }
});

it('can retry a corrected raster on the same graph after an oversized conversion', () => {
  const {device, graph, view, props} = makeFixture(2);
  try {
    const makeContributor = (width: number) =>
      new GPUTensorFieldEigen({
        dimension: 2,
        parameters: props.parameters,
        gradient: {
          grid: makeGPURasterMetadata({width, height: 1}),
          column: {
            id: 'column',
            format: 'float32',
            scale: 2,
            storage: {kind: 'buffer', values: view('float32', width)}
          },
          row: {
            id: 'row',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', width)}
          }
        },
        output: {
          eigenvalues: view('float32', 2 * width),
          eigenvectors: view('float32', 4 * width),
          axes: view('float32', 2 * width),
          anisotropy: view('float32x4', width),
          superquadric: view('float32x4', width),
          validity: view('uint32', width)
        }
      });
    expect(() => graph.add(makeContributor(524_281))).toThrow(
      /^tensor-field-eigen gradient.grid.width conversion workgroups.*65535/
    );
    expect(() => graph.add(makeContributor(5))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs per-frame tolerance and declares the graph operation outputs', () => {
  const target = new Float32Array([9, 9]);
  expect(getGPUTensorFieldEigenParameterValues({convergenceTolerance: 0}, target)).toBe(target);
  expect([...target]).toEqual([0, 9]);
  expect(getGPUTensorFieldEigenParameterValues()[0]).toBe(Math.fround(1e-6));
  for (const convergenceTolerance of [-1, NaN, Infinity, 0.01]) {
    expect(() => getGPUTensorFieldEigenParameterValues({convergenceTolerance})).toThrow(
      /^tensor-field-eigen convergenceTolerance must be finite and in \[0, 1e-3\]/
    );
  }
  expect(() => getGPUTensorFieldEigenParameterValues({}, new Float32Array(0))).toThrow(
    /^tensor-field-eigen target must have at least 1 float32 rows/
  );
  const operation = new GPUTensorFieldEigenOperation({
    dimension: 3,
    tensorCount: 2,
    maximumIterations: 0,
    tensors: 'tensors',
    parameters: 'parameters',
    output: {
      eigenvalues: 'values',
      eigenvectors: 'vectors',
      axes: 'axes',
      anisotropy: 'measures',
      superquadric: 'shape',
      validity: 'valid'
    }
  });
  expect(operation.getOutput('eigenvectors')).toEqual({
    value: 'vectors',
    format: 'float32',
    length: 18
  });
  expect(operation.getOutput('superquadric')).toEqual({
    value: 'shape',
    format: 'float32x4',
    length: 2
  });
  operation.destroy();
});

it('checks the two small oracle eigenpairs when the large axis is coupled', () => {
  const {eigenvalues, eigenvectors} = solveTensorOracle(GRADED_COUPLED_TENSOR, 3);
  expect(eigenvalues[0]).toBe(GRADED_COUPLED_EIGENVALUES[0]);
  for (const [index, direction] of GRADED_COUPLED_SMALL_DIRECTIONS.entries()) {
    const axis = index + 1;
    expect(eigenvalues[axis]).toBeCloseTo(GRADED_COUPLED_EIGENVALUES[axis], 14);
    const alignment = direction.reduce(
      (sum, component, coordinate) => sum + component * eigenvectors[axis][coordinate],
      0
    );
    expect(Math.abs(alignment)).toBeCloseTo(1, 14);
  }
});

it('checks the float64 oracle against rotated and indefinite tensors with known answers', () => {
  const rotated = solveTensorOracle(packRotatedTensor([9, 4, 1], THREE_DIMENSIONAL_FRAME), 3);
  for (const [axis, exact] of [9, 4, 1].entries()) {
    expect(rotated.eigenvalues[axis]).toBeCloseTo(exact, 12);
    expect(rotated.axes[axis]).toBeCloseTo(Math.sqrt(exact), 12);
    const alignment = rotated.eigenvectors[axis].reduce(
      (sum, value, component) => sum + value * THREE_DIMENSIONAL_FRAME[axis][component],
      0
    );
    expect(Math.abs(alignment)).toBeCloseTo(1, 12);
  }
  expect(rotated.anisotropy[1]).toBeCloseTo(5 / 14, 12);
  expect(rotated.anisotropy[2]).toBeCloseTo(6 / 14, 12);
  expect(rotated.anisotropy[3]).toBeCloseTo(3 / 14, 12);
  const signed = solveTensorOracle([0, -4, 0], 2);
  expect(signed.eigenvalues[0]).toBeCloseTo(4, 12);
  expect(signed.eigenvalues[1]).toBeCloseTo(-4, 12);
  expect(signed.anisotropy[0]).toBeCloseTo(Math.SQRT2, 12);
  expect(signed.anisotropy.slice(1)).toEqual([0, 1, 0]);
  expect(solveTensorOracle([0, 0, 0], 2).anisotropy).toEqual([0, 0, 0, 0]);
});

it('checks the oracle against the existing covariance order and a graded diagonal block', () => {
  expect(solveTensorOracle([9, 0, 0, 4, 0, 1], 3).eigenvalues).toEqual([9, 4, 1]);
  const graded = solveTensorOracle([2 ** 90, 0, 0, 0, 1, 0], 3);
  expect(graded.eigenvalues[0]).toBe(2 ** 90);
  expect(graded.eigenvalues[1]).toBeCloseTo(1, 12);
  expect(graded.eigenvalues[2]).toBeCloseTo(-1, 12);
  expect(graded.axes[1]).toBeCloseTo(1, 12);
  expect(graded.axes[2]).toBeCloseTo(1, 12);
});

it('averages outer products before smoothing and keeps no-data centers invalid', () => {
  const tensors = computeStructureTensorOracle(3, 1, 1, [1, -1, NaN], [2, -2, 10]);
  expect(tensors).toEqual([[1, 2, 4], [1, 2, 4], null]);
  const {eigenvalues} = solveTensorOracle(tensors[0]!, 2);
  expect(eigenvalues[0]).toBeCloseTo(5, 12);
  expect(eigenvalues[1]).toBeCloseTo(0, 12);
});
