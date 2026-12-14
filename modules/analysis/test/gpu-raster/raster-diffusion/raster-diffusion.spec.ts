// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterDiffusionParameterValues,
  GPURasterDiffusion,
  GPU_RASTER_DIFFUSION_PARAMETER_LENGTH,
  type GPURasterDiffusionParameterOptions,
  type GPURasterDiffusionProps
} from '../../../src/raster-analysis/raster-diffusion/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  getAnalyticDiffusionVariance,
  getGaussianRaster,
  getNeumannCosineRaster,
  getRasterHorizontalVariance,
  getRasterMass,
  stepBackwardEuler,
  stepExplicit
} from './raster-diffusion-oracle';

const PREFIX = 3;
const SENTINEL = -17;

type FixtureOptions = Pick<
  GPURasterDiffusionProps,
  | 'stepCount'
  | 'maximumTimeStep'
  | 'maximumDiffusivity'
  | 'boundary'
  | 'method'
  | 'maximumIterations'
> & {
  width: number;
  height: number;
  cellSize?: number;
  initial: readonly number[];
  parameters: GPURasterDiffusionParameterOptions;
  diffusivityCodes?: readonly number[];
  diffusivityScale?: number;
  diffusivityOffset?: number;
  source?: readonly number[];
  validity?: readonly number[];
  stateNoDataValue?: number;
};

function createFixture(device: Device, options: FixtureOptions) {
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata(options);
  const cellCount = grid.width * grid.height;
  const buffers: Buffer[] = [];
  const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
  function createPort<Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: readonly number[]
  ): {buffer: Buffer; view: GraphDataView<Format>} {
    const data = [...Array(PREFIX).fill(format === 'float32' ? SENTINEL : 57), ...values];
    const buffer = device.createBuffer({
      data: format === 'float32' ? Float32Array.from(data) : Uint32Array.from(data),
      usage
    });
    buffers.push(buffer);
    const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);
    const view = graph.createDataView(handle, {
      format,
      byteOffset: PREFIX * 4,
      length: values.length
    });
    return {buffer, view};
  }
  const state = createPort('state', 'float32', options.initial);
  const alternate = createPort('alternate', 'float32', Array(cellCount).fill(SENTINEL));
  const validity = options.validity && createPort('state-validity', 'uint32', options.validity);
  const diffusivity =
    options.diffusivityCodes && createPort('diffusivity', 'uint32', options.diffusivityCodes);
  const source = options.source && createPort('source', 'float32', options.source);
  const mass = options.boundary !== 'dirichlet' && createPort('mass', 'float32', [0, 0, 0, 0]);
  const massConserved = mass && createPort('mass-conserved', 'uint32', [99]);
  const status = {
    converged: createPort('converged', 'uint32', [99]),
    complete: createPort('complete', 'uint32', [99]),
    iterationCount: createPort('iteration-count', 'uint32', [0xffffffff]),
    iterationLimitReached: createPort('iteration-limit', 'uint32', [99]),
    approximation: createPort('approximation', 'uint32', [99]),
    invalidCount: createPort('invalid-count', 'uint32', [99])
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_RASTER_DIFFUSION_PARAMETER_LENGTH,
    values: getGPURasterDiffusionParameterValues(options.parameters)
  });
  graph.add(
    new GPURasterDiffusion({
      ...options,
      grid,
      parameters: parameters.importToGraph(graph),
      state: {
        id: 'state',
        format: 'float32',
        storage: {kind: 'buffer', values: state.view},
        validity: validity?.view,
        noDataValue: options.stateNoDataValue
      },
      diffusivity: diffusivity && {
        id: 'diffusivity',
        format: 'uint32',
        storage: {kind: 'buffer', values: diffusivity.view},
        scale: options.diffusivityScale,
        offset: options.diffusivityOffset
      },
      source: source && {
        id: 'source',
        format: 'float32',
        storage: {kind: 'buffer', values: source.view}
      },
      output: {
        alternate: alternate.view,
        massBalance: mass ? mass.view : undefined,
        status: {
          converged: status.converged.view,
          complete: status.complete.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view,
          approximation: status.approximation.view,
          invalidCount: status.invalidCount.view,
          massConserved: massConserved ? massConserved.view : undefined
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    async run() {
      submitGraph(device, compiled);
      const [field, ...statusValues] = await Promise.all([
        readFloat32(state.buffer),
        ...Object.values(status).map(({buffer}) => readUint32(buffer))
      ]);
      expect(field.slice(0, PREFIX)).toEqual(Array(PREFIX).fill(SENTINEL));
      for (const value of statusValues)
        expect(value.slice(0, PREFIX)).toEqual(Array(PREFIX).fill(57));
      const [
        converged,
        complete,
        iterationCount,
        iterationLimitReached,
        approximation,
        invalidCount
      ] = statusValues.map(values => values[PREFIX]);
      return {
        state: field.slice(PREFIX),
        status: {
          converged,
          complete,
          iterationCount,
          iterationLimitReached,
          approximation,
          invalidCount
        },
        mass: mass ? (await readFloat32(mass.buffer)).slice(PREFIX) : undefined,
        massConserved: massConserved ? (await readUint32(massConserved.buffer))[PREFIX] : undefined
      };
    },
    writeParameters(values: GPURasterDiffusionParameterOptions) {
      parameters.write(getGPURasterDiffusionParameterValues(values));
    },
    writeDiffusivityCodes(values: readonly number[]) {
      diffusivity?.buffer.write(Uint32Array.from(values), PREFIX * 4);
    },
    destroy() {
      compiled.destroy();
      expect(buffers.every(buffer => !buffer.destroyed)).toBe(true);
      expect(parameters.buffer.destroyed).toBe(false);
      for (const buffer of buffers) buffer.destroy();
      parameters.destroy();
    }
  };
}

function expectRaster(actual: number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) expect(actual[index], `cell ${index}`).toBeNaN();
    else expect(Math.abs(actual[index] - value), `cell ${index}`).toBeLessThanOrEqual(tolerance);
  }
}

it('continues odd-step Neumann FTCS on the same buffer with heterogeneous faces, holes and sources', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 3;
  const cellSize = 2;
  const timeStep = 0.5;
  const initial = [8, 0, 0, 1, 0, 42, 0, 0, NaN, 0, 3, 0];
  const validity = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1];
  const diffusivityCodes = [4, 2, 0, 4, 4, 999, 2, 1, 999, 2, 4, 2];
  const source = [1, 0, 0, -0.5, 0, 100, 0.25, 0, 100, 0, 0, 0];
  const fixture = createFixture(device, {
    width,
    height,
    cellSize,
    initial,
    validity,
    stateNoDataValue: NaN,
    diffusivityCodes,
    diffusivityScale: 0.5,
    source,
    stepCount: 3,
    maximumTimeStep: 0.5,
    maximumDiffusivity: 2,
    parameters: {timeStep}
  });
  try {
    const oracle = {
      width,
      height,
      cellSize,
      timeStep,
      validity,
      source,
      diffusivity: diffusivityCodes.map(value => value * 0.5)
    };
    let previous = initial;
    for (let run = 0; run < 2; run++) {
      const expected = stepExplicit(previous, oracle, 3);
      const actual = await fixture.run();
      expectRaster(actual.state, expected, 3e-6);
      expect(actual.status).toEqual({
        converged: 1,
        complete: 1,
        iterationCount: 3,
        iterationLimitReached: 0,
        approximation: 0,
        invalidCount: 0
      });
      expect(actual.massConserved).toBe(1);
      expectRaster(
        actual.mass ?? [],
        [getRasterMass(previous, 4, validity), getRasterMass(expected, 4, validity), 4.5, 0],
        2e-5
      );
      previous = expected;
    }

    fixture.writeDiffusivityCodes([5, ...diffusivityCodes.slice(1)]);
    const invalid = await fixture.run();
    expectRaster(invalid.state, previous, 3e-6);
    expect(invalid.status).toMatchObject({
      converged: 0,
      complete: 0,
      iterationCount: 0,
      invalidCount: 1
    });
    expect(invalid.massConserved).toBe(0);
    expectRaster(invalid.mass ?? [], [NaN, NaN, NaN, NaN], 0);

    fixture.writeDiffusivityCodes(diffusivityCodes);
    fixture.writeParameters({timeStep: 0.75});
    const unstable = await fixture.run();
    expectRaster(unstable.state, previous, 3e-6);
    expect(unstable.status).toMatchObject({
      converged: 0,
      complete: 0,
      iterationCount: 0,
      invalidCount: 1
    });
    fixture.writeParameters({timeStep});
    const recovered = await fixture.run();
    expectRaster(recovered.state, stepExplicit(previous, oracle, 3), 4e-6);
    expect(recovered.status).toMatchObject({
      converged: 1,
      complete: 1,
      iterationCount: 3,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('uses the current Dirichlet value on the first step and after parameter rewrites', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [10, 10, 10, 10, 0, 10, 10, 10, 10];
  const parameters = {timeStep: 0.125, uniformDiffusivity: 1, dirichletValue: 2};
  const fixture = createFixture(device, {
    width: 3,
    height: 3,
    initial,
    parameters,
    boundary: 'dirichlet',
    stepCount: 1,
    maximumTimeStep: 0.25,
    maximumDiffusivity: 1
  });
  try {
    const first = await fixture.run();
    expect(first.state).toEqual([2, 2, 2, 2, 1, 2, 2, 2, 2]);
    fixture.writeParameters({...parameters, dirichletValue: -2});
    const second = await fixture.run();
    expect(second.state).toEqual([-2, -2, -2, -2, -0.5, -2, -2, -2, -2]);
  } finally {
    fixture.destroy();
  }
});

it('matches dense backward Euler on multiple stiff steps and skips unused Jacobi updates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [8, 0, 3, 1, -1, 2];
  const source = [0.25, -0.5, 0, 0.125, 0, 0.125];
  const parameters = {timeStep: 1, uniformDiffusivity: 1, solverTolerance: 2e-6};
  const fixture = createFixture(device, {
    width: 3,
    height: 2,
    initial,
    parameters,
    source,
    method: 'implicit-jacobi',
    stepCount: 2,
    maximumTimeStep: 1,
    maximumDiffusivity: 1,
    maximumIterations: 96
  });
  try {
    const options = {width: 3, height: 2, timeStep: 1, diffusivity: 1, source};
    const actual = await fixture.run();
    expectRaster(
      actual.state,
      stepBackwardEuler(stepBackwardEuler(initial, options), options),
      1.2e-5
    );
    expect(actual.status).toMatchObject({
      converged: 1,
      complete: 1,
      iterationLimitReached: 0,
      approximation: 0,
      invalidCount: 0
    });
    expect(actual.status.iterationCount).toBeGreaterThan(0);
    expect(actual.status.iterationCount).toBeLessThan(192);
    expect(actual.massConserved).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('decays a two-axis Neumann cosine mode by the discrete backward-Euler factor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    width: 4,
    height: 3,
    columnMode: 1,
    rowMode: 1,
    mean: 3,
    amplitude: 2,
    timeStep: 1,
    cellSize: 2,
    diffusivity: 3,
    stepCount: 2
  };
  const initial = getNeumannCosineRaster({...options, stepCount: 0}).map(Math.fround);
  const analytic = getNeumannCosineRaster(options);
  const dense = stepBackwardEuler(stepBackwardEuler(initial, options), options);
  // The mode's amplification is 1 / (1 + 0.75 * (3 - sqrt(2))). Odd row mode detects wrapping.
  const maximumIterations = 96;
  const fixture = createFixture(device, {
    width: options.width,
    height: options.height,
    cellSize: options.cellSize,
    initial,
    method: 'implicit-jacobi',
    stepCount: options.stepCount,
    maximumTimeStep: options.timeStep,
    maximumDiffusivity: options.diffusivity,
    maximumIterations,
    parameters: {timeStep: options.timeStep, uniformDiffusivity: options.diffusivity}
  });
  try {
    const actual = await fixture.run();
    expectRaster(actual.state, analytic, 1.2e-5);
    expectRaster(actual.state, dense, 1.2e-5);
    expect(actual.status).toMatchObject({
      converged: 1,
      complete: 1,
      iterationLimitReached: 0,
      approximation: 0,
      invalidCount: 0
    });
    expect(actual.status.iterationCount).toBeGreaterThan(0);
    expect(actual.status.iterationCount).toBeLessThanOrEqual(options.stepCount * maximumIterations);
    expect(actual.massConserved).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('matches the dense implicit solve across harmonic faces while closing masked and zero faces', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 2;
  const initial = [14, 0, 99, 8, NaN, 5, 0, 1];
  const validity = [1, 1, 0, 1, 1, 1, 1, 1];
  const diffusivityCodes = [3, 1, 999, 2, 999, 0, 2, 2];
  const fixture = createFixture(device, {
    width,
    height,
    initial,
    validity,
    diffusivityCodes,
    method: 'implicit-jacobi',
    stepCount: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 3,
    maximumIterations: 96,
    parameters: {timeStep: 1}
  });
  try {
    const actual = await fixture.run();
    const dense = stepBackwardEuler(initial, {
      width,
      height,
      timeStep: 1,
      diffusivity: diffusivityCodes,
      validity
    });
    // The open faces are 0–1 (weight 1.5) and 3–7 and 6–7 (weight 2 each).
    expectRaster(dense, [8.75, 5.25, 99, 94 / 21, NaN, 5, 38 / 21, 19 / 7], 1e-12);
    expectRaster(actual.state, dense, 6e-6);
    expect(actual.state[2]).toBe(99);
    expect(actual.state[5]).toBe(5);
    expect(actual.status).toMatchObject({
      converged: 1,
      complete: 1,
      iterationLimitReached: 0,
      approximation: 0,
      invalidCount: 0
    });
    expect(actual.massConserved).toBe(1);
    expectRaster(actual.mass ?? [], [28, 28, 0, 0], 2e-5);
  } finally {
    fixture.destroy();
  }
});

it('publishes the accepted Jacobi iterate, including zero budget, and reports limit or convergence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const maximumIterations of [0, 1, 2]) {
    const fixture = createFixture(device, {
      width: 2,
      height: 1,
      initial: [8, 0],
      method: 'implicit-jacobi',
      stepCount: 1,
      maximumTimeStep: 1,
      maximumDiffusivity: 1,
      maximumIterations,
      parameters: {timeStep: 1, uniformDiffusivity: 1}
    });
    try {
      const actual = await fixture.run();
      const expected = [
        [8, 0],
        [4, 4],
        [6, 2]
      ][maximumIterations];
      expect(actual.state).toEqual(expected);
      expect(actual.status).toEqual({
        converged: 0,
        complete: 0,
        iterationCount: maximumIterations,
        iterationLimitReached: 1,
        approximation: 1,
        invalidCount: 0
      });
      fixture.writeParameters({timeStep: 1, uniformDiffusivity: 0});
      const fixedPoint = await fixture.run();
      expect(fixedPoint.state).toEqual(expected);
      expect(fixedPoint.status).toEqual({
        converged: 1,
        complete: 1,
        iterationCount: 0,
        iterationLimitReached: 0,
        approximation: 0,
        invalidCount: 0
      });
    } finally {
      fixture.destroy();
    }
  }
});

it('reports zero-budget exhaustion when large opposing flux and source hide a center residual', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallValue = 3 * 2 ** -19;
  const initial = [192, 0, smallValue];
  // Endpoints balance exactly. At the center, the scaled terms are 64, 2^-19 and -64.
  const fixture = createFixture(device, {
    width: 3,
    height: 1,
    initial,
    source: [192, -192, smallValue],
    method: 'implicit-jacobi',
    stepCount: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 1,
    maximumIterations: 0,
    parameters: {timeStep: 1, uniformDiffusivity: 1}
  });
  try {
    const actual = await fixture.run();
    expect(actual.state).toEqual(initial);
    expect(actual.status).toEqual({
      converged: 0,
      complete: 0,
      iterationCount: 0,
      iterationLimitReached: 1,
      approximation: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('rejects a positive open face that rounds to zero after implicit diagonal scaling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const timeStep = 2 ** -20;
  const maximumDiffusivity = 2 ** 30;
  const initial = [0, 0, 2 ** 120];
  // Calibration yields [2^30, 2^30, 2^-125]. Only the center scales weight 2^-144 by 1/1025.
  const fixture = createFixture(device, {
    width: 3,
    height: 1,
    initial,
    diffusivityCodes: [1, 1, 0],
    diffusivityScale: maximumDiffusivity,
    diffusivityOffset: 2 ** -125,
    method: 'implicit-jacobi',
    stepCount: 1,
    maximumTimeStep: timeStep,
    maximumDiffusivity,
    maximumIterations: 1,
    parameters: {timeStep, solverTolerance: 0}
  });
  try {
    const actual = await fixture.run();
    expect(actual.state).toEqual(initial);
    expect(actual.status).toEqual({
      converged: 0,
      complete: 0,
      iterationCount: 0,
      iterationLimitReached: 0,
      approximation: 0,
      invalidCount: 1
    });
    expect(actual.massConserved).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('applies forcing to every active cell when the global Jacobi residual exceeds tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, {
    width: 2,
    height: 1,
    initial: [0, 0],
    source: [0.75, 2],
    method: 'implicit-jacobi',
    maximumIterations: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 0,
    stepCount: 20,
    parameters: {timeStep: 1, solverTolerance: 1}
  });
  try {
    const result = await fixture.run();
    expect(result.state).toEqual([15, 40]);
    expect(result.status).toMatchObject({complete: 1, iterationCount: 20, invalidCount: 0});
    expect(result.mass).toEqual([0, 55, 55, 0]);
  } finally {
    fixture.destroy();
  }
});

it('matches dense backward Euler with heterogeneous Dirichlet faces and an interior sink', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4;
  const height = 3;
  const initial = [10, 10, 10, 10, 10, 8, 0, 10, 10, 10, 10, 10];
  const diffusivityCodes = [1, 2, 0, 1, 4, 2, 4, 0, 1, 2, 1, 1];
  const source = Array(width * height).fill(100);
  source[5] = -1;
  source[6] = 0;
  const fixture = createFixture(device, {
    width,
    height,
    initial,
    source,
    diffusivityCodes,
    diffusivityScale: 0.5,
    method: 'implicit-jacobi',
    boundary: 'dirichlet',
    stepCount: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 2,
    maximumIterations: 48,
    parameters: {timeStep: 1, dirichletValue: 2}
  });
  try {
    const actual = await fixture.run();
    const expected = stepBackwardEuler(initial, {
      width,
      height,
      timeStep: 1,
      diffusivity: diffusivityCodes.map(code => code * 0.5),
      dirichletValue: 2,
      source
    });
    expectRaster(actual.state, expected, 5e-6);
    expect(actual.status).toMatchObject({converged: 1, complete: 1, invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('keeps the last complete explicit step when the next step overflows into the state buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [Math.fround(1.5e38)];
  const source = [Math.fround(1e38)];
  const fixture = createFixture(device, {
    width: 1,
    height: 1,
    initial,
    source,
    stepCount: 2,
    maximumTimeStep: 1,
    maximumDiffusivity: 0,
    parameters: {timeStep: 1}
  });
  try {
    const lastComplete = stepExplicit(initial, {
      width: 1,
      height: 1,
      timeStep: 1,
      diffusivity: 0,
      source
    });
    const failed = await fixture.run();
    expect(failed.state).toEqual(lastComplete);
    expect(failed.status).toEqual({
      converged: 0,
      complete: 0,
      iterationCount: 1,
      iterationLimitReached: 0,
      approximation: 0,
      invalidCount: 1
    });
    expect(failed.massConserved).toBe(0);

    fixture.writeParameters({timeStep: 0.125});
    const recovered = await fixture.run();
    expect(recovered.state).toEqual(
      stepExplicit(
        lastComplete,
        {
          width: 1,
          height: 1,
          timeStep: 0.125,
          diffusivity: 0,
          source
        },
        2
      )
    );
    expect(recovered.status).toMatchObject({
      converged: 1,
      complete: 1,
      iterationCount: 2,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('spreads a Gaussian at the analytic rate and conserves Neumann mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 49;
  const timeStep = 0.2;
  const stepCount = 20;
  const initialVariance = 9;
  const initial = getGaussianRaster(width, initialVariance);
  const fixture = createFixture(device, {
    width,
    height: width,
    initial,
    stepCount,
    maximumTimeStep: 0.25,
    maximumDiffusivity: 1,
    parameters: {timeStep, uniformDiffusivity: 1}
  });
  try {
    const actual = await fixture.run();
    expectRaster(
      actual.state,
      stepExplicit(initial, {width, height: width, timeStep, diffusivity: 1}, stepCount),
      1e-7
    );
    expect(getRasterHorizontalVariance(actual.state, width)).toBeCloseTo(
      getAnalyticDiffusionVariance(initialVariance, 1, timeStep * stepCount),
      4
    );
    expect(actual.massConserved).toBe(1);
    expectRaster(actual.mass ?? [], [1, 1, 0, 0], 2e-6);
  } finally {
    fixture.destroy();
  }
});

it('reports a stalled Jacobi iterate with a nonzero scaled residual', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [2 ** 20, 2 ** 20];
  const source = [1, 1];
  const fixture = createFixture(device, {
    width: 2,
    height: 1,
    initial,
    source,
    maximumTimeStep: 1,
    maximumDiffusivity: 31,
    method: 'implicit-jacobi',
    maximumIterations: 3,
    stepCount: 1,
    parameters: {timeStep: 1, uniformDiffusivity: 31, solverTolerance: 1e-6}
  });
  try {
    const actual = await fixture.run();
    expect(actual.state).toEqual(initial);
    expect(actual.status).toEqual({
      converged: 0,
      complete: 0,
      iterationCount: 3,
      iterationLimitReached: 1,
      approximation: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('reports source mass lost to state rounding at zero tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [2 ** 26, 1];
  const source = [3, 5];
  for (const massTolerance of [0, -0]) {
    const fixture = createFixture(device, {
      width: 2,
      height: 1,
      initial,
      source,
      maximumTimeStep: 1,
      maximumDiffusivity: 0,
      stepCount: 1,
      parameters: {timeStep: 1, massTolerance}
    });
    try {
      const actual = await fixture.run();
      expect(actual.state).toEqual([2 ** 26, 6]);
      expect(actual.status.complete).toBe(1);
      expect(actual.mass).toEqual([2 ** 26, 2 ** 26 + 8, 8, -3]);
      expect(actual.massConserved).toBe(0);
    } finally {
      fixture.destroy();
    }
  }

  const wideRange = createFixture(device, {
    width: 2,
    height: 1,
    initial: [2 ** 120, 1],
    source: [1, 0],
    maximumTimeStep: 1,
    maximumDiffusivity: 0,
    stepCount: 1,
    parameters: {timeStep: 1, massTolerance: 0}
  });
  try {
    const actual = await wideRange.run();
    expect(actual.state).toEqual([2 ** 120, 1]);
    // The source is below the accumulator's unit at this range. Its uncertainty still clears the flag.
    expect(actual.mass?.[3]).toBe(0);
    expect(actual.massConserved).toBe(0);
  } finally {
    wideRange.destroy();
  }
});

it('guards an overflowing source product before evolution and recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = [Math.fround(2e38)];
  const fixture = createFixture(device, {
    width: 1,
    height: 1,
    initial: [1],
    source,
    stepCount: 1,
    maximumTimeStep: 2,
    maximumDiffusivity: 0,
    parameters: {timeStep: 2}
  });
  try {
    const rejected = await fixture.run();
    expect(rejected.state).toEqual([1]);
    expect(rejected.status).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});
    expect(rejected.massConserved).toBe(0);
    const timeStep = 0.5;
    fixture.writeParameters({timeStep});
    const recovered = await fixture.run();
    expect(recovered.state).toEqual(
      stepExplicit([1], {width: 1, height: 1, timeStep, diffusivity: 0, source})
    );
    expect(recovered.status).toMatchObject({complete: 1, iterationCount: 1, invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('preserves small normal face weights under tight and loose uniform and raster bounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const diffusivity = 2 ** -116;
  for (const maximumDiffusivity of [diffusivity, 65536]) {
    for (const useRaster of [false, true]) {
      const fixture = createFixture(device, {
        width: 2,
        height: 1,
        initial: [2 ** 120, 0],
        stepCount: 1,
        maximumTimeStep: 1,
        maximumDiffusivity,
        method: 'implicit-jacobi',
        maximumIterations: 2,
        diffusivityCodes: useRaster ? [1, 1] : undefined,
        diffusivityScale: diffusivity,
        parameters: {timeStep: 1, uniformDiffusivity: useRaster ? 0 : diffusivity}
      });
      try {
        const actual = await fixture.run();
        expect(actual.state).toEqual([2 ** 120, 16]);
        expect(actual.status).toMatchObject({
          complete: 0,
          iterationCount: 2,
          iterationLimitReached: 1,
          invalidCount: 0
        });
      } finally {
        fixture.destroy();
      }
    }
  }
});

it('rejects unrepresentable positive face weights before evolving and recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [2 ** 120, 0];
  const diffusivity = 2 ** -80;
  const fixture = createFixture(device, {
    width: 2,
    height: 1,
    initial,
    maximumTimeStep: 1,
    maximumDiffusivity: diffusivity,
    stepCount: 1,
    parameters: {timeStep: diffusivity, uniformDiffusivity: diffusivity}
  });
  try {
    const rejected = await fixture.run();
    expect(rejected.state).toEqual(initial);
    expect(rejected.status).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 2});
    expect(rejected.massConserved).toBe(0);
    fixture.writeParameters({timeStep: 1, uniformDiffusivity: diffusivity});
    const recovered = await fixture.run();
    expect(recovered.state).toEqual([initial[0], 2 ** 40]);
    expect(recovered.status).toMatchObject({complete: 1, iterationCount: 1, invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('retains forcing at the FTCS limit, obeys the minimum principle and preserves constants', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = [0, 0, 0, 0, 2 ** 54, 0, 0, 0, 0];
  const source = [0, 0, 0, 0, 1, 0, 0, 0, 0];
  const forced = createFixture(device, {
    width: 3,
    height: 3,
    initial,
    source,
    stepCount: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 0.25,
    parameters: {timeStep: 1, uniformDiffusivity: 0.25, massTolerance: 0}
  });
  try {
    const result = await forced.run();
    expect(result.state).toEqual(
      stepExplicit(initial, {width: 3, height: 3, timeStep: 1, diffusivity: 0.25, source})
    );
    expect(result.state[4]).toBe(1);
    expect(result.mass?.[3]).toBe(0);
    expect(result.massConserved).toBe(1);
  } finally {
    forced.destroy();
  }

  const bounded = createFixture(device, {
    width: 3,
    height: 3,
    initial: [1, 1, 1, 1, 2 ** 26, 1, 1, 1, 1],
    stepCount: 1,
    maximumTimeStep: 1,
    maximumDiffusivity: 0.25,
    parameters: {timeStep: 1, uniformDiffusivity: 0.25}
  });
  try {
    const result = await bounded.run();
    expect(result.state[4]).toBe(1);
    expect(Math.min(...result.state)).toBe(1);
    expect(result.status.complete).toBe(1);
  } finally {
    bounded.destroy();
  }

  const constant = createFixture(device, {
    width: 3,
    height: 3,
    initial: Array(9).fill(1),
    stepCount: 3,
    maximumTimeStep: 1,
    maximumDiffusivity: 0.1,
    parameters: {timeStep: 1, uniformDiffusivity: 0.1, massTolerance: 0}
  });
  try {
    for (let replay = 0; replay < 2; replay++) {
      const result = await constant.run();
      expect(result.state).toEqual(Array(9).fill(1));
      expect(result.massConserved).toBe(1);
    }
  } finally {
    constant.destroy();
  }
});

it('takes spacing from the submission affine and enforces the construction floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: 1});
  const parameters = {timeStep: 1, uniformDiffusivity: 0.25, grid, cellSize: 2};
  const fixture = createFixture(device, {
    width: 2,
    height: 1,
    initial: [8, 0],
    maximumTimeStep: 1,
    maximumDiffusivity: 0.25,
    stepCount: 1,
    parameters
  });
  try {
    const first = await fixture.run();
    expect(first.state).toEqual([6, 2]);
    expect(first.mass).toEqual([8, 8, 0, 0]);
    fixture.writeParameters({...parameters, grid: makeGPURasterMetadata({...grid, cellSize: 2})});
    const second = await fixture.run();
    expect(second.state).toEqual([5.75, 2.25]);
    expect(second.mass).toEqual([32, 32, 0, 0]);
    fixture.writeParameters({...parameters, grid: makeGPURasterMetadata({...grid, cellSize: 0.5})});
    const rejected = await fixture.run();
    expect(rejected.state).toEqual(second.state);
    expect(rejected.status).toMatchObject({complete: 0, iterationCount: 0, invalidCount: 1});
  } finally {
    fixture.destroy();
  }
});
