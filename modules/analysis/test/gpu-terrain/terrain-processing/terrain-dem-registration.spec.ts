// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTerrainDEMCoregistration,
  type GPUTerrainDEMCoregistrationProps
} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration';
import {NUTH_KAAB_CONVERGENCE_WGSL} from '../../../src/gpu-terrain/terrain-processing/dem-registration/dem-registration-kernels';
import {
  getGPUTerrainDEMRegistrationParameterValues,
  type GPUTerrainDEMRegistrationModel
} from '../../../src/gpu-terrain/terrain-processing/dem-registration/index';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getRasterGroundScale} from '../../../src/analysis-core/contracts/raster-grid';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  type DEMRegistrationFixture,
  makeAsymmetricGradientDEM,
  makeCommonSupportDEM,
  makeFlatDEM,
  makeTiltedDEM,
  makeTranslatedDEM,
  makeWideTiltedDEM,
  referenceDEMRegistration
} from './terrain-dem-registration-oracle';

type RegistrationResult = ReturnType<typeof referenceDEMRegistration>;

function expectRows(actual: readonly number[], expected: readonly number[], precision: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) expect(actual[index], `row ${index}`).toBeNaN();
    else expect(actual[index], `row ${index}`).toBeCloseTo(value, precision);
  }
}

function expectRegistration(actual: RegistrationResult, expected: RegistrationResult) {
  expect(actual.status).toEqual(expected.status);
  expect(actual.validity).toEqual(expected.validity);
  expectRows(actual.transform, expected.transform, 4);
  expectRows(actual.fit, expected.fit, 4);
  expectRows(actual.differences, expected.differences, 4);
  expectRows(actual.volume, expected.volume, 2);
}

async function withRegistration(
  device: Device,
  fixture: DEMRegistrationFixture,
  model: GPUTerrainDEMRegistrationModel,
  maximumIterations: number | undefined,
  inspect: (registration: {
    run: () => Promise<RegistrationResult>;
    parameters?: GPUParameterBuffer<'float32'>;
    moving: Buffer;
    stableMask: Buffer;
    variance: Buffer;
  }) => Promise<void>,
  terrainOptions: Pick<GPUTerrainDEMCoregistrationProps, 'cellSizeMode' | 'correlationLength'> = {}
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  };
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  try {
    const count = fixture.reference.length;
    const fit = output('fit', 'float32', 4);
    const differences = output('differences', 'float32', 2 * count);
    const validity = output('validity', 'uint32', count);
    const volume = output('volume', 'float32', 3);
    const transform = output('transform', 'float32', 5);
    const status = {
      validity: output('status-validity', 'uint32', 1),
      converged: output('status-converged', 'uint32', 1),
      iterationCount: output('status-iteration-count', 'uint32', 1),
      iterationLimitReached: output('status-iteration-limit-reached', 'uint32', 1),
      complete: output('status-complete', 'uint32', 1),
      approximation: output('status-approximation', 'uint32', 1)
    };
    if (model !== 'tilt') {
      parameters = new GPUParameterBuffer(device, {
        id: 'coregistration-settings',
        format: 'float32',
        length: 1,
        values: getGPUTerrainDEMRegistrationParameterValues(
          model === 'horizontal' ? {model: 'horizontal'} : {model: 'nuth-kaab'}
        )
      });
    }
    const moving = input('moving', 'float32', fixture.moving);
    const stableMask = input('stable-mask', 'uint32', fixture.stableMask);
    const variance = input('variance', 'float32', fixture.differenceVariance);
    graph.add(
      new GPUTerrainDEMCoregistration({
        ...terrainOptions,
        grid: fixture.grid,
        reference: input('reference', 'float32', fixture.reference).view,
        moving: moving.view,
        validity: input('input-validity', 'uint32', fixture.validity).view,
        stableMask: stableMask.view,
        differenceVariance: variance.view,
        registration: {model, maximumIterations, parameters: parameters?.importToGraph(graph)},
        output: {
          fit: fit.view,
          differences: differences.view,
          validity: validity.view,
          volume: volume.view,
          transform: transform.view,
          status: {
            validity: status.validity.view,
            converged: status.converged.view,
            iterationCount: status.iterationCount.view,
            iterationLimitReached: status.iterationLimitReached.view,
            complete: status.complete.view,
            approximation: status.approximation.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      await inspect({
        moving: moving.buffer,
        stableMask: stableMask.buffer,
        variance: variance.buffer,
        parameters,
        run: async () => {
          submitGraph(device, compiled, undefined);
          return {
            fit: Array.from(await fit.read()),
            differences: Array.from(await differences.read()),
            validity: Array.from(await validity.read()),
            volume: Array.from(await volume.read()),
            transform: Array.from(await transform.read()),
            status: {
              validity: (await status.validity.read())[0],
              converged: (await status.converged.read())[0],
              iterationCount: (await status.iterationCount.read())[0],
              iterationLimitReached: (await status.iterationLimitReached.read())[0],
              complete: (await status.complete.read())[0],
              approximation: (await status.approximation.read())[0]
            }
          };
        }
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

it('finds the half-pixel horizontal shift on common support and rewrites invalid parameters on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTranslatedDEM();
  await withRegistration(
    device,
    fixture,
    'horizontal',
    undefined,
    async ({run, parameters, moving}) => {
      const result = await run();
      expectRegistration(result, referenceDEMRegistration(fixture, 'horizontal'));
      expect(result.transform[0]).toBeCloseTo(-0.5, 5);
      expect(result.transform[1]).toBeCloseTo(-1, 5);
      expect(result.validity[7]).toBe(0);
      expect(result.validity[14]).toBe(1);

      parameters!.write(Float32Array.of(0));
      const invalid = await run();
      expect(invalid.status).toEqual({
        validity: 0,
        converged: 0,
        iterationCount: 0,
        iterationLimitReached: 0,
        complete: 0,
        approximation: 0
      });
      expect(invalid.transform.every(Number.isNaN)).toBe(true);
      expect(invalid.validity.every(value => value === 0)).toBe(true);

      parameters!.write(getGPUTerrainDEMRegistrationParameterValues({model: 'horizontal'}));
      expectRegistration(await run(), result);
      const flat = new Float32Array(fixture.moving.length).fill(5);
      moving.write(flat);
      expectRegistration(
        await run(),
        referenceDEMRegistration({...fixture, moving: flat}, 'horizontal')
      );
    }
  );
});

it('uses common stable support even when candidate-specific support changes the winning shift', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeCommonSupportDEM();
  await withRegistration(device, fixture, 'horizontal', undefined, async ({run}) => {
    const result = await run();
    expectRegistration(result, referenceDEMRegistration(fixture, 'horizontal'));
    expect(result.transform.slice(0, 2)).toEqual([-0.5, -0.5]);
  });
});

it('includes tail workgroup moments and normalizes the Nuth–Kääb fit by slope', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeAsymmetricGradientDEM();
  await withRegistration(device, fixture, 'nuth-kaab', 1, async ({run}) => {
    const result = await run();
    expectRegistration(result, referenceDEMRegistration(fixture, 'nuth-kaab', 1));
    // The four equal-length directions have centered responses [0, 0, 0, 1].
    // The north/south coefficient is therefore -1/2, so the applied world Y shift is +1/2.
    expect(result.transform[0]).toBeCloseTo(0, 5);
    expect(result.transform[1]).toBeCloseTo(0.5, 5);
    expect(result.status.iterationLimitReached).toBe(1);
  });
});

it('replays the gated Nuth–Kääb graph across convergence and failure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTranslatedDEM();
  await withRegistration(device, fixture, 'nuth-kaab', 4, async ({run, stableMask, parameters}) => {
    const result = await run();
    expectRegistration(result, referenceDEMRegistration(fixture, 'nuth-kaab', 4));
    expect(result.status.iterationCount).toBe(3);
    expect(result.transform[2]).toBeCloseTo(-5, 5);
    const invalidMask = new Uint32Array(fixture.stableMask.length);
    stableMask.write(invalidMask);
    expectRegistration(
      await run(),
      referenceDEMRegistration({...fixture, stableMask: invalidMask}, 'nuth-kaab', 4)
    );
    stableMask.write(fixture.stableMask);
    expectRegistration(await run(), result);
    parameters!.write(
      getGPUTerrainDEMRegistrationParameterValues({model: 'nuth-kaab', tolerance: 1})
    );
    const looseTolerance = await run();
    expectRegistration(looseTolerance, referenceDEMRegistration(fixture, 'nuth-kaab', 4, 1));
    expect(looseTolerance.status.iterationCount).toBe(3);
  });
});

it('publishes zero-, one- and two-update Nuth–Kääb alignments with exhaustion status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTranslatedDEM();
  for (const maximumIterations of [0, 1, 2]) {
    await withRegistration(device, fixture, 'nuth-kaab', maximumIterations, async ({run}) => {
      const result = await run();
      expectRegistration(result, referenceDEMRegistration(fixture, 'nuth-kaab', maximumIterations));
      expect(result.status.iterationLimitReached).toBe(1);
      expect(result.status.complete).toBe(0);
      if (maximumIterations === 1) {
        expect(result.transform[2]).toBeCloseTo(-4.75, 5);
        expect(result.fit[0]).toBeCloseTo(5, 5);
        expect(result.differences[2 * 14]).toBeCloseTo(0.25, 5);
      }
    });
  }
});

it('tests strict Nuth–Kääb tolerance beginning with the third update', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffer = createOutputBuffer(device, 6);
  try {
    const convergence = importGraphBuffer(graph, 'convergence', buffer, 'uint32', 6);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'nuth-kaab-tolerance-boundary',
        operation: 'GPUTerrainDEMCoregistration',
        invocationCount: 6,
        bindings: [{name: 'convergence', view: convergence, type: 'u32', access: 'read_write'}],
        declarations: NUTH_KAAB_CONVERGENCE_WGSL,
        body: /* wgsl */ `
let update = 2u + index / 3u;
let stepLength = 0.25 * f32(index % 3u + 1u);
convergence[convergenceOffset + index] = u32(hasNuthKaabConverged(update, stepLength, 0.5));
`
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(Array.from(await readUint32(buffer, 6))).toEqual([0, 0, 0, 1, 0, 0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    buffer.destroy();
  }
});

it('removes a world-coordinate plane while preserving stable residuals and destination variance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTiltedDEM();
  await withRegistration(device, fixture, 'tilt', undefined, async ({run, stableMask}) => {
    const result = await run();
    expectRegistration(result, referenceDEMRegistration(fixture, 'tilt'));
    expect(result.fit[0]).toBeCloseTo(1, 5);
    expect(result.differences[24]).toBeCloseTo(-4, 5);
    expect(result.volume[0]).toBeCloseTo(45, 3);

    const singular = new Uint32Array(fixture.stableMask.length);
    singular.fill(1, 10, 15);
    stableMask.write(singular);
    expectRegistration(
      await run(),
      referenceDEMRegistration({...fixture, stableMask: singular}, 'tilt')
    );
  });
});

it('recovers the same plane from four stable cells at the edge and center of a wide raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edge = makeWideTiltedDEM(0);
  const center = makeWideTiltedDEM(2047);
  await withRegistration(device, edge, 'tilt', undefined, async ({run, stableMask}) => {
    for (const mask of [edge.stableMask, center.stableMask]) {
      stableMask.write(mask);
      const result = await run();
      expect(result.status).toMatchObject({validity: 1, complete: 1});
      expectRows(result.transform, [0, 0, -2049, -1, 1], 4);
      expect(result.fit[2]).toBe(4);
      expect(result.differences[0]).toBeCloseTo(0, 4);
      expect(result.differences[2 * (edge.moving.length - 1)]).toBeCloseTo(0, 4);
    }
  });
});

it('preserves a centered saddle under the planar restriction of Deramp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFlatDEM(3, 3);
  fixture.stableMask.fill(1);
  fixture.moving.set([1, 0, -1, 0, 0, 0, -1, 0, 1]);
  await withRegistration(device, fixture, 'tilt', undefined, async ({run}) => {
    const result = await run();
    expectRegistration(result, referenceDEMRegistration(fixture, 'tilt'));
    expect(result.differences[0]).toBeCloseTo(1, 5);
    expect(result.differences[4]).toBeCloseTo(-1, 5);
  });
});

it('marks mean-area volume uncertainty approximate across unequal geographic rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFlatDEM(2, 2);
  fixture.grid.affine = [1, 0, 0, 0, -30, 80];
  fixture.moving.set([0, 1, 1, 2]);
  fixture.stableMask.fill(1);
  const areas = [65, 35].map(latitude => {
    const [width, height] = getRasterGroundScale('geographic', latitude);
    return 30 * width * height;
  });
  const meanAreaDeviation = areas[0] + areas[1]; // Four unit variances times their mean area squared.
  const exactDeviation = Math.hypot(areas[0], areas[0], areas[1], areas[1]);
  await withRegistration(
    device,
    fixture,
    'tilt',
    undefined,
    async ({run}) => {
      const result = await run();
      expect(result.status).toMatchObject({validity: 1, complete: 1, approximation: 1});
      expect(result.volume[1] / meanAreaDeviation).toBeCloseTo(1, 5);
      expect(result.volume[1]).toBeLessThan(exactDeviation);
    },
    {cellSizeMode: 'geographic'}
  );
});

it('withholds volume uncertainty when correlated covariance rows overflow and clears on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFlatDEM(2, 2);
  fixture.moving.set([0, 1, 1, 2]);
  fixture.stableMask.fill(1);
  fixture.differenceVariance.fill(1e38);
  await withRegistration(
    device,
    fixture,
    'tilt',
    undefined,
    async ({run, variance}) => {
      const overflowed = await run();
      expect(overflowed.status).toMatchObject({validity: 1, converged: 1, complete: 0});
      expect(overflowed.volume[1]).toBeNaN();
      expect(overflowed.volume[2]).toBe(4);
      expect(overflowed.validity).toEqual([1, 1, 1, 1]);

      variance.write(new Float32Array(4).fill(1));
      const finite = await run();
      expect(finite.status.complete).toBe(1);
      const expected = Math.sqrt(4 + 8 * Math.exp(-1 / 1000) + 4 * Math.exp(-Math.SQRT2 / 1000));
      expect(finite.volume[1]).toBeCloseTo(expected, 5);
    },
    {correlationLength: 1000}
  );
});
