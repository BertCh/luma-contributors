// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTerrainSurfaceRunoffParameterValues,
  GPUTerrainSurfaceRunoff
} from '../../../src/gpu-terrain/surface-runoff';
import {
  GPURasterTracerTransport,
  getGPURasterTracerTransportParameterValues,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  type GPURasterTracerTransportSettings
} from '../../../src/gpu-terrain/tracer-transport';
import {TRACER_PARAMETER_SLOT} from '../../../src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeTracerTransportOnCPU,
  makeBoundaryDecayCase,
  makeGaussianTransportCase,
  makeIncreasingLatitudeTransportCase,
  makeLargeDecayCase,
  makeLongIntervalCase,
  makeRotatingConeCase,
  makeRunoffHandoffCase,
  makeSmallCarrierCase,
  makeSubUlpTransferCase,
  makeTracerCase,
  relativeTracerError,
  type TracerTransportCase
} from './raster-tracer-transport-oracle';

type TracerTransportGPUReadback = {
  mass: number[];
  concentration: number[];
  validity: number[];
  status: {
    complete: number;
    approximation: number;
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
    validity: number;
    boundViolationCount: number;
    simulatedTime: number;
    massBalance: {
      initialMass: number;
      totalMass: number;
      inflow: number;
      outflow: number;
      reactionLoss: number;
      residual: number;
    };
  };
};

async function withTracerGraph(
  device: Device,
  input: TracerTransportCase,
  callback: (
    run: (
      settings?: GPURasterTracerTransportSettings | Float32Array,
      data?: Partial<
        Pick<TracerTransportCase, 'depth' | 'mass' | 'faceDischargeX' | 'faceDischargeY'>
      >
    ) => Promise<TracerTransportGPUReadback>
  ) => Promise<void>,
  dischargeBuffer?: Buffer
) {
  const {grid} = input;
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device, {id: 'tracer-transport-spec'});
  const buffers: Buffer[] = [];
  const pack = (settings: GPURasterTracerTransportSettings) =>
    getGPURasterTracerTransportParameterValues(settings, grid, input.cellSizeMode);
  const parameters = new GPUParameterBuffer(device, {
    id: 'tracer-parameters',
    format: 'float32',
    length: GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
    values: pack(input.settings)
  });

  function allocate<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    initial?: readonly number[]
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const write = (values: readonly number[]) =>
      buffer.write(format === 'float32' ? Float32Array.from(values) : Uint32Array.from(values));
    if (initial) write(initial);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      write,
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  }

  try {
    const depth = allocate('depth', 'float32', cellCount, input.depth);
    const depthValidity =
      input.depthValidity && allocate('depth-validity', 'uint32', cellCount, input.depthValidity);
    const mass = allocate('initial-mass', 'float32', cellCount, input.mass);
    const faceCount = input.faceDischargeX.length + input.faceDischargeY.length;
    const faces = dischargeBuffer
      ? {
          view: importGraphBuffer(
            graph,
            'runoff-face-discharge',
            dischargeBuffer,
            'float32',
            faceCount
          ),
          write: undefined
        }
      : allocate('face-discharge', 'float32', faceCount);
    const faceDischargeX = graph.createDataView(faces.view.buffer, {
      format: 'float32',
      length: input.faceDischargeX.length
    });
    const faceDischargeY = graph.createDataView(faces.view.buffer, {
      format: 'float32',
      byteOffset: input.faceDischargeX.length * Float32Array.BYTES_PER_ELEMENT,
      length: input.faceDischargeY.length
    });
    const outputMass = allocate('output-mass', 'float32', cellCount);
    const concentration = allocate('concentration', 'float32', cellCount);
    const validity = allocate('cell-validity', 'uint32', cellCount);
    const packedStatus = allocate('complete-and-time', 'uint32', 2);
    const status = {
      complete: {
        view: graph.createDataView(packedStatus.view.buffer, {format: 'uint32', length: 1}),
        read: packedStatus.read
      },
      approximation: allocate('approximation', 'uint32', 1),
      iterationCount: allocate('iteration-count', 'uint32', 1),
      converged: allocate('converged', 'uint32', 1),
      iterationLimitReached: allocate('iteration-limit', 'uint32', 1),
      validity: allocate('status-validity', 'uint32', 1),
      boundViolationCount: allocate('bound-violation-count', 'uint32', 1),
      simulatedTime: {
        view: graph.createDataView(packedStatus.view.buffer, {
          format: 'float32',
          byteOffset: 4,
          length: 1
        }),
        read: () =>
          packedStatus.read().then(words => [new Float32Array(Uint32Array.of(words[1]).buffer)[0]])
      },
      massBalance: {
        initialMass: allocate('ledger-initial-mass', 'float32', 1),
        totalMass: allocate('ledger-total-mass', 'float32', 1),
        inflow: allocate('ledger-inflow', 'float32', 1),
        outflow: allocate('ledger-outflow', 'float32', 1),
        reactionLoss: allocate('ledger-reaction-loss', 'float32', 1),
        residual: allocate('ledger-residual', 'float32', 1)
      }
    };
    graph.add(
      new GPURasterTracerTransport({
        grid,
        cellSizeMode: input.cellSizeMode,
        depth: {
          id: 'depth',
          format: 'float32',
          storage: {kind: 'buffer', values: depth.view},
          validity: depthValidity?.view,
          offset: input.depthOffset,
          scale: input.depthScale,
          noDataValue: input.depthNoDataValue
        },
        mass: mass.view,
        faceDischargeX,
        faceDischargeY,
        parameters: parameters.importToGraph(graph),
        boundary: input.boundary,
        scheme: input.scheme,
        carrier: input.carrier,
        maximumIterations: input.maximumIterations,
        output: {
          mass: outputMass.view,
          concentration: concentration.view,
          validity: validity.view,
          status: {
            complete: status.complete.view,
            approximation: status.approximation.view,
            iterationCount: status.iterationCount.view,
            converged: status.converged.view,
            iterationLimitReached: status.iterationLimitReached.view,
            validity: status.validity.view,
            boundViolationCount: status.boundViolationCount.view,
            simulatedTime: status.simulatedTime.view,
            massBalance: {
              initialMass: status.massBalance.initialMass.view,
              totalMass: status.massBalance.totalMass.view,
              inflow: status.massBalance.inflow.view,
              outflow: status.massBalance.outflow.view,
              reactionLoss: status.massBalance.reactionLoss.view,
              residual: status.massBalance.residual.view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const scalar = async (word: {read: () => Promise<number[]>}) => (await word.read())[0];
      await callback(async (settings, data) => {
        if (settings)
          parameters.write(settings instanceof Float32Array ? settings : pack(settings));
        depth.write(data?.depth ?? input.depth);
        mass.write(data?.mass ?? input.mass);
        faces.write?.([
          ...(data?.faceDischargeX ?? input.faceDischargeX),
          ...(data?.faceDischargeY ?? input.faceDischargeY)
        ]);
        submitGraph(device, compiled, undefined);
        return {
          mass: await outputMass.read(),
          concentration: await concentration.read(),
          validity: await validity.read(),
          status: {
            complete: await scalar(status.complete),
            approximation: await scalar(status.approximation),
            iterationCount: await scalar(status.iterationCount),
            converged: await scalar(status.converged),
            iterationLimitReached: await scalar(status.iterationLimitReached),
            validity: await scalar(status.validity),
            boundViolationCount: await scalar(status.boundViolationCount),
            simulatedTime: await scalar(status.simulatedTime),
            massBalance: {
              initialMass: await scalar(status.massBalance.initialMass),
              totalMass: await scalar(status.massBalance.totalMass),
              inflow: await scalar(status.massBalance.inflow),
              outflow: await scalar(status.massBalance.outflow),
              reactionLoss: await scalar(status.massBalance.reactionLoss),
              residual: await scalar(status.massBalance.residual)
            }
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectWithin(actual: number, expected: number, tolerance: number): void {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function compareTransport(result: TracerTransportGPUReadback, input: TracerTransportCase): void {
  const reference = computeTracerTransportOnCPU(input);
  const {status} = result;
  expect(result.validity).toEqual(Array.from(reference.validity));
  // Transport state is compared using a 2e-5 absolute/relative float32 tolerance per cell.
  for (const [cell, mass] of reference.mass.entries()) {
    expectWithin(result.mass[cell], mass, 2e-5 * Math.max(1, Math.abs(mass)));
    if (!reference.validity[cell]) {
      expect(result.concentration[cell]).toBeNaN();
      continue;
    }
    const concentration = reference.concentration[cell];
    expectWithin(
      result.concentration[cell],
      concentration,
      2e-5 * Math.max(1, Math.abs(concentration))
    );
  }
  expect(status).toMatchObject({
    complete: reference.complete,
    approximation: 1,
    iterationCount: reference.iterationCount,
    converged: reference.converged,
    iterationLimitReached: reference.iterationLimitReached,
    validity: reference.statusValidity,
    boundViolationCount: reference.boundViolationCount
  });
  expectWithin(
    status.simulatedTime,
    reference.simulatedTime,
    2e-6 * Math.max(1, reference.simulatedTime)
  );
  // The residual combines changes in whole-domain mass and uses the initial mass as its scale.
  for (const field of Object.keys(
    reference.massBalance
  ) as (keyof typeof reference.massBalance)[]) {
    const expected = reference.massBalance[field];
    const scale =
      field === 'residual' || field === 'reactionLoss'
        ? reference.massBalance.initialMass
        : expected;
    expectWithin(status.massBalance[field], expected, 3e-6 * Math.max(1, Math.abs(scale)));
  }
}

it('preserves uniform concentration across signed 2D flux and open boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scheme of ['upwind', 'muscl'] as const) {
    const input = makeTracerCase(2, 2, {
      depth: [1, 2, 3, 4],
      mass: [0.5, 1, 1.5, 2],
      faceDischargeX: [2, 3, 2, 2, 1, 2],
      faceDischargeY: [0, 0, -1, 1, 0, 0],
      scheme,
      boundary: 'open',
      settings: {timeStep: 0.75, diffusivity: 0.5}
    });
    await withTracerGraph(device, input, async run => {
      const result = await run();
      compareTransport(result, input);
      for (const concentration of result.concentration) expectWithin(concentration, 0.5, 2e-6);
      expectWithin(result.status.massBalance.inflow, 1.5, 2e-6);
      expectWithin(result.status.massBalance.outflow, 1.5, 2e-6);
    });
  }
});

it('retains tracer in dry and no-data cells and measures open outflow and exact reaction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTracerCase(3, 2, {
    depth: [2, 1, 0, -999, 1, 1],
    depthValidity: [1, 1, 1, 1, 0, 1],
    depthScale: 0.5,
    depthOffset: 0.25,
    depthNoDataValue: -999,
    mass: [2, 1, 3, 4, 5, 6],
    faceDischargeX: [0.5, 0.5, 0.25, 0, 0, 8, 8, 0.25],
    faceDischargeY: [0, 0, 0, 4, -8, -0.5, 0, 0, 0],
    boundary: 'open',
    settings: {
      timeStep: 0.5,
      diffusivity: 0.125,
      decayRate: 0.2,
      settlingVelocity: 0.5,
      dryDepth: 0.25,
      inflowConcentration: 2
    }
  });
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.validity).toEqual([1, 1, 0, 0, 0, 1]);
    expect(result.mass[2]).toBeGreaterThan(3 * Math.exp(-0.1));
    expect(result.mass.slice(3, 5)).toEqual([4, 5]);
    expectWithin(result.status.massBalance.inflow, 0.5, 2e-6);
    expectWithin(result.status.massBalance.outflow, 1, 2e-6);
  });

  const still = makeTracerCase(1, 1, {
    depth: [2],
    mass: [2],
    settings: {timeStep: 2, decayRate: 0.125, settlingVelocity: 0.75}
  });
  await withTracerGraph(device, still, async run => {
    const result = await run();
    compareTransport(result, still);
    expectWithin(result.mass[0], 2 / Math.E, 2e-6);
  });
});

it('gates exhausted and invalid replay, then restores the valid result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTracerCase(3, 3, {
    mass: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    settings: {timeStep: 1, diffusivity: 1},
    maximumIterations: 1
  });
  await withTracerGraph(device, input, async run => {
    const limited = await run();
    compareTransport(limited, input);
    expectWithin(limited.status.simulatedTime, 0.245, 2e-6);
    expect(limited.status.iterationLimitReached).toBe(1);

    const settings = {timeStep: 1, diffusivity: 0.125};
    const full = await run(settings);
    compareTransport(full, {...input, settings});
    expect(full.status.complete).toBe(1);

    const invalid = getGPURasterTracerTransportParameterValues(settings, input.grid);
    invalid[TRACER_PARAMETER_SLOT.diffusivity] = -1;
    const failed = await run(invalid);
    compareTransport(failed, {...input, settings: {...settings, diffusivity: -1}});
    expect(failed.mass).toEqual(input.mass);
    expect(failed.validity).toEqual(input.mass.map(() => 0));
    for (const concentration of failed.concentration) expect(concentration).toBeNaN();
    expect(failed.status).toMatchObject({
      validity: 0,
      complete: 0,
      converged: 0,
      iterationCount: 0,
      iterationLimitReached: 0,
      simulatedTime: 0,
      boundViolationCount: 0
    });
    const replay = await run(input.settings);
    compareTransport(replay, input);
  });
});

it('keeps out-of-bound stored mass and accepts only flux clamping', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTracerCase(3, 1, {
    mass: [2, 0, -0.03125],
    faceDischargeX: [0, 1, 0, 0],
    settings: {timeStep: 0.5, maximumConcentration: 1, boundTolerance: 0.0625}
  });
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.mass).toEqual([1.5, 0.5, -0.03125]);
    expect(result.status.boundViolationCount).toBe(1);
  });
  const zero = {...input, maximumIterations: 0};
  await withTracerGraph(device, zero, async run => {
    const result = await run();
    compareTransport(result, zero);
    expect(result.mass).toEqual(zero.mass);
  });
});

it('honours the increasing-latitude affine for Y faces, ground areas and diffusion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, expectedWithDiffusion, expectedAdvectionOnly} =
    makeIncreasingLatitudeTransportCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.status.iterationCount).toBe(1);
    for (const [cell, expected] of expectedWithDiffusion.entries()) {
      expectWithin(result.mass[cell], expected, 5e-6);
    }

    const settings = {...input.settings, diffusivity: 0};
    const advected = await run(settings);
    compareTransport(advected, {...input, settings});
    expect(advected.status.iterationCount).toBe(1);
    for (const [cell, expected] of expectedAdvectionOnly.entries()) {
      expectWithin(advected.mass[cell], expected, 5e-6);
    }
  });
});

it('matches the CPU and analytic solution for a Gaussian in uniform advection and diffusion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, exact} = makeGaussianTransportCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.status.complete).toBe(1);
    expect(relativeTracerError(result.concentration, exact)).toBeLessThan(0.025);
  });
});

it('matches the CPU and rotates a cone by a quarter turn in 2D', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, exact} = makeRotatingConeCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.status.complete).toBe(1);
    expect(relativeTracerError(result.concentration, exact)).toBeLessThan(0.3);
  });
});

it('applies the limited slope and temporal corrector to a hand-checkable monotone face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTracerCase(4, 1, {
    mass: [0, 1, 2, 3],
    faceDischargeX: [0, 0, 1, 0, 0],
    scheme: 'muscl',
    settings: {timeStep: 0.5}
  });
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.mass).toEqual([0, 0.53125, 2.46875, 3]);
  });
});

it('converges to both analytic gross boundary totals under decay and timestep refinement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeBoundaryDecayCase();
  await withTracerGraph(device, input, async run => {
    const coarse = await run();
    compareTransport(coarse, input);
    expect(coarse.status.iterationCount).toBe(9);
    const integral = -8 * Math.expm1(-1);
    const coarseQuadrature = integral / (-9 * Math.expm1(-1 / 9));
    expectWithin(coarse.status.massBalance.inflow, coarseQuadrature, 3e-5);
    expectWithin(coarse.status.massBalance.outflow, coarseQuadrature, 3e-5);

    const intervalCount = 16;
    const settings = {...input.settings, timeStep: 1 / intervalCount};
    let mass = [...input.mass];
    let inflow = 0;
    let outflow = 0;
    for (let interval = 0; interval < intervalCount; interval++) {
      const fine = await run(settings, {mass});
      expect(fine.status.complete).toBe(1);
      expect(fine.status.iterationCount).toBe(1);
      mass = fine.mass;
      inflow += fine.status.massBalance.inflow;
      outflow += fine.status.massBalance.outflow;
    }
    const fineQuadrature = integral / (-intervalCount * Math.expm1(-1 / intervalCount));
    expectWithin(mass[0], Math.exp(-1), 3e-6);
    expectWithin(inflow, fineQuadrature, 3e-5);
    expectWithin(outflow, fineQuadrature, 3e-5);
    expect(Math.abs(inflow - integral)).toBeLessThan(
      0.58 * Math.abs(coarse.status.massBalance.inflow - integral)
    );
    expect(Math.abs(outflow - integral)).toBeLessThan(
      0.58 * Math.abs(coarse.status.massBalance.outflow - integral)
    );
  });
});

it('closes the ledger over 256 transfers below the donor mass ulp', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeSubUlpTransferCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.status.iterationCount).toBe(256);
    expect(result.status.complete).toBe(1);
    expectWithin(result.mass[0], 1 - 3 * 2 ** -19, 2e-7);
    expectWithin(result.mass[1], 3 * 2 ** -19, 2e-10);
    expectWithin(result.status.massBalance.totalMass, 1, 2e-7);
    expectWithin(result.status.massBalance.residual, 0, 2e-7);
  });
});

it('reports tracer mass lost when rounding the published mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeTracerCase(1, 1, {
    grid: {width: 1, height: 1, affine: [2 ** 25, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    mass: [1],
    faceDischargeX: [1, 0],
    boundary: 'open',
    settings: {timeStep: 1, inflowConcentration: 1}
  });
  await withTracerGraph(device, input, async run => {
    const result = await run();
    expect(result.mass).toEqual([1]);
    expect(result.status.complete).toBe(1);
    expect(result.status.massBalance).toEqual({
      initialMass: 2 ** 25,
      totalMass: 2 ** 25,
      inflow: 1,
      outflow: 0,
      reactionLoss: 0,
      residual: -1
    });
  });
});

it('subdivides diffusion in shallow water before the loss rate can underflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const shallowDepth = 2 ** -80;
  for (const carrier of ['fixed-depth', 'continuity'] as const) {
    const input = makeTracerCase(2, 1, {
      depth: [shallowDepth, shallowDepth],
      mass: [shallowDepth, 0],
      carrier,
      settings: {timeStep: 2 ** 81, diffusivity: 2 ** -80, dryDepth: 0}
    });
    await withTracerGraph(device, input, async run => {
      const result = await run();
      expect(result.status).toMatchObject({iterationCount: 3, complete: 1, boundViolationCount: 0});
      expect(result.validity).toEqual([1, 1]);
      expectWithin(result.concentration[0], 13 / 27, 2e-6);
      expectWithin(result.concentration[1], 14 / 27, 2e-6);
    });
  }
});

it('preserves a large stored mass under balanced throughflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const mass = 1.5 * 2 ** 127;
  for (const discharge of [0.5, -0.5]) {
    const input = makeTracerCase(1, 1, {
      mass: [mass],
      faceDischargeX: [discharge, discharge],
      boundary: 'open',
      settings: {timeStep: 1}
    });
    await withTracerGraph(device, input, async run => {
      const result = await run();
      expect(result.mass).toEqual([mass]);
      expect(result.concentration).toEqual([mass]);
      expect(result.status).toMatchObject({complete: 1, iterationCount: 1, boundViolationCount: 0});
      expect(result.status.massBalance).toEqual({
        initialMass: mass,
        totalMass: mass,
        inflow: mass / 2,
        outflow: mass / 2,
        reactionLoss: 0,
        residual: 0
      });
    });
  }
});

it('uses matching accepted runoff discharge and evolving stage depths in a two-cell handoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scheme of ['upwind', 'muscl'] as const) {
    const input = makeRunoffHandoffCase(scheme);
    // The fixture supplies the runoff step's packed X/Y discharge and its pre-step depths.
    // Water continuity independently gives final depths 0.01 and 1.99.
    await withTracerGraph(device, input, async run => {
      const result = await run();
      compareTransport(result, input);
      expect(result.status.complete).toBe(1);
      expectWithin(result.mass[0], 0.01, 2e-6);
      expectWithin(result.mass[1], 1.99, 2e-6);
      expectWithin(result.concentration[0], 1, 3e-6);
      expectWithin(result.concentration[1], 1, 3e-6);
      expectWithin(result.status.massBalance.totalMass, 2, 2e-6);
    });
  }
});

it('transports tracer using the row-face discharge written by a GPU runoff step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const startingDepth = [1, 0.5];
  const input = makeTracerCase(1, 2, {
    depth: startingDepth,
    mass: startingDepth,
    carrier: 'continuity'
  });
  const {grid} = input;
  const settings = {
    timeStep: 0.05,
    courantFactor: 0.5,
    rainfallRate: 0,
    manningRoughness: 0,
    infiltrationRate: 0,
    dryDepth: 1e-5
  };
  const runoffGraph = new GPUCommandGraph(device, {id: 'runoff-for-tracer'});
  const buffers: Buffer[] = [];
  const allocate = (id: string, values: readonly number[]) => {
    const buffer = createOutputBuffer(device, values.length);
    buffers.push(buffer);
    buffer.write(Float32Array.from(values));
    return {buffer, view: importGraphBuffer(runoffGraph, id, buffer, 'float32', values.length)};
  };
  const scalar = (id: string) => createTransientView(runoffGraph, id, 'uint32', 1);
  const volume = (id: string) => createTransientView(runoffGraph, id, 'float32', 1);
  try {
    const waterDepth = allocate('water-depth', startingDepth);
    const faces = allocate('runoff-discharge', [...input.faceDischargeX, ...input.faceDischargeY]);
    const acceptedDuration = allocate('runoff-last-time-step', [0]);
    runoffGraph.add(
      new GPUTerrainSurfaceRunoff({
        grid,
        elevation: {
          id: 'bed',
          format: 'float32',
          storage: {kind: 'buffer', values: allocate('bed', [0, 0]).view}
        },
        parameters: allocate(
          'runoff-parameters',
          Array.from(getGPUTerrainSurfaceRunoffParameterValues(settings, grid))
        ).view,
        timeStepping: 'fixed',
        stepCount: 1,
        state: {
          depth: waterDepth.view,
          depthRemainder: allocate('depth-remainder', [0, 0]).view,
          faceDischarge: faces.view,
          maximumDepth: allocate('maximum-depth', startingDepth).view
        },
        output: {
          velocityMagnitude: createTransientView(runoffGraph, 'speed', 'float32', 2),
          validity: createTransientView(runoffGraph, 'water-validity', 'uint32', 2),
          status: {
            iterationCount: scalar('steps'),
            complete: scalar('complete'),
            approximation: scalar('approximation'),
            validity: scalar('status-validity'),
            cflExceeded: scalar('cfl-exceeded'),
            simulatedTime: volume('simulated-time'),
            lastTimeStep: acceptedDuration.view,
            massBalance: {
              initialStorage: volume('initial-storage'),
              rainIn: volume('rain'),
              infiltrationLoss: volume('infiltration'),
              outflow: volume('outflow'),
              stored: volume('stored'),
              residual: volume('residual')
            }
          }
        }
      })
    );
    const compiled = runoffGraph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const [timeStep] = await readFloat32(acceptedDuration.buffer, 1);
      expect(timeStep).toBe(Math.fround(settings.timeStep));
      const runoffDepth = await readFloat32(waterDepth.buffer, 2);
      const discharge = await readFloat32(faces.buffer, faces.view.length);
      const internalRowFace = input.faceDischargeX.length + 1;
      const expectedDischarge = 9.81 * timeStep * 0.5;
      expectWithin(discharge[internalRowFace], expectedDischarge, 2e-6);
      const expectedMass = startingDepth.map((depth, cell) =>
        cell === 0 ? depth - expectedDischarge * timeStep : depth + expectedDischarge * timeStep
      );

      // The tracer borrows the GPU-written faces and receives the retained pre-step depth.
      await withTracerGraph(
        device,
        {...input, settings: {timeStep}},
        async run => {
          const result = await run();
          expect(result.status.complete).toBe(1);
          for (const [cell, mass] of expectedMass.entries()) {
            expectWithin(result.mass[cell], mass, 2e-6);
            expectWithin(result.mass[cell], runoffDepth[cell], 2e-6);
            expectWithin(result.concentration[cell], 1, 2e-6);
          }
        },
        faces.buffer
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

it('retains a representable tracer transfer when the intermediate water volume underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeSmallCarrierCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.mass).toEqual([0.5, 0.5]);
    expect(result.status.simulatedTime).toBe(2 ** -80);
    expect(result.status.complete).toBe(1);
  });
});

it('retains an exact per-area mass transfer when the integrated face mass underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...makeSmallCarrierCase(),
    depth: [1, 1],
    mass: [2 ** -80, 0],
    settings: {timeStep: 1}
  };
  await withTracerGraph(device, input, async run => {
    const result = await run();
    expect(result.mass).toEqual([2 ** -81, 2 ** -81]);
    expect(result.concentration).toEqual([2 ** -81, 2 ** -81]);
    expect(result.status).toMatchObject({complete: 1, iterationCount: 1, boundViolationCount: 0});
  });
});

it('publishes one stable prefix step even when the requested Courant number exceeds float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeLongIntervalCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    expect(result.status).toMatchObject({
      validity: 1,
      iterationCount: 1,
      iterationLimitReached: 1,
      complete: 0
    });
    expectWithin(result.status.simulatedTime, 0.245, 2e-7);
    expectWithin(result.status.massBalance.outflow, 0.98, 2e-7);
    expectWithin(result.mass[0], 0.02, 2e-7);
  });
});

it('attenuates a large mass to a representable small value even when the exponential alone underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeLargeDecayCase();
  await withTracerGraph(device, input, async run => {
    const result = await run();
    compareTransport(result, input);
    const expected = Math.fround(1e30) * Math.exp(-110);
    expectWithin(result.mass[0], expected, 2e-5 * expected);
    expectWithin(result.concentration[0], expected, 2e-5 * expected);
  });
});

it('clears every status and ledger field on invalid depth, mass and active-face replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = makeBoundaryDecayCase();
  await withTracerGraph(device, input, async run => {
    for (const invalid of [{depth: [-1]}, {mass: [NaN]}, {faceDischargeX: [8, Infinity]}]) {
      const valid = await run(input.settings);
      expect(valid.status.complete).toBe(1);
      expect(valid.status.massBalance.inflow).toBeGreaterThan(0);
      expect(valid.status.massBalance.outflow).toBeGreaterThan(0);
      expect(valid.status.massBalance.reactionLoss).toBeGreaterThan(0);
      const failed = await run(input.settings, invalid);
      compareTransport(failed, {...input, ...invalid});
      const checkpoint = invalid.mass ? 0 : 1;
      expect(failed.status).toEqual({
        complete: 0,
        approximation: 1,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        validity: 0,
        boundViolationCount: 0,
        simulatedTime: 0,
        massBalance: {
          initialMass: checkpoint,
          totalMass: checkpoint,
          inflow: 0,
          outflow: 0,
          reactionLoss: 0,
          residual: 0
        }
      });
    }
    const settings = {...input.settings, dryDepth: 0.1};
    const dry = await run(settings, {depth: [0.1]});
    compareTransport(dry, {...input, settings, depth: [0.1]});
    expect(dry.validity).toEqual([0]);
    expect(dry.concentration[0]).toBeNaN();
    expect(dry.status.complete).toBe(1);
  });
});
