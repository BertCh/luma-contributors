// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect} from 'vitest';
import {submitGraph} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {createEarthSimulatorGraphIO} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-graph-io';
import type {EarthSimulatorInputs} from '../../../../examples/deck/spatial-analysis-showcase/earth-simulator/earth-simulator-inputs';
import {
  GPUTerrainSurfaceRunoff,
  getGPUTerrainSurfaceRunoffParameterValues
} from '../../../analysis/src/gpu-terrain/surface-runoff/index';
import {
  GPUTerrainSedimentTransport,
  getGPUTerrainSedimentTransportParameterValues
} from '../../../analysis/src/gpu-terrain/sediment-transport/index';
import {
  GPURasterTracerTransport,
  getGPURasterTracerTransportParameterValues
} from '../../../analysis/src/gpu-terrain/tracer-transport/index';
import {makeGPURasterBand} from '../../../analysis/src/raster-analysis/raster-grid/index';

/** Run each contributor in isolation. The test copies accepted forcing through host memory. */
export async function runEarthSimulatorDirect(device: Device, input: EarthSimulatorInputs) {
  const {width, height, timeStep, elevation, depth, sediment, mass} = input;
  const grid: GPURasterMetadata = {
    width,
    height,
    pixelInterpretation: 'area',
    affine: [1, 0, 0, 0, -1, 0]
  };
  const cellCount = width * height;
  const columnFaces = (width + 1) * height;
  const rowFaces = width * (height + 1);

  const water = await stage('direct-runoff', async (graph, buffers, submit) => {
    const depthState = buffers.allocateFloat('depth', depth);
    const depthRemainder = buffers.allocateFloat('remainder', cellCount);
    const discharge = buffers.allocateFloat('discharge', columnFaces + rowFaces);
    const validity = buffers.allocateWord('cell-validity', cellCount);
    const words = buffers.allocateWordScalars('status', [
      'complete',
      'approximation',
      'validity',
      'iterationCount',
      'cflExceeded'
    ] as const);
    const times = buffers.allocateFloatScalars('time', ['simulatedTime', 'lastTimeStep'] as const);
    const ledger = buffers.allocateFloatScalars('ledger', [
      'initialStorage',
      'rainIn',
      'infiltrationLoss',
      'outflow',
      'stored',
      'residual'
    ] as const);
    const settings = getGPUTerrainSurfaceRunoffParameterValues(
      {
        timeStep,
        courantFactor: 0.5,
        manningRoughness: 0.03,
        dryDepth: 1e-5,
        rainfallRate: 0,
        infiltrationRate: 0
      },
      grid
    );
    graph.add(
      new GPUTerrainSurfaceRunoff({
        grid,
        boundary: 'closed',
        timeStepping: 'adaptive',
        stepCount: 1,
        elevation: makeGPURasterBand(buffers.allocateFloat('bed', elevation).view, grid),
        parameters: buffers.allocateFloat('settings', settings).view,
        state: {
          depth: depthState.view,
          depthRemainder: depthRemainder.view,
          faceDischarge: discharge.view,
          maximumDepth: buffers.allocateFloat('maximum-depth', cellCount).view
        },
        output: {
          velocityMagnitude: buffers.allocateFloat('speed', cellCount).view,
          validity: validity.view,
          status: {...words.views, ...times.views, massBalance: ledger.views}
        }
      })
    );
    await submit();
    const [status, timing] = await Promise.all([words.read(), times.read()]);
    expect(status.complete).toBe(1);
    expect(status.iterationCount).toBe(1);
    expect(timing.simulatedTime).toBe(timing.lastTimeStep);
    return {
      timeStep: timing.lastTimeStep,
      depth: await depthState.read(),
      remainder: await depthRemainder.read(),
      discharge: await discharge.read(),
      validity: await validity.read(),
      ledger: await ledger.read()
    };
  });

  const material = await stage('direct-sediment', async (graph, buffers, submit) => {
    const bed = buffers.allocateFloat('bed-after', cellCount);
    const suspension = buffers.allocateFloat('suspended-after', cellCount);
    const validity = buffers.allocateWord('cell-validity', cellCount);
    const words = buffers.allocateWordScalars('status', [
      'complete',
      'approximation',
      'validity',
      'stepCount',
      'cflExceeded',
      'massBalanceExceeded'
    ] as const);
    const ledger = buffers.allocateFloatScalars('ledger', [
      'initialMaterial',
      'storedMaterial',
      'outflow',
      'residual'
    ] as const);
    const settings = getGPUTerrainSedimentTransportParameterValues(
      {
        timeStep: water.timeStep,
        sedimentCapacity: 0.5,
        erosionRate: 1,
        depositionRate: 1,
        maximumBedChange: 0.01,
        massTolerance: 1e-4,
        dryDepth: 1e-5
      },
      grid
    );
    const wetDomain = buffers.allocateWord('runoff-validity', cellCount);
    wetDomain.buffer.write(water.validity);
    const startDepth = makeGPURasterBand(buffers.allocateFloat('start-depth', depth).view, grid, {
      validity: wetDomain.view
    });
    graph.add(
      new GPUTerrainSedimentTransport({
        grid,
        elevation: makeGPURasterBand(buffers.allocateFloat('bed-before', elevation).view, grid),
        sediment: buffers.allocateFloat('suspended-before', sediment).view,
        parameters: buffers.allocateFloat('settings', settings).view,
        // The direct run sets the forcing duration in its parameter block.
        flowSteps: [
          {
            depth: startDepth,
            faceDischarge: buffers.allocateFloat('accepted-discharge', water.discharge).view
          }
        ],
        output: {
          elevation: bed.view,
          sediment: suspension.view,
          validity: validity.view,
          status: {...words.views, massBalance: ledger.views}
        }
      })
    );
    await submit();
    const status = await words.read();
    expect(status.complete).toBe(1);
    expect(status.stepCount).toBe(1);
    return {
      elevation: await bed.read(),
      sediment: await suspension.read(),
      validity: await validity.read(),
      ledger: await ledger.read()
    };
  });

  const tracer = await stage('direct-tracer', async (graph, buffers, submit) => {
    const storedMass = buffers.allocateFloat('mass-after', cellCount);
    const concentration = buffers.allocateFloat('concentration', cellCount);
    const validity = buffers.allocateWord('cell-validity', cellCount);
    const tracerTime = buffers.allocateFloat('time', 1);
    const words = buffers.allocateWordScalars('status', [
      'complete',
      'approximation',
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached',
      'boundViolationCount'
    ] as const);
    const ledger = buffers.allocateFloatScalars('ledger', [
      'initialMass',
      'totalMass',
      'inflow',
      'outflow',
      'reactionLoss',
      'residual'
    ] as const);
    const settings = getGPURasterTracerTransportParameterValues(
      {
        timeStep: water.timeStep,
        diffusivity: 0,
        decayRate: 0,
        settlingVelocity: 0,
        dryDepth: 1e-5,
        maximumConcentration: 1,
        boundTolerance: 1e-5
      },
      grid
    );
    const wetDomain = buffers.allocateWord('runoff-validity', cellCount);
    wetDomain.buffer.write(water.validity);
    graph.add(
      new GPURasterTracerTransport({
        grid,
        boundary: 'closed',
        scheme: 'upwind',
        carrier: 'continuity',
        maximumIterations: 8,
        depth: makeGPURasterBand(buffers.allocateFloat('start-depth', depth).view, grid, {
          validity: wetDomain.view
        }),
        mass: buffers.allocateFloat('mass-before', mass).view,
        faceDischargeX: buffers.allocateFloat(
          'column-discharges',
          water.discharge.slice(0, columnFaces)
        ).view,
        faceDischargeY: buffers.allocateFloat('row-discharges', water.discharge.slice(columnFaces))
          .view,
        parameters: buffers.allocateFloat('settings', settings).view,
        output: {
          mass: storedMass.view,
          concentration: concentration.view,
          validity: validity.view,
          status: {...words.views, simulatedTime: tracerTime.view, massBalance: ledger.views}
        }
      })
    );
    await submit();
    const [status, [simulatedTime]] = await Promise.all([words.read(), tracerTime.read()]);
    return {
      mass: await storedMass.read(),
      concentration: await concentration.read(),
      validity: await validity.read(),
      ledger: await ledger.read(),
      status,
      simulatedTime
    };
  });

  return {water, material, tracer};

  async function stage<Result>(
    name: string,
    execute: (
      graph: GPUCommandGraph<undefined>,
      buffers: ReturnType<typeof createEarthSimulatorGraphIO>,
      submit: () => Promise<void>
    ) => Promise<Result>
  ): Promise<Result> {
    const resources = new SpatialAnalysisResources(device, name);
    try {
      const graph = new GPUCommandGraph<undefined>(device, {id: name});
      return await execute(graph, createEarthSimulatorGraphIO(graph, resources), async () => {
        submitGraph(device, resources.track(await graph.compileAsync()));
      });
    } finally {
      resources.destroy();
    }
  }
}
