// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterTracerTransportParameterValues,
  getGPUTerrainSedimentTransportParameterValues,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPURasterTracerTransport,
  GPUTerrainSedimentTransport,
  GPUTerrainSurfaceRunoff
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../../modules/analysis/src/raster-analysis/raster-grid/index';
import {submitGraph} from '../../spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../spatial-analysis-shared/resources';
import {createEarthSimulatorGraphIO} from './earth-simulator-graph-io';
import type {EarthSimulatorInputs} from './earth-simulator-inputs';

const EXAMPLE_ID = 'earth-simulator';
// Cap readback and canvas work even when a caller substitutes a different synthetic grid.
const MAXIMUM_GRID_DIMENSION = 64;
const MINIMUM_TIME_STEP = 0.01;
const MAXIMUM_TIME_STEP = 0.5;
// The showcase uses small, shallow pools. An exhausted transport interval is reported as incomplete.
const MAXIMUM_TRACER_ITERATIONS = 8;

const WATER_MASS_FIELDS = [
  'initialStorage',
  'rainIn',
  'infiltrationLoss',
  'outflow',
  'stored',
  'residual'
] as const;
const SEDIMENT_MASS_FIELDS = ['initialMaterial', 'storedMaterial', 'outflow', 'residual'] as const;
const TRACER_MASS_FIELDS = [
  'initialMass',
  'totalMass',
  'inflow',
  'outflow',
  'reactionLoss',
  'residual'
] as const;

type ResultField = {validity: Uint32Array};

export type EarthSimulatorResult = {
  width: number;
  height: number;
  /** The duration accepted by runoff and advanced by both transports. */
  timeStep: number;
  initialElevation: Float32Array;
  water: ResultField & {
    depth: Float32Array;
    depthRemainder: Float32Array;
    massBalance: Record<(typeof WATER_MASS_FIELDS)[number], number>;
  };
  sediment: ResultField & {
    elevation: Float32Array;
    sediment: Float32Array;
    initialSuspension: number;
    storedSuspension: number;
    massBalance: Record<(typeof SEDIMENT_MASS_FIELDS)[number], number>;
  };
  tracer: ResultField & {
    mass: Float32Array;
    concentration: Float32Array;
    massBalance: Record<(typeof TRACER_MASS_FIELDS)[number], number>;
  };
  /** Exactly one certifies that all three stages completed the same accepted step. */
  status: {complete: 1};
};

/**
 * A closed, source-free, one-step comparison on a local one-meter square grid.
 * Each run starts from the construction snapshot and owns its temporary GPU resources.
 * Runoff receives the original bed. Erosion changes the bed for display after the flow solve.
 */
export class EarthSimulator {
  private readonly inputs: EarthSimulatorInputs;

  constructor({width, height, timeStep, elevation, depth, sediment, mass}: EarthSimulatorInputs) {
    validateCapacity(EXAMPLE_ID, 'width', width, 1, MAXIMUM_GRID_DIMENSION);
    validateCapacity(EXAMPLE_ID, 'height', height, 1, MAXIMUM_GRID_DIMENSION);
    validateFiniteNumber(
      EXAMPLE_ID,
      'timeStep',
      timeStep,
      Math.fround(MINIMUM_TIME_STEP),
      MAXIMUM_TIME_STEP
    );
    const cellCount = width * height;
    for (const [name, values] of Object.entries({elevation, depth, sediment, mass})) {
      validateRequirement(
        EXAMPLE_ID,
        values instanceof Float32Array && values.length === cellCount,
        `${name} must contain exactly ${cellCount} packed float32 cells`
      );
    }
    this.inputs = {
      width,
      height,
      timeStep: Math.fround(timeStep),
      elevation: elevation.slice(),
      depth: depth.slice(),
      sediment: sediment.slice(),
      mass: mass.slice()
    };
  }

  async run(device: Device): Promise<EarthSimulatorResult> {
    const {width, height, timeStep, elevation, depth, sediment, mass} = this.inputs;
    const grid = makeGPURasterMetadata({width, height});
    const cellCount = width * height;
    const resources = new SpatialAnalysisResources(device, EXAMPLE_ID);

    try {
      const runoffGraph = new GPUCommandGraph<undefined>(device, {id: `${EXAMPLE_ID}-runoff`});
      const runoff = createEarthSimulatorGraphIO(runoffGraph, resources);
      const initialBed = runoff.allocateFloat('initial-bed', elevation);
      const acceptedDepth = runoff.allocateFloat('accepted-depth', depth);
      const depthRemainder = runoff.allocateFloat('depth-remainder', cellCount);
      const faceCount = getGPUTerrainSurfaceRunoffFaceCount(width, height);
      const discharge = runoff.allocateFloat('face-discharge', faceCount);
      const waterValidity = runoff.allocateWord('water-validity', cellCount);
      const waterWords = runoff.allocateWordScalars('water-status', [
        'complete',
        'approximation',
        'iterationCount',
        'validity',
        'cflExceeded'
      ] as const);
      const waterTimes = runoff.allocateFloatScalars('water-status', [
        'simulatedTime',
        'lastTimeStep'
      ] as const);
      const waterLedger = runoff.allocateFloatScalars('water-ledger', WATER_MASS_FIELDS);
      const runoffValues = getGPUTerrainSurfaceRunoffParameterValues({timeStep}, grid);
      const runoffParameters = resources.createParameterBuffer(
        'runoff-parameters',
        'float32',
        runoffValues.length,
        runoffValues
      );
      runoffGraph.add(
        new GPUTerrainSurfaceRunoff({
          grid,
          elevation: makeGPURasterBand(initialBed.view, grid, {id: 'initial-bed'}),
          parameters: runoffParameters.importToGraph(runoffGraph),
          boundary: 'closed',
          timeStepping: 'adaptive',
          stepCount: 1,
          state: {
            depth: acceptedDepth.view,
            depthRemainder: depthRemainder.view,
            faceDischarge: discharge.view,
            maximumDepth: runoff.allocateFloat('maximum-depth', cellCount).view
          },
          output: {
            velocityMagnitude: runoff.allocateFloat('velocity-magnitude', cellCount).view,
            validity: waterValidity.view,
            status: {...waterWords.views, ...waterTimes.views, massBalance: waterLedger.views}
          }
        })
      );
      submitGraph(device, resources.track(await runoffGraph.compileAsync()));

      // Read acceptance evidence before scheduling either consumer. Only scalar words cross the
      // host at this boundary. The accepted discharge and timestep buffers stay GPU-resident.
      const [waterStatus, {lastTimeStep, simulatedTime}] = await Promise.all([
        waterWords.readSelected(['complete', 'validity', 'iterationCount']),
        waterTimes.read()
      ]);
      if (
        waterStatus.complete !== 1 ||
        waterStatus.validity !== 1 ||
        waterStatus.iterationCount !== 1 ||
        !Number.isFinite(lastTimeStep) ||
        lastTimeStep <= 0 ||
        simulatedTime !== lastTimeStep
      ) {
        throw new Error(`${EXAMPLE_ID} runoff did not publish one complete accepted step`);
      }

      const transportGraph = new GPUCommandGraph<undefined>(device, {
        id: `${EXAMPLE_ID}-transport`
      });
      const transport = createEarthSimulatorGraphIO(transportGraph, resources);
      const startDepth = makeGPURasterBand(
        transport.allocateFloat('start-depth', depth).view,
        grid,
        {id: 'start-depth', validity: transport.borrow(waterValidity.buffer, 'uint32', cellCount)}
      );
      const bed = makeGPURasterBand(
        transport.borrow(initialBed.buffer, 'float32', cellCount),
        grid,
        {id: 'initial-bed'}
      );
      const faceDischarge = transport.borrow(discharge.buffer, 'float32', faceCount);
      const acceptedDuration = transport.borrow(waterTimes.buffers.lastTimeStep, 'float32', 1);
      const elevationOutput = transport.allocateFloat('eroded-bed', cellCount);
      const suspension = transport.allocateFloat('suspension', cellCount);
      const sedimentValidity = transport.allocateWord('sediment-validity', cellCount);
      const sedimentWords = transport.allocateWordScalars('sediment-status', [
        'complete',
        'approximation',
        'validity',
        'stepCount',
        'cflExceeded',
        'massBalanceExceeded'
      ] as const);
      const sedimentLedger = transport.allocateFloatScalars(
        'sediment-ledger',
        SEDIMENT_MASS_FIELDS
      );
      // The flow-step view supplies the accepted duration when runoff shortens the request.
      const sedimentValues = getGPUTerrainSedimentTransportParameterValues(
        {timeStep, sedimentCapacity: 0.5},
        grid
      );
      const sedimentParameters = resources.createParameterBuffer(
        'sediment-parameters',
        'float32',
        sedimentValues.length,
        sedimentValues
      );
      transportGraph.add(
        new GPUTerrainSedimentTransport({
          grid,
          elevation: bed,
          sediment: transport.allocateFloat('initial-sediment', sediment).view,
          flowSteps: [{depth: startDepth, faceDischarge, timeStep: acceptedDuration}],
          parameters: sedimentParameters.importToGraph(transportGraph),
          output: {
            elevation: elevationOutput.view,
            sediment: suspension.view,
            validity: sedimentValidity.view,
            status: {...sedimentWords.views, massBalance: sedimentLedger.views}
          }
        })
      );

      const columnFaceCount = (width + 1) * height;
      const tracerMass = transport.allocateFloat('tracer-mass', cellCount);
      const concentration = transport.allocateFloat('concentration', cellCount);
      const tracerValidity = transport.allocateWord('tracer-validity', cellCount);
      const tracerWords = transport.allocateWordScalars('tracer-status', [
        'complete',
        'approximation',
        'validity',
        'iterationCount',
        'converged',
        'iterationLimitReached',
        'boundViolationCount'
      ] as const);
      const tracerTime = transport.allocateFloat('tracer-status-simulatedTime', 1);
      const tracerLedger = transport.allocateFloatScalars('tracer-ledger', TRACER_MASS_FIELDS);
      const tracerValues = getGPURasterTracerTransportParameterValues(
        {timeStep: lastTimeStep, maximumConcentration: 1},
        grid
      );
      const tracerParameters = resources.createParameterBuffer(
        'tracer-parameters',
        'float32',
        tracerValues.length,
        tracerValues
      );
      transportGraph.add(
        new GPURasterTracerTransport({
          grid,
          depth: startDepth,
          mass: transport.allocateFloat('initial-tracer', mass).view,
          faceDischargeX: transport.borrowFloatSlice(discharge.buffer, 0, columnFaceCount),
          faceDischargeY: transport.borrowFloatSlice(
            discharge.buffer,
            columnFaceCount,
            faceCount - columnFaceCount
          ),
          parameters: tracerParameters.importToGraph(transportGraph),
          boundary: 'closed',
          carrier: 'continuity',
          maximumIterations: MAXIMUM_TRACER_ITERATIONS,
          output: {
            mass: tracerMass.view,
            concentration: concentration.view,
            validity: tracerValidity.view,
            status: {
              ...tracerWords.views,
              simulatedTime: tracerTime.view,
              massBalance: tracerLedger.views
            }
          }
        })
      );
      submitGraph(device, resources.track(await transportGraph.compileAsync()));

      const [sedimentStatus, tracerStatus, [tracerDuration]] = await Promise.all([
        sedimentWords.readSelected([
          'complete',
          'validity',
          'stepCount',
          'cflExceeded',
          'massBalanceExceeded'
        ]),
        tracerWords.readSelected([
          'complete',
          'validity',
          'iterationLimitReached',
          'boundViolationCount'
        ]),
        tracerTime.read()
      ]);
      if (
        sedimentStatus.complete !== 1 ||
        sedimentStatus.validity !== 1 ||
        sedimentStatus.stepCount !== 1
      ) {
        throw new Error(
          `${EXAMPLE_ID} sediment step incomplete ` +
            `(CFL ${sedimentStatus.cflExceeded}, ledger excess ${sedimentStatus.massBalanceExceeded})`
        );
      }
      if (
        tracerStatus.complete !== 1 ||
        tracerStatus.validity !== 1 ||
        tracerDuration !== lastTimeStep
      ) {
        throw new Error(
          `${EXAMPLE_ID} tracer interval incomplete (iteration limit ${tracerStatus.iterationLimitReached}, ` +
            `bound violations ${tracerStatus.boundViolationCount})`
        );
      }

      const [
        [finalDepth, finalDepthRemainder, waterMask, waterBalance],
        [finalElevation, finalSuspension, sedimentMask, materialBalance],
        [finalMass, finalConcentration, tracerMask, tracerBalance]
      ] = await Promise.all([
        Promise.all([
          acceptedDepth.read(),
          depthRemainder.read(),
          waterValidity.read(),
          waterLedger.read()
        ]),
        Promise.all([
          elevationOutput.read(),
          suspension.read(),
          sedimentValidity.read(),
          sedimentLedger.read()
        ]),
        Promise.all([
          tracerMass.read(),
          concentration.read(),
          tracerValidity.read(),
          tracerLedger.read()
        ])
      ]);
      // Each valid pixel covers one square meter. Report suspension separately from the native
      // bed-plus-suspension ledger, which keeps its own exact accumulation and residual.
      let initialSuspension = 0;
      let storedSuspension = 0;
      for (let index = 0; index < cellCount; index++) {
        if (sedimentMask[index]) {
          initialSuspension += sediment[index];
          storedSuspension += finalSuspension[index];
        }
      }
      return {
        width,
        height,
        timeStep: lastTimeStep,
        initialElevation: elevation.slice(),
        water: {
          depth: finalDepth,
          depthRemainder: finalDepthRemainder,
          validity: waterMask,
          massBalance: waterBalance
        },
        sediment: {
          elevation: finalElevation,
          sediment: finalSuspension,
          validity: sedimentMask,
          massBalance: materialBalance,
          initialSuspension,
          storedSuspension
        },
        tracer: {
          mass: finalMass,
          concentration: finalConcentration,
          validity: tracerMask,
          massBalance: tracerBalance
        },
        status: {complete: 1}
      };
    } finally {
      resources.destroy();
    }
  }
}
