// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  gpuTerrainStaticInundationRecipe,
  GPU_RASTER_INUNDATION_RECORD_VALIDITY,
  GPURasterInundationRecord,
  GPUTerrainShallowWaterRunoff,
  getGPURasterInundationRecordParameterValues,
  getGPUTerrainStaticInundationParameterValues,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {
  FLOOD_CELL_COUNT,
  FLOOD_FIXTURE,
  FLOOD_GRID,
  FLOOD_JOURNEY_ID,
  type createFloodJourneyInputs
} from './flood-journey-data';
import {createFloodJourneyGraph} from './flood-journey-graph';

type FloodInputs = ReturnType<typeof createFloodJourneyInputs>;
const ALL_RECORD_MEASUREMENTS = Object.values(GPU_RASTER_INUNDATION_RECORD_VALIDITY).reduce(
  (mask, flag) => mask | flag,
  0
);

/** Verify each sample while the recorder's latest-step validity still describes it. */
export async function submitFloodRecordSample(
  submit: () => void,
  readValidity: () => Promise<Uint32Array>,
  stepIndex: number,
  signal?: AbortSignal
) {
  submit();
  const validity = await readValidity();
  signal?.throwIfAborted();
  validateRequirement(
    FLOOD_JOURNEY_ID,
    validity.length === FLOOD_CELL_COUNT &&
      validity.every(word => word === ALL_RECORD_MEASUREMENTS),
    `record sample ${stepIndex} validity must certify all 5 measurements in every cell`
  );
  return validity;
}

export async function runFloodWater(
  resources: SpatialAnalysisResources,
  inputs: FloodInputs,
  signal?: AbortSignal
) {
  const runoff = createFloodJourneyGraph(resources, 'runoff', signal);
  const cellDepth = runoff.output('depth', 'float32', FLOOD_CELL_COUNT);
  const cellSpeed = runoff.output('speed', 'float32', FLOOD_CELL_COUNT);
  const cellValidity = runoff.output('cell-validity', 'uint32', FLOOD_CELL_COUNT);
  const complete = runoff.output('complete', 'uint32');
  const simulatedTime = runoff.output('simulated-time', 'float32');
  const lastTimeStep = runoff.output('last-time-step', 'float32');
  const iterationCount = runoff.output('iteration-count', 'uint32');
  const ledger = {
    initialStorage: runoff.output('initial-storage', 'float32'),
    rainIn: runoff.output('rain-in', 'float32'),
    infiltrationLoss: runoff.output('infiltration-loss', 'float32'),
    outflow: runoff.output('outflow', 'float32'),
    stored: runoff.output('stored', 'float32'),
    residual: runoff.output('residual', 'float32')
  };
  const {width, height} = FLOOD_GRID;
  const rainfall = runoff.createBuffer('rainfall', inputs.rainfall);
  const runoffSettings = runoff.createBuffer(
    'settings',
    getGPUTerrainSurfaceRunoffParameterValues(
      {
        timeStep: FLOOD_FIXTURE.timeStepSeconds
      },
      FLOOD_GRID
    )
  );
  const drawdownSettings = getGPUTerrainSurfaceRunoffParameterValues(
    {
      timeStep: FLOOD_FIXTURE.timeStepSeconds,
      infiltrationRate: FLOOD_FIXTURE.drawdownInfiltrationRate
    },
    FLOOD_GRID
  );
  runoff.graph.add(
    new GPUTerrainShallowWaterRunoff({
      grid: FLOOD_GRID,
      elevation: makeGPURasterBand(
        runoff.input('elevation', inputs.elevation, 'float32'),
        FLOOD_GRID
      ),
      rainfall: makeGPURasterBand(runoff.borrow(rainfall, 'float32'), FLOOD_GRID),
      parameters: runoff.borrow(runoffSettings, 'float32'),
      boundary: 'closed',
      timeStepping: 'fixed',
      stepCount: 1,
      state: {
        depth: cellDepth.view,
        momentum: runoff.borrow(runoff.createBuffer('momentum', FLOOD_CELL_COUNT * 8), 'float32x2'),
        depthRemainder: runoff.output('depth-remainder', 'float32', FLOOD_CELL_COUNT).view,
        maximumDepth: runoff.output('solver-maximum-depth', 'float32', FLOOD_CELL_COUNT).view,
        faceDischarge: runoff.output(
          'face-discharge',
          'float32',
          getGPUTerrainSurfaceRunoffFaceCount(width, height)
        ).view
      },
      output: {
        velocityMagnitude: cellSpeed.view,
        validity: cellValidity.view,
        status: {
          complete: complete.view,
          simulatedTime: simulatedTime.view,
          lastTimeStep: lastTimeStep.view,
          iterationCount: iterationCount.view,
          approximation: runoff.output('approximation', 'uint32').view,
          validity: runoff.output('validity', 'uint32').view,
          converged: runoff.output('converged', 'uint32').view,
          iterationLimitReached: runoff.output('iteration-limit', 'uint32').view,
          cflExceeded: runoff.output('cfl-exceeded', 'uint32').view,
          rejectionCount: runoff.output('rejection-count', 'uint32').view,
          retryLimitReached: runoff.output('retry-limit', 'uint32').view,
          minimumDurationReached: runoff.output('minimum-duration', 'uint32').view,
          massBalance: {
            initialStorage: ledger.initialStorage.view,
            rainIn: ledger.rainIn.view,
            infiltrationLoss: ledger.infiltrationLoss.view,
            outflow: ledger.outflow.view,
            stored: ledger.stored.view,
            residual: ledger.residual.view
          }
        }
      }
    })
  );

  const record = createFloodJourneyGraph(resources, 'record', signal);
  const reset = createFloodJourneyGraph(resources, 'record-reset', signal);
  const statistics = record.output('statistics', 'float32', 6 * FLOOD_CELL_COUNT);
  const steps = record.output('steps', 'uint32', 2 * FLOOD_CELL_COUNT);
  const recordValidity = record.output('validity', 'uint32', FLOOD_CELL_COUNT);
  const recordSettings = record.createBuffer(
    'settings',
    getGPURasterInundationRecordParameterValues({
      stepIndex: 0,
      timeStepSeconds: FLOOD_FIXTURE.timeStepSeconds,
      wetDepthThreshold: FLOOD_FIXTURE.wetDepthThreshold
    })
  );
  const validity = record.borrow(cellValidity.buffer, 'uint32');
  record.graph.add(
    new GPURasterInundationRecord({
      grid: FLOOD_GRID,
      depth: makeGPURasterBand(record.borrow(cellDepth.buffer, 'float32'), FLOOD_GRID, {validity}),
      velocityMagnitude: makeGPURasterBand(record.borrow(cellSpeed.buffer, 'float32'), FLOOD_GRID, {
        validity
      }),
      parameters: record.borrow(recordSettings, 'uint32'),
      output: {statistics: statistics.view, steps: steps.view, validity: recordValidity.view}
    })
  );
  for (const node of GPURasterInundationRecord.getResetCommandNodes(reset.graph, {
    statistics: reset.borrow(statistics.buffer, 'float32'),
    steps: reset.borrow(steps.buffer, 'uint32'),
    validity: reset.borrow(recordValidity.buffer, 'uint32')
  }))
    reset.graph.add(node);

  const submitReset = await reset.compile();
  const submitRunoff = await runoff.compile();
  const submitRecord = await record.compile();
  submitReset();
  const acceptedSteps = [];
  let latestValidity: Uint32Array = new Uint32Array(FLOOD_CELL_COUNT);
  for (let stepIndex = 0; stepIndex <= FLOOD_FIXTURE.rainStepCount; stepIndex++) {
    if (stepIndex === FLOOD_FIXTURE.rainStepCount) {
      rainfall.write(new Float32Array(FLOOD_CELL_COUNT));
      runoffSettings.write(drawdownSettings);
    }
    submitRunoff();
    const [
      completed,
      iterations,
      elapsed,
      duration,
      initial,
      rain,
      infiltration,
      outflow,
      stored,
      residual
    ] = await Promise.all([
      complete.read(),
      iterationCount.read(),
      simulatedTime.read(),
      lastTimeStep.read(),
      ledger.initialStorage.read(),
      ledger.rainIn.read(),
      ledger.infiltrationLoss.read(),
      ledger.outflow.read(),
      ledger.stored.read(),
      ledger.residual.read()
    ]);
    signal?.throwIfAborted();
    validateRequirement(
      FLOOD_JOURNEY_ID,
      completed[0] === 1 && iterations[0] === 1 && duration[0] > 0,
      'runoff must accept 1 physical step per record sample'
    );
    recordSettings.write(
      getGPURasterInundationRecordParameterValues({
        stepIndex,
        timeStepSeconds: duration[0],
        wetDepthThreshold: FLOOD_FIXTURE.wetDepthThreshold
      })
    );
    latestValidity = await submitFloodRecordSample(
      submitRecord,
      recordValidity.read,
      stepIndex,
      signal
    );
    acceptedSteps.push({
      timeStepSeconds: duration[0],
      elapsedSeconds: elapsed[0],
      initialStorage: initial[0],
      rainIn: rain[0],
      infiltrationLoss: infiltration[0],
      outflow: outflow[0],
      stored: stored[0],
      residual: residual[0]
    });
  }

  const [depth, speed, peak, stepWords] = await Promise.all([
    cellDepth.read(),
    cellSpeed.read(),
    statistics.read(),
    steps.read()
  ]);
  signal?.throwIfAborted();
  return {
    statistics: statistics.buffer,
    validity: recordValidity.buffer,
    result: {
      depth,
      speed,
      acceptedSteps,
      validity: latestValidity,
      maximumDepth: peak.slice(0, FLOOD_CELL_COUNT),
      durationSeconds: peak.slice(FLOOD_CELL_COUNT, 2 * FLOOD_CELL_COUNT),
      firstArrivalStep: stepWords.slice(0, FLOOD_CELL_COUNT),
      durationSteps: stepWords.slice(FLOOD_CELL_COUNT)
    }
  };
}

export async function runFloodStaticStage(
  resources: SpatialAnalysisResources,
  inputs: FloodInputs,
  signal?: AbortSignal
) {
  const stage = createFloodJourneyGraph(resources, 'hand', signal);
  const wetExtent = stage.output('wet-extent', 'uint32', FLOOD_CELL_COUNT);
  const depth = stage.output('depth', 'float32', FLOOD_CELL_COUNT);
  const validity = stage.output('validity', 'uint32', FLOOD_CELL_COUNT);
  const status = {
    complete: stage.output('complete', 'uint32'),
    converged: stage.output('converged', 'uint32'),
    iterationCount: stage.output('iteration-count', 'uint32'),
    iterationLimitReached: stage.output('iteration-limit', 'uint32')
  };
  stage.graph.add(gpuTerrainStaticInundationRecipe, {
    id: 'terrain-static-inundation',
    mode: 'hand',
    grid: FLOOD_GRID,
    elevation: makeGPURasterBand(stage.input('elevation', inputs.elevation, 'float32'), FLOOD_GRID),
    flowDirections: stage.input('flow-directions', inputs.flowDirections, 'uint32'),
    streams: stage.input('streams', inputs.streams, 'uint32'),
    barrierMask: stage.input('barrier', inputs.barrierMask, 'uint32'),
    maximumIterations: 8,
    parameters: stage.input(
      'settings',
      getGPUTerrainStaticInundationParameterValues({
        mode: 'hand',
        stage: FLOOD_FIXTURE.staticStageMeters
      }),
      'float32'
    ),
    output: {
      wetExtent: wetExtent.view,
      depth: depth.view,
      validity: validity.view,
      status: {
        complete: status.complete.view,
        converged: status.converged.view,
        iterationCount: status.iterationCount.view,
        iterationLimitReached: status.iterationLimitReached.view
      }
    }
  });
  const submit = await stage.compile();
  submit();
  const [complete, converged, iterations, exhausted, depths, cellValidity] = await Promise.all([
    status.complete.read(),
    status.converged.read(),
    status.iterationCount.read(),
    status.iterationLimitReached.read(),
    depth.read(),
    validity.read()
  ]);
  signal?.throwIfAborted();
  validateRequirement(
    FLOOD_JOURNEY_ID,
    complete[0] === 1 && converged[0] === 1 && exhausted[0] === 0,
    'HAND screening must converge within 8 iterations with complete extent'
  );
  return {
    wetExtent: wetExtent.buffer,
    validity: validity.buffer,
    cellValidity,
    result: {
      depth: depths,
      validity: cellValidity,
      status: {
        complete: complete[0],
        converged: converged[0],
        iterationCount: iterations[0],
        iterationLimitReached: exhausted[0]
      }
    }
  };
}
