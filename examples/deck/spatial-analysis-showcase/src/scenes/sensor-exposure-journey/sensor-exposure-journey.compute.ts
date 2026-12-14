// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUInequalityParameterValues,
  getInt64TimeWords,
  GPUInequality,
  GPUTimeWordsRelative
} from '@luma-contributors/analysis/dataframe-analysis';
import {gpuStationStackRecipe} from '@luma-contributors/analysis/raster-analysis';
import {
  getGPUSpaceTimeKrigingParameterValues,
  GPUSpaceTimeKriging,
  GPUZonalStatistics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  createSensorExposureFixture,
  SENSOR_EXPOSURE_ID,
  SENSOR_EXPOSURE_MODEL
} from './sensor-exposure-data';
import {
  addSensorObservationPacking,
  addSensorPredictionExtraction
} from './sensor-exposure-handoffs';

/** Declare the scene on a caller-owned graph without compiling or submitting it. */
export function declareSensorExposureJourney(
  graph: GPUCommandGraph<undefined>,
  resources: SpatialAnalysisResources
) {
  const fixture = createSensorExposureFixture();
  const {cells, observations, periodAxis, stationPositions, spatialContext, temporalContext} =
    fixture;
  const id = SENSOR_EXPOSURE_ID;
  const borrow = createGraphBufferImporter(graph);
  const createOutput = (name: string, wordCount: number) =>
    resources.createBuffer(name, Uint32Array.BYTES_PER_ELEMENT * wordCount);
  const rowCount = observations.length;
  const cellCount = cells.length;
  const zoneCount = fixture.zoneNames.length;
  const slotCount = stationPositions.length * periodAxis.count;
  const rowSlots = createOutput('row-slots', rowCount);
  const stationInvalidCount = createOutput('station-invalid-count', 1);
  const slotValues = createOutput('station-values', slotCount);
  const slotValidity = createOutput('station-validity', slotCount);
  const slotValidCount = createOutput('station-valid-count', slotCount);
  const times = createOutput('relative-times', rowCount);
  const rawPredictions = createOutput('raw-predictions', 4 * cellCount);
  const krigingStatus = createOutput('kriging-status', cellCount);
  const predictions = createOutput('predictions', cellCount);
  const predictionValidity = createOutput('prediction-validity', cellCount);
  const zoneMean = createOutput('zone-mean', zoneCount);
  const coveredPopulation = createOutput('covered-population', zoneCount);
  const totalPopulation = createOutput('total-population', zoneCount);
  const zoneValidCount = createOutput('zone-valid-count', zoneCount);
  const gini = createOutput('gini', 1);
  const inequalityCounts = createOutput('inequality-counts', 1);

  const timestamps = borrow(
    resources.createBuffer(
      'absolute-times',
      getInt64TimeWords(BigInt64Array.from(observations, observation => observation.time))
    ),
    'uint32x2'
  );
  const observationValues = borrow(
    resources.createBuffer(
      'original-values',
      Float32Array.from(observations, observation => observation.value)
    ),
    'float32'
  );
  const stationStackId = `${id}-stack`;
  graph.add(gpuStationStackRecipe, {
    id: stationStackId,
    stationIds: borrow(
      resources.createBuffer(
        'station-ids',
        Uint32Array.from(observations, observation => observation.station)
      ),
      'uint32'
    ),
    stationCount: stationPositions.length,
    timestamps,
    temporalContext,
    periodAxis,
    values: observationValues,
    mask: borrow(
      resources.createBuffer(
        'observation-mask',
        Uint32Array.from(observations, observation => observation.mask)
      ),
      'uint32'
    ),
    output: {
      values: borrow(slotValues, 'float32'),
      validity: borrow(slotValidity, 'uint32'),
      validCount: borrow(slotValidCount, 'uint32'),
      rowSlots: borrow(rowSlots, 'uint32'),
      status: {invalidCount: borrow(stationInvalidCount, 'uint32')}
    }
  });
  const stationStack = graph.getContribution(stationStackId, gpuStationStackRecipe);

  const timeView = borrow(times, 'float32');
  const observationTimes = new GPUTimeWordsRelative({
    id: `${id}-observation-times`,
    timestamps,
    temporalContext,
    origin: periodAxis.origin,
    output: timeView
  });
  const queryTimes = createTransientView(
    graph,
    `${id}-internal-relative-query-times`,
    'float32',
    cellCount
  );
  const predictionTimes = new GPUTimeWordsRelative({
    id: `${id}-query-times`,
    timestamps: borrow(
      resources.createBuffer(
        'absolute-query-times',
        getInt64TimeWords(new BigInt64Array(cellCount).fill(fixture.predictionTime))
      ),
      'uint32x2'
    ),
    temporalContext,
    origin: periodAxis.origin,
    output: queryTimes
  });
  graph.add(observationTimes);
  graph.add(predictionTimes);

  const positions = createTransientView(
    graph,
    `${id}-internal-row-positions`,
    'float32x2',
    rowCount
  );
  const krigingObservations = createTransientView(
    graph,
    `${id}-internal-observations`,
    'float32x4',
    rowCount
  );
  addSensorObservationPacking(graph, periodAxis.count, {
    rowSlots: stationStack.outputs.rowSlots,
    stationPositions: borrow(
      resources.createBuffer('station-positions', Float32Array.from(stationPositions.flat())),
      'float32x2'
    ),
    values: observationValues,
    positions,
    observations: krigingObservations
  });
  const predictionRows = borrow(rawPredictions, 'float32x4');
  const status = borrow(krigingStatus, 'uint32');
  graph.add(
    new GPUSpaceTimeKriging({
      id: `${id}-kriging`,
      spatialContext,
      temporalContext: observationTimes.outputTemporalContext,
      queryTemporalContext: predictionTimes.outputTemporalContext,
      positions,
      times: timeView,
      observations: krigingObservations,
      queries: borrow(
        resources.createBuffer(
          'cell-centers',
          Float32Array.from(cells.flatMap(cell => cell.center))
        ),
        'float32x2'
      ),
      queryTimes,
      mode: 'simple',
      neighborCount: rowCount,
      parameters: borrow(
        resources.createBuffer(
          'kriging-input-settings',
          getGPUSpaceTimeKrigingParameterValues(SENSOR_EXPOSURE_MODEL)
        ),
        'float32'
      ),
      output: {values: predictionRows, status}
    })
  );

  const values = borrow(predictions, 'float32');
  addSensorPredictionExtraction(
    graph,
    predictionRows,
    status,
    values,
    borrow(predictionValidity, 'uint32')
  );
  const population = borrow(
    resources.createBuffer(
      'cell-population',
      Float32Array.from(cells, cell => cell.population)
    ),
    'float32'
  );
  const features = {
    kind: 'feature-rows' as const,
    pointFeatureRows: borrow(
      resources.createBuffer(
        'cell-zones',
        Uint32Array.from(cells, cell => cell.zone)
      ),
      'uint32'
    ),
    featureCount: zoneCount
  };
  const mean = borrow(zoneMean, 'float32');
  const weightSum = borrow(coveredPopulation, 'float32');
  graph.add(
    new GPUZonalStatistics({
      id: `${id}-exposure-by-zone`,
      features,
      spatialContext,
      values,
      weights: population,
      output: {mean, weightSum, validCount: borrow(zoneValidCount, 'uint32')}
    })
  );
  graph.add(
    new GPUZonalStatistics({
      id: `${id}-population-by-zone`,
      features,
      spatialContext,
      values: population,
      output: {sum: borrow(totalPopulation, 'float32')}
    })
  );

  // Pool the zone means in one inequality group. Each covered resident is represented
  // at their zone's mean; a zone with no covered population supplies zero weight.
  graph.add(
    new GPUInequality({
      id: `${id}-inequality`,
      values: mean,
      zoneIds: borrow(
        resources.createBuffer('inequality-group', new Uint32Array(zoneCount)),
        'uint32'
      ),
      zoneCount: 1,
      weights: weightSum,
      parameters: borrow(
        resources.createBuffer('inequality-parameters', getGPUInequalityParameterValues()),
        'float32'
      ),
      output: {gini: borrow(gini, 'float32'), counts: borrow(inequalityCounts, 'uint32')}
    })
  );

  const outputBuffers = {
    rowSlots,
    stationInvalidCount,
    slotValues,
    slotValidity,
    slotValidCount,
    times,
    rawPredictions,
    krigingStatus,
    predictions,
    predictionValidity,
    zoneMean,
    coveredPopulation,
    totalPopulation,
    zoneValidCount,
    gini,
    inequalityCounts
  };
  return {fixture, outputBuffers, relativeTemporalContext: observationTimes.outputTemporalContext};
}

/** Run one compute submission followed by 16 buffer readbacks, each with a WebGPU staging copy. */
export async function runSensorExposureJourney(device: Device, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const id = SENSOR_EXPOSURE_ID;
  const resources = new SpatialAnalysisResources(device, id);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id});
    const {fixture, outputBuffers, relativeTemporalContext} = declareSensorExposureJourney(
      graph,
      resources
    );
    const {cells, observations, periodAxis, stationPositions, zoneNames} = fixture;
    const rowCount = observations.length;
    const cellCount = cells.length;
    const zoneCount = zoneNames.length;
    const slotCount = stationPositions.length * periodAxis.count;
    const {
      rowSlots,
      stationInvalidCount,
      slotValues,
      slotValidity,
      slotValidCount,
      times,
      rawPredictions,
      krigingStatus,
      predictions,
      predictionValidity,
      zoneMean,
      coveredPopulation,
      totalPopulation,
      zoneValidCount,
      gini,
      inequalityCounts
    } = outputBuffers;
    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    submitGraph(device, compiled);
    const [
      mappedSlots,
      invalidCount,
      denseValues,
      denseValidity,
      denseCount,
      relativeTimes,
      raw,
      solveStatus,
      prediction,
      validity,
      meanByZone,
      covered,
      total,
      validCount,
      coefficient,
      includedZones
    ] = await Promise.all([
      readPackedBuffer(rowSlots, 0, 'uint32', rowCount),
      readPackedBuffer(stationInvalidCount, 0, 'uint32', 1),
      readPackedBuffer(slotValues, 0, 'float32', slotCount),
      readPackedBuffer(slotValidity, 0, 'uint32', slotCount),
      readPackedBuffer(slotValidCount, 0, 'uint32', slotCount),
      readPackedBuffer(times, 0, 'float32', rowCount),
      readPackedBuffer(rawPredictions, 0, 'float32', 4 * cellCount),
      readPackedBuffer(krigingStatus, 0, 'uint32', cellCount),
      readPackedBuffer(predictions, 0, 'float32', cellCount),
      readPackedBuffer(predictionValidity, 0, 'uint32', cellCount),
      readPackedBuffer(zoneMean, 0, 'float32', zoneCount),
      readPackedBuffer(coveredPopulation, 0, 'float32', zoneCount),
      readPackedBuffer(totalPopulation, 0, 'float32', zoneCount),
      readPackedBuffer(zoneValidCount, 0, 'uint32', zoneCount),
      readPackedBuffer(gini, 0, 'float32', 1),
      readPackedBuffer(inequalityCounts, 0, 'uint32', 1)
    ]);
    signal?.throwIfAborted();
    return {
      fixture,
      stations: {
        rowSlots: mappedSlots,
        values: denseValues,
        validity: denseValidity,
        validCount: denseCount,
        status: {invalidCount: invalidCount[0]},
        relativeTimes,
        relativeTemporalContext
      },
      prediction: {
        values: prediction,
        validity,
        status: solveStatus,
        variance: Float32Array.from(cells, (_, index) => raw[4 * index + 1]),
        neighborCount: Float32Array.from(cells, (_, index) => raw[4 * index + 3])
      },
      zones: {mean: meanByZone, coveredPopulation: covered, totalPopulation: total, validCount},
      inequality: {gini: coefficient[0], count: includedZones[0]}
    };
  } finally {
    resources.destroy();
  }
}
