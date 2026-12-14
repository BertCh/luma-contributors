// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter
} from '@luma-contributors/analysis/computation-record';
import {
  describeRasterWindow,
  getGPURasterBFASTMonitorParameterValues,
  getGPURasterCellStatisticsParameterValues,
  getGPURasterMaskPolygonsParameterValues,
  getGPURasterReprojectionParameterValues,
  GPURasterBFASTMonitor,
  GPURasterCellStatistics,
  GPURasterMaskPolygons,
  GPURasterReprojection,
  GPURasterWindow,
  GPURasterZonalStatistics,
  type GPURasterMaskPolygonsStatus
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUReduction, GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {GPURasterConnectedComponents, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  CHANGE_JOURNEY_ID,
  CHANGE_JOURNEY_NO_ZONE,
  loadChangeJourneyWindows,
  planChangeJourney,
  type ChangeJourneyInput
} from './change-journey-input';
import {
  CHANGE_JOURNEY_POLYGON_STATUS_FIELDS,
  exportChangeJourney,
  type ChangeJourneyExportOptions,
  type ChangeJourneyGeometryStatus,
  type ChangeJourneyZone
} from './change-journey-export';
import {addChangeJourneyMask} from './change-journey-kernels';

const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function makeBand<Format extends 'uint32' | 'float32'>(
  id: string,
  values: GraphDataView<Format>,
  validity: GraphDataView<'uint32'>
): GPURasterBufferBand<Format> {
  return {
    id,
    format: values.format,
    storage: {kind: 'buffer', values},
    validity
  } as GPURasterBufferBand<Format>;
}

export type ChangeJourneyRunOptions = Partial<ChangeJourneyExportOptions> & {
  signal?: AbortSignal;
  /** Read intermediate arrays for inspection on small grids. */
  readStages?: boolean;
};

/** Run one bounded native COG tile journey, retaining all results needed to interpret the file. */
export async function runChangeJourney(
  device: Device,
  input: ChangeJourneyInput,
  options: ChangeJourneyRunOptions = {}
) {
  const {signal, readStages = false, format = 'arrow'} = options;
  signal?.throwIfAborted();
  validateRequirement(
    CHANGE_JOURNEY_ID,
    format === 'arrow' || format === 'geoparquet',
    'format must be arrow or geoparquet'
  );
  const geoParquetCRS = options.geoParquetCRS && structuredClone(options.geoParquetCRS);
  const plan = planChangeJourney(input);
  const {grid, authority, cellCount, cellArea, polygonCapacity, periods, historySliceCount} = plan;
  const zoneDigest = await getChangeJourneyZoneDigest(plan.zones);
  const localOrigin = [grid.affine[2], grid.affine[5]] as const;
  const polygonParameters = getGPURasterMaskPolygonsParameterValues(
    {localOrigin, noDataValue: 0},
    grid
  );
  const windows = await loadChangeJourneyWindows(plan, signal);
  const dates = periods.map(period => new Date(period.timeMilliseconds).toISOString());
  const sliceCount = periods.length;
  const monitoringSliceCount = sliceCount - historySliceCount;
  const timeWords = new Uint32Array(sliceCount * 2);
  periods.forEach(({timeMilliseconds}, slice) => {
    const time = BigInt.asUintN(64, BigInt(timeMilliseconds));
    timeWords[2 * slice] = Number(time & 0xffffffffn);
    timeWords[2 * slice + 1] = Number(time >> 32n);
  });

  const resources = new SpatialAnalysisResources(device, CHANGE_JOURNEY_ID);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id: CHANGE_JOURNEY_ID});
    const importBuffer = createGraphBufferImporter(graph);
    const floats = (name: string, values: Float32Array) =>
      importBuffer(resources.createBuffer(name, values), 'float32');
    function output<Format extends 'uint32' | 'float32'>(
      name: string,
      wordFormat: Format,
      length = cellCount
    ) {
      const buffer = resources.createBuffer(name, WORD_BYTES * length);
      return {
        view: importBuffer(buffer, wordFormat, length),
        read: (liveLength = length) => readPackedBuffer(buffer, 0, wordFormat, liveLength)
      };
    }

    const composites = output('composites', 'float32', cellCount * sliceCount);
    const meanBuffer = resources.createBuffer(
      'period-mean-planes',
      WORD_BYTES * cellCount * sliceCount
    );
    const meanPlanes = importBuffer(meanBuffer, 'float32', cellCount * sliceCount);
    const compositeParameters = floats(
      'composite-parameters',
      getGPURasterCellStatisticsParameterValues()
    );
    const periodOutputs = windows.map((rasters, period) => {
      const aligned = rasters.map((raster, acquisition) => {
        const id = `period-${period}-acquisition-${acquisition}`;
        const window = {bands: [0]};
        const description = describeRasterWindow(raster, window, `${id}-read`);
        validateRequirement(
          CHANGE_JOURNEY_ID,
          description.grid.coordinateReferenceSystem?.authority === authority,
          'acquisitions.source CRS must match grid.coordinateReferenceSystem.authority'
        );
        const rawValues = importBuffer(
          resources.createBuffer(`${id}-raw-values`, WORD_BYTES * description.pixelCount),
          description.bands[0].format,
          description.pixelCount
        );
        const rawValidity = output(`${id}-raw-validity`, 'uint32', description.pixelCount);
        const rawComplete = output(`${id}-raw-complete`, 'uint32', 1);
        const upload = new GPURasterWindow({
          id: `${id}-read`,
          raster,
          window,
          output: {
            bands: [{values: rawValues, validity: rawValidity.view}],
            status: {complete: rawComplete.view}
          }
        });
        // The immutable window producer writes complete=1 with its upload. Failure to upload
        // fails the submission, whereas absent data is carried independently by band validity.
        graph.add(upload);
        const values = output(`${id}-aligned`, 'float32');
        const validity = output(`${id}-aligned-validity`, 'uint32');
        const alignment = {
          sourceGrid: description.grid,
          destinationGrid: {...grid, coordinateReferenceSystem: {authority}}
        };
        graph.add(
          new GPURasterReprojection({
            ...alignment,
            id: `${id}-align`,
            input: upload.raster.bands[0],
            method: 'nearest',
            parameters: floats(`${id}-affine`, getGPURasterReprojectionParameterValues(alignment)),
            output: {values: values.view, validity: validity.view}
          })
        );
        return {values, validity, rawComplete, sourceGrid: description.grid};
      });
      const byteOffset = period * cellCount * WORD_BYTES;
      const mean = {
        view: graph.createDataView(meanPlanes.buffer, {
          format: 'float32',
          length: cellCount,
          byteOffset
        }),
        read: () => readPackedBuffer(meanBuffer, byteOffset, 'float32', cellCount)
      };
      const validCount = output(`period-${period}-valid-count`, 'uint32');
      graph.add(
        new GPURasterCellStatistics({
          id: `period-${period}-composite`,
          grid,
          cellCount,
          layerCount: aligned.length,
          stack: aligned.map(({values, validity}, acquisition) =>
            makeBand(`aligned-${acquisition}`, values.view, validity.view)
          ),
          parameters: compositeParameters,
          output: {mean: mean.view, validCount: validCount.view}
        })
      );
      return {aligned, mean, validCount};
    });
    graph.add(
      new GPUTranspose({
        id: 'pack-composites',
        input: meanPlanes,
        output: composites.view,
        rows: sliceCount,
        columns: cellCount
      })
    );

    const cellSummary = output('break-summary', 'uint32', cellCount * 3);
    const process = output('process', 'float32', cellCount * monitoringSliceCount);
    const coefficients = output('coefficients', 'float32');
    const scores = output('scores', 'float32', 2 * cellCount);
    graph.add(
      new GPURasterBFASTMonitor({
        id: 'detect-breaks',
        cellCount,
        sliceCount,
        historySliceCount,
        harmonicCount: 0,
        includeTrend: false,
        strictMonitoring: true,
        values: composites.view,
        parameters: floats('break-parameters', getGPURasterBFASTMonitorParameterValues(plan)),
        dateAxis: {
          acquisitionTimes: importBuffer(
            resources.createBuffer('dates-int64', timeWords),
            'uint32x2',
            sliceCount
          ),
          temporalContext: {
            encoding: 'int64-words',
            unit: 'millisecond',
            epoch: 0n,
            axis: {kind: 'irregular'}
          }
        },
        output: {
          cellSummary: cellSummary.view,
          process: process.view,
          coefficients: coefficients.view,
          scores: scores.view
        }
      })
    );

    const changeMask = output('change-mask', 'uint32');
    const changeValues = output('change-values', 'float32');
    const monitoredValidity = output('monitored-validity', 'uint32');
    const monitoringIncomplete = output('monitoring-incomplete', 'uint32');
    addChangeJourneyMask(
      graph,
      composites.view,
      cellSummary.view,
      process.view,
      sliceCount,
      historySliceCount,
      {
        mask: changeMask.view,
        values: changeValues.view,
        validity: monitoredValidity.view,
        incomplete: monitoringIncomplete.view
      }
    );
    const unresolvedCount = output('monitoring-unresolved-count', 'uint32', 1);
    graph.add(
      new GPUReduction({
        id: 'count-monitoring-loss',
        input: monitoringIncomplete.view,
        output: unresolvedCount.view,
        operation: 'sum'
      })
    );

    const labels = output('object-labels', 'uint32');
    const labelValidity = output('label-validity', 'uint32');
    const converged = output('labels-converged', 'uint32', 1);
    const iterationCount = output('labels-iteration-count', 'uint32', 1);
    new GPURasterConnectedComponents({
      id: 'label-change-objects',
      width: grid.width,
      height: grid.height,
      connectivity: 4,
      input: makeBand('foreground', changeMask.view, monitoredValidity.view),
      output: labels.view,
      outputValidity: labelValidity.view,
      converged: converged.view,
      iterationCount: iterationCount.view
    }).addToGraph(graph);

    // Each cell exposes at most four edges. Each ring uses four or more edges and one closure point.
    const positionBuffer = resources.createBuffer('positions', 2 * WORD_BYTES * 5 * cellCount);
    const ringOffsets = output('ring-offsets', 'uint32', cellCount + 1);
    const polygonOffsets = output('polygon-offsets', 'uint32', polygonCapacity + 1);
    const polygonClassValue = output('polygon-class', 'uint32', polygonCapacity);
    const polygonArea = output('polygon-area', 'float32', polygonCapacity);
    const sourceFeatureRows = output('polygon-source-row', 'uint32', polygonCapacity);
    const polygonStatusBuffer = resources.createBuffer(
      'polygon-status',
      WORD_BYTES * CHANGE_JOURNEY_POLYGON_STATUS_FIELDS.length
    );
    const polygonStatusHandle = importBuffer(polygonStatusBuffer, 'uint32').buffer;
    const polygonStatus = Object.fromEntries(
      CHANGE_JOURNEY_POLYGON_STATUS_FIELDS.map((field, word) => [
        field,
        graph.createDataView(polygonStatusHandle, {
          format: 'uint32',
          length: 1,
          byteOffset: word * WORD_BYTES
        })
      ])
    ) as GPURasterMaskPolygonsStatus;
    graph.add(
      new GPURasterMaskPolygons({
        id: 'polygonize-change-objects',
        grid,
        connectivity: 4,
        input: makeBand('object-labels', labels.view, labelValidity.view),
        parameters: floats('polygon-parameters', polygonParameters),
        output: {
          positions: importBuffer(positionBuffer, 'float32x2', 5 * cellCount),
          ringOffsets: ringOffsets.view,
          polygonOffsets: polygonOffsets.view,
          polygonClassValue: polygonClassValue.view,
          polygonArea: polygonArea.view,
          sourceFeatureRows: sourceFeatureRows.view,
          status: polygonStatus
        }
      })
    );

    // These totals depend on the full break mask, even when the polygon budget drops features.
    const zoneCapacity = plan.zones.ids.length;
    const zoneCellCount = output('zone-cell-count', 'uint32', zoneCapacity);
    const zoneValidCount = output('zone-valid-count', 'uint32', zoneCapacity);
    const zoneSum = output('zone-changed-count', 'float32', zoneCapacity);
    graph.add(
      new GPURasterZonalStatistics({
        id: 'summarize-administrative-zones',
        grid,
        zoneCapacity,
        ignoredZone: CHANGE_JOURNEY_NO_ZONE,
        zones: importBuffer(resources.createBuffer('zone-rows', plan.zones.rows), 'uint32'),
        values: makeBand('changed-values', changeValues.view, monitoredValidity.view),
        output: {cellCount: zoneCellCount.view, validCount: zoneValidCount.view, sum: zoneSum.view}
      })
    );

    const compiled = resources.track(await graph.compileAsync());
    const sourceDatasetIds = [
      ...new Set([
        ...periods.flatMap(period => period.acquisitions.map(acquisition => acquisition.datasetId)),
        plan.zones.datasetId
      ])
    ];
    const record = createGPUComputationRecord({
      id: CHANGE_JOURNEY_ID,
      domains: ['raster-analysis'],
      adapter: getGPUComputationAdapter(device, 'portable'),
      graphs: [describeGPUCommandGraph(compiled)],
      parameters: {
        provenance: JSON.stringify({
          grid,
          historySliceCount,
          bandwidth: plan.bandwidth,
          criticalValue: plan.criticalValue,
          polygonCapacity,
          strictMonitoring: true,
          periods: periods.map(period => ({
            timeMilliseconds: period.timeMilliseconds,
            acquisitions: period.acquisitions.map(
              ({datasetId, timeMilliseconds, band, window}) => ({
                datasetId,
                timeMilliseconds,
                band,
                window
              })
            )
          })),
          zonesDatasetId: plan.zones.datasetId,
          zoneDigest
        })
      }
    });
    signal?.throwIfAborted();
    submitGraph(device, compiled);
    const statusWords = await readPackedBuffer(
      polygonStatusBuffer,
      0,
      'uint32',
      CHANGE_JOURNEY_POLYGON_STATUS_FIELDS.length
    );
    const polygons = Object.fromEntries(
      CHANGE_JOURNEY_POLYGON_STATUS_FIELDS.map((field, word) => [field, statusWords[word]])
    ) as ChangeJourneyGeometryStatus;
    const labelConvergence = (await converged.read())[0];
    const status = {
      // Certifies object geometry for the break mask. Monitoring loss is reported separately.
      complete: Number(labelConvergence === 1 && polygons.complete === 1),
      monitoring: {unresolvedCount: (await unresolvedCount.read())[0]},
      labels: {
        converged: labelConvergence,
        iterationCount: (await iterationCount.read())[0],
        iterationLimitReached: Number(labelConvergence === 0)
      },
      polygons
    };
    const zoneCells = await zoneCellCount.read();
    const zoneMonitored = await zoneValidCount.read();
    const zoneChanged = await zoneSum.read();
    const zones = plan.zones.ids.map(
      (id, row): ChangeJourneyZone => ({
        id,
        cellCount: zoneCells[row],
        monitoredCellCount: zoneMonitored[row],
        changedCellCount: zoneChanged[row],
        changedArea: zoneChanged[row] * cellArea
      })
    );

    const labelRows = status.complete || readStages ? await labels.read() : undefined;
    const breakSummary = status.complete || readStages ? await cellSummary.read() : undefined;
    const stages = readStages
      ? {
          periods: await Promise.all(
            periodOutputs.map(async period => ({
              aligned: await Promise.all(
                period.aligned.map(async ({values, validity, rawComplete, sourceGrid}) => ({
                  values: await values.read(),
                  validity: await validity.read(),
                  complete: (await rawComplete.read())[0],
                  sourceGrid
                }))
              ),
              mean: await period.mean.read(),
              validCount: await period.validCount.read()
            }))
          ),
          composites: await composites.read(),
          cellSummary: breakSummary!,
          process: await process.read(),
          monitoredValidity: await monitoredValidity.read(),
          changeMask: await changeMask.read(),
          monitoringIncomplete: await monitoringIncomplete.read(),
          labels: labelRows!,
          polygonArea: await polygonArea.read(polygons.count)
        }
      : undefined;
    signal?.throwIfAborted();
    const exported = status.complete
      ? await exportChangeJourney(
          {
            count: polygons.count,
            ringCount: polygons.ringCount,
            vertexCount: polygons.vertexCount,
            positions: await readPackedBuffer(
              positionBuffer,
              0,
              'float32',
              polygons.vertexCount * 2
            ),
            ringOffsets: await ringOffsets.read(polygons.ringCount + 1),
            polygonOffsets: await polygonOffsets.read(polygons.count + 1),
            polygonClassValue: await polygonClassValue.read(polygons.count),
            sourceFeatureRows: await sourceFeatureRows.read(polygons.count)
          },
          {
            labels: labelRows!,
            cellSummary: breakSummary!,
            dates,
            cellArea,
            localOrigin,
            authority
          },
          {
            zones,
            record,
            status: polygons,
            monitoring: status.monitoring,
            sourceDatasetIds
          },
          {format, geoParquetCRS}
        )
      : undefined;
    signal?.throwIfAborted();
    return {grid, dates, status, zones, stages, record, exported};
  } finally {
    resources.destroy();
  }
}

export type ChangeJourneyResult = Awaited<ReturnType<typeof runChangeJourney>>;

async function getChangeJourneyZoneDigest(zones: ChangeJourneyInput['zones']): Promise<string> {
  const assignment = JSON.stringify([zones.ids, Array.from(zones.rows)]);
  const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(assignment));
  return `sha256:${Array.from(new Uint8Array(bytes), word => word.toString(16).padStart(2, '0')).join('')}`;
}
