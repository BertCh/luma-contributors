// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {getIndicatorGroupMeans} from '@luma-contributors/analysis/dataframe-analysis';
import {getGPURedcapSSDParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import * as arrow from 'apache-arrow';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  prepareTypologyJourney,
  TYPOLOGY_CLASS_COLUMN,
  TYPOLOGY_COMPONENT_COUNT,
  TYPOLOGY_INDICATORS,
  TYPOLOGY_JOURNEY_ID,
  TYPOLOGY_MINIMUM_REGION_SIZE,
  TYPOLOGY_REGION_COUNT,
  type TypologyJourneyInput
} from './typology-journey-data';
import {declareTypologyJourney} from './typology-journey-graph';

type PreparedTypology = ReturnType<typeof prepareTypologyJourney>;

/** Materializes nullable classes, original geometry and profiles from caller readbacks. */
export function materializeTypologyJourney(
  {geometry, joined, neighborhoods}: PreparedTypology,
  standardized: Float32Array,
  pca: {
    validCount: number;
    validity: Uint32Array;
    sourceRows: Uint32Array;
    status: {complete: number};
  },
  regionalization: {
    labels: Uint32Array;
    regionCount: number;
    objective: number;
    status: {complete: number};
  }
) {
  const columnCount = TYPOLOGY_INDICATORS.length;
  const rowCount = joined.length;
  const {labels} = regionalization;
  const hasCertificates =
    pca.status.complete === 1 &&
    pca.validCount === rowCount &&
    pca.validity.length === rowCount &&
    pca.validity.every(value => value === 1) &&
    pca.sourceRows.length === rowCount &&
    pca.sourceRows.every((source, row) => source === row) &&
    standardized.length === rowCount * columnCount &&
    standardized.every(Number.isFinite) &&
    regionalization.status.complete === 1 &&
    regionalization.regionCount === TYPOLOGY_REGION_COUNT &&
    Number.isFinite(regionalization.objective) &&
    labels.length === rowCount &&
    labels.every(label => label < rowCount);
  const rowsByLabel = new Map<number, number[]>();
  if (hasCertificates) {
    for (const [row, label] of labels.entries()) {
      const members = rowsByLabel.get(label) ?? [];
      members.push(row);
      rowsByLabel.set(label, members);
    }
  }
  const complete = Number(
    rowsByLabel.size === TYPOLOGY_REGION_COUNT &&
      [...rowsByLabel.values()].every(rows => rows.length >= TYPOLOGY_MINIMUM_REGION_SIZE)
  );
  const classById = new Map<string, number>();
  const indicators = joined.map(row => row.indicators);
  // Input rows are sorted by stable ID, so class display order is independent of label numbers.
  const classProfiles = (complete ? [...rowsByLabel.values()] : []).map((rows, classIndex) => {
    const neighborhoodIds = rows.map(row => joined[row].id);
    for (const id of neighborhoodIds) classById.set(id, classIndex);
    return {
      classIndex,
      neighborhoodIds,
      count: rows.length,
      ...getIndicatorGroupMeans(indicators, standardized, rows)
    };
  });
  const map = geometry.map(neighborhood => ({
    ...neighborhood,
    classIndex: classById.get(neighborhood.id) ?? null
  }));
  const classIndices = arrow.vectorFromArray(
    map.map(row => row.classIndex),
    new arrow.Uint32()
  );
  const table = neighborhoods.assign(new arrow.Table({[TYPOLOGY_CLASS_COLUMN]: classIndices}));
  return {map, table, classProfiles, status: {complete}};
}

/** Runs the bounded demonstration once and retains only owned CPU results for the scene. */
export async function runTypologyJourney(
  device: Device,
  {
    input,
    signal,
    maximumIterations
  }: {input?: TypologyJourneyInput; signal?: AbortSignal; maximumIterations?: number} = {}
) {
  signal?.throwIfAborted();
  const prepared = prepareTypologyJourney(input);
  const {joined, offsets, neighbors} = prepared;
  const rowCount = joined.length;
  const columnCount = TYPOLOGY_INDICATORS.length;
  const componentCount = TYPOLOGY_COMPONENT_COUNT;
  const resources = new SpatialAnalysisResources(device, TYPOLOGY_JOURNEY_ID);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id: TYPOLOGY_JOURNEY_ID});
    const importView = createGraphBufferImporter(graph);
    const allocate = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const buffer = resources.createBuffer(name, length * Float32Array.BYTES_PER_ELEMENT);
      return {
        view: importView(buffer, format, length),
        read: () => readPackedBuffer(buffer, 0, format, length)
      };
    };
    const scalar = <Format extends 'float32' | 'uint32'>(name: string, format: Format) => {
      const {view, read} = allocate(name, format, 1);
      return {view, read: async () => (await read())[0]};
    };
    const uploadColumn = (column: number) =>
      importView(
        resources.createBuffer(`indicator-${column}`, prepared.columns[column]),
        'float32'
      );
    const standardizedOutput = allocate('standardized-rows', 'float32', rowCount * columnCount);
    const covarianceOutput = allocate('covariance', 'float32', columnCount ** 2);
    const meanOutput = allocate('pca-mean', 'float32', columnCount);
    const eigenvaluesOutput = allocate('eigenvalues', 'float32', componentCount);
    const loadingsOutput = allocate('loadings', 'float32', componentCount * columnCount);
    const varianceRatioOutput = allocate('explained-variance', 'float32', componentCount);
    const scoresOutput = allocate('scores', 'float32', rowCount * componentCount);
    const validityOutput = allocate('row-validity', 'uint32', rowCount);
    const sourceRowsOutput = allocate('source-rows', 'uint32', rowCount);
    const validCountOutput = scalar('valid-count', 'uint32');
    const pcaValidityOutput = scalar('pca-validity', 'uint32');
    const pcaCompleteOutput = scalar('pca-complete', 'uint32');
    const convergedOutput = scalar('pca-converged', 'uint32');
    const iterationCountOutput = scalar('pca-iteration-count', 'uint32');
    const iterationLimitOutput = scalar('pca-iteration-limit', 'uint32');
    const labelsOutput = allocate('labels', 'uint32', rowCount);
    const regionCountOutput = scalar('region-count', 'uint32');
    const objectiveOutput = scalar('within-region-ssd', 'float32');
    const regionCompleteOutput = scalar('regions-complete', 'uint32');
    const inputIncompleteOutput = scalar('regions-input-incomplete', 'uint32');
    const invalidCountOutput = scalar('regions-invalid-count', 'uint32');
    const unresolvedCountOutput = scalar('regions-unresolved-count', 'uint32');
    const parameters = getGPURedcapSSDParameterValues({
      regionCount: TYPOLOGY_REGION_COUNT,
      minimumRegionSize: TYPOLOGY_MINIMUM_REGION_SIZE
    });
    // One unused slot keeps the physical binding nonempty when no polygons share edges.
    const neighborSlots = neighbors.length ? neighbors : Uint32Array.of(0xffffffff);
    declareTypologyJourney(graph, {
      columns: [uploadColumn(0), uploadColumn(1), uploadColumn(2), uploadColumn(3)],
      weights: {
        offsets: importView(resources.createBuffer('offsets', offsets), 'uint32'),
        neighbors: importView(resources.createBuffer('neighbors', neighborSlots), 'uint32'),
        weights: importView(
          resources.createBuffer('weights', new Float32Array(neighborSlots.length).fill(1)),
          'float32'
        )
      },
      parameters: importView(resources.createBuffer('region-parameters', parameters), 'uint32'),
      maximumIterations,
      output: {
        standardized: standardizedOutput.view,
        pca: {
          covariance: covarianceOutput.view,
          mean: meanOutput.view,
          eigenvalues: eigenvaluesOutput.view,
          loadings: loadingsOutput.view,
          explainedVarianceRatio: varianceRatioOutput.view,
          scores: scoresOutput.view,
          validity: validityOutput.view,
          sourceRows: sourceRowsOutput.view,
          validCount: validCountOutput.view,
          status: {
            validity: pcaValidityOutput.view,
            complete: pcaCompleteOutput.view,
            converged: convergedOutput.view,
            iterationCount: iterationCountOutput.view,
            iterationLimitReached: iterationLimitOutput.view
          }
        },
        regionalization: {
          labels: labelsOutput.view,
          regionCount: regionCountOutput.view,
          objective: objectiveOutput.view,
          status: {
            complete: regionCompleteOutput.view,
            inputIncomplete: inputIncompleteOutput.view,
            invalidCount: invalidCountOutput.view,
            unresolvedCount: unresolvedCountOutput.view
          }
        }
      }
    });

    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    submitGraph(device, compiled);
    const reads = [
      standardizedOutput.read(),
      covarianceOutput.read(),
      meanOutput.read(),
      eigenvaluesOutput.read(),
      loadingsOutput.read(),
      varianceRatioOutput.read(),
      scoresOutput.read(),
      validityOutput.read(),
      sourceRowsOutput.read(),
      validCountOutput.read(),
      pcaValidityOutput.read(),
      pcaCompleteOutput.read(),
      convergedOutput.read(),
      iterationCountOutput.read(),
      iterationLimitOutput.read(),
      labelsOutput.read(),
      regionCountOutput.read(),
      objectiveOutput.read(),
      regionCompleteOutput.read(),
      inputIncompleteOutput.read(),
      invalidCountOutput.read(),
      unresolvedCountOutput.read()
    ] as const;
    const [
      standardized,
      covariance,
      mean,
      eigenvalues,
      loadings,
      explainedVarianceRatio,
      scores,
      validity,
      sourceRows,
      validCount,
      pcaValidity,
      pcaComplete,
      converged,
      iterationCount,
      iterationLimitReached,
      labels,
      regionCount,
      objective,
      regionComplete,
      inputIncomplete,
      invalidCount,
      unresolvedCount
    ] = await Promise.all(reads).catch(async (error: unknown) => {
      // Keep the graph and its buffers alive until every started read has finished.
      await Promise.allSettled(reads);
      throw error;
    });
    signal?.throwIfAborted();

    const pca = {
      covariance,
      mean,
      eigenvalues,
      loadings,
      explainedVarianceRatio,
      scores,
      validity,
      sourceRows,
      validCount,
      status: {
        validity: pcaValidity,
        complete: pcaComplete,
        converged,
        iterationCount,
        iterationLimitReached
      }
    };
    const regionalization = {
      labels,
      regionCount,
      objective,
      status: {complete: regionComplete, inputIncomplete, invalidCount, unresolvedCount}
    };
    return {
      ...materializeTypologyJourney(prepared, standardized, pca, regionalization),
      joinedIds: joined.map(neighborhood => neighborhood.id),
      standardized,
      pca,
      regionalization
    };
  } finally {
    resources.destroy();
  }
}
