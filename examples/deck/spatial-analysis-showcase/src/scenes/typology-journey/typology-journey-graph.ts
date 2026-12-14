// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  declarePreparedAnalysisStages,
  validateCapacity,
  validateDisjointWritableViews,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUColumnPCA,
  GPUVariableStandardization,
  type GPUColumnPCAOutput
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  GPURedcapSSDRegions,
  GPU_REDCAP_SSD_MAXIMUM_ROWS,
  type GPURedcapSSDRegionsOutput,
  type GPUSpatialWeights
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {
  TYPOLOGY_COMPONENT_COUNT,
  TYPOLOGY_INDICATORS,
  TYPOLOGY_JOURNEY_ID,
  TYPOLOGY_MINIMUM_REGION_SIZE,
  TYPOLOGY_REGION_COUNT
} from './typology-journey-data';

type IndicatorView = GraphDataView<'float32'>;

export type TypologyJourneyGraphOutput = {
  standardized: IndicatorView;
  pca: GPUColumnPCAOutput & {scores: IndicatorView};
  regionalization: Required<GPURedcapSSDRegionsOutput> & {
    status: Required<NonNullable<GPURedcapSSDRegionsOutput['status']>>;
  };
};

export type TypologyJourneyGraphProps = {
  id?: string;
  /** Four packed, complete indicator columns in the same row order as the CSR. */
  columns: readonly [IndicatorView, IndicatorView, IndicatorView, IndicatorView];
  weights: GPUSpatialWeights;
  /** Packed REDCAP parameters. Use [2, 2] for the showcase materializer's region count and floor. */
  parameters: GraphDataView<'uint32'>;
  maximumIterations?: number;
  output: TypologyJourneyGraphOutput;
};

/**
 * Preflights resident standardization, PCA and REDCAP before adding them to the caller's graph.
 * The caller owns the views, submission and readback. Each status certifies its own stage.
 * Consume the partition for display only when both certificates are set and PCA included the
 * entire CSR row domain.
 */
export function declareTypologyJourney<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TypologyJourneyGraphProps
): void {
  declarePreparedAnalysisStages(graph, props, (target, captured) =>
    addTypologyStages(target, captured)
  );
}

function addTypologyStages<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TypologyJourneyGraphProps
): void {
  const {id = TYPOLOGY_JOURNEY_ID, columns, weights, parameters, maximumIterations, output} = props;
  const rowCount = weights.offsets.length - 1;
  const columnCount = TYPOLOGY_INDICATORS.length;
  validateCapacity(
    id,
    'weights row count',
    rowCount,
    TYPOLOGY_REGION_COUNT * TYPOLOGY_MINIMUM_REGION_SIZE,
    GPU_REDCAP_SSD_MAXIMUM_ROWS
  );
  validateCapacity(id, 'columns length', columns.length, columnCount, columnCount);
  for (const [column, view] of columns.entries()) {
    validateViewLength(id, `columns[${column}]`, view, rowCount);
  }

  const {pca, regionalization, standardized} = output;
  const {status: pcaStatus, ...pcaViews} = pca;
  const {status: regionStatus, ...regionViews} = regionalization;
  const published: Record<string, GraphDataView> = {standardized};
  const stages = {
    pca: pcaViews,
    'pca.status': pcaStatus,
    regionalization: regionViews,
    'regionalization.status': regionStatus
  };
  for (const [stage, views] of Object.entries(stages)) {
    for (const [name, view] of Object.entries(views)) published[`${stage}.${name}`] = view;
  }
  const inputs = [
    ...columns,
    weights.offsets,
    weights.neighbors,
    weights.weights,
    weights.distances,
    ...Object.values(weights.status ?? {}),
    parameters
  ];
  validateDisjointWritableViews(id, published, {separateDispatches: true});
  validateGraphOutputsDisjointFromInputs(id, published, inputs);
  validateGraphViewsBelongToGraph(id, graph, [...inputs, ...Object.values(published)]);
  const columnMajor = createTransientView(
    graph,
    `${id}-internal-standardized-columns`,
    'float32',
    rowCount * columnCount
  );
  for (const [column, values] of columns.entries()) {
    graph.add(
      new GPUVariableStandardization({
        id: `${id}-standardize-${column}`,
        values,
        method: 'z-score',
        variance: 'population',
        output: graph.createDataView(columnMajor.buffer, {
          format: 'float32',
          length: rowCount,
          byteOffset: column * rowCount * Float32Array.BYTES_PER_ELEMENT
        })
      })
    );
  }
  graph.add(
    new GPUTranspose({
      id: `${id}-transpose`,
      input: columnMajor,
      output: standardized,
      rows: columnCount,
      columns: rowCount
    })
  );
  graph.add(
    new GPUColumnPCA({
      id: `${id}-pca`,
      values: standardized,
      columnCount,
      componentCount: TYPOLOGY_COMPONENT_COUNT,
      maximumIterations,
      output: pca
    })
  );
  graph.add(
    new GPURedcapSSDRegions({
      id: `${id}-redcap`,
      values: pca.scores,
      columnCount: TYPOLOGY_COMPONENT_COUNT,
      weights,
      parameters,
      linkage: 'single',
      constraint: 'first-order',
      standardize: false,
      output: regionalization
    })
  );
}
