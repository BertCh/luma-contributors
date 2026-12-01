// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  doGraphDataViewsOverlap,
  validatePackedView,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPULocalPermutationTest,
  getGPUPermutationParameterValues,
  GPU_PERMUTATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  MAXIMUM_KEPLER_LOCAL_MORAN_PERMUTATIONS,
  MAXIMUM_KEPLER_LOCAL_MORAN_PERMUTATION_ROWS,
  type KeplerMultipleTestingMethod
} from '../recipes/analysis-recipe';
import {captureKeplerConstructionFields} from './construction-snapshot';
import type {KeplerAnalysisProvenance} from './analysis-bindings';
import {addKeplerLinearKernel, KEPLER_ANALYSIS_ROW_TILE_SIZE} from './analysis-scaling';
import {
  getKeplerPointWeightsMaximumNeighbors,
  type KeplerPointWeightsBinding
} from './point-weights';
import {
  getKeplerPointWeightsViews,
  snapshotKeplerPointWeightsBinding,
  validateKeplerWeightsOutputs
} from './point-weights-chunked';
import {copyPointStatus} from './point-hotspots';
import {addInferenceOverflow, createPermutationOverflowViews} from './point-local-moran';

export type KeplerPointBivariateLocalMoranSettings = Readonly<{
  islands: 'exclude' | 'keep';
  multipleTesting: KeplerMultipleTestingMethod;
  significanceLevel: number;
  /** Conditional permutations per row, 1 to 9999. */
  permutationCount: number;
  seed: number;
}>;

export type KeplerPointBivariateLocalMoranOutputs = {
  /** Bivariate Local Moran I per row (esda `Moran_Local_BV` scaling), NaN where not tested. */
  localI?: GraphDataView<'float32'>;
  pValues?: GraphDataView<'float32'>;
  adjustedPValues?: GraphDataView<'float32'>;
  /** 1 HH, 2 LH, 3 LL, 4 HL in (x_i, lag of y), 0 where not significant. */
  quadrants?: GraphDataView<'uint32'>;
  significant?: GraphDataView<'uint32'>;
  status?: {
    /** Incomplete weights, including a failed certificate, or an exceeded neighbor limit. */
    inferenceOverflow?: GraphDataView<'uint32'>;
    weightsOverflow?: GraphDataView<'uint32'>;
  };
};

export type KeplerPointBivariateLocalMoranProps = KeplerAnalysisProvenance & {
  id?: string;
  settings: KeplerPointBivariateLocalMoranSettings;
  /** Focus variable x: the value at location i. */
  values: GraphDataView<'float32'>;
  /** Neighbor variable y: the weighted lag is taken over y (GeoDa bivariate Local Moran). */
  secondValues: GraphDataView<'float32'>;
  /** Declared population intersected with source numeric validity. */
  mask: GraphDataView<'uint32'>;
  pointWeights: KeplerPointWeightsBinding;
  outputs?: KeplerPointBivariateLocalMoranOutputs;
};

/**
 * Bivariate Local Moran's I (Anselin 2019; GeoDa and esda `Moran_Local_BV`) on original point
 * rows: `I_i = (n - 1) z^x_i sum_j w_ij z^y_j / sqrt(SS_x SS_y)` with conditional permutation
 * inference that draws the y values of the neighbor slots from the other rows. Rows are included
 * only when x, y, the population mask and the coordinates are all valid. Binary weights are used
 * as built by the shared point topology; there is no analytic variance, so permutation inference
 * is always used, with any multiple-testing correction applied over tested rows. Permutations are
 * keyed by the global row index and tiled across rows, so results do not depend on row tiling or
 * on the number of rows, up to 2^24 - 1.
 */
export function addKeplerPointBivariateLocalMoran<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: KeplerPointBivariateLocalMoranProps
) {
  const fields = captureKeplerConstructionFields(props, [
    'id',
    'source',
    'population',
    'selectionRevision',
    'settings',
    'values',
    'secondValues',
    'mask',
    'pointWeights',
    'outputs'
  ]);
  const id = fields.id ?? 'kepler-point-bivariate-local-moran';
  const settings = captureKeplerConstructionFields(fields.settings, [
    'islands',
    'multipleTesting',
    'significanceLevel',
    'permutationCount',
    'seed'
  ]);
  const {values, secondValues, mask} = fields;
  const source = captureKeplerConstructionFields(fields.source, ['datasetId', 'revision']);
  const pointWeights = snapshotKeplerPointWeightsBinding(id, fields.pointWeights);
  const rowCount = values.length;
  if (
    !source.datasetId ||
    !Number.isSafeInteger(source.revision) ||
    source.revision < 1 ||
    pointWeights.source.datasetId !== source.datasetId ||
    pointWeights.source.revision !== source.revision ||
    (fields.population === 'selected'
      ? !Number.isSafeInteger(fields.selectionRevision) || fields.selectionRevision! < 1
      : fields.population !== 'all' || fields.selectionRevision !== undefined) ||
    rowCount < 3 ||
    rowCount > MAXIMUM_KEPLER_LOCAL_MORAN_PERMUTATION_ROWS ||
    secondValues.length !== rowCount ||
    mask.length !== rowCount ||
    pointWeights.coordinateMask.length !== rowCount ||
    !Number.isSafeInteger(settings.permutationCount) ||
    settings.permutationCount < 1 ||
    settings.permutationCount > MAXIMUM_KEPLER_LOCAL_MORAN_PERMUTATIONS ||
    !Number.isSafeInteger(settings.seed) ||
    settings.seed < 0 ||
    settings.seed > 2 ** 32 - 1 ||
    !(settings.significanceLevel > 0 && settings.significanceLevel < 1)
  )
    throw new Error('Bivariate Local Moran requires current source, rows and permutation bounds');
  for (const view of [values, secondValues])
    validatePackedView(view, ['float32'], 'Bivariate Local Moran values');
  for (const view of [mask, pointWeights.coordinateMask])
    validatePackedView(view, ['uint32'], 'Bivariate Local Moran mask');
  const provided = captureKeplerConstructionFields(fields.outputs ?? {}, [
    'localI',
    'pValues',
    'adjustedPValues',
    'quadrants',
    'significant',
    'status'
  ]);
  const status = captureKeplerConstructionFields(provided.status ?? {}, [
    'inferenceOverflow',
    'weightsOverflow'
  ]);
  const outputViews = {
    localI: provided.localI,
    pValues: provided.pValues,
    adjustedPValues: provided.adjustedPValues,
    quadrants: provided.quadrants,
    significant: provided.significant,
    'status.inferenceOverflow': status.inferenceOverflow,
    'status.weightsOverflow': status.weightsOverflow
  };
  const suppliedViews = Object.values(outputViews).filter(view => view !== undefined);
  for (let first = 0; first < suppliedViews.length; first++)
    for (let second = first + 1; second < suppliedViews.length; second++)
      if (doGraphDataViewsOverlap(suppliedViews[first], suppliedViews[second]))
        throw new Error('Bivariate Local Moran output ports must not overlap');
  for (const view of [
    values,
    secondValues,
    mask,
    pointWeights.coordinateMask,
    ...getKeplerPointWeightsViews(pointWeights.weights, true),
    ...suppliedViews
  ])
    if (view && view.buffer.graph !== graph)
      throw new Error('Bivariate Local Moran views must belong to the consumer graph');
  validateKeplerWeightsOutputs(id, pointWeights.weights, outputViews, {
    mask,
    coordinateMask: pointWeights.coordinateMask
  });
  const localI =
    provided.localI ?? createTransientView(graph, `${id}-local-i`, 'float32', rowCount);
  const pValues =
    provided.pValues ?? createTransientView(graph, `${id}-p-values`, 'float32', rowCount);
  const adjustedPValues =
    provided.adjustedPValues ??
    createTransientView(graph, `${id}-adjusted-p-values`, 'float32', rowCount);
  const quadrants =
    provided.quadrants ?? createTransientView(graph, `${id}-quadrants`, 'uint32', rowCount);
  const significant =
    provided.significant ?? createTransientView(graph, `${id}-significant`, 'uint32', rowCount);
  const inferenceOverflow =
    status.inferenceOverflow ?? createTransientView(graph, `${id}-inference-overflow`, 'uint32', 1);
  const weightsOverflow =
    status.weightsOverflow ?? createTransientView(graph, `${id}-weights-overflow`, 'uint32', 1);
  const ungatedQuadrants = createTransientView(
    graph,
    `${id}-ungated-quadrants`,
    'uint32',
    rowCount
  );
  const effectiveMask = createTransientView(graph, `${id}-effective-mask`, 'uint32', rowCount);
  const parameters = new GPUParameterBuffer(graph.device, {
    id: `${id}-permutation-parameters`,
    format: 'uint32',
    length: GPU_PERMUTATION_PARAMETER_LENGTH,
    values: getGPUPermutationParameterValues(
      {
        seed: settings.seed,
        permutationCount: settings.permutationCount,
        significanceLevel: settings.significanceLevel
      },
      {maximumPermutations: settings.permutationCount}
    )
  });
  try {
    addKeplerLinearKernel(
      graph,
      `${id}-effective-mask`,
      rowCount,
      [
        {name: 'firstValues', view: values},
        {name: 'secondValues', view: secondValues},
        {name: 'populationMask', view: mask},
        {name: 'coordinateMask', view: pointWeights.coordinateMask},
        {name: 'effectiveMask', view: effectiveMask, write: true}
      ],
      `let included = isFiniteValue(firstValues[firstValuesOffset + index]) && isFiniteValue(secondValues[secondValuesOffset + index]) && populationMask[populationMaskOffset + index] != 0u && coordinateMask[coordinateMaskOffset + index] != 0u;
effectiveMask[effectiveMaskOffset + index] = select(0u, 1u, included);`
    );
    const permutationStatus = createPermutationOverflowViews(graph, `${id}-permutation`);
    const contributor = new GPULocalPermutationTest({
      id: `${id}-permutation`,
      values,
      secondValues,
      weights: pointWeights.weights,
      mask: effectiveMask,
      statistic: 'localBivariateMoran',
      alternative: 'two-sided',
      islands: settings.islands,
      multipleTesting: settings.multipleTesting,
      maximumNeighbors: getKeplerPointWeightsMaximumNeighbors(pointWeights.settings),
      extendedNeighborScratch: getKeplerPointWeightsMaximumNeighbors(pointWeights.settings) > 64,
      rowTileSize: KEPLER_ANALYSIS_ROW_TILE_SIZE,
      maximumPermutations: settings.permutationCount,
      parameters: parameters.importToGraph(graph),
      output: {
        exceedances: createTransientView(graph, `${id}-exceedances`, 'uint32', rowCount),
        pseudoPValues: pValues,
        observed: localI,
        adjustedPValues,
        significant,
        quadrants: ungatedQuadrants,
        status: permutationStatus
      }
    });
    graph.add(contributor);
    addInferenceOverflow(
      graph,
      `${id}-publish-inference-overflow`,
      permutationStatus,
      inferenceOverflow,
      contributor
    );
    addKeplerLinearKernel(
      graph,
      `${id}-quadrant-gate`,
      rowCount,
      [
        {name: 'ungated', view: ungatedQuadrants},
        {name: 'significantRows', view: significant},
        {name: 'gated', view: quadrants, write: true}
      ],
      `gated[gatedOffset + index] = select(0u, ungated[ungatedOffset + index], significantRows[significantRowsOffset + index] != 0u);`
    );
    copyPointStatus(
      graph,
      `${id}-copy-weights-overflow`,
      pointWeights.status.overflow,
      weightsOverflow
    );
    const inferencePlan = contributor.getInferenceMetadata({
      seed: settings.seed,
      permutationCount: settings.permutationCount,
      significanceLevel: settings.significanceLevel
    });
    return {
      operation: 'bivariate-local-moran' as const,
      source,
      population: fields.population,
      ...(fields.selectionRevision === undefined
        ? {}
        : {selectionRevision: fields.selectionRevision}),
      settings,
      numericalPolicy: 'float32' as const,
      weightTransform: 'binary' as const,
      inferenceMethod: 'permutation-conditional-two-sided' as const,
      inference: {...inferencePlan, permutationCount: inferencePlan.requestedPermutationCount},
      rowCount,
      effectiveMask,
      outputs: {localI, pValues, adjustedPValues, quadrants, significant},
      status: {inferenceOverflow, weightsOverflow},
      parameterByteLength: parameters.buffer.byteLength,
      pointWeights,
      destroyParameters() {
        parameters.destroy();
      }
    };
  } catch (error) {
    parameters.destroy();
    throw error;
  }
}
