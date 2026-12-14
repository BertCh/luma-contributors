// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../../raster-analysis/raster-band-utils';
import {
  GPUTerrainViewshed,
  GPU_TERRAIN_VISIBILITY,
  type GPUTerrainViewshedProps
} from '../terrain-analysis/gpu-terrain-viewshed';
import {
  COVERAGE_WORD_BIT_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT
} from './coverage-placement-parameters';

/** The recipe runs one complete viewshed per candidate. Supply masks directly for larger pools. */
export const GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT = 32;

/** Upper bound on sight-line samples in one candidate's march dispatch. */
export const GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE = 2 ** 27;

/** Classic viewshed: up to four canonicalization nodes, one march node and one packing node. */
const MAXIMUM_NODES_PER_CANDIDATE = 6;

export type GPUViewshedCoverageMasksRecipeProps = Pick<
  GPUTerrainViewshedProps,
  | 'id'
  | 'grid'
  | 'elevation'
  | 'cellSizeMode'
  | 'heightReference'
  | 'observerVerticalDatum'
  | 'elevationVerticalDatum'
  | 'toleranceParameters'
> & {
  /** In candidate index order. Each view uses `getGPUTerrainViewshedParameterValues`. */
  candidateParameters: readonly GraphDataView<'float32'>[];
  /** Caller-owned packed mask matrix with one word row per candidate and 32 target cells. */
  output: {visibilityMasks: GraphDataView<'uint32'>};
};

export type GPUViewshedCoverageMasksRecipeResult = GPURecipeResult<
  {
    visibilityMasks: GraphDataView<'uint32'>;
  },
  Record<string, never>
>;

/**
 * Declares one existing march viewshed per candidate and packs only the `visible` codes.
 * Hidden, out-of-range, no-data and marginal codes are zero. Cell order follows the source
 * affine. The recipe exposes no separate status words: every output word is fully overwritten.
 * Add placement after this recipe on the same graph to consume the masks without readback.
 */
export function addViewshedCoverageMasksRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUViewshedCoverageMasksRecipeProps
): GPUViewshedCoverageMasksRecipeResult {
  return addPreparedRecipe(graph, props, declareViewshedCoverageMasksRecipe);
}

function declareViewshedCoverageMasksRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUViewshedCoverageMasksRecipeProps
): GPUViewshedCoverageMasksRecipeResult {
  const captured = captureConstructionFields(props, [
    'id',
    'grid',
    'elevation',
    'cellSizeMode',
    'heightReference',
    'observerVerticalDatum',
    'elevationVerticalDatum',
    'toleranceParameters',
    'candidateParameters',
    'output'
  ]);
  const id = captured.id ?? 'GPUViewshedCoverageMasksRecipe';
  validateRequirement(
    id,
    Array.isArray(captured.candidateParameters),
    'candidateParameters must be an array of observer parameter views'
  );
  validateRequirement(
    id,
    Boolean(captured.output) && typeof captured.output === 'object',
    'output must be an object with a visibilityMasks destination'
  );
  const candidateCount = captured.candidateParameters.length;
  validateCapacity(
    id,
    'candidateParameters.length',
    candidateCount,
    1,
    GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT
  );
  const grid = snapshotRasterGrid(captured.grid);
  const elevation = Object.freeze(snapshotRasterBand(captured.elevation));
  const {
    cellSizeMode,
    heightReference,
    observerVerticalDatum,
    elevationVerticalDatum,
    toleranceParameters
  } = captured;
  const candidateParameters = [...captured.candidateParameters];
  const outputs = captureConstructionFields(captured.output, ['visibilityMasks']);
  const targetCount = validateRasterGrid(id, grid);
  validateMaximumCount(
    id,
    'grid cell count',
    targetCount,
    GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT
  );
  validateMaximumCount(
    id,
    'grid worst-case samples per candidate',
    targetCount * Math.max(grid.width, grid.height),
    GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE
  );
  validateCommandNodeBudget(id, candidateCount * MAXIMUM_NODES_PER_CANDIDATE);
  const wordCount = Math.ceil(targetCount / COVERAGE_WORD_BIT_COUNT);
  const {visibilityMasks} = outputs;
  validateSinglePackedView(visibilityMasks, ['uint32'], `${id} output.visibilityMasks`);
  validateViewLength(id, 'output.visibilityMasks', visibilityMasks, candidateCount * wordCount);
  const inputs = [...getRasterBandViews(elevation), ...candidateParameters, toleranceParameters];
  validateGraphOutputsDisjointFromInputs(id, {'output.visibilityMasks': visibilityMasks}, inputs);
  validateRasterBandBelongsToGraph(id, graph, elevation, []);
  validateGraphViewsBelongToGraph(id, graph, [...inputs, visibilityMasks]);
  validateGraphChunkBindingRanges(graph, id, {'output.visibilityMasks': visibilityMasks});
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'visibility scratch',
    4 * targetCount,
    'use a smaller grid'
  );

  const visibility = createTransientView(graph, `${id}-visibility`, 'uint32', targetCount);
  const builder = new RecipeBuilder(graph);
  const stages: GPUViewshedCoverageMasksRecipeResult['status']['stages'][number][] = [];
  for (const [candidateIndex, parameters] of candidateParameters.entries()) {
    const packingStage = `pack-candidate-${candidateIndex}`;
    builder.add(
      new GPUTerrainViewshed({
        id: `${id}-candidate-${candidateIndex}`,
        grid,
        elevation,
        parameters,
        cellSizeMode,
        heightReference,
        observerVerticalDatum,
        elevationVerticalDatum,
        toleranceParameters,
        output: {visibility}
      })
    );
    builder.addGlue(
      packingStage,
      createWGSLKernelNode(graph, {
        id: `${id}-pack-${candidateIndex}`,
        operation: 'GPUViewshedCoveragePlacement',
        variant: 'pack-viewshed-mask',
        invocationCount: wordCount,
        bindings: [
          {name: 'codes', view: visibility, type: 'u32', access: 'read'},
          {name: 'masks', view: visibilityMasks, type: 'u32', access: 'read_write'}
        ],
        declarations: /* wgsl */ `
override CANDIDATE_INDEX: u32;
const TARGET_COUNT = ${targetCount}u;
const VISIBLE_CODE = ${GPU_TERRAIN_VISIBILITY.visible}u;
`,
        constants: {CANDIDATE_INDEX: candidateIndex},
        body: /* wgsl */ `
  var packed = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let targetIndex = index * 32u + bit;
    if (targetIndex < TARGET_COUNT && codes[codesOffset + targetIndex] == VISIBLE_CODE) {
      packed |= 1u << bit;
    }
  }
  masks[masksOffset + CANDIDATE_INDEX * INVOCATION_COUNT + index] = packed;`
      })
    );
    stages.push(
      {stage: `viewshed-candidate-${candidateIndex}`, status: {}},
      {stage: packingStage, status: {}}
    );
  }
  return {contributors: builder.contributors, outputs, intermediates: {}, status: {stages}};
}
