// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  addPreparedRecipe as addPreparedGraphRecipe,
  registerRecipeContributor,
  type RecipeDataDescriptors,
  type RecipeResourceAdapter
} from '../../analysis-core/graph-support/prepared-recipe';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUSpatialJoinPrepared} from '../spatial-join/gpu-spatial-join-prepared';

export {
  isRecipeDeclaration,
  registerRecipeContributor,
  scheduleRecipeStage,
  writeRecipeParameters
} from '../../analysis-core/graph-support/prepared-recipe';

const preparedJoinAdapter: RecipeResourceAdapter = {
  matches: value => value instanceof GPUSpatialJoinPrepared,
  prepare(value, graph, preparation, capture) {
    const view = value as GPUSpatialJoinPrepared;
    validateRequirement(
      'GPURecipePreparation',
      view.isDeclaredIn(graph),
      'prepared must be declared in the caller graph before adding a recipe'
    );
    const mirror = new GPUSpatialJoinPrepared({
      id: `${view.id}-recipe-preflight`,
      geometry: capture(view.geometry),
      storage: capture(view.storage),
      partitioning: view.partitioning && capture(view.partitioning),
      leafCapacity: view.leafCapacity,
      spatialSort: view.spatialSort,
      edgeSlabs: view.edgeSlabs
    });
    registerRecipeContributor(preparation, mirror);
    preparation.add(mirror);
    return mirror;
  }
};

/** Prepare a spatial recipe, including any prepared join passed by the caller. @internal */
export function addPreparedRecipe<Parameters, Props extends object, Result>(
  graph: GPUCommandGraph<Parameters>,
  props: Props,
  declare: (target: GPUCommandGraph<Parameters>, captured: Props) => Result,
  dataDescriptors: RecipeDataDescriptors = 'effective'
): Result {
  return addPreparedGraphRecipe(graph, props, declare, dataDescriptors, preparedJoinAdapter);
}
