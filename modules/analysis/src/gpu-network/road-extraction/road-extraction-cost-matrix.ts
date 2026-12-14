// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNetworkCostMatrix,
  type GPUNetworkCostMatrixOutput,
  type GPUNetworkCostMatrixProps
} from '../network-accessibility/gpu-network-cost-matrix';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {RecipeBuilder} from '../../analysis-core/graph-support/recipe-builder';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import type {GPURoadExtractionRoutingPort} from '../../raster-analysis/road-extraction/road-extraction-recipe';

export type GPURoadExtractionCostMatrixProps = Omit<
  GPUNetworkCostMatrixProps,
  'topology' | 'nodedTopology' | 'output'
> & {
  output: GPUNetworkCostMatrixOutput & {
    status: {sourceComplete: GraphDataView<'uint32'>};
  };
};

/**
 * Routes over the live road nodes and incorporates the extraction certificate into the cost
 * matrix's sourceComplete word. The plain cost-matrix contributor checks noding losses only.
 */
export function addRoadExtractionCostMatrix<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  routing: GPURoadExtractionRoutingPort,
  props: GPURoadExtractionCostMatrixProps
): void {
  addPreparedRecipe(graph, {routing, props}, (target, captured) => {
    const options = captureConstructionFields(captured.props, [
      'id',
      'direction',
      'startNodes',
      'startCosts',
      'startRows',
      'startsPerRow',
      'costLimit',
      'targetNodes',
      'laneCount',
      'maximumIterations',
      'localIterations',
      'output'
    ]);
    const id = options.id ?? 'road-extraction-cost-matrix';
    const output = captureConstructionFields(options.output, ['costs', 'status']);
    const complete = captured.routing.status?.complete;
    validateRequirement(id, complete !== undefined, 'routing.status.complete is required');
    validateSinglePackedView(
      complete,
      ['uint32'],
      {id, contributor: 'addRoadExtractionCostMatrix'},
      'routing.status.complete'
    );
    validateViewLength(id, 'routing.status.complete', complete, 1);
    validateGraphViewsBelongToGraph(id, target, [complete]);
    validateRasterStorageBindings(target, id, [complete]);
    const matrix = new GPUNetworkCostMatrix({
      ...options,
      output,
      id,
      nodedTopology: captured.routing
    });
    validateCommandNodeBudget(id, matrix.estimatedCommandNodeCount + 1);
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.costs': output.costs,
        'output.status.sourceComplete': output.status.sourceComplete,
        'output.status.converged': output.status.converged,
        'output.status.iterationLimitReached': output.status.iterationLimitReached
      },
      {'routing.status.complete': complete}
    );
    const builder = new RecipeBuilder(target);
    builder.add(matrix);
    builder.addGlue(
      'source-certificate',
      createWGSLKernelNode(target, {
        id: `${id}-road-source-complete`,
        operation: 'addRoadExtractionCostMatrix',
        invocationCount: 1,
        bindings: [
          {name: 'roadComplete', view: complete, type: 'u32', access: 'read'},
          {
            name: 'sourceComplete',
            view: output.status.sourceComplete,
            type: 'u32',
            access: 'read_write'
          }
        ],
        body: `sourceComplete[sourceCompleteOffset] =
    u32(sourceComplete[sourceCompleteOffset] == 1u && roadComplete[roadCompleteOffset] == 1u);`
      })
    );
  });
}
