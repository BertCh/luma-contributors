// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkGroupKernelSupport} from '../../analysis-core/kernels/graph-chunk-groups';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUForestInferenceParameterLength,
  GPU_FOREST_INFERENCE_MAXIMUM_WORK,
  GPU_FOREST_INFERENCE_NODE_STRIDE,
  GPU_FOREST_INFERENCE_TREE_STRIDE,
  validateForestInferenceModelShape
} from '../forest-inference/forest-inference-parameters';
import {
  GPUForestInference,
  type GPUForestInferenceProps
} from '../forest-inference/gpu-forest-inference';
import {
  type GPUPermutationImportancePredictor,
  validatePermutationImportanceView
} from './permutation-importance-predictor';

export type GPUForestPermutationImportancePredictorProps = Pick<
  GPUForestInferenceProps,
  'model' | 'nodes' | 'trees' | 'leafValues' | 'parameters'
>;

/** Adapts a packed, imported forest using its existing feature-major inference route. */
export function createForestPermutationImportancePredictor(
  props: GPUForestPermutationImportancePredictorProps
): GPUPermutationImportancePredictor {
  const model = captureConstructionFields(props.model, [
    'featureCount',
    'treeCount',
    'nodeCount',
    'outputCount',
    'maximumDepth',
    'task',
    'transform'
  ]);
  const inputViews = captureConstructionFields(props, [
    'nodes',
    'trees',
    'leafValues',
    'parameters'
  ]);
  const predictor: GPUPermutationImportancePredictor = {
    inputViews,
    estimatedCommandNodeCount: 2,
    validateShape({id, rowCount, featureCount}) {
      validateForestInferenceModelShape(`${id} predictor.model`, model);
      validateRequirement(
        id,
        featureCount === model.featureCount,
        `featureCount must equal predictor.model.featureCount (${model.featureCount})`
      );
      validateMaximumCount(
        id,
        'predictor rowCount * treeCount * (maximumDepth + outputCount + 1) work',
        rowCount * model.treeCount * (model.maximumDepth + model.outputCount + 1),
        GPU_FOREST_INFERENCE_MAXIMUM_WORK
      );
      validatePermutationImportanceView(
        id,
        'predictor.nodes',
        inputViews.nodes,
        'uint32',
        model.nodeCount * GPU_FOREST_INFERENCE_NODE_STRIDE
      );
      validatePermutationImportanceView(
        id,
        'predictor.trees',
        inputViews.trees,
        'uint32',
        model.treeCount * GPU_FOREST_INFERENCE_TREE_STRIDE
      );
      validatePermutationImportanceView(
        id,
        'predictor.leafValues',
        inputViews.leafValues,
        'float32',
        model.nodeCount * model.outputCount
      );
      validatePermutationImportanceView(
        id,
        'predictor.parameters',
        inputViews.parameters,
        'float32',
        getGPUForestInferenceParameterLength(model.outputCount)
      );
    },
    validateDevice(graph, {id, rowCount}) {
      // Packed forest inference uses six storage bindings and a chunk-group uniform.
      validateGraphChunkGroupKernelSupport(graph, id, 6, 256);
      const byteLength = rowCount * (model.outputCount + 2) * Float32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'predictor forest scratch',
        byteLength,
        'reduce rowCount'
      );
      validateMaximumCount(
        id,
        'predictor forest scratch bytes',
        byteLength,
        graph.device.limits.maxBufferSize
      );
    },
    getCommandNodes(graph, {id, features, predictions, rowCount}) {
      const validity = createTransientView(graph, `${id}-validity`, 'uint32', rowCount);
      return new GPUForestInference({
        id,
        ...inputViews,
        model,
        rowCount,
        features,
        featureLayout: 'feature-major',
        output: {predictions, validity}
      }).getCommandNodes(graph);
    }
  };
  return Object.freeze(predictor);
}
