// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveGPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  OBJECT_DETECTION_STATUS_FIELDS,
  resolveObjectDetectionGrid
} from '../gpu-image-object-detection';
import {
  DFINE_HEAD_DEFAULT_CLASS_COUNT,
  DFINE_HEAD_ID,
  DFINE_HEAD_LAYER_COUNT,
  DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES,
  planDFineHeadWeights,
  resolveDFineHeadTopology
} from './dfine-head-parameters';
import {
  GPUDFineObjectDetectionHead,
  type GPUDFineObjectDetectionHeadProps
} from './gpu-d-fine-object-detection-head';

export type DFineObjectDetectionHeadOperationProps = Pick<
  GPUDFineObjectDetectionHeadProps,
  'id' | 'device' | 'grid' | 'spatialContext' | 'model' | 'classCount'
> & {
  decoderQueries: readonly string[];
  referenceBoxes: string;
  weights: {buffers: readonly string[]; maximumBufferBytes?: number};
  parameters: string;
  outputCapacity: number;
  output: {
    boxes: string;
    /** Optional graph destination for the row-aligned tile-pixel boxes. */
    pixelBoxes?: string;
    scores: string;
    classIds: string;
    queryIds: string;
    status: Record<(typeof OBJECT_DETECTION_STATUS_FIELDS)[number], string>;
  };
};

/** D-FINE head and detection publication as a graph command operation. */
export class GPUDFineObjectDetectionHeadOperation extends GPUContributorOperation {
  constructor(props: DFineObjectDetectionHeadOperationProps) {
    const {
      id = DFINE_HEAD_ID,
      device,
      grid: suppliedGrid,
      spatialContext: suppliedSpatialContext,
      model,
      classCount = DFINE_HEAD_DEFAULT_CLASS_COUNT,
      decoderQueries,
      referenceBoxes,
      weights,
      parameters,
      outputCapacity,
      output
    } = captureConstructionFields(props, [
      'id',
      'device',
      'grid',
      'spatialContext',
      'model',
      'classCount',
      'decoderQueries',
      'referenceBoxes',
      'weights',
      'parameters',
      'outputCapacity',
      'output'
    ]);
    validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
    const topology = resolveDFineHeadTopology(id, model);
    const spatialContext = resolveGPUSpatialContext(id, suppliedSpatialContext);
    const grid = resolveObjectDetectionGrid(id, suppliedGrid, topology, spatialContext);
    validateCapacity(id, 'outputCapacity', outputCapacity, 1, topology.queryCount);

    validateRequirement(
      id,
      Array.isArray(decoderQueries),
      'decoderQueries must be an array of graph value names'
    );
    const queryNames = [...decoderQueries];
    validateViewLength(id, 'decoderQueries', queryNames, DFINE_HEAD_LAYER_COUNT);
    validateRequirement(id, Boolean(weights), 'weights must supply packed float32 graph ports');
    const {buffers, maximumBufferBytes = DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES} =
      captureConstructionFields(weights, ['buffers', 'maximumBufferBytes']);
    const layout = planDFineHeadWeights(id, topology, classCount, maximumBufferBytes);
    validateRequirement(
      id,
      Array.isArray(buffers),
      'weights.buffers must be an array of graph value names'
    );
    const weightNames = [...buffers];
    validateViewLength(id, 'weights.buffers', weightNames, layout.bufferLengths.length);
    const inputs: Record<string, string> = {referenceBoxes, parameters};
    const queryPorts = queryNames.map((name, index) => {
      const port = `decoderQueries[${index}]`;
      inputs[port] = name;
      return port;
    });
    const weightPorts = weightNames.map((name, index) => {
      const port = `weights.buffers[${index}]`;
      inputs[port] = name;
      return port;
    });

    validateRequirement(
      id,
      Boolean(output),
      'output must supply graph names for detection columns and status'
    );
    const {boxes, pixelBoxes, scores, classIds, queryIds, status} = captureConstructionFields(
      output,
      ['boxes', 'pixelBoxes', 'scores', 'classIds', 'queryIds', 'status']
    );
    validateRequirement(
      id,
      Boolean(status),
      'output.status must supply graph names for scalar status'
    );
    const capturedStatus = captureWritableStatusFields(
      id,
      status,
      OBJECT_DETECTION_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const outputs: Record<string, GPUContributorOperationOutput> = {
      boxes: {value: boxes, format: 'float32x4', length: outputCapacity},
      scores: {value: scores, format: 'float32', length: outputCapacity},
      classIds: {value: classIds, format: 'uint32', length: outputCapacity},
      queryIds: {value: queryIds, format: 'uint32', length: outputCapacity}
    };
    if (pixelBoxes !== undefined) {
      outputs['pixelBoxes'] = {value: pixelBoxes, format: 'float32x4', length: outputCapacity};
    }
    for (const name of OBJECT_DETECTION_STATUS_FIELDS) {
      outputs[name] = {value: capturedStatus[name], format: 'uint32', length: 1};
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUDFineObjectDetectionHead({
          id,
          device,
          grid,
          spatialContext,
          model,
          classCount,
          decoderQueries: queryPorts.map(port => getView(port, 'float32')),
          referenceBoxes: getView('referenceBoxes', 'float32'),
          weights: {
            buffers: weightPorts.map(port => getView(port, 'float32')),
            maximumBufferBytes
          },
          parameters: getView('parameters', 'float32'),
          output: {
            boxes: getView<'float32x4'>('boxes'),
            pixelBoxes: pixelBoxes === undefined ? undefined : getView<'float32x4'>('pixelBoxes'),
            scores: getView<'float32'>('scores'),
            classIds: getView<'uint32'>('classIds'),
            queryIds: getView<'uint32'>('queryIds'),
            status: {
              count: getView<'uint32'>('count'),
              requiredCount: getView<'uint32'>('requiredCount'),
              overflow: getView<'uint32'>('overflow'),
              complete: getView<'uint32'>('complete'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        })
    });
  }
}
