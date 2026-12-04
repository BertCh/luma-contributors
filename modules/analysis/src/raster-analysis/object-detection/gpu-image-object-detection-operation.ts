// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {resolveGPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUImageObjectDetection,
  OBJECT_DETECTION_STATUS_FIELDS,
  resolveObjectDetectionGrid,
  type GPUImageObjectDetectionProps
} from './gpu-image-object-detection';
import {
  IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT,
  IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES,
  IMAGE_OBJECT_DETECTION_ID,
  planImageObjectDetectionWeights,
  resolveImageObjectDetectionModel
} from './object-detection-parameters';

type ImageBandPort = {values: string; validity?: string};

export type ImageObjectDetectionOperationProps = Pick<
  GPUImageObjectDetectionProps,
  'id' | 'device' | 'grid' | 'spatialContext' | 'model' | 'classCount'
> & {
  image: readonly [ImageBandPort, ImageBandPort, ImageBandPort];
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

/** RF-DETR detection as a graph command operation. */
export class GPUImageObjectDetectionOperation extends GPUContributorOperation {
  constructor(props: ImageObjectDetectionOperationProps) {
    const {
      id = IMAGE_OBJECT_DETECTION_ID,
      device,
      grid: suppliedGrid,
      spatialContext: suppliedSpatialContext,
      model = 'nano',
      classCount = IMAGE_OBJECT_DETECTION_DEFAULT_CLASS_COUNT,
      image,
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
      'image',
      'weights',
      'parameters',
      'outputCapacity',
      'output'
    ]);
    validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
    const topology = resolveImageObjectDetectionModel(id, model);
    const spatialContext = resolveGPUSpatialContext(id, suppliedSpatialContext);
    const grid = resolveObjectDetectionGrid(id, suppliedGrid, topology, spatialContext);
    validateCapacity(id, 'outputCapacity', outputCapacity, 1, topology.queryCount);
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must supply three RGB graph ports'
    );
    validateRequirement(id, Boolean(weights), 'weights must supply packed float32 graph ports');
    const {buffers, maximumBufferBytes = IMAGE_OBJECT_DETECTION_DEFAULT_SHARD_BYTES} =
      captureConstructionFields(weights, ['buffers', 'maximumBufferBytes']);
    const {layout} = planImageObjectDetectionWeights(id, topology, classCount, maximumBufferBytes);
    validateRequirement(
      id,
      Array.isArray(buffers),
      'weights.buffers must be an array of graph value names'
    );
    const weightNames = [...buffers];
    validateViewLength(id, 'weights.buffers', weightNames, layout.bufferLengths.length);

    const checkName = (path: string, name: string): string => {
      validateRequirement(
        id,
        typeof name === 'string' && name.length > 0,
        `${path} must be a non-empty graph value name`
      );
      return name;
    };
    const inputs: Record<string, string> = {parameters: checkName('parameters', parameters)};
    const bands = ([0, 1, 2] as const).map(index => {
      const port = image[index];
      validateRequirement(id, Boolean(port), `image[${index}] must supply a graph value name`);
      const {values, validity} = captureConstructionFields(port, ['values', 'validity']);
      const band = `band${index}`;
      inputs[band] = checkName(`image[${index}].values`, values);
      const mask = validity === undefined ? undefined : `mask${index}`;
      if (mask !== undefined && validity !== undefined)
        inputs[mask] = checkName(`image[${index}].validity`, validity);
      return {band, mask};
    });
    const weightPorts = weightNames.map((name, index) => {
      const port = `weights${index}`;
      inputs[port] = checkName(`weights.buffers[${index}]`, name);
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
      boxes: {value: checkName('output.boxes', boxes), format: 'float32x4', length: outputCapacity},
      scores: {
        value: checkName('output.scores', scores),
        format: 'float32',
        length: outputCapacity
      },
      classIds: {
        value: checkName('output.classIds', classIds),
        format: 'uint32',
        length: outputCapacity
      },
      queryIds: {
        value: checkName('output.queryIds', queryIds),
        format: 'uint32',
        length: outputCapacity
      }
    };
    if (pixelBoxes !== undefined) {
      outputs['pixelBoxes'] = {
        value: checkName('output.pixelBoxes', pixelBoxes),
        format: 'float32x4',
        length: outputCapacity
      };
    }
    for (const name of OBJECT_DETECTION_STATUS_FIELDS) {
      outputs[name] = {
        value: checkName(`output.status.${name}`, capturedStatus[name]),
        format: 'uint32',
        length: 1
      };
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const makeBand = (index: 0 | 1 | 2): GPURasterBufferBand<'float32'> => {
          const {band, mask} = bands[index];
          return {
            id: band,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(band, 'float32')},
            validity: mask === undefined ? undefined : getView(mask, 'uint32')
          };
        };
        return new GPUImageObjectDetection({
          id,
          device,
          grid,
          spatialContext,
          model,
          classCount,
          image: [makeBand(0), makeBand(1), makeBand(2)],
          weights: {buffers: weightPorts.map(name => getView(name, 'float32')), maximumBufferBytes},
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
              invalidCount: getView<'uint32'>('invalidCount'),
              complete: getView<'uint32'>('complete')
            }
          }
        });
      }
    });
  }
}
