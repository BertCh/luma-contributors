// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import type {GPUContributorOperationOutput} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterMonocularDepth,
  requireMonocularDepthStatus,
  resolveMonocularDepthShape,
  type GPURasterMonocularDepthProps
} from './gpu-raster-monocular-depth';
import {
  MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES,
  planMonocularDepthWeights
} from './monocular-depth-parameters';

type BandPort = {values: string; validity?: string};

export type RasterMonocularDepthOperationProps = Pick<
  GPURasterMonocularDepthProps,
  'id' | 'device' | 'grid' | 'maximumInputSize' | 'model'
> & {
  image: readonly [BandPort, BandPort, BandPort];
  weights: {buffers: readonly string[]; maximumBufferBytes?: number};
  output: {depth: string; validity?: string; status: {complete: string}};
};

/** Depth Anything V2 as a command operation in a published GPUGraph. */
export class GPURasterMonocularDepthOperation extends GPUContributorOperation {
  constructor(props: RasterMonocularDepthOperationProps) {
    const shape = resolveMonocularDepthShape(props);
    const {id, width, height, model} = shape;
    const {image, weights, output} = captureConstructionFields(props, [
      'image',
      'weights',
      'output'
    ]);
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must have three RGB graph ports'
    );
    const weightFields =
      weights && captureConstructionFields(weights, ['buffers', 'maximumBufferBytes']);
    validateRequirement(
      id,
      Array.isArray(weightFields?.buffers),
      'weights.buffers must be an array of graph names'
    );
    validateRequirement(id, Boolean(output), 'output must supply depth and status.complete');
    const {depth, validity, status} = captureConstructionFields(output, [
      'depth',
      'validity',
      'status'
    ]);
    const complete = requireMonocularDepthStatus(id, status);
    const maximumBufferBytes =
      weightFields.maximumBufferBytes ?? MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES;
    const layout = planMonocularDepthWeights(id, model, maximumBufferBytes);
    const buffers = [...weightFields.buffers];
    validateViewLength(id, 'weights.buffers', buffers, layout.bufferLengths.length);
    const inputs: Record<string, string> = {};
    const bands = [...image].map((port, index) => {
      validateRequirement(id, Boolean(port), `image[${index}] must supply a graph name`);
      const source = captureConstructionFields(port, ['values', 'validity']);
      const values = `band${index}`;
      const mask = source.validity === undefined ? undefined : `mask${index}`;
      inputs[values] = source.values;
      if (mask !== undefined) inputs[mask] = source.validity as string;
      return {values, mask};
    });
    const shardNames = buffers.map((value, index) => {
      const name = `weights${index}`;
      inputs[name] = value;
      return name;
    });
    const outputs: Record<string, GPUContributorOperationOutput> = {
      depth: {value: depth, format: 'float32', length: width * height},
      complete: {value: complete, format: 'uint32', length: 1}
    };
    if (validity !== undefined)
      outputs['validity'] = {value: validity, format: 'uint32', length: width * height};
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const band = (index: number): GPURasterBufferBand<'float32'> => {
          const {values, mask} = bands[index];
          return {
            id: values,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(values, 'float32')},
            validity: mask === undefined ? undefined : getView(mask, 'uint32')
          };
        };
        return new GPURasterMonocularDepth({
          id,
          device: shape.device,
          grid: {width, height},
          maximumInputSize: shape.maximumInputSize,
          model,
          image: [band(0), band(1), band(2)],
          weights: {buffers: shardNames.map(name => getView(name, 'float32')), maximumBufferBytes},
          output: {
            depth: getView<'float32'>('depth'),
            validity: validity === undefined ? undefined : getView<'uint32'>('validity'),
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}
