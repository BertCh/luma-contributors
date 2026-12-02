// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUImageDenseFeatures,
  preflightImageDenseFeaturesOutputs,
  requireImageDenseFeaturesComplete,
  resolveImageDenseFeaturesShape,
  snapshotImageDenseFeaturesLayout,
  type GPUImageDenseFeaturesProps
} from './gpu-image-dense-features';
import type {ImageDenseFeaturesWeightLayout} from './image-dense-features-parameters';

type BandPort = {values: string; validity?: string};

export type ImageDenseFeaturesOperationProps = Pick<
  GPUImageDenseFeaturesProps,
  'id' | 'device' | 'grid' | 'maximumInputSize' | 'model'
> & {
  image: readonly [BandPort, BandPort, BandPort];
  weights: {buffers: readonly string[]; layout: ImageDenseFeaturesWeightLayout};
  output: {
    patchEmbeddings: string;
    patchValidity?: string;
    pixelEmbeddings?: string;
    pixelValidity?: string;
    status: {complete: string};
  };
};

/** Dense ViT image features as a command operation in a published GPUGraph. */
export class GPUImageDenseFeaturesOperation extends GPUContributorOperation {
  constructor(props: ImageDenseFeaturesOperationProps) {
    const shape = resolveImageDenseFeaturesShape(props);
    const {id, device, width, height, model, maximumInputSize} = shape;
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
    validateRequirement(
      id,
      Boolean(output),
      'output must supply patchEmbeddings and status.complete'
    );
    const {patchEmbeddings, patchValidity, pixelEmbeddings, pixelValidity, status} =
      captureConstructionFields(output, [
        'patchEmbeddings',
        'patchValidity',
        'pixelEmbeddings',
        'pixelValidity',
        'status'
      ]);
    const complete = requireImageDenseFeaturesComplete(id, status, 'resource-names');
    const lengths = preflightImageDenseFeaturesOutputs(shape, {
      patchValidity: patchValidity !== undefined,
      pixelEmbeddings: pixelEmbeddings !== undefined,
      pixelValidity: pixelValidity !== undefined
    });
    const weightFields = weights && captureConstructionFields(weights, ['buffers', 'layout']);
    validateRequirement(
      id,
      Array.isArray(weightFields?.buffers),
      'weights.buffers must be an array of graph names'
    );
    const layout = snapshotImageDenseFeaturesLayout(id, device, model, weightFields.layout);
    validateViewLength(id, 'weights.buffers', weightFields.buffers, layout.bufferLengths.length);

    const inputs: Record<string, string> = {};
    const bandPorts = ([0, 1, 2] as const).map(index => {
      const port = image[index];
      validateRequirement(id, Boolean(port), `image[${index}] must supply a graph name`);
      const {values, validity} = captureConstructionFields(port, ['values', 'validity']);
      validateRequirement(
        id,
        typeof values === 'string' && values.length > 0,
        `image[${index}].values must be a non-empty graph value name`
      );
      validateRequirement(
        id,
        validity === undefined || (typeof validity === 'string' && validity.length > 0),
        `image[${index}].validity must be a non-empty graph value name`
      );
      const band = `band${index}`;
      const mask = validity === undefined ? undefined : `mask${index}`;
      inputs[band] = values;
      if (mask !== undefined && validity !== undefined) inputs[mask] = validity;
      return {band, mask};
    });
    const weightPorts = layout.bufferLengths.map((_, index) => {
      const value = weightFields.buffers[index];
      validateRequirement(
        id,
        typeof value === 'string' && value.length > 0,
        `weights.buffers[${index}] must be a non-empty graph value name`
      );
      const name = `weights${index}`;
      inputs[name] = value;
      return name;
    });
    const outputs: Record<string, GPUContributorOperationOutput> = {
      patchEmbeddings: {
        value: patchEmbeddings,
        format: 'float32',
        length: lengths.patchEmbeddings
      },
      complete: {value: complete, format: 'uint32', length: lengths.complete}
    };
    if (patchValidity !== undefined && lengths.patchValidity !== undefined)
      outputs['patchValidity'] = {
        value: patchValidity,
        format: 'uint32',
        length: lengths.patchValidity
      };
    if (pixelEmbeddings !== undefined && lengths.pixelEmbeddings !== undefined)
      outputs['pixelEmbeddings'] = {
        value: pixelEmbeddings,
        format: 'float32',
        length: lengths.pixelEmbeddings
      };
    if (pixelValidity !== undefined && lengths.pixelValidity !== undefined)
      outputs['pixelValidity'] = {
        value: pixelValidity,
        format: 'uint32',
        length: lengths.pixelValidity
      };
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const makeBand = (index: number): GPURasterBufferBand<'float32'> => {
          const {band, mask} = bandPorts[index];
          return {
            id: band,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(band, 'float32')},
            validity: mask === undefined ? undefined : getView(mask, 'uint32')
          };
        };
        const sharedModel = {
          patchSize: model.patchSize,
          embeddingWidth: model.embeddingWidth,
          headCount: model.headCount,
          blockCount: model.blockCount,
          registerCount: model.registerCount
        };
        return new GPUImageDenseFeatures({
          id,
          device,
          grid: {width, height},
          maximumInputSize,
          model:
            model.variant === 'dinov2'
              ? {
                  ...sharedModel,
                  variant: 'dinov2',
                  positionGridSize: model.positionGridSize,
                  positionInterpolation: model.positionInterpolation
                }
              : {...sharedModel, variant: 'dinov3'},
          image: [makeBand(0), makeBand(1), makeBand(2)],
          weights: {layout, buffers: weightPorts.map(name => getView(name, 'float32'))},
          output: {
            patchEmbeddings: getView<'float32'>('patchEmbeddings'),
            patchValidity:
              patchValidity === undefined ? undefined : getView<'uint32'>('patchValidity'),
            pixelEmbeddings:
              pixelEmbeddings === undefined ? undefined : getView<'float32'>('pixelEmbeddings'),
            pixelValidity:
              pixelValidity === undefined ? undefined : getView<'uint32'>('pixelValidity'),
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}
