// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUImageMultiviewDepth,
  requireMultiviewDepthComplete,
  resolveMultiviewDepthShape,
  validateMultiviewDepthPosePort,
  type GPUImageMultiviewDepthProps
} from './gpu-image-multiview-depth';
import {resolveMultiviewDepthCameraConditioning} from './multiview-depth-camera-conditioning';
import {
  MULTIVIEW_DEPTH_SMALL,
  MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
  planMultiviewDepthWeights
} from './multiview-depth-parameters';

type BandPort = {values: string; validity?: string};

export type ImageMultiviewDepthOperationProps = Pick<
  GPUImageMultiviewDepthProps,
  'id' | 'device' | 'grid' | 'viewCount' | 'referenceViewStrategy' | 'cameraConditioning'
> & {
  image: readonly [BandPort, BandPort, BandPort];
  weights: {buffers: readonly string[]; maximumShardBytes?: number};
  /** Graph value name of the optional packed float32 camera pose rows. */
  cameraPoseParameters?: string;
  output: {
    depth: string;
    confidence: string;
    validity?: string;
    extrinsics: string;
    intrinsics: string;
    status: {complete: string};
  };
};

/** DA3 Small as a command operation using named, packed values in a published GPUGraph. */
export class GPUImageMultiviewDepthOperation extends GPUContributorOperation {
  constructor(props: ImageMultiviewDepthOperationProps) {
    const {id, device, width, height, viewCount, referenceViewStrategy} =
      resolveMultiviewDepthShape(props);
    const {image, weights, output, cameraConditioning, cameraPoseParameters} =
      captureConstructionFields(props, [
        'image',
        'weights',
        'output',
        'cameraConditioning',
        'cameraPoseParameters'
      ]);
    const camera =
      cameraConditioning === undefined
        ? undefined
        : resolveMultiviewDepthCameraConditioning(id, cameraConditioning, viewCount, width, height);
    validateMultiviewDepthPosePort(id, cameraPoseParameters, camera?.poses.length ?? 0);
    const cameraDefaults = camera?.snapshot;
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must contain three RGB graph ports'
    );
    const weightFields =
      weights && captureConstructionFields(weights, ['buffers', 'maximumShardBytes']);
    validateRequirement(
      id,
      Array.isArray(weightFields?.buffers),
      'weights.buffers must be an array of graph names'
    );
    const maximumShardBytes = weightFields.maximumShardBytes ?? MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES;
    const layout = planMultiviewDepthWeights(
      id,
      MULTIVIEW_DEPTH_SMALL,
      maximumShardBytes,
      camera !== undefined
    );
    const buffers = [...weightFields.buffers];
    validateViewLength(id, 'weights.buffers', buffers, layout.shardLengths.length);

    validateRequirement(
      id,
      Boolean(output),
      'output must supply depth, confidence, extrinsics, intrinsics and status.complete'
    );
    const {depth, confidence, validity, extrinsics, intrinsics, status} = captureConstructionFields(
      output,
      ['depth', 'confidence', 'validity', 'extrinsics', 'intrinsics', 'status']
    );
    const complete = requireMultiviewDepthComplete(id, status, 'resource-names');
    const inputs: Record<string, string> = {};
    if (cameraPoseParameters !== undefined) inputs['cameraPoseParameters'] = cameraPoseParameters;
    const bands = ['red', 'green', 'blue'].map((name, index) => {
      const band = image[index];
      validateRequirement(id, Boolean(band), `image[${index}] must supply a graph name`);
      const source = captureConstructionFields(band, ['values', 'validity']);
      const mask = source.validity === undefined ? undefined : `${name}Mask`;
      inputs[name] = source.values;
      if (source.validity !== undefined) inputs[`${name}Mask`] = source.validity;
      return {name, mask};
    });
    const shardNames = buffers.map((value, index) => {
      const port = `weights${index}`;
      inputs[port] = value;
      return port;
    });
    const pixelCount = width * height * viewCount;
    const outputs: Record<string, GPUContributorOperationOutput> = {
      depth: {value: depth, format: 'float32', length: pixelCount},
      confidence: {value: confidence, format: 'float32', length: pixelCount},
      extrinsics: {value: extrinsics, format: 'float32', length: viewCount * 12},
      intrinsics: {value: intrinsics, format: 'float32', length: viewCount * 9},
      complete: {value: complete, format: 'uint32', length: 1}
    };
    if (validity !== undefined) {
      outputs['validity'] = {value: validity, format: 'uint32', length: pixelCount};
    }

    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const band = (index: number): GPURasterBufferBand<'float32'> => {
          const {name, mask} = bands[index];
          return {
            id: name,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(name, 'float32')},
            validity: mask === undefined ? undefined : getView(mask, 'uint32')
          };
        };
        return new GPUImageMultiviewDepth({
          id,
          device,
          grid: {width, height},
          viewCount,
          referenceViewStrategy,
          cameraConditioning: cameraDefaults,
          cameraPoseParameters:
            cameraPoseParameters === undefined
              ? undefined
              : getView('cameraPoseParameters', 'float32'),
          image: [band(0), band(1), band(2)],
          weights: {buffers: shardNames.map(port => getView(port, 'float32')), maximumShardBytes},
          output: {
            depth: getView<'float32'>('depth'),
            confidence: getView<'float32'>('confidence'),
            extrinsics: getView<'float32'>('extrinsics'),
            intrinsics: getView<'float32'>('intrinsics'),
            validity: validity === undefined ? undefined : getView<'uint32'>('validity'),
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}
