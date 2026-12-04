// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUImageFeatureMatchParameterValues,
  MAXIMUM_XFEAT_AFFINE_HYPOTHESES,
  MAXIMUM_XFEAT_IMAGE_AXIS,
  MAXIMUM_XFEAT_KEYPOINT_COUNT,
  XFEAT_DESCRIPTOR_DIMENSIONS,
  XFEAT_IMAGE_ALIGNMENT,
  type GPUImageFeatureMatchParameters,
  type XFeatChannels,
  type XFeatWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {
  captureXFeatMatchOptions,
  captureXFeatWeightLayout
} from '../../../../modules/analysis/src/raster-analysis/image-feature-match/gpu-image-feature-match';

export const IMAGE_REGISTRATION_ID = 'image-registration-demo';
const DEFAULT_KEYPOINT_COUNT = 128;

export type PixelPoint = readonly [column: number, row: number];
export type RegistrationImage = {
  width: number;
  height: number;
  /** Row-major grayscale pixel values in [0, 1]. */
  values: Float32Array;
};
export type RegistrationFeatures = {
  /** Packed pairs in zero-based pixel-center coordinates, column first. */
  coordinates: Float32Array;
  /** Each packed descriptor needs 64 finite components, with at least one magnitude ≥ 2^-126. */
  descriptors: Float32Array;
  /** Zero excludes the feature. */
  validity: Uint32Array;
};
/** First-image pixel and its independently known second-image location. */
export type RegistrationControlPoint = {first: PixelPoint; second: PixelPoint};
export type ImageRegistrationProps = {
  first: RegistrationImage;
  second: RegistrationImage;
  input:
    | {kind: 'features'; first: RegistrationFeatures; second: RegistrationFeatures}
    | {
        kind: 'weights';
        shards: readonly Float32Array[];
        layout: XFeatWeightLayout;
        channels?: XFeatChannels;
        keypointCount?: number;
      };
  parameters?: GPUImageFeatureMatchParameters;
  maximumIterations?: number;
};

export function prepareRegistrationInputs(props: ImageRegistrationProps) {
  validateRecord(props, 'props', 'an image registration record');
  const {first, second, input, maximumIterations = 64, parameters: options} = props;
  if (options !== undefined) validateRecord(options, 'parameters', 'a parameter record');
  const parameters = getGPUImageFeatureMatchParameterValues(options, IMAGE_REGISTRATION_ID);
  validateCapacity(
    IMAGE_REGISTRATION_ID,
    'maximumIterations',
    maximumIterations,
    1,
    MAXIMUM_XFEAT_AFFINE_HYPOTHESES
  );
  const prepared = {
    first: captureImage('first', first),
    second: captureImage('second', second),
    parameters,
    maximumIterations
  };
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    input !== null && typeof input === 'object' && !Array.isArray(input),
    'input.kind must be features or weights'
  );
  const {kind} = input;
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    kind === 'features' || kind === 'weights',
    'input.kind must be features or weights'
  );
  if (kind === 'features') {
    const firstFeatures = captureFeatures('input.first', input.first);
    const secondFeatures = captureFeatures('input.second', input.second);
    return {
      ...prepared,
      input: {kind, first: firstFeatures, second: secondFeatures},
      matchCapacity: firstFeatures.validity.length
    };
  }

  const {layout, channels, shards, keypointCount = DEFAULT_KEYPOINT_COUNT} = input;
  validateCapacity(
    IMAGE_REGISTRATION_ID,
    'input.keypointCount',
    keypointCount,
    1,
    MAXIMUM_XFEAT_KEYPOINT_COUNT
  );
  validateRecord(layout, 'input.layout', 'a weight layout record');
  if (channels !== undefined) validateRecord(channels, 'input.channels', 'a channel record');
  const {shardLengths, layers} = layout;
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    Array.isArray(shardLengths),
    'input.layout.shardLengths must be an array'
  );
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    Array.isArray(shards),
    'input.shards must be an array'
  );
  validateRecord(layers, 'input.layout.layers', 'a weight layer record');

  const capturedShards = Array.from(shards);
  const capturedLengths = Array.from(shardLengths);
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    capturedShards.length === capturedLengths.length,
    'input.shards length must equal input.layout.shardLengths length'
  );
  for (const [index, shard] of capturedShards.entries()) {
    const length = capturedLengths[index];
    validateRequirement(
      IMAGE_REGISTRATION_ID,
      shard instanceof Float32Array && shard.length === length && length > 0,
      `input.shards[${index}] must be a nonempty Float32Array with ${length} components`
    );
  }
  const capturedLayers = Object.entries(layers);
  for (const [name, layer] of capturedLayers) {
    validateRecord(layer, `input.layout.layers[${name}]`, 'a weight layer record');
  }
  const matchOptions = captureXFeatMatchOptions({id: IMAGE_REGISTRATION_ID, channels});
  const capturedLayout = captureXFeatWeightLayout(
    IMAGE_REGISTRATION_ID,
    capturedShards,
    {shardLengths: capturedLengths, layers: Object.fromEntries(capturedLayers)},
    Object.values(matchOptions.architecture).flat()
  );
  return {
    ...prepared,
    input: {kind, shards: capturedShards, layout: capturedLayout, channels: matchOptions.channels},
    matchCapacity: keypointCount
  };
}

function validateRecord(value: unknown, name: string, expected: string): asserts value is object {
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    typeof value === 'object' && value !== null && !Array.isArray(value),
    `${name} must be ${expected}`
  );
}

function captureImage(name: string, image: RegistrationImage): RegistrationImage {
  validateRecord(image, name, 'an image record');
  const {width, height, values} = image;
  validateCapacity(
    IMAGE_REGISTRATION_ID,
    `${name}.width`,
    width,
    XFEAT_IMAGE_ALIGNMENT,
    MAXIMUM_XFEAT_IMAGE_AXIS
  );
  validateCapacity(
    IMAGE_REGISTRATION_ID,
    `${name}.height`,
    height,
    XFEAT_IMAGE_ALIGNMENT,
    MAXIMUM_XFEAT_IMAGE_AXIS
  );
  const length = width * height;
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    values instanceof Float32Array && values.length === length,
    `${name}.values must be a Float32Array with ${length} pixels`
  );
  return {width, height, values};
}

function captureFeatures(name: string, features: RegistrationFeatures): RegistrationFeatures {
  validateRecord(features, name, 'a feature record');
  const {validity, coordinates, descriptors} = features;
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    validity instanceof Uint32Array,
    `${name}.validity must be a Uint32Array`
  );
  const count = validity.length;
  validateCapacity(
    IMAGE_REGISTRATION_ID,
    `${name}.validity length`,
    count,
    1,
    MAXIMUM_XFEAT_KEYPOINT_COUNT
  );
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    coordinates instanceof Float32Array && coordinates.length === count * 2,
    `${name}.coordinates must be a Float32Array with ${count * 2} components`
  );
  const length = count * XFEAT_DESCRIPTOR_DIMENSIONS;
  validateRequirement(
    IMAGE_REGISTRATION_ID,
    descriptors instanceof Float32Array && descriptors.length === length,
    `${name}.descriptors must be a Float32Array with ${length} components`
  );
  return {validity, coordinates, descriptors};
}
