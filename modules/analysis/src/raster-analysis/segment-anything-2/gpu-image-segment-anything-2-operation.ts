// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  resolveGPUSpatialContext,
  validateCapacity,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  captureConstructionFields,
  captureConstructionFieldSubset,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPUContributorOperationProps,
  GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUImageSegmentAnything2,
  type GPUImageSegmentAnything2DecodeProps,
  type GPUImageSegmentAnything2EncodeProps
} from './gpu-image-segment-anything-2';
import {
  getSAM2OutputSizesForModel,
  resolveSAM2Grid,
  SAM2_HIERA_TINY,
  SAM2_ID,
  SAM2_MAXIMUM_POINTS
} from './sam2-parameters';
import {getSAM2WeightLayout} from './sam2-weights';

type StatusName = {complete: string};
type FeatureNames = {
  embedding: string;
  highResolutionFeatures: readonly [string, string];
  status: StatusName;
};
type BandNames = {values: string; validity?: string};
type WeightNames = Readonly<Record<string, string>>;
type EncodeProps = Omit<GPUImageSegmentAnything2EncodeProps, 'image' | 'weights' | 'output'> & {
  image: readonly [BandNames, BandNames, BandNames];
  weights: WeightNames;
  output: FeatureNames;
};
type DecodeProps = Omit<
  GPUImageSegmentAnything2DecodeProps,
  'features' | 'weights' | 'points' | 'box' | 'maskPrompt' | 'output'
> & {
  features: FeatureNames;
  weights: WeightNames;
  points?: {count: number; coordinates: string; labels: string};
  box?: string;
  maskPrompt?: string;
  output: {
    lowResolutionLogits: string;
    maskLogits: string;
    iou: string;
    objectScoreLogit: string;
    status: StatusName;
  };
};

export type GPUImageSegmentAnything2OperationProps = EncodeProps | DecodeProps;

/** SAM 2.1 encoding or image decoding over logical values in a mixed GPU graph. */
export class GPUImageSegmentAnything2Operation extends GPUContributorOperation {
  constructor(props: GPUImageSegmentAnything2OperationProps) {
    super(resolveSAM2Operation(props));
  }
}

function getStatusName(id: string, name: string, status: StatusName) {
  validateRequirement(
    id,
    Boolean(status) && typeof status === 'object',
    `${name} must supply complete`
  );
  return captureWritableStatusFields(id, status, ['complete'], name, 'resource-names').complete;
}

function getFeatureNames(id: string, name: string, features: FeatureNames) {
  validateRequirement(
    id,
    Boolean(features),
    `${name} must supply embedding, highResolutionFeatures and status.complete`
  );
  const {embedding, highResolutionFeatures, status} = captureConstructionFields(features, [
    'embedding',
    'highResolutionFeatures',
    'status'
  ]);
  validateRequirement(
    id,
    Array.isArray(highResolutionFeatures) && highResolutionFeatures.length === 2,
    `${name}.highResolutionFeatures must contain exactly two feature maps`
  );
  return {
    embedding,
    fine: highResolutionFeatures[0],
    middle: highResolutionFeatures[1],
    featureComplete: getStatusName(id, `${name}.status`, status)
  };
}

function resolveSAM2Operation(
  props: GPUImageSegmentAnything2OperationProps
): GPUContributorOperationProps {
  const {
    id: requestedId,
    stage,
    grid: sourceGrid,
    device,
    weights
  } = captureConstructionFields(props, ['id', 'stage', 'grid', 'device', 'weights']);
  const id = requestedId ?? `${SAM2_ID}-${stage}`;
  validateRequirement(
    id,
    stage === 'encode' || stage === 'decode',
    "stage must be 'encode' or 'decode'"
  );
  const grid = resolveSAM2Grid(id, sourceGrid);
  const common = {id, grid, device};
  validateRequirement(
    id,
    Boolean(weights),
    'weights must supply logical names for the required groups'
  );
  const groups = Object.keys(getSAM2WeightLayout(stage).groupLengths);
  const names = captureConstructionFieldSubset(weights, groups);
  const inputs: Record<string, string> = {};
  for (const group of groups) {
    const name = names[group];
    validateRequirement(
      id,
      typeof name === 'string' && name.length > 0,
      `weights.${group} must be a non-empty graph value name`
    );
    inputs[`weights.${group}`] = name;
  }
  const bindWeights = (getView: GPUContributorOperationViewGetter) =>
    Object.fromEntries(groups.map(group => [group, getView(`weights.${group}`, 'float32')]));
  const featuresInput = (getView: GPUContributorOperationViewGetter) => ({
    embedding: getView('embedding', 'float32'),
    highResolutionFeatures: [getView('fine', 'float32'), getView('middle', 'float32')] as const,
    status: {complete: getView('featureComplete', 'uint32')}
  });

  if (stage === 'encode') {
    const {image, output, embeddingMode = 'image'} = captureConstructionFields(props as EncodeProps, [
      'image',
      'output',
      'embeddingMode'
    ]);
    validateRequirement(
      id,
      embeddingMode === 'image' || embeddingMode === 'video',
      "embeddingMode must be 'image' or 'video'"
    );
    validateRequirement(
      id,
      Array.isArray(image) && image.length === 3,
      'image must contain three planar RGB bands'
    );
    const colors = ['red', 'green', 'blue'] as const;
    const bands = colors.map((color, index) => {
      const band = image[index];
      validateRequirement(id, Boolean(band), `image[${index}] must name a values port`);
      const {values, validity} = captureConstructionFields(band, ['values', 'validity']);
      inputs[color] = values;
      if (validity !== undefined) inputs[`${color}Validity`] = validity;
      return validity !== undefined;
    });
    const {embedding, fine, middle, featureComplete} = getFeatureNames(id, 'output', output);
    const sizes = getSAM2OutputSizesForModel(grid, false, SAM2_HIERA_TINY);
    return {
      id,
      inputs,
      outputs: {
        embedding: {value: embedding, format: 'float32', length: sizes.embedding},
        fine: {value: fine, format: 'float32', length: sizes.highResolutionFeatures[0]},
        middle: {value: middle, format: 'float32', length: sizes.highResolutionFeatures[1]},
        featureComplete: {value: featureComplete, format: 'uint32', length: 1}
      },
      createContributor: getView => {
        const bindBand = (index: number) => {
          const color = colors[index];
          return {
            id: color,
            format: 'float32' as const,
            storage: {kind: 'buffer' as const, values: getView(color, 'float32')},
            validity: bands[index] ? getView(`${color}Validity`, 'uint32') : undefined
          };
        };
        return new GPUImageSegmentAnything2({
          ...common,
          stage,
          embeddingMode,
          weights: bindWeights(getView),
          image: [bindBand(0), bindBand(1), bindBand(2)],
          output: {
            embedding: getView<'float32'>('embedding'),
            highResolutionFeatures: [getView<'float32'>('fine'), getView<'float32'>('middle')],
            status: {complete: getView<'uint32'>('featureComplete')}
          }
        });
      }
    };
  }

  const {
    features,
    points,
    box,
    maskPrompt,
    multimask = true,
    dynamicMultimask = true,
    spatialContext,
    output
  } = captureConstructionFields(props as DecodeProps, [
    'features',
    'points',
    'box',
    'maskPrompt',
    'multimask',
    'dynamicMultimask',
    'spatialContext',
    'output'
  ]);
  const context = resolveGPUSpatialContext(id, spatialContext);
  validateRequirement(id, typeof multimask === 'boolean', 'multimask must be a boolean');
  validateRequirement(
    id,
    typeof dynamicMultimask === 'boolean',
    'dynamicMultimask must be a boolean'
  );
  validateRequirement(id, points !== null, 'points must supply count, coordinates and labels');
  validateRequirement(
    id,
    points !== undefined || box !== undefined || maskPrompt !== undefined,
    'points, box or maskPrompt must supply at least one prompt'
  );
  Object.assign(inputs, getFeatureNames(id, 'features', features));
  const pointFields =
    points && captureConstructionFields(points, ['count', 'coordinates', 'labels']);
  if (pointFields) {
    validateCapacity(id, 'points.count', pointFields.count, 1, SAM2_MAXIMUM_POINTS);
    inputs['coordinates'] = pointFields.coordinates;
    inputs['labels'] = pointFields.labels;
  }
  if (box !== undefined) inputs['box'] = box;
  if (maskPrompt !== undefined) inputs['maskPrompt'] = maskPrompt;
  validateRequirement(
    id,
    Boolean(output),
    'output must supply logits, iou, objectScoreLogit and status.complete'
  );
  const {lowResolutionLogits, maskLogits, iou, objectScoreLogit, status} =
    captureConstructionFields(output, [
      'lowResolutionLogits',
      'maskLogits',
      'iou',
      'objectScoreLogit',
      'status'
    ]);
  const sizes = getSAM2OutputSizesForModel(grid, multimask, SAM2_HIERA_TINY);
  return {
    id,
    inputs,
    outputs: {
      lowResolutionLogits: {
        value: lowResolutionLogits,
        format: 'float32',
        length: sizes.lowResolutionLogits
      },
      maskLogits: {value: maskLogits, format: 'float32', length: sizes.maskLogits},
      iou: {value: iou, format: 'float32', length: sizes.iou},
      objectScoreLogit: {
        value: objectScoreLogit,
        format: 'float32',
        length: sizes.objectScoreLogit
      },
      complete: {value: getStatusName(id, 'output.status', status), format: 'uint32', length: 1}
    },
    createContributor: getView =>
      new GPUImageSegmentAnything2({
        ...common,
        stage,
        features: featuresInput(getView),
        weights: bindWeights(getView),
        points: pointFields
          ? {
              count: pointFields.count,
              coordinates: getView('coordinates', 'float32'),
              labels: getView('labels', 'uint32')
            }
          : undefined,
        box: box === undefined ? undefined : getView('box', 'float32'),
        maskPrompt: maskPrompt === undefined ? undefined : getView('maskPrompt', 'float32'),
        spatialContext: context,
        multimask,
        dynamicMultimask,
        output: {
          lowResolutionLogits: getView<'float32'>('lowResolutionLogits'),
          maskLogits: getView<'float32'>('maskLogits'),
          iou: getView<'float32'>('iou'),
          objectScoreLogit: getView<'float32'>('objectScoreLogit'),
          status: {complete: getView<'uint32'>('complete')}
        }
      })
  };
}
