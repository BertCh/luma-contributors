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
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPUContributorOperationOutput,
  GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUImageSegmentAnything,
  type GPUImageSegmentAnythingEncodeProps,
  type GPUImageSegmentAnythingDecodeProps
} from './gpu-image-segment-anything';
import {planMobileSAMDecoder} from './mobile-sam-decoder';
import {planMobileSAMEncoder} from './mobile-sam-encoder';
import {
  captureMobileSAMConfiguration,
  getMobileSAMOutputSizesForModel,
  MOBILE_SAM_ID,
  MOBILE_SAM_MAXIMUM_POINTS,
  resolveMobileSAMGrid
} from './mobile-sam-parameters';

type OperationWeights = Readonly<Record<string, string>>;
type BandPort = {values: string; validity?: string};
type EncodeProps = Omit<GPUImageSegmentAnythingEncodeProps, 'image' | 'output' | 'weights'> & {
  image: readonly [BandPort, BandPort, BandPort];
  weights: OperationWeights;
  output: {embedding: string; status: {complete: string}};
};
type DecodeProps = Omit<
  GPUImageSegmentAnythingDecodeProps,
  'embedding' | 'points' | 'box' | 'inputStatus' | 'output' | 'weights'
> & {
  embedding: string;
  points?: {count: number; coordinates: string; labels: string};
  box?: string;
  inputStatus?: {complete: string};
  weights: OperationWeights;
  output: {
    lowResolutionLogits: string;
    maskLogits: string;
    iou: string;
    promptEmbedding?: string;
    status: {complete: string};
  };
};

export type GPUImageSegmentAnythingOperationProps = EncodeProps | DecodeProps;

/** GPUImageSegmentAnything using logical GPU graph input and output names. */
export class GPUImageSegmentAnythingOperation extends GPUContributorOperation {
  constructor(props: GPUImageSegmentAnythingOperationProps) {
    const {
      stage,
      device,
      configuration,
      id: requestedId,
      grid: sourceGrid,
      weights
    } = captureConstructionFields(props, [
      'stage',
      'id',
      'device',
      'configuration',
      'grid',
      'weights'
    ]);
    const id = requestedId ?? `${MOBILE_SAM_ID}-${stage}`;
    validateRequirement(
      id,
      stage === 'encode' || stage === 'decode',
      "stage must be 'encode' or 'decode'"
    );
    const model = captureMobileSAMConfiguration(id, configuration);
    validateRequirement(id, Boolean(sourceGrid), 'grid must specify width and height');
    const {width, height} = captureConstructionFields(sourceGrid, ['width', 'height']);
    const grid = resolveMobileSAMGrid(id, width, height, model.imageSize);
    validateRequirement(
      id,
      Boolean(weights),
      'weights must supply logical names for the required groups'
    );
    const common = {id, device, configuration: model, grid};
    if (stage === 'encode') {
      const {image, output} = captureConstructionFields(props as EncodeProps, ['image', 'output']);
      validateRequirement(
        id,
        Array.isArray(image) && image.length === 3,
        'image must contain three planar RGB bands'
      );
      const [red, green, blue] = image.map((band, index) => {
        validateRequirement(id, Boolean(band), `image[${index}] must name a values port`);
        return captureConstructionFields(band, ['values', 'validity']);
      });
      const program = planMobileSAMEncoder(
        model,
        grid,
        [red, green, blue].map(band => band.validity !== undefined)
      );
      const groups = [...program.weightGroups.keys()];
      const inputs = captureWeightInputs(id, weights, groups);
      const declareBand = (name: string, band: BandPort) => {
        inputs[name] = band.values;
        if (band.validity !== undefined) inputs[`${name}Validity`] = band.validity;
      };
      declareBand('red', red);
      declareBand('green', green);
      declareBand('blue', blue);
      const sizes = getMobileSAMOutputSizesForModel(grid, 0, false, false, model);
      validateRequirement(id, Boolean(output), 'output must supply embedding and status.complete');
      const {embedding, status} = captureConstructionFields(output, ['embedding', 'status']);
      const complete = snapshotStatus(id, 'output.status', status);
      super({
        id,
        inputs,
        outputs: {
          embedding: {value: embedding, format: 'float32', length: sizes.embedding},
          complete: {value: complete, format: 'uint32', length: 1}
        },
        createContributor: getView => {
          const bind = (name: string, band: BandPort) => ({
            id: name,
            format: 'float32' as const,
            storage: {kind: 'buffer' as const, values: getView(name, 'float32')},
            validity: band.validity === undefined ? undefined : getView(`${name}Validity`, 'uint32')
          });
          return new GPUImageSegmentAnything({
            ...common,
            stage,
            weights: bindWeights(groups, getView),
            image: [bind('red', red), bind('green', green), bind('blue', blue)],
            output: {
              embedding: getView<'float32'>('embedding'),
              status: {complete: getView<'uint32'>('complete')}
            }
          });
        }
      });
    } else {
      const {
        embedding,
        points,
        box,
        inputStatus,
        spatialContext,
        multimask = false,
        output
      } = captureConstructionFields(props as DecodeProps, [
        'embedding',
        'points',
        'box',
        'inputStatus',
        'spatialContext',
        'multimask',
        'output'
      ]);
      const context = resolveGPUSpatialContext(id, spatialContext);
      validateRequirement(id, typeof multimask === 'boolean', 'multimask must be a boolean');
      validateRequirement(id, points !== null, 'points must specify count, coordinates and labels');
      validateRequirement(
        id,
        points !== undefined || box !== undefined,
        'points or box must supply at least one prompt'
      );
      const pointFields =
        points && captureConstructionFields(points, ['count', 'coordinates', 'labels']);
      const count = pointFields?.count ?? 0;
      if (points !== undefined)
        validateCapacity(id, 'points.count', count, 1, MOBILE_SAM_MAXIMUM_POINTS);
      validateRequirement(
        id,
        Boolean(output),
        'output must supply lowResolutionLogits, maskLogits, iou and status.complete'
      );
      const {lowResolutionLogits, maskLogits, iou, promptEmbedding, status} =
        captureConstructionFields(output, [
          'lowResolutionLogits',
          'maskLogits',
          'iou',
          'promptEmbedding',
          'status'
        ]);
      const complete = snapshotStatus(id, 'output.status', status);
      const inputComplete =
        inputStatus !== undefined ? snapshotStatus(id, 'inputStatus', inputStatus) : undefined;
      const program = planMobileSAMDecoder(model, grid, {
        pointCount: count,
        box: box !== undefined,
        multimask,
        inputComplete: inputComplete !== undefined,
        promptEmbedding: promptEmbedding !== undefined
      });
      const groups = [...program.weightGroups.keys()];
      const inputs = {
        ...captureWeightInputs(id, weights, groups),
        embedding,
        ...(pointFields && {coordinates: pointFields.coordinates, labels: pointFields.labels}),
        ...(box !== undefined && {box}),
        ...(inputComplete !== undefined && {inputComplete})
      };
      const sizes = getMobileSAMOutputSizesForModel(
        grid,
        count,
        box !== undefined,
        multimask,
        model
      );
      const outputs: Record<string, GPUContributorOperationOutput> = {
        lowResolutionLogits: {
          value: lowResolutionLogits,
          format: 'float32',
          length: sizes.lowResolutionLogits
        },
        maskLogits: {value: maskLogits, format: 'float32', length: sizes.maskLogits},
        iou: {value: iou, format: 'float32', length: sizes.iou},
        complete: {value: complete, format: 'uint32', length: 1}
      };
      if (promptEmbedding !== undefined)
        outputs['promptEmbedding'] = {
          value: promptEmbedding,
          format: 'float32',
          length: sizes.promptEmbedding
        };
      super({
        id,
        inputs,
        outputs,
        createContributor: getView =>
          new GPUImageSegmentAnything({
            ...common,
            stage,
            weights: bindWeights(groups, getView),
            embedding: getView('embedding', 'float32'),
            multimask,
            spatialContext: context,
            points: pointFields
              ? {
                  count,
                  coordinates: getView('coordinates', 'float32'),
                  labels: getView('labels', 'uint32')
                }
              : undefined,
            box: box !== undefined ? getView('box', 'float32') : undefined,
            inputStatus:
              inputComplete !== undefined
                ? {complete: getView('inputComplete', 'uint32')}
                : undefined,
            output: {
              lowResolutionLogits: getView<'float32'>('lowResolutionLogits'),
              maskLogits: getView<'float32'>('maskLogits'),
              iou: getView<'float32'>('iou'),
              status: {complete: getView<'uint32'>('complete')},
              promptEmbedding:
                promptEmbedding !== undefined ? getView<'float32'>('promptEmbedding') : undefined
            }
          })
      });
    }
  }
}

function snapshotStatus(id: string, name: string, status: {complete: string}) {
  validateRequirement(id, Boolean(status), `${name} must supply complete`);
  for (const field of Object.keys(status))
    validateRequirement(id, field === 'complete', `${name}.${field} must be complete`);
  const {complete} = captureConstructionFields(status, ['complete']);
  validateRequirement(
    id,
    typeof complete === 'string' && complete.trim().length > 0,
    `${name}.complete must name a nonempty uint32 graph value`
  );
  return complete;
}

function captureWeightInputs(id: string, weights: OperationWeights, groups: readonly string[]) {
  const captured = captureConstructionFieldSubset(weights, groups);
  const entries: Record<string, string> = {};
  for (const group of groups) {
    const value = captured[group];
    validateRequirement(
      id,
      typeof value === 'string' && value.length > 0,
      `weights.${group} must name a float32 graph value`
    );
    entries[`weights.${group}`] = value!;
  }
  return entries;
}

function bindWeights(groups: readonly string[], getView: GPUContributorOperationViewGetter) {
  return Object.fromEntries(groups.map(group => [group, getView(`weights.${group}`, 'float32')]));
}
