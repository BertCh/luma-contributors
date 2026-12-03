// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  EMBEDDING_CHANGE_CLASSIFIER_ID,
  MAXIMUM_COSINE_OTSU_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT,
  MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT,
  planEmbeddingChangeModel,
  planEmbeddingChangeScratch
} from './embedding-change-classifier-parameters';
import {
  GPURasterEmbeddingChangeClassifier,
  snapshotEmbeddingChangeModel,
  snapshotEmbeddingChangeOutput,
  type GPURasterEmbeddingChangeClassifierModel,
  type GPURasterEmbeddingChangeClassifierProps
} from './gpu-raster-embedding-change-classifier';

/** Uses logical graph value names in place of the packed views of the command contributor. */
export type RasterEmbeddingChangeClassifierOperationProps = GPURasterEmbeddingChangeClassifierProps<
  string,
  string
>;

/** Embedding change classification as a command operation in a published GPUGraph. */
export class GPURasterEmbeddingChangeClassifierOperation extends GPUContributorOperation {
  constructor(props: RasterEmbeddingChangeClassifierOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'pixelCount',
      'dimensions',
      'before',
      'after',
      'beforeMask',
      'afterMask',
      'model',
      'zones',
      'output'
    ]);
    const id = fields.id ?? EMBEDDING_CHANGE_CLASSIFIER_ID;
    const {pixelCount, dimensions, before, after, beforeMask, afterMask} = fields;
    const model = snapshotEmbeddingChangeModel(id, fields.model);
    const output = snapshotEmbeddingChangeOutput(id, fields.output, 'resource-names');
    const zones =
      fields.zones && captureConstructionFields(fields.zones, ['zoneRaster', 'zoneCount']);
    validateCapacity(
      id,
      'pixelCount',
      pixelCount,
      1,
      model.kind === 'cosine-otsu'
        ? MAXIMUM_COSINE_OTSU_PIXEL_COUNT
        : MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT
    );
    const layout = planEmbeddingChangeModel(
      id,
      dimensions,
      model.kind === 'cosine-otsu' ? undefined : model.classNames.length,
      model.kind === 'weights' ? model.hiddenWidth : undefined
    );
    validateRequirement(
      id,
      output.threshold === undefined || model.kind === 'cosine-otsu',
      'output.threshold requires model.kind cosine-otsu'
    );
    validateRequirement(
      id,
      output.fittedParameters === undefined || model.kind === 'fit',
      'output.fittedParameters requires model.kind fit'
    );
    validateRequirement(
      id,
      Boolean(zones) === Boolean(output.zones),
      'zones and output.zones must be supplied together'
    );
    if (layout) planEmbeddingChangeScratch(id, pixelCount, layout, 0);

    const inputs: Record<string, string> = {before, after};
    if (beforeMask !== undefined) inputs['beforeMask'] = beforeMask;
    if (afterMask !== undefined) inputs['afterMask'] = afterMask;
    if (model.kind === 'weights') inputs['parameters'] = model.parameters;
    if (model.kind === 'fit') {
      inputs['pixelRows'] = model.pixelRows;
      inputs['trainingLabels'] = model.labels;
    }
    const outputs: Record<string, GPUContributorOperationOutput> = {
      changeProbability: {value: output.changeProbability, format: 'float32', length: pixelCount},
      labels: {value: output.labels, format: 'uint32', length: pixelCount},
      validity: {value: output.validity, format: 'uint32', length: pixelCount},
      complete: {value: output.status.complete, format: 'uint32', length: 1},
      approximation: {value: output.status.approximation, format: 'uint32', length: 1}
    };
    if (output.threshold !== undefined) {
      outputs['threshold'] = {value: output.threshold, format: 'float32', length: 1};
    }
    if (output.fittedParameters !== undefined && layout) {
      outputs['fittedParameters'] = {
        value: output.fittedParameters,
        format: 'float32',
        length: layout.parameterCount
      };
    }
    if (zones && output.zones) {
      validateCapacity(
        id,
        'zones.zoneCount',
        zones.zoneCount,
        1,
        MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT
      );
      inputs['zoneRaster'] = zones.zoneRaster;
      outputs['zoneMean'] = {value: output.zones.mean, format: 'float32', length: zones.zoneCount};
      outputs['zoneValidCount'] = {
        value: output.zones.validCount,
        format: 'uint32',
        length: zones.zoneCount
      };
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        let resolvedModel: GPURasterEmbeddingChangeClassifierModel;
        switch (model.kind) {
          case 'weights':
            resolvedModel = {...model, parameters: getView('parameters', 'float32')};
            break;
          case 'fit':
            resolvedModel = {
              ...model,
              pixelRows: getView('pixelRows', 'uint32'),
              labels: getView('trainingLabels', 'uint32')
            };
            break;
          case 'cosine-otsu':
            resolvedModel = model;
            break;
        }
        return new GPURasterEmbeddingChangeClassifier({
          id,
          pixelCount,
          dimensions,
          before: getView('before', 'float32'),
          after: getView('after', 'float32'),
          beforeMask: beforeMask === undefined ? undefined : getView('beforeMask', 'uint32'),
          afterMask: afterMask === undefined ? undefined : getView('afterMask', 'uint32'),
          model: resolvedModel,
          zones: zones && {zoneCount: zones.zoneCount, zoneRaster: getView('zoneRaster', 'uint32')},
          output: {
            changeProbability: getView<'float32'>('changeProbability'),
            labels: getView<'uint32'>('labels'),
            validity: getView<'uint32'>('validity'),
            threshold: output.threshold === undefined ? undefined : getView<'float32'>('threshold'),
            fittedParameters:
              output.fittedParameters === undefined
                ? undefined
                : getView<'float32'>('fittedParameters'),
            zones: output.zones && {
              mean: getView<'float32'>('zoneMean'),
              validCount: getView<'uint32'>('zoneValidCount')
            },
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        });
      }
    });
  }
}
