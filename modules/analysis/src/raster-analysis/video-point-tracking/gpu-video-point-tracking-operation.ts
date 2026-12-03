// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUVideoPointTracking,
  resolveVideoPointTrackingShape,
  VIDEO_POINT_TRACKING_STATUS_FIELDS,
  type GPUVideoPointTrackingProps,
  type GPUVideoPointTrackingStatus
} from './gpu-video-point-tracking';
import {getBootsTapirWeightLayout} from './video-point-tracking-parameters';

export type VideoPointTrackingOperationProps = Omit<
  GPUVideoPointTrackingProps,
  'video' | 'mask' | 'queries' | 'weights' | 'output'
> & {
  video: string;
  mask?: string;
  queries: string;
  /** PyTorch tensor keys mapped to logical graph values. */
  weights: Readonly<Record<string, string>>;
  output: {
    positions: string;
    occlusion: string;
    expectedDistance: string;
    validity: string;
    status: Record<keyof GPUVideoPointTrackingStatus, string>;
  };
};

/** Offline BootsTAPIR as a command operation in a published GPUGraph. */
export class GPUVideoPointTrackingOperation extends GPUContributorOperation {
  constructor(props: VideoPointTrackingOperationProps) {
    const {
      id,
      device,
      grid,
      frameCount,
      queryCount,
      initialGrid,
      refinementGrids,
      rowCount,
      iterationCount
    } = resolveVideoPointTrackingShape(props);
    const {video, mask, queries, weights, output} = captureConstructionFields(props, [
      'video',
      'mask',
      'queries',
      'weights',
      'output'
    ]);
    validateRequirement(id, Boolean(weights), 'weights must supply the BootsTAPIR v2 tensor names');
    const tensorNames = Object.keys(getBootsTapirWeightLayout().tensors);
    const inputs: Record<string, string> = {video, queries};
    if (mask !== undefined) inputs['mask'] = mask;
    for (const name of tensorNames) inputs[`weight:${name}`] = weights[name];

    validateRequirement(
      id,
      Boolean(output),
      'output must supply positions, occlusion, expectedDistance, validity and status'
    );
    const fields = captureConstructionFields(output, [
      'positions',
      'occlusion',
      'expectedDistance',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(fields.status),
      'output.status must supply the three status names'
    );
    const status = captureWritableStatusFields(
      id,
      fields.status,
      VIDEO_POINT_TRACKING_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const outputs = {
      positions: {value: fields.positions, format: 'float32', length: rowCount * 2},
      occlusion: {value: fields.occlusion, format: 'float32', length: rowCount},
      expectedDistance: {value: fields.expectedDistance, format: 'float32', length: rowCount},
      validity: {value: fields.validity, format: 'uint32', length: rowCount},
      complete: {value: status.complete, format: 'uint32', length: 1},
      iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
      iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1}
    } satisfies Record<string, GPUContributorOperationOutput>;
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUVideoPointTracking({
          id,
          device,
          grid,
          frameCount,
          queryCount,
          initialGrid,
          refinementGrids,
          maximumIterations: iterationCount,
          video: getView('video', 'float32'),
          mask: mask === undefined ? undefined : getView('mask', 'uint32'),
          queries: getView('queries', 'float32'),
          weights: Object.fromEntries(
            tensorNames.map(name => [name, getView(`weight:${name}`, 'float32')])
          ),
          output: {
            positions: getView<'float32'>('positions'),
            occlusion: getView<'float32'>('occlusion'),
            expectedDistance: getView<'float32'>('expectedDistance'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              iterationCount: getView<'uint32'>('iterationCount'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        })
    });
  }
}
