// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationViewGetter
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  GPURasterSceneFlow,
  SCENE_FLOW_STATUS_FIELDS,
  type GPURasterSceneFlowProps
} from './gpu-raster-scene-flow';
import {RASTER_SCENE_FLOW_ID, resolveRasterSceneFlowShape} from './scene-flow-parameters';
import {validateSceneFlowVisibilityPorts} from './scene-flow-visibility';

type DepthPorts = {values: string; validity?: string};

/** Logical GPUGraph values with the same formats as the command contributor. */
export type RasterSceneFlowOperationProps = Pick<
  GPURasterSceneFlowProps,
  'id' | 'grid' | 'spatialContext'
> & {
  firstDepth: DepthPorts;
  secondDepth: DepthPorts;
  predictedSecondDepth?: DepthPorts;
  flow: {u: string; v: string};
  mask?: string;
  inputComplete?: string;
  parameters: string;
  output: {
    displacement: string;
    validity: string;
    rowStatus?: string;
    status: {complete: string; approximation: string};
  };
};

/** Depth-backed scene flow as a command operation in a published GPUGraph. */
export class GPURasterSceneFlowOperation extends GPUContributorOperation {
  constructor(props: RasterSceneFlowOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'firstDepth',
      'secondDepth',
      'predictedSecondDepth',
      'flow',
      'mask',
      'inputComplete',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? RASTER_SCENE_FLOW_ID;
    const {width, height, pixelCount} = resolveRasterSceneFlowShape(id, fields.grid);
    const spatialContext =
      fields.spatialContext && snapshotConstructionSpatialContext(fields.spatialContext);
    validateRequirement(id, fields.firstDepth != null, 'firstDepth must supply a values name');
    validateRequirement(id, fields.secondDepth != null, 'secondDepth must supply a values name');
    validateRequirement(id, fields.flow != null, 'flow must supply u and v names');
    validateRequirement(
      id,
      fields.output != null,
      'output must supply displacement, validity and status names'
    );
    const firstDepth = captureConstructionFields(fields.firstDepth, ['values', 'validity']);
    const secondDepth = captureConstructionFields(fields.secondDepth, ['values', 'validity']);
    validateRequirement(
      id,
      fields.predictedSecondDepth === undefined ||
        (typeof fields.predictedSecondDepth === 'object' && fields.predictedSecondDepth !== null),
      'predictedSecondDepth must supply a values name when provided'
    );
    const predictedSecondDepth =
      fields.predictedSecondDepth === undefined
        ? undefined
        : captureConstructionFields(fields.predictedSecondDepth, ['values', 'validity']);
    const flow = captureConstructionFields(fields.flow, ['u', 'v']);
    const output = captureConstructionFields(fields.output, [
      'displacement',
      'validity',
      'rowStatus',
      'status'
    ]);
    const {rowStatus} = output;
    validateSceneFlowVisibilityPorts(
      id,
      predictedSecondDepth !== undefined,
      rowStatus !== undefined
    );
    validateRequirement(
      id,
      output.status != null,
      'output.status must supply complete and approximation names'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      SCENE_FLOW_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const {mask, inputComplete, parameters} = fields;
    super({
      id,
      inputs: {
        firstDepth: firstDepth.values,
        secondDepth: secondDepth.values,
        flowU: flow.u,
        flowV: flow.v,
        parameters,
        ...(firstDepth.validity === undefined ? {} : {firstDepthValidity: firstDepth.validity}),
        ...(secondDepth.validity === undefined ? {} : {secondDepthValidity: secondDepth.validity}),
        ...(predictedSecondDepth === undefined
          ? {}
          : {predictedSecondDepth: predictedSecondDepth.values}),
        ...(predictedSecondDepth?.validity === undefined
          ? {}
          : {predictedSecondDepthValidity: predictedSecondDepth.validity}),
        ...(mask === undefined ? {} : {mask}),
        ...(inputComplete === undefined ? {} : {inputComplete})
      },
      outputs: {
        displacement: {value: output.displacement, format: 'float32x3', length: pixelCount},
        validity: {value: output.validity, format: 'uint32', length: pixelCount},
        ...(rowStatus === undefined
          ? {}
          : {rowStatus: {value: rowStatus, format: 'uint32', length: pixelCount}}),
        complete: {value: status.complete, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPURasterSceneFlow({
          id,
          grid: {width, height},
          spatialContext,
          firstDepth: bindDepth(getView, 'firstDepth', firstDepth.validity !== undefined),
          secondDepth: bindDepth(getView, 'secondDepth', secondDepth.validity !== undefined),
          predictedSecondDepth:
            predictedSecondDepth === undefined
              ? undefined
              : bindDepth(
                  getView,
                  'predictedSecondDepth',
                  predictedSecondDepth.validity !== undefined
                ),
          flow: {u: getView('flowU', 'float32'), v: getView('flowV', 'float32')},
          mask: mask === undefined ? undefined : getView('mask', 'uint32'),
          inputComplete:
            inputComplete === undefined ? undefined : getView('inputComplete', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            displacement: getView<'float32x3'>('displacement'),
            validity: getView<'uint32'>('validity'),
            rowStatus: rowStatus === undefined ? undefined : getView<'uint32'>('rowStatus'),
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        })
    });
  }
}

function bindDepth(
  getView: GPUContributorOperationViewGetter,
  port: 'firstDepth' | 'secondDepth' | 'predictedSecondDepth',
  hasValidity: boolean
): GPURasterBufferBand<'float32'> {
  return {
    id: port,
    format: 'float32',
    storage: {kind: 'buffer', values: getView(port, 'float32')},
    validity: hasValidity ? getView(`${port}Validity`, 'uint32') : undefined
  };
}
