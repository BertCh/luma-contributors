// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPUContributorOperation,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPUContributorOperationOutput,
  GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPURasterOpticalFlow,
  OPTICAL_FLOW_STATUS_FIELDS,
  resolveRasterOpticalFlowShape,
  snapshotRasterOpticalFlowStatus,
  snapshotWeightsLayout,
  type GPURasterOpticalFlowImage,
  type GPURasterOpticalFlowOutput,
  type GPURasterOpticalFlowProps
} from './gpu-raster-optical-flow';
import type {RaftSmallWeightLayout} from './optical-flow-parameters';

type BandPorts = {values: string; validity?: string};
type ImagePorts = readonly [BandPorts] | readonly [BandPorts, BandPorts, BandPorts];
type FlowPorts = {u: string; v: string};

/** Logical graph values for the same data and compile-time options as the contributor. */
export type RasterOpticalFlowOperationProps = Pick<
  GPURasterOpticalFlowProps,
  'id' | 'grid' | 'maximumIterations' | 'normalization'
> & {
  first: ImagePorts;
  second: ImagePorts;
  weights: {values: string; layout: RaftSmallWeightLayout};
  output: {
    flow: FlowPorts;
    validity?: string;
    perIteration?: FlowPorts;
    status?: Partial<Record<keyof NonNullable<GPURasterOpticalFlowOutput['status']>, string>>;
  };
};

/** RAFT Small as a command operation in a published GPUGraph. */
export class GPURasterOpticalFlowOperation extends GPUContributorOperation {
  constructor(props: RasterOpticalFlowOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'maximumIterations',
      'normalization',
      'first',
      'second',
      'weights',
      'output'
    ]);
    const {id, width, height, pixelCount, iterations, normalization} =
      resolveRasterOpticalFlowShape(fields);
    validateRequirement(id, Boolean(fields.weights), 'weights must supply values and layout');
    const weights = captureConstructionFields(fields.weights, ['values', 'layout']);
    const layout = snapshotWeightsLayout(id, weights.layout);
    const inputs: Record<string, string> = {weights: weights.values};
    const first = declareImagePorts(id, inputs, 'first', fields.first);
    const second = declareImagePorts(id, inputs, 'second', fields.second);
    validateRequirement(id, Boolean(fields.output?.flow), 'output.flow must supply u and v names');
    const output = captureConstructionFields(fields.output, [
      'flow',
      'perIteration',
      'validity',
      'status'
    ]);
    const flow = captureConstructionFields(output.flow, ['u', 'v']);
    const history =
      output.perIteration && captureConstructionFields(output.perIteration, ['u', 'v']);
    const status = snapshotRasterOpticalFlowStatus(id, output.status);
    const outputs: Record<string, GPUContributorOperationOutput> = {
      flowU: {value: flow.u, format: 'float32', length: pixelCount},
      flowV: {value: flow.v, format: 'float32', length: pixelCount}
    };
    if (history) {
      outputs['historyU'] = {value: history.u, format: 'float32', length: pixelCount * iterations};
      outputs['historyV'] = {value: history.v, format: 'float32', length: pixelCount * iterations};
    }
    if (output.validity !== undefined) {
      outputs['validity'] = {value: output.validity, format: 'uint32', length: pixelCount};
    }
    const statusEntries = OPTICAL_FLOW_STATUS_FIELDS.flatMap(name => {
      const value = status?.[name];
      return value === undefined ? [] : [{name, value}];
    });
    for (const {name, value} of statusEntries) {
      outputs[name] = {value, format: 'uint32', length: 1};
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPURasterOpticalFlow({
          id,
          grid: {width, height},
          normalization,
          maximumIterations: iterations,
          first: bindImagePorts(first, getView),
          second: bindImagePorts(second, getView),
          weights: {values: getView('weights', 'float32'), layout},
          output: {
            flow: {u: getView<'float32'>('flowU'), v: getView<'float32'>('flowV')},
            validity: output.validity === undefined ? undefined : getView<'uint32'>('validity'),
            perIteration: history
              ? {
                  u: getView<'float32'>('historyU'),
                  v: getView<'float32'>('historyV')
                }
              : undefined,
            status: Object.fromEntries(
              statusEntries.map(({name}) => [name, getView<'uint32'>(name)])
            )
          }
        })
    });
  }
}

function declareImagePorts(
  id: string,
  inputs: Record<string, string>,
  prefix: string,
  image: ImagePorts
) {
  validateRequirement(
    id,
    Array.isArray(image) && (image.length === 1 || image.length === 3),
    `${prefix} must have one or three bands`
  );
  return [...image].map((source, index) => {
    const values = `${prefix}Band${index}`;
    const validity = `${prefix}Mask${index}`;
    validateRequirement(id, Boolean(source), `${prefix}[${index}] must supply a graph value name`);
    const fields = captureConstructionFields(source, ['values', 'validity']);
    inputs[values] = fields.values;
    if (fields.validity === undefined) return {values};
    inputs[validity] = fields.validity;
    return {values, validity};
  });
}

function bindImagePorts(
  ports: readonly BandPorts[],
  getView: GPUContributorOperationViewGetter
): GPURasterOpticalFlowImage {
  const bind = ({values, validity}: BandPorts): GPURasterBufferBand<'float32'> => ({
    id: values,
    format: 'float32',
    storage: {kind: 'buffer', values: getView(values, 'float32')},
    validity: validity === undefined ? undefined : getView(validity, 'uint32')
  });
  const [first, second, third] = ports;
  return ports.length === 1 ? [bind(first)] : [bind(first), bind(second), bind(third)];
}
