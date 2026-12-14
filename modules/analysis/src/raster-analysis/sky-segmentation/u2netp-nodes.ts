// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SKY_RASTER_WORKGROUP_SIZE} from './sky-raster-validation';
import {
  CONVOLUTION_BIAS,
  CONVOLUTION_BIAS_DECLARATIONS,
  DILATED_CONVOLUTION,
  DILATED_CONVOLUTION_DECLARATIONS,
  MAX_POOL,
  NETWORK_BILINEAR,
  NETWORK_SIGMOID,
  POOL_DECLARATIONS
} from './u2netp-kernels';
import {
  SKY_CONVOLUTION_TILE_SIZE,
  SKY_CONVOLUTION_WORKGROUP_SIZE,
  type SkyNetworkPlan
} from './u2netp-plan';

export function createSkyNetworkNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: SkyNetworkPlan,
  input: GraphDataView<'float32'>
) {
  const uploads: GPUCommandNode<Parameters>[] = [];
  const nodes: GPUCommandNode<Parameters>[] = [];
  const activations = new Map([[plan.input, input]]);
  const weights = new Map<Float32Array, GraphDataView<'float32'>>();
  for (const [stepIndex, step] of plan.steps.entries()) {
    const {shape} = step;
    const nodeId = `${id}-network-${stepIndex}-${step.kind}`;
    const destination = createTransientView(graph, `${nodeId}-activation`, 'float32', shape.length);
    const writeResult = getWGSLKernelBinding('result', destination, 'read_write');
    let kernel: Pick<
      WGSLKernelProps<Parameters>,
      'bindings' | 'body' | 'declarations' | 'constants'
    >;
    let invocationCount = shape.length;
    let workgroupSize = SKY_RASTER_WORKGROUP_SIZE;
    let guardIndex = true;
    let biasNode: GPUCommandNode<Parameters> | undefined;
    if (step.kind === 'cat') {
      const sources = step.inputs.map(name => activations.get(name)!);
      let first = 0;
      const branches = sources.map((_, sourceIndex) => {
        const read = `result[resultOffset + index] = source${sourceIndex}[source${sourceIndex}Offset + index - START_${sourceIndex}];`;
        const branch =
          sourceIndex === sources.length - 1
            ? read
            : `if (index < START_${sourceIndex + 1}) { ${read} return; }`;
        return branch;
      });
      const constants: Record<string, number> = {};
      for (const [sourceIndex, source] of sources.entries()) {
        constants[`START_${sourceIndex}`] = first;
        first += source.length;
      }
      kernel = {
        declarations: Object.keys(constants)
          .map(name => `override ${name}: u32;`)
          .join('\n'),
        constants,
        bindings: [
          ...sources.map((source, sourceIndex) =>
            getWGSLKernelBinding(`source${sourceIndex}`, source)
          ),
          writeResult
        ],
        body: branches.join('\n')
      };
    } else {
      const source = getWGSLKernelBinding('source', activations.get(step.input)!);
      const inputShape = plan.shapes.get(step.input)!;
      switch (step.kind) {
        case 'conv': {
          let weightView = weights.get(step.weights);
          if (!weightView) {
            const upload = createSpatialStatisticsParameterNodes(
              graph,
              `${nodeId}-weights`,
              step.weights
            );
            uploads.push(...upload.nodes);
            weightView = upload.parameters;
            weights.set(step.weights, weightView);
          }
          workgroupSize = SKY_CONVOLUTION_WORKGROUP_SIZE;
          guardIndex = false;
          invocationCount =
            workgroupSize *
            Math.ceil((shape.width * shape.height) / SKY_CONVOLUTION_TILE_SIZE) *
            Math.ceil(shape.channels / SKY_CONVOLUTION_TILE_SIZE);
          kernel = {
            bindings: [source, getWGSLKernelBinding('weights', weightView), writeResult],
            declarations: DILATED_CONVOLUTION_DECLARATIONS,
            constants: {
              WIDTH: shape.width,
              HEIGHT: shape.height,
              INPUT_CHANNELS: inputShape.channels,
              OUTPUT_CHANNELS: shape.channels,
              KERNEL_SIZE: step.kernelSize,
              DILATION: step.dilation
            },
            body: DILATED_CONVOLUTION
          };
          biasNode = createWGSLKernelNode(graph, {
            id: `${nodeId}-bias`,
            operation: id,
            invocationCount: shape.length,
            workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
            bindings: [getWGSLKernelBinding('weights', weightView), writeResult],
            declarations: CONVOLUTION_BIAS_DECLARATIONS,
            constants: {
              PIXEL_COUNT: shape.width * shape.height,
              BIAS_START: step.weights.length - shape.channels
            },
            body: CONVOLUTION_BIAS
          });
          break;
        }
        case 'pool':
        case 'up':
          kernel = {
            bindings: [source, writeResult],
            declarations: POOL_DECLARATIONS,
            constants: {
              INPUT_WIDTH: inputShape.width,
              INPUT_HEIGHT: inputShape.height,
              OUTPUT_WIDTH: shape.width,
              OUTPUT_HEIGHT: shape.height
            },
            body: step.kind === 'pool' ? MAX_POOL : NETWORK_BILINEAR
          };
          break;
        case 'relu':
          kernel = {
            bindings: [source, writeResult],
            body: 'result[resultOffset + index] = max(0.0, source[sourceOffset + index]);'
          };
          break;
        case 'add':
          kernel = {
            bindings: [
              source,
              getWGSLKernelBinding('other', activations.get(step.other)!),
              writeResult
            ],
            body: 'result[resultOffset + index] = source[sourceOffset + index] + other[otherOffset + index];'
          };
          break;
        case 'sigmoid':
          kernel = {
            bindings: [source, writeResult],
            declarations: IS_FINITE_VALUE_WGSL + GET_NAN_WGSL,
            body: NETWORK_SIGMOID
          };
          break;
      }
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        ...kernel,
        id: nodeId,
        operation: id,
        invocationCount,
        workgroupSize,
        guardIndex
      })
    );
    if (biasNode) nodes.push(biasNode);
    activations.set(step.name, destination);
  }
  return {nodes: [...uploads, ...nodes], probability: activations.get(plan.output)!};
}
