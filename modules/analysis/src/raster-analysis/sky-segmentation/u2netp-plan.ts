// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSkyDispatch, validateSkyScratch, type SkyRasterGrid} from './sky-raster-validation';
import {readSkyWeightFile} from './u2netp-safetensors';

export const SKY_CONVOLUTION_TILE_SIZE = 8;
export const SKY_CONVOLUTION_WORKGROUP_SIZE = SKY_CONVOLUTION_TILE_SIZE ** 2;
// Centered convolution computes signed coordinates before rejecting samples outside the grid.
const MAXIMUM_SIGNED_SHADER_COORDINATE = 0x7fffffff;

export type SkyTensor = {
  width: number;
  height: number;
  channels: number;
  length: number;
};

type SkyConvolution = {
  kind: 'conv';
  input: string;
  kernelSize: number;
  dilation: number;
  weights: Float32Array;
};

type SkyTensorOperation =
  | SkyConvolution
  | {kind: 'relu' | 'pool' | 'sigmoid' | 'up'; input: string}
  | {kind: 'add'; input: string; other: string}
  | {kind: 'cat'; inputs: string[]};

export type SkyNetworkStep = SkyTensorOperation & {name: string; shape: SkyTensor};

export function resolveU2NetP(
  id: string,
  device: Device,
  modelGrid: SkyRasterGrid,
  bytes: ArrayBuffer | Uint8Array,
  fixedNodeBudget: number
) {
  const {input, output, operations, tensors} = readSkyWeightFile(id, bytes);
  const {width, height} = modelGrid;
  const tensorShape = (name: string, shape: Omit<SkyTensor, 'length'>): SkyTensor => {
    const length = shape.width * shape.height * shape.channels;
    validateSkyScratch(id, device, name, length);
    return {...shape, length};
  };
  const shapes = new Map<string, SkyTensor>([
    [input, tensorShape('model input', {width, height, channels: 3})]
  ]);
  const steps: SkyNetworkStep[] = [];
  const preparedWeights = new Map<string, Float32Array>();
  const {maxStorageBuffersPerShaderStage} = device.limits;
  // The program length is already a lower bound on GPU commands. Reject before decoding weights.
  validateCommandNodeBudget(id, operations.length + fixedNodeBudget);
  for (const [operationIndex, record] of operations.entries()) {
    const path = `weights program[${operationIndex}]`;
    validateRequirement(
      id,
      Array.isArray(record) && typeof record[1] === 'string' && record[1].length > 0,
      `${path} must contain an operation and a nonempty destination name`
    );
    const [kind, name, source, argument, dilation, padding] = record;
    validateRequirement(id, !shapes.has(name), `${path} destination must be a unique tensor name`);
    function requireSource(key: unknown) {
      const shape = typeof key === 'string' ? shapes.get(key) : undefined;
      validateRequirement(
        id,
        shape !== undefined,
        `${path} source must name an earlier tensor; received ${String(key)}`
      );
      return shape;
    }
    let dimensions: Omit<SkyTensor, 'length'>;
    let operation: SkyTensorOperation;
    if (kind === 'cat') {
      validateRequirement(
        id,
        record.length === 3 && Array.isArray(source) && source.length >= 2,
        `${path} cat must supply at least two source tensors`
      );
      validateMaximumCount(
        id,
        `${path} storage bindings`,
        source.length + 1,
        maxStorageBuffersPerShaderStage,
        'device.limits.maxStorageBuffersPerShaderStage'
      );
      const inputs = source.map(requireSource);
      const first = inputs[0];
      validateRequirement(
        id,
        inputs.every(shape => shape.width === first.width && shape.height === first.height),
        `${path} cat sources must have matching width and height`
      );
      dimensions = {...first, channels: inputs.reduce((count, shape) => count + shape.channels, 0)};
      operation = {kind, inputs: source};
    } else {
      validateRequirement(
        id,
        typeof source === 'string',
        `${path} source must name an earlier tensor`
      );
      const first = requireSource(source);
      dimensions = first;
      switch (kind) {
        case 'conv': {
          validateRequirement(
            id,
            record.length === 6 && typeof argument === 'string',
            `${path} conv must supply a weight prefix, dilation and padding`
          );
          const kernel = tensors.get(`${argument}.w`);
          const bias = tensors.get(`${argument}.b`);
          validateRequirement(
            id,
            kernel !== undefined && bias !== undefined,
            `${path} conv must have tensors ${argument}.w and ${argument}.b`
          );
          const [channels, inputChannels, kernelHeight, kernelWidth] = kernel.shape;
          validateRequirement(
            id,
            kernel.shape.length === 4 &&
              inputChannels === first.channels &&
              (kernelHeight === 1 || kernelHeight === 3) &&
              kernelWidth === kernelHeight &&
              bias.shape.length === 1 &&
              bias.shape[0] === channels,
            `${path} conv requires OIHW square 1 or 3 taps, matching input channels and one bias per output channel`
          );
          validateCapacity(
            id,
            `${path} dilation`,
            dilation,
            1,
            Math.floor((MAXIMUM_SIGNED_SHADER_COORDINATE - Math.max(first.width, first.height)) / 2)
          );
          validateRequirement(
            id,
            padding === (kernelWidth === 1 ? 0 : dilation),
            `${path} padding must center the dilated kernel`
          );
          dimensions = {...first, channels};
          const tileCount =
            Math.ceil((first.width * first.height) / SKY_CONVOLUTION_TILE_SIZE) *
            Math.ceil(channels / SKY_CONVOLUTION_TILE_SIZE);
          validateMaximumCount(
            id,
            `${path} tile invocations`,
            tileCount * SKY_CONVOLUTION_WORKGROUP_SIZE,
            0xffffffff,
            'uint32 shader indexing'
          );
          validateSkyDispatch(id, device, path, tileCount);
          const kernelLength = channels * inputChannels * kernelWidth * kernelHeight;
          validateSkyScratch(id, device, `${path} weights and bias`, kernelLength + channels);
          let weights = preparedWeights.get(argument);
          if (!weights) {
            weights = new Float32Array(kernelLength + channels);
            for (let index = 0; index < weights.length; index++) {
              const value =
                index < kernelLength ? kernel.read(index) : bias.read(index - kernelLength);
              validateRequirement(
                id,
                Number.isFinite(value),
                `${path} weights and bias must contain only finite values`
              );
              weights[index] = value;
            }
            preparedWeights.set(argument, weights);
          }
          operation = {kind, input: source, kernelSize: kernelWidth, dilation, weights};
          break;
        }
        case 'pool':
          validateRequirement(
            id,
            record.length === 3 && first.width >= 2 && first.height >= 2,
            `${path} pool requires one tensor with width and height at least 2`
          );
          dimensions = {
            ...first,
            width: Math.floor(first.width / 2),
            height: Math.floor(first.height / 2)
          };
          operation = {kind, input: source};
          break;
        case 'up':
        case 'add': {
          validateRequirement(
            id,
            record.length === 4 && typeof argument === 'string',
            `${path} ${kind} must supply a second tensor name`
          );
          const second = requireSource(argument);
          if (kind === 'up') {
            dimensions = {...first, width: second.width, height: second.height};
            operation = {kind, input: source};
          } else {
            validateRequirement(
              id,
              first.width === second.width &&
                first.height === second.height &&
                first.channels === second.channels,
              `${path} add requires identical tensor shapes`
            );
            operation = {kind, input: source, other: argument};
          }
          break;
        }
        case 'relu':
        case 'sigmoid':
          validateRequirement(
            id,
            record.length === 3,
            `${path} ${kind} requires one source tensor`
          );
          operation = {kind, input: source};
          break;
        default:
          validateRequirement(
            id,
            false,
            `${path} operation must be conv, relu, pool, up, cat, add or sigmoid`
          );
          return undefined as never;
      }
    }
    const shape = tensorShape(`${path} activation`, dimensions);
    shapes.set(name, shape);
    steps.push({...operation, name, shape});
  }
  const final = steps[steps.length - 1];
  validateRequirement(
    id,
    final.name === output &&
      final.kind === 'sigmoid' &&
      final.shape.channels === 1 &&
      final.shape.width === width &&
      final.shape.height === height,
    'weights.__metadata__.output must be the final one-channel sigmoid at modelSize'
  );
  // Every convolution contributes a dot-product pass and an in-place bias pass.
  const biasNodeCount = steps.filter(step => step.kind === 'conv').length;
  const commandNodeCount = steps.length + biasNodeCount + preparedWeights.size;
  validateCommandNodeBudget(id, commandNodeCount + fixedNodeBudget);
  return {input, output, steps, shapes, commandNodeCount};
}

export type SkyNetworkPlan = ReturnType<typeof resolveU2NetP>;
