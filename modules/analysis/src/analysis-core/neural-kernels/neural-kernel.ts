// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';

/** Leaves room in uint32 indexing for the aligned binding prefix and a final partial tile. */
export const NEURAL_MAXIMUM_WORD_COUNT = 0xffffffff - 256;
export const NEURAL_WORKGROUP_SIZE = 64;

/** Scale rounded neural tensor values by 2^-exponent before subsequent products or sums. */
export const NEURAL_POWER_OF_TWO_SCALE_WGSL = /* wgsl */ `
fn shrinkNeuralValue(value: f32, exponent: i32) -> f32 {
  if (exponent == 0) { return value; }
  // Adjust normal exponent bits to keep the scaling separate from later reassociation.
  let bits = bitcast<u32>(value);
  let biasedExponent = i32((bits >> 23u) & 255u);
  let scaledExponent = biasedExponent - exponent;
  if (biasedExponent > 0 && biasedExponent < 255 && scaledExponent > 0 && scaledExponent < 255) {
    return bitcast<f32>((bits & 0x807fffffu) | (u32(scaledExponent) << 23u));
  }
  return ldexp(value, -exponent);
}
`;

export type NeuralFloatView = GraphDataView<'float32'>;

export type GPUNeuralKernelOutput = {
  /** Packed, exact-size output. */
  values: NeuralFloatView;
  /** A single uint32. One means all published result elements are finite for this submission. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUNeuralKernelProps = {
  id?: string;
  /** Device that will execute the command graph. Used to preflight limits at construction. */
  device: Device;
  output: GPUNeuralKernelOutput;
};

type NeuralBinding = ReturnType<typeof getWGSLKernelBinding> & {port: string};
type NeuralShader = Pick<
  Parameters<typeof createWGSLKernelNode>[1],
  'body' | 'declarations' | 'guardIndex' | 'modules' | 'variant'
>;

type NeuralNodeProducer = {
  getCommandNodes<GraphParameters>(
    graph: GPUCommandGraph<GraphParameters>
  ): readonly GPUCommandNode<GraphParameters>[];
};

export type NeuralKernelPlan = {
  bindings: readonly NeuralBinding[];
  invocationCount: number;
  workgroupStorageBytes?: number;
} & (
  | NeuralShader
  | {
      createProducer: (result: NeuralFloatView) => NeuralNodeProducer;
      workgroupSize: readonly [number, number];
      computeNodeCount?: number;
      bindingCount?: number;
    }
);

export function neuralElementCount(id: string, name: string, ...dimensions: number[]): number {
  const count = dimensions.reduce((product, dimension) => product * dimension, 1);
  validateCapacity(id, name, count, 1, NEURAL_MAXIMUM_WORD_COUNT);
  return count;
}

export function neuralBinding(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number,
  access: 'read' | 'read_write' = 'read',
  bindingName = name.split('.').at(-1)!
): NeuralBinding {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  // The graph kernel builder derives WGSL element types and binding offsets from packed views.
  return {...getWGSLKernelBinding(bindingName, view, access), port: name};
}

function validateNeuralDispatch(
  device: Device,
  id: string,
  invocationCount: number,
  workgroupSize: readonly [number, number],
  workgroupStorageBytes: number,
  bindings: number
): void {
  const [width, height] = workgroupSize;
  const {limits} = device;
  validateMaximumCount(id, 'workgroupSize.x', width, limits.maxComputeWorkgroupSizeX);
  validateMaximumCount(id, 'workgroupSize.y', height, limits.maxComputeWorkgroupSizeY);
  validateMaximumCount(id, 'workgroupSize.z', 1, limits.maxComputeWorkgroupSizeZ);
  validateMaximumCount(
    id,
    'workgroupSize invocation count',
    width * height,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'workgroup storage bytes',
    workgroupStorageBytes,
    limits.maxComputeWorkgroupStorageSize
  );
  validateMaximumCount(id, 'dispatch invocation count', invocationCount, NEURAL_MAXIMUM_WORD_COUNT);
  validateMaximumCount(
    id,
    'dispatch workgroup count',
    Math.ceil(invocationCount / (width * height)),
    Math.min(Number.MAX_SAFE_INTEGER, limits.maxComputeWorkgroupsPerDimension ** 3)
  );
  validateMaximumCount(
    id,
    'storage buffer count',
    bindings,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
  validateMaximumCount(id, 'bindings per bind group', bindings, limits.maxBindingsPerBindGroup);
}

/** Shares neural tensor preflight and the finite-result certificate across the kernel set. */
export class NeuralKernel implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly plan: NeuralKernelPlan;
  private readonly producer?: NeuralNodeProducer;
  private readonly complete: GraphDataView<'uint32'>;
  private readonly views: Readonly<Record<string, GraphDataView>>;
  private readonly resultBindings: readonly NeuralBinding[];
  private readonly outputLength: number;

  constructor(
    id: string,
    device: Device,
    output: GPUNeuralKernelOutput,
    outputLength: number,
    plan: NeuralKernelPlan
  ) {
    validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
    validateRequirement(id, Boolean(output), 'output must supply values and status.complete');
    const {values, status} = captureConstructionFields(output, ['values', 'status']);
    validateRequirement(
      id,
      Boolean(status) && (typeof status === 'object' || typeof status === 'function'),
      'output.status must supply complete'
    );
    const {complete} = captureWritableStatusFields(id, status, ['complete']);
    const result = neuralBinding(
      id,
      'output.values',
      values,
      'float32',
      outputLength,
      'read_write'
    );
    neuralBinding(id, 'output.status.complete', complete, 'uint32', 1, 'read_write');

    const bindings = [...plan.bindings, result];
    const inputs = Object.fromEntries(
      bindings.filter(binding => binding.access === 'read').map(({port, view}) => [port, view])
    );
    const outputBindings = bindings.filter(binding => binding.access === 'read_write');
    const outputs = {
      'output.status.complete': complete,
      ...Object.fromEntries(outputBindings.map(({port, view}) => [port, view]))
    };

    // A graph tracks hazards by buffer, so separate write ports require distinct buffers.
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    for (const {port, view} of outputBindings) {
      const otherOutputs = Object.fromEntries(
        Object.entries(outputs).filter(([otherName]) => otherName !== port)
      );
      validateGraphOutputsDisjointFromInputs(id, {[port]: view}, otherOutputs);
    }

    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
      const prefixByteLength = getViewElementOffset(view) * 4;
      const alignedByteOffset = view.byteOffset - prefixByteLength;
      const byteLength = prefixByteLength + view.length * 4;
      validateRequirement(
        id,
        alignedByteOffset % device.limits.minStorageBufferOffsetAlignment === 0,
        `${name} binding offset must be a multiple of ${device.limits.minStorageBufferOffsetAlignment}`
      );
      validateMaximumCount(
        id,
        `${name} binding end`,
        alignedByteOffset + byteLength,
        view.buffer.byteLength
      );
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(device, id, name, byteLength, 'reduce the tensor shape');
    }

    validateNeuralDispatch(
      device,
      id,
      plan.invocationCount,
      'createProducer' in plan ? plan.workgroupSize : [NEURAL_WORKGROUP_SIZE, 1],
      plan.workgroupStorageBytes ?? 0,
      'createProducer' in plan ? (plan.bindingCount ?? bindings.length) : bindings.length
    );
    validateNeuralDispatch(
      device,
      id,
      outputLength,
      [NEURAL_WORKGROUP_SIZE, 1],
      0,
      outputBindings.length + 1
    );
    this.id = id;
    this.estimatedCommandNodeCount =
      2 + ('createProducer' in plan ? (plan.computeNodeCount ?? 1) : 1);
    this.device = device;
    this.plan = {...plan, bindings};
    this.producer = 'createProducer' in plan ? plan.createProducer(values) : undefined;
    this.complete = complete;
    this.views = {...inputs, ...outputs};
    this.resultBindings = outputBindings;
    this.outputLength = outputLength;
  }

  getCommandNodes<GraphParameters>(
    graph: GPUCommandGraph<GraphParameters>
  ): readonly GPUCommandNode<GraphParameters>[] {
    const {id, plan, complete} = this;
    validateRequirement(id, graph.device === this.device, 'graph.device must match device');
    validateGraphChunkBindingRanges(graph, id, this.views);
    const initialize = createFillNode(graph, {
      id: `${id}-initialize-status`,
      operation: id,
      view: complete,
      type: 'u32',
      value: '1u'
    });
    const compute =
      'createProducer' in plan
        ? this.producer!.getCommandNodes(graph)
        : [
            createWGSLKernelNode(graph, {
              ...plan,
              id: `${id}-compute`,
              operation: id,
              workgroupSize: NEURAL_WORKGROUP_SIZE
            })
          ];
    const publish = createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: id,
      invocationCount: this.outputLength,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      bindings: [
        ...this.resultBindings.map(({name, view}) => getWGSLKernelBinding(name, view)),
        getWGSLKernelBinding('complete', complete, 'atomic')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: `
  if (${this.resultBindings.map(({name}) => `!isFiniteValue(${name}[${name}Offset + index])`).join(' || ')}) {
    atomicAnd(&complete[completeOffset], 0u);
  }`
    });
    return [initialize, ...compute, publish];
  }
}
