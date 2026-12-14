// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Device} from '@luma.gl/core/api';
import {
  createTransientView,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUElementwise, GPUMatMul, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGraphViewsBelongToGraph} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';

type Format = 'float32' | 'uint32';
export type MobileSAMTensor<Scalar extends Format = 'float32'> = {
  name: string;
  length: number;
  format: Scalar;
};

type Tensor = MobileSAMTensor<Format>;
type Bindings = Record<string, Tensor>;
type WeightPacking = 'raw' | 'transpose' | 'batchnorm-bias';

export type MobileSAMWeight = {
  name: string;
  shape: readonly number[];
  group: string;
  offset: number;
  length: number;
  packing: WeightPacking;
  batchNorm?: string;
};

type KernelStep = {
  kind: 'kernel';
  name: string;
  reads: Bindings;
  writes: Bindings;
  count: number;
  body: string;
  declarations?: string;
  constants?: Record<string, number>;
  workgroupSize?: number;
};
type MultiplyStep = {
  kind: 'multiply';
  input: MobileSAMTensor;
  result: MobileSAMTensor;
  weight: MobileSAMWeight;
  rows: number;
  inner: number;
  columns: number;
};
type ReductionStep = {
  kind: 'reduce';
  name: string;
  input: MobileSAMTensor<'uint32'>;
  result: MobileSAMTensor<'uint32'>;
};

type AddStep = {
  kind: 'add';
  name: string;
  input: MobileSAMTensor;
  residual: MobileSAMTensor;
  result: MobileSAMTensor;
};

type ProgramStep = KernelStep | MultiplyStep | ReductionStep | AddStep;

function getWeightGroup(name: string) {
  const fields = name.split('.');
  if (fields[0] === 'image_encoder')
    return fields[1] === 'layers' ? fields.slice(0, 3).join('.') : fields.slice(0, 2).join('.');
  if (fields[0] === 'mask_decoder' && fields[1] === 'transformer')
    return fields[2] === 'layers' ? fields.slice(0, 4).join('.') : 'mask_decoder.transformer.final';
  return fields[0];
}

/** A shape-only plan shared by device preflight, graph lowering, and checkpoint packing. */
export class MobileSAMProgram {
  readonly steps: ProgramStep[] = [];
  readonly scratch: Tensor[] = [];
  readonly constantWords = new Map<string, Uint32Array>();
  readonly weights = new Map<string, MobileSAMWeight>();
  readonly weightGroups = new Map<string, MobileSAMTensor>();

  weight(
    name: string,
    shape: readonly number[],
    packing: WeightPacking = 'raw',
    batchNorm?: string
  ) {
    const existing = this.weights.get(name);
    if (existing) return existing;
    const group = getWeightGroup(name);
    const tensor = this.weightGroups.get(group) ?? {
      name: `weights.${group}`,
      length: 0,
      format: 'float32'
    };
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    const weight = {name, shape, packing, batchNorm, group, offset: tensor.length, length};
    tensor.length += length;
    this.weightGroups.set(group, tensor);
    this.weights.set(name, weight);
    return weight;
  }

  weightTensor(weight: MobileSAMWeight) {
    return this.weightGroups.get(weight.group)!;
  }

  allocate<Scalar extends Format>(
    name: string,
    length: number,
    format: Scalar
  ): MobileSAMTensor<Scalar> {
    const tensor = {name, length, format};
    this.scratch.push(tensor);
    return tensor;
  }

  kernel(
    name: string,
    reads: Bindings,
    writes: Bindings,
    count: number,
    body: string,
    options: Pick<KernelStep, 'declarations' | 'constants' | 'workgroupSize'> = {}
  ) {
    this.steps.push({kind: 'kernel', name, reads, writes, count, body, ...options});
  }

  uploadWords(name: string, words: Uint32Array) {
    this.constantWords.set(name, words);
    return this.allocate(name, words.length, 'uint32');
  }

  add(name: string, input: MobileSAMTensor, residual: MobileSAMTensor) {
    const result = this.allocate(name, input.length, 'float32');
    this.steps.push({kind: 'add', name, input, residual, result});
    return result;
  }

  multiply(
    input: MobileSAMTensor,
    weight: MobileSAMWeight,
    rows: number,
    inner: number,
    columns: number,
    result?: MobileSAMTensor
  ) {
    const destination = result ?? this.allocate(`${weight.name}-matmul`, rows * columns, 'float32');
    this.steps.push({kind: 'multiply', input, result: destination, weight, rows, inner, columns});
    return destination;
  }

  reduce(name: string, input: MobileSAMTensor<'uint32'>) {
    const result = this.allocate(name, 1, 'uint32');
    this.steps.push({kind: 'reduce', name, input, result});
    return result;
  }

  get estimatedCommandNodeCount() {
    // One packed MatMul emits a tiled dispatch. Reserve one additional upstream command.
    // One packed reduction has at most four levels with any uint32-indexable row count.
    return this.steps.reduce(
      (total, step) => total + (step.kind === 'reduce' ? 4 : step.kind === 'multiply' ? 2 : 1),
      this.constantWords.size
    );
  }
}

export function mobileSAMPort<Scalar extends Format>(
  name: string,
  length: number,
  format: Scalar
): MobileSAMTensor<Scalar> {
  return {name, length, format};
}

export type MobileSAMBindings = Record<string, GraphDataView<Format>>;

export function preflightMobileSAMProgram(
  id: string,
  device: Device,
  program: MobileSAMProgram,
  views: MobileSAMBindings
) {
  validateCommandNodeBudget(id, program.estimatedCommandNodeCount);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const {limits} = device;
  // MatMul uses a 16×16 tile. The portable reduction declares three 256-word arrays.
  validateMaximumCount(
    id,
    'device workgroup invocations',
    256,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  validateMaximumCount(
    id,
    'device workgroup size X',
    256,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'device workgroup size Y',
    16,
    limits.maxComputeWorkgroupSizeY,
    'maxComputeWorkgroupSizeY'
  );
  validateMaximumCount(
    id,
    'device workgroup storage bytes',
    3072,
    limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  for (const tensor of [...program.scratch, ...program.weightGroups.values()]) {
    validateMaximumCount(
      id,
      `${tensor.name} byteLength`,
      tensor.length * 4,
      limits.maxBufferSize,
      'maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      device,
      id,
      tensor.name,
      tensor.length * 4,
      'reduce configuration dimensions'
    );
  }
  for (const [name, view] of Object.entries(views)) {
    validateMaximumCount(
      id,
      `${name} buffer byteLength`,
      view.buffer.byteLength,
      limits.maxBufferSize,
      'maxBufferSize'
    );
    // The public offset uses the same aligned prefix as luma.gl's graph binding helper.
    const prefixByteLength = getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      prefixByteLength + view.length * view.rowByteLength,
      'supply a smaller packed view'
    );
  }
  const maximumDimension = limits.maxComputeWorkgroupsPerDimension;
  for (const step of program.steps) {
    if (step.kind === 'kernel') {
      const bindingCount = Object.keys(step.reads).length + Object.keys(step.writes).length;
      validateMaximumCount(
        id,
        `${step.name} storage binding count`,
        bindingCount,
        limits.maxStorageBuffersPerShaderStage,
        'maxStorageBuffersPerShaderStage'
      );
      validateMaximumCount(id, `${step.name} dispatch invocations`, step.count, 0xffffffff);
      validateMaximumCount(
        id,
        `${step.name} dispatch workgroups`,
        Math.ceil(step.count / (step.workgroupSize ?? 64)),
        maximumDimension ** 3,
        'maxComputeWorkgroupsPerDimension cubed'
      );
    } else if (step.kind === 'multiply') {
      validateMaximumCount(
        id,
        `${step.weight.name} MatMul tile count`,
        Math.ceil(step.rows / 16) * Math.ceil(step.columns / 16),
        maximumDimension ** 3,
        'maxComputeWorkgroupsPerDimension cubed'
      );
    } else if (step.kind === 'add') {
      validateMaximumCount(
        id,
        `${step.name} dispatch workgroups`,
        Math.ceil(step.result.length / 256),
        maximumDimension ** 3,
        'maxComputeWorkgroupsPerDimension cubed'
      );
    }
  }
}

export function getMobileSAMCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  device: Device,
  program: MobileSAMProgram,
  views: MobileSAMBindings
): readonly GPUCommandNode<Parameters>[] {
  validateRequirement(
    id,
    graph.device === device,
    'graph.device must match the construction device'
  );
  validateGraphViewsBelongToGraph(id, graph, Object.values(views));
  validateGraphChunkBindingRanges(graph, id, views);
  const resident = new Map(Object.entries(views));
  const uploads: GPUCommandNode<Parameters>[] = [];
  const resolve = <Scalar extends Format>(tensor: MobileSAMTensor<Scalar>) =>
    resident.get(tensor.name) as GraphDataView<Scalar>;
  for (const tensor of program.scratch) {
    const words = program.constantWords.get(tensor.name);
    if (words) {
      const {parameters, nodes} = createSpatialStatisticsParameterNodes(
        graph,
        `${id}-${tensor.name}`,
        words
      );
      resident.set(tensor.name, parameters);
      uploads.push(...nodes);
      continue;
    }
    resident.set(
      tensor.name,
      createTransientView(graph, `${id}-${tensor.name}`, tensor.format, tensor.length)
    );
  }
  return [
    ...uploads,
    ...program.steps.flatMap(step => {
      if (step.kind === 'multiply') {
        const {weight, input, result, rows, inner, columns} = step;
        const group = resolve(program.weightTensor(weight));
        const matrix = graph.createDataView(group.buffer, {
          format: 'float32',
          length: weight.length,
          byteOffset: group.byteOffset + weight.offset * 4
        });
        return [
          ...new GPUMatMul({
            id: `${id}-${step.result.name}-matmul`,
            left: resolve(input),
            right: matrix,
            output: resolve(result),
            m: rows,
            k: inner,
            n: columns
          }).getCommandNodes(graph)
        ];
      }
      if (step.kind === 'reduce') {
        return [
          ...new GPUReduction({
            id: `${id}-${step.name}`,
            operation: 'max',
            input: resolve(step.input),
            output: resolve(step.result)
          }).getCommandNodes(graph)
        ];
      }
      if (step.kind === 'add') {
        return [
          ...new GPUElementwise({
            id: `${id}-${step.name}`,
            operation: 'add',
            input: resolve(step.input),
            inputB: resolve(step.residual),
            output: resolve(step.result)
          }).getCommandNodes(graph)
        ];
      }
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-${step.name}`,
          operation: 'image-segment-anything',
          bindings: [
            ...Object.entries(step.reads).map(([name, tensor]) =>
              rasterBinding(name, resolve(tensor))
            ),
            ...Object.entries(step.writes).map(([name, tensor]) =>
              rasterBinding(name, resolve(tensor), true)
            )
          ],
          invocationCount: step.count,
          body: step.body,
          declarations: step.declarations,
          constants: step.constants,
          workgroupSize: step.workgroupSize ?? 64,
          guardIndex: step.workgroupSize === undefined
        })
      ];
    })
  ];
}
