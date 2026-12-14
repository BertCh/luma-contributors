// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSinglePackedView as validatePackedView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateGPUStorageBindingByteLength,
  validateCapacity,
  validateMaximumCount,
  validateGraphPorts,
  type GPUGraphPortDescriptor,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateWGSLIdentifier} from '../../analysis-core/kernels/wgsl-identifiers';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  type WGSLKernelProps,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

type PointCloudKernelView =
  | GraphDataView<'float32x3'>
  | GraphDataView<'uint32'>
  | GraphDataView<'float32'>;

/** Properties of one packed point-cloud row kernel. */
export type PointCloudKernelProps = {
  id: string;
  /** Number of logical rows. Each row sees `index` in the WGSL body. */
  length: number;
  /** Read-only packed views; `readName(row)` is declared for each, with `Name` capitalized. */
  inputs: Record<string, PointCloudKernelView>;
  /** Writable packed views; `readName(row)` and `writeName(row, value)` are declared. */
  outputs: Record<string, PointCloudKernelView>;
  /** Shared WGSL helper declarations used by the row body. */
  declarations?: string;
  /** One whole workgroup owns each logical row; the body must synchronize every active lane. */
  cooperative?: {workgroupSize: number; declarations: string};
  /** WGSL statements run per row with `index` and `localInvocationIndex` in scope. */
  body: string;
};

/**
 * Builds the compute nodes of one packed point-cloud row kernel on top of the analysis WGSL kernel
 * builder. Output views must not alias each other; the device rejects overlapping writable bindings. Generates typed `read*` and `write*` accessors over `float32`, `uint32` and
 * `float32x3` views, plus a `safeNormal` helper for finite unit normals.
 */
export function getPointCloudKernelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PointCloudKernelProps & Pick<WGSLKernelProps<Parameters>, 'modules'>
): GPUCommandNode<Parameters>[] {
  validateGraphChunkBindingRanges(graph, props.id, {...props.inputs, ...props.outputs});
  const inputEntries = Object.entries(props.inputs);
  const outputEntries = Object.entries(props.outputs);
  const entries = [...inputEntries, ...outputEntries];
  validateGraphViewsBelongToGraph(
    props.id,
    graph,
    entries.map(([, view]) => view)
  );
  for (const [, view] of entries) {
    validatePackedView(view, ['float32x3', 'uint32', 'float32'], props.id);
  }
  if (!props.length) {
    return [];
  }
  const bindings: WGSLKernelBinding[] = entries.map(([name, view], bindingIndex) => ({
    name,
    view,
    type: view.format === 'uint32' ? 'u32' : 'f32',
    access: bindingIndex >= inputEntries.length ? 'read_write' : 'read'
  }));
  const workgroupSize = props.cooperative?.workgroupSize;
  if (workgroupSize !== undefined) {
    validateRequirement(
      props.id,
      Number.isInteger(workgroupSize) &&
        workgroupSize >= 2 &&
        (workgroupSize & (workgroupSize - 1)) === 0 &&
        workgroupSize <= graph.device.limits.maxComputeInvocationsPerWorkgroup,
      `cooperative workgroupSize must be a power of two in [2, ${graph.device.limits.maxComputeInvocationsPerWorkgroup}]`
    );
    // Cooperative rows dispatch one workgroup each; the invocation count must stay a uint32.
    validateMaximumCount(
      props.id,
      'cooperative rows x workgroupSize',
      props.length * workgroupSize,
      0xffffffff
    );
  }
  const declarations = `${getPointCloudKernelDeclarations(props)}
${props.declarations ?? ''}
${props.cooperative?.declarations ?? ''}
fn runPointCloudRow(index: u32, localInvocationIndex: u32) {
  ${props.body}
}`;
  return [
    createWGSLKernelNode(graph, {
      id: props.id,
      operation: 'GPUPointCloud',
      bindings,
      // A cooperative row owns a whole workgroup, so the workgroup index is the row index.
      invocationCount: workgroupSize ? props.length * workgroupSize : props.length,
      ...(workgroupSize ? {workgroupSize, guardIndex: false} : {}),
      declarations,
      modules: props.modules,
      body: workgroupSize
        ? `if (workgroupIndex >= ${props.length}u) { return; }
  runPointCloudRow(workgroupIndex, localInvocationIndex);`
        : 'runPointCloudRow(index, localInvocationIndex);'
    })
  ];
}

/** Shared typed accessors and finite normal helper for packed and chunked point-cloud kernels. */
export function getPointCloudKernelDeclarations(
  props: Pick<PointCloudKernelProps, 'inputs' | 'outputs'>,
  offsets?: Readonly<Record<string, string>>
): string {
  const inputEntries = Object.entries(props.inputs);
  const entries = [...inputEntries, ...Object.entries(props.outputs)];
  const accessors = entries
    .map(([name, view], bindingIndex) => {
      validateWGSLIdentifier('pointcloud', 'binding', name);
      const isOutput = bindingIndex >= inputEntries.length;
      const scalar = view.format === 'uint32' ? 'u32' : 'f32';
      const isVector = view.format === 'float32x3';
      const valueType = isVector ? 'vec3f' : scalar;
      const address = `${offsets?.[name] ?? `${name}Offset`} + row * ${isVector ? 3 : 1}u`;
      const title = name[0].toUpperCase() + name.slice(1);
      const read = isVector
        ? `vec3f(${name}[offset], ${name}[offset + 1u], ${name}[offset + 2u])`
        : `${name}[offset]`;
      const write = isVector
        ? `${name}[offset] = value.x; ${name}[offset + 1u] = value.y; ${name}[offset + 2u] = value.z;`
        : `${name}[offset] = value;`;
      return `fn read${title}(row: u32) -> ${valueType} { let offset = ${address}; return ${read}; }
${isOutput ? `fn write${title}(row: u32, value: ${valueType}) { let offset = ${address}; ${write} }` : ''}`;
    })
    .join('\n');
  return `${accessors}
${SCALED_QUOTIENT_WGSL}
fn getPointCloudQuotient2(value: vec2f, divisor: f32) -> vec2f {
  return vec2f(getScaledQuotient(value.x, divisor, 1.0, 0), getScaledQuotient(value.y, divisor, 1.0, 0));
}
fn getPointCloudQuotient3(value: vec3f, divisor: f32) -> vec3f {
  return vec3f(getScaledQuotient(value.x, divisor, 1.0, 0), getScaledQuotient(value.y, divisor, 1.0, 0), getScaledQuotient(value.z, divisor, 1.0, 0));
}
fn safeNormal(value: vec3f) -> vec3f {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale > 0.0) || scale > 3.402823e38) { return vec3f(0.0); }
  let scaled = getPointCloudQuotient3(value, scale);
  let magnitude = length(scaled);
  if (!(magnitude > 0.0)) { return vec3f(0.0); }
  return scaled / magnitude;
}
`;
}

type PointCloudNamedViews = Readonly<Record<string, GraphDataView | undefined>>;
type PointCloudDispatchViews = {inputs?: PointCloudNamedViews; outputs: PointCloudNamedViews};

/** Check logical ranges across all chunks, including aliases of the same native buffer.
 * Read-only inputs may overlap each other. Index the disjoint outputs once so each input
 * needs at most one binary search, even when all chunks share one allocation.
 */
export function validatePointCloudLogicalViews(
  id: string,
  outputs: PointCloudNamedViews,
  inputs: Iterable<readonly [string, GraphDataView | undefined]> = []
): void {
  type Range = {name: string; start: number; end: number};
  const rangesByBuffer = new Map<object, Range[]>();
  const endOffset = (view: GraphDataView) =>
    view.byteOffset + (view.length - 1) * view.byteStride + view.rowByteLength;
  for (const [name, view] of Object.entries(outputs)) {
    if (!view?.length) continue;
    const buffer = getGraphViewPhysicalBufferIdentity(view);
    const ranges = rangesByBuffer.get(buffer) ?? [];
    ranges.push({name, start: view.byteOffset, end: endOffset(view)});
    rangesByBuffer.set(buffer, ranges);
  }
  for (const ranges of rangesByBuffer.values()) {
    ranges.sort((first, second) => first.start - second.start);
    for (let index = 1; index < ranges.length; index++) {
      const previous = ranges[index - 1];
      const current = ranges[index];
      validateRequirement(
        id,
        previous.end <= current.start,
        `${previous.name} and ${current.name} logical byte ranges must not overlap`
      );
    }
  }
  for (const [name, view] of inputs) {
    if (!view?.length) continue;
    const ranges = rangesByBuffer.get(getGraphViewPhysicalBufferIdentity(view));
    if (!ranges) continue;
    // Find the first output ending after the input begins. Earlier outputs cannot overlap.
    let lower = 0;
    let upper = ranges.length;
    while (lower < upper) {
      const middle = Math.floor((lower + upper) / 2);
      if (ranges[middle].end <= view.byteOffset) lower = middle + 1;
      else upper = middle;
    }
    const output = ranges[lower];
    if (output && output.start < endOffset(view)) {
      const input = `input ${name}`;
      const pair =
        output.start <= view.byteOffset
          ? `${output.name} and ${input}`
          : `${input} and ${output.name}`;
      validateRequirement(id, false, `${pair} logical byte ranges must not overlap`);
    }
  }
}

/** Construction-time packed-view contract, with actual co-bound read/write groups. */
export function validatePointCloudPackedViews(
  id: string,
  inputs: PointCloudNamedViews,
  outputs: PointCloudNamedViews,
  dispatches: readonly PointCloudDispatchViews[] = [{inputs, outputs}],
  descriptors?: Readonly<Record<string, GPUGraphPortDescriptor>>
): void {
  if (descriptors) validateGraphPorts(id, {...inputs, ...outputs}, descriptors);
  for (const [name, view] of Object.entries({...inputs, ...outputs})) {
    if (view)
      validateSinglePackedView(
        view,
        descriptors?.[name]?.formats ?? ['float32x3', 'uint32', 'float32'],
        `${id} ${name}`
      );
  }
  validatePointCloudLogicalViews(id, outputs, Object.entries(inputs));
  for (const dispatch of dispatches) {
    const writableViews = Object.fromEntries(
      Object.entries(dispatch.outputs).filter(([, view]) => view && view.length > 0)
    );
    if (!Object.keys(writableViews).length) continue;
    validateDisjointWritableViews(id, writableViews);
    // WebGPU usage scopes forbid a physical buffer being both read-only and writable storage,
    // even when its binding ranges do not intersect. Writable bindings may share disjoint ranges.
    const writableBuffers = new Set(
      Object.values(writableViews).map(view => getGraphViewPhysicalBufferIdentity(view!))
    );
    for (const [name, input] of Object.entries(dispatch.inputs ?? {})) {
      if (input)
        validateRequirement(
          id,
          !writableBuffers.has(getGraphViewPhysicalBufferIdentity(input)),
          `input ${name} and writable outputs must not share a physical storage buffer in one dispatch`
        );
    }
  }
}

/** Preflight every derived scratch binding before a contributor declares resources or nodes. */
export function validatePointCloudScratchBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  byteLengths: Readonly<Record<string, number>>
): void {
  for (const [name, byteLength] of Object.entries(byteLengths)) {
    validateCapacity(
      id,
      `${name} allocation byteLength`,
      Math.max(byteLength, 4),
      0,
      graph.device.limits.maxBufferSize
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      Math.max(byteLength, 4),
      'reduce the row count or grid dimensions'
    );
  }
}
