// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {getPlatformInfo, Kernel} from '@luma.gl/graph/api';
import {
  WGSLShaderAssembler,
  type fp64,
  type fp64arithmetic,
  type ShaderModule
} from '@luma.gl/shaders';
import {planAnalysisDispatch} from '../../analysis-core/kernels/analysis-dispatch';
import {
  getViewBinding,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  registerCompiledWGSLKernelNodeRecord,
  registerWGSLKernelNodeRecord,
  type WGSLKernelNodeRecord,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** A full workgroup folds cell rows; the same shader serves every batch length. */
export const CELL_ROW_WORKGROUP_SIZE = 256;
/** Prevent uint32 multiplication wrapping in padded multidimensional dispatches. */
const CELL_ROW_MAXIMUM_LINEAR_WORKGROUP_COUNT = 0x1000000;

/** Runtime offsets are derived from the exact bound range and logical component counts. @internal */
export type CellRowKernelBinding = WGSLKernelBinding & {
  /** Components per row; global scratch uses totalLength rather than this chunk's length. */
  components: number;
  scope?: 'chunk' | 'total';
};

/** Reuse the shader for chunks with identical binding shapes. @internal */
export type CellRowKernelSource = {
  source?: string;
  fp64Module?: typeof fp64 | typeof fp64arithmetic;
};

/** Preflight every chunk before allocating the parameter slots. @internal */
export function getCellRowDispatchLayouts<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  chunks: readonly {length: number}[]
): ReturnType<typeof planAnalysisDispatch>[] {
  return chunks.map(chunk =>
    planAnalysisDispatch(
      id,
      Math.max(chunk.length, 1),
      CELL_ROW_WORKGROUP_SIZE,
      graph.device.limits.maxComputeWorkgroupsPerDimension
    )
  );
}

/**
 * Declares a cell-row dispatch with chunk-local workgroups and no pipeline overrides. Slots hold
 * [rowBase, length, totalLength]. Every binding prefix is found from arrayLength, so unaligned
 * subviews do not specialize the source either. The caller preflights views and slot storage.
 * @internal
 */
export function createCellRowKernelNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    /** Stable pipeline label across chunks; defaults to the command node ID. */
    kernelId?: string;
    operation: string;
    variant: string;
    length: number;
    parameters: GraphDataView<'uint32'>;
    bindings: readonly CellRowKernelBinding[];
    declarations?: string;
    body: string;
    /** Preflighted layout when the caller checks all chunks before allocating slots. */
    layout?: ReturnType<typeof planAnalysisDispatch>;
    preparedSource?: CellRowKernelSource;
    /** Standalone S2 opts out of the analysis kernel recorder. */
    recordKernel?: boolean;
  }
): GPUCommandNode<Parameters> {
  const parameterBinding = Object.freeze({
    name: 'chunkParameters',
    view: props.parameters,
    type: 'u32',
    access: 'read'
  } satisfies WGSLKernelBinding);
  const rowBindings = props.bindings.map(({name, view, type, access, components, scope}) =>
    Object.freeze({name, view, type, access, components, scope})
  );
  const bindings = Object.freeze([parameterBinding, ...rowBindings]);
  const {id, preparedSource, declarations, body} = captureConstructionFields(props, [
    'id',
    'preparedSource',
    'declarations',
    'body'
  ]);
  const kernelId = props.kernelId ?? id;
  let source = preparedSource?.source;
  if (source === undefined) {
    source = getCellRowKernelSource(parameterBinding, rowBindings, declarations, body);
    if (preparedSource?.fp64Module) {
      source = new WGSLShaderAssembler().assembleWGSLShader({
        platformInfo: getPlatformInfo(graph.device),
        source,
        // WGSL assembly accepts the published module despite its narrower uniform callback type.
        modules: [preparedSource.fp64Module as ShaderModule],
        defines: {LUMA_FP64_INTEGER_ARITHMETIC: true},
        shaderStage: 'compute',
        computeEntryPoint: 'main',
        scanVertexAttributes: false
      }).source;
    }
    if (preparedSource) preparedSource.source = source;
  }
  const kernelDescription = Object.freeze({
    entryPoint: 'main',
    workgroupSize: Object.freeze([CELL_ROW_WORKGROUP_SIZE, 1, 1] as const),
    bindings: Object.freeze(
      bindings.map((binding, location) =>
        Object.freeze({
          name: binding.name,
          group: 0,
          location,
          type: binding.access === 'read' ? ('read-only-storage' as const) : ('storage' as const)
        })
      )
    ),
    source
  });
  const layout = props.layout
    ? {...props.layout}
    : planAnalysisDispatch(
        props.operation,
        Math.max(props.length, 1),
        CELL_ROW_WORKGROUP_SIZE,
        graph.device.limits.maxComputeWorkgroupsPerDimension
      );
  const kernelRecord: WGSLKernelNodeRecord | undefined =
    props.recordKernel === false
      ? undefined
      : {
          id,
          operation: props.operation,
          variant: props.variant,
          source: kernelDescription.source,
          body,
          ...(!preparedSource ? {declarations} : {}),
          entryPoint: kernelDescription.entryPoint,
          workgroupSize: kernelDescription.workgroupSize,
          workgroups: [layout.x, layout.y, layout.z],
          invocationCount: props.length,
          constants: {},
          bindings: preparedSource
            ? bindings.map(({name, view, type, access}) => ({name, view, type, access}))
            : bindings,
          textures: [],
          indirect: false
        };
  if (kernelRecord) registerWGSLKernelNodeRecord(graph, kernelRecord);
  return {
    type: 'compute',
    id,
    kernel: kernelDescription,
    resources: bindings.map(binding => ({
      buffer: binding.view,
      usage: binding.access === 'read' ? 'storage-read' : 'storage-read-write'
    })),
    workload: {
      operation: props.operation,
      variant: props.variant,
      commandCount: 1,
      maximumInvocationCount: props.length,
      maximumWorkgroupCount: layout.x * layout.y * layout.z
    },
    compile: function compileRecordedKernel({device}) {
      const kernel = new Kernel(device, {
        id: kernelId,
        source: kernelDescription.source,
        shaderLayout: {bindings: [...kernelDescription.bindings]}
      });
      if (kernelRecord) {
        registerCompiledWGSLKernelNodeRecord(graph, kernelRecord, compileRecordedKernel);
      }
      return {
        encode: ({computePass, getBuffer}) =>
          kernel.dispatch(computePass, {
            bindings: Object.fromEntries(
              bindings.map(binding => [binding.name, getViewBinding(binding.view, getBuffer)])
            ),
            ...layout
          }),
        destroy: () => kernel.destroy()
      };
    }
  } satisfies GPUCommandGraphComputeNode<Parameters>;
}

function getCellRowKernelSource(
  parameterBinding: WGSLKernelBinding,
  bindings: readonly CellRowKernelBinding[],
  declarations: string | undefined,
  body: string
): string {
  const storageDeclarations = [parameterBinding, ...bindings]
    .map(
      (binding, location) =>
        `@group(0) @binding(${location}) var<storage, ${binding.access}> ${binding.name}: array<${binding.type}>;`
    )
    .join('\n');
  const offsets = bindings
    .map(
      binding =>
        `let ${binding.name}Offset = arrayLength(&${binding.name}) - ${binding.scope === 'total' ? 'chunkParameters[2]' : 'rowCount'} * ${binding.components}u;`
    )
    .join('\n  ');
  return `${storageDeclarations}
${declarations ?? ''}
@compute @workgroup_size(${CELL_ROW_WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${CELL_ROW_MAXIMUM_LINEAR_WORKGROUP_COUNT}u) { return; }
  let index = workgroupIndex * ${CELL_ROW_WORKGROUP_SIZE}u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount) { return; }
  let chunkParametersOffset = 0u;
  ${offsets}
  ${body}
}`;
}
