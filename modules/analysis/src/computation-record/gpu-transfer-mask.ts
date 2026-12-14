// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import type {Binding} from '@luma.gl/core/api';
import {Kernel} from '@luma.gl/graph/api';
import {
  planAnalysisDispatch,
  getAnalysisIndexWGSL
} from '../analysis-core/kernels/analysis-dispatch';
import {
  getViewBinding,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphKernelMetadata,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateAnalysisIndexView} from '../analysis-core/kernels/gpu-contributor-utils';
import type {GPUComputationRecorder} from './computation-recorder';
import {createGPUKernelAnnotation} from './create-kernel-annotation';
import {validateOption} from '../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';

const TRANSFER_WORKGROUP_SIZE = 256;

/** GPU-resident mapping from source keys to target keys; `0xffffffff` denotes no target. */
export type GPUTransferMaskRelation =
  | {layout: 'index'; targets: GraphDataView<'uint32'>}
  | {layout: 'csr'; offsets: GraphDataView<'uint32'>; neighbors: GraphDataView<'uint32'>};

/** Inputs for transferring selection across an index or CSR relation without readback. */
export type GPUTransferMaskProps = {
  /** Prefix for the clear and scatter node ids. */
  id: string;
  /** Packed uint32 flags over the source key space; nonzero means selected. */
  source: GraphDataView<'uint32'>;
  /** Packed uint32 target indices, optionally with CSR row offsets. */
  relation: GPUTransferMaskRelation;
  /** Packed uint32 output over the target key space; cleared before scattering. */
  target: GraphDataView<'uint32'>;
  /** `any` writes one; `count` counts selected incoming relation entries. Defaults to `any`. */
  mode?: 'any' | 'count';
  /** Annotates the produced nodes for a computation record; omitted in production. */
  recorder?: GPUComputationRecorder;
};

const CONSTRUCTION_FIELDS = [
  'id',
  'source',
  'target',
  'relation',
  'mode',
  'recorder'
] as const satisfies readonly (keyof GPUTransferMaskProps)[];

type GPUTransferMaskSnapshot = Readonly<
  Pick<GPUTransferMaskProps, (typeof CONSTRUCTION_FIELDS)[number]>
>;

/** Clears and scatters a selection mask across a GPU-resident relation. */
export class GPUTransferMask implements GPUCommandNodeProducer {
  private readonly props: GPUTransferMaskSnapshot;

  /** Validates packed uint32 formats, relation lengths and separate output storage. */
  constructor(props: GPUTransferMaskProps) {
    const snapshot = captureConstructionFields(props, CONSTRUCTION_FIELDS);
    const {id, source, target} = snapshot;
    const mode = snapshot.mode === undefined ? 'any' : snapshot.mode;
    validateOption(id, 'mode', mode, ['any', 'count']);
    const {layout} = captureConstructionFields(snapshot.relation, ['layout']);
    validateOption(id, 'relation.layout', layout, ['index', 'csr']);
    const relation: GPUTransferMaskRelation =
      layout === 'index'
        ? Object.freeze({
            layout,
            ...captureConstructionFields(
              snapshot.relation as Extract<GPUTransferMaskRelation, {layout: 'index'}>,
              ['targets']
            )
          })
        : Object.freeze({
            layout,
            ...captureConstructionFields(
              snapshot.relation as Extract<GPUTransferMaskRelation, {layout: 'csr'}>,
              ['offsets', 'neighbors']
            )
          });
    this.props = Object.freeze({...snapshot, mode, relation});
    for (const [name, view] of Object.entries(this.getBindings())) {
      validateAnalysisIndexView(view, `${id} ${name}`);
      if (name !== 'targetMask' && view.buffer === target.buffer) {
        throw new Error(`${id} target must use separate storage from source and relation`);
      }
    }
    if (relation.layout === 'index') {
      if (relation.targets.length !== source.length) {
        throw new Error(`${id} targets length must equal source length`);
      }
    } else if (relation.offsets.length !== source.length + 1) {
      throw new Error(`${id} offsets length must equal source length + 1`);
    }
  }

  /** Produces and records two bounded compute nodes without adding them to the graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {nodes, recordAnnotations} = this.prepareCommandNodes(graph);
    recordAnnotations();
    return nodes;
  }

  /** Prepares nodes for preflight. Call recordAnnotations after installing them in the graph. */
  prepareCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): {
    nodes: readonly GPUCommandNode<Parameters>[];
    recordAnnotations: () => void;
  } {
    const {id, source, relation, target, recorder} = this.props;
    const mode = this.props.mode ?? 'any';
    const allBindings = this.getBindings();
    for (const view of Object.values(allBindings)) {
      if (view.buffer.graph !== graph) {
        throw new Error(`${id} views must belong to the target graph`);
      }
    }
    const recordNodeAnnotations: (() => void)[] = [];
    const nodes = (['clear', 'scatter'] as const).map(phase => {
      const bindings = phase === 'clear' ? {targetMask: target} : allBindings;
      const entries = Object.entries(bindings);
      const elementCount = phase === 'clear' ? target.length : source.length;
      const dispatch = planAnalysisDispatch(
        id,
        elementCount,
        TRANSFER_WORKGROUP_SIZE,
        graph.device.limits.maxComputeWorkgroupsPerDimension
      );
      const declarations = entries
        .map(
          ([name, view], location) => `const ${name}Offset: u32 = ${getViewElementOffset(view)}u;
@group(0) @binding(${location}) var<storage, ${name === 'targetMask' ? 'read_write' : 'read'}> ${name}: array<${name === 'targetMask' ? 'atomic<u32>' : 'u32'}>;`
        )
        .join('\n');
      const scatter = `if (targetIndex < ${target.length}u) {
    ${mode === 'count' ? 'atomicAdd' : 'atomicMax'}(&targetMask[targetMaskOffset + targetIndex], 1u);
  }`;
      const body =
        phase === 'clear'
          ? 'atomicStore(&targetMask[targetMaskOffset + index], 0u);'
          : `if (sourceMask[sourceMaskOffset + index] == 0u) { return; }
  ${
    relation.layout === 'index'
      ? `let targetIndex = targets[targetsOffset + index];
  ${scatter}`
      : `let start = offsets[offsetsOffset + index];
  let end = min(offsets[offsetsOffset + index + 1u], ${relation.neighbors.length}u);
  for (var neighborIndex = start; neighborIndex < end; neighborIndex++) {
    let targetIndex = neighbors[neighborsOffset + neighborIndex];
    ${scatter}
  }`
  }`;
      const shaderSource = /* wgsl */ `
${declarations}
@compute @workgroup_size(${TRANSFER_WORKGROUP_SIZE})
fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${getAnalysisIndexWGSL(dispatch, TRANSFER_WORKGROUP_SIZE)}
  if (index >= ${elementCount}u) { return; }
  ${body}
}`;
      const kernelDescription = Object.freeze({
        entryPoint: 'main',
        workgroupSize: Object.freeze([TRANSFER_WORKGROUP_SIZE, 1, 1] as const),
        bindings: Object.freeze(
          entries.map(([name], location) =>
            Object.freeze({
              name,
              // Matches the WGSL access: only the target mask is written.
              type: name === 'targetMask' ? ('storage' as const) : ('read-only-storage' as const),
              group: 0,
              location
            })
          )
        ),
        source: shaderSource
      }) satisfies GPUCommandGraphKernelMetadata;
      const nodeId = `${id}-${phase}`;
      const node = {
        type: 'compute',
        id: nodeId,
        kernel: kernelDescription,
        ...(phase === 'scatter' && {dependsOn: [`${id}-clear`]}),
        resources: entries.map(([name, view]) => ({
          buffer: view,
          usage: name === 'targetMask' ? 'storage-read-write' : 'storage-read'
        })),
        workload: {
          operation: 'GPUTransferMask',
          variant: `${relation.layout}-${mode}`,
          commandCount: 1,
          maximumWorkgroupCount: dispatch.x * dispatch.y * dispatch.z,
          maximumInvocationCount: dispatch.x * dispatch.y * dispatch.z * TRANSFER_WORKGROUP_SIZE,
          readByteLength:
            phase === 'clear' ? 0 : entries.reduce((total, [, view]) => total + view.length * 4, 0),
          writeByteLength: target.length * 4
        },
        compile: ({device}) => {
          const kernel = new Kernel(device, {
            id: nodeId,
            source: kernelDescription.source,
            shaderLayout: {bindings: [...kernelDescription.bindings]}
          });
          return {
            encode: ({computePass, getBuffer}) => {
              const resolvedBindings: Record<string, Binding> = {};
              for (const [name, view] of entries) {
                resolvedBindings[name] = getViewBinding(view, getBuffer);
              }
              kernel.dispatch(computePass, {bindings: resolvedBindings, ...dispatch});
            },
            destroy: () => kernel.destroy()
          };
        }
      } satisfies GPUCommandGraphComputeNode<Parameters>;
      if (recorder) {
        recordNodeAnnotations.push(() =>
          recorder.recordNode(
            node,
            createGPUKernelAnnotation({
              op: 'GPUTransferMask',
              moduleId: `GPUTransferMask/${phase}`,
              source: shaderSource,
              workgroupSize: [TRANSFER_WORKGROUP_SIZE, 1, 1],
              workgroups: [dispatch.x, dispatch.y, dispatch.z],
              invocationCount: elementCount,
              attrs: {layout: relation.layout, mode},
              bindings: entries.map(([name, view]) => ({
                name,
                view,
                access: name === 'targetMask' ? 'read_write' : 'read',
                elementType: name === 'targetMask' ? 'atomic<u32>' : 'u32'
              }))
            })
          )
        );
      }
      return node;
    });
    return {
      nodes,
      recordAnnotations: () => {
        for (const recordAnnotation of recordNodeAnnotations) recordAnnotation();
      }
    };
  }

  private getBindings(): Record<string, GraphDataView<'uint32'>> {
    const {source, relation, target} = this.props;
    return {
      sourceMask: source,
      ...(relation.layout === 'index'
        ? {targets: relation.targets}
        : {offsets: relation.offsets, neighbors: relation.neighbors}),
      targetMask: target
    };
  }
}
