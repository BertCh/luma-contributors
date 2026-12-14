// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer, type ComputePass} from '@luma.gl/core/api';
import {
  type GPUCommandGraph,
  type GPUCommandGraphComputeExecutable,
  type GPUCommandGraphEncodeContext,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphComputeNode as GPUComputeCommandNode,
  type GPUGraphBufferUse as GraphBufferUse
} from '@luma.gl/graph/api';
import {type AnalysisWorkgroups} from '../../kernels/analysis-dispatch';
import {createContributorTransientView} from '../../kernels/contributor-transient-view';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../kernels/gpu-contributor-utils';
import {getWGSLKernelBinding} from '../../kernels/wgsl-kernel-nodes';

const DELEGATED_SAMPLER_DISPATCH = Symbol('delegated sampler dispatch');
const DISPATCH_WORD_COUNT = 3;
const DISPATCH_BYTE_LENGTH = DISPATCH_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;

/** Marks the published reduction, sort and nested scan leaves at their delegation boundary. */
export function markSamplerPrimitiveDispatches<Parameters>(
  nodes: readonly GPUCommandNode<Parameters>[]
) {
  return nodes.map(node => ({...node, [DELEGATED_SAMPLER_DISPATCH]: true}));
}

export function isSamplerPrimitiveDispatch<Parameters>(node: GPUCommandNode<Parameters>): boolean {
  return DELEGATED_SAMPLER_DISPATCH in node;
}

/** Read the concrete geometry from the primitive's public single-dispatch encode callback. */
export function recordSamplerDispatch(
  id: string,
  encode: (pass: ComputePass) => void
): AnalysisWorkgroups {
  const recorded: {workgroups?: AnalysisWorkgroups} = {};
  const dispatchRequirement = 'must record exactly one direct compute dispatch';
  const recorder: Pick<
    ComputePass,
    'setPipeline' | 'setBindings' | 'dispatch' | 'dispatchIndirect'
  > = {
    setPipeline: () => {},
    setBindings: () => {},
    dispatch: (width, height = 1, depth = 1) => {
      validateRequirement(id, recorded.workgroups === undefined, dispatchRequirement);
      recorded.workgroups = [width, height, depth];
    },
    dispatchIndirect: () => validateRequirement(id, false, dispatchRequirement)
  };
  encode(recorder as ComputePass);
  validateRequirement(id, recorded.workgroups !== undefined, dispatchRequirement);
  return recorded.workgroups;
}

/** Plan compact slots in fixed-slot order, then add the concrete shapes of delegated leaves. */
export function packSamplerDispatchGeometry(
  fixed: readonly AnalysisWorkgroups[],
  delegated: readonly AnalysisWorkgroups[]
) {
  const slots = new Map<string, number>();
  // One leading word carries the number of occupied slots. The allocation is made before
  // delegated shapes are available, so reserve one possible slot per delegated leaf.
  const words = new Uint32Array(1 + (fixed.length + delegated.length) * DISPATCH_WORD_COUNT);
  for (const workgroups of [...fixed, ...delegated]) {
    const key = workgroups.join(',');
    if (!slots.has(key)) {
      words.set(workgroups, 1 + slots.size * DISPATCH_WORD_COUNT);
      slots.set(key, slots.size);
    }
  }
  words[0] = slots.size;
  return {slots, words};
}

/** Collect a sampler primitive's static geometry without recording a GPU command. */
function capturePrimitiveWorkgroups<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  node: GPUComputeCommandNode<Parameters>,
  context: GPUCommandGraphEncodeContext<Parameters>
) {
  const identity = `${id} sampler node ${node.id}`;
  const executable = node.compile({device: graph.device});
  try {
    validateRequirement(
      identity,
      executable.prepare === undefined,
      'geometry capture requires a static compute callback without a prepare phase'
    );
    const workgroups = recordSamplerDispatch(identity, computePass =>
      executable.encode({...context, computePass})
    );
    for (const [dimension, count] of workgroups.entries()) {
      validateCapacity(
        identity,
        `dispatch axis ${dimension} workgroup count`,
        count,
        0,
        graph.device.limits.maxComputeWorkgroupsPerDimension
      );
    }
    return workgroups;
  } finally {
    executable.destroy?.();
  }
}

/** Share one indirect slot per shape. The existing round-control kernel refreshes all slots. */
export function createSamplerPrimitiveGate<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  fixed: readonly AnalysisWorkgroups[],
  delegated: readonly GPUComputeCommandNode<Parameters>[]
) {
  const {device} = graph;
  const maximumSlots = fixed.length + delegated.length;
  validateRequirement(id, maximumSlots > 0, 'decode dispatch table must have at least one slot');
  const dispatchWords = maximumSlots * DISPATCH_WORD_COUNT;
  const geometryByteLength = (1 + dispatchWords) * Uint32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'sampler dispatch geometry',
    geometryByteLength,
    'reduce decode dispatch shapes'
  );
  const geometry = createContributorTransientView(
    graph,
    `${id}-internal-sampler-geometry`,
    'uint32',
    1 + dispatchWords,
    {usage: Buffer.COPY_DST | Buffer.STORAGE}
  );
  const dispatch = createContributorTransientView(
    graph,
    `${id}-internal-decode-dispatch`,
    'uint32',
    dispatchWords,
    {usage: Buffer.STORAGE | Buffer.INDIRECT}
  );
  let plan: ReturnType<typeof packSamplerDispatchGeometry> | undefined;
  const upload = {
    type: 'copy',
    id: `${id}-upload-sampler-geometry`,
    resources: [{buffer: geometry, usage: 'copy-destination'}],
    workload: {
      operation: id,
      commandCount: 1,
      readByteLength: geometryByteLength,
      writeByteLength: geometryByteLength
    },
    compile: ({device: compileDevice}) => {
      let source: Buffer | undefined;
      return {
        encode: context => {
          plan ??= packSamplerDispatchGeometry(
            fixed,
            delegated.map(node => capturePrimitiveWorkgroups(graph, id, node, context))
          );
          source ??= compileDevice.createBuffer({
            id: `${id}-sampler-geometry-source`,
            data: plan.words,
            usage: Buffer.COPY_SRC
          });
          context.commandEncoder.copyBufferToBuffer({
            sourceBuffer: source,
            destinationBuffer: context.getBuffer(geometry),
            destinationOffset: geometry.byteOffset,
            size: geometryByteLength
          });
        },
        destroy: () => source?.destroy()
      };
    }
  } satisfies GPUCommandGraphCopyNode<Parameters>;
  const indirect: GraphBufferUse = {buffer: dispatch, usage: 'indirect'};
  const gatePrimitive = (
    node: GPUComputeCommandNode<Parameters>
  ): GPUComputeCommandNode<Parameters> => {
    const wrap = (executable: GPUCommandGraphComputeExecutable<Parameters>) => {
      const wrapped: GPUCommandGraphComputeExecutable<Parameters> = {
        ...executable,
        encode: context => {
          const indirectBuffer = context.getBuffer(dispatch);
          const computePass = new Proxy(context.computePass, {
            get(pass, property) {
              if (property === 'dispatch') {
                return (width: number, height = 1, depth = 1) => {
                  const slot = plan?.slots.get(`${width},${height},${depth}`);
                  validateRequirement(
                    id,
                    slot !== undefined,
                    `sampler node ${node.id} must use a planned dispatch shape`
                  );
                  pass.dispatchIndirect(
                    indirectBuffer,
                    dispatch.byteOffset + slot * DISPATCH_BYTE_LENGTH
                  );
                };
              }
              const value = Reflect.get(pass, property, pass);
              return typeof value === 'function' ? value.bind(pass) : value;
            }
          });
          executable.encode({...context, computePass});
        }
      };
      return wrapped;
    };
    const {compileAsync} = node;
    return {
      ...node,
      resources: [...(node.resources ?? []), indirect],
      workload: {...node.workload, commandCount: 1},
      compile: context => wrap(node.compile(context)),
      compileAsync: compileAsync && (async context => wrap(await compileAsync(context)))
    };
  };

  return {
    upload,
    gatePrimitive,
    bindings: [
      getWGSLKernelBinding('dispatchGeometry', geometry),
      getWGSLKernelBinding('dispatch', dispatch, 'read_write')
    ],
    updateWGSL: (enabled: string) => /* wgsl */ `
  let dispatchEnabled = ${enabled};
  let dispatchSlotCount = min(dispatchGeometry[dispatchGeometryOffset], ${maximumSlots}u);
  for (var slot = 0u; slot < dispatchSlotCount; slot++) {
    let geometryIndex = dispatchGeometryOffset + 1u + ${DISPATCH_WORD_COUNT}u * slot;
    let dispatchIndex = dispatchOffset + ${DISPATCH_WORD_COUNT}u * slot;
    dispatch[dispatchIndex] = select(0u, dispatchGeometry[geometryIndex], dispatchEnabled);
    dispatch[dispatchIndex + 1u] = dispatchGeometry[geometryIndex + 1u];
    dispatch[dispatchIndex + 2u] = dispatchGeometry[geometryIndex + 2u];
  }`,
    getFixedGate: (slot: number) => ({
      condition: {
        id: `${dispatch.buffer.id}-${slot}`,
        source: 'gpu',
        mode: 'indirect',
        buffer: dispatch.buffer,
        byteOffset: dispatch.byteOffset + slot * DISPATCH_BYTE_LENGTH
      } as const,
      extraResources: [indirect]
    })
  };
}
