// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Bindings, type BindingsByGroup, type ComputePipeline} from '@luma.gl/core/api';
import {Kernel} from '@luma.gl/graph/api';
import {
  getViewBinding,
  type GPUCommandGraphComputeNode as GPUComputeCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';

/**
 * GPU-gates Louvain sort and reduction nodes through their public encode interface.
 * Reduction passes annotate their direct dispatch in luma.gl 10.0.0, but there is no public
 * accessor, and sort-owned passes omit the annotation. Observe ComputePass.dispatch and
 * encode a one-thread GPU predicate before the primitive's indirect dispatch.
 * @internal
 */
export function gateNetworkLouvainPrimitive<Parameters>(
  command: GPUComputeCommandNode<Parameters>,
  state: GraphDataView<'uint32'>,
  predicate: string
): GPUComputeCommandNode<Parameters> {
  // The new executable issues a predicate dispatch and an indirect dispatch. Carry only the
  // applicable descriptor fields so upstream sees no annotation for a single direct dispatch.
  return {
    id: command.id,
    type: 'compute',
    description: 'GPU-gated Louvain primitive (public ComputePass dispatch adapter)',
    dependsOn: command.dependsOn,
    publication: command.publication,
    condition: command.condition,
    kernel: command.kernel,
    resources: [...(command.resources ?? []), {buffer: state, usage: 'storage-read'}],
    workload: {...command.workload, commandCount: 2},
    compile: context => {
      const executable = command.compile(context);
      const cleanup: (() => void)[] = [() => executable.destroy?.()];
      try {
        const geometry = context.device.createBuffer({
          byteLength: 16,
          usage: Buffer.UNIFORM | Buffer.COPY_DST
        });
        cleanup.push(() => geometry.destroy());
        const dispatch = context.device.createBuffer({
          byteLength: 12,
          usage: Buffer.STORAGE | Buffer.INDIRECT
        });
        cleanup.push(() => dispatch.destroy());
        const gate = new Kernel(context.device, {
          id: `${command.id}-louvain-gate`,
          source: `const stateOffset: u32 = ${state.byteOffset / 4}u;
@group(0) @binding(0) var<storage, read> state: array<u32>;
@group(0) @binding(1) var<uniform> geometry: vec4<u32>;
@group(0) @binding(2) var<storage, read_write> dispatch: array<u32>;
@compute @workgroup_size(1) fn main() {
  dispatch[0] = select(0u, geometry.x, ${predicate});
  dispatch[1] = geometry.y; dispatch[2] = geometry.z;
}`,
          shaderLayout: {
            bindings: [
              {name: 'state', group: 0, location: 0, type: 'read-only-storage'},
              {name: 'geometry', group: 0, location: 1, type: 'uniform'},
              {name: 'dispatch', group: 0, location: 2, type: 'storage'}
            ]
          }
        });
        cleanup.push(() => gate.destroy());
        let previousGeometry = '';
        return {
          encode: encodeContext => {
            const pass = encodeContext.computePass;
            let pipeline: ComputePipeline;
            let bindings: Bindings | BindingsByGroup;
            const adapter = new Proxy(pass, {
              get(target, property) {
                if (property === 'setPipeline')
                  return (value: ComputePipeline) => {
                    pipeline = value;
                  };
                if (property === 'setBindings')
                  return (value: Bindings | BindingsByGroup) => {
                    bindings = value;
                  };
                if (property === 'dispatch')
                  return (x: number, y = 1, z = 1) => {
                    const currentGeometry = `${x},${y},${z}`;
                    if (currentGeometry !== previousGeometry) {
                      geometry.write(Uint32Array.of(x, y, z, 0));
                      previousGeometry = currentGeometry;
                    }
                    gate.dispatch(pass, {
                      bindings: {
                        state: getViewBinding(state, encodeContext.getBuffer),
                        geometry,
                        dispatch
                      },
                      x: 1
                    });
                    pass.setPipeline(pipeline);
                    pass.setBindings(bindings);
                    pass.dispatchIndirect(dispatch);
                  };
                const value = Reflect.get(target, property, target);
                return typeof value === 'function' ? value.bind(target) : value;
              }
            });
            executable.encode({...encodeContext, computePass: adapter});
          },
          destroy: () => {
            executable.destroy?.();
            gate.destroy();
            geometry.destroy();
            dispatch.destroy();
          }
        };
      } catch (error) {
        // The graph cannot own an executable that compile never returned. Release every
        // resource acquired so far, in reverse order, and preserve the compilation error.
        for (const destroy of cleanup.reverse()) {
          try {
            destroy();
          } catch {
            /* Continue releasing the other resources. */
          }
        }
        throw error;
      }
    }
  };
}
