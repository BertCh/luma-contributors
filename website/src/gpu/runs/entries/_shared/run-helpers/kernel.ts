// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode, validateCapacity} from '@luma-contributors/analysis/analysis-core';
import type {RunBuffer, RunBuilder} from '../../../define-run';

// Match the one-dimensional passes in the original run helpers.
const WORKGROUP_SIZE = 256;
// The invocation index and guard are WGSL u32 values.
const MAXIMUM_INVOCATION_COUNT = 0xffffffff;

/** A run buffer bound as a scalar array, including when the buffer holds vector rows. */
export type KernelBinding = {
  /** WGSL variable name; `${name}Offset` is an offset in 32-bit components. */
  name: string;
  buffer: RunBuffer;
  access: 'read' | 'read_write';
};

/** Adds a display pass running `body` once per `index` below `invocationCount`. */
export function addKernelPass(
  {graph}: Pick<RunBuilder, 'graph'>,
  {
    id,
    bindings,
    invocationCount,
    declarations,
    body
  }: {
    id: string;
    bindings: readonly KernelBinding[];
    invocationCount: number;
    declarations?: string;
    body: string;
  }
): void {
  validateCapacity(id, 'invocationCount', invocationCount, 0, MAXIMUM_INVOCATION_COUNT);
  const node = createWGSLKernelNode(graph, {
    id,
    operation: 'RunKernel',
    variant: id,
    invocationCount,
    workgroupSize: WORKGROUP_SIZE,
    bindings: bindings.map(({name, buffer, access}) => ({
      name,
      view: buffer.view,
      type:
        buffer.format === 'sint32' ? 'i32' : buffer.format.startsWith('uint32') ? 'u32' : 'f32',
      access
    })),
    declarations,
    body
  });
  // The builder's workload carries the padded workgroup count, including a guarded zero-count pass.
  const workload = node.workload!;
  graph.add({
    ...node,
    workload: {
      ...workload,
      maximumInvocationCount: WORKGROUP_SIZE * workload.maximumWorkgroupCount!
    }
  });
}
