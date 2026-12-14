// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView,
  GPUCommandGraph
} from '@luma.gl/graph/api';
import {
  validateGraphChunkBindingRanges,
  validateDisjointWritableViews,
  type GraphChunkDispatchViews
} from '../analysis-core/kernels/graph-chunk-dispatch';
import {getGraphViewPhysicalBufferIdentity} from '../analysis-core/graph-support/buffer-identity';
import {
  getGraphViewChunks,
  isGraphDataView,
  isGraphVectorView,
  validateGPUStorageBindingByteLength
} from '../analysis-core/kernels/gpu-contributor-utils';
import {isPlainRecordPrototype} from '../analysis-core/kernels/construction-snapshot';

/**
 * Validates output ranges without traversing graph handles or textures. With dispatch groups,
 * compare logical ranges globally, aligned writable ranges per dispatch, and physical read/write
 * separation per dispatch. Omit optional views that a dispatch does not bind. @internal
 */
export function validateNetworkWritableViews(
  id: string,
  output: object,
  dispatches?: readonly {outputs: object; inputs?: object}[]
): void {
  const fields: Record<string, GraphDataView | GraphVectorView> = {};
  const collect = (name: string, value: unknown): void => {
    if (isGraphDataView(value) || isGraphVectorView(value)) fields[name] = value;
    else if (
      value &&
      typeof value === 'object' &&
      (isPlainRecordPrototype(Object.getPrototypeOf(value)) || Array.isArray(value))
    ) {
      for (const [field, child] of Object.entries(value)) collect(`${name}.${field}`, child);
    }
  };
  collect('output', output);
  validateDisjointWritableViews(id, fields as GraphChunkDispatchViews, {
    separateDispatches: Boolean(dispatches)
  });
  for (const [index, dispatch] of dispatches?.entries() ?? []) {
    const dispatchId = `${id} dispatch ${index}`;
    validateNetworkWritableViews(dispatchId, dispatch.outputs);
    validateNetworkOutputsDisjointFromInputs(
      dispatchId,
      getNetworkViews(dispatch.outputs),
      getNetworkViews(dispatch.inputs)
    );
  }
}

/** Checks caller STORAGE usage, ownership, aligned ranges and derived scratch before declaration. @internal */
export function validateNetworkViewBindings<Parameters>(
  id: string,
  graph: GPUCommandGraph<Parameters>,
  views: readonly (GraphDataView | GraphVectorView | undefined)[],
  scratchByteLengths: Readonly<Record<string, number>> = {}
): void {
  const physicalHandles = new Map<unknown, GraphDataView['buffer']>();
  for (const view of views) {
    for (const chunk of view ? getGraphViewChunks(view) : []) {
      const physical = getNetworkPhysicalBuffer(chunk);
      const previous = physicalHandles.get(physical);
      if (previous && previous !== chunk.buffer) {
        throw new Error(`${id} a physical buffer must be imported once`);
      }
      physicalHandles.set(physical, chunk.buffer);
    }
  }
  validateGraphChunkBindingRanges(
    graph,
    id,
    Object.fromEntries(views.map((view, index) => [`view ${index}`, view]))
  );
  for (const [name, byteLength] of Object.entries(scratchByteLengths)) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      Math.max(4, byteLength),
      'reduce batch size or output capacity'
    );
  }
}

/** Element alignment that keeps batch blocks on 256-byte storage boundaries. @internal */
export const NETWORK_ALIGNMENT_ELEMENTS = 64;

/** Returns a packed range of `length` rows starting at row `firstRow` of a packed view. @internal */
export function getSubView<Format extends 'uint32' | 'float32', Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<Format>,
  firstRow: number,
  length: number
): GraphDataView<Format> {
  return graph.createDataView(view.buffer, {
    format: view.format as Format,
    length,
    byteOffset: view.byteOffset + firstRow * view.byteStride
  });
}

/** Rounds an element count up to a multiple of {@link NETWORK_ALIGNMENT_ELEMENTS}. @internal */
export function alignElementCount(count: number): number {
  return Math.ceil(count / NETWORK_ALIGNMENT_ELEMENTS) * NETWORK_ALIGNMENT_ELEMENTS;
}

/** Collects graph views from plain contributor property/output bags. @internal */
export function getNetworkViews(value: unknown): (GraphDataView | GraphVectorView)[] {
  if (isGraphDataView(value) || isGraphVectorView(value)) return [value];
  if (
    value &&
    typeof value === 'object' &&
    (isPlainRecordPrototype(Object.getPrototypeOf(value)) || Array.isArray(value))
  ) {
    return Object.values(value).flatMap(getNetworkViews);
  }
  return [];
}

/** Uses the physical allocation identity for imported views, graph identity for scratch. @internal */
export function getNetworkPhysicalBuffer(view: GraphDataView): unknown {
  return getGraphViewPhysicalBufferIdentity(view);
}

/** A WebGPU dispatch cannot bind one physical buffer both read-only and writable. @internal */
export function validateNetworkOutputsDisjointFromInputs(
  id: string,
  outputs: readonly (GraphDataView | GraphVectorView | undefined)[],
  inputs: readonly (GraphDataView | GraphVectorView | undefined)[]
): void {
  const physicalInputs = new Map(
    inputs.flatMap((view, index) =>
      view
        ? getGraphViewChunks(view).map(
            chunk => [getNetworkPhysicalBuffer(chunk), `inputs[${index}]`] as const
          )
        : []
    )
  );
  for (const [index, view] of outputs.entries()) {
    if (!view) continue;
    for (const chunk of getGraphViewChunks(view)) {
      const inputName = physicalInputs.get(getNetworkPhysicalBuffer(chunk));
      if (inputName !== undefined) {
        throw new Error(
          `${id} outputs must not share buffers with inputs (physical storage): outputs[${index}] conflicts with ${inputName}`
        );
      }
    }
  }
}
