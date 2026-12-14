// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {ClassificationKernelProps} from './classification-kernel-node';
import {CLASS_BREAKS_STATE} from './class-breaks-kernels';
import {GPU_CLASS_BREAKS_METHOD_CODES as METHOD_CODES} from './class-breaks-parameters';

type ClassBreaksInputSortViews = {
  keys: GraphDataView<'uint32'>;
  rows: GraphDataView<'uint32'>;
  sortedKeys: GraphDataView<'uint32'>;
  sortedRows: GraphDataView<'uint32'>;
};

/** Allocates sort views before method-specific scratch to preserve collision precedence. */
export function createClassBreaksInputSortViews<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  sortedKeysBeforeRows = false
): ClassBreaksInputSortViews {
  const make = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', rowCount);
  const keys = make('keys');
  // The standalone monotone route has historically reserved sorted keys before row IDs.
  const earlySortedKeys = sortedKeysBeforeRows ? make('sorted-keys') : undefined;
  const rows = make('rows');
  const sortedKeys = earlySortedKeys ?? make('sorted-keys');
  const sortedRows = make('sorted-rows');
  return {keys, rows, sortedKeys, sortedRows};
}

/** Sorts finite input values under the caller's existing namespace. */
export function getClassBreaksInputSortNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  createKernelNode: (
    graph: GPUCommandGraph<Parameters>,
    props: ClassificationKernelProps<Parameters>
  ) => GPUCommandNode<Parameters>,
  views: ClassBreaksInputSortViews,
  props: {
    id: string;
    variant: 'maximum-breaks-keys' | 'exact-keys' | 'monotone-keys';
    values: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
    declarations: string;
    state?: GraphDataView<'uint32'>;
    shareInputSort?: boolean;
  }
): GPUCommandNode<Parameters>[] {
  const {id, values, mask, state} = props;
  const {keys, rows, sortedKeys, sortedRows} = views;
  const method = `state[stateOffset + ${CLASS_BREAKS_STATE.method}u]`;
  const naturalMethod = `${method} == ${METHOD_CODES['natural-breaks']}u`;
  const gate = state
    ? `if (${method} != ${METHOD_CODES['maximum-breaks']}u${props.shareInputSort ? ` && !(${naturalMethod})` : ''}) {
    return;
  }
  `
    : '';
  // Maximum breaks canonicalizes signed zero. Both natural-breaks solvers sort the raw
  // IEEE encodings and must keep that order even when the method changes between encodes.
  const orderedKey = props.shareInputSort
    ? `select(getComparisonKey(value), getOrderedKey(value), ${naturalMethod})`
    : state
      ? 'getComparisonKey(value)'
      : 'getOrderedKey(value)';
  return [
    createKernelNode(graph, {
      id: `${id}-keys`,
      operation: 'GPUClassBreaks',
      variant: props.variant,
      invocationCount: values.length,
      bindings: [
        {name: 'values', view: values, type: 'f32', access: 'read'},
        ...(mask
          ? [
              {
                name: 'rowMask',
                view: mask,
                type: 'u32',
                access: 'read'
              } as const
            ]
          : []),
        ...(state ? [{name: 'state', view: state, type: 'u32', access: 'read'} as const] : []),
        {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
        {name: 'rows', view: rows, type: 'u32', access: 'read_write'}
      ],
      declarations: props.declarations,
      body: `${gate}let value = values[valuesOffset + index];
  let include = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u ${mask ? '&& rowMask[rowMaskOffset + index] != 0u' : ''};
  keys[keysOffset + index] = select(0xffffffffu, ${orderedKey}, include);
  rows[rowsOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-sort`,
      keys,
      values: rows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      algorithm: 'radix'
    }).getCommandNodes(graph)
  ];
}
