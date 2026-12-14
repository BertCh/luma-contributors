// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUOffsetExpansion} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {CommandPipelineContext} from '../../../core/command-graph';
import {bindRowBuffer} from './gv-7-graph';
import {checkStatusWord, readUint32Buffer} from './pack';

export const OFFSET_CONTRIBUTORS = ['GPUOffsetExpansion'] as const;

export function addOffsetExpansion(
  context: CommandPipelineContext,
  id: string,
  offsets: Uint32Array,
  childCount: number
) {
  const size = Math.max(1, childCount);
  const input = bindRowBuffer(context, id + '-offsets', 'uint32', offsets);
  const owners = bindRowBuffer(context, id + '-owners', 'uint32', size);
  const local = bindRowBuffer(context, id + '-local', 'uint32', size);
  const count = bindRowBuffer(context, id + '-count', 'uint32', 1);
  const overflow = bindRowBuffer(context, id + '-overflow', 'uint32', 1);
  context.graph.add(
    new GPUOffsetExpansion({
      id,
      offsets: input.view,
      output: {
        owners: owners.view,
        localIndex: local.view,
        status: {count: count.view, overflow: overflow.view}
      }
    })
  );
  return {owners, local, count, overflow, childCount};
}

export async function readOffsetExpansion(
  {owners, local, count, overflow, childCount}: ReturnType<typeof addOffsetExpansion>,
  signal: AbortSignal
) {
  checkStatusWord(
    await readUint32Buffer(overflow.buffer, signal, 1),
    'GPUOffsetExpansion overflow'
  );
  const [written] = await readUint32Buffer(count.buffer, signal, 1);
  if (written !== childCount) throw new Error('GPUOffsetExpansion returned an incomplete row map.');
  return {
    owners: await readUint32Buffer(owners.buffer, signal, written),
    local: await readUint32Buffer(local.buffer, signal, written)
  };
}

export function packOffsets(ownerCount: number, countChildren: (owner: number) => number) {
  const offsets = new Uint32Array(ownerCount + 1);
  let childCount = 0;
  for (let owner = 0; owner < ownerCount; owner++) {
    childCount += countChildren(owner);
    if (childCount > 0xffffffff)
      throw new Error('GPUOffsetExpansion exceeds the uint32 offset limit.');
    offsets[owner + 1] = childCount;
  }
  return {offsets, childCount};
}
