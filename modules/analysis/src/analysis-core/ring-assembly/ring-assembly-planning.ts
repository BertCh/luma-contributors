// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {Device} from '@luma.gl/core';
import type {GPUSegmentRingAssemblyProps} from './segment-ring-assembly-types';
import {validateGraphChunkBindingRanges} from '../kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateCapacity,
  validateMaximumCount,
  getNextPowerOfTwo
} from '../kernels/gpu-contributor-utils';
import {getOutputViews} from './ring-output-validation';
import {RING_SHELL_RECORD_WORDS} from './ring-shell-index';
import {RING_COUNTER_WORDS, RING_WIDE_WORD_COUNT} from './ring-wide-arithmetic-wgsl';

type ShellAreaBinding = 'records' | 'ringOffsets' | 'leafIds';

/** A contiguous range of exact area words following one existing shell binding's data. @internal */
export type RingShellAreaPartition = {
  binding: ShellAreaBinding;
  prefixWords: number;
  firstWord: number;
  endWord: number;
  wordCount: number;
};

function validateRingScratch(device: Device, id: string, name: string, byteLength: number): void {
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    byteLength,
    'reduce the segment or ring capacity'
  );
  validateCapacity(id, `${name} byteLength`, byteLength, 0, device.limits.maxBufferSize);
}

/** Plans shell scratch using only dimensions, including for callers that have yet to allocate. @internal */
export function getRingShellScratchPlan(
  device: Device,
  id: string,
  segments: number,
  ringCapacity: number,
  vertexCapacity: number,
  names = {records: 'shell records', bounds: 'shell bounds', hierarchy: 'shell BVH nodes'}
) {
  const leafCapacity = getNextPowerOfTwo(ringCapacity);
  const recordWords = ringCapacity * RING_SHELL_RECORD_WORDS;
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  validateRingScratch(device, id, names.records, recordWords * wordBytes);
  validateRingScratch(device, id, names.bounds, ringCapacity * 4 * wordBytes);
  validateRingScratch(device, id, names.hierarchy, (2 * leafCapacity - 1) * 2 * wordBytes);

  // Nonzero shoelace sums require at least three edges. Subtracting the ring index from
  // the start vertex removes one closing duplicate per preceding ring. Dividing that
  // difference by three gives distinct slots for all nonzero rings.
  const keyCapacity = Math.min(
    ringCapacity,
    Math.floor(Math.min(segments, vertexCapacity - 1) / 3)
  );
  const partitions: RingShellAreaPartition[] = [];
  const indexByRing = keyCapacity === ringCapacity;
  if (ringCapacity < 3 || keyCapacity < 2) return {leafCapacity, partitions, indexByRing};

  const availableWords = Math.min(
    0xffffffff,
    Math.floor(
      Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / wordBytes
    )
  );
  // With a W-word limit, the legacy bounds and BVH permit at most W/4 ring rows and
  // (W+2)/4 leaf IDs. These three prefixes leave at least 7W/4 - 1.5 words free.
  // Packed float32x4 endpoints limit the key payload to 19W/12 words.
  const prefixes: readonly (readonly [ShellAreaBinding, number])[] = [
    ['records', recordWords],
    ['ringOffsets', ringCapacity + 1],
    ['leafIds', leafCapacity]
  ];
  const requiredWords = keyCapacity * RING_WIDE_WORD_COUNT;
  validateMaximumCount(id, 'shell exact area key words', requiredWords, 0xffffffff);
  let firstWord = 0;
  for (const [binding, prefixWords] of prefixes) {
    const endWord = Math.min(requiredWords, firstWord + Math.max(0, availableWords - prefixWords));
    if (endWord === firstWord) continue;
    partitions.push({
      binding,
      prefixWords,
      firstWord,
      endWord,
      wordCount: prefixWords + endWord - firstWord
    });
    firstWord = endWord;
  }
  validateMaximumCount(
    id,
    'shell exact area key words',
    requiredWords,
    firstWord,
    'device binding and buffer sizes'
  );
  return {leafCapacity, partitions, indexByRing};
}

/** Validates every assembler scratch binding before graph mutation. @internal */
export function getRingAssemblyPlan<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSegmentRingAssemblyProps
) {
  const {output} = props;
  validateGraphChunkBindingRanges(graph, id, {
    endpoints: props.endpoints,
    count: props.count,
    segmentOverflow: props.segmentStatus?.overflow,
    segmentCandidateOverflow: props.segmentStatus?.candidateOverflow,
    groups: props.groups,
    ...Object.fromEntries(getOutputViews(output).map((view, index) => [`output ${index}`, view]))
  });
  const segments = props.endpoints.length;
  const ringCapacity = output.ringOffsets.length - 1;
  const vertexCapacity = output.positions.length;
  // Endpoint storage bounds per-segment sort/scan words. Ring words can be wider when callers
  // reserve more output rings than input segments; include every fixed/derived allocation.
  const {device} = graph;
  validateRingScratch(
    device,
    id,
    'ring counters scratch',
    RING_COUNTER_WORDS * Uint32Array.BYTES_PER_ELEMENT
  );
  validateRingScratch(device, id, 'segment word scratch', segments * Uint32Array.BYTES_PER_ELEMENT);
  validateRingScratch(
    device,
    id,
    'ring word scratch',
    ringCapacity * Uint32Array.BYTES_PER_ELEMENT
  );
  const shellScratch =
    output.ringShells || output.polygons
      ? getRingShellScratchPlan(device, id, segments, ringCapacity, vertexCapacity)
      : undefined;
  return {segments, ringCapacity, vertexCapacity, shellScratch};
}
