// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodePreflight} from '@luma.gl/graph/gpu-core';
import {
  validateCapacity,
  validateMaximumCount,
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

const LEDGER_ID = 'computation-byte-ledger';
// Byte totals must stay exact as JSON numbers.
const MAXIMUM_BYTE_COUNT = Number.MAX_SAFE_INTEGER;

/** One declared backing buffer. Logical aliases share this allocation's identity and capacity. */
export type GPUComputationByteAllocation = {
  /** Unique backing identifier within this ledger. */
  id: string;
  byteLength: number;
  /** 'resident' for supplied resident storage, 'transient' for scratch. */
  kind: 'resident' | 'transient';
  /**
   * Logical buffer ids and their ranges within the backing. Buffer ids are unique across
   * allocations. When omitted, the allocation id names one buffer spanning the whole backing.
   */
  buffers?: readonly {id: string; byteOffset?: number; byteLength: number}[];
};

/** One explicit host transfer, in bytes relative to a declared logical buffer. */
export type GPUComputationTransferRange = {
  direction: 'upload' | 'readback';
  buffer: string;
  byteOffset: number;
  byteLength: number;
};

/** Static declarations for a single graph. Use `compiled.preflight.nodes` when available. */
export type GPUComputationByteLedgerProps = {
  allocations: readonly GPUComputationByteAllocation[];
  nodes: readonly Pick<GPUCommandGraphNodePreflight, 'id' | 'resources'>[];
  /** One entry for each planned transfer. An empty list declares zero transfers. */
  declaredTransfers?: readonly GPUComputationTransferRange[];
};

/** Capacities of distinct declared backing buffers. */
export type GPUComputationStorageBytes = Readonly<{
  residentBytes: number;
  transientBytes: number;
}>;

/** Backing capacities and covered byte spans of one node's declared buffer resources. */
export type GPUComputationNodeStorageBytes = GPUComputationStorageBytes &
  Readonly<{
    /** Union of declared byte spans per backing buffer, including gaps inside strided spans. */
    viewBytes: number;
  }>;

/** Host transfer payload bytes by direction. Each operation contributes its own length. */
export type GPUComputationTransferBytes = Readonly<{
  uploadBytes: number;
  readbackBytes: number;
}>;

/** Optional recording of buffer declarations and explicit transfers for one measurement. */
export type GPUComputationByteAccounting = Readonly<{
  /** All supplied backing capacities, including buffers used only for transfers. */
  declaredStorage: GPUComputationStorageBytes;
  /** Declared storage per node. A node without resource metadata is absent. */
  nodes: Readonly<Record<string, GPUComputationNodeStorageBytes>>;
  declaredTransfers?: GPUComputationTransferBytes;
  /** Caller-reported successful operations. Omission means unavailable. */
  observedTransfers?: GPUComputationTransferBytes;
}>;

type LogicalBuffer = {
  allocation: Pick<GPUComputationByteAllocation, 'id' | 'kind' | 'byteLength'>;
  byteOffset: number;
  byteLength: number;
};
type ByteSpan = {start: number; end: number};

/**
 * Prepares a buffer ledger once from graph declarations. Caller-supplied identity covers
 * imported and scratch backings, including any known aliases. The ledger owns no GPU resources.
 */
export class GPUComputationByteLedger {
  private readonly buffers = new Map<string, LogicalBuffer>();
  private readonly declaredAccounting: GPUComputationByteAccounting;

  constructor(props: GPUComputationByteLedgerProps) {
    const {allocations, nodes, declaredTransfers} = props;
    const allocationIds = new Set<string>();
    const storage = {residentBytes: 0, transientBytes: 0};
    for (const [allocationIndex, declaration] of allocations.entries()) {
      const path = `allocations[${allocationIndex}]`;
      const {id, byteLength, kind, buffers} = declaration;
      validateIdentifier(id, allocationIds, `${path}.id`);
      allocationIds.add(id);
      validateCapacity(LEDGER_ID, `${path}.byteLength`, byteLength, 0, MAXIMUM_BYTE_COUNT);
      validateOption(LEDGER_ID, `${path}.kind`, kind, ['resident', 'transient']);
      validateMaximumCount(
        LEDGER_ID,
        'allocations total byteLength',
        storage.residentBytes + storage.transientBytes + byteLength,
        MAXIMUM_BYTE_COUNT
      );
      addStorageBytes(storage, kind, byteLength);

      const allocation = {id, byteLength, kind};
      const logicalBuffers: NonNullable<GPUComputationByteAllocation['buffers']> = buffers ?? [
        {id, byteLength}
      ];
      for (const [bufferIndex, buffer] of logicalBuffers.entries()) {
        const bufferPath = `${path}.buffers[${bufferIndex}]`;
        const {id: bufferId, byteOffset = 0, byteLength: bufferBytes} = buffer;
        validateIdentifier(bufferId, this.buffers, `${bufferPath}.id`);
        validateRange(bufferPath, byteOffset, bufferBytes, byteLength);
        this.buffers.set(bufferId, {allocation, byteOffset, byteLength: bufferBytes});
      }
    }

    const nodeIds = new Set<string>();
    const nodeStorage = new Map<string, GPUComputationNodeStorageBytes>();
    for (const [nodeIndex, {id, resources}] of nodes.entries()) {
      const path = `nodes[${nodeIndex}]`;
      validateIdentifier(id, nodeIds, `${path}.id`);
      nodeIds.add(id);
      if (resources === undefined) continue;
      const counts = {residentBytes: 0, transientBytes: 0, viewBytes: 0};
      const spansByAllocation = new Map<string, ByteSpan[]>();
      for (const [resourceIndex, resource] of resources.entries()) {
        const resourcePath = `${path}.resources[${resourceIndex}]`;
        const {kind} = resource;
        validateOption(LEDGER_ID, `${resourcePath}.kind`, kind, [
          'buffer',
          'texture',
          'external-texture'
        ]);
        if (kind !== 'buffer') continue;
        const {id: bufferId, byteOffset = 0, byteLength} = resource;
        const buffer = this.getBuffer(bufferId, `${resourcePath}.id`);
        const {allocation} = buffer;
        validateRequirement(
          LEDGER_ID,
          byteLength !== undefined,
          `${resourcePath}.byteLength must be supplied for a declared buffer resource`
        );
        validateRange(resourcePath, byteOffset, byteLength, buffer.byteLength);
        const start = buffer.byteOffset + byteOffset;
        let spans = spansByAllocation.get(allocation.id);
        if (!spans) {
          spans = [];
          spansByAllocation.set(allocation.id, spans);
          addStorageBytes(counts, allocation.kind, allocation.byteLength);
        }
        spans.push({start, end: start + byteLength});
      }
      for (const spans of spansByAllocation.values()) counts.viewBytes += getUnionByteLength(spans);
      nodeStorage.set(id, Object.freeze(counts));
    }

    this.declaredAccounting = Object.freeze({
      declaredStorage: Object.freeze(storage),
      nodes: Object.freeze(Object.fromEntries(nodeStorage)),
      ...(declaredTransfers !== undefined && {
        declaredTransfers: this.countTransfers(declaredTransfers, 'declaredTransfers')
      })
    });
  }

  /**
   * Returns the prepared declaration and, when supplied, sums successful transfers for this run.
   * Record each completed operation once, even when access spans overlap or repeat.
   */
  getAccounting(
    observedTransfers?: readonly GPUComputationTransferRange[]
  ): GPUComputationByteAccounting {
    if (observedTransfers === undefined) return this.declaredAccounting;
    return Object.freeze({
      ...this.declaredAccounting,
      observedTransfers: this.countTransfers(observedTransfers, 'observedTransfers')
    });
  }

  private getBuffer(id: string, path: string): LogicalBuffer {
    const buffer = this.buffers.get(id);
    validateRequirement(LEDGER_ID, buffer !== undefined, `${path} must name a declared buffer`);
    return buffer;
  }

  private countTransfers(
    ranges: readonly GPUComputationTransferRange[],
    field: 'declaredTransfers' | 'observedTransfers'
  ): GPUComputationTransferBytes {
    const counts = {uploadBytes: 0, readbackBytes: 0};
    for (const [rangeIndex, range] of ranges.entries()) {
      const path = `${field}[${rangeIndex}]`;
      const {direction, buffer: bufferId, byteOffset, byteLength} = range;
      validateOption(LEDGER_ID, `${path}.direction`, direction, ['upload', 'readback']);
      const buffer = this.getBuffer(bufferId, `${path}.buffer`);
      validateRange(path, byteOffset, byteLength, buffer.byteLength);
      const key = direction === 'upload' ? 'uploadBytes' : 'readbackBytes';
      counts[key] += byteLength;
      validateMaximumCount(LEDGER_ID, `${field}.${key}`, counts[key], MAXIMUM_BYTE_COUNT);
    }
    return Object.freeze(counts);
  }
}

function validateIdentifier(id: string, ids: Pick<ReadonlySet<string>, 'has'>, path: string): void {
  validateRequirement(
    LEDGER_ID,
    typeof id === 'string' && id.length > 0 && !ids.has(id),
    `${path} must be a unique nonempty string`
  );
}

function validateRange(
  path: string,
  byteOffset: number,
  byteLength: number,
  capacity: number
): void {
  validateCapacity(LEDGER_ID, `${path}.byteOffset`, byteOffset, 0, capacity);
  validateCapacity(LEDGER_ID, `${path}.byteLength`, byteLength, 0, capacity - byteOffset);
}

function addStorageBytes(
  bytes: {residentBytes: number; transientBytes: number},
  kind: GPUComputationByteAllocation['kind'],
  byteLength: number
): void {
  if (kind === 'resident') bytes.residentBytes += byteLength;
  else bytes.transientBytes += byteLength;
}

function getUnionByteLength(spans: ByteSpan[]): number {
  spans.sort((first, second) => first.start - second.start);
  let covered = 0;
  let previousEnd = 0;
  for (const {start, end} of spans) {
    if (end <= previousEnd) continue;
    covered += end - Math.max(start, previousEnd);
    previousEnd = end;
  }
  return covered;
}
