// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUTransferMask} from '@luma-contributors/analysis/computation-record';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUCrossfilterScalarFormat} from '@luma.gl/graph/gpu-crossfilter';
import type {KeySpaceId, SelectionClause, SelectionResolution} from '../../types';
import type {GPUSelectionMaskHandle} from '../gpu-selection-backend';
import type {KeyRelation} from '../key-relations';

/** A directed GPU copy of a declared semantic relation, with fixed source and target bindings. */
export type GPUSelectionTransferBinding = {
  /** The same relation object registered on the coordinator. */
  relation: KeyRelation;
  from: KeySpaceId;
  to: KeySpaceId;
  transfer: GPUTransferMask;
  output: GraphDataView<'uint32'>;
};

/** A source clause this view can resolve. Transfers form a chain starting at sourceMask. */
export type GPUSelectionClauseBinding = {
  source: string;
  keySpace: KeySpaceId;
  field: string;
  /** Packed column imported with a live default buffer. */
  input: GraphDataView<GPUCrossfilterScalarFormat>;
  /** Optional range-mask scratch, required if a transfer reads it. */
  sourceMask?: GraphDataView<'uint32'>;
  transfers?: readonly GPUSelectionTransferBinding[];
};

/** Persistent destination for one selection, optional client view and target key space. */
export type GPUSelectionViewBinding = {
  selectionId: string;
  viewId?: string;
  keySpace: KeySpaceId;
  /** Dedicated graph, with the caller's imported buffers and no previously declared commands. */
  graph: GPUCommandGraph;
  /** Packed uint32 storage imported with a live default buffer. One flag per target key. */
  output: GraphDataView<'uint32'>;
  clauses: readonly GPUSelectionClauseBinding[];
};

/** Fixed key-space extents and view bindings. Numeric ranges are supplied during resolution. */
export type GPUCrossfilterMaskBackendProps = {
  keySpaces: Readonly<Record<KeySpaceId, number>>;
  views: readonly GPUSelectionViewBinding[];
};

/** The resident view is reused for later successful resolutions of the same binding. */
export type GPUSelectionMaskResolutionResult =
  | {status: 'empty'}
  | {status: 'unknown'; reason: string}
  | {
      status: 'ok';
      mask: GPUSelectionMaskHandle & {buffer: GraphDataView<'uint32'>};
    };

/** Applicable clauses and their semantic paths in a coordinator resolution request. */
export type GPUSelectionMaskRequest = {
  selectionId: string;
  viewId?: string;
  keySpace: KeySpaceId;
  keyCount: number;
  resolution: SelectionResolution;
  clauses: readonly {
    clause: SelectionClause;
    keyCount?: number;
    path?: readonly {
      relation: KeyRelation;
      from: KeySpaceId;
      to: KeySpaceId;
      fromKeyCount?: number;
      toKeyCount?: number;
      unavailableReason?: string;
    }[];
  }[];
};

/** Optional coordinator backend for resolving a selection without materializing CPU keys. */
export interface GPUSelectionMaskResolver {
  resolveSelectionMask(request: GPUSelectionMaskRequest): GPUSelectionMaskResolutionResult;
}
