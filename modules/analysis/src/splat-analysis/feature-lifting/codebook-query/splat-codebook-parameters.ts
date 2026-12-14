// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFieldSubset,
  captureWritableStatusFields,
  isRootObjectPrototype
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from '../../operations/splat-frame-nodes';
import {GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT} from '../gpu-splat-feature-lifting';

export const SPLAT_CODEBOOK_ENCODE_ID = 'gpu-splat-codebook-encode';
export const SPLAT_CODEBOOK_QUERY_ID = 'gpu-splat-codebook-query';

/** Bounds the number of candidates per Gaussian in the published exact search. */
export const GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT = 256;
/** Reserved uint16 index for a Gaussian without a usable assignment, also used for odd padding. */
export const GPU_SPLAT_CODEBOOK_MISSING_INDEX = 0xffff;

/** Reserve the prefix of a 256-byte-aligned binding in uint32 component addresses. */
const MAXIMUM_PACKED_FEATURE_WORD_COUNT = 0xffffffc0;
const STATUS_FIELDS = ['complete', 'inputIncomplete', 'approximation'] as const;

/** Compile-time dimensions and shared dictionary for a scene in original Gaussian row order. */
export type GPUSplatCodebookShape = {
  /** Number of scene rows, including masked or unseen rows. */
  rowCount: number;
  /** Number of contiguous scalar components of each embedding. */
  featureCount: number;
  /** Number of codebook rows in code-index order. */
  codebookCount: number;
  /** Caller-owned float32 table, contiguous components within each code. */
  codebook: GraphDataView<'float32'>;
};

/** Caller-owned one-word status for a single encoding or decoded-score stage. */
export type GPUSplatCodebookStatus = Required<
  Pick<GPUCompletenessStatusPort & GPUApproximationStatusPort, 'complete' | 'approximation'>
> & {
  /** One if the supplied source-stage status reported incomplete inputs or a loss. */
  inputIncomplete: GPUStatusScalar;
};

type SplatCodebookViews = Readonly<Record<string, GraphDataView | undefined>>;
type SplatCodebookInputStatusField =
  | (typeof STATUS_FIELDS)[number]
  | 'candidateOverflow'
  | 'precisionCullCount';

export function validateSplatCodebookShape(id: string, shape: GPUSplatCodebookShape): void {
  const {rowCount, featureCount, codebookCount, codebook} = shape;
  validateCapacity(
    id,
    'rowCount',
    rowCount,
    0,
    GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
    'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'
  );
  validateCapacity(
    id,
    'featureCount',
    featureCount,
    1,
    GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT,
    'GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT'
  );
  validateCapacity(
    id,
    'codebookCount',
    codebookCount,
    1,
    GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT,
    'GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT'
  );
  validateSplatCodebookView(id, 'codebook', codebook, 'float32', codebookCount * featureCount);
}

export function validateSplatCodebookFeatureWords(
  id: string,
  rowCount: number,
  featureCount: number
): void {
  validateMaximumCount(
    id,
    'features word count (rowCount * featureCount)',
    rowCount * featureCount,
    MAXIMUM_PACKED_FEATURE_WORD_COUNT,
    'MAXIMUM_PACKED_FEATURE_WORD_COUNT'
  );
}

export function getSplatCodebookWordCount(rowCount: number): number {
  return Math.ceil(rowCount / 2);
}

export function validateSplatCodebookRecord(id: string, path: string, value: unknown): void {
  validateRequirement(
    id,
    value != null && typeof value === 'object' && !Array.isArray(value),
    `${path} must be given as an object`
  );
}

export function snapshotSplatCodebookInputStatus(
  id: string,
  status: object | undefined,
  allowed: readonly SplatCodebookInputStatusField[]
) {
  if (status === undefined) return undefined;
  const views = snapshotSplatCodebookStatusViews(id, 'inputStatus', status, allowed);
  const {complete} = views;
  validateRequirement(
    id,
    complete !== undefined,
    'inputStatus.complete must be one packed uint32 view'
  );
  return {...views, complete};
}

export function snapshotSplatCodebookStatusViews<Field extends SplatCodebookInputStatusField>(
  id: string,
  statusPath: string,
  status: object,
  allowed: readonly Field[]
): Partial<Record<Field, GPUStatusScalar>> {
  validateSplatCodebookRecord(id, statusPath, status);
  const unsupportedField = (key: PropertyKey) =>
    `${statusPath}.${String(key)} is unsupported (accepted fields ${allowed.join(', ')})`;
  validateStatusFields(id, status, allowed, unsupportedField);
  const original = getSplatCodebookStatusDeclarations(status, allowed);
  // Read every accepted scalar once, including inputIncomplete even when initially absent.
  const captured = captureConstructionFieldSubset(
    status as Partial<Record<Field, unknown>>,
    allowed
  );
  validateStatusFields(id, status, allowed, unsupportedField);
  const current = getSplatCodebookStatusDeclarations(status, allowed);
  const views: Partial<Record<Field, GPUStatusScalar>> = {};
  for (const name of allowed) {
    const before = original.get(name);
    const after = current.get(name);
    const value = captured[name];
    const path = `${statusPath}.${name}`;
    validateRequirement(id, !before || after !== undefined, `${path} disappeared during capture`);
    // Compare declarations without calling a getter a second time. An effective data property
    // also has to name the view that was read, including when the caller supplied a Proxy.
    const stable = after
      ? before !== undefined &&
        ('value' in after
          ? 'value' in before && before.value === value && after.value === value
          : !('value' in before) &&
            before.get === after.get &&
            before.set === after.set &&
            Object.hasOwn(captured, name))
      : !Object.hasOwn(captured, name);
    validateRequirement(id, stable, `${path} changed during capture`);
    if (value !== undefined) {
      validateRequirement(id, isGraphDataView(value), `${path} must be one packed uint32 view`);
      validateSplatCodebookView(id, path, value, 'uint32', 1);
      views[name] = value;
    }
  }
  return views;
}

function getSplatCodebookStatusDeclarations(
  status: object,
  fields: readonly SplatCodebookInputStatusField[]
): Map<SplatCodebookInputStatusField, PropertyDescriptor> {
  const declarations = new Map<SplatCodebookInputStatusField, PropertyDescriptor>();
  for (
    let owner: object | null = status;
    owner !== null && !isRootObjectPrototype(owner);
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const field of fields) {
      if (declarations.has(field)) continue;
      const descriptor = Object.getOwnPropertyDescriptor(owner, field);
      if (descriptor) declarations.set(field, descriptor);
    }
  }
  return declarations;
}

export function validateSplatCodebookView<Format extends 'float32' | 'uint32'>(
  id: string,
  path: string,
  view: GraphDataView | undefined,
  format: Format,
  length: number
): asserts view is GraphDataView<Format> {
  validateRequirement(id, view != null, `${path} must be one packed ${format} view`);
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

export function snapshotSplatCodebookStatus(
  id: string,
  status: GPUSplatCodebookStatus,
  path = 'output.status'
) {
  validateSplatCodebookRecord(id, path, status);
  const snapshot = captureWritableStatusFields(id, status, STATUS_FIELDS, path);
  for (const name of STATUS_FIELDS) {
    validateSplatCodebookView(id, `${path}.${name}`, snapshot[name], 'uint32', 1);
  }
  return snapshot;
}

export function validateSplatCodebookPorts(
  id: string,
  inputs: SplatCodebookViews,
  outputs: SplatCodebookViews,
  status: GPUSplatCodebookStatus
): SplatCodebookViews {
  const statusViews = {
    'output.status.complete': status.complete,
    'output.status.inputIncomplete': status.inputIncomplete,
    'output.status.approximation': status.approximation
  };
  const writable = {...outputs, ...statusViews};
  validateGraphOutputsDisjointFromInputs(id, writable, inputs);
  validateDisjointWritableViews(id, writable, {separateDispatches: true});
  const boundOutputs = Object.fromEntries(
    Object.entries(outputs).filter(([, view]) => view && view.length > 0)
  );
  validateDisjointWritableViews(id, boundOutputs, {strictAlignedBindings: true});
  validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
  return {...inputs, ...writable};
}

export function preflightSplatCodebook<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: SplatCodebookViews,
  searchRowCount: number
): void {
  validateGraphViewsBelongToGraph(id, graph, Object.values(views));
  validateGraphChunkBindingRanges(
    graph,
    id,
    Object.fromEntries(Object.entries(views).filter(([, view]) => view && view.length > 0))
  );
  // With one packed matrix per side and top-1, this is the conservative tile ceiling used
  // by published similarity search for its per-row uint32 and float32 metadata.
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'similarity search scratch binding',
    searchRowCount * Uint32Array.BYTES_PER_ELEMENT + 255,
    'reduce rowCount or codebookCount'
  );
}
