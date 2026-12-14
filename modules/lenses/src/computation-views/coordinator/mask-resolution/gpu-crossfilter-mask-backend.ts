// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  getViewElementOffset,
  type CompiledGPUCommandGraph,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
import {
  GPUCrossfilterSelection,
  type GPUCrossfilterScalarFormat
} from '@luma.gl/graph/gpu-crossfilter';
import {
  createFillNode,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import type {KeySpaceId} from '../../types';
import type {KeyRelation} from '../key-relations';
import type {
  GPUCrossfilterMaskBackendProps,
  GPUSelectionClauseBinding,
  GPUSelectionMaskRequest,
  GPUSelectionMaskResolutionResult,
  GPUSelectionMaskResolver,
  GPUSelectionViewBinding
} from './mask-resolution-types';
import {
  getSelectionStorageIdentity,
  validateSelectionBufferBacking,
  validateSelectionStorageAliases
} from './selection-mask-storage';
import {getSelectionTransferBindings} from './selection-transfer-bindings';

const CONTRIBUTOR_ID = 'gpu-crossfilter-mask-backend';
// Published crossfilter range dispatches use one dimension of 256-thread workgroups.
const RANGE_WORKGROUP_SIZE = 256;
const SCALAR_FORMATS = ['float32', 'sint32', 'uint32'] as const;

type Range = readonly [number, number];
type MaskAction = 'start' | 'carry' | 'and' | 'or' | 'zero';
const PREFIX_ACTIONS = ['carry', 'and', 'or'] as const;
const ALL_ROWS = 'all';
const NO_ROWS = 'none';
const FLOAT32_WORD = new DataView(new ArrayBuffer(Float32Array.BYTES_PER_ELEMENT));
type PreparedTransfer = {
  relation: KeyRelation;
  from: KeySpaceId;
  to: KeySpaceId;
  fromKeyCount: number;
  toKeyCount: number;
  output: GraphDataView<'uint32'>;
  nodes: readonly GPUCommandNode[];
  recordAnnotations: () => void;
};
type PreparedClause = Pick<GPUSelectionClauseBinding, 'field' | 'input' | 'sourceMask'> & {
  index: number;
  transfers: PreparedTransfer[];
};
type PreparedView = {
  graph: GPUCommandGraph;
  output: GraphDataView<'uint32'>;
  clauses: Map<string, PreparedClause>;
  actions: (MaskAction | undefined)[];
  selections: GPUCrossfilterSelection[];
  compiled?: CompiledGPUCommandGraph;
  compileFailure?: {error: unknown};
  generation: number;
};

/**
 * Resolves coordinator ranges and all-row clauses on dedicated, reusable GPU graphs.
 * Compile-time bindings are the key-space extents, packed fields, directed transfer chains
 * and persistent outputs. Per request, only applicable slots, range endpoints and the logical
 * operation change. The caller owns all supplied buffers and destroys this backend before
 * releasing them. Result handles refer to the latest successful submission for their view.
 */
export class GPUCrossfilterMaskBackend implements GPUSelectionMaskResolver {
  readonly estimatedCommandNodeCount: number;
  private readonly keySpaces: ReadonlyMap<KeySpaceId, number>;
  private readonly views = new Map<string, PreparedView>();
  private destroyed = false;

  constructor(props: GPUCrossfilterMaskBackendProps) {
    this.keySpaces = new Map(Object.entries(props.keySpaces));
    for (const [keySpace, keyCount] of this.keySpaces) {
      validateCapacity(CONTRIBUTOR_ID, `keySpaces[${keySpace}]`, keyCount, 0);
    }
    // The first range can write directly unless it has caller-supplied scratch.
    // Later slots need start, carry, and, or. Only float32 can round to an empty interval.
    this.estimatedCommandNodeCount = props.views.reduce(
      (total, view) =>
        total +
        view.clauses.reduce(
          (viewCount, clause, index) =>
            viewCount +
            1 +
            (index > 0 ? 4 : Number(Boolean(clause.sourceMask))) +
            Number(clause.input?.format === 'float32') +
            2 * (clause.transfers?.length ?? 0),
          0
        ),
      0
    );
    validateCommandNodeBudget(CONTRIBUTOR_ID, this.estimatedCommandNodeCount);

    const graphs = new Set<GPUCommandGraph>();
    const writable: Record<string, GraphDataView<'uint32'>> = {};
    const readOnly: Record<string, GraphDataView> = {};
    for (const [index, view] of props.views.entries()) {
      const path = `views[${index}]`;
      const {selectionId, viewId, keySpace, graph, output} = view;
      const key = getViewKey(selectionId, viewId, keySpace);
      validateRequirement(
        CONTRIBUTOR_ID,
        !this.views.has(key),
        `${path} must have a unique selection, view and key space`
      );
      validateRequirement(
        CONTRIBUTOR_ID,
        !graphs.has(graph),
        `${path}.graph must be dedicated to one view binding`
      );
      validateRequirement(
        CONTRIBUTOR_ID,
        graph.device.type === 'webgpu',
        `${path}.graph must use a WebGPU device`
      );
      graphs.add(graph);
      const keyCount = this.getKeyCount(keySpace, `${path}.keySpace`);
      validateView(graph, output, ['uint32'], keyCount, `${path}.output`);
      writable[`${path}.output`] = output;
      const clauses = this.prepareClauses(view, path, readOnly, writable);
      this.views.set(key, {graph, output, clauses, actions: [], selections: [], generation: 0});
    }
    validateSelectionStorageAliases(CONTRIBUTOR_ID, writable, readOnly);
  }

  resolveSelectionMask(request: GPUSelectionMaskRequest): GPUSelectionMaskResolutionResult {
    validateRequirement(CONTRIBUTOR_ID, !this.destroyed, 'backend must be live to resolve a mask');
    if (!request.clauses.length) return {status: 'empty'};
    const {selectionId, viewId, keySpace, keyCount, resolution} = request;
    const view = this.views.get(getViewKey(selectionId, viewId, keySpace));
    if (!view) {
      return unknown(
        `no persistent output for selection "${selectionId}" and key space "${keySpace}" (view ${viewId ?? '(none)'})`
      );
    }
    if (keyCount !== view.output.length) {
      return unknown(
        `keyCount for target "${keySpace}" must be ${view.output.length}, received ${keyCount}`
      );
    }
    const active = new Map<number, Range | typeof ALL_ROWS | typeof NO_ROWS>();
    for (const {clause, keyCount: sourceKeyCount, path} of request.clauses) {
      const {source, keySpace: sourceKeySpace, predicate} = clause;
      const label = `clause "${source}" in "${sourceKeySpace}"`;
      const binding = view.clauses.get(getClauseKey(source, sourceKeySpace));
      if (!binding) return unknown(`${label} has no GPU binding`);
      if (sourceKeyCount !== undefined && sourceKeyCount !== binding.input.length) {
        return unknown(
          `${label} keyCount must be ${binding.input.length}, received ${sourceKeyCount}`
        );
      }
      if (predicate.kind === 'keys') {
        return unknown(`${label} uses explicit keys and requires a bound range or all predicate`);
      }
      if (predicate.kind === 'range' && predicate.field !== binding.field) {
        return unknown(
          `${label} range field must be "${binding.field}", received "${predicate.field}"`
        );
      }
      const range =
        predicate.kind === 'all' ? ALL_ROWS : getPackedRange(binding.input.format, predicate.range);
      if (range === undefined) {
        return unknown(
          `${label} range must have ordered, finite endpoints representable as ${binding.input.format}`
        );
      }
      const pathIssue = getPathIssue(path, binding.transfers, keySpace);
      if (pathIssue !== undefined) return unknown(`${label} ${pathIssue}`);
      active.set(binding.index, range);
    }

    if (keyCount > 0) {
      const compiled = prepareView(view);
      // Every request is validated before writing range controls, encoding or submitting.
      let hasPrefix = false;
      for (const [index, selection] of view.selections.entries()) {
        const range = active.get(index);
        if (range === undefined) {
          view.actions[index] = hasPrefix ? 'carry' : undefined;
          continue;
        }
        if (range === NO_ROWS) {
          view.actions[index] = hasPrefix && resolution === 'union' ? 'carry' : 'zero';
        } else {
          if (range === ALL_ROWS) selection.clear();
          else selection.setRange(range);
          view.actions[index] = hasPrefix ? (resolution === 'union' ? 'or' : 'and') : 'start';
        }
        hasPrefix = true;
      }
      const device = view.graph.device;
      const encoder = device.createCommandEncoder();
      let commands: ReturnType<typeof encoder.finish>;
      try {
        compiled.encode(encoder, {parameters: undefined});
        commands = encoder.finish();
      } catch (error) {
        encoder.destroy();
        throw error;
      }
      device.submit(commands);
    }
    return {
      status: 'ok',
      mask: {keySpace, keyCount, buffer: view.output, generation: ++view.generation}
    };
  }

  /** Releases compiled graphs and crossfilter controls while retaining caller-owned buffers. */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const view of this.views.values()) {
      view.compiled?.destroy();
      for (const selection of view.selections) selection.destroy();
    }
    this.views.clear();
  }

  private getKeyCount(keySpace: KeySpaceId, path: string): number {
    const count = this.keySpaces.get(keySpace);
    validateRequirement(
      CONTRIBUTOR_ID,
      count !== undefined,
      `${path} must name a declared key space, received "${keySpace}"`
    );
    return count;
  }

  private prepareClauses(
    view: GPUSelectionViewBinding,
    path: string,
    readOnly: Record<string, GraphDataView>,
    writable: Record<string, GraphDataView<'uint32'>>
  ): Map<string, PreparedClause> {
    const {graph} = view;
    const clauses = new Map<string, PreparedClause>();
    const scratch: GraphDataView<'uint32'>[] = [];
    const nodeIds = new Set<string>();
    if (view.output.length > 0) {
      for (const [index, clause] of view.clauses.entries()) {
        const id = getClauseNodePrefix(index);
        if ((clause.input?.length ?? 0) > 0) nodeIds.add(`${id}-range`);
        if (index > 0 || clause.sourceMask) nodeIds.add(`${id}-start`);
        if (clause.input?.format === 'float32') nodeIds.add(`${id}-zero`);
        if (index > 0) {
          for (const action of PREFIX_ACTIONS) nodeIds.add(`${id}-${action}`);
        }
      }
    }
    const {limits} = graph.device;
    for (const [index, clause] of view.clauses.entries()) {
      const clausePath = `${path}.clauses[${index}]`;
      const {source, keySpace, field, input, sourceMask} = clause;
      const key = getClauseKey(source, keySpace);
      validateRequirement(
        CONTRIBUTOR_ID,
        !clauses.has(key),
        `${clausePath} must have a unique source and key space`
      );
      const keyCount = this.getKeyCount(keySpace, `${clausePath}.keySpace`);
      validateView(graph, input, SCALAR_FORMATS, keyCount, `${clausePath}.input`);
      validateCapacity(
        CONTRIBUTOR_ID,
        `${clausePath}.input.length`,
        keyCount,
        0,
        RANGE_WORKGROUP_SIZE * limits.maxComputeWorkgroupsPerDimension
      );
      readOnly[`${clausePath}.input`] = input;
      if (sourceMask) {
        validateView(graph, sourceMask, ['uint32'], keyCount, `${clausePath}.sourceMask`, true);
        writable[`${clausePath}.sourceMask`] = sourceMask;
        scratch.push(sourceMask);
      }
      let previousKeySpace = keySpace;
      let previousMask = sourceMask;
      const transfers = (clause.transfers ?? []).map((binding, transferIndex): PreparedTransfer => {
        const transferPath = `${clausePath}.transfers[${transferIndex}]`;
        const {relation, from, to, output, transfer} = binding;
        validateRequirement(
          CONTRIBUTOR_ID,
          from === previousKeySpace,
          `${transferPath}.from must be "${previousKeySpace}"`
        );
        validateRequirement(
          CONTRIBUTOR_ID,
          previousMask !== undefined,
          `${clausePath}.sourceMask must be supplied for transfers`
        );
        validateRequirement(
          CONTRIBUTOR_ID,
          (relation.from === from && relation.to === to) ||
            (relation.to === from && relation.from === to),
          `${transferPath}.relation endpoints must match "${from}" and "${to}"`
        );
        const targetCount = this.getKeyCount(to, `${transferPath}.to`);
        validateView(graph, output, ['uint32'], targetCount, `${transferPath}.output`, true);
        let prepared: Pick<PreparedTransfer, 'nodes' | 'recordAnnotations'>;
        try {
          prepared = transfer.prepareCommandNodes(graph);
        } catch (error) {
          throw new Error(
            `${CONTRIBUTOR_ID} ${transferPath}.transfer must be bound to this graph within device limits`,
            {cause: error}
          );
        }
        const bindings = getSelectionTransferBindings(
          `${CONTRIBUTOR_ID} ${transferPath}`,
          prepared.nodes
        );
        validateRequirement(
          CONTRIBUTOR_ID,
          bindings.source === previousMask,
          `${transferPath}.transfer source must be the preceding mask view`
        );
        validateRequirement(
          CONTRIBUTOR_ID,
          bindings.target === output,
          `${transferPath}.transfer target must be its declared output view`
        );
        for (const {id} of prepared.nodes) {
          validateRequirement(
            CONTRIBUTOR_ID,
            !nodeIds.has(id),
            `${transferPath}.transfer node id "${id}" must be unique in the view graph`
          );
          nodeIds.add(id);
        }
        for (const [relationIndex, relationView] of bindings.relationViews.entries()) {
          const relationPath = `${transferPath}.transfer.relation[${relationIndex}]`;
          validateView(graph, relationView, ['uint32'], relationView.length, relationPath);
          readOnly[relationPath] = relationView;
        }
        writable[`${transferPath}.output`] = output;
        scratch.push(output);
        const fromKeyCount = previousMask.length;
        previousKeySpace = to;
        previousMask = output;
        return {relation, from, to, fromKeyCount, toKeyCount: targetCount, output, ...prepared};
      });
      validateRequirement(
        CONTRIBUTOR_ID,
        previousKeySpace === view.keySpace,
        `${clausePath}.transfers must end in key space "${view.keySpace}"`
      );
      clauses.set(key, {index, field, input, sourceMask, transfers});
    }
    const outputStorage = getSelectionStorageIdentity(view.output);
    validateRequirement(
      CONTRIBUTOR_ID,
      scratch.every(view => getSelectionStorageIdentity(view) !== outputStorage),
      `${path}.output must use separate storage from selection scratch`
    );
    return clauses;
  }
}

function getPathIssue(
  path: GPUSelectionMaskRequest['clauses'][number]['path'],
  transfers: readonly PreparedTransfer[],
  keySpace: KeySpaceId
): string | undefined {
  const pathMismatch = `requires a prebound directed relation path to "${keySpace}"`;
  const unavailable = path?.find(step => step.unavailableReason !== undefined)?.unavailableReason;
  if (unavailable !== undefined) return unavailable;
  if (!path || path.length !== transfers.length) return pathMismatch;
  for (const [index, step] of path.entries()) {
    const transfer = transfers[index];
    if (
      step.relation !== transfer.relation ||
      step.from !== transfer.from ||
      step.to !== transfer.to
    ) {
      return pathMismatch;
    }
    if (step.fromKeyCount !== undefined && step.fromKeyCount !== transfer.fromKeyCount) {
      return `path keyCount for "${step.from}" must be ${transfer.fromKeyCount}, received ${step.fromKeyCount}`;
    }
    if (step.toKeyCount !== undefined && step.toKeyCount !== transfer.toKeyCount) {
      return `path keyCount for "${step.to}" must be ${transfer.toKeyCount}, received ${step.toKeyCount}`;
    }
  }
  return undefined;
}

function prepareView(view: PreparedView): CompiledGPUCommandGraph {
  if (view.compiled) return view.compiled;
  if (view.compileFailure) throw view.compileFailure.error;
  const {graph, output} = view;
  try {
    let prefix: GraphDataView<'uint32'> | undefined;
    for (const clause of view.clauses.values()) {
      const {index, input, sourceMask, transfers} = clause;
      const id = getClauseNodePrefix(index);
      const destination =
        index + 1 === view.clauses.size
          ? output
          : createTransientView(graph, `${id}-prefix`, 'uint32', output.length);
      // The first native range already produces canonical flags. Write the prefix (or a
      // single-clause view's final output) directly, keeping supplied transfer scratch intact.
      const rangeMask =
        sourceMask ??
        (index === 0
          ? destination
          : createTransientView(graph, `${id}-range-mask`, 'uint32', input.length));
      const selection = new GPUCrossfilterSelection(
        graph,
        {kind: 'range', id, input, mask: rangeMask},
        {id: `${id}-range`}
      );
      view.selections.push(selection);
      selection.addToGraph(graph);
      const isActive = () => {
        const action = view.actions[index];
        return action === 'start' || action === 'and' || action === 'or';
      };
      let mask = rangeMask;
      for (const transfer of transfers) {
        graph.add(transfer.nodes.map(node => conditionComputeNode(node, isActive)));
        transfer.recordAnnotations();
        mask = transfer.output;
      }
      // Before the first applicable slot no prefix is read. Afterwards each stage writes
      // either a conjunction, disjunction, or a copy of the previous prefix.
      const addMask = (action: MaskAction, inputs: GraphDataView<'uint32'>[]) => {
        const operation = action === 'or' ? 'or' : 'and';
        const nodes = new GPUMask({
          id: `${id}-${action}`,
          inputs,
          output: destination,
          operation
        }).getCommandNodes(graph);
        graph.add(
          nodes.map(node => conditionComputeNode(node, () => view.actions[index] === action))
        );
      };
      if (mask !== destination) addMask('start', [mask]);
      if (input.format === 'float32') {
        graph.add(
          conditionComputeNode(
            createFillNode(graph, {
              id: `${id}-zero`,
              operation: 'GPUCrossfilterMaskBackend',
              view: destination,
              type: 'u32',
              value: '0u'
            }),
            () => view.actions[index] === 'zero'
          )
        );
      }
      if (prefix) {
        for (const action of PREFIX_ACTIONS) {
          addMask(action, action === 'carry' ? [prefix] : [prefix, mask]);
        }
      }
      prefix = destination;
    }
    view.compiled = graph.compile();
    return view.compiled;
  } catch (error) {
    // A borrowed graph has no declaration rollback. Keep the original error and release controls.
    view.compileFailure = {error};
    for (const selection of view.selections) selection.destroy();
    view.selections.length = 0;
    throw error;
  }
}

function conditionComputeNode(node: GPUCommandNode, evaluate: () => boolean): GPUCommandNode {
  validateRequirement(
    CONTRIBUTOR_ID,
    node.type === 'compute',
    `node "${node.id}" must be compute work`
  );
  return {...node, condition: {id: `${node.id}-selection`, source: 'cpu', evaluate}};
}

function validateView(
  graph: GPUCommandGraph,
  view: GraphDataView,
  formats: readonly GPUCrossfilterScalarFormat[],
  length: number,
  path: string,
  allowTransient = false
): void {
  validateSinglePackedView(view, formats, `${CONTRIBUTOR_ID} ${path}`);
  validateViewLength(CONTRIBUTOR_ID, path, view, length);
  validateGraphViewsBelongToGraph(`${CONTRIBUTOR_ID} ${path}`, graph, [view]);
  validateSelectionBufferBacking(CONTRIBUTOR_ID, path, view, allowTransient);
  validateRequirement(
    CONTRIBUTOR_ID,
    Boolean(view.buffer.usage & Buffer.STORAGE),
    `${path} requires STORAGE buffer usage`
  );
  const bytesPerWord = Uint32Array.BYTES_PER_ELEMENT;
  const bindingBytes = (getViewElementOffset(view) + Math.max(1, view.length)) * bytesPerWord;
  validateGPUStorageBindingByteLength(
    graph.device,
    CONTRIBUTOR_ID,
    path,
    bindingBytes,
    'reduce the bound row count'
  );
  validateRequirement(
    CONTRIBUTOR_ID,
    view.byteOffset + Math.max(1, view.length) * bytesPerWord <= view.buffer.byteLength,
    `${path} buffer must cover its rows and at least one storage word`
  );
}

function getPackedRange(
  format: GPUCrossfilterScalarFormat,
  range: Range
): Range | typeof NO_ROWS | undefined {
  const [minimum, maximum] = range;
  if (!(minimum <= maximum)) return undefined;
  if (format === 'float32') {
    const roundedMinimum = Math.fround(minimum);
    const roundedMaximum = Math.fround(maximum);
    if (!Number.isFinite(roundedMinimum) || !Number.isFinite(roundedMaximum)) return undefined;
    const lower = -floorFloat32(-minimum, -roundedMinimum);
    const upper = floorFloat32(maximum, roundedMaximum);
    if (lower > upper) return NO_ROWS;
    return Number.isFinite(lower) && Number.isFinite(upper) ? [lower, upper] : undefined;
  }
  const lowerLimit = format === 'sint32' ? -0x80000000 : 0;
  const upperLimit = format === 'sint32' ? 0x7fffffff : 0xffffffff;
  const valid =
    Number.isInteger(minimum) &&
    Number.isInteger(maximum) &&
    minimum >= lowerLimit &&
    maximum <= upperLimit;
  return valid ? range : undefined;
}

/** Steps one float32 toward negative infinity only when nearest rounding overshot. */
function floorFloat32(value: number, rounded: number): number {
  if (rounded <= value) return rounded;
  FLOAT32_WORD.setFloat32(0, rounded);
  const bits = FLOAT32_WORD.getUint32(0);
  // A small negative value can round to -0. The sign bit still gives the right direction.
  FLOAT32_WORD.setUint32(0, bits >>> 31 ? bits + 1 : bits - 1);
  return FLOAT32_WORD.getFloat32(0);
}

function getClauseNodePrefix(index: number): string {
  return `${CONTRIBUTOR_ID}-clause-${index}`;
}

function getViewKey(selectionId: string, viewId: string | undefined, keySpace: KeySpaceId): string {
  return JSON.stringify([selectionId, viewId, keySpace]);
}

function getClauseKey(source: string, keySpace: KeySpaceId): string {
  return JSON.stringify([source, keySpace]);
}

function unknown(reason: string): Extract<GPUSelectionMaskResolutionResult, {status: 'unknown'}> {
  return {status: 'unknown', reason: `${CONTRIBUTOR_ID} ${reason}`};
}
