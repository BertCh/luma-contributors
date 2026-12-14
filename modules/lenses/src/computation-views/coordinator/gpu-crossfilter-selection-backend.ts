// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView,
  type GPUCommandGraph,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUTransferMask} from '@luma-contributors/analysis/computation-record';
import type {
  GPUCrossfilter,
  GPUCrossfilterMask,
  GPUCrossfilterView
} from '@luma.gl/graph/gpu-crossfilter';
import type {KeySpaceId, SelectionClause} from '../types';
import type {GPUSelectionBackend, GPUSelectionMaskHandle} from './gpu-selection-backend';
import {getSelectionTransferBindings} from './mask-resolution/selection-transfer-bindings';

/** Source-to-dimension mapping for one row domain; writes must complete before the hook returns. */
export type GPUCrossfilterSelectionKeySpace = {
  keyCount: number;
  dimensions: Record<string, string>;
};

/** Fixed GPUTransferMask binding; output must be persistent and belong to the crossfilter graph. */
export type GPUCrossfilterSelectionRelation = {
  from: KeySpaceId;
  to: KeySpaceId;
  transfer: GPUTransferMask;
  output: GraphDataView<'uint32'>;
};

/** Construction contract for a dedicated, not-yet-compiled crossfilter graph. */
export type GPUCrossfilterSelectionBackendProps = {
  crossfilter: GPUCrossfilter;
  keySpaces: Record<KeySpaceId, GPUCrossfilterSelectionKeySpace>;
  relations?: Record<string, GPUCrossfilterSelectionRelation>;
  minimumKeyCount?: number;
};

/**
 * GPU brushing for key spaces above the CPU budget (65,536), including spatial concepts pages.
 *
 * Call crossfilter.addToGraph() first, then construct this adapter before compiling. The adapter
 * owns compilation/submission of that dedicated void-parameter graph and its packed count buffer.
 * Publish persistent mask storage (set the crossfilter's outputMask).
 * Call destroy() before destroying the caller-owned crossfilter and imported buffers.
 *
 * A source maps to dimensions[source]. For excludeSource, register a crossfilter view with that
 * dimension and includeOwnSelection: false (implicit for histogram and group views). Its
 * getViewMask() is the effective mask; undefined means all rows. Without exclusion, the
 * crossfilter.mask is used. Spaces with
 * no dimensions are relation targets and use their unique incoming relation output. One
 * crossfilter shares one row topology; distinct target topologies belong to transfer outputs.
 *
 * Handle.buffer is a GraphDataView or GraphVectorView, preserving offsets/chunk boundaries and
 * allowing downstream graph consumers without readback. Relation sources must bind that exact
 * logical view. Relations execute in declaration order; declare upstream transfers first.
 * Changes upload only flags/control data. readCounts() performs one packed readback for all
 * spaces; no per-frame mask readback occurs. Use GPUCrossfilterMaskBackend for coordinator clauses.
 */
export class GPUCrossfilterSelectionBackend implements GPUSelectionBackend {
  readonly kind = 'gpu';
  private readonly props: GPUCrossfilterSelectionBackendProps;
  private readonly minimumKeyCount: number;
  private generation = 0;
  private submittedGeneration = -1;
  private compiled?: CompiledGPUCommandGraph;
  private reductionDeclarationCollision?: Error;
  private counts?: {buffer: Buffer; view: GraphDataView<'uint32'>};
  private readonly ownedBuffers: Buffer[] = [];
  private readonly allRows = new Map<string, GraphDataView<'uint32'>>();
  private readonly relationSources = new Map<string, unknown>();
  private destroyed = false;

  /** Borrows the crossfilter, source dimensions and fixed relation bindings. */
  constructor(props: GPUCrossfilterSelectionBackendProps) {
    this.props = props;
    this.minimumKeyCount = props.minimumKeyCount ?? 65537;
  }

  /** Accepts declared key spaces with an exact, finite integer size above the GPU threshold. */
  accepts(keySpace: KeySpaceId, keyCount: number): boolean {
    return (
      Number.isInteger(keyCount) &&
      keyCount >= 0 &&
      keyCount >= this.minimumKeyCount &&
      this.props.keySpaces[keySpace]?.keyCount === keyCount
    );
  }

  /** Updates a range dimension; explicit keys and other predicate/dimension pairs throw. */
  setClause(clause: SelectionClause): void {
    this.assertAvailable();
    const space = this.getSpace(clause.keySpace);
    const dimensionId = space.dimensions[clause.source];
    const dimension = this.props.crossfilter.dimensions.find(
      candidate => candidate.id === dimensionId
    );
    if (!dimension)
      throw new Error(`No crossfilter dimension for source ${clause.source} in ${clause.keySpace}`);
    if (clause.predicate.kind === 'range' && dimension.kind === 'range') {
      this.props.crossfilter.setRange(dimensionId, clause.predicate.range);
    } else {
      // Explicit key sets need an external dimension, which the published crossfilter lacks.
      throw new Error(
        `Unsupported ${clause.predicate.kind} predicate for ${dimension.kind} dimension ${dimensionId}`
      );
    }
    this.generation++;
  }

  /** Deactivates every dimension owned by this source across declared spaces. */
  clearSource(source: string): void {
    this.assertAvailable();
    for (const dimensionId of new Set(
      Object.values(this.props.keySpaces).flatMap(space =>
        space.dimensions[source] ? [space.dimensions[source]] : []
      )
    )) {
      // Fail loudly for an unknown dimension: the crossfilter rejects it.
      this.props.crossfilter.clear(dimensionId);
      this.generation++;
    }
  }

  /** Submits pending work and returns the source-excluding GPU view, without reading any flags. */
  getMask(keySpace: KeySpaceId, options: {excludeSource?: string} = {}): GPUSelectionMaskHandle {
    const buffer = this.resolveMask(keySpace, options.excludeSource);
    this.submit();
    return {
      keySpace,
      keyCount: this.getSpace(keySpace).keyCount,
      buffer,
      generation: this.generation
    };
  }

  /** Runs the declared fixed-binding transfer (index/CSR, any/count) entirely on the GPU. */
  transferMask(mask: GPUSelectionMaskHandle, relationId: string): GPUSelectionMaskHandle {
    this.assertAvailable();
    const relation = this.props.relations?.[relationId];
    if (!relation || relation.from !== mask.keySpace)
      throw new Error(`Unknown or incompatible selection relation ${relationId}`);
    this.prepare();
    if (
      mask.keyCount !== this.getSpace(relation.from).keyCount ||
      this.relationSources.get(relationId) !== mask.buffer
    )
      throw new Error(`Relation ${relationId} requires its declared source mask view`);
    this.generation++;
    this.submit();
    return {
      keySpace: relation.to,
      keyCount: this.getSpace(relation.to).keyCount,
      buffer: relation.output,
      generation: this.generation
    };
  }

  /** Reads all nonzero selection counts in one packed GPU readback. */
  async readCounts(): Promise<Record<KeySpaceId, number>> {
    this.submit();
    const bytes = await this.counts!.buffer.readAsync();
    const counts = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return Object.fromEntries(
      Object.keys(this.props.keySpaces).map((keySpace, index) => [keySpace, counts[index]])
    );
  }

  /** Releases only adapter-owned compilation and buffers; borrowed inputs remain caller-owned. */
  destroy(): void {
    if (this.destroyed) return;
    this.compiled?.destroy();
    for (const buffer of this.ownedBuffers) buffer.destroy();
    this.destroyed = true;
  }

  private getSpace(keySpace: string): GPUCrossfilterSelectionKeySpace {
    const space = this.props.keySpaces[keySpace];
    if (!space) throw new Error(`Unknown selection key space ${keySpace}`);
    return space;
  }

  private resolveMask(keySpace: string, excludeSource?: string): GPUCrossfilterMask {
    this.assertAvailable();
    const space = this.getSpace(keySpace);
    let mask: GPUCrossfilterMask | undefined;
    if (excludeSource) {
      const dimension = space.dimensions[excludeSource];
      const view =
        dimension &&
        this.props.crossfilter.views.find(
          candidate => candidate.dimension === dimension && excludesOwnSelection(candidate)
        );
      if (!view)
        throw new Error(`No self-excluding crossfilter view for ${excludeSource} in ${keySpace}`);
      mask = this.props.crossfilter.getViewMask(view.id);
      if (!mask) {
        // Preparation checks transfers before reserving the fallback buffer.
        this.prepare(keySpace);
        mask = this.getAllRows(keySpace);
      }
    } else if (Object.keys(space.dimensions).length) mask = this.props.crossfilter.mask;
    else {
      const incoming = Object.values(this.props.relations ?? {}).filter(
        relation => relation.to === keySpace
      );
      if (incoming.length !== 1)
        throw new Error(
          `Selection space ${keySpace} requires exactly one incoming relation or source dimensions`
        );
      mask = incoming[0].output;
    }
    if (mask.length !== space.keyCount)
      throw new Error(`Crossfilter mask length differs from key space ${keySpace}`);
    const chunks = mask instanceof GraphVectorView ? mask.chunks.map(chunk => chunk.data) : [mask];
    if (chunks.some(chunk => chunk.buffer.transient))
      throw new Error('GPU selection handles require persistent masks; set outputMask');
    return mask;
  }

  private getAllRows(keySpace: string): GraphDataView<'uint32'> {
    let view = this.allRows.get(keySpace);
    if (!view) {
      if (this.compiled)
        throw new Error('Register self-excluding views before compiling the selection graph');
      view = this.importValues(
        `all-${keySpace}`,
        new Uint32Array(this.getSpace(keySpace).keyCount).fill(1)
      ).view;
      this.allRows.set(keySpace, view);
    }
    return view;
  }

  /** True when a self-excluding view of this space has no mask and falls back to all rows. */
  private needsAllRows(keySpace: string, isCrossfilterMask: boolean): boolean {
    if (!isCrossfilterMask) return true;
    const dimensionIds = new Set(Object.values(this.getSpace(keySpace).dimensions));
    return this.props.crossfilter.views.some(
      view =>
        view.dimension !== undefined &&
        dimensionIds.has(view.dimension) &&
        excludesOwnSelection(view) &&
        this.props.crossfilter.getViewMask(view.id) === undefined
    );
  }

  private importValues(
    name: string,
    values: Uint32Array
  ): {buffer: Buffer; view: GraphDataView<'uint32'>} {
    const graph = this.props.crossfilter.graph;
    const buffer = graph.device.createBuffer({
      id: `${this.props.crossfilter.id}-selection-${name}`,
      data: values,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    try {
      const handle = graph.importBuffer(
        {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const view = graph.createDataView(handle, {format: 'uint32', length: values.length});
      this.ownedBuffers.push(buffer);
      return {buffer, view};
    } catch (error) {
      buffer.destroy();
      throw error;
    }
  }

  private prepare(allRowsKeySpace?: KeySpaceId): void {
    this.assertAvailable();
    if (this.compiled) return;
    if (this.reductionDeclarationCollision) throw this.reductionDeclarationCollision;
    const graph = this.props.crossfilter.graph;
    const relations = Object.entries(this.props.relations ?? {}).map(([relationId, relation]) => {
      this.getSpace(relation.from);
      if (
        relation.output.length !== this.getSpace(relation.to).keyCount ||
        relation.output.buffer.transient
      )
        throw new Error(
          `Relation ${relationId} needs persistent output matching its target key space`
        );
      const {nodes, recordAnnotations} = relation.transfer.prepareCommandNodes(graph);
      const {source, target} = getSelectionTransferBindings(`Relation ${relationId}`, nodes);
      if (target !== relation.output)
        throw new Error(`Relation ${relationId} output differs from its transfer target`);
      return {relationId, nodes, source, recordAnnotations};
    });
    const transferIds = new Set<string>();
    const endPreflight = new Error();
    for (const {nodes} of relations) {
      for (const {id} of nodes) {
        if (transferIds.has(id))
          throw new Error(`GPUCommandGraph node id "${id}" is already in use`);
        // luma.gl 10 checks IDs before reading workload fields or installing a node.
        // Stop at that boundary to check the borrowed graph without reserving the ID.
        try {
          graph.addComputePass({
            id,
            workload: {
              get commandCount(): number {
                throw endPreflight;
              }
            },
            compile: () => ({encode() {}})
          });
        } catch (error) {
          if (error !== endPreflight) throw error;
        }
        transferIds.add(id);
      }
    }
    const keySpaces = Object.keys(this.props.keySpaces).map(keySpace => ({
      keySpace,
      reductionId: `${this.props.crossfilter.id}-selection-count-${keySpace}`
    }));
    for (const {keySpace, reductionId} of keySpaces) {
      // luma.gl 10.0.0 uses a single clear node for an empty reduction.
      if (this.getSpace(keySpace).keyCount !== 0) continue;
      const clearId = `${reductionId}-clear`;
      if (transferIds.has(clearId))
        throw new Error(`GPUCommandGraph node id "${clearId}" is already in use`);
    }
    if (allRowsKeySpace !== undefined) this.getAllRows(allRowsKeySpace);
    // Published luma.gl checks resource IDs at insertion. Reuse successful imports so a retry
    // can reach the original failure if a later import collides.
    this.counts ??= this.importValues('counts', new Uint32Array(keySpaces.length));
    const packed = this.counts.view;
    const reductions = keySpaces.map(({keySpace, reductionId}, index) => {
      const space = this.getSpace(keySpace);
      const mask = this.resolveMask(keySpace);
      // The crossfilter mask is canonical 0/1, so its sum is the count. A relation target may
      // hold counts above one (GPUTransferMask count mode), so it sums ones under the mask.
      const isCrossfilterMask = Object.keys(space.dimensions).length > 0;
      if (this.needsAllRows(keySpace, isCrossfilterMask)) this.getAllRows(keySpace);
      return new GPUReduction({
        id: reductionId,
        input: isCrossfilterMask ? getCountInput(graph, mask) : this.getAllRows(keySpace),
        mask: isCrossfilterMask ? undefined : mask,
        output: graph.createDataView(packed.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset: index * 4
        }),
        operation: 'sum'
      });
    });
    // Reductions reserve scratch while generating node IDs. A public graph declaration
    // transaction upstream would make the imports, scratch and node reservations atomic.
    try {
      const reductionNodes = reductions.map(reduction => reduction.getCommandNodes(graph));
      for (const {relationId, nodes, source} of relations) {
        graph.add(nodes);
        this.relationSources.set(relationId, source);
      }
      for (const nodes of reductionNodes) graph.add(nodes);
    } catch (error) {
      // Replaying a partial declaration could mask the original collision with a new one.
      if (
        error instanceof Error &&
        /^GPUCommandGraph (?:resource|node) id ".*" is already in use$/s.test(error.message)
      )
        this.reductionDeclarationCollision = error;
      throw error;
    }
    for (const {recordAnnotations} of relations) recordAnnotations();
    this.compiled = graph.compile();
  }

  private submit(): void {
    this.prepare();
    if (this.submittedGeneration === this.generation) return;
    const device = this.props.crossfilter.graph.device;
    const encoder = device.createCommandEncoder();
    let commands: ReturnType<typeof encoder.finish>;
    try {
      this.compiled!.encode(encoder, {parameters: undefined});
      commands = encoder.finish();
    } catch (error) {
      encoder.destroy();
      throw error;
    }
    device.submit(commands);
    this.submittedGeneration = this.generation;
  }

  private assertAvailable(): void {
    if (this.destroyed) throw new Error('GPU selection backend has been destroyed');
  }
}

/** Mask and visibility views include their own dimension by default in luma.gl 10.0.4. */
function excludesOwnSelection(view: GPUCrossfilterView): boolean {
  if (view.includeOwnSelection !== undefined) return !view.includeOwnSelection;
  return view.kind === 'histogram' || view.kind === 'group';
}

/**
 * Only the count reduction can ignore logical chunk boundaries. Borrow a single storage
 * binding for adjacent mask chunks so GPUReduction does not need per-chunk partials and a
 * merge. Returned selection handles and downstream transfers still use the original vector.
 */
function getCountInput(graph: GPUCommandGraph, mask: GPUCrossfilterMask): GPUCrossfilterMask {
  if (!(mask instanceof GraphVectorView) || mask.length === 0 || mask.data.length < 2) return mask;
  const first = mask.data[0];
  const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
  let nextOffset = first.byteOffset;
  for (const chunk of mask.data) {
    if (
      chunk.buffer !== first.buffer ||
      chunk.byteOffset !== nextOffset ||
      chunk.byteStride !== wordBytes ||
      chunk.rowByteLength !== wordBytes
    )
      return mask;
    nextOffset += chunk.length * wordBytes;
  }
  const bindingBytes = (getViewElementOffset(first) + mask.length) * wordBytes;
  if (bindingBytes > graph.device.limits.maxStorageBufferBindingSize) return mask;
  return graph.createDataView(first.buffer, {
    format: 'uint32',
    byteOffset: first.byteOffset,
    length: mask.length
  });
}
