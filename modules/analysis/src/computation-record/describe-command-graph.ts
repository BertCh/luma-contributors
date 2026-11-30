// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewElementOffset,
  getViewBindingRange,
  type CompiledGPUCommandGraph,
  type GPUCommandGraph,
  type GPUCommandGraphEncodingStats,
  type GPUCommandGraphNodePreflight,
  type GPUCommandGraphResourceSummary,
  type GraphBufferHandle,
  type GraphTextureHandle
} from '@luma.gl/graph/gpu-core';
import {textureFormatDecoder, type TextureFormat} from '@luma.gl/core';
import {
  getCompiledWGSLKernelNodeRecord,
  type WGSLKernelNodeRecord
} from '../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUComputationAttributes,
  GPUComputationEdge,
  GPUComputationEdgeKind,
  GPUComputationGraph,
  GPUComputationNode,
  GPUComputationNodeAnnotation,
  GPUComputationResource,
  GPUComputationSourceRef,
  GPUComputationWorkload
} from './computation-record-types';
import type {GPUComputationRecorder} from './computation-recorder';
import {hashGPUComputationText} from './hash-computation-text';
import {mergeGPUComputationSourceRefs} from './merge-computation-source';

/** Compiled graph structure and its deduplicated source references. */
export type GPUCommandGraphDescription = {
  /** Scheduled graph, logical resources and dependencies. */
  graph: GPUComputationGraph;
  /** Sources in first scheduled occurrence order. */
  sources: readonly GPUComputationSourceRef[];
};

/** Options naming the described graph. */
export type DescribeGPUCommandGraphOptions = {
  /** Record graph id; defaults to `<compiled.id>-compiled`. Must not contain ':'. */
  graphId?: string;
  /** Display label; defaults to the compiled graph id. */
  label?: string;
  /** Domain pack; defaults to `gpu-core`. */
  domain?: string;
  /** Annotations recorded while the graph was built; without it nodes carry published facts only. */
  recorder?: GPUComputationRecorder;
  /**
   * Graph that was compiled, when it was passed to `recordWGSLKernelNodes` before nodes were
   * added. When omitted, the recorder's `getRecordedGraphDescription` supplies the description
   * if the recorder was attached with `recordKernels`. The fallback requires the exact compiled
   * object returned by that builder.
   * Every node built by `createWGSLKernelNode` then gets its source, workgroup size, dispatch,
   * bindings and operation name, and the graph gets its published transient allocation totals.
   * A graph builder supports one compilation. Provenance must come from the callbacks selected
   * by that graph; standalone node compilation or inspection before or after it is not selection.
   * Custom nodes without attributable compiled records contribute only their published compiled
   * metadata.
   * Recorder annotations win field by field.
   */
  graph?: GPUCommandGraph<any>;
  /**
   * Keep the full WGSL text of kernel sources taken from `graph`. Defaults to the recorder's
   * `sourceText`, or false without a recorder (hash, module id and entry point only).
   */
  sourceText?: boolean;
};

const READ_USAGES = new Set([
  'storage-read',
  'storage-read-write',
  'uniform',
  'copy-source',
  'indirect',
  'vertex',
  'index',
  'sampled',
  'render-attachment'
]);
const WRITE_USAGES = new Set([
  'storage-write',
  'storage-read-write',
  'copy-destination',
  'render-attachment'
]);
const TEXTURE_ASPECT_MASKS = {'depth-only': 1, 'stencil-only': 2, all: 3};

type TextureRange = {
  aspects: number;
  firstMip: number;
  endMip: number;
  firstLayer: number;
  endLayer: number;
};

type TextureAccess = {
  nodeId: string;
  range: TextureRange;
  writes: boolean;
};

/**
 * Describes a compiled graph from its public `id`, `stats` and `preflight` report, merged with
 * the annotations a {@link GPUComputationRecorder} collected. Touches no GPU state.
 *
 * Dependency edges are inferred in scheduled order at whole-buffer granularity and by overlapping
 * texture subresources. Explicit `dependsOn` edges are present only for recorded nodes.
 */
export function describeGPUCommandGraph(
  compiled: Pick<CompiledGPUCommandGraph, 'id' | 'stats' | 'preflight'>,
  options: DescribeGPUCommandGraphOptions = {}
): GPUCommandGraphDescription {
  const recordedDescription = options.graph
    ? undefined
    : options.recorder?.getRecordedGraphDescription(compiled, options);
  return recordedDescription ?? buildGPUCommandGraphDescription(compiled, options);
}

/** Builds a description using an explicit graph or public compiled metadata alone. @internal */
export function buildGPUCommandGraphDescription(
  compiled: Pick<CompiledGPUCommandGraph, 'id' | 'stats' | 'preflight'>,
  options: DescribeGPUCommandGraphOptions
): GPUCommandGraphDescription {
  const graphId = options.graphId ?? `${compiled.id}-compiled`;
  validateGraphId(graphId);
  const recorder = options.recorder;
  const kernelGraph = options.graph;
  const sourceText = options.sourceText ?? recorder?.sourceText ?? false;
  const preflightById = new Map(compiled.preflight.nodes.map(node => [node.id, node]));
  const textureDepthIsSpatial = new Map<string, boolean>();
  for (const node of preflightById.values()) {
    for (const resource of node.resources ?? []) {
      const layerCount = resource.arrayLayerCount;
      if (resource.kind !== 'texture' || layerCount === undefined) continue;
      // 3D views have one array layer at zero and may have spatial depth beyond that layer.
      if (layerCount > 1 || (resource.baseArrayLayer ?? 0) > 0) {
        textureDepthIsSpatial.set(resource.id, false);
      } else if ((resource.depth ?? 0) > layerCount) {
        textureDepthIsSpatial.set(resource.id, true);
      }
    }
  }
  /** Handles of resources bound by recorded kernels, so their ownership is stated, not assumed. */
  const kernelHandles = new Map<string, GraphBufferHandle | GraphTextureHandle>();
  const kernels = new Map<string, WGSLKernelNodeRecord>();
  if (kernelGraph) {
    for (const nodeId of compiled.stats.nodeOrder) {
      if (!preflightById.has(nodeId)) continue;
      const kernel = getCompiledWGSLKernelNodeRecord(kernelGraph, nodeId);
      if (!kernel) continue;
      kernels.set(nodeId, kernel);
      for (const binding of kernel.bindings)
        kernelHandles.set(binding.view.buffer.id, binding.view.buffer);
      for (const binding of kernel.textures)
        kernelHandles.set(binding.texture.texture.id, binding.texture.texture);
    }
  }
  const sources = new Map<string, GPUComputationSourceRef>();
  const lifetimes = new Map<string, {firstNode: string; lastNode: string}>();
  const summaries = new Map<
    string,
    {
      kind: GPUComputationResource['kind'];
      bytes: number;
      bytesKind: GPUComputationResource['bytesKind'];
    }
  >();
  const edges = new Map<string, GPUComputationEdge>();
  const addEdge = (from: string, to: string, kind: GPUComputationEdgeKind, resource?: string) => {
    if (from === to) return;
    edges.set(`${from}\0${to}\0${kind}\0${resource ?? ''}`, {
      from,
      to,
      kind,
      ...(resource !== undefined && {resource})
    });
  };
  const lastWriter = new Map<string, string>();
  const readersSinceWrite = new Map<string, string[]>();
  const textureAccesses = new Map<string, TextureAccess[]>();
  const nodes: GPUComputationNode[] = [];

  for (const nodeId of compiled.stats.nodeOrder) {
    const node = preflightById.get(nodeId) as GPUCommandGraphNodePreflight | undefined;
    if (!node) continue;
    const kernel = kernels.get(nodeId);
    let record = mergeKernelAnnotation(
      recorder?.getNodeRecord(nodeId),
      mergeKernelAnnotation(
        kernel && createWGSLKernelNodeAnnotation(kernel, sourceText),
        createPublicKernelAnnotation(node, sourceText)
      )
    );
    // Compilation retaining source is independent of the recording opt-in.
    if (record?.source && !sourceText) {
      const {text: omittedText, ...sourceWithoutText} = record.source;
      record = {...record, source: sourceWithoutText};
    }
    // The source ref is shared by every node with the same text, so its entry point and constants
    // are those of the first node; per-pipeline values are kept on each node.
    let entryPoint = record?.entryPoint;
    if (record?.source) {
      const previous = sources.get(record.source.id);
      sources.set(
        record.source.id,
        previous ? mergeGPUComputationSourceRefs(previous, record.source) : record.source
      );
      if (previous && record.source.entryPoint !== previous.entryPoint)
        entryPoint ??= record.source.entryPoint;
    }
    if (record?.source && entryPoint === sources.get(record.source.id)?.entryPoint)
      entryPoint = undefined;
    const reads = new Set<string>();
    const writes = new Set<string>();
    let nodeTextureAccesses: Map<string, TextureAccess[]> | undefined;
    for (const resource of node.resources ?? []) {
      const id = resource.id;
      const usage: string = resource.usage;
      const isRead = READ_USAGES.has(usage);
      const isWrite = WRITE_USAGES.has(usage);
      if (isRead) reads.add(id);
      if (isWrite) writes.add(id);
      const summary = summaries.get(id);
      const observedBytes =
        resource.kind === 'buffer'
          ? (resource.byteOffset ?? 0) + (resource.byteLength ?? 0)
          : estimateTextureBytes({
              format: resource.format,
              width: resource.width,
              height: resource.height,
              depth: resource.depth
            });
      summaries.set(id, {
        kind: resource.kind,
        bytes: Math.max(summary?.bytes ?? 0, observedBytes ?? 0),
        bytesKind:
          observedBytes !== undefined ? 'lower-bound' : (summary?.bytesKind ?? 'unavailable')
      });
      const lifetime = lifetimes.get(id);
      if (lifetime) lifetime.lastNode = nodeId;
      else lifetimes.set(id, {firstNode: nodeId, lastNode: nodeId});
      if (resource.kind === 'texture') {
        if (isRead || isWrite) {
          const handle = recorder?.getResource(id) ?? kernelHandles.get(id);
          const range = getTextureRange(
            resource,
            handle && 'mipLevels' in handle ? handle : undefined,
            textureDepthIsSpatial.get(id)
          );
          for (const previous of textureAccesses.get(id) ?? []) {
            if (!intersectTextureRanges(previous.range, range)) continue;
            if (previous.writes) addEdge(previous.nodeId, nodeId, isRead ? 'raw' : 'waw', id);
            else if (isWrite) addEdge(previous.nodeId, nodeId, 'war', id);
          }
          nodeTextureAccesses ??= new Map();
          const accesses = nodeTextureAccesses.get(id) ?? [];
          accesses.push({nodeId, range, writes: isWrite});
          nodeTextureAccesses.set(id, accesses);
        }
        continue;
      }
      const writer = lastWriter.get(id);
      if (isRead && writer) addEdge(writer, nodeId, 'raw', id);
      if (isWrite) {
        for (const reader of readersSinceWrite.get(id) ?? []) addEdge(reader, nodeId, 'war', id);
        if (writer && !isRead) addEdge(writer, nodeId, 'waw', id);
      }
    }
    // Update hazard state after the node's own resource uses, so a node never depends on itself.
    for (const id of reads) {
      if (!nodeTextureAccesses?.has(id) && !writes.has(id))
        readersSinceWrite.set(id, [...(readersSinceWrite.get(id) ?? []), nodeId]);
    }
    for (const id of writes) {
      if (nodeTextureAccesses?.has(id)) continue;
      lastWriter.set(id, nodeId);
      readersSinceWrite.set(id, []);
    }
    for (const [id, accesses] of nodeTextureAccesses ?? []) {
      // A write replaces older writers and consumes intervening reads only where it overlaps.
      const writers = accesses.filter(access => access.writes);
      let pending = [
        ...(textureAccesses.get(id) ?? []),
        ...accesses.filter(access => !access.writes)
      ];
      for (const {range} of writers) {
        pending = pending.flatMap(access =>
          subtractTextureRange(access.range, range).map(remaining => ({
            ...access,
            range: remaining
          }))
        );
      }
      textureAccesses.set(id, [...pending, ...writers]);
    }
    for (const dependency of record?.dependsOn ?? []) addEdge(dependency, nodeId, 'explicit');

    const workload = getWorkload(node);
    nodes.push(
      omitUndefined({
        id: nodeId,
        label: record?.label ?? record?.dedupName ?? node.description ?? nodeId,
        namespace: record?.namespace ?? '',
        kind: node.type,
        op: record?.op ?? node.operation,
        datum: record?.datum,
        loop: record?.loop,
        dedupName: record?.dedupName,
        derivedFrom: record?.derivedFrom,
        formula: record?.formula,
        source: record?.source?.id,
        workgroupSize: record?.workgroupSize,
        constants: record?.constants ?? record?.source?.constants,
        entryPoint,
        bindings: record?.bindings,
        declaredBindings: record?.declaredBindings,
        dispatch: record?.dispatch,
        reads: [...reads],
        writes: [...writes],
        workload,
        condition: node.condition
          ? {
              id: node.condition.id,
              source: node.condition.source,
              mode: node.condition.mode,
              ...(node.condition.bufferId !== undefined && {resource: node.condition.bufferId})
            }
          : undefined,
        publication: node.publication ? {...node.publication} : undefined,
        attrs: {...record?.attrs}
      }) as GPUComputationNode
    );
  }

  const resources: GPUComputationResource[] = [];
  for (const [id, summary] of summaries) {
    const handle = recorder?.getResource(id) ?? kernelHandles.get(id);
    const base = {id, kind: summary.kind, ...lifetimes.get(id)};
    if (handle && 'transient' in handle) {
      const isBuffer = 'byteLength' in handle;
      const textureBytes = !isBuffer ? estimateTextureBytes(handle) : undefined;
      resources.push({
        ...base,
        bytes: isBuffer ? handle.byteLength : (textureBytes ?? 0),
        bytesKind: isBuffer ? 'logical' : textureBytes === undefined ? 'unavailable' : 'estimated',
        ownership: handle.transient ? 'transient' : 'imported',
        ...(!isBuffer && {
          format: handle.format,
          attrs: {
            width: handle.width,
            height: handle.height,
            depth: handle.depth,
            mipLevels: handle.mipLevels,
            dimension: handle.dimension
          }
        })
      });
    } else if (handle) {
      // An external-image handle is always imported, but its browser-managed storage is opaque.
      resources.push({
        ...base,
        bytes: 0,
        bytesKind: 'unavailable',
        ownership: 'imported',
        attrs: {width: handle.width, height: handle.height}
      });
    } else {
      resources.push({
        ...base,
        bytes: summary.bytes,
        bytesKind: summary.bytesKind,
        ownership: 'unknown'
      });
    }
  }

  return {
    graph: {
      id: graphId,
      form: 'compiled',
      domain: options.domain ?? 'gpu-core',
      label: options.label ?? compiled.id,
      nodes,
      edges: [...edges.values()],
      resources,
      ...(kernelGraph && {attrs: getTransientAllocationAttributes(compiled.stats)})
    },
    sources: [...sources.values()]
  };
}

function estimateTextureBytes(descriptor: {
  format?: string;
  width?: number;
  height?: number;
  depth?: number;
  mipLevels?: number;
  samples?: number;
  dimension?: string;
}): number | undefined {
  if (!descriptor.format || descriptor.width === undefined || descriptor.height === undefined)
    return undefined;
  try {
    let bytes = 0;
    for (let level = 0; level < (descriptor.mipLevels ?? 1); level++) {
      bytes +=
        textureFormatDecoder.computeMemoryLayout({
          format: descriptor.format as TextureFormat,
          width: Math.max(1, Math.floor(descriptor.width / 2 ** level)),
          height: Math.max(1, Math.floor(descriptor.height / 2 ** level)),
          depth:
            descriptor.dimension === '3d'
              ? Math.max(1, Math.floor((descriptor.depth ?? 1) / 2 ** level))
              : (descriptor.depth ?? 1),
          byteAlignment: 1
        }).byteLength * (descriptor.samples ?? 1);
    }
    return Number.isSafeInteger(bytes) && bytes > 0 ? bytes : undefined;
  } catch {
    // Formats whose storage representation is not known must not acquire a fabricated estimate.
    return undefined;
  }
}

/**
 * Builds the node annotation of one kernel built by `createWGSLKernelNode`, the same shape
 * `createGPUKernelAnnotation` produces. Hashes the source, so call it only while describing.
 */
export function createWGSLKernelNodeAnnotation(
  kernel: WGSLKernelNodeRecord,
  sourceText = false
): GPUComputationNodeAnnotation {
  const hash = hashGPUComputationText(kernel.source);
  return {
    op: kernel.operation,
    source: {
      id: `wgsl:${hash}`,
      language: 'wgsl',
      moduleId: kernel.variant ? `${kernel.operation}/${kernel.variant}` : kernel.operation,
      hash,
      bodyHash: hashGPUComputationText(kernel.body),
      entryPoint: kernel.entryPoint,
      ...(sourceText && {text: kernel.source})
    },
    // Overrides differ per pipeline while the module text is shared, so they belong to the node.
    constants: kernel.constants,
    entryPoint: kernel.entryPoint,
    workgroupSize: kernel.workgroupSize,
    dispatch: {
      workgroups: kernel.workgroups,
      invocationCount: kernel.invocationCount,
      indirect: kernel.indirect
    },
    bindings: [
      ...kernel.bindings.map(binding => ({
        name: binding.name,
        resource: binding.view.buffer.id,
        access: binding.access,
        elementType: binding.type,
        elementOffset: getViewElementOffset(binding.view),
        bindingByteOffset: getViewBindingRange(binding.view).offset,
        bindingByteLength: getViewBindingRange(binding.view).size,
        length: binding.view.length
      })),
      ...kernel.textures.map(binding => ({
        name: binding.name,
        resource: binding.texture.texture.id,
        access: 'sampled' as const
      }))
    ]
  };
}

/** Published layout facts never imply a resource-to-slot mapping or pipeline overrides. */
function createPublicKernelAnnotation(
  node: GPUCommandGraphNodePreflight,
  sourceText: boolean
): GPUComputationNodeAnnotation | undefined {
  const kernel = node.kernel;
  if (!kernel) return undefined;
  const hash = kernel.source === undefined ? undefined : hashGPUComputationText(kernel.source);
  return {
    entryPoint: kernel.entryPoint,
    workgroupSize: kernel.workgroupSize,
    declaredBindings: kernel.bindings.map(binding => ({...binding})),
    ...(hash !== undefined && {
      source: {
        id: `wgsl:${hash}`,
        language: 'wgsl' as const,
        moduleId: node.variant
          ? `${node.operation ?? node.id}/${node.variant}`
          : (node.operation ?? node.id),
        hash,
        entryPoint: kernel.entryPoint,
        ...(sourceText && {text: kernel.source})
      }
    })
  };
}

/** Recorder annotation over kernel facts: every field the recorder sets wins. */
function mergeKernelAnnotation<Annotation extends GPUComputationNodeAnnotation>(
  recorded: Annotation | undefined,
  kernel: GPUComputationNodeAnnotation | undefined
): Annotation | undefined {
  const normalize = (annotation: GPUComputationNodeAnnotation | undefined) =>
    annotation && {
      ...annotation,
      entryPoint: annotation.entryPoint ?? annotation.source?.entryPoint,
      constants: annotation.constants ?? annotation.source?.constants
    };
  const preferred = normalize(recorded);
  const fallback = normalize(kernel);
  if (!fallback) return preferred as Annotation | undefined;
  if (!preferred) return fallback as Annotation;
  const merged = {
    ...fallback,
    ...Object.fromEntries(Object.entries(preferred).filter(([, value]) => value !== undefined))
  };
  if (preferred.source && fallback.source)
    merged.source = mergeGPUComputationSourceRefs(preferred.source, fallback.source);
  return merged as Annotation;
}

/**
 * Published transient allocation totals of a compiled graph. Which logical transients share a
 * physical allocation is not published by `@luma.gl/graph`, so per-resource `allocation` stays unset.
 */
function getTransientAllocationAttributes(
  stats: CompiledGPUCommandGraph['stats']
): GPUComputationAttributes {
  return {
    logicalTransientBufferCount: stats.logicalTransientBufferCount,
    physicalTransientBufferCount: stats.physicalTransientBufferCount,
    logicalTransientBytes: stats.logicalTransientBytes,
    physicalTransientBytes: stats.physicalTransientBytes,
    reusedTransientBytes: stats.reusedTransientBytes,
    logicalTransientTextureCount: stats.logicalTransientTextureCount,
    physicalTransientTextureCount: stats.physicalTransientTextureCount,
    reusedTransientTextureBytes: stats.reusedTransientTextureBytes
  };
}

/**
 * Groups encoded nodes into physical compute passes using the published encoding rule: consecutive
 * executed compute nodes share a pass when the encoding coalesced them, and every other node type
 * ends the pass. Returns `undefined` when the grouping disagrees with `stats.computePassCount`.
 */
export function getGPUCommandGraphPassIndices(
  stats: GPUCommandGraphEncodingStats
): Record<string, number> | undefined {
  const coalesced = stats.coalescedComputeNodeCount > 0;
  const indices: Record<string, number> = {};
  let passCount = 0;
  let open = false;
  for (const node of stats.nodes) {
    if (node.condition?.outcome === 'skipped') continue;
    if (node.type !== 'compute') {
      open = false;
      continue;
    }
    if (!open || !coalesced) passCount++;
    open = coalesced;
    indices[node.id] = passCount - 1;
  }
  return passCount === stats.computePassCount ? indices : undefined;
}

/**
 * Describes the realized passes of one encoding. Per-node pass membership is not published, so it
 * is inferred by {@link getGPUCommandGraphPassIndices}; when that disagrees with the encoding's
 * pass count, each compute node is listed in its own pass and the graph gets `passGrouping: 'unknown'`.
 * Pass ids number compute and render passes in one encoded order, so a render pass never shares an
 * id with a compute pass.
 */
export function describeGPUCommandGraphEncoding(
  stats: GPUCommandGraphEncodingStats,
  props: {compiledGraphId: string; graphId?: string}
): GPUComputationGraph {
  const graphId = props.graphId ?? `${props.compiledGraphId}-encoded`;
  validateGraphId(graphId);
  validateGraphId(props.compiledGraphId);
  const inferred = getGPUCommandGraphPassIndices(stats);
  const nodes: GPUComputationNode[] = [];
  const passes = new Map<number, GPUComputationNode>();
  const skipped: string[] = [];
  // One ordered pass sequence for every pass type; inferred compute membership only decides which
  // consecutive compute nodes share a pass.
  const passIndexByComputePass = new Map<number, number>();
  let passCount = 0;
  for (const node of stats.nodes) {
    if (node.condition?.outcome === 'skipped') {
      skipped.push(node.id);
      continue;
    }
    const derivedFrom = `${props.compiledGraphId}:${node.id}`;
    if (node.type === 'copy') {
      nodes.push({
        id: `copy-${node.id}`,
        label: node.id,
        namespace: '',
        kind: 'copy',
        derivedFrom: [derivedFrom],
        reads: [],
        writes: [],
        attrs: {}
      });
      continue;
    }
    let passIndex: number;
    if (node.type === 'compute' && inferred) {
      const computePassIndex = inferred[node.id];
      passIndex = passIndexByComputePass.get(computePassIndex) ?? passCount++;
      passIndexByComputePass.set(computePassIndex, passIndex);
    } else {
      passIndex = passCount++;
    }
    const previous = passes.get(passIndex);
    if (previous) {
      previous.derivedFrom = [...previous.derivedFrom!, derivedFrom];
      previous.attrs = {...previous.attrs, nodeCount: previous.derivedFrom.length};
    } else {
      const pass: GPUComputationNode = {
        id: `pass-${passIndex}`,
        kind: 'pass',
        label: `${node.type} pass ${passIndex}`,
        namespace: '',
        derivedFrom: [derivedFrom],
        reads: [],
        writes: [],
        attrs: {passType: node.type, nodeCount: 1}
      };
      passes.set(passIndex, pass);
      nodes.push(pass);
    }
  }
  return {
    id: graphId,
    form: 'encoded',
    domain: 'gpu-core',
    nodes,
    edges: [],
    attrs: {
      ...(inferred ? {} : {passGrouping: 'unknown'}),
      ...(skipped.length ? {skipped: skipped.join(',')} : {})
    }
  };
}

function getTextureRange(
  resource: GPUCommandGraphResourceSummary,
  handle: GraphTextureHandle | undefined,
  viewDepthIsSpatial: boolean | undefined
): TextureRange {
  const firstMip = resource.baseMipLevel ?? 0;
  const firstLayer = resource.baseArrayLayer ?? 0;
  const depthIsSpatial = handle ? handle.dimension === '3d' : viewDepthIsSpatial;
  // A whole-texture summary omits the mip count and dimension. Depth is a spatial extent
  // only for 3D textures, so array layer evidence rules it out of the mip bound.
  const maximumExtent = Math.max(
    resource.width ?? 0,
    resource.height ?? 0,
    depthIsSpatial === false ? 0 : (resource.depth ?? 0)
  );
  const maximumMipCount = maximumExtent > 0 ? 1 + Math.floor(Math.log2(maximumExtent)) : Infinity;
  const maximumLayerCount = depthIsSpatial ? 1 : (handle?.depth ?? resource.depth ?? Infinity);
  return {
    aspects: getTextureAspectMask(resource.aspect ?? 'all', resource.format ?? handle?.format),
    firstMip,
    endMip: firstMip + (resource.mipLevelCount ?? handle?.mipLevels ?? maximumMipCount),
    firstLayer,
    endLayer: firstLayer + (resource.arrayLayerCount ?? maximumLayerCount)
  };
}

function getTextureAspectMask(aspect: keyof typeof TEXTURE_ASPECT_MASKS, format?: string): number {
  if (aspect === 'all' && format) {
    try {
      const {attachment} = textureFormatDecoder.getInfo(format as TextureFormat);
      if (attachment === 'depth') return TEXTURE_ASPECT_MASKS['depth-only'];
      if (attachment === 'stencil') return TEXTURE_ASPECT_MASKS['stencil-only'];
    } catch {
      // A description based on incomplete metadata can still use the declared aspect.
    }
  }
  return TEXTURE_ASPECT_MASKS[aspect];
}

function hasTextureSubresources(range: TextureRange): boolean {
  return range.aspects !== 0 && range.firstMip < range.endMip && range.firstLayer < range.endLayer;
}

function intersectTextureRanges(left: TextureRange, right: TextureRange): TextureRange | undefined {
  const overlap = {
    aspects: left.aspects & right.aspects,
    firstMip: Math.max(left.firstMip, right.firstMip),
    endMip: Math.min(left.endMip, right.endMip),
    firstLayer: Math.max(left.firstLayer, right.firstLayer),
    endLayer: Math.min(left.endLayer, right.endLayer)
  };
  return hasTextureSubresources(overlap) ? overlap : undefined;
}

/** Retains the part of a previous access outside a write, without enumerating mips or layers. */
function subtractTextureRange(range: TextureRange, write: TextureRange): TextureRange[] {
  const overlap = intersectTextureRanges(range, write);
  if (!overlap) return [range];
  return [
    {...range, aspects: range.aspects & ~overlap.aspects},
    {...range, aspects: overlap.aspects, endMip: overlap.firstMip},
    {...range, aspects: overlap.aspects, firstMip: overlap.endMip},
    {...overlap, firstLayer: range.firstLayer, endLayer: overlap.firstLayer},
    {...overlap, firstLayer: overlap.endLayer, endLayer: range.endLayer}
  ].filter(hasTextureSubresources);
}

function getWorkload(node: GPUCommandGraphNodePreflight): GPUComputationWorkload | undefined {
  // Preflight normalizes missing numeric fields to zero. For an anonymous estimate, each
  // nonzero field is independent evidence; a command count doesn't establish an invocation bound.
  const evidenced = (value: number) =>
    node.operation !== undefined || value !== 0 ? value : undefined;
  const workload: GPUComputationWorkload = {
    operation: node.operation,
    variant: node.variant,
    commandCount: evidenced(node.commandCount),
    maximumWorkgroupCount: evidenced(node.maximumWorkgroupCount),
    maximumInvocationCount: evidenced(node.maximumInvocationCount),
    readByteLength: evidenced(node.readByteLength),
    writeByteLength: evidenced(node.writeByteLength)
  };
  return Object.values(workload).some(value => value !== undefined) ? workload : undefined;
}

function validateGraphId(id: string): void {
  // Graph ids are joined to node ids with ':' in derivedFrom references.
  if (id.includes(':')) throw new Error(`graph id "${id}" must not contain ':'`);
}

function omitUndefined<Value extends object>(value: Value): Value {
  return Object.fromEntries(
    Object.entries(value)
      .filter(([, entry]) => entry !== undefined)
      .map(([key, entry]) => [
        key,
        entry !== null && typeof entry === 'object' && !Array.isArray(entry)
          ? omitUndefined(entry)
          : entry
      ])
  ) as Value;
}
