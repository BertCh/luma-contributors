// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  type CompiledGPUCommandGraph,
  type GPUGraphBufferDescriptor,
  type GPUCommandGraphEncodeOptions,
  type GPUCommandGraphEncoding,
  type GPUGraphBufferHandle as GraphBufferHandle
} from '@luma.gl/graph/api';
import {
  createGPUComputationMetrics,
  getGPUCommandGraphPassIndices,
  GPUSnapshotArena,
  GPUSnapshotTap,
  type GPUCommandGraphTimedSubmission,
  type GPUComputationCapture,
  type GPUComputationCaptureElementType,
  type GPUComputationMetrics
} from '@luma-contributors/analysis/computation-record';
import {recordWGSLKernelNodes} from '@luma-contributors/analysis/analysis-core';

/**
 * Observer effect: every lens graph differs from its production graph. Each transient gains
 * `COPY_SRC` and the graph ends in one snapshot copy node, which ends compute-pass coalescing, so
 * node counts, pass grouping and buffer reuse in lens records describe the observation twin, not
 * the production graph. Records state this in `metrics[].encoding` (`coalesced: false`, `taps`,
 * `lensTwin: true`). Tests must not assert node counts or pass indices as production facts.
 */

/**
 * Lens observation graph: every transient also declares `COPY_SRC`, so a snapshot tap may copy
 * any intermediate. Observation-only allocation choice; production graphs keep their declarations.
 */
export class LensCommandGraph<Parameters = void> extends GPUCommandGraph<Parameters> {
  constructor(device: Device, props: ConstructorParameters<typeof GPUCommandGraph>[1] = {}) {
    super(device, props);
    // Lens records carry the source, dispatch and bindings of every createWGSLKernelNode kernel.
    recordWGSLKernelNodes(this);
  }

  override createTransientBuffer(descriptor: GPUGraphBufferDescriptor): GraphBufferHandle {
    return super.createTransientBuffer({...descriptor, usage: descriptor.usage | Buffer.COPY_SRC});
  }
}

/**
 * Whether lens records keep the full WGSL text of their kernels (the how-it-works pages show it).
 * Sources are deduplicated by text hash; false keeps only hashes, module ids and entry points.
 */
export const LENS_RECORD_SOURCE_TEXT = true;

/**
 * Scenarios whose records keep only source hashes, module ids and entry points: with the text
 * they exceed the 512 KB per-record budget (record-budget.node.spec.ts). Scenario id → reason.
 */
export const LENS_RECORDS_WITHOUT_SOURCE_TEXT: Readonly<Record<string, string>> = {
  'gpu-terrain.terrain-height-above-drainage':
    '42 distinct hydrology kernels; 527 KB with source text (budget 512 KB)',
  'gpu-terrain.terrain-hydrologic-indices':
    '36 distinct hydrology kernels; 534 KB with source text (budget 512 KB)'
};

/** The `sourceText` option of a lens scenario's `describeGPUCommandGraph` call. */
export function getLensRecordSourceText(scenarioId: string): boolean {
  return LENS_RECORD_SOURCE_TEXT && !(scenarioId in LENS_RECORDS_WITHOUT_SOURCE_TEXT);
}

/** Named packed views or whole buffers a lens snapshots at the end of its graph. */
export type LensSnapshotViews = Readonly<Record<string, GraphDataView | GraphBufferHandle>>;

const captureNamesByGraph = new WeakMap<object, readonly string[]>();

/** Final sidecar names declared before execution, including host-tagged geometry aliases. */
export function getLensCaptureNames<Parameters>(
  graph: GPUCommandGraph<Parameters>
): readonly string[] {
  return captureNamesByGraph.get(graph) ?? [];
}

/** Pending end-of-run snapshot: an arena plus the views it copies. */
export type LensViewSnapshot = {
  /** Arena the tap node copies into; read once with {@link readLensViewSnapshot}. */
  arena: GPUSnapshotArena;
  /** Resource identifier behind each captured name. */
  resources: Readonly<Record<string, string>>;
  /** Id of the tap node added to the graph. */
  tapNodeId: string;
};

function getSnapshotElementType(format: string): GPUComputationCaptureElementType {
  return format.startsWith('float32') ? 'f32' : format.startsWith('sint32') ? 'i32' : 'u32';
}

/**
 * Adds one observation tap as the last node of a lens graph. The tap is an ordinary copy node, so
 * it ends compute-pass coalescing (an observer effect) and requires `COPY_SRC` on the views.
 */
export function addLensViewSnapshot<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  device: Device,
  props: {
    id: string;
    views: LensSnapshotViews;
    /** Number of submissions the arena can capture before readback. Defaults to one. */
    frameCapacity?: number;
    /** Final names after host tagging; defaults to the copied view names. */
    captureNames?: readonly string[];
    elementTypes?: Readonly<Record<string, GPUComputationCaptureElementType>>;
    afterNode?: string;
  }
): LensViewSnapshot {
  const previousNames = getLensCaptureNames(graph);
  const views = props.views;
  const captureNames = [...(props.captureNames ?? Object.keys(views))];
  const entries = Object.entries(views);
  const arenaId = `${props.id}-snapshots`;
  const slots = entries.map(([name, view]) => {
    if ('buffer' in view && view.byteStride !== view.rowByteLength) {
      // Older helpers rejected a strided view from the other module format as a whole buffer.
      throw new Error(
        view instanceof GraphDataView
          ? `Capture view "${name}" must be packed`
          : `${arenaId} slot "${name}" byteLength must be a non-negative multiple of 4`
      );
    }
    const format = 'buffer' in view ? view.format : '';
    const components = /^(?:float32|sint32|uint32)x([234])$/.exec(format);
    return {
      name,
      byteLength: 'buffer' in view ? view.length * view.rowByteLength : view.byteLength,
      elementType: props.elementTypes?.[name] ?? getSnapshotElementType(format),
      ...(components && {components: Number(components[1])})
    };
  });
  const resources = Object.fromEntries(
    entries.map(([name, view]) => [name, 'buffer' in view ? view.buffer.id : view.id])
  );
  const arena = new GPUSnapshotArena(device, {
    id: arenaId,
    slots,
    capacity: props.frameCapacity ?? 1
  });
  try {
    graph.add(
      new GPUSnapshotTap({
        id: `${props.id}-snapshot-tap`,
        arena,
        views: Object.fromEntries(entries),
        ...(props.afterNode !== undefined && {afterNode: props.afterNode})
      })
    );
  } catch (error) {
    arena.destroy();
    throw error;
  }
  // A view getter can attach another tap. Merge its names on success while preserving the
  // order in which attachments were started.
  captureNamesByGraph.set(graph, [
    ...new Set([...previousNames, ...captureNames, ...getLensCaptureNames(graph)])
  ]);
  return {
    arena,
    tapNodeId: `${props.id}-snapshot-tap`,
    resources
  };
}

/** Releases all owned resources and preserves the first cleanup error. */
export function destroyLensResources(resources: readonly {destroy(): void}[]): void {
  let firstFailure: {error: unknown} | undefined;
  for (const resource of resources) {
    try {
      resource.destroy();
    } catch (error) {
      firstFailure ??= {error};
    }
  }
  if (firstFailure) throw firstFailure.error;
}

/** Reads the snapshot frames after all graph submissions, then frees the arena. */
export async function readLensViewSnapshot(
  snapshot: LensViewSnapshot,
  props: {graphId: string; runId?: string}
): Promise<GPUComputationCapture[]> {
  try {
    return await snapshot.arena.read({
      graph: props.graphId,
      resources: snapshot.resources,
      ...(props.runId !== undefined && {runId: props.runId})
    });
  } finally {
    snapshot.arena.destroy();
  }
}

/** Encodes and submits a compiled lens graph once, including its snapshot tap. */
export function submitLensGraph<Parameters>(
  device: Device,
  compiled: CompiledGPUCommandGraph<Parameters>,
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>
): GPUCommandGraphEncoding {
  const commandEncoder = device.createCommandEncoder();
  try {
    const encoding = compiled.encode(commandEncoder, encodeOptions);
    device.submit(commandEncoder.finish());
    return encoding;
  } finally {
    commandEncoder.destroy();
  }
}

/**
 * Builds the metrics sidecar of a timed lens run. Without timestamps the node table stays empty:
 * timings are absent, never zero or estimated. Observer effects are read from the encoding.
 */
export async function readLensRunMetrics(
  submission: GPUCommandGraphTimedSubmission,
  props: {
    runId: string;
    executionId?: string;
    graphId: string;
    taps: number;
    retained?: readonly string[];
  }
): Promise<GPUComputationMetrics> {
  const timing = await submission.readTimings();
  const stats = submission.encoding.stats;
  return createGPUComputationMetrics({
    runId: props.runId,
    executionId: props.executionId,
    graph: props.graphId,
    timing: timing ?? {nodes: []},
    encoding: {
      coalesced: stats.coalescedComputeNodeCount > 0,
      timestamped: timing !== undefined,
      taps: props.taps,
      lensTwin: true,
      ...(props.retained && {retained: props.retained})
    },
    ...(timing && {passIndices: getGPUCommandGraphPassIndices(stats)})
  });
}
