// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPUComputationCaptureGraph,
  type GPUComputationCapture,
  type GPUComputationCaptureGeometry,
  type GPUComputationGraph
} from '@luma-contributors/analysis/computation-record';
import type {LensRecord} from '../../../computation-views/registry/view-registration';
import {resolveCaptureCompanion} from '../../../computation-views/views/capture-scope';
import {getAllCaptures, getCaptureFirstKey} from '../../../computation-views/views/record-queries';

// The shared spatial fit pads a constant axis by one native unit on either side.
const MAXIMUM_COORDINATE_MAGNITUDE = 2 ** 52;

type WavefrontEvidence = {
  graph: GPUComputationGraph;
  geometry: Extract<GPUComputationCaptureGeometry, {kind: 'graph'}>;
  layout: GPUComputationCapture;
  offsets: GPUComputationCapture;
  targets: GPUComputationCapture;
  snapshots: GPUComputationCapture[];
  replays: GPUComputationCapture[];
};

type WavefrontEvidenceResult = WavefrontEvidence | {reason: string};

// Lens hosts replace the loaded record object on update. Retain both acceptance and refusal
// for that object so rung resolution, hover and build share one evidence check.
const evidenceByRecord = new WeakMap<LensRecord, WavefrontEvidenceResult>();

export function getNetworkWavefrontEvidence(record: LensRecord): WavefrontEvidenceResult {
  const cached = evidenceByRecord.get(record);
  if (cached) return cached;
  const result = readNetworkWavefrontEvidence(record);
  evidenceByRecord.set(record, result);
  return result;
}

function readNetworkWavefrontEvidence(record: LensRecord): WavefrontEvidenceResult {
  const readbacks = (record.captures?.snapshots ?? []).filter(
    capture => capture.provenance === 'gpu-readback'
  );
  const roadGraphs = readbacks.filter(
    capture => capture.role === 'context' && capture.geometry?.kind === 'graph'
  );
  const [observation] = roadGraphs;
  const geometry = observation?.geometry;
  if (roadGraphs.length !== 1 || geometry?.kind !== 'graph')
    return {reason: 'geometry must identify one context graph readback'};
  const graph = resolveGPUComputationCaptureGraph(record, observation);
  if (!graph || (graph.form === 'encoded' && !graph.nodes.some(node => node.loop)))
    return {
      reason: 'geometry must identify one solver graph with round structure for encoded graphs'
    };
  const readbackSet = new Set(readbacks);
  const resolveGeometry = (reference?: string) => {
    const capture = resolveCaptureCompanion(record, observation, reference);
    return capture && readbackSet.has(capture) ? capture : undefined;
  };
  const layout = resolveGeometry(geometry.layoutCapture);
  const offsets = resolveGeometry(geometry.offsetsCapture);
  const targets = resolveGeometry(geometry.targetsCapture);
  if (!layout || (layout.components ?? 2) !== 2 || layout.values.length % 2 !== 0)
    return {reason: 'layout must contain both coordinates for every node'};
  const nodeCount = layout.values.length / 2;
  const contextComponentCount = observation.components ?? 1;
  if (
    getCaptureFirstKey(observation) !== 0 ||
    getCaptureFirstKey(layout) !== 0 ||
    (observation.keySpace !== undefined && observation.keySpace !== 'node') ||
    (layout.keySpace !== undefined && layout.keySpace !== 'node') ||
    (observation.values.length !== 0 &&
      observation.values.length !== nodeCount * contextComponentCount)
  ) {
    return {reason: 'layout and context graph must use the full zero-based node window'};
  }
  const nodeSpace = record.axes.keySpaces.find(space => space.id === 'node');
  if (
    (nodeSpace?.size !== undefined && nodeSpace.size !== nodeCount) ||
    record.axes.axes.some(
      axis =>
        axis.kind === 'data' &&
        axis.keySpace === 'node' &&
        axis.size !== undefined &&
        axis.size !== nodeCount
    )
  ) {
    return {reason: 'layout must match the declared node count'};
  }
  for (let coordinate = 0; coordinate < layout.values.length; coordinate++) {
    const value = layout.values[coordinate];
    if (!Number.isFinite(value)) return {reason: 'layout coordinates must all be finite'};
    if (Math.abs(value) > MAXIMUM_COORDINATE_MAGNITUDE)
      return {reason: 'layout coordinates must have magnitude at most 2^52 native units'};
  }
  if (
    !offsets ||
    (offsets.components ?? 1) !== 1 ||
    getCaptureFirstKey(offsets) !== 0 ||
    offsets.values.length !== nodeCount + 1 ||
    offsets.values[0] !== 0
  ) {
    return {
      reason: 'offsets must be zero-based, start at zero and contain node count plus one entries'
    };
  }
  if (!targets || (targets.components ?? 1) !== 1 || getCaptureFirstKey(targets) !== 0)
    return {reason: 'targets must be a zero-based captured CSR targets vector'};
  for (let node = 0; node < nodeCount; node++) {
    const edgeEnd = offsets.values[node + 1];
    if (
      !Number.isSafeInteger(edgeEnd) ||
      edgeEnd < offsets.values[node] ||
      edgeEnd > targets.values.length
    )
      return {reason: 'offsets must be nondecreasing integers within the targets length'};
  }
  if (offsets.values[nodeCount] !== targets.values.length)
    return {reason: 'offsets must end at the targets length'};
  for (let edge = 0; edge < targets.values.length; edge++) {
    const node = targets.values[edge];
    if (!Number.isSafeInteger(node) || node < 0 || node >= nodeCount)
      return {reason: 'targets must contain integer node keys within the layout'};
  }

  const iterationAxisSize = record.axes.axes.find(axis => axis.id === 'iteration')?.size;
  const isFullFrame = (capture: GPUComputationCapture) =>
    capture.keySpace === 'node' &&
    capture.elementType === 'f32' &&
    (capture.components ?? 1) === 1 &&
    getCaptureFirstKey(capture) === 0 &&
    capture.values.length === nodeCount &&
    capture.iteration !== undefined &&
    Number.isSafeInteger(capture.iteration) &&
    capture.iteration >= 0 &&
    (iterationAxisSize === undefined || capture.iteration < iterationAxisSize) &&
    resolveGPUComputationCaptureGraph(record, capture) === graph;
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const isRoundReadback = (capture: GPUComputationCapture) => {
    const producer = capture.afterNode === undefined ? undefined : nodes.get(capture.afterNode);
    if (producer?.workload?.variant === 'finalize' || producer?.loop?.phase === 'gate')
      return false;
    // A tap after zero-based loop body i observes its completed round i + 1.
    if (producer?.loop) {
      return (
        capture.iteration === producer.loop.iteration + 1 &&
        (capture.resource === undefined || producer.writes.includes(capture.resource))
      );
    }
    // The retained Chicago trace uses explicit <name>-round-<round> capture IDs.
    return capture.id === `${capture.name}-round-${capture.iteration}`;
  };
  const identity = (capture: GPUComputationCapture) =>
    JSON.stringify([capture.name, capture.resource]);
  const reference = geometry.valuesCapture;
  // An explicit ID can anchor the series at a different frame, including its final readback.
  // Only eligible round taps of that series contribute observations.
  const anchor =
    resolveCaptureCompanion(record, observation, reference) ??
    (reference === undefined
      ? undefined
      : getAllCaptures(record).find(capture => capture.id === reference));
  if (
    anchor &&
    (!readbackSet.has(anchor) || resolveGPUComputationCaptureGraph(record, anchor) !== graph)
  )
    return {reason: 'valuesCapture must identify a readback series in the context graph'};
  const groups = new Map<string, GPUComputationCapture[]>();
  for (const capture of readbacks) {
    if (!isFullFrame(capture) || !isRoundReadback(capture)) continue;
    const key = identity(capture);
    if (anchor ? key !== identity(anchor) : reference !== undefined && capture.name !== reference)
      continue;
    const group = groups.get(key) ?? [];
    group.push(capture);
    groups.set(key, group);
  }
  if (groups.size > 1) return {reason: 'valuesCapture must identify one unambiguous round series'};
  const [snapshots = []] = groups.values();
  if (new Set(snapshots.map(capture => capture.iteration)).size < 2) {
    return {
      reason:
        'snapshots must contain full zero-based float32 node readbacks at two distinct observed rounds of one capture'
    };
  }
  const byIteration = (left: GPUComputationCapture, right: GPUComputationCapture) =>
    left.iteration! - right.iteration!;
  snapshots.sort(byIteration);
  const selectedIdentity = identity(snapshots[0]);
  const replays = (record.captures?.replays ?? [])
    .filter(
      capture =>
        capture.provenance === 'gpu-replay' &&
        identity(capture) === selectedIdentity &&
        isFullFrame(capture)
    )
    .sort(byIteration);
  return {graph, geometry, layout, offsets, targets, snapshots, replays};
}
