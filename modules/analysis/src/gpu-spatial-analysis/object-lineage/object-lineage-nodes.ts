// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUObjectLineage} from './gpu-object-lineage';
import {
  LINEAGE_STATE_WORDS,
  LINEAGE_WGSL,
  STORE_EVENT_WGSL,
  type AddLineageKernel,
  read,
  write
} from './object-lineage-kernels';
import {OBJECT_LINEAGE_ID} from './object-lineage-parameters';
import {addObjectLineageTransition} from './object-lineage-transition';

export function getObjectLineageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUObjectLineage
): GPUCommandNode<Parameters>[] {
  const {id, props, observationCount, observationOffsets, eventSlotCount} = contributor;
  const {output} = props;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add: AddLineageKernel<Parameters> = (variant, options) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${variant}`,
        operation: OBJECT_LINEAGE_ID,
        variant,
        ...options
      })
    );
  };
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', Math.max(1, length));
  const state = words('state', LINEAGE_STATE_WORDS);
  const eventCounts = words('event-counts', eventSlotCount);
  const eventRecords = words('event-records', eventSlotCount * 4);
  const eventPrefixes = words('event-prefixes', eventSlotCount);
  const lineageIds = words('lineage-ids', observationCount);
  const observationRows = words('observations', observationCount);
  const observations = words('observation-records', observationCount * 4);

  add('initialize', {
    bindings: [write('state', state), write('eventPrefixes', eventPrefixes)],
    invocationCount: LINEAGE_STATE_WORDS,
    body: `state[stateOffset + index] = 0u;
  if (index == 0u) { eventPrefixes[eventPrefixesOffset] = 0u; }`
  });

  const firstCount = observationOffsets[1];
  if (firstCount > 0) {
    add('initial-observations', {
      bindings: [
        write('lineageIds', lineageIds),
        write('eventCounts', eventCounts),
        write('eventRecords', eventRecords)
      ],
      invocationCount: firstCount,
      declarations: LINEAGE_WGSL + STORE_EVENT_WGSL,
      body: `lineageIds[lineageIdsOffset + index] = index;
  storeEvents(index, 0u, 1u << EVENT_APPEAR, NO_ROW, index, 1.0);`
    });
  }

  for (const [epoch, {areas, lengths}] of props.epochs.entries()) {
    if (areas.length === 0) continue;
    add(`epoch-${epoch}-read-metrics`, {
      bindings: [
        read('areas', areas),
        read('lengths', lengths),
        write('observations', observations),
        write('observationRows', observationRows),
        write('state', state, 'atomic<u32>')
      ],
      invocationCount: areas.length,
      declarations:
        LINEAGE_WGSL +
        /* wgsl */ `
fn isFiniteNonnegativeMetric(bits: u32) -> bool {
  // Accept both zeros and preserve the sign of a negative subnormal for validation.
  return bits < 0x7f800000u || bits == 0x80000000u;
}
`,
      body: `let observation = ${observationOffsets[epoch]}u + index;
  let areaBits = areas[areasOffset + index];
  let perimeterBits = lengths[lengthsOffset + index];
  let measuresValid = isFiniteNonnegativeMetric(areaBits) && isFiniteNonnegativeMetric(perimeterBits);
  if (!measuresValid) { atomicAdd(&state[stateOffset + INVALID_METRICS], 1u); }
  let address = observationsOffset + observation * 4u;
  observations[address] = ${epoch}u;
  observations[address + 1u] = u32(measuresValid);
  observations[address + 2u] = areaBits;
  observations[address + 3u] = perimeterBits;
  observationRows[observationRowsOffset + observation] = observation;`
    });
  }

  let eventOffset = firstCount;
  for (const [index, transition] of props.transitions.entries()) {
    const epoch = index + 1;
    const leftOffset = observationOffsets[index];
    const rightOffset = observationOffsets[epoch];
    const leftCount = rightOffset - leftOffset;
    const rightCount = observationOffsets[epoch + 1] - rightOffset;
    addObjectLineageTransition(graph, add, {
      id,
      epoch,
      transition,
      leftCount,
      rightCount,
      leftOffset,
      rightOffset,
      eventOffset,
      lineageIds,
      state,
      eventCounts,
      eventRecords
    });
    eventOffset += leftCount + rightCount + transition.conflation.leftRows.length;
  }

  if (observationCount > 0) {
    const sortedIds = words('sorted-ids', observationCount);
    const sortedRows = words('sorted-rows', observationCount);
    nodes.push(
      ...new GPUSort({
        id: `${id}-history-sort`,
        keys: lineageIds,
        values: observationRows,
        outputKeys: sortedIds,
        outputValues: sortedRows,
        keyBits: getSortKeyBits(observationCount - 1)
      }).getCommandNodes(graph)
    );

    add('publish-object-ids', {
      bindings: [
        read('lineageIds', lineageIds),
        read('state', state),
        write('objectIds', output.objectIds)
      ],
      invocationCount: observationCount,
      declarations: LINEAGE_WGSL,
      body: `let certified = state[stateOffset + INPUT_INCOMPLETE] == 0u;
  objectIds[objectIdsOffset + index] = select(NO_ROW, lineageIds[lineageIdsOffset + index], certified);`
    });

    const historyReads = [
      read('sortedRows', sortedRows),
      read('observations', observations),
      read('state', state)
    ];
    const historyRow = `let certified = state[stateOffset + INPUT_INCOMPLETE] == 0u;
  let observation = select(index, sortedRows[sortedRowsOffset + index], certified);
  let address = observationsOffset + observation * 4u;`;
    add('publish-history-keys', {
      bindings: [
        ...historyReads,
        read('sortedIds', sortedIds),
        write('objectIds', output.history.objectIds),
        write('observedRows', output.history.observationRows),
        write('epochs', output.history.epochs)
      ],
      invocationCount: observationCount,
      declarations: LINEAGE_WGSL,
      body: `${historyRow}
  objectIds[objectIdsOffset + index] = select(NO_ROW, sortedIds[sortedIdsOffset + index], certified);
  observedRows[observedRowsOffset + index] = observation;
  epochs[epochsOffset + index] = observations[address];`
    });

    add('publish-history-metrics', {
      bindings: [
        ...historyReads,
        write('metrics', output.history.geometryMetrics),
        write('validity', output.history.validity)
      ],
      invocationCount: observationCount,
      declarations: LINEAGE_WGSL,
      body: `${historyRow}
  let usable = certified && observations[address + 1u] != 0u;
  let nanBits = 0x7fc00000u;
  metrics[metricsOffset + index * 2u] = select(nanBits, observations[address + 2u], usable);
  metrics[metricsOffset + index * 2u + 1u] = select(nanBits, observations[address + 3u], usable);
  validity[validityOffset + index] = u32(usable);`
    });
  }

  const eventCapacity = output.events.epochs.length;
  if (eventSlotCount > 0) {
    // The total is at most twice the bounded slot count, so a uint32 scan cannot wrap.
    nodes.push(
      ...new GPUScan({
        id: `${id}-event-scan`,
        input: eventCounts,
        output: eventPrefixes,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );
  }
  if (eventSlotCount > 0 && eventCapacity > 0) {
    add('publish-events', {
      bindings: [
        read('prefixes', eventPrefixes),
        read('eventRecords', eventRecords),
        read('state', state),
        write('epochs', output.events.epochs),
        write('eventTypes', output.events.eventTypes),
        write('sourceRows', output.events.sourceObservationRows),
        write('destinationRows', output.events.destinationObservationRows),
        write('confidence', output.events.confidence, 'f32')
      ],
      invocationCount: eventSlotCount,
      declarations:
        LINEAGE_WGSL +
        /* wgsl */ `
fn publish(row: u32, address: u32, eventType: u32) {
  if (row >= ${eventCapacity}u) { return; }
  epochs[epochsOffset + row] = eventRecords[address] >> 8u;
  eventTypes[eventTypesOffset + row] = eventType;
  sourceRows[sourceRowsOffset + row] = eventRecords[address + 1u];
  destinationRows[destinationRowsOffset + row] = eventRecords[address + 2u];
  confidence[confidenceOffset + row] = bitcast<f32>(eventRecords[address + 3u]);
}
`,
      body: `if (state[stateOffset + INPUT_INCOMPLETE] != 0u) { return; }
  var start = 0u;
  if (index > 0u) { start = prefixes[prefixesOffset + index - 1u]; }
  let end = prefixes[prefixesOffset + index];
  if (start == end || start >= ${eventCapacity}u) { return; }
  let address = eventRecordsOffset + index * 4u;
  let eventMask = eventRecords[address] & 0xffu;
  publish(start, address, firstTrailingBit(eventMask));
  if (end - start == 2u) { publish(start + 1u, address, EVENT_MERGE); }`
    });
  }

  const {status} = output;
  const statusReads = [read('prefixes', eventPrefixes), read('state', state)];
  const statusValues = `let incomplete = state[stateOffset + INPUT_INCOMPLETE];
  let required = select(prefixes[prefixesOffset + ${Math.max(1, eventSlotCount) - 1}u], 0u, incomplete != 0u);
  let overflow = u32(required > ${eventCapacity}u);`;
  add('publish-counts', {
    bindings: [
      ...statusReads,
      write('outCount', status.count),
      write('outRequiredCount', status.requiredCount),
      write('outOverflow', status.overflow)
    ],
    invocationCount: 1,
    declarations: LINEAGE_WGSL,
    body: `${statusValues}
  outCount[outCountOffset] = min(required, ${eventCapacity}u);
  outRequiredCount[outRequiredCountOffset] = required;
  outOverflow[outOverflowOffset] = overflow;`
  });
  add('publish-diagnostics', {
    bindings: [
      ...statusReads,
      write('outInvalidCount', status.invalidCount),
      write('outApproximation', status.approximation),
      write('outInputIncomplete', status.inputIncomplete),
      write('outComplete', status.complete)
    ],
    invocationCount: 1,
    declarations: LINEAGE_WGSL,
    body: `${statusValues}
  let invalidCount = state[stateOffset + INVALID_METRICS];
  outInvalidCount[outInvalidCountOffset] = invalidCount;
  outApproximation[outApproximationOffset] = state[stateOffset + APPROXIMATION];
  outInputIncomplete[outInputIncompleteOffset] = incomplete;
  outComplete[outCompleteOffset] = u32(incomplete == 0u && invalidCount == 0u && overflow == 0u);`
  });
  return nodes;
}
