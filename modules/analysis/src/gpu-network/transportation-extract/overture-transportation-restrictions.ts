// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {prepareGPUNetworkRestrictionStates} from '../network-optimization/gpu-network-time-routing';
import {
  MAXIMUM_STATE_COUNT,
  MAXIMUM_TRANSITION_COUNT
} from '../network-optimization/network-time-routing-parameters';
import type {
  OvertureHeading,
  OvertureTransportationDiagnostic,
  OvertureTransportationExtract
} from './overture-transportation-types';
import {EXTRACT_ID, HEADINGS, type ProhibitedTransition} from './overture-transportation-rules';

// Bounds stored forbidden edge indices before the separately bounded routing expansion.
const MAXIMUM_RESTRICTION_EDGE_COUNT = 1_000_000;

export type RoadSegment = {
  id: string;
  sourceFeatureRow: number;
  connectors: readonly {id: string; at: number}[];
  connectorIndices: ReadonlyMap<string, number>;
  /** Each entry describes the two directed slots between connectors[index] and connectors[index+1]. */
  pieces: readonly Record<OvertureHeading, number | undefined>[];
  prohibitions: readonly ProhibitedTransition[];
};

export function resolveTransportationRestrictions(
  roads: ReadonlyMap<string, RoadSegment>,
  diagnostics: OvertureTransportationDiagnostic[]
): number[][] {
  const restrictions: number[][] = [];
  const seen = new Set<string>();
  let restrictionEdgeCount = 0;
  for (const source of roads.values()) {
    for (const rule of source.prohibitions) {
      const report = (reason: OvertureTransportationDiagnostic['reason'], details: string[]) => {
        diagnostics.push({
          segmentId: source.id,
          sourceFeatureRow: source.sourceFeatureRow,
          rule: 'prohibited_transitions',
          ruleIndex: rule.ruleIndex,
          reason,
          details
        });
      };
      let previous = source;
      const joined = [];
      for (const entry of rule.sequence) {
        const next = roads.get(entry.segmentId);
        if (!next) {
          report('missing-segment', [entry.segmentId]);
          break;
        }
        const fromIndex = previous.connectorIndices.get(entry.connectorId);
        const toIndex = next.connectorIndices.get(entry.connectorId);
        if (fromIndex === undefined || toIndex === undefined) {
          report('disconnected-sequence', [previous.id, entry.connectorId, next.id]);
          break;
        }
        joined.push({segment: next, fromIndex, toIndex});
        previous = next;
      }
      if (joined.length !== rule.sequence.length) continue;

      const remaining: number[] = [];
      let traversable = true;
      for (let index = 0; index < joined.length; index++) {
        const {segment, toIndex} = joined[index];
        if (index === joined.length - 1) {
          const departure = outgoing(segment, toIndex, rule.finalHeading);
          if (departure === undefined) traversable = false;
          else remaining.push(departure);
          break;
        }

        const exit = joined[index + 1].fromIndex;
        if (exit === toIndex) {
          // A via segment must actually be traversed between two of its connectors.
          report('disconnected-sequence', [segment.id, segment.connectors[exit].id]);
          traversable = false;
          break;
        }
        const step = exit > toIndex ? 1 : -1;
        const heading = step === 1 ? 'forward' : 'backward';
        for (let connector = toIndex; connector !== exit; connector += step) {
          const edge = outgoing(segment, connector, heading);
          if (edge === undefined) {
            traversable = false;
            break;
          }
          remaining.push(edge);
        }
        if (!traversable) break;
      }
      if (!traversable) continue;

      const connector = joined[0].fromIndex;
      const at = source.connectors[connector].at;
      const [lower, upper] = rule.between;
      for (const heading of HEADINGS) {
        if (rule.heading && rule.heading !== heading) continue;
        // Test the approach side of the junction, so an adjacent range that starts at the
        // exit does not govern forward arrivals, and one that ends there does not govern backward.
        const scoped =
          heading === 'forward' ? lower < at && at <= upper : lower <= at && at < upper;
        if (!scoped) continue;
        const approach =
          source.pieces[heading === 'forward' ? connector - 1 : connector]?.[heading];
        if (approach === undefined) continue;
        const sequence = [approach, ...remaining];
        const key = sequence.join(',');
        if (seen.has(key)) continue;
        restrictionEdgeCount += sequence.length;
        validateMaximumCount(
          EXTRACT_ID,
          'restriction edge indices',
          restrictionEdgeCount,
          MAXIMUM_RESTRICTION_EDGE_COUNT
        );
        seen.add(key);
        restrictions.push(sequence);
      }
    }
  }
  return restrictions;
}

function outgoing(segment: RoadSegment, connector: number, heading: OvertureHeading) {
  return segment.pieces[heading === 'forward' ? connector : connector - 1]?.[heading];
}

type RestrictionPrefix = Map<number, RestrictionPrefix>;

function validateRestrictionPrefixes(
  id: string,
  restrictions: OvertureTransportationExtract['restrictions'],
  maximumPrefixes: number,
  edgeCount: number
): void {
  // The shared builder copies and serializes every proper prefix before expanding states.
  // This trie bounds that work using one compact entry per distinct proper prefix.
  const root: RestrictionPrefix = new Map();
  let prefixCount = 0;
  for (const sequence of restrictions) {
    validateCapacity(
      id,
      'extract.restrictions sequence length',
      sequence.length,
      2,
      maximumPrefixes + 1
    );
    let prefix = root;
    for (let index = 0; index < sequence.length; index++) {
      const edge = sequence[index];
      validateRequirement(
        id,
        Number.isInteger(edge) && edge >= 0 && edge < edgeCount,
        'extract.restrictions must reference integer CSR edge slots below the edge count'
      );
      if (index === sequence.length - 1) break;
      let child = prefix.get(edge);
      if (!child) {
        prefixCount++;
        validateMaximumCount(
          id,
          'extract.restrictions proper prefix count',
          prefixCount,
          maximumPrefixes
        );
        child = new Map();
        prefix.set(edge, child);
      }
      prefix = child;
    }
  }
}

/** Builds the bounded time-routing handoff and propagates the hosted extract status. */
export function prepareOvertureTransportationRouting(extract: OvertureTransportationExtract) {
  const {offsets, neighbors, weights} = extract.topology;
  const nodeCount = extract.nodeIds.length;
  const id = 'prepareOvertureTransportationRouting';
  validateRequirement(id, nodeCount > 0, 'extract.nodeIds must contain at least one node');
  validateCapacity(id, 'extract.nodeIds.length', nodeCount, 1, MAXIMUM_STATE_COUNT);
  // A one-edge prohibition is outside this extract's API, so every edge is present from
  // the empty-history state of its source. The expanded graph can only add transitions.
  validateMaximumCount(
    id,
    'extract.topology.neighbors.length',
    neighbors.length,
    MAXIMUM_TRANSITION_COUNT
  );
  validateRequirement(
    id,
    offsets.length === nodeCount + 1 && offsets[0] === 0 && offsets[nodeCount] === neighbors.length,
    'extract.topology.offsets must delimit all CSR rows and terminate at the edge count'
  );
  validateRequirement(
    id,
    neighbors.length === weights.length && neighbors.length === extract.edges.length,
    'extract.topology.neighbors, weights and edges must have equal lengths'
  );
  validateRestrictionPrefixes(
    id,
    extract.restrictions,
    MAXIMUM_STATE_COUNT - nodeCount,
    neighbors.length
  );
  const endpoints: (readonly [number, number])[] = [];
  for (let source = 0; source < nodeCount; source++) {
    validateRequirement(
      id,
      offsets[source] <= offsets[source + 1] && offsets[source + 1] <= neighbors.length,
      'extract.topology.offsets must be nondecreasing and in the edge range'
    );
    for (let edge = offsets[source]; edge < offsets[source + 1]; edge++) {
      validateRequirement(
        id,
        Number.isFinite(weights[edge]) && weights[edge] > 0,
        'extract.topology.weights must contain positive finite durations'
      );
      endpoints.push([source, neighbors[edge]]);
    }
  }
  const expanded = prepareGPUNetworkRestrictionStates({
    nodeCount,
    edges: endpoints,
    restrictions: extract.restrictions
  });
  const costs = new Float32Array(2 * expanded.transitionCount);
  for (let transition = 0; transition < expanded.transitionCount; transition++) {
    costs[2 * transition] = weights[expanded.originalEdges[transition]];
  }
  return {
    ...expanded,
    formats: {...expanded.formats, costs: 'float32x2' as const},
    costs,
    status: extract.status,
    diagnostics: extract.diagnostics
  };
}
