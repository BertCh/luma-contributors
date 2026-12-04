// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_NETWORK_AUDIT_ISSUE,
  GPU_NETWORK_AUDIT_NONE
} from '../../../src/gpu-network/network-audit/index';

const ISSUE = GPU_NETWORK_AUDIT_ISSUE;
const NONE = GPU_NETWORK_AUDIT_NONE;

export type AuditEdge = {
  nodes: readonly [number, number];
  length: number;
  directions?: number;
  equivalence?: number;
};

export type AuditRow = {
  id: number;
  issueFlags: number;
  relatedRow: number;
  degrees: [number, number, number];
};

export const AUDIT_LITERAL_CASES: readonly {
  name: string;
  nodeCount: number;
  edges: readonly AuditEdge[];
  rows: readonly AuditRow[];
  invalidCount: number;
  unresolvedCount: number;
}[] = [
  {
    name: 'a closed road at a physical T-junction',
    nodeCount: 4,
    edges: [
      {nodes: [0, 1], length: 1},
      {nodes: [1, 2], length: 1},
      {nodes: [1, 3], length: 1, directions: 0}
    ],
    rows: [
      {id: 0, issueFlags: 16, relatedRow: NONE, degrees: [1, 1, 1]},
      {id: 2, issueFlags: 16, relatedRow: NONE, degrees: [1, 1, 1]},
      {id: 3, issueFlags: 272, relatedRow: 3, degrees: [1, 0, 0]}
    ],
    invalidCount: 0,
    unresolvedCount: 0
  },
  {
    name: 'a degree-two node with a closed continuation',
    nodeCount: 3,
    edges: [
      {nodes: [0, 1], length: 1},
      {nodes: [1, 2], length: 1, directions: 0}
    ],
    rows: [
      {id: 0, issueFlags: 16, relatedRow: NONE, degrees: [1, 1, 1]},
      {id: 2, issueFlags: 272, relatedRow: 2, degrees: [1, 0, 0]}
    ],
    invalidCount: 0,
    unresolvedCount: 0
  },
  {
    name: 'same-direction and opposite-direction copies of an oriented ring',
    nodeCount: 1,
    edges: [
      {nodes: [0, 0], length: 3, directions: 1, equivalence: 12},
      {nodes: [0, 0], length: 3, directions: 2, equivalence: 12},
      {nodes: [0, 0], length: 3, directions: 1, equivalence: 12}
    ],
    rows: [
      {id: 0, issueFlags: 4, relatedRow: NONE, degrees: [0, 0, 0]},
      {id: 1, issueFlags: 4, relatedRow: NONE, degrees: [0, 0, 0]},
      {id: 2, issueFlags: 2, relatedRow: 0, degrees: [0, 0, 0]}
    ],
    invalidCount: 0,
    unresolvedCount: 0
  },
  {
    name: 'an invalid direction on an exactly zero-length edge',
    nodeCount: 2,
    edges: [{nodes: [0, 1], length: 0, directions: 4}],
    rows: [
      {id: 0, issueFlags: 256, relatedRow: 0, degrees: [0, 0, 0]},
      {id: 1, issueFlags: 256, relatedRow: 1, degrees: [0, 0, 0]},
      {id: 0, issueFlags: 9, relatedRow: NONE, degrees: [0, 0, 0]}
    ],
    invalidCount: 1,
    unresolvedCount: 0
  },
  {
    name: 'opposite ring masks without common orientation evidence',
    nodeCount: 1,
    edges: [
      {nodes: [0, 0], length: 3, directions: 1},
      {nodes: [0, 0], length: 3, directions: 2}
    ],
    rows: [
      {id: 0, issueFlags: 1024, relatedRow: NONE, degrees: [0, 0, 0]},
      {id: 1, issueFlags: 1024, relatedRow: NONE, degrees: [0, 0, 0]}
    ],
    invalidCount: 0,
    unresolvedCount: 2
  },
  {
    name: 'two same-direction endpoint matches without equivalence evidence',
    nodeCount: 2,
    edges: [
      {nodes: [0, 1], length: 5},
      {nodes: [0, 1], length: 5}
    ],
    rows: [
      {id: 0, issueFlags: 1024, relatedRow: NONE, degrees: [0, 0, 0]},
      {id: 1, issueFlags: 1024, relatedRow: NONE, degrees: [0, 0, 0]}
    ],
    invalidCount: 0,
    unresolvedCount: 2
  }
];

export const AUDIT_FIXTURE: {
  nodeCount: number;
  edges: readonly AuditEdge[];
  preserved: readonly number[];
} = {
  nodeCount: 12,
  edges: [
    {nodes: [0, 1], length: 4, equivalence: 41},
    {nodes: [1, 0], length: 4, equivalence: 41},
    {nodes: [1, 0], length: 6, equivalence: 42},
    {nodes: [1, 2], length: 1, equivalence: 80},
    {nodes: [2, 3], length: 2, equivalence: 81},
    {nodes: [3, 4], length: 1, directions: 1},
    {nodes: [5, 4], length: 1, directions: 1},
    {nodes: [3, 6], length: 1, directions: 1},
    {nodes: [7, 8], length: 1, directions: 1},
    {nodes: [10, 10], length: 2},
    {nodes: [4, 4], length: -0},
    {nodes: [0, 11], length: 1, directions: 0}
  ],
  preserved: [5]
};

/** Small-case oracle using source-ordered maps, explicit incidence lists and breadth-first search. */
export function auditNetworkOnCPU(
  nodeCount: number,
  edges: readonly AuditEdge[],
  preservedNodes: readonly number[] = [],
  solveComponents = true
): {rows: AuditRow[]; invalidCount: number; unresolvedCount: number} {
  const edgeRows: AuditRow[] = [];
  const edgeEvidence = edges.map(() => ({flags: 0, relatedRow: NONE}));
  const pairGroups = new Map<string, number[]>();
  const canonicalEdges = new Map<string, number>();
  const directionIdentities = new Map<number, string>();
  const incidences: number[][] = Array.from({length: nodeCount}, () => []);
  const routingIncidences: number[][] = Array.from({length: nodeCount}, () => []);
  const arrivals = Array<number>(nodeCount).fill(0);
  const departures = Array<number>(nodeCount).fill(0);
  const externalArrivals = new Set<number>();
  const externalDepartures = new Set<number>();
  let invalidCount = 0;

  for (const [edgeRow, edge] of edges.entries()) {
    const [firstNode, secondNode] = edge.nodes;
    const directions = edge.directions ?? 3;
    const length = Math.fround(edge.length);
    const evidence = edgeEvidence[edgeRow];
    if (length === 0) evidence.flags |= ISSUE.zeroLengthEdge;
    if (
      firstNode < 0 ||
      firstNode >= nodeCount ||
      secondNode < 0 ||
      secondNode >= nodeCount ||
      directions < 0 ||
      directions > 3 ||
      !Number.isFinite(length) ||
      length < 0
    ) {
      evidence.flags |= ISSUE.invalidEdge;
      invalidCount++;
      continue;
    }
    const pair = JSON.stringify(firstNode <= secondNode ? edge.nodes : [secondNode, firstNode]);
    const arcs: [number, number][] = [];
    if (directions === 1 || directions === 3) arcs.push([firstNode, secondNode]);
    if (directions === 2 || directions === 3) arcs.push([secondNode, firstNode]);
    const directionIdentity =
      firstNode === secondNode
        ? String(directions)
        : JSON.stringify([...arcs].sort(([left], [right]) => left - right));
    directionIdentities.set(edgeRow, directionIdentity);
    const equivalence = knownEquivalence(edge);
    if (equivalence !== undefined) {
      const key = JSON.stringify([pair, equivalence, directionIdentity]);
      const earlier = canonicalEdges.get(key);
      if (earlier !== undefined) {
        evidence.flags |= ISSUE.duplicateEdge;
        evidence.relatedRow = earlier;
        continue;
      }
      canonicalEdges.set(key, edgeRow);
    }
    const siblings = pairGroups.get(pair) ?? [];
    siblings.push(edgeRow);
    pairGroups.set(pair, siblings);

    incidences[firstNode].push(secondNode);
    incidences[secondNode].push(firstNode);
    if (arcs.length > 0) {
      routingIncidences[firstNode].push(secondNode);
      routingIncidences[secondNode].push(firstNode);
      for (const [departure, arrival] of arcs) {
        departures[departure]++;
        arrivals[arrival]++;
        if (departure !== arrival) {
          externalDepartures.add(departure);
          externalArrivals.add(arrival);
        }
      }
    }
  }

  for (const siblings of pairGroups.values()) {
    for (const [index, left] of siblings.entries()) {
      for (const right of siblings.slice(index + 1)) {
        const leftGroup = knownEquivalence(edges[left]);
        const rightGroup = knownEquivalence(edges[right]);
        const bothKnown = leftGroup !== undefined && rightGroup !== undefined;
        const [first, second] = edges[left].nodes;
        const comparableDirections = first !== second || bothKnown;
        if (
          (comparableDirections &&
            directionIdentities.get(left) !== directionIdentities.get(right)) ||
          (bothKnown && leftGroup !== rightGroup)
        ) {
          edgeEvidence[left].flags |= ISSUE.parallelEdge;
          edgeEvidence[right].flags |= ISSUE.parallelEdge;
        } else if (!bothKnown) {
          edgeEvidence[left].flags |= ISSUE.unresolvedEdgeMatch;
          edgeEvidence[right].flags |= ISSUE.unresolvedEdgeMatch;
        }
      }
    }
  }
  for (const [id, {flags, relatedRow}] of edgeEvidence.entries()) {
    if (flags) edgeRows.push({id, issueFlags: flags, relatedRow, degrees: [0, 0, 0]});
  }

  const components = Array<number>(nodeCount).fill(NONE);
  let mainComponent = NONE;
  let mainSize = 0;
  if (solveComponents) {
    for (let start = 0; start < nodeCount; start++) {
      if (components[start] !== NONE) continue;
      const queue = [start];
      components[start] = start;
      for (let next = 0; next < queue.length; next++) {
        for (const neighbor of routingIncidences[queue[next]]) {
          if (components[neighbor] !== NONE) continue;
          components[neighbor] = start;
          queue.push(neighbor);
        }
      }
      if (queue.length > mainSize) {
        mainSize = queue.length;
        mainComponent = start;
      }
    }
  }

  const nodeRows: AuditRow[] = [];
  for (const [id, neighbors] of incidences.entries()) {
    const physical = neighbors.length;
    const incoming = arrivals[id];
    const outgoing = departures[id];
    const preserved = preservedNodes.includes(id);
    let flags = 0;
    let relatedRow = NONE;
    const legalTerminus = preserved && physical === 1;
    if (legalTerminus) flags |= ISSUE.legalTerminus;
    if (!preserved && physical === 1) flags |= ISSUE.dangle;
    if (!legalTerminus && externalArrivals.has(id) && !externalDepartures.has(id)) {
      flags |= ISSUE.oneWayDeadEnd;
    }
    if (!legalTerminus && externalDepartures.has(id) && !externalArrivals.has(id)) {
      flags |= ISSUE.oneWaySource;
    }
    const matchingThroughMovements =
      (incoming === 1 && outgoing === 1) || (incoming === 2 && outgoing === 2);
    if (
      !preserved &&
      physical === 2 &&
      routingIncidences[id].length === 2 &&
      new Set(neighbors).size === 2 &&
      matchingThroughMovements
    ) {
      flags |= ISSUE.pseudoNode;
    }
    const isolated = routingIncidences[id].length === 0;
    if (isolated || (solveComponents && components[id] !== mainComponent)) {
      flags |= ISSUE.island;
      relatedRow = isolated ? id : components[id];
    }
    if (flags)
      nodeRows.push({id, issueFlags: flags, relatedRow, degrees: [physical, incoming, outgoing]});
  }
  const unresolvedCount = edgeRows.filter(
    row => (row.issueFlags & ISSUE.unresolvedEdgeMatch) !== 0
  ).length;
  return {rows: [...nodeRows, ...edgeRows], invalidCount, unresolvedCount};
}

function knownEquivalence(edge: AuditEdge): number | undefined {
  return edge.equivalence === NONE ? undefined : edge.equivalence;
}

export function makeAuditStatus<Destination>(create: (name: string) => Destination) {
  return {
    count: create('count'),
    requiredCount: create('requiredCount'),
    overflow: create('overflow'),
    complete: create('complete'),
    converged: create('converged'),
    iterationCount: create('iterationCount'),
    iterationLimitReached: create('iterationLimitReached'),
    invalidCount: create('invalidCount'),
    inputIncomplete: create('inputIncomplete'),
    unresolvedCount: create('unresolvedCount')
  };
}
