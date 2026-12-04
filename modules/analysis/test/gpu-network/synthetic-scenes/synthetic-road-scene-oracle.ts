// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getReferenceSample} from '../../analysis-core/counter-random-stream/counter-random-stream-oracle';

type SceneSettings = {
  columns: number;
  rows: number;
  trackIds: Uint32Array;
  stepsPerTrack: number;
  seed: number;
  scenario?: number;
  roadSpacing?: number;
  timeStepSeconds?: number;
  observationNoiseFraction?: number;
};

type Draw = (identity: number, step: number, purpose: number) => number;

/**
 * Insert whole undirected segments and build sorted adjacency lists on the host. The walk
 * filters its candidate list explicitly and counts traversals as it visits them. All coordinate
 * and length calculations use JS doubles, rounded once when materializing results.
 */
export function getRoadSceneOracle(settings: SceneSettings, draw?: Draw) {
  const {columns, rows, trackIds, stepsPerTrack, seed, scenario = 0} = settings;
  const spacing = Math.fround(settings.roadSpacing ?? 100);
  const seconds = Math.fround(settings.timeStepSeconds ?? 1);
  const amplitude = spacing * Math.fround(settings.observationNoiseFraction ?? 0);
  const getWord: Draw =
    draw ??
    ((cell, step, purpose) =>
      getReferenceSample({seed, scenario, cell, step, draw: 0x524f4100 + purpose}).uint32);
  const nodeCount = columns * rows;
  const adjacency: number[][] = Array.from({length: nodeCount}, () => []);
  const nodePositions = new Float32Array(2 * nodeCount);
  const addRoad = (firstNode: number, secondNode: number) => {
    adjacency[firstNode].push(secondNode);
    adjacency[secondNode].push(firstNode);
  };
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const node = row * columns + column;
      nodePositions.set([column * spacing, row * spacing], 2 * node);
      if (column > 0) addRoad(node - 1, node);
      if (row > 0) addRoad(node - columns, node);
    }
  }
  let block = 0;
  for (let row = 1; row < rows; row++) {
    for (let column = 1; column < columns; column++) {
      const northeast = row * columns + column;
      if (getWord(block++, 0, 0) % 2 === 1) {
        addRoad(northeast - columns - 1, northeast);
      } else {
        addRoad(northeast - columns, northeast - 1);
      }
    }
  }
  const offsetList = [0];
  const neighborList: number[] = [];
  const weightList: number[] = [];
  for (const [node, adjacent] of adjacency.entries()) {
    adjacent.sort((first, second) => first - second);
    for (const neighbor of adjacent) {
      neighborList.push(neighbor);
      weightList.push(
        Math.hypot(
          nodePositions[2 * neighbor] - nodePositions[2 * node],
          nodePositions[2 * neighbor + 1] - nodePositions[2 * node + 1]
        )
      );
    }
    offsetList.push(neighborList.length);
  }
  const edgeVolumes = new Uint32Array(neighborList.length);
  const edgeRows: number[] = [];
  const trackOffsets = [0];
  const odPairs: number[] = [];
  const timestamps: number[] = [];
  const cleanPositions: number[] = [];
  const positions: number[] = [];
  for (const trackId of trackIds) {
    const origin = getWord(trackId, 0, 1) % nodeCount;
    let previous = -1;
    let current = origin;
    let observation = 0;
    for (let step = 0; step < stepsPerTrack; step++) {
      const choices = adjacency[current].filter(candidate => candidate !== previous);
      const next = choices[getWord(trackId, step, 2) % choices.length];
      const edgeRow = offsetList[current] + adjacency[current].indexOf(next);
      edgeRows.push(edgeRow);
      edgeVolumes[edgeRow]++;
      for (const fraction of [0.25, 0.75]) {
        for (let axis = 0; axis < 2; axis++) {
          const clean =
            (1 - fraction) * nodePositions[2 * current + axis] +
            fraction * nodePositions[2 * next + axis];
          const raw = getWord(trackId, observation, 3 + axis);
          cleanPositions.push(clean);
          positions.push(clean + amplitude * (2 * ((raw >>> 8) / 2 ** 24) - 1));
        }
        timestamps.push(observation * seconds);
        observation++;
      }
      previous = current;
      current = next;
    }
    odPairs.push(origin, current);
    trackOffsets.push(timestamps.length);
  }
  return {
    offsets: new Uint32Array(offsetList),
    neighbors: new Uint32Array(neighborList),
    weights: new Float32Array(weightList),
    nodePositions,
    positions: new Float32Array(positions),
    cleanPositions: new Float32Array(cleanPositions),
    timestamps: new Float32Array(timestamps),
    trackOffsets: new Uint32Array(trackOffsets),
    odPairs: new Uint32Array(odPairs),
    edges: new Uint32Array(edgeRows),
    counts: new Uint32Array(trackIds.length).fill(stepsPerTrack),
    edgeVolumes,
    complete: new Uint32Array([1])
  };
}

/** Two deterministic demands from a fixed seed and track-ID pool on a 2×2 block. */
export function getRoadSceneAssignmentFixture() {
  const candidates = {
    columns: 2,
    rows: 2,
    stepsPerTrack: 3,
    seed: 300,
    roadSpacing: 4,
    trackIds: Uint32Array.from({length: 64}, (_, track) => track)
  };
  const scene = getRoadSceneOracle(candidates);
  let closedTrackId: number | undefined;
  let detourTrackId: number | undefined;
  let directEdgeRow = -1;
  for (const [track, trackId] of candidates.trackIds.entries()) {
    const origin = scene.odPairs[2 * track];
    const destination = scene.odPairs[2 * track + 1];
    if (origin === destination) {
      closedTrackId ??= trackId;
    } else if (detourTrackId === undefined) {
      const firstEdge = scene.offsets[origin];
      const localEdge = scene.neighbors
        .subarray(firstEdge, scene.offsets[origin + 1])
        .indexOf(destination);
      if (localEdge >= 0) {
        detourTrackId = trackId;
        directEdgeRow = firstEdge + localEdge;
      }
    }
    if (closedTrackId !== undefined && detourTrackId !== undefined) break;
  }
  if (closedTrackId === undefined || detourTrackId === undefined) {
    throw new Error('the fixed road scene fixture needs a closed walk and a three-edge detour');
  }
  const settings = {...candidates, trackIds: Uint32Array.of(closedTrackId, detourTrackId)};
  const assignmentVolumes = new Float32Array(scene.neighbors.length);
  // The self OD has an empty shortest path. The detour's direct edge is strictly shortest:
  // every other path has at least two edges of length >= 4, whereas this edge is <= 4√2.
  assignmentVolumes[directEdgeRow] = 1;
  return {settings, assignmentVolumes};
}
