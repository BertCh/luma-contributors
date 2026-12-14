// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import type {ElementStemChunk} from './element-stem-renderer';

/** A spatial source to consider for the emitter budget. */
export interface StemGroupingElement {
  /** Unique scene element identifier. */
  elementId: string;
  /** World position in metres. */
  position: Vector3Tuple;
  /** Representative frequency in hertz, when known. */
  frequency?: number;
}

/** Emitter budget and distance settings for grouping sources. */
export interface StemGroupingOptions {
  /** Maximum number of groups, including focused singletons. */
  maximumGroupCount: number;
  /** IDs of elements that must retain independent emitters. */
  focusElementIds?: readonly string[];
  /** Distance in metres equivalent to one octave of register difference. Defaults to 0.25. */
  registerDistance?: number;
}

/** Elements assigned to one emitter, with their geometric centroid and representative register. */
export interface StemGroup {
  /** Stable identifier derived from the sorted member IDs. */
  groupId: string;
  /** Member IDs in lexicographic order. */
  elementIds: string[];
  /** Unweighted geometric centroid in world metres. */
  position: Vector3Tuple;
  /** Geometric mean of known member frequencies in hertz. */
  frequency?: number;
}

interface StemCluster {
  elementIds: string[];
  position: Vector3Tuple;
  frequency?: number;
  logFrequency: number;
  frequencyCount: number;
}

/**
 * Fits emitters to the budget by repeatedly merging the closest unfocused centroids.
 * The distance combines world metres with octave separation scaled by registerDistance.
 * Pairs lacking a known register are compared using position alone.
 *
 * Pooling nearby sources is an approximation for sources within the listener's localization
 * blur and in a similar register. Emit the mixed audio from the chunk's energy-weighted
 * centroid (computeStemGroupPosition). This loses spatial detail, individual directivity
 * and source-specific early reflections. The forced merges have no perceptual distance
 * bound, so a tight budget or a nearby listener can make the approximation audible.
 * The pair search is cubic in the number of elements in the worst case and is intended
 * for scene planning.
 */
export function groupElementStems(
  elements: readonly StemGroupingElement[],
  options: StemGroupingOptions
): StemGroup[] {
  const {maximumGroupCount, focusElementIds = [], registerDistance = 0.25} = options;
  if (!(Number.isSafeInteger(maximumGroupCount) && maximumGroupCount >= 0)) {
    throw new RangeError('groupElementStems maximumGroupCount must be a non-negative integer');
  }
  if (!(registerDistance >= 0 && Number.isFinite(registerDistance))) {
    throw new RangeError('groupElementStems registerDistance must be finite and non-negative');
  }
  const focus = new Set(focusElementIds);
  if (focus.size > maximumGroupCount) {
    throw new RangeError('groupElementStems focus count exceeds the emitter budget');
  }
  const sorted = [...elements].sort((first, second) =>
    compareIds(first.elementId, second.elementId)
  );
  const clusters: StemCluster[] = [];
  const focused: StemCluster[] = [];
  let previousId: string | undefined;
  for (const {elementId, position, frequency} of sorted) {
    if (elementId === previousId) {
      throw new Error(`groupElementStems duplicate elementId "${elementId}"`);
    }
    if (!position.every(Number.isFinite)) {
      throw new RangeError(`groupElementStems position must be finite for "${elementId}"`);
    }
    if (frequency !== undefined && !(frequency > 0 && Number.isFinite(frequency))) {
      throw new RangeError(
        `groupElementStems frequency must be positive and finite for "${elementId}"`
      );
    }
    previousId = elementId;
    const cluster = {
      elementIds: [elementId],
      position,
      frequency,
      logFrequency: frequency === undefined ? 0 : Math.log2(frequency),
      frequencyCount: Number(frequency !== undefined)
    };
    (focus.delete(elementId) ? focused : clusters).push(cluster);
  }
  if (focus.size > 0) {
    throw new Error(`groupElementStems unknown focus element IDs: ${[...focus].join(', ')}`);
  }
  const availableCount = maximumGroupCount - focused.length;
  if (availableCount === 0 && clusters.length > 0) {
    throw new RangeError('groupElementStems emitter budget has no room for unfocused elements');
  }

  while (clusters.length > availableCount) {
    let closestDistance = Infinity;
    let closestFirst = 0;
    let closestSecond = 1;
    // Cluster order follows the smallest member ID. Retain the first pair on ties.
    for (let firstIndex = 0; firstIndex < clusters.length - 1; firstIndex++) {
      const first = clusters[firstIndex];
      for (let secondIndex = firstIndex + 1; secondIndex < clusters.length; secondIndex++) {
        const second = clusters[secondIndex];
        const distance = Math.hypot(
          first.position[0] - second.position[0],
          first.position[1] - second.position[1],
          first.position[2] - second.position[2],
          first.frequencyCount && second.frequencyCount
            ? registerDistance * (first.logFrequency - second.logFrequency)
            : 0
        );
        if (distance < closestDistance) {
          closestDistance = distance;
          closestFirst = firstIndex;
          closestSecond = secondIndex;
        }
      }
    }
    clusters[closestFirst] = mergeStemClusters(clusters[closestFirst], clusters[closestSecond]);
    clusters.splice(closestSecond, 1);
  }

  return [...focused, ...clusters]
    .sort((first, second) => compareIds(first.elementIds[0], second.elementIds[0]))
    .map(({elementIds, position, frequency}) => ({
      groupId: JSON.stringify(elementIds),
      elementIds,
      position,
      ...(frequency === undefined ? {} : {frequency})
    }));
}

/**
 * Sums member samples into one standalone mono buffer per group, in group order. Stems
 * missing from the chunk contribute silence. Each sum is rounded once to Float32 output.
 */
export function mixStemGroups(
  chunk: ElementStemChunk,
  groups: readonly StemGroup[]
): Float32Array[] {
  const audioByElement = new Map(chunk.stems.map(stem => [stem.elementId, stem.audio]));
  const sampleCount = chunk.stems[0]?.audio.length ?? 0;
  return groups.map(group => {
    const members: Float32Array[] = [];
    for (const elementId of group.elementIds) {
      const audio = audioByElement.get(elementId);
      if (audio) {
        members.push(audio);
      }
    }
    const mixed = new Float32Array(sampleCount);
    if (members.length === 1) {
      mixed.set(members[0]);
    } else if (members.length > 1) {
      for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
        let sample = 0;
        for (let memberIndex = 0; memberIndex < members.length; memberIndex++) {
          sample += members[memberIndex][sampleIndex];
        }
        mixed[sampleIndex] = sample;
      }
    }
    return mixed;
  });
}

/**
 * Computes an emitter position in world metres using squared mono amplitudes summed
 * over the chunk as relative energy weights. This assumes the stems share a sample
 * rate and amplitude calibration. Silent or absent stems carry zero weight.
 * A fully silent group falls back to its geometric centroid.
 */
export function computeStemGroupPosition(
  chunk: ElementStemChunk,
  group: StemGroup,
  positions: ReadonlyMap<string, Vector3Tuple>
): Vector3Tuple {
  const audioByElement = new Map(chunk.stems.map(stem => [stem.elementId, stem.audio]));
  let totalEnergy = 0;
  let weightedPositionX = 0;
  let weightedPositionY = 0;
  let weightedPositionZ = 0;
  for (const elementId of group.elementIds) {
    const audio = audioByElement.get(elementId);
    if (!audio) {
      continue;
    }
    let energy = 0;
    for (let sampleIndex = 0; sampleIndex < audio.length; sampleIndex++) {
      const sample = audio[sampleIndex];
      energy += sample * sample;
    }
    if (energy === 0) {
      continue;
    }
    const position = positions.get(elementId);
    if (!position) {
      throw new Error(`computeStemGroupPosition missing position for "${elementId}"`);
    }
    weightedPositionX += energy * position[0];
    weightedPositionY += energy * position[1];
    weightedPositionZ += energy * position[2];
    totalEnergy += energy;
  }
  return totalEnergy > 0
    ? [
        weightedPositionX / totalEnergy,
        weightedPositionY / totalEnergy,
        weightedPositionZ / totalEnergy
      ]
    : group.position;
}

function mergeStemClusters(first: StemCluster, second: StemCluster): StemCluster {
  const firstCount = first.elementIds.length;
  const secondCount = second.elementIds.length;
  const count = firstCount + secondCount;
  const firstWeight = firstCount / count;
  const secondWeight = secondCount / count;
  const frequencyCount = first.frequencyCount + second.frequencyCount;
  const logFrequency =
    frequencyCount === 0
      ? 0
      : (first.logFrequency * first.frequencyCount + second.logFrequency * second.frequencyCount) /
        frequencyCount;
  return {
    elementIds: [...first.elementIds, ...second.elementIds].sort(compareIds),
    position: [
      first.position[0] * firstWeight + second.position[0] * secondWeight,
      first.position[1] * firstWeight + second.position[1] * secondWeight,
      first.position[2] * firstWeight + second.position[2] * secondWeight
    ],
    frequency:
      first.frequency !== undefined && second.frequency !== undefined
        ? 2 ** logFrequency
        : (first.frequency ?? second.frequency),
    logFrequency,
    frequencyCount
  };
}

function compareIds(first: string, second: string): number {
  return first < second ? -1 : Number(first > second);
}
