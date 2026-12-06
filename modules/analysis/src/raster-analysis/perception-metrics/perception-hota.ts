// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_FRAME_STAMP_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Default TrackEval similarity sweep, in fraction units. */
export const PERCEPTION_HOTA_THRESHOLDS: readonly number[] = Object.freeze(
  Array.from({length: 19}, (_, index) => (index + 1) / 20)
);

/** Bounds the rectangular assignment within one frame. */
export const MAXIMUM_HOTA_FRAME_DETECTIONS = 256;
/** Bounds frame metadata and ensures that integer keys for track pairs are exact in float64. */
export const MAXIMUM_HOTA_FRAMES = 10_000;
/** Bounds the number of CPU-side assignment updates, using the cubic worst-case work estimate. */
export const MAXIMUM_HOTA_ASSIGNMENT_WORK = 33_554_432;

/** One timestamp's observed detections. Unobserved tracks are omitted. IDs persist across frames. */
export type PerceptionHOTAFrame = {
  referenceIds: ArrayLike<number>;
  predictionIds: ArrayLike<number>;
  /** Reference-major [0, 1] localization similarities, for example IoU or mask-membership. */
  similarities: ArrayLike<number>;
};

/** Host snapshot of the identity, observation and completeness outputs of GPUObjectTracks3D. */
export type PerceptionHOTADenseTracks = {
  /** Layout is object-major, then frame-major. */
  objectId: ArrayLike<number>;
  validity: ArrayLike<number>;
  /** Value read from the producer's status.complete. */
  complete: number;
};

export type PerceptionHOTAStampedTracks = PerceptionHOTADenseTracks & {
  /** Original packed [frame, word] input. Retained even if the clip has no object slots. */
  timeline: Uint32Array;
  /** Packed [object, frame, word] output from the same snapshot as validity and objectId. */
  frameStamps: Uint32Array;
};

export type PerceptionHOTAFrameStamp = {
  readonly frameIndex: bigint;
  readonly timestampMicroseconds: bigint;
};

type AlignedFrame = {referenceFrame?: number; predictionFrame?: number};

function getDenseTrackSlotCount(
  id: string,
  name: string,
  tracks: PerceptionHOTADenseTracks,
  frameCount: number
): number {
  validateRequirement(id, tracks.complete === 1, `${name}.complete must be 1`);
  validateRequirement(
    id,
    tracks.objectId.length === tracks.validity.length,
    `${name}.validity length must equal ${name}.objectId length`
  );
  if (frameCount === 0) {
    validateRequirement(
      id,
      tracks.objectId.length === 0,
      `${name}.objectId must be empty for an empty timeline`
    );
    return 0;
  }
  const count = tracks.objectId.length / frameCount;
  validateCapacity(id, `${name}.objectId.length / frameCount`, count, 0, Number.MAX_SAFE_INTEGER);
  return count;
}

function buildHOTAFrames(
  id: string,
  reference: PerceptionHOTADenseTracks,
  prediction: PerceptionHOTADenseTracks,
  referenceFrameCount: number,
  predictionFrameCount: number,
  alignedFrames: readonly AlignedFrame[],
  similarityAt: (
    referenceFrame: number,
    predictionFrame: number,
    referenceSlot: number,
    predictionSlot: number
  ) => number
): PerceptionHOTAFrame[] {
  const referenceCount = getDenseTrackSlotCount(id, 'reference', reference, referenceFrameCount);
  const predictionCount = getDenseTrackSlotCount(
    id,
    'prediction',
    prediction,
    predictionFrameCount
  );
  for (const [name, tracks] of [
    ['reference', reference],
    ['prediction', prediction]
  ] as const) {
    for (let row = 0; row < tracks.validity.length; row++) {
      validateCapacity(id, `${name}.validity[${row}]`, tracks.validity[row], 0, 0xffffffff);
    }
  }
  const gatherObserved = (
    tracks: PerceptionHOTADenseTracks,
    count: number,
    frameCount: number,
    frame: number | undefined
  ) => {
    const observed: {slot: number; trackId: number}[] = [];
    if (frame === undefined) return observed;
    for (let slot = 0; slot < count; slot++) {
      const row = slot * frameCount + frame;
      if (tracks.validity[row] !== 0) {
        const trackId = tracks.objectId[row];
        validateCapacity(id, 'live objectId', trackId, 0, GPU_BACKGROUND_LABEL - 1);
        observed.push({slot, trackId});
      }
    }
    return observed;
  };
  let assignmentWork = 0;
  return alignedFrames.map(({referenceFrame, predictionFrame}) => {
    const references = gatherObserved(
      reference,
      referenceCount,
      referenceFrameCount,
      referenceFrame
    );
    const predictions = gatherObserved(
      prediction,
      predictionCount,
      predictionFrameCount,
      predictionFrame
    );
    validateCapacity(
      id,
      'reference detections per frame',
      references.length,
      0,
      MAXIMUM_HOTA_FRAME_DETECTIONS
    );
    validateCapacity(
      id,
      'prediction detections per frame',
      predictions.length,
      0,
      MAXIMUM_HOTA_FRAME_DETECTIONS
    );
    assignmentWork +=
      references.length * predictions.length * Math.min(references.length, predictions.length);
    validateMaximumCount(
      id,
      'frames assignment work estimate',
      assignmentWork,
      MAXIMUM_HOTA_ASSIGNMENT_WORK
    );
    const similarities = new Float64Array(references.length * predictions.length);
    if (referenceFrame !== undefined && predictionFrame !== undefined) {
      for (const [referenceRow, referenceTrack] of references.entries()) {
        for (const [predictionRow, predictionTrack] of predictions.entries()) {
          similarities[referenceRow * predictions.length + predictionRow] = similarityAt(
            referenceFrame,
            predictionFrame,
            referenceTrack.slot,
            predictionTrack.slot
          );
        }
      }
    }
    return {
      referenceIds: references.map(track => track.trackId),
      predictionIds: predictions.map(track => track.trackId),
      similarities
    };
  });
}

/** Builds HOTA input for clips the caller has already aligned by frame ordinal. */
export function getPerceptionHOTAFramesFromObjectTracks(
  reference: PerceptionHOTADenseTracks,
  prediction: PerceptionHOTADenseTracks,
  frameCount: number,
  similarityAt: (frame: number, referenceSlot: number, predictionSlot: number) => number
): PerceptionHOTAFrame[] {
  const id = 'getPerceptionHOTAFramesFromObjectTracks';
  validateCapacity(id, 'frameCount', frameCount, 1, MAXIMUM_HOTA_FRAMES);
  return buildHOTAFrames(
    id,
    reference,
    prediction,
    frameCount,
    frameCount,
    Array.from({length: frameCount}, (_, frame) => ({
      referenceFrame: frame,
      predictionFrame: frame
    })),
    (referenceFrame, _predictionFrame, referenceSlot, predictionSlot) =>
      similarityAt(referenceFrame, referenceSlot, predictionSlot)
  );
}

/** Decodes the shared stamp ABI without converting a 64-bit index or signed time to Number. */
export function readPerceptionHOTAFrameTimeline(timeline: Uint32Array): PerceptionHOTAFrameStamp[] {
  const id = 'readPerceptionHOTAFrameTimeline';
  const {
    wordCount,
    frameIndexLow,
    frameIndexHigh,
    timestampMicrosecondsLow,
    timestampMicrosecondsHigh
  } = GPU_FRAME_STAMP_LAYOUT;
  const frameCount = timeline.length / wordCount;
  validateCapacity(id, 'timeline.length / stamp word count', frameCount, 0, MAXIMUM_HOTA_FRAMES);
  const frames: PerceptionHOTAFrameStamp[] = [];
  for (let frame = 0; frame < frameCount; frame++) {
    const word = frame * wordCount;
    const frameIndex =
      (BigInt(timeline[word + frameIndexHigh]) << 32n) | BigInt(timeline[word + frameIndexLow]);
    const timestampMicroseconds = BigInt.asIntN(
      64,
      (BigInt(timeline[word + timestampMicrosecondsHigh]) << 32n) |
        BigInt(timeline[word + timestampMicrosecondsLow])
    );
    const previous = frames[frame - 1];
    validateRequirement(
      id,
      !previous ||
        (frameIndex > previous.frameIndex &&
          timestampMicroseconds > previous.timestampMicroseconds),
      'timeline frame indices and timestamps must both increase strictly'
    );
    frames.push({frameIndex, timestampMicroseconds});
  }
  return frames;
}

/**
 * Aligns certified dense snapshots. Use timestamp identity when an annotation schedule has
 * its own frame ordinals and both timelines already share a clock.
 * The default union keeps one-sided frames. Reference selection keeps only annotated frames.
 * The callback receives original frame ordinals and original object slots on each side.
 */
export function getPerceptionHOTAFramesFromStampedObjectTracks(
  reference: PerceptionHOTAStampedTracks,
  prediction: PerceptionHOTAStampedTracks,
  similarityAt: (
    referenceFrame: number,
    predictionFrame: number,
    referenceSlot: number,
    predictionSlot: number
  ) => number,
  frameSelection: 'union' | 'reference' = 'union',
  frameIdentity: 'frame-index' | 'timestamp' = 'frame-index'
): PerceptionHOTAFrame[] {
  const id = 'getPerceptionHOTAFramesFromStampedObjectTracks';
  validateRequirement(
    id,
    frameSelection === 'union' || frameSelection === 'reference',
    'frameSelection must be union or reference'
  );
  validateRequirement(
    id,
    frameIdentity === 'frame-index' || frameIdentity === 'timestamp',
    'frameIdentity must be frame-index or timestamp'
  );
  function validateSnapshot(
    name: string,
    tracks: PerceptionHOTAStampedTracks
  ): PerceptionHOTAFrameStamp[] {
    const frames = readPerceptionHOTAFrameTimeline(tracks.timeline);
    const slotCount = getDenseTrackSlotCount(id, name, tracks, frames.length);
    validateRequirement(
      id,
      tracks.frameStamps.length === slotCount * tracks.timeline.length,
      `${name}.frameStamps must contain one packed stamp per trajectory row`
    );
    for (let slot = 0; slot < slotCount; slot++) {
      for (let word = 0; word < tracks.timeline.length; word++) {
        validateRequirement(
          id,
          tracks.frameStamps[slot * tracks.timeline.length + word] === tracks.timeline[word],
          `${name}.frameStamps must match its timeline in object-major order`
        );
      }
    }
    return frames;
  }
  const referenceFrames = validateSnapshot('reference', reference);
  const predictionFrames = validateSnapshot('prediction', prediction);
  const key = frameIdentity === 'frame-index' ? 'frameIndex' : 'timestampMicroseconds';
  const aligned: AlignedFrame[] = [];
  let referenceFrame = 0;
  let predictionFrame = 0;
  while (referenceFrame < referenceFrames.length || predictionFrame < predictionFrames.length) {
    const referenceStamp = referenceFrames[referenceFrame];
    const predictionStamp = predictionFrames[predictionFrame];
    if (!predictionStamp || (referenceStamp && referenceStamp[key] < predictionStamp[key])) {
      aligned.push({referenceFrame: referenceFrame++});
    } else if (!referenceStamp || predictionStamp[key] < referenceStamp[key]) {
      if (frameSelection === 'union') aligned.push({predictionFrame});
      predictionFrame++;
    } else {
      validateRequirement(
        id,
        referenceStamp.timestampMicroseconds === predictionStamp.timestampMicroseconds,
        'reference and prediction timestamps must agree for a shared frame index'
      );
      aligned.push({referenceFrame: referenceFrame++, predictionFrame: predictionFrame++});
    }
  }
  validateCapacity(id, 'aligned frame count', aligned.length, 0, MAXIMUM_HOTA_FRAMES);
  return buildHOTAFrames(
    id,
    reference,
    prediction,
    referenceFrames.length,
    predictionFrames.length,
    aligned,
    similarityAt
  );
}

export type PerceptionHOTAThreshold = {
  threshold: number;
  truePositiveCount: number;
  falsePositiveCount: number;
  falseNegativeCount: number;
  detectionAccuracy: number;
  associationAccuracy: number;
  localizationAccuracy: number;
  hota: number;
};

export type PerceptionHOTAResult = {
  hota: number;
  perThreshold: readonly PerceptionHOTAThreshold[];
};

const ID = 'computePerceptionHOTAOnCPU';

type TrackPopulation = {index: number; count: number};

function countDetections(
  trackIds: ArrayLike<number>,
  trackPopulation: Map<number, TrackPopulation>,
  path: string
): void {
  const frameIds = new Set<number>();
  for (let row = 0; row < trackIds.length; row++) {
    const trackId = trackIds[row];
    validateCapacity(ID, `${path}[${row}]`, trackId, 0, GPU_BACKGROUND_LABEL - 1);
    validateRequirement(ID, !frameIds.has(trackId), `${path} must contain unique IDs per frame`);
    frameIds.add(trackId);
    const existing = trackPopulation.get(trackId);
    if (existing) {
      existing.count++;
    } else {
      trackPopulation.set(trackId, {index: trackPopulation.size, count: 1});
    }
  }
}

/** Minimum cost rectangular assignment using one augmenting path per row of the smaller side. */
function maximizeFrameWeight(
  referenceCount: number,
  predictionCount: number,
  weights: Float64Array
): [referenceRow: number, predictionRow: number][] {
  const transpose = referenceCount > predictionCount;
  const rowCount = Math.min(referenceCount, predictionCount);
  const columnCount = Math.max(referenceCount, predictionCount);
  if (rowCount === 0) return [];

  const rowPotential = new Float64Array(rowCount + 1);
  const columnPotential = new Float64Array(columnCount + 1);
  const matchedRow = new Uint32Array(columnCount + 1);
  const predecessor = new Uint32Array(columnCount + 1);
  const bestSlack = new Float64Array(columnCount + 1);
  const visited = new Uint8Array(columnCount + 1);

  for (let newRow = 1; newRow <= rowCount; newRow++) {
    matchedRow[0] = newRow;
    let currentColumn = 0;
    bestSlack.fill(Infinity);
    visited.fill(0);
    do {
      visited[currentColumn] = 1;
      const currentRow = matchedRow[currentColumn];
      let delta = Infinity;
      let nextColumn = 0;
      for (let column = 1; column <= columnCount; column++) {
        if (visited[column]) continue;
        const referenceRow = (transpose ? column : currentRow) - 1;
        const predictionRow = (transpose ? currentRow : column) - 1;
        const slack =
          -weights[referenceRow * predictionCount + predictionRow] -
          rowPotential[currentRow] -
          columnPotential[column];
        if (slack < bestSlack[column]) {
          bestSlack[column] = slack;
          predecessor[column] = currentColumn;
        }
        if (bestSlack[column] < delta) {
          delta = bestSlack[column];
          nextColumn = column;
        }
      }
      for (let column = 0; column <= columnCount; column++) {
        if (visited[column]) {
          rowPotential[matchedRow[column]] += delta;
          columnPotential[column] -= delta;
        } else {
          bestSlack[column] -= delta;
        }
      }
      currentColumn = nextColumn;
    } while (matchedRow[currentColumn] !== 0);

    do {
      const previousColumn = predecessor[currentColumn];
      matchedRow[currentColumn] = matchedRow[previousColumn];
      currentColumn = previousColumn;
    } while (currentColumn !== 0);
  }

  const result: [number, number][] = [];
  for (let column = 1; column <= columnCount; column++) {
    const row = matchedRow[column];
    if (row !== 0) result.push(transpose ? [column - 1, row - 1] : [row - 1, column - 1]);
  }
  return result;
}

/**
 * Scores a single sequence and class with TrackEval's HOTA convention (float64). One rectangular
 * maximum-weight assignment per frame uses global trajectory alignment times localization
 * similarity. Each threshold filters this same assignment. Row order breaks exact assignment
 * ties deterministically. Localization geometry is supplied and can come from GPU IoU.
 *
 * The helper reads only arrays supplied by its caller. It does no graph submission or readback.
 * Empty sequences give HOTA, DetA and AssA zero. LocA is 1 when there are no true positives,
 * following TrackEval's empty convention.
 */
export function computePerceptionHOTAOnCPU(
  frames: readonly PerceptionHOTAFrame[],
  thresholds: readonly number[] = PERCEPTION_HOTA_THRESHOLDS
): PerceptionHOTAResult {
  validateCapacity(ID, 'frames.length', frames.length, 0, MAXIMUM_HOTA_FRAMES);
  validateCapacity(
    ID,
    'thresholds.length',
    thresholds.length,
    1,
    PERCEPTION_HOTA_THRESHOLDS.length
  );
  const validatedThresholds = Array.from({length: thresholds.length}, (_, index) => {
    const threshold = thresholds[index];
    validateRequirement(
      ID,
      Number.isFinite(threshold) && threshold > 0 && threshold <= 1,
      `thresholds[${index}] must be in (0, 1]`
    );
    return threshold;
  });

  const referenceTracks = new Map<number, TrackPopulation>();
  const predictionTracks = new Map<number, TrackPopulation>();
  let referenceDetectionCount = 0;
  let predictionDetectionCount = 0;
  let assignmentWork = 0;
  for (let frameIndex = 0; frameIndex < frames.length; frameIndex++) {
    const {referenceIds, predictionIds, similarities} = frames[frameIndex];
    const path = `frames[${frameIndex}]`;
    const referenceCount = referenceIds.length;
    const predictionCount = predictionIds.length;
    validateCapacity(
      ID,
      `${path}.referenceIds.length`,
      referenceCount,
      0,
      MAXIMUM_HOTA_FRAME_DETECTIONS
    );
    validateCapacity(
      ID,
      `${path}.predictionIds.length`,
      predictionCount,
      0,
      MAXIMUM_HOTA_FRAME_DETECTIONS
    );
    validateRequirement(
      ID,
      similarities.length === referenceCount * predictionCount,
      `${path}.similarities must have ${referenceCount * predictionCount} rows`
    );
    assignmentWork += referenceCount * predictionCount * Math.min(referenceCount, predictionCount);
    validateMaximumCount(
      ID,
      'frames assignment work estimate',
      assignmentWork,
      MAXIMUM_HOTA_ASSIGNMENT_WORK
    );
    countDetections(referenceIds, referenceTracks, `${path}.referenceIds`);
    countDetections(predictionIds, predictionTracks, `${path}.predictionIds`);
    referenceDetectionCount += referenceCount;
    predictionDetectionCount += predictionCount;
  }

  const referencePopulation = [...referenceTracks.values()].map(track => track.count);
  const predictionPopulation = [...predictionTracks.values()].map(track => track.count);
  const predictionTrackCount = predictionPopulation.length;
  const potential = new Map<number, number>();
  type EncodedFrame = {
    referenceIndices: number[];
    predictionIndices: number[];
    similarities: ArrayLike<number>;
    weightScale: number;
  };
  const encoded = frames.map(
    ({referenceIds, predictionIds, similarities}, frameIndex): EncodedFrame => {
      const referenceIndices = Array.from(
        referenceIds,
        trackId => referenceTracks.get(trackId)!.index
      );
      const predictionIndices = Array.from(
        predictionIds,
        trackId => predictionTracks.get(trackId)!.index
      );
      const referenceSimilaritySum = new Float64Array(referenceIndices.length);
      const predictionSimilaritySum = new Float64Array(predictionIndices.length);
      const columnCount = predictionIndices.length;
      let weightScale = 1;
      for (let row = 0; row < referenceIndices.length; row++) {
        for (let column = 0; column < columnCount; column++) {
          const pair = row * columnCount + column;
          const similarity = similarities[pair];
          validateRequirement(
            ID,
            Number.isFinite(similarity) && similarity >= 0 && similarity <= 1,
            `frames[${frameIndex}].similarities[${pair}] must be in [0, 1]`
          );
          // A common power-of-two scale leaves the assignment objective unchanged
          // and gives the smallest positive similarities room before multiplication.
          if (similarity > 0 && similarity < 2 ** -500) weightScale = 2 ** 512;
          referenceSimilaritySum[row] += similarity;
          predictionSimilaritySum[column] += similarity;
        }
      }
      for (let row = 0; row < referenceIndices.length; row++) {
        for (let column = 0; column < columnCount; column++) {
          const similarity = similarities[row * columnCount + column];
          const denominator =
            referenceSimilaritySum[row] + predictionSimilaritySum[column] - similarity;
          if (similarity > 0 && denominator > 0) {
            const key = referenceIndices[row] * predictionTrackCount + predictionIndices[column];
            potential.set(key, (potential.get(key) ?? 0) + similarity / denominator);
          }
        }
      }
      return {referenceIndices, predictionIndices, similarities, weightScale};
    }
  );

  const matches: {key: number; similarity: number}[] = [];
  for (const {referenceIndices, predictionIndices, similarities, weightScale} of encoded) {
    const rowCount = referenceIndices.length;
    const columnCount = predictionIndices.length;
    const weights = new Float64Array(rowCount * columnCount);
    for (let row = 0; row < rowCount; row++) {
      const referenceIndex = referenceIndices[row];
      for (let column = 0; column < columnCount; column++) {
        const predictionIndex = predictionIndices[column];
        const key = referenceIndex * predictionTrackCount + predictionIndex;
        const overlap = potential.get(key) ?? 0;
        const alignment =
          overlap /
          (referencePopulation[referenceIndex] + predictionPopulation[predictionIndex] - overlap);
        const pair = row * columnCount + column;
        weights[pair] = alignment * (similarities[pair] * weightScale);
      }
    }
    for (const [row, column] of maximizeFrameWeight(rowCount, columnCount, weights)) {
      const similarity = similarities[row * columnCount + column];
      if (similarity > 0) {
        matches.push({
          key: referenceIndices[row] * predictionTrackCount + predictionIndices[column],
          similarity
        });
      }
    }
  }

  const perThreshold = validatedThresholds.map(threshold => {
    const pairedDetections = new Map<number, number>();
    let truePositiveCount = 0;
    let similaritySum = 0;
    for (const {key, similarity} of matches) {
      if (similarity < threshold - Math.min(Number.EPSILON, threshold * 0.5)) continue;
      pairedDetections.set(key, (pairedDetections.get(key) ?? 0) + 1);
      truePositiveCount++;
      similaritySum += similarity;
    }
    let associationSum = 0;
    for (const [key, count] of pairedDetections) {
      const referenceIndex = Math.floor(key / predictionTrackCount);
      const predictionIndex = key % predictionTrackCount;
      const union =
        referencePopulation[referenceIndex] + predictionPopulation[predictionIndex] - count;
      associationSum += (count * count) / union;
    }
    const falseNegativeCount = referenceDetectionCount - truePositiveCount;
    const falsePositiveCount = predictionDetectionCount - truePositiveCount;
    const detectionAccuracy =
      truePositiveCount / Math.max(1, truePositiveCount + falsePositiveCount + falseNegativeCount);
    const associationAccuracy = associationSum / Math.max(1, truePositiveCount);
    return {
      threshold,
      truePositiveCount,
      falsePositiveCount,
      falseNegativeCount,
      detectionAccuracy,
      associationAccuracy,
      localizationAccuracy: truePositiveCount > 0 ? similaritySum / truePositiveCount : 1,
      hota: Math.sqrt(detectionAccuracy * associationAccuracy)
    };
  });

  return {
    hota: perThreshold.reduce((sum, result) => sum + result.hota, 0) / perThreshold.length,
    perThreshold
  };
}
