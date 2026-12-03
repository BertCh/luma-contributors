// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number];
export type Network = readonly (readonly Point[])[];

type PackedNetwork = {
  positions: Float32Array;
  lineOffsets: Uint32Array;
};

type Segment = {
  row: number;
  feature: number;
  start: Point;
  end: Point;
  length: number;
  prefix: number;
  total: number;
};

type SegmentScore = {
  targetSegment: Segment;
  sourceSegment: Segment;
  lower: number;
  upper: number;
  sourceInterval: readonly [number, number];
  maximumDeviation: number;
  projectedLength: number;
  normalStart: number;
  normalChange: number;
  directionAgreement: number;
};

export const NO_MATCH = 0xffffffff;

export function packNetwork(lines: Network): PackedNetwork {
  const positions: number[] = [];
  const lineOffsets = [0];
  for (const line of lines) {
    for (const [horizontal, vertical] of line) positions.push(horizontal, vertical);
    lineOffsets.push(positions.length / 2);
  }
  return {positions: new Float32Array(positions), lineOffsets: new Uint32Array(lineOffsets)};
}

function unpackNetwork({positions, lineOffsets}: PackedNetwork): Network {
  return Array.from(lineOffsets.subarray(0, -1), (start, feature) =>
    Array.from({length: lineOffsets[feature + 1] - start}, (_, index) => {
      const component = 2 * (start + index);
      return [positions[component], positions[component + 1]] as const;
    })
  );
}

function subtract(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1]];
}

function dot(first: Point, second: Point): number {
  return first[0] * second[0] + first[1] * second[1];
}

function cross(first: Point, second: Point): number {
  return first[0] * second[1] - first[1] * second[0];
}

function getSegments(lines: Network): Segment[] {
  let vertexOffset = 0;
  return lines.flatMap((line, feature) => {
    const lengths = line.slice(1).map((end, index) => Math.hypot(...subtract(end, line[index])));
    const total = lengths.reduce((sum, value) => sum + value, 0);
    let prefix = 0;
    const rows = lengths.flatMap((length, index) => {
      if (length === 0) return [];
      const segment = {
        feature,
        row: vertexOffset + index,
        start: line[index],
        end: line[index + 1],
        length,
        prefix,
        total
      };
      prefix += length;
      return [segment];
    });
    vertexOffset += line.length;
    return rows;
  });
}

function boundsOverlap(target: Segment, source: Segment, bufferDistance: number): boolean {
  return [0, 1].every(
    axis =>
      Math.min(target.start[axis], target.end[axis]) -
        Math.max(source.start[axis], source.end[axis]) <=
        bufferDistance &&
      Math.min(source.start[axis], source.end[axis]) -
        Math.max(target.start[axis], target.end[axis]) <=
        bufferDistance
  );
}

function scorePair(
  target: Segment,
  source: Segment,
  bufferDistance: number,
  directionTangent: number,
  ignoreDirection: boolean
): SegmentScore | undefined {
  const targetDelta = subtract(target.end, target.start);
  const sourceDelta = subtract(source.end, source.start);
  const directionDot = dot(targetDelta, sourceDelta);
  const directionCross = cross(targetDelta, sourceDelta);
  const directionAgreement = Math.max(
    -1,
    Math.min(1, directionDot / (target.length * source.length))
  );
  const allowedDot = ignoreDirection ? Math.abs(directionDot) : directionDot;
  if (Math.abs(directionCross) >= allowedDot * directionTangent) return undefined;

  // Find all places where strip membership can change, then classify each open interval by its
  // midpoint. This float64 construction does not use the production slab-clipping routine.
  const unit: Point = [sourceDelta[0] / source.length, sourceDelta[1] / source.length];
  const localStart = subtract(target.start, source.start);
  const projectedStart = dot(localStart, unit);
  const projectedChange = dot(targetDelta, unit);
  const normalStart = cross(sourceDelta, localStart) / source.length;
  const normalChange = cross(sourceDelta, targetDelta) / source.length;
  const crossings = [
    (0 - projectedStart) / projectedChange,
    (source.length - projectedStart) / projectedChange,
    (-bufferDistance - normalStart) / normalChange,
    (bufferDistance - normalStart) / normalChange
  ].filter(crossing => crossing > 0 && crossing < 1);
  const cuts = [0, ...crossings.sort((first, second) => first - second), 1];
  const covered = cuts.slice(1).flatMap((upper, index) => {
    const lower = cuts[index];
    const midpoint = (lower + upper) / 2;
    const station = projectedStart + midpoint * projectedChange;
    const separation = Math.abs(normalStart + midpoint * normalChange);
    return upper > lower && station >= 0 && station <= source.length && separation <= bufferDistance
      ? [[lower, upper] as const]
      : [];
  });
  if (covered.length === 0) return undefined;
  const lower = covered[0][0];
  const upper = covered[covered.length - 1][1];
  const projected = [lower, upper].map(fraction =>
    Math.max(0, Math.min(source.length, projectedStart + fraction * projectedChange))
  );
  const stations = projected.map(station => (source.prefix + station) / source.total);
  return {
    targetSegment: target,
    sourceSegment: source,
    lower,
    upper,
    sourceInterval: [Math.min(...stations), Math.max(...stations)],
    maximumDeviation: Math.max(
      Math.abs(normalStart + lower * normalChange),
      Math.abs(normalStart + upper * normalChange)
    ),
    projectedLength: Math.abs(projected[1] - projected[0]),
    normalStart,
    normalChange,
    directionAgreement
  };
}

function groupByTargetSegment(pairs: readonly SegmentScore[]) {
  const bySegment = new Map<number, SegmentScore[]>();
  for (const score of pairs) {
    const group = bySegment.get(score.targetSegment.row) ?? [];
    group.push(score);
    bySegment.set(score.targetSegment.row, group);
  }
  return bySegment.values();
}

function unionLength(pairs: readonly SegmentScore[]): number {
  let length = 0;
  for (const group of groupByTargetSegment(pairs)) {
    const cuts = group
      .flatMap(score => [score.lower, score.upper])
      .sort((first, second) => first - second);
    for (let index = 1; index < cuts.length; index++) {
      const midpoint = (cuts[index - 1] + cuts[index]) / 2;
      if (group.some(score => score.lower <= midpoint && midpoint <= score.upper)) {
        length += (cuts[index] - cuts[index - 1]) * group[0].targetSegment.length;
      }
    }
  }
  return length;
}

/**
 * Partition at interval boundaries and distance zeros. Within each open cell the eligible
 * distances are affine, so the nearest-distance maximum is at a cell endpoint or where two
 * affine distances cross. Using each open cell's distances implements one-sided limits.
 */
function getMaximumNearestDeviation(pairs: readonly SegmentScore[]): number {
  let maximum = 0;
  const distance = (score: SegmentScore, fraction: number) =>
    Math.abs(score.normalStart + fraction * score.normalChange);
  for (const group of groupByTargetSegment(pairs)) {
    const cuts = group
      .flatMap(score => {
        const zero = -score.normalStart / score.normalChange;
        return zero > score.lower && zero < score.upper
          ? [score.lower, zero, score.upper]
          : [score.lower, score.upper];
      })
      .sort((first, second) => first - second);
    for (const [index, lower] of cuts.slice(0, -1).entries()) {
      const upper = cuts[index + 1];
      if (lower === upper) continue;
      const midpoint = (lower + upper) / 2;
      const eligible = group.filter(score => score.lower <= midpoint && midpoint <= score.upper);
      if (eligible.length === 0) continue;
      const stations = [lower, upper];
      for (const [firstIndex, first] of eligible.entries()) {
        for (const second of eligible.slice(firstIndex + 1)) {
          const lowerDifference = distance(first, lower) - distance(second, lower);
          const upperDifference = distance(first, upper) - distance(second, upper);
          if (lowerDifference * upperDifference < 0) {
            stations.push(
              lower + ((upper - lower) * lowerDifference) / (lowerDifference - upperDifference)
            );
          }
        }
      }
      for (const station of stations) {
        maximum = Math.max(maximum, Math.min(...eligible.map(score => distance(score, station))));
      }
    }
  }
  return maximum;
}

/** Exhaustive float64 oracle over the packed words uploaded to the test device. */
export function conflateOnCPU(
  source: PackedNetwork,
  target: PackedNetwork,
  parameterValues: Float32Array,
  candidateCapacity = Infinity
) {
  const [bufferDistance, directionTangent, ignoreDirection] = parameterValues;
  const sourceSegments = getSegments(unpackNetwork(source));
  const targetLines = unpackNetwork(target);
  const targetSegments = getSegments(targetLines);
  const pairs: SegmentScore[] = [];
  let requiredCandidateCount = 0;
  for (const targetSegment of targetSegments) {
    for (const sourceSegment of sourceSegments) {
      if (!boundsOverlap(targetSegment, sourceSegment, bufferDistance)) continue;
      requiredCandidateCount++;
      if (requiredCandidateCount > candidateCapacity) continue;
      const score = scorePair(
        targetSegment,
        sourceSegment,
        bufferDistance,
        directionTangent,
        ignoreDirection === 1
      );
      if (score) pairs.push(score);
    }
  }
  const features = targetLines.map((_, targetFeature) => {
    const bySource = new Map<number, SegmentScore[]>();
    for (const score of pairs) {
      if (score.targetSegment.feature !== targetFeature) continue;
      const group = bySource.get(score.sourceSegment.feature) ?? [];
      group.push(score);
      bySource.set(score.sourceSegment.feature, group);
    }
    let sourceRow = NO_MATCH;
    let matchedLength = 0;
    let winner: SegmentScore[] = [];
    for (const [sourceFeature, group] of bySource) {
      const length = unionLength(group);
      if (length > matchedLength || (length === matchedLength && sourceFeature < sourceRow)) {
        sourceRow = sourceFeature;
        matchedLength = length;
        winner = group;
      }
    }
    return winner.length > 0
      ? {
          sourceRow,
          matchedLength,
          coveredFraction: matchedLength / winner[0].targetSegment.total,
          matchedSourceInterval: [
            Math.min(...winner.map(score => score.sourceInterval[0])),
            Math.max(...winner.map(score => score.sourceInterval[1]))
          ],
          maximumDeviation: getMaximumNearestDeviation(winner),
          validity: 1
        }
      : {
          sourceRow,
          matchedLength,
          coveredFraction: 0,
          matchedSourceInterval: [NaN, NaN],
          maximumDeviation: NaN,
          validity: 0
        };
  });
  return {
    features,
    requiredCandidateCount,
    candidateOverflow: Number(requiredCandidateCount > candidateCapacity),
    pairs: pairs.map(score => ({
      targetSegmentRow: score.targetSegment.row,
      sourceSegmentRow: score.sourceSegment.row,
      overlapLength: score.projectedLength,
      directionAgreement: score.directionAgreement,
      maximumDeviation: score.maximumDeviation
    }))
  };
}
