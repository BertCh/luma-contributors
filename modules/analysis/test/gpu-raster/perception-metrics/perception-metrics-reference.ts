// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type DepthAlignment = 'none' | 'median' | 'least-squares';

function median(values: number[]) {
  const sorted = [...values].sort((first, second) => first - second);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export function referenceDepth(
  predicted: readonly number[],
  expected: readonly number[],
  alignment: DepthAlignment = 'none',
  predictionValidity?: readonly number[],
  referenceValidity?: readonly number[]
) {
  const pairs = predicted.flatMap((value, row) => {
    const reference = expected[row];
    return value > 0 &&
      reference > 0 &&
      Number.isFinite(value) &&
      Number.isFinite(reference) &&
      (predictionValidity?.[row] ?? 1) !== 0 &&
      (referenceValidity?.[row] ?? 1) !== 0
      ? [{prediction: value, reference}]
      : [];
  });
  if (!pairs.length) return {metrics: [NaN, NaN, NaN, NaN], validCount: 0};
  let scale = 1;
  if (alignment === 'median') {
    scale = median(pairs.map(pair => pair.reference / pair.prediction));
  } else if (alignment === 'least-squares') {
    scale =
      pairs.reduce((sum, pair) => sum + pair.reference * pair.prediction, 0) /
      pairs.reduce((sum, pair) => sum + pair.prediction ** 2, 0);
  }
  const residuals = pairs.map(pair => pair.prediction * scale - pair.reference);
  const absRel = residuals.reduce(
    (sum, value, row) => sum + Math.abs(value) / pairs[row].reference,
    0
  );
  const rmse = Math.hypot(...residuals) / Math.sqrt(pairs.length);
  const deltaCount = pairs.filter(pair => {
    const aligned = pair.prediction * scale;
    return 4 * Math.max(aligned, pair.reference) < 5 * Math.min(aligned, pair.reference);
  }).length;
  return {
    metrics: [absRel / pairs.length, rmse, deltaCount / pairs.length, scale],
    validCount: pairs.length
  };
}

export function referenceNormals(
  predicted: readonly number[],
  expected: readonly number[],
  predictionValidity?: readonly number[],
  referenceValidity?: readonly number[],
  options: {
    mask?: readonly number[];
    missingPrediction?: 'penalize' | 'exclude';
  } = {}
) {
  const angles: number[] = [];
  for (let offset = 0; offset < predicted.length; offset += 3) {
    const row = offset / 3;
    if ((options.mask?.[row] ?? 1) === 0 || (referenceValidity?.[row] ?? 1) === 0) continue;
    const right = expected.slice(offset, offset + 3);
    const rightLength = Math.hypot(...right);
    if (!(rightLength > 0 && Number.isFinite(rightLength))) continue;
    const left = predicted.slice(offset, offset + 3);
    const leftLength = Math.hypot(...left);
    if (
      (predictionValidity?.[row] ?? 1) === 0 ||
      !(leftLength > 0 && Number.isFinite(leftLength))
    ) {
      if (options.missingPrediction !== 'exclude') angles.push(180);
      continue;
    }
    const cosine =
      left.reduce((sum, component, axis) => sum + component * right[axis], 0) /
      (leftLength * rightLength);
    angles.push((Math.acos(Math.max(-1, Math.min(1, cosine))) * 180) / Math.PI);
  }
  return {
    validCount: angles.length,
    metrics: [
      angles.reduce((sum, angle) => sum + angle, 0) / angles.length,
      ...[11.25, 22.5, 30].map(
        threshold => angles.filter(angle => angle < threshold).length / angles.length
      )
    ]
  };
}

export function referenceMasks(
  prediction: readonly number[],
  reference: readonly number[],
  cellCount: number
) {
  return Array.from({length: reference.length / cellCount}, (_, instance) => {
    const foreground = (stack: readonly number[]) =>
      new Set(
        stack
          .slice(instance * cellCount, (instance + 1) * cellCount)
          .flatMap((value, cell) => (value ? [cell] : []))
      );
    const first = foreground(prediction);
    const second = foreground(reference);
    const union = new Set([...first, ...second]);
    return union.size ? [...first].filter(cell => second.has(cell)).length / union.size : 1;
  });
}

export function referencePoints(
  points: readonly number[],
  masks: readonly number[],
  width: number,
  height: number
) {
  const pixels = width * height;
  const remaining = new Set(Array.from({length: masks.length / pixels}, (_, index) => index));
  const ranked = Array.from({length: points.length / 3}, (_, row) =>
    points.slice(3 * row, 3 * row + 3)
  )
    .filter(point => Number.isFinite(point[2]))
    .sort((first, second) => second[2] - first[2]);
  let matched = 0;
  for (const [column, row] of ranked) {
    if (!(column >= 0 && column < width && row >= 0 && row < height)) continue;
    const pixel = Math.floor(column) + width * Math.floor(row);
    const hit = [...remaining].find(instance => masks[instance * pixels + pixel] !== 0);
    if (hit !== undefined) {
      matched++;
      remaining.delete(hit);
    }
  }
  const predictionCount = ranked.length;
  const referenceCount = masks.length / pixels;
  const empty = predictionCount + referenceCount === 0;
  return {
    metrics: empty
      ? [1, 1, 1]
      : [
          matched / Math.max(1, predictionCount),
          matched / Math.max(1, referenceCount),
          (2 * matched) / (predictionCount + referenceCount)
        ],
    pairCounts: [matched, predictionCount - matched, referenceCount - matched]
  };
}

/** Evaluate original packed pointing rows using only their producer's live prefix. */
export function referenceCompactPoints(
  points: readonly number[],
  confidence: readonly number[],
  liveCount: number,
  masks: readonly number[],
  width: number,
  height: number,
  coordinateConvention: 'pixel-centre' | 'pixel-edge'
) {
  const edgeOffset = coordinateConvention === 'pixel-centre' ? 0.5 : 0;
  const scoredPoints = confidence
    .slice(0, Math.min(liveCount, points.length / 4))
    .flatMap((score, row) => [
      points[row * 4] + edgeOffset,
      points[row * 4 + 1] + edgeOffset,
      Number.isFinite(score) ? score : -Number.MAX_VALUE
    ]);
  return referencePoints(scoredPoints, masks, width, height);
}

type Point = readonly [number, number];

export type ReferenceBox = {
  centerYaw: readonly [number, number, number, number];
  size: readonly [number, number, number];
  sceneId?: number;
};

function difference(first: Point, second: Point): Point {
  return [first[0] - second[0], first[1] - second[1]];
}

function cross(first: Point, second: Point): number {
  return first[0] * second[1] - second[0] * first[1];
}

function corners(box: ReferenceBox): Point[] {
  const [centerX, centerY, , yaw] = box.centerYaw;
  const [width, length] = box.size;
  const directionX = Math.cos(yaw);
  const directionY = Math.sin(yaw);
  return (
    [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1]
    ] as const
  ).map(([xSign, ySign]) => [
    centerX + (xSign * width * directionX - ySign * length * directionY) / 2,
    centerY + (xSign * width * directionY + ySign * length * directionX) / 2
  ]);
}

export function usableReferenceBox(box: ReferenceBox): boolean {
  return (
    box.sceneId !== 0xffffffff &&
    box.centerYaw.every(Number.isFinite) &&
    box.size.every(value => value > 0 && Number.isFinite(value))
  );
}

function crossTolerance(first: Point, second: Point): number {
  // Relative to the two products that can cancel in this determinant.
  return 32 * Number.EPSILON * (Math.abs(first[0] * second[1]) + Math.abs(first[1] * second[0]));
}

function interior(point: Point, polygon: readonly Point[]): boolean {
  return polygon.every((start, edge) => {
    const direction = difference(polygon[(edge + 1) % polygon.length], start);
    const offset = difference(point, start);
    return cross(direction, offset) >= -crossTolerance(direction, offset);
  });
}

/** Independent footprint oracle: enumerate vertices and segment crossings, then use shoelace. */
export function referenceBoxIoU(first: ReferenceBox, second: ReferenceBox): number {
  if (!usableReferenceBox(first) || !usableReferenceBox(second)) return NaN;
  if (first.sceneId !== second.sceneId) return 0;
  const left = corners(first);
  const right = corners(second);
  const vertices = [
    ...left.filter(point => interior(point, right)),
    ...right.filter(point => interior(point, left))
  ];
  for (let firstEdge = 0; firstEdge < 4; firstEdge++) {
    for (let secondEdge = 0; secondEdge < 4; secondEdge++) {
      const start = left[firstEdge];
      const travel = difference(left[(firstEdge + 1) % 4], start);
      const other = right[secondEdge];
      const otherTravel = difference(right[(secondEdge + 1) % 4], other);
      const separation = difference(other, start);
      const determinant = cross(travel, otherTravel);
      if (Math.abs(determinant) <= crossTolerance(travel, otherTravel)) continue;
      const fraction = cross(separation, otherTravel) / determinant;
      const otherFraction = cross(separation, travel) / determinant;
      if (fraction >= 0 && fraction <= 1 && otherFraction >= 0 && otherFraction <= 1) {
        vertices.push([start[0] + fraction * travel[0], start[1] + fraction * travel[1]]);
      }
    }
  }
  const centroid: Point = [
    vertices.reduce((sum, point) => sum + point[0], 0) / vertices.length,
    vertices.reduce((sum, point) => sum + point[1], 0) / vertices.length
  ];
  const bearing = (point: Point) => Math.atan2(point[1] - centroid[1], point[0] - centroid[0]);
  vertices.sort((leftPoint, rightPoint) => bearing(leftPoint) - bearing(rightPoint));
  let area = 0;
  if (vertices.length >= 3) {
    const origin = vertices[0];
    const translated = vertices.map(vertex => difference(vertex, origin));
    area =
      Math.abs(
        translated.reduce(
          (sum, vertex, index) => sum + cross(vertex, translated[(index + 1) % translated.length]),
          0
        )
      ) / 2;
  }
  const ceiling = Math.min(
    first.centerYaw[2] + first.size[2] / 2,
    second.centerYaw[2] + second.size[2] / 2
  );
  const floor = Math.max(
    first.centerYaw[2] - first.size[2] / 2,
    second.centerYaw[2] - second.size[2] / 2
  );
  const intersection = area * Math.max(0, ceiling - floor);
  const volume = (box: ReferenceBox) => box.size.reduce((product, length) => product * length, 1);
  return intersection / (volume(first) + volume(second) - intersection);
}

export function referenceAP3D(
  prediction: readonly ReferenceBox[],
  reference: readonly ReferenceBox[],
  scores: readonly number[],
  thresholds: readonly number[]
) {
  // The GPU contract excludes aspect ratios above 2^20. Keep referenceBoxIoU itself unclamped
  // so it can still demonstrate the analytical answer for out-of-range geometry.
  const eligibleBox = (box: ReferenceBox) =>
    usableReferenceBox(box) &&
    Math.max(box.size[0], box.size[1]) / Math.min(box.size[0], box.size[1]) <= 2 ** 20;
  const eligible = reference.map((box, row) => ({box, row})).filter(({box}) => eligibleBox(box));
  const ranked = prediction
    .map((box, row) => ({box, score: scores[row]}))
    .filter(({box, score}) => box.sceneId !== 0xffffffff && Number.isFinite(score))
    .sort((first, second) => second.score - first.score);
  return thresholds.map(threshold => {
    if (!(threshold >= 2 ** -126 && threshold <= 1) || !eligible.length) return NaN;
    const unmatched = new Set(eligible);
    const precisionRecall = ranked.map(({box}, rank) => {
      const best = [...unmatched]
        .map(candidate => ({
          candidate,
          overlap: eligibleBox(box) ? referenceBoxIoU(box, candidate.box) : NaN
        }))
        .filter(pair => pair.overlap >= threshold)
        .sort(
          (first, second) =>
            second.overlap - first.overlap || second.candidate.row - first.candidate.row
        )[0];
      if (best) unmatched.delete(best.candidate);
      const matches = eligible.length - unmatched.size;
      return {precision: matches / (rank + 1), matches};
    });
    let score = 0;
    for (let sample = 0; sample <= 100; sample++) {
      score += Math.max(
        0,
        ...precisionRecall
          .filter(row => row.matches * 100 >= sample * eligible.length)
          .map(row => row.precision)
      );
    }
    return score / 101;
  });
}

/** Reproducible unsigned LCG. Each fixture owns its seed and consumes inputs in order. */
export function createMetricFixtureRandom(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}
