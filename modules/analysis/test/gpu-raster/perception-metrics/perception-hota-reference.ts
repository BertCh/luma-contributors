// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Frame = {
  referenceIds: readonly number[];
  predictionIds: readonly number[];
  similarities: readonly number[];
};

type Pair = {referenceId: number; predictionId: number; similarity: number; weight: number};

function bestExhaustiveMatch(
  rows: readonly Pair[][],
  row = 0,
  used = new Set<number>()
): {pairs: Pair[]; weight: number} {
  if (row === rows.length) return {pairs: [], weight: 0};
  let best = bestExhaustiveMatch(rows, row + 1, used);
  for (const pair of rows[row]) {
    if (used.has(pair.predictionId)) continue;
    const remainder = bestExhaustiveMatch(rows, row + 1, new Set([...used, pair.predictionId]));
    const weight = remainder.weight + pair.weight;
    if (weight > best.weight) best = {pairs: [pair, ...remainder.pairs], weight};
  }
  return best;
}

/** Exponential tiny-fixture oracle, using direct track intersections and enumeration of matchings. */
export function referenceHOTA(frames: readonly Frame[], thresholds: readonly number[]) {
  const referenceDetections = frames.flatMap(frame => frame.referenceIds);
  const predictionDetections = frames.flatMap(frame => frame.predictionIds);
  const countReference = (id: number) => referenceDetections.filter(value => value === id).length;
  const countPrediction = (id: number) => predictionDetections.filter(value => value === id).length;
  const potential = (referenceId: number, predictionId: number) =>
    frames.reduce((sum, frame) => {
      const row = frame.referenceIds.indexOf(referenceId);
      const column = frame.predictionIds.indexOf(predictionId);
      if (row < 0 || column < 0) return sum;
      const similarity = frame.similarities[row * frame.predictionIds.length + column];
      const union = frame.similarities.reduce(
        (total, value, index) =>
          total +
          (Math.floor(index / frame.predictionIds.length) === row ||
          index % frame.predictionIds.length === column
            ? value
            : 0),
        0
      );
      return sum + (union > Number.EPSILON ? similarity / union : 0);
    }, 0);

  const matches = frames.flatMap(
    frame =>
      bestExhaustiveMatch(
        frame.referenceIds.map((referenceId, row) =>
          frame.predictionIds.map((predictionId, column) => {
            const similarity = frame.similarities[row * frame.predictionIds.length + column];
            const intersection = potential(referenceId, predictionId);
            const union =
              countReference(referenceId) + countPrediction(predictionId) - intersection;
            return {
              referenceId,
              predictionId,
              similarity,
              weight: (intersection * similarity) / union
            };
          })
        )
      ).pairs
  );

  const perThreshold = thresholds.map(threshold => {
    // TrackEval admits one float64 epsilon below alpha. Custom very small positive
    // alphas still require positive similarity.
    const boundary = threshold - Math.min(Number.EPSILON, threshold * 0.5);
    const accepted = matches.filter(pair => pair.similarity > 0 && pair.similarity >= boundary);
    const count = accepted.length;
    const falseNegativeCount = referenceDetections.length - count;
    const falsePositiveCount = predictionDetections.length - count;
    const detectionAccuracy = count / Math.max(1, count + falsePositiveCount + falseNegativeCount);
    const associationAccuracy =
      accepted.reduce((sum, pair) => {
        const overlap = accepted.filter(
          other =>
            other.referenceId === pair.referenceId && other.predictionId === pair.predictionId
        ).length;
        return (
          sum +
          overlap /
            (countReference(pair.referenceId) + countPrediction(pair.predictionId) - overlap)
        );
      }, 0) / Math.max(1, count);
    const localizationAccuracy = count
      ? accepted.reduce((sum, pair) => sum + pair.similarity, 0) / count
      : 1;
    return {
      truePositiveCount: count,
      falseNegativeCount,
      falsePositiveCount,
      detectionAccuracy,
      associationAccuracy,
      localizationAccuracy,
      hota: Math.sqrt(detectionAccuracy * associationAccuracy),
      threshold
    };
  });
  return {
    perThreshold,
    hota: perThreshold.reduce((sum, result) => sum + result.hota, 0) / thresholds.length
  };
}
