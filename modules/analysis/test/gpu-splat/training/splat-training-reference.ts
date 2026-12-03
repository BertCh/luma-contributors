// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type TrainingReferenceSplat = {
  color: readonly [number, number, number];
  opacity: number;
  mean: readonly [number, number];
  covariance: readonly [number, number, number];
  depth: number;
};

export type TrainingReferenceImage = {
  width: number;
  height: number;
  targetColors: ArrayLike<number>;
};

export function decodeReferenceSplats(
  weights: ArrayLike<number>,
  depths: ArrayLike<number>
): TrainingReferenceSplat[] {
  return Array.from({length: depths.length}, (_, row) => {
    const first = row * 9;
    const diagonalX = Math.exp(weights[first + 6]);
    const skew = weights[first + 7];
    const diagonalY = Math.exp(weights[first + 8]);
    return {
      color: [weights[first], weights[first + 1], weights[first + 2]],
      opacity: 1 / (1 + Math.exp(-weights[first + 3])),
      mean: [weights[first + 4], weights[first + 5]],
      covariance: [diagonalX ** 2, diagonalX * skew, diagonalY ** 2 + skew ** 2],
      depth: depths[row]
    };
  });
}

/**
 * Independent dense float64 evaluator. It uses the closed-form inverse covariance rather than
 * a triangular solve and folds layers back to front. It never constructs tile bins or a tape.
 */
export function renderTrainingReference(
  image: TrainingReferenceImage,
  splats: readonly TrainingReferenceSplat[]
) {
  const backToFront = splats
    .map((splat, index) => ({splat, index}))
    .sort((left, right) => right.splat.depth - left.splat.depth || right.index - left.index);
  const colors = new Float64Array(3 * image.width * image.height);
  let loss = 0;
  for (let pixel = 0; pixel < image.width * image.height; pixel++) {
    const word = pixel * 3;
    const centreX = (pixel % image.width) + 0.5;
    const centreY = Math.floor(pixel / image.width) + 0.5;
    for (const {splat} of backToFront) {
      const horizontal = centreX - splat.mean[0];
      const vertical = centreY - splat.mean[1];
      const [varianceX, covarianceXY, varianceY] = splat.covariance;
      const determinant = varianceX * varianceY - covarianceXY ** 2;
      const squaredDistance =
        (varianceY * horizontal ** 2 -
          2 * covarianceXY * horizontal * vertical +
          varianceX * vertical ** 2) /
        determinant;
      if (squaredDistance > 16) continue;
      const alpha = splat.opacity * Math.exp(-squaredDistance / 2);
      for (let channel = 0; channel < 3; channel++) {
        colors[word + channel] =
          colors[word + channel] + alpha * (splat.color[channel] - colors[word + channel]);
      }
    }
    for (let channel = 0; channel < 3; channel++) {
      loss += Math.abs(colors[word + channel] - image.targetColors[word + channel]);
    }
  }
  return {colors, loss: loss / colors.length};
}

function centralDifference(
  words: ArrayLike<number>,
  evaluate: (values: Float64Array) => number,
  delta = 1e-5
): Float64Array {
  const changed = Float64Array.from(words);
  return Float64Array.from(words, (original, index) => {
    changed[index] = original + delta;
    const upper = evaluate(changed);
    changed[index] = original - delta;
    const lower = evaluate(changed);
    changed[index] = original;
    return (upper - lower) / (2 * delta);
  });
}

export function differenceOptimizerWeights(
  image: TrainingReferenceImage,
  weights: ArrayLike<number>,
  depths: ArrayLike<number>
): Float64Array {
  return centralDifference(
    weights,
    changed => renderTrainingReference(image, decodeReferenceSplats(changed, depths)).loss
  );
}

export function differencePhysicalSplats(
  image: TrainingReferenceImage,
  splats: readonly TrainingReferenceSplat[]
): Float64Array {
  const words = splats.flatMap(({color, opacity, mean, covariance}) => [
    ...color,
    opacity,
    ...mean,
    ...covariance
  ]);
  return centralDifference(words, changed => {
    const perturbed = splats.map(({depth}, row): TrainingReferenceSplat => {
      const start = row * 9;
      return {
        color: [changed[start], changed[start + 1], changed[start + 2]],
        opacity: changed[start + 3],
        mean: [changed[start + 4], changed[start + 5]],
        covariance: [changed[start + 6], changed[start + 7], changed[start + 8]],
        depth
      };
    });
    return renderTrainingReference(image, perturbed).loss;
  });
}

export function getOrderedPixelScene() {
  const image = {width: 1, height: 1, targetColors: [0.2, 0, 0.4]};
  const splats = [
    {color: [0, 0, 1], opacity: 0.25, mean: [0.5, 0.5], covariance: [1, 0, 1], depth: 2},
    {color: [1, 0, 0], opacity: 0.5, mean: [0.5, 0.5], covariance: [1, 0, 1], depth: -1}
  ] as const satisfies readonly TrainingReferenceSplat[];
  return {image, splats};
}
