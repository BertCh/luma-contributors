// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ReferenceFeatureGrid = {
  width: number;
  height: number;
  patchSize: number;
  patchEmbeddings: Float32Array;
  patchValidity?: Uint32Array;
};

type Pixel = readonly [number, number];
type MatchStatus = 'found' | 'ambiguous' | 'lineOutsideImage' | 'noFeature';
type ReferenceMatch = {
  status: MatchStatus;
  result: readonly [number, number, number, number];
};

export type ReferenceEpipolarProblem = {
  viewA: ReferenceFeatureGrid;
  viewB: ReferenceFeatureGrid;
  embeddingWidth: number;
  maximumSteps: number;
  minimumRunnerUpSeparation?: number;
  queryPixels: readonly Pixel[];
  parameters: Float32Array;
  epipolarLines?: Float32Array;
};

const MISSING = [NaN, NaN, NaN, NaN] as const;

/** Float64 oracle using four explicit border intersections and a sorted list of candidates. */
export function computeEpipolarSearchReference({
  viewA,
  viewB,
  embeddingWidth,
  maximumSteps,
  minimumRunnerUpSeparation = viewB.patchSize,
  queryPixels,
  parameters,
  epipolarLines
}: ReferenceEpipolarProblem): ReferenceMatch[] {
  const threshold = parameters[epipolarLines ? 0 : 9];
  return queryPixels.map<ReferenceMatch>((query, queryIndex) => {
    const pixel: Pixel = [Math.fround(query[0]), Math.fround(query[1])];
    const [column, row] = pixel;
    const insideA = epipolarLines
      ? column >= -0.5 && column < viewA.width - 0.5 && row >= -0.5 && row < viewA.height - 0.5
      : isInImage(pixel, viewA);
    if (
      !insideA ||
      !(threshold >= 0 && threshold <= 1) ||
      (!epipolarLines &&
        parameters.slice(0, 9).some(value => !Number.isFinite(value) || Math.abs(value) > 1))
    ) {
      return {status: 'noFeature', result: MISSING};
    }
    const [columnCoefficient, rowCoefficient, constant] = epipolarLines
      ? epipolarLines.subarray(3 * queryIndex, 3 * queryIndex + 3)
      : [
          parameters[0] * column + parameters[1] * row + parameters[2],
          parameters[3] * column + parameters[4] * row + parameters[5],
          parameters[6] * column + parameters[7] * row + parameters[8]
        ];
    if (
      ![columnCoefficient, rowCoefficient, constant].every(Number.isFinite) ||
      Math.max(Math.abs(columnCoefficient), Math.abs(rowCoefficient)) < 2 ** -126
    ) {
      return {status: 'noFeature', result: MISSING};
    }

    const endpoints: Pixel[] = [];
    if (rowCoefficient !== 0) {
      for (const edgeColumn of [0, viewB.width - 1]) {
        const candidate: Pixel = [
          edgeColumn,
          -(columnCoefficient * edgeColumn + constant) / rowCoefficient
        ];
        if (isInImage(candidate, viewB)) endpoints.push(candidate);
      }
    }
    if (columnCoefficient !== 0) {
      for (const edgeRow of [0, viewB.height - 1]) {
        const candidate: Pixel = [
          -(rowCoefficient * edgeRow + constant) / columnCoefficient,
          edgeRow
        ];
        if (isInImage(candidate, viewB)) endpoints.push(candidate);
      }
    }
    if (endpoints.length === 0) {
      // Find the nearest corner(s) independently of the shader's dominant-axis interval.
      const maximumColumn = viewB.width - 1;
      const maximumRow = viewB.height - 1;
      const corners: Pixel[] = [
        [0, 0],
        [maximumColumn, 0],
        [0, maximumRow],
        [maximumColumn, maximumRow]
      ];
      const residuals = corners.map(([cornerColumn, cornerRow]) =>
        Math.abs(columnCoefficient * cornerColumn + rowCoefficient * cornerRow + constant)
      );
      const closestResidual = Math.min(...residuals);
      const termMagnitude = (matrixRow: number) =>
        Math.abs(parameters[3 * matrixRow]) * column +
        Math.abs(parameters[3 * matrixRow + 1]) * row +
        Math.abs(parameters[3 * matrixRow + 2]);
      const evaluationMagnitude = epipolarLines
        ? Math.abs(columnCoefficient) * maximumColumn +
          Math.abs(rowCoefficient) * maximumRow +
          Math.abs(constant)
        : termMagnitude(0) * maximumColumn + termMagnitude(1) * maximumRow + termMagnitude(2);
      const allowance = Math.min(
        2 ** -21 * evaluationMagnitude,
        Math.max(Math.abs(columnCoefficient), Math.abs(rowCoefficient)) / 16
      );
      if (closestResidual > allowance) return {status: 'lineOutsideImage', result: MISSING};
      endpoints.push(...corners.filter((_, index) => residuals[index] === closestResidual));
    }
    const majorAxis = Math.abs(columnCoefficient) > Math.abs(rowCoefficient) ? 1 : 0;
    endpoints.sort((first, second) => first[majorAxis] - second[majorAxis]);
    const first = endpoints[0];
    const last = endpoints[endpoints.length - 1];
    const queryDescriptor = sampleDescriptor(viewA, embeddingWidth, pixel);
    if (!queryDescriptor) return {status: 'noFeature', result: MISSING};

    const steps = first[0] === last[0] && first[1] === last[1] ? 1 : maximumSteps;
    const candidates: {pixel: Pixel; cosine: number; distance: number; step: number}[] = [];
    const seen = new Set<string>();
    for (let step = 0; step < steps; step++) {
      const fraction = step / (maximumSteps - 1);
      const candidate: Pixel = [
        Math.fround(first[0] + fraction * (last[0] - first[0])),
        Math.fround(first[1] + fraction * (last[1] - first[1]))
      ];
      const key = `${candidate[0]},${candidate[1]}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const descriptor = sampleDescriptor(viewB, embeddingWidth, candidate);
      if (!descriptor) continue;
      const dotProduct = queryDescriptor.reduce(
        (sum, value, channel) => sum + value * descriptor[channel],
        0
      );
      const distance = Math.hypot(
        ...queryDescriptor.map((value, channel) => value - descriptor[channel])
      );
      candidates.push({
        pixel: candidate,
        cosine: Math.min(1, Math.max(-1, dotProduct)),
        distance,
        step
      });
    }
    candidates.sort(
      (first, second) => first.distance - second.distance || first.step - second.step
    );
    const [best, ...otherCandidates] = candidates;
    if (!best) return {status: 'noFeature', result: MISSING};
    const runnerUp = otherCandidates.find(
      ({pixel: candidate}) =>
        Math.hypot(candidate[0] - best.pixel[0], candidate[1] - best.pixel[1]) >=
        minimumRunnerUpSeparation
    );
    let ratio = NaN;
    if (runnerUp) {
      ratio = best.distance === runnerUp.distance ? 1 : (best.distance / runnerUp.distance) ** 2;
    }
    return {
      status: ratio >= threshold ? 'ambiguous' : 'found',
      result: [...best.pixel, best.cosine, ratio]
    };
  });
}

export function makePerQueryLineProblem(): ReferenceEpipolarProblem {
  return {
    ...makePlantedEpipolarProblem(),
    queryPixels: [
      [1.5, 1.5],
      [0.5, 4.5],
      [0.5, 0.5],
      [0.5, 0.5],
      [-0.25, 0.5]
    ],
    parameters: Float32Array.of(0.8),
    epipolarLines: Float32Array.of(0, 1, -2, NaN, NaN, NaN, 1, 0, -12, 0, 0, 1, 1, 0, -2)
  };
}

function isInImage([column, row]: Pixel, image: ReferenceFeatureGrid): boolean {
  return column >= 0 && column <= image.width - 1 && row >= 0 && row <= image.height - 1;
}

function sampleDescriptor(
  grid: ReferenceFeatureGrid,
  embeddingWidth: number,
  [column, row]: Pixel
): number[] | undefined {
  const patchColumns = grid.width / grid.patchSize;
  const patchRows = grid.height / grid.patchSize;
  const descriptor = Array<number>(embeddingWidth).fill(0);
  for (const [patchRow, rowWeight] of getAxisWeights(row, grid.patchSize, patchRows)) {
    for (const [patchColumn, columnWeight] of getAxisWeights(
      column,
      grid.patchSize,
      patchColumns
    )) {
      const patchIndex = patchRow * patchColumns + patchColumn;
      if (grid.patchValidity?.[patchIndex] === 0) return undefined;
      for (let channel = 0; channel < embeddingWidth; channel++) {
        const value = grid.patchEmbeddings[patchIndex * embeddingWidth + channel];
        if (!Number.isFinite(value) || Math.abs(value) > 2 ** 48) return undefined;
        descriptor[channel] += rowWeight * columnWeight * value;
      }
    }
  }
  const norm = Math.hypot(...descriptor);
  return norm < 2 ** -50 ? undefined : descriptor.map(value => value / norm);
}

function getAxisWeights(
  coordinate: number,
  patchSize: number,
  patchCount: number
): [number, number][] {
  const firstCentre = (patchSize - 1) / 2;
  const lastCentre = firstCentre + (patchCount - 1) * patchSize;
  if (coordinate <= firstCentre) return [[0, 1]];
  if (coordinate >= lastCentre) return [[patchCount - 1, 1]];
  const lowerPatch = Math.floor((coordinate - firstCentre) / patchSize);
  const lowerCentre = firstCentre + lowerPatch * patchSize;
  const upperWeight = (coordinate - lowerCentre) / patchSize;
  return upperWeight === 0
    ? [[lowerPatch, 1]]
    : [
        [lowerPatch, 1 - upperWeight],
        [lowerPatch + 1, upperWeight]
      ];
}

export const IDENTITY_PINHOLE_RECORD = [1, 1, 0, 0] as const;
export const HORIZONTAL_VIEW_A_TO_B = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0] as const;
export const HORIZONTAL_FUNDAMENTAL_MATRIX = [0, 0, 0, 0, 0, -1, 0, 1, 0] as const;
export const DIAGONAL_FUNDAMENTAL_MATRIX = [0, 0, 1, 0, 0, -1, -1, 1, 0] as const;
export const RECTIFIED_SOURCE_INTRINSICS = [1, 1, 0, 41] as const;

export function makePlantedEpipolarProblem(
  parameters: ReferenceEpipolarProblem['parameters'] = Float32Array.of(
    ...HORIZONTAL_FUNDAMENTAL_MATRIX,
    0.8
  )
): ReferenceEpipolarProblem {
  return {
    viewA: {
      width: 6,
      height: 6,
      patchSize: 2,
      // (1.5, 1.5) averages four patches to [1, 0.5].
      patchEmbeddings: Float32Array.of(1, 0, 0, 1, 1, 0, 2, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0),
      patchValidity: Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1, 1)
    },
    viewB: {
      width: 9,
      height: 3,
      patchSize: 3,
      // At column 2, weights 2/3 and 1/3 produce [2, 1] on B's single patch row.
      patchEmbeddings: Float32Array.of(3, 0, 0, 3, -1, 0),
      patchValidity: Uint32Array.of(1, 1, 1)
    },
    embeddingWidth: 2,
    maximumSteps: 5,
    minimumRunnerUpSeparation: 0,
    queryPixels: [
      [1.5, 1.5],
      [0.5, 4.5],
      [4.5, 0.5],
      [NaN, 1.5],
      [2.5, 0.5]
    ],
    parameters
  };
}

export function makeRectifiedBorderProblem(
  parameters: ReferenceEpipolarProblem['parameters']
): ReferenceEpipolarProblem {
  const principalRow = RECTIFIED_SOURCE_INTRINSICS[3];
  const source = new Float32Array(2 * (principalRow + 1));
  source.set([1, 0, 1, 0], 2 * (principalRow - 1));
  return {
    viewA: {width: 1, height: principalRow + 1, patchSize: 1, patchEmbeddings: source},
    viewB: {
      width: 2,
      height: 2,
      patchSize: 1,
      patchEmbeddings: Float32Array.of(0, 1, 1, 0, 0, 1, 0, 1)
    },
    embeddingWidth: 2,
    maximumSteps: 2,
    queryPixels: [
      [0, principalRow],
      [0, principalRow - 1]
    ],
    parameters
  };
}

export function makeNearMatchProblem(): ReferenceEpipolarProblem {
  return {
    viewA: {width: 1, height: 1, patchSize: 1, patchEmbeddings: Float32Array.of(1, 0)},
    viewB: {
      width: 2,
      height: 1,
      patchSize: 1,
      patchEmbeddings: Float32Array.of(1, 2 ** -13, 1, 0)
    },
    embeddingWidth: 2,
    maximumSteps: 2,
    queryPixels: [[0, 0]],
    parameters: Float32Array.of(...HORIZONTAL_FUNDAMENTAL_MATRIX, 0.8)
  };
}

export function makeShortSegmentProblem(): ReferenceEpipolarProblem {
  const pixelSpacing = 2 ** -24;
  return {
    ...makeNearMatchProblem(),
    viewB: {
      width: 2,
      height: 2,
      patchSize: 1,
      patchEmbeddings: Float32Array.of(1, 1, 1, pixelSpacing, 1, 1, 1, pixelSpacing)
    },
    maximumSteps: 128,
    minimumRunnerUpSeparation: 0,
    // The endpoints are (1 - 4 ULPs, 1) and (1, 1 - 4 ULPs).
    parameters: Float32Array.of(0, 0, 0.5, 0, 0, 0.5, 0, 0, -1 + 2 * pixelSpacing, 0.8)
  };
}

export function makeNoisyMatchProblem(): ReferenceEpipolarProblem {
  return {
    viewA: {width: 1, height: 1, patchSize: 1, patchEmbeddings: Float32Array.of(1, 0, 0.6)},
    viewB: {
      width: 8,
      height: 2,
      patchSize: 2,
      patchEmbeddings: Float32Array.of(0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0)
    },
    embeddingWidth: 3,
    maximumSteps: 29,
    queryPixels: [[0, 0]],
    parameters: Float32Array.of(...HORIZONTAL_FUNDAMENTAL_MATRIX, 0.8)
  };
}
