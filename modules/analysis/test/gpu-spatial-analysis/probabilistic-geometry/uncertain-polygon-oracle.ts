// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import {containsPoint, type Multipolygon, rectangle} from './probabilistic-geometry-oracle';

export type Point = readonly [number, number];

export type VertexErrors =
  | {kind: 'independent'; standardDeviation: readonly Point[]}
  | {kind: 'covariance-factor'; covarianceFactor: readonly (readonly Point[])[]};

export const RECTANGLE = rectangle(-16, -4, 0, 4);
export const INDEPENDENT_ERRORS = {
  kind: 'independent',
  standardDeviation: [
    [0, 0],
    [1, 0],
    [1, 0],
    [0, 0]
  ]
} satisfies VertexErrors;
export const COVARIANCE_ERRORS = {
  kind: 'covariance-factor',
  covarianceFactor: [
    [
      [0, 0],
      [0, 0]
    ],
    [
      [1, 0],
      [0.25, 0]
    ],
    [
      [-1, 0],
      [0.25, 0]
    ],
    [
      [0, 0],
      [0, 0]
    ]
  ]
} satisfies VertexErrors;

/** Float64 sampling over nested geometry, sharing only the production Philox variates. */
export function sampleUncertainPolygon(options: {
  point: Point;
  polygon: Multipolygon;
  uncertainty: VertexErrors;
  sampleCount: number;
  seed: number;
  scenario: number;
  pair?: number;
  vertexOffset?: number;
  pointDeviation?: number;
}): number {
  const {point, polygon, uncertainty, sampleCount, seed, scenario} = options;
  const {pair = 0, vertexOffset = 0, pointDeviation = 0} = options;
  let hits = 0;
  for (let step = 0; step < sampleCount; step++) {
    const normal = (cell: number, draw: number) =>
      getCounterRandomSample({seed, scenario, cell, step, draw}).normal;
    const query: Point =
      pointDeviation === 0
        ? point
        : [
            point[0] + pointDeviation * normal(pair, 0),
            point[1] + pointDeviation * normal(pair, 1)
          ];
    const factors =
      uncertainty.kind === 'covariance-factor'
        ? Array.from({length: uncertainty.covarianceFactor[0]?.length ?? 0}, (_, factor) =>
            normal(0, factor + 4)
          )
        : [];
    let localVertex = 0;
    const realized = polygon.map(rings =>
      rings.map(ring =>
        ring.map(([meanX, meanY]): Point => {
          const vertex = localVertex++;
          if (uncertainty.kind === 'independent') {
            const [sigmaX, sigmaY] = uncertainty.standardDeviation[vertex];
            return [
              meanX + sigmaX * normal(vertexOffset + vertex, 2),
              meanY + sigmaY * normal(vertexOffset + vertex, 3)
            ];
          }
          let offsetX = 0;
          let offsetY = 0;
          const loadings = uncertainty.covarianceFactor[vertex];
          for (const [factor, [loadingX, loadingY]] of loadings.entries()) {
            offsetX += loadingX * factors[factor];
            offsetY += loadingY * factors[factor];
          }
          return [meanX + offsetX, meanY + offsetY];
        })
      )
    );
    hits += Number(containsPoint(query, realized));
  }
  return hits / sampleCount;
}
