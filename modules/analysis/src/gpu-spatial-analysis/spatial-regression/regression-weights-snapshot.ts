// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  snapshotWeightsFields,
  snapshotWeightsPort,
  type WeightsPortSnapshot
} from '../spatial-weights/weights-construction-snapshot';

const REGRESSION_WEIGHTS_FIELDS = [
  'offsets',
  'neighbors',
  'weights',
  'overflow',
  'candidateOverflow',
  'distances',
  'status',
  'information',
  'spatialContext',
  'rowCount',
  'chunks',
  'asymmetricSlots',
  'neighborCounts'
] as const;

const REGRESSION_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'requiredCount',
  'count',
  'invalidCount',
  'approximation',
  'uncertainCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'unresolvedCount'
] as const;

type RegressionStatusSnapshot<Status> = Status extends object
  ? Readonly<Pick<Status, Extract<keyof Status, (typeof REGRESSION_STATUS_FIELDS)[number]>>>
  : Status;

type RegressionChunkSnapshot<Chunk> = {
  readonly [Field in keyof Chunk]: Field extends 'weights'
    ? RegressionPortSnapshot<Chunk[Field]>
    : Chunk[Field];
};

type RegressionChunksSnapshot<Chunks> = Chunks extends readonly (infer Chunk)[]
  ? readonly RegressionChunkSnapshot<Chunk>[]
  : Chunks;

type RegressionPortSnapshot<Port> = {
  readonly [Field in keyof Port as Field extends (typeof REGRESSION_WEIGHTS_FIELDS)[number]
    ? Field
    : never]: Field extends 'status'
    ? RegressionStatusSnapshot<Port[Field]>
    : Field extends 'chunks'
      ? RegressionChunksSnapshot<Port[Field]>
      : Port[Field];
};

type RegressionWeightsChunk = {
  rowStart?: unknown;
  rowCount?: unknown;
  weights: object;
};

type HasValidRegressionChunks<Weights> = Weights extends object
  ? 'chunks' extends keyof Weights
    ? Weights extends {readonly chunks: readonly (infer Chunk extends RegressionWeightsChunk)[]}
      ? HasValidRegressionChunks<Chunk['weights']>
      : false
    : true
  : false;

/** Frozen regression weight ports and nested chunk maps. @internal */
export type RegressionWeightsSnapshot<Weights extends object> = RegressionPortSnapshot<
  WeightsPortSnapshot<Weights>
>;

/** Capture maps while retaining every positive certificate and GPU resource identity. @internal */
export function snapshotRegressionWeights<Weights extends object>(
  weights: Weights & (false extends HasValidRegressionChunks<Weights> ? never : unknown)
): RegressionWeightsSnapshot<Weights>;
export function snapshotRegressionWeights(weights: object) {
  const port = snapshotWeightsFields(weights, REGRESSION_WEIGHTS_FIELDS) as Readonly<
    {
      status?: object;
    } & ({offsets?: unknown} | {chunks: readonly RegressionWeightsChunk[]})
  >;
  const status = port.status && snapshotWeightsFields(port.status, REGRESSION_STATUS_FIELDS);
  const captured = Object.freeze({
    ...port,
    ...(status ? {status} : {}),
    ...('chunks' in port
      ? {
          chunks: Object.freeze(
            port.chunks.map(inputChunk => {
              const chunk = snapshotWeightsFields(inputChunk, ['rowStart', 'rowCount', 'weights']);
              return Object.freeze({
                ...chunk,
                weights: snapshotRegressionWeights(chunk.weights)
              });
            })
          )
        }
      : {})
  });
  const ordinary = snapshotWeightsPort(captured);
  return Object.freeze({
    ...ordinary,
    ...(status ? {status} : {}),
    ...('chunks' in captured ? {chunks: captured.chunks} : {})
  });
}
