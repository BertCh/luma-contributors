// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Pinned native `naturalBreaks` signature; typed arrays sort identically to number arrays. */
export type NativeNaturalBreaks = (values: ArrayLike<number>, classCount: number) => number[];

export type NativeJenksWorkerRequest = {
  /** Finite selected Float32 values, transferred to the worker. */
  values: Float32Array;
  classCount: number;
  method?: 'native';
};

/** Fisher-Jenks with the tiled GPU solver's double-single objective. */
export type TiledJenksWorkerRequest = Omit<NativeJenksWorkerRequest, 'method'> & {
  method: 'tiled-exact';
};

export type JenksWorkerRequest = NativeJenksWorkerRequest | TiledJenksWorkerRequest;
export type TiledJenksWorkerMessage = TiledJenksWorkerRequest | {cancel: true};

/** Both implementations return only the inclusive lower thresholds of the upper classes. */
export type NativeJenksWorkerResponse = {breaks: number[]} | {error: string};

/** Reproduces the pinned native breaks, including any repeated thresholds. */
export function computeNativeJenksBreaks(
  request: NativeJenksWorkerRequest,
  naturalBreaks: NativeNaturalBreaks
): NativeJenksWorkerResponse {
  try {
    return {breaks: naturalBreaks(request.values, request.classCount)};
  } catch (error) {
    return {error: error instanceof Error ? error.message : String(error)};
  }
}
