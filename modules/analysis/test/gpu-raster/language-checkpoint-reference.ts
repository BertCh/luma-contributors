// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

/** Compact reference metadata. Large contiguous fixture tensors have separate little-endian files. */
export type CheckpointReference = {
  revision: string;
  checkpointSha256: string;
  decodeSteps: number;
  pixelShape: number[];
  resizedRgbShape: number[];
  firstLogitsShape: number[];
  promptIds: number[];
  greedyTokenIds: number[];
  greedyMargins: number[];
  decoderStartToken: number | null;
  forcedFirstToken: number | null;
  tokenizerCases: {
    label: string;
    text: string;
    addSpecialTokens: boolean;
    ids: number[];
  }[];
  activationSamples: Record<string, ActivationSample>;
};

export type ActivationSample = {
  shape: number[];
  indices: number[];
  values: number[];
};

export type CheckpointProvenance = {
  revision: string;
  files: Record<string, {size: number; sha256: string}>;
};

export const SMOLVLM_REVISION = 'd039ab0d4b9311b617e8ffec1d06c8464364aeb3';
export const FLORENCE2_REVISION = '5ca5edf5bd017b9919c05d08aebef5e4c7ac3bac';
