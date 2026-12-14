// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUPromptExtractionOutput,
  GPUPromptExtractionPrompt
} from '../../../src/raster-analysis/prompt-extraction/index';

export function thresholdPromptMasksOnCPU(
  masks: readonly number[],
  scores: readonly number[],
  cellCount: number,
  threshold: number,
  decodeComplete = 1
) {
  const bestMask = scores.indexOf(Math.max(...scores));
  const selected = masks.slice(bestMask * cellCount, (bestMask + 1) * cellCount);
  const validity = selected.map(value =>
    Number(decodeComplete === 1 && Number.isFinite(value) && Number.isFinite(threshold))
  );
  return {
    values: selected.map((value, index) => Number(validity[index] === 1 && value > threshold)),
    validity,
    complete: Number(validity.every(value => value === 1))
  };
}

// Numeric ports are deliberately much smaller than device limits. The origin is large enough
// that a world-coordinate float32 round trip would collapse the clicks and polygon vertices.
export const PROMPT_TEST_GRID: GPURasterMetadata = {
  width: 19,
  height: 11,
  affine: [0, 2, 1e9, 4, 0, -1e9],
  pixelInterpretation: 'area',
  level: 2,
  levelZeroOrigin: [48, 32]
};

export const PROMPT_TEST_ORIGIN = [1e9, -1e9] as const;

// Independent world inputs for the committed MobileSAM fixture: pixel centers map via
// worldX = 1e9 + 2 * (row + 0.5), worldY = -1e9 + 4 * (column + 0.5).
export const PROMPT_TEST_BOX = [1e9 + 3, -1e9 + 10, 1e9 + 19, -1e9 + 66] as const;
export const PROMPT_TEST_MIXED: GPUPromptExtractionPrompt = {
  points: [
    {coordinates: [1e9 + 10, -1e9 + 36], label: 1},
    {coordinates: [1e9 + 15, -1e9 + 10], label: 0}
  ],
  box: PROMPT_TEST_BOX,
  threshold: 0.0055
};

// Generated with Model.decoder in ../segment-anything/mobile_sam_reference.py using the committed
// synthetic embedding, resized shape (19, 32), points [(18, 0), (2, 7)], labels [1, 0] and
// box [2, 1, 16, 9]. The world click is at center index (18, -0.5) before clamping its row.
// Both prompts' selected logits stay more than 0.001 from the replay threshold.
export const PROMPT_TEST_EDGE_REPLAY = {
  coordinates: [1e9, -1e9 + 74] as const,
  threshold: 0.048,
  foregroundRows: [
    12, 13, 14, 15, 31, 32, 33, 34, 98, 99, 108, 109, 190, 191, 192, 193, 202, 203, 204
  ]
};

export function createPromptExtractionTestOutput(
  view: <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  cellCount: number,
  polygonCapacity = cellCount
): GPUPromptExtractionOutput {
  return {
    mask: {
      values: view('values', 'uint32', cellCount),
      validity: view('validity', 'uint32', cellCount),
      status: {
        complete: view('mask-complete', 'uint32', 1),
        approximation: view('prompt-approximation', 'uint32', 1)
      }
    },
    polygons: {
      positions: view('positions', 'float32x2', 5 * cellCount),
      ringOffsets: view('ring-offsets', 'uint32', cellCount + 1),
      polygonOffsets: view('polygon-offsets', 'uint32', polygonCapacity + 1),
      polygonClassValue: view('class-values', 'uint32', polygonCapacity),
      polygonArea: view('area', 'float32', polygonCapacity),
      sourceFeatureRows: view('source-rows', 'uint32', polygonCapacity),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('requiredCount', 'uint32', 1),
        ringCount: view('ringCount', 'uint32', 1),
        requiredRingCount: view('requiredRingCount', 'uint32', 1),
        vertexCount: view('vertexCount', 'uint32', 1),
        requiredVertexCount: view('requiredVertexCount', 'uint32', 1),
        overflow: view('overflow', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
}
