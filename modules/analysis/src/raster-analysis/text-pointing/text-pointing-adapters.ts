// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPU_BACKGROUND_LABEL,
  pixelCentreToEdge
} from '../../analysis-core/contracts/camera-geometry';
import {
  importGraphBuffer,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TEXT_POINTING_LIMITS, TEXT_POINTING_ID} from './text-pointing-parameters';

/** Structural input compatible with the pixel-edge output of getFlorence2TextPointingProposals. */
export type GPUTextPointingPhraseResult = {
  boxes: readonly {
    phrase: string;
    /** Source-image pixel edges in [left, top, right, bottom] order. */
    box: readonly [number, number, number, number];
    confidence?: number;
  }[];
  status: {complete: 0 | 1; invalidCount?: number};
};

/**
 * Selects an exact phrase from host pixel-edge proposals and packs upload-ready arrays.
 * sourceRows maps live packing slots to original decoder rows. Use it to align input masks.
 * A missing confidence is NaN.
 */
export function packGPUTextPointingPhraseProposals(
  result: GPUTextPointingPhraseResult,
  phrase: string,
  capacity?: number
) {
  const id = TEXT_POINTING_ID;
  const maximum = GPU_TEXT_POINTING_LIMITS.maximumObjectCount;
  validateRequirement(
    id,
    typeof phrase === 'string' && phrase.length > 0,
    'phrase must be a nonempty exact proposal label'
  );
  validateCapacity(id, 'result.boxes.length', result.boxes.length, 0, 0xfffffffe);
  validateCapacity(id, 'result.status.complete', result.status.complete, 0, 1);
  const invalidCount = result.status.invalidCount ?? 0;
  validateCapacity(id, 'result.status.invalidCount', invalidCount, 0, 0xffffffff);
  if (capacity !== undefined) validateCapacity(id, 'capacity', capacity, 0, maximum);
  const selection: number[] = [];
  let requiredCount = 0;
  for (const [row, proposal] of result.boxes.entries()) {
    if (proposal.phrase !== phrase) continue;
    requiredCount++;
    if (selection.length < (capacity ?? maximum)) selection.push(row);
  }
  const count = selection.length;
  const slots = capacity ?? count;
  const pixelBoxes = new Float32Array(slots * 4);
  const sourceRows = new Uint32Array(slots).fill(GPU_BACKGROUND_LABEL);
  const confidence = new Float32Array(slots).fill(NaN);
  for (let slot = 0; slot < count; slot++) {
    const row = selection[slot];
    const proposal = result.boxes[row];
    validateRequirement(
      id,
      proposal.box?.length === 4,
      `result.boxes[${row}].box must have four pixel edges`
    );
    pixelBoxes.set(proposal.box, 4 * slot);
    sourceRows[slot] = row;
    if (proposal.confidence !== undefined) {
      validateFiniteNumber(id, `result.boxes[${row}].confidence`, proposal.confidence, 0, 1);
      confidence[slot] = proposal.confidence;
    }
  }
  return {
    pixelBoxes,
    sourceRows,
    confidence,
    status: {
      count: Uint32Array.of(count),
      requiredCount: Uint32Array.of(requiredCount),
      overflow: Uint32Array.of(Number(count < requiredCount)),
      complete: Uint32Array.of(
        Number(result.status.complete === 1 && count === requiredCount && invalidCount === 0)
      ),
      invalidCount: Uint32Array.of(invalidCount)
    }
  };
}

/**
 * Uploads the packed host proposals and returns the inputs to GPUTextPointing. The caller owns
 * these buffers through the returned destroy function and releases them after graph use.
 */
export function uploadGPUTextPointingPhraseProposals<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  packed: ReturnType<typeof packGPUTextPointingPhraseProposals>,
  id = 'text-pointing-phrase-proposals'
) {
  const buffers: Buffer[] = [];
  const destroy = () => {
    for (const buffer of buffers.splice(0)) buffer.destroy();
  };
  function upload<Format extends 'float32x4' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const minimumBytes = format === 'float32x4' ? 16 : 4;
    const buffer = graph.device.createBuffer({
      id: `${id}-${name}`,
      byteLength: Math.max(minimumBytes, values.byteLength),
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });
    buffers.push(buffer);
    if (values.length > 0) buffer.write(values);
    const rows = format === 'float32x4' ? values.length / 4 : values.length;
    return importGraphBuffer(graph, `${id}-${name}`, buffer, format, rows);
  }
  try {
    return {
      detections: {
        pixelBoxes: upload('boxes', 'float32x4', packed.pixelBoxes),
        status: {
          count: upload('count', 'uint32', packed.status.count),
          requiredCount: upload('required-count', 'uint32', packed.status.requiredCount),
          overflow: upload('overflow', 'uint32', packed.status.overflow),
          complete: upload('complete', 'uint32', packed.status.complete),
          invalidCount: upload('invalid-count', 'uint32', packed.status.invalidCount)
        }
      },
      query: {
        kind: 'phrase-selected' as const,
        sourceRows: upload('source-rows', 'uint32', packed.sourceRows),
        confidence: upload('confidence', 'float32', packed.confidence)
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Converts one live packed pointing row to Molmo's edge-origin media coordinates. */
export function getGPUTextPointingMolmoPoint(
  row: ArrayLike<number>,
  mediaIndex = 0
): {mm_ix: number; x: number; y: number; x_norm: number; y_norm: number} {
  return {
    mm_ix: mediaIndex,
    x: pixelCentreToEdge(row[0]),
    y: pixelCentreToEdge(row[1]),
    x_norm: row[2],
    y_norm: row[3]
  };
}
