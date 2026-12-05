// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {GPU_BACKGROUND_LABEL} from '../../analysis-core/contracts/camera-geometry';

/** COCO uses [height, width] and either compressed counts or a list of alternating run lengths. */
export type CocoMaskRLE = {
  readonly size: readonly [height: number, width: number];
  readonly counts: string | readonly number[];
};

const ID = 'spatial-perception-query';
// COCO run lengths are uint32. Include this bound before walking or decoding the mask.
const MAXIMUM_COCO_PIXELS = 0xffffffff;
// Signed base-32 digits need at most seven characters for a difference of two uint32 runs.
const MAXIMUM_RUN_DIGITS = 7;

function appendCocoDigits(encoded: string[], difference: number): void {
  let value = difference;
  while (true) {
    const digit = value & 31;
    value = Math.floor(value / 32);
    const finished = digit < 16 ? value === 0 : value === -1;
    encoded.push(String.fromCharCode(48 + digit + (finished ? 0 : 32)));
    if (finished) return;
  }
}

/** Materialize the string representation used by the Molmo processor. */
export function compressCocoMask(mask: CocoMaskRLE): CocoMaskRLE {
  if (typeof mask.counts === 'string') return mask;
  const encoded: string[] = [];
  mask.counts.forEach((run, index, runs) => {
    appendCocoDigits(encoded, run - (index >= 3 ? runs[index - 2] : 0));
  });
  return {...mask, counts: encoded.join('')};
}

function getPixelCount(width: number, height: number, path: string): number {
  validateRequirement(
    ID,
    Number.isSafeInteger(width) &&
      Number.isSafeInteger(height) &&
      width > 0 &&
      height > 0 &&
      width * height <= MAXIMUM_COCO_PIXELS,
    `${path} must have positive integer dimensions with at most ${MAXIMUM_COCO_PIXELS} pixels`
  );
  return width * height;
}

/** Encode one object's label from packed row-major uint32 pixels as compressed COCO RLE. */
export function encodeCocoLabelMask(
  labels: Uint32Array,
  width: number,
  height: number,
  objectId: number
): CocoMaskRLE {
  const pixelCount = getPixelCount(width, height, 'label mask size');
  validateRequirement(ID, labels.length === pixelCount, 'labels length must equal width * height');
  validateRequirement(
    ID,
    Number.isInteger(objectId) && objectId >= 0 && objectId < GPU_BACKGROUND_LABEL,
    `objectId must be a uint32 other than the missing ID ${GPU_BACKGROUND_LABEL}`
  );

  // Each run is emitted once. The two previous run lengths suffice for the COCO delta.
  const encoded: string[] = [];
  let previousRun = 0;
  let secondPreviousRun = 0;
  let runIndex = 0;
  function appendRun(runLength: number): void {
    appendCocoDigits(encoded, runLength - (runIndex >= 3 ? secondPreviousRun : 0));
    secondPreviousRun = previousRun;
    previousRun = runLength;
    runIndex++;
  }

  let foreground = false;
  let runLength = 0;
  for (let column = 0; column < width; column++) {
    for (let row = 0; row < height; row++) {
      const matches = labels[row * width + column] === objectId;
      if (matches !== foreground) {
        appendRun(runLength);
        runLength = 0;
        foreground = matches;
      }
      runLength++;
    }
  }
  appendRun(runLength);
  return {size: [height, width], counts: encoded.join('')};
}

/** Validate and expand COCO counts into runs without allocating a dense mask. */
export function decodeCocoMaskRuns(mask: CocoMaskRLE): readonly number[] {
  const [height, width] = mask.size;
  const pixelCount = getPixelCount(width, height, 'RLE size');
  const runs: number[] = [];
  let coveredPixels = 0;
  const appendRun = (runLength: number): void => {
    validateRequirement(
      ID,
      Number.isInteger(runLength) && runLength >= 0 && runLength <= pixelCount - coveredPixels,
      'RLE counts must be nonnegative integer runs within the declared mask size'
    );
    coveredPixels += runLength;
    runs.push(runLength);
  };

  if (typeof mask.counts === 'string') {
    const counts = mask.counts;
    let index = 0;
    while (index < counts.length) {
      let value = 0;
      let place = 1;
      for (let digitIndex = 0; ; digitIndex++) {
        const digit = counts.charCodeAt(index++) - 48;
        validateRequirement(
          ID,
          digit >= 0 && digit <= 63 && digitIndex < MAXIMUM_RUN_DIGITS,
          'RLE counts must use complete COCO base-32 runs of at most seven digits'
        );
        value += (digit & 31) * place;
        place *= 32;
        if ((digit & 32) === 0) {
          if ((digit & 16) !== 0) value -= place;
          break;
        }
      }
      appendRun(value + (runs.length >= 3 ? runs[runs.length - 2] : 0));
    }
  } else {
    for (const runLength of mask.counts) appendRun(runLength);
  }
  validateRequirement(
    ID,
    coveredPixels === pixelCount,
    'RLE counts must cover exactly height * width pixels'
  );
  return runs;
}
