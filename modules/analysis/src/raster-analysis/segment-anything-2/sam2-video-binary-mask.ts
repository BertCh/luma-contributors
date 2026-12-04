// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IMAGE_GEOMETRY_TRIANGLE_WGSL} from '../image-geometry/image-geometry-kernels';
import {mobileSAMPort} from '../segment-anything/mobile-sam-program';
import {convolveSAM2Image} from './sam2-kernels';
import {SAM2_PATCH_STRIDE} from './sam2-parameters';
import type {SAM2Program} from './sam2-program';

/** Build native mask logits, object-presence evidence and the dense prompt for the pointer. */
export function planSAM2VideoBinaryMask(program: SAM2Program, imageSize: number) {
  const area = imageSize ** 2;
  const binaryMask = mobileSAMPort('binaryMask', area, 'uint32');
  const binaryValues = program.allocate('video-binary-values', area, 'float32');
  const highLogits = program.allocate('video-binary-canvas-logits', area, 'float32');
  const classes = program.allocate('video-binary-pixel-classes', area, 'uint32');
  program.kernel(
    'classify-video-binary-mask',
    {binaryMask},
    {binaryValues, highLogits, classes},
    area,
    /* wgsl */ `
      let value = binaryMask[binaryMaskOffset + index];
      let foreground = value == 1u;
      binaryValues[binaryValuesOffset + index] = select(0.0, 1.0, foreground);
      highLogits[highLogitsOffset + index] = select(-10.0, 10.0, foreground);
      // Maximum class is 0 for an empty mask, 1 for a valid present mask and 2 for invalid input.
      classes[classesOffset + index] = min(value, 2u);
    `
  );
  const classification = program.reduce('video-binary-classification', classes);
  const invalid = program.allocate('video-binary-invalid', 1, 'uint32');
  const objectScore = program.allocate('video-binary-object-score', 1, 'float32');
  const score = program.allocate('video-binary-iou', 1, 'float32');
  program.kernel(
    'score-video-binary-mask',
    {classification},
    {invalid, objectScore, score},
    1,
    /* wgsl */ `
      let maskClass = classification[classificationOffset];
      invalid[invalidOffset] = u32(maskClass == 2u);
      objectScore[objectScoreOffset] = select(-10.0, 10.0, maskClass == 1u);
      score[scoreOffset] = 1.0;
    `
  );

  const lowSide = imageSize / SAM2_PATCH_STRIDE;
  const lowLogits = program.allocate('video-binary-native-logits', lowSide ** 2, 'float32');
  // The half-pixel triangle has eight taps per axis at stride four. Drop out-of-bounds
  // taps and renormalize before the native logits are used for display and memory.
  program.kernel(
    lowLogits.name,
    {highLogits},
    {lowLogits},
    lowLogits.length,
    /* wgsl */ `
      let centerColumn = sourceCenter(index % ${lowSide}u, ${imageSize}u, ${lowSide}u);
      let centerRow = sourceCenter(index / ${lowSide}u, ${imageSize}u, ${lowSide}u);
      let columns = triangleRange(centerColumn, ${SAM2_PATCH_STRIDE}.0, ${imageSize}u);
      let rows = triangleRange(centerRow, ${SAM2_PATCH_STRIDE}.0, ${imageSize}u);
      var weightedLogit = 0.0;
      var weightSum = 0.0;
      for (var row = rows.x; row <= rows.y; row++) {
        let rowWeight = triangleWeight(row, centerRow, ${SAM2_PATCH_STRIDE}.0);
        for (var column = columns.x; column <= columns.y; column++) {
          let weight = rowWeight * triangleWeight(column, centerColumn, ${SAM2_PATCH_STRIDE}.0);
          weightedLogit += weight * highLogits[highLogitsOffset + u32(row * ${imageSize} + column)];
          weightSum += weight;
        }
      }
      lowLogits[lowLogitsOffset + index] = weightedLogit / weightSum;
    `,
    {declarations: IMAGE_GEOMETRY_TRIANGLE_WGSL}
  );

  // The pointer head consumes the checkpoint's learned stride-four convolution of 0/1 pixels.
  const pointerPrompt = convolveSAM2Image(
    program,
    'mask_downsample',
    {data: binaryValues, side: imageSize, channels: 1},
    1,
    SAM2_PATCH_STRIDE,
    SAM2_PATCH_STRIDE
  ).data;
  return {lowLogits, lowSide, pointerPrompt, objectScore, score, invalid};
}
