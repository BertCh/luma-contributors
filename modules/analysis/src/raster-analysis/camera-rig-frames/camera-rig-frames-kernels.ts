// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_CAMERA_AVAILABILITY} from '../../analysis-core/contracts/camera-geometry';

type CameraRigBatchLayout = Readonly<{
  cameraCount: number;
  pixelCount: number;
  tensorStride: number;
  validityStride: number;
  completeStride: number;
  packedHalf: boolean;
}>;

/** Every invocation owns one whole destination word, including words shared by two cameras. */
export function getCameraRigPublishKernel(layout: CameraRigBatchLayout): {
  declarations: string;
  body: string;
} {
  const {cameraCount, pixelCount, tensorStride, validityStride, completeStride, packedHalf} =
    layout;
  const valuesPerCamera = 3 * pixelCount;
  const complete = Array.from(
    {length: cameraCount},
    (_, cameraIndex) => `cameraAccepted(${cameraIndex}u)`
  ).join(' && ');
  const declarations = /* wgsl */ `
const CAMERA_COUNT = ${cameraCount}u;
const PIXELS_PER_CAMERA = ${pixelCount}u;
const VALUES_PER_CAMERA = ${valuesPerCamera}u;
const TENSOR_STRIDE = ${tensorStride}u;
const VALIDITY_STRIDE = ${validityStride}u;
const COMPLETE_STRIDE = ${completeStride}u;

fn cameraAccepted(cameraIndex: u32) -> bool {
  return frameMask[frameMaskOffset + cameraIndex] == ${GPU_CAMERA_AVAILABILITY.available}u &&
    cameraComplete[cameraCompleteOffset + cameraIndex * COMPLETE_STRIDE] == 1u;
}

${
  packedHalf
    ? /* wgsl */ `
fn readTensorHalf(valueIndex: u32) -> u32 {
  if (valueIndex >= CAMERA_COUNT * VALUES_PER_CAMERA) { return 0u; }
  let cameraIndex = valueIndex / VALUES_PER_CAMERA;
  if (!cameraAccepted(cameraIndex)) { return 0u; }
  let localValue = valueIndex % VALUES_PER_CAMERA;
  let word = cameraTensor[cameraTensorOffset + cameraIndex * TENSOR_STRIDE + localValue / 2u];
  return (word >> (16u * (localValue % 2u))) & 0xffffu;
}`
    : ''
}
`;
  const body = /* wgsl */ `
${
  packedHalf
    ? /* wgsl */ `
let lowHalf = readTensorHalf(2u * index);
let highHalf = readTensorHalf(2u * index + 1u);
tensorValues[tensorValuesOffset + index] = lowHalf | (highHalf << 16u);`
    : /* wgsl */ `
let tensorCamera = index / VALUES_PER_CAMERA;
var value = 0.0;
if (cameraAccepted(tensorCamera)) {
  value = cameraTensor[cameraTensorOffset + tensorCamera * TENSOR_STRIDE + index % VALUES_PER_CAMERA];
}
tensorValues[tensorValuesOffset + index] = value;`
}

if (index < CAMERA_COUNT * PIXELS_PER_CAMERA) {
  let pixelCamera = index / PIXELS_PER_CAMERA;
  var valid = 0u;
  if (cameraAccepted(pixelCamera)) {
    valid = cameraPixels[cameraPixelsOffset + pixelCamera * VALIDITY_STRIDE + index % PIXELS_PER_CAMERA];
  }
  pixelValidity[pixelValidityOffset + index] = valid;
}
if (index < CAMERA_COUNT) {
  cameraValidity[cameraValidityOffset + index] = u32(cameraAccepted(index));
}
if (index == 0u) {
  batchComplete[batchCompleteOffset] = u32(${complete});
}`;
  return {declarations, body};
}
