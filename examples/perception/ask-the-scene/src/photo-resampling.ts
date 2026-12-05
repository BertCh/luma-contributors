// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_CAMERA_GEOMETRY_WGSL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';

/** The input coordinate is in photo pixels, where (0, 0) is the first pixel centre. */
export const PHOTO_RGB_BILINEAR_WGSL = /* wgsl */ `
${GPU_CAMERA_GEOMETRY_WGSL}
override WIDTH: u32;
override HEIGHT: u32;

fn readPhoto(pixel: vec2i) -> vec3f {
  let coordinate = clamp(pixel, vec2i(0), vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1));
  return unpack4x8unorm(rgb[rgbOffset + u32(coordinate.y) * WIDTH + u32(coordinate.x)]).rgb;
}

fn samplePhoto(pixel: vec2f) -> vec3f {
  let base = vec2i(floor(pixel));
  let blend = fract(pixel);
  let first = mix(readPhoto(base), readPhoto(base + vec2i(1, 0)), blend.x);
  let second = mix(readPhoto(base + vec2i(0, 1)), readPhoto(base + vec2i(1, 1)), blend.x);
  return mix(first, second, blend.y);
}
`;
