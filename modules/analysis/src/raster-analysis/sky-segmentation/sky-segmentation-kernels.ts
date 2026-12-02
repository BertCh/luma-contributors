// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const UNPACK_SKY_GUIDE = /* wgsl */ `
let packed = image[imageOffset + index];
guide[guideOffset + index] = f32(packed & 255u) / 255.0;
guide[guideOffset + PIXEL_COUNT + index] = f32((packed >> 8u) & 255u) / 255.0;
guide[guideOffset + 2u * PIXEL_COUNT + index] = f32((packed >> 16u) & 255u) / 255.0;
guide[guideOffset + 3u * PIXEL_COUNT + index] = 1.0;
`;

export const NORMALIZE_SKY_RGB = /* wgsl */ `
let colour = guideColour(index, PIXEL_COUNT);
let normalized = (colour - vec3f(0.485, 0.456, 0.406)) / vec3f(0.229, 0.224, 0.225);
normalizedRGB[normalizedRGBOffset + index] = normalized.r;
normalizedRGB[normalizedRGBOffset + PIXEL_COUNT + index] = normalized.g;
normalizedRGB[normalizedRGBOffset + 2u * PIXEL_COUNT + index] = normalized.b;
`;

export const SKY_REFINE_BAND = /* wgsl */ `
let column = index % WIDTH;
let row = index / WIDTH;
const RADIUS = 3u;
let firstColumn = column - min(column, RADIUS);
let lastColumn = min(WIDTH - 1u, column + RADIUS);
let firstRow = row - min(row, RADIUS);
let lastRow = min(HEIGHT - 1u, row + RADIUS);
let center = probability[probabilityOffset + index];
var lower = center;
var upper = center;
for (var sampleRow = firstRow; sampleRow <= lastRow; sampleRow++) {
  for (var sampleColumn = firstColumn; sampleColumn <= lastColumn; sampleColumn++) {
    let value = probability[probabilityOffset + sampleRow * WIDTH + sampleColumn];
    lower = min(lower, value);
    upper = max(upper, value);
  }
}
band[bandOffset + index] = f32((lower < 0.5 && upper > 0.5) || (center >= 0.05 && center <= 0.95));
`;

export const SKY_PIXEL_PUBLICATION = /* wgsl */ `
let original = probability[probabilityOffset + index];
let weight = min(1.0, max(0.0, band[bandOffset + index]));
var filtered = original;
var usable = imageIsValid() && isFiniteValue(original);
if (weight > 0.0) {
  let predicted = predict(index, PIXEL_COUNT);
  usable = usable && isFiniteValue(predicted);
  filtered = mix(original, clamp(predicted, 0.0, 1.0), weight);
}
refined[refinedOffset + index] = select(getNaN(), filtered, usable);
validity[validityOffset + index] = u32(usable);
mask[maskOffset + index] = u32(usable && filtered >= 0.5);
`;

export const SKY_CROSSING_CANDIDATES = /* wgsl */ `
let row = index % HEIGHT;
let column = index / HEIGHT;
var crossing = 0xffffffffu;
if (row > 0u) {
  let pixel = row * WIDTH + column;
  let above = refined[refinedOffset + pixel - WIDTH];
  let below = refined[refinedOffset + pixel];
  if (isFiniteValue(above) && isFiniteValue(below) && above >= 0.5 && below < 0.5) {
    crossing = row;
  }
}
candidates[candidatesOffset + index] = crossing;
`;

export const SKYLINE_PUBLICATION = /* wgsl */ `
let row = rows[rowsOffset + index];
var crossing = getNaN();
let found = row != 0xffffffffu;
if (found) {
  let pixel = row * WIDTH + index;
  let above = refined[refinedOffset + pixel - WIDTH];
  let below = refined[refinedOffset + pixel];
  crossing = f32(row) - 0.5 + (above - 0.5) / (above - below);
}
skyline[skylineOffset + index] = crossing;
skylineValidity[skylineValidityOffset + index] = u32(found);
`;
