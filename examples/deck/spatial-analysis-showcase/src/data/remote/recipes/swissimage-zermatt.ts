// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getRasterSpecForExtent} from '../../dataset-types';
import type {RgbaImage} from '../image';
import {XYZ_PROVIDERS} from '../providers';
import {fetchXyzMosaic} from '../xyz';
import type {RemoteRecipeModule} from './index';

const LANCZOS_RADIUS = 3;
const DOWNSAMPLE = 2;

const rebuild: RemoteRecipeModule = async ({
  file,
  manifest,
  recipe,
  signal,
  extent = 'display'
}) => {
  const parameters = recipe.parameters;
  const year = parameters?.['year'];
  const display = extent === 'display';
  const zoom = parameters?.[display ? 'displayZoom' : 'zoom'];
  const window = parameters?.[display ? 'displayWindow' : 'window'];
  const extract = [manifest.raster, ...Object.values(manifest.rasters ?? {})].find(
    candidate => candidate?.file === file
  );
  const raster = extract && getRasterSpecForExtent(extract, recipe, extent);
  const sourceScale = display ? 1 : DOWNSAMPLE;
  if (
    (year !== 2018 && year !== 2024) ||
    typeof zoom !== 'number' ||
    !Array.isArray(window) ||
    window.length !== 4 ||
    !window.every(Number.isSafeInteger) ||
    !raster ||
    window[2] !== raster.width * sourceScale ||
    window[3] !== raster.height * sourceScale
  ) {
    throw new Error(`${manifest.id}/${file}: invalid SWISSIMAGE mosaic parameters`);
  }

  const source = await fetchXyzMosaic(
    XYZ_PROVIDERS.swissimage,
    zoom,
    [window[0], window[1], window[2], window[3]],
    {year, signal}
  );
  signal?.throwIfAborted();
  return display ? source : downsampleLanczos(source, raster.width, raster.height);
};

/** FFmpeg's Lanczos downsample, applied to the browser-decoded colour channels. */
function downsampleLanczos(source: RgbaImage, width: number, height: number): RgbaImage {
  const weights = Array.from({length: 2 * DOWNSAMPLE * LANCZOS_RADIUS}, (_, tap) => {
    const distance = (tap + 0.5) / DOWNSAMPLE - LANCZOS_RADIUS;
    return sinc(distance) * sinc(distance / LANCZOS_RADIUS);
  });
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const coefficients = weights.map(weight => weight / total);
  const firstTap = 1 - LANCZOS_RADIUS * DOWNSAMPLE;
  const rows = new Float32Array(width * source.height * 3);

  for (let row = 0; row < source.height; row++) {
    for (let column = 0; column < width; column++) {
      const destination = (row * width + column) * 3;
      let red = 0;
      let green = 0;
      let blue = 0;
      for (let tap = 0; tap < coefficients.length; tap++) {
        const sourceColumn = clamp(column * DOWNSAMPLE + firstTap + tap, source.width - 1);
        const index = (row * source.width + sourceColumn) * 4;
        const weight = coefficients[tap];
        red += source.pixels[index] * weight;
        green += source.pixels[index + 1] * weight;
        blue += source.pixels[index + 2] * weight;
      }
      rows[destination] = red;
      rows[destination + 1] = green;
      rows[destination + 2] = blue;
    }
  }

  const pixels = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const destination = (row * width + column) * 4;
      let red = 0;
      let green = 0;
      let blue = 0;
      for (let tap = 0; tap < coefficients.length; tap++) {
        const sourceRow = clamp(row * DOWNSAMPLE + firstTap + tap, source.height - 1);
        const index = (sourceRow * width + column) * 3;
        const weight = coefficients[tap];
        red += rows[index] * weight;
        green += rows[index + 1] * weight;
        blue += rows[index + 2] * weight;
      }
      pixels[destination] = clamp(Math.round(red), 255);
      pixels[destination + 1] = clamp(Math.round(green), 255);
      pixels[destination + 2] = clamp(Math.round(blue), 255);
      pixels[destination + 3] = 255;
    }
  }
  return {width, height, pixels};
}

function sinc(value: number): number {
  const angle = Math.PI * value;
  return Math.sin(angle) / angle;
}

function clamp(value: number, maximum: number): number {
  return Math.max(0, Math.min(value, maximum));
}

export default rebuild;
