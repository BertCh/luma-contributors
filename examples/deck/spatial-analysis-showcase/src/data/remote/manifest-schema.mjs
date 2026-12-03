// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {REMOTE_PROVIDERS, XYZ_PROVIDERS} from './providers.ts';

/** Validates live file recipes without fetching source data. */
export function validateRemoteManifest(manifest) {
  const {remote} = manifest;
  if (remote === undefined) return [];
  if (!isObject(remote) || !Object.keys(remote).length) {
    return ['remote must be a nonempty object keyed by dataset-relative filenames.'];
  }

  const errors = [];
  const rasters = [manifest.raster, ...Object.values(manifest.rasters ?? {})];
  for (const [file, recipe] of Object.entries(remote)) {
    const report = message => errors.push(`remote[${JSON.stringify(file)}]: ${message}`);
    if (
      !file.split('/').every(segment => /^[\w-][\w.-]*$/.test(segment)) ||
      file === 'manifest.json'
    ) {
      report('invalid dataset-relative filename.');
      continue;
    }
    if (!isObject(recipe)) {
      report('expected a recipe object.');
      continue;
    }

    if (recipe.kind === 'module') {
      if (
        !Array.isArray(recipe.providers) ||
        !recipe.providers.length ||
        recipe.providers.some(provider => !isProviderId(REMOTE_PROVIDERS, provider))
      ) {
        report('providers must list one or more known live providers.');
      }
      if (recipe.parameters !== undefined && !isObject(recipe.parameters)) {
        report('parameters must be an object.');
      }
      if (recipe.display !== undefined) {
        const {display} = recipe;
        if (
          !isObject(display) ||
          ![display.width, display.height].every(value => Number.isSafeInteger(value) && value > 0) ||
          !Array.isArray(display.bounds) || display.bounds.length !== 4 ||
          !display.bounds.every(Number.isFinite) || display.bounds[0] >= display.bounds[2] ||
          display.bounds[1] >= display.bounds[3] || !Number.isFinite(display.cellSizeGroundM) ||
          display.cellSizeGroundM <= 0 || !rasters.some(raster => raster?.file === file)
        ) {
          report('display must define width, height, bounds and cell size for a declared raster.');
        }
      }
    } else if (recipe.kind === 'xyz-mosaic') {
      validateMosaic(file, recipe, rasters.filter(raster => raster?.file === file), report);
    } else {
      report('kind must be "xyz-mosaic" or "module".');
    }
  }
  return errors;
}

function validateMosaic(file, recipe, rasters, report) {
  if (!isProviderId(XYZ_PROVIDERS, recipe.provider) || recipe.provider === 'swissimage') {
    report('provider must name an XYZ provider with no extra URL parameters.');
    return;
  }
  const {tileSize, maxZoom, encoding} = XYZ_PROVIDERS[recipe.provider];
  const {zoom, originPixel, width, height, quantisation, spikeThreshold, water} = recipe;
  if (
    !Number.isSafeInteger(zoom) ||
    zoom < 0 ||
    zoom > maxZoom ||
    !Array.isArray(originPixel) ||
    originPixel.length !== 2 ||
    !originPixel.every(value => Number.isSafeInteger(value) && value >= 0) ||
    ![width, height].every(value => Number.isSafeInteger(value) && value > 0) ||
    originPixel[0] + width > tileSize * 2 ** zoom ||
    originPixel[1] + height > tileSize * 2 ** zoom
  ) {
    report('zoom, originPixel, width and height must define a nonempty window inside the tile grid.');
  }
  if (
    !file.endsWith('.png') ||
    !rasters.length ||
    rasters.some(raster =>
      raster.encoding !== encoding ||
      raster.width !== width ||
      raster.height !== height ||
      (raster.depth ?? 1) !== 1
    )
  ) {
    report('window and provider encoding must match a single-layer PNG raster declaration.');
  }
  if (
    quantisation !== undefined &&
    (!Number.isFinite(quantisation) ||
      !Number.isSafeInteger(quantisation * 256) ||
      quantisation <= 0 ||
      quantisation > 32768)
  ) {
    report('quantisation must be a positive multiple of 1/256 m, at most 32768 m.');
  }
  if (spikeThreshold !== undefined && !(Number.isFinite(spikeThreshold) && spikeThreshold > 0)) {
    report('spikeThreshold must be a positive number.');
  }
  if (
    water !== undefined &&
    (!isObject(water) ||
      !Number.isFinite(water.threshold) ||
      !Number.isFinite(water.noData) ||
      !Number.isInteger(water.noData * 256) ||
      water.noData < -32768 ||
      water.noData >= 32768 ||
      rasters.some(raster => raster.noData !== water.noData))
  ) {
    report('water needs a finite threshold and an encodable noData that agrees with the raster.');
  }
}

function isProviderId(providers, value) {
  return typeof value === 'string' && Object.hasOwn(providers, value);
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
