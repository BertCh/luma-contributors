// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getRasterSpecForExtent} from '../../dataset-types';
import {type CogWindow, type CogWindowOptions, readCogWindow} from '../cog';
import type {RgbaImage} from '../image';
import {EARTH_SEARCH} from '../providers';
import {getSentinelAsset, SENTINEL_C1_COLLECTION} from '../sentinel';
import {fetchStacItem, type StacItem} from '../stac';
import type {RemoteRecipeModule} from './index';

const TEST_MASK_CELL_METRES = 20;
const DISPLAY_MASK_CELL_METRES = 40;
const MASK_PADDING_METRES = 6400;
/** A target pixel without a reliable observed prior for repair. */
export const UNAVAILABLE_REPAIR_CLASS = 4;
const PRIOR_OBSCURING_CLASSES = new Set([3, 8, 9, 10]);
const CLOUD_PROBABILITY = 50;
const DARK_NEAR_INFRARED = 0.15;
const DARK_NEAR_INFRARED_WITH_PRIOR = 0.2;
const SHADOW_NEAR_INFRARED_RATIO = 0.7;
const BLUE_BRIGHTENING = 0.06;
const FRINGE_METRES = 600;
const MAX_CLOUD_HEIGHT_METRES = 8000;
const EROSION_METRES = 40;
const DILATION_METRES = 100;

type Place = {
  target: string;
  prior: string;
  window10m: CogWindow;
  visualRedOverview?: boolean;
};
type MaskObservations = {
  probability: ArrayLike<number>;
  classification: ArrayLike<number>;
  nearInfrared: Reflectance;
};
type Reflectance = Float32Array | Float64Array;

const rebuild: RemoteRecipeModule = async ({
  manifest,
  file,
  recipe,
  signal,
  extent = 'display'
}) => {
  const {parameters} = recipe;
  const places = manifest.properties?.['places'];
  const place: unknown = Array.isArray(places)
    ? places.find(candidate => candidate?.id === parameters?.['place'])
    : undefined;
  const product = parameters?.['product'];
  const extract = [manifest.raster, ...Object.values(manifest.rasters ?? {})].find(
    candidate => candidate?.file === file
  );
  const display = extent === 'display';
  const raster = extract && getRasterSpecForExtent(extract, recipe, extent);
  if (
    !isPlace(place) ||
    (product !== 'target' && product !== 'prior' && product !== 'mask') ||
    !raster ||
    raster.width !== raster.height
  ) {
    throw new Error(`${manifest.id}/${file}: invalid cloud repair recipe parameters`);
  }
  const window = display ? parameters?.['displayWindow10m'] : place.window10m;
  if (!isWindow(window, display ? 4 : 2)) {
    throw new Error(`${manifest.id}/${file}: invalid ${extent} pixel window`);
  }
  if (product === 'mask') return rebuildMask(place, window, raster.width, display, signal);
  const item = await fetchStacItem(SENTINEL_C1_COLLECTION, place[product], {signal});
  if (display) return rebuildDisplayVisual(item, window, raster.width, signal);
  return rebuildVisual(item, place, raster.width, signal);
};

function isPlace(value: unknown): value is Place {
  const place = value as Partial<Place> | undefined;
  if (!place || typeof place.target !== 'string' || typeof place.prior !== 'string') return false;
  return isWindow(place.window10m, 2);
}

function isWindow(window: unknown, alignment: number): window is CogWindow {
  return (
    Array.isArray(window) &&
    window.length === 4 &&
    window.every(edge => Number.isSafeInteger(edge) && edge >= 0 && edge % alignment === 0) &&
    window[2] > window[0] &&
    window[2] - window[0] === window[3] - window[1]
  );
}

function itemUrl(item: StacItem): string {
  return `${EARTH_SEARCH.baseUrl}/collections/${SENTINEL_C1_COLLECTION}/items/${encodeURIComponent(item.id)}`;
}

function getAsset(item: StacItem, name: string) {
  return getSentinelAsset(item, name, SENTINEL_C1_COLLECTION);
}

function readAsset(
  item: StacItem,
  name: string,
  window: CogWindow,
  options: Omit<CogWindowOptions, 'provider'>
) {
  return readCogWindow(getAsset(item, name).href, window, {
    ...options,
    provider: EARTH_SEARCH.name
  });
}

async function rebuildDisplayVisual(
  item: StacItem,
  window: CogWindow,
  size: number,
  signal?: AbortSignal
): Promise<RgbaImage> {
  const source = await readAsset(item, 'visual', window, {
    bands: [0, 1, 2],
    overview: 1,
    displayCache: true,
    signal
  });
  if (source.width !== size || source.height !== size) {
    throw new Error(
      `${EARTH_SEARCH.name} ${getAsset(item, 'visual').href}: expected a 20 m visual overview`
    );
  }
  const [red, green, blue] = source.bands;
  const pixels = new Uint8Array(size * size * 4);
  for (let index = 0; index < red.length; index++) {
    const destination = index * 4;
    pixels[destination] = red[index];
    pixels[destination + 1] = green[index];
    pixels[destination + 2] = blue[index];
    pixels[destination + 3] = red[index] || green[index] || blue[index] ? 255 : 0;
  }
  return {width: size, height: size, pixels};
}

async function rebuildVisual(
  item: StacItem,
  place: Place,
  size: number,
  signal?: AbortSignal
): Promise<RgbaImage> {
  // Both grids need the full-resolution COG tiles for their area-averaged bands.
  const source = await readAsset(item, 'visual', place.window10m, {bands: [0, 1, 2], signal});
  signal?.throwIfAborted();
  const [red, green, blue] = source.bands;
  const overviewIndices = place.visualRedOverview
    ? getPilbaraOverviewIndices(source.width / 2, size)
    : undefined;
  const pixels = new Uint8Array(size * size * 4);
  const offsets = new Uint32Array(size + 1);
  for (let index = 0; index <= size; index++) offsets[index] = index * source.width;

  // Weighted average of the overlapping source pixels, excluding nodata per band.
  // Boundaries and weights are integers in units of 1/size of a source pixel.
  for (let row = 0; row < size; row++) {
    const top = offsets[row];
    const bottom = offsets[row + 1];
    for (let column = 0; column < size; column++) {
      const left = offsets[column];
      const right = offsets[column + 1];
      let redSum = 0;
      let greenSum = 0;
      let blueSum = 0;
      let redWeight = 0;
      let greenWeight = 0;
      let blueWeight = 0;
      for (let sourceRow = Math.floor(top / size); sourceRow * size < bottom; sourceRow++) {
        const height = Math.min(bottom, (sourceRow + 1) * size) - Math.max(top, sourceRow * size);
        for (
          let sourceColumn = Math.floor(left / size);
          sourceColumn * size < right;
          sourceColumn++
        ) {
          const width =
            Math.min(right, (sourceColumn + 1) * size) - Math.max(left, sourceColumn * size);
          const weight = height * width;
          const index = sourceRow * source.width + sourceColumn;
          if (red[index]) {
            redSum += red[index] * weight;
            redWeight += weight;
          }
          if (green[index]) {
            greenSum += green[index] * weight;
            greenWeight += weight;
          }
          if (blue[index]) {
            blueSum += blue[index] * weight;
            blueWeight += weight;
          }
        }
      }
      const destination = (row * size + column) * 4;
      if (overviewIndices) {
        // The existing COG tiles also contain the four inputs for each 20 m overview pixel.
        // Reconstruct the overview pixel here to avoid a second set of range reads.
        const index = (overviewIndices[row] * source.width + overviewIndices[column]) * 2;
        pixels[destination] = Math.round(
          (red[index] +
            red[index + 1] +
            red[index + source.width] +
            red[index + source.width + 1]) /
            4
        );
      } else {
        pixels[destination] = redWeight ? Math.round(redSum / redWeight) : 0;
      }
      pixels[destination + 1] = greenWeight ? Math.round(greenSum / greenWeight) : 0;
      pixels[destination + 2] = blueWeight ? Math.round(blueSum / blueWeight) : 0;
      pixels[destination + 3] = 255;
      if (!(pixels[destination] || pixels[destination + 1] || pixels[destination + 2])) {
        throw new Error(
          `${EARTH_SEARCH.name} ${getAsset(item, 'visual').href}: RGB window contains nodata`
        );
      }
    }
  }
  return {width: size, height: size, pixels};
}

/** The pinned Pilbara rasterio VRT sampled red from the 20 m overview using nearest. */
function getPilbaraOverviewIndices(overviewWidth: number, size: number): Uint32Array {
  return Uint32Array.from({length: size}, (_, index) => {
    const nearest = Math.floor(((index + 0.5) * overviewWidth) / size);
    // Preserve the GDAL 3.10 VRT's lower sample at the last 73 repeated centers.
    return index >= 1100 && index % 6 === 2 ? nearest - 1 : nearest;
  });
}

async function readReflectance(
  item: StacItem,
  band: 'blue' | 'nir',
  window: CogWindow,
  display: boolean,
  signal?: AbortSignal
): Promise<Reflectance> {
  const asset = getAsset(item, band);
  const calibration = asset['raster:bands']?.[0];
  const scale = calibration?.scale;
  const offset = calibration?.offset;
  if (
    typeof scale !== 'number' ||
    !Number.isFinite(scale) ||
    typeof offset !== 'number' ||
    !Number.isFinite(offset)
  ) {
    throw new Error(`${EARTH_SEARCH.name} ${asset.href}: missing reflectance scale or offset`);
  }
  const [left, top, right, bottom] = window;
  const factor = display ? 4 : 2;
  const source = await readAsset(
    item,
    band,
    [left * factor, top * factor, right * factor, bottom * factor],
    {
      overview: display ? 2 : 1,
      displayCache: display,
      signal
    }
  );
  if (source.width !== right - left || source.height !== bottom - top) {
    throw new Error(
      `${EARTH_SEARCH.name} ${asset.href}: unexpected reflectance overview dimensions`
    );
  }
  const reflectance = display
    ? new Float32Array(source.width * source.height)
    : new Float64Array(source.width * source.height);
  const values = source.bands[0];
  for (let index = 0; index < values.length; index++) {
    const value = values[index];
    reflectance[index] = value > 0 ? value * scale + offset : NaN;
  }
  return reflectance;
}

async function readMaskObservations(
  item: StacItem,
  window: CogWindow,
  display: boolean,
  signal?: AbortSignal
): Promise<MaskObservations> {
  const [left, top, right, bottom] = window;
  const sourceWindow: CogWindow = display ? [left * 2, top * 2, right * 2, bottom * 2] : window;
  const options = {overview: display ? 1 : 0, displayCache: display, signal};
  const [cloud, scene, nearInfrared] = await Promise.all([
    readAsset(item, 'cloud', sourceWindow, options),
    readAsset(item, 'scl', sourceWindow, options),
    readReflectance(item, 'nir', window, display, signal)
  ]);
  return {probability: cloud.bands[0], classification: scene.bands[0], nearInfrared};
}

async function rebuildMask(
  place: Place,
  window10m: CogWindow,
  size: number,
  display: boolean,
  signal?: AbortSignal
): Promise<RgbaImage> {
  const [target, prior] = await Promise.all([
    fetchStacItem(SENTINEL_C1_COLLECTION, place.target, {signal}),
    fetchStacItem(SENTINEL_C1_COLLECTION, place.prior, {signal})
  ]);
  const [left, top, right, bottom] = window10m;
  const cellMetres = display ? DISPLAY_MASK_CELL_METRES : TEST_MASK_CELL_METRES;
  const factor = cellMetres / 10;
  const padding = MASK_PADDING_METRES / cellMetres;
  const window: CogWindow = [
    left / factor - padding,
    top / factor - padding,
    right / factor + padding,
    bottom / factor + padding
  ];
  const width = window[2] - window[0];
  const height = window[3] - window[1];
  const readObservation = (item: StacItem) =>
    Promise.all([
      readMaskObservations(item, window, display, signal),
      readReflectance(item, 'blue', window, display, signal)
    ]);
  // Hold at most four COG range/decode queues at a time for the display mask.
  const [[observations, targetBlue], [priorObservations, priorBlue]] = display
    ? [await readObservation(target), await readObservation(prior)]
    : await Promise.all([readObservation(target), readObservation(prior)]);
  signal?.throwIfAborted();
  const priorClasses = classify(prior, priorObservations, width, height, cellMetres);
  const classes = classify(target, observations, width, height, cellMetres, {
    nearInfrared: priorObservations.nearInfrared,
    targetBlue,
    priorBlue
  });

  const pixels = new Uint8Array(size * size * 4);
  const sourceIndex = new Uint32Array(size);
  for (let index = 0; index < size; index++) {
    sourceIndex[index] = padding + Math.floor(((index + 0.5) * (right - left)) / size / factor);
  }
  let maskedPrior = 0;
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < size; column++) {
      const source = sourceIndex[row] * width + sourceIndex[column];
      const destination = (row * size + column) * 4;
      let classification = classes[source];
      if (classification === 255 && !display) {
        throw new Error(`${EARTH_SEARCH.name} ${itemUrl(target)}: target mask contains nodata`);
      }
      maskedPrior += Number(priorClasses[source] !== 0);
      if (
        display &&
        (classification === 255 ||
          priorClasses[source] !== 0 ||
          priorObservations.probability[source] >= CLOUD_PROBABILITY ||
          PRIOR_OBSCURING_CLASSES.has(priorObservations.classification[source]))
      )
        classification = UNAVAILABLE_REPAIR_CLASS;
      pixels[destination] = classification;
      pixels[destination + 1] = classification;
      pixels[destination + 2] = classification;
      pixels[destination + 3] = 255;
    }
  }
  if (!display && maskedPrior / (size * size) > 0.001) {
    throw new Error(`${EARTH_SEARCH.name} ${itemUrl(prior)}: prior exceeds 0.1% masked pixels`);
  }
  return {width: size, height: size, pixels};
}

function classify(
  item: StacItem,
  observations: MaskObservations,
  width: number,
  height: number,
  cellMetres: number,
  prior?: {nearInfrared: Reflectance; targetBlue: Reflectance; priorBlue: Reflectance}
): Uint8Array {
  const {probability, classification, nearInfrared} = observations;
  const cloud = Uint8Array.from(probability, value => Number(value >= CLOUD_PROBABILITY));
  if (prior) {
    const nearCloud = dilate(cloud, width, height, FRINGE_METRES / cellMetres);
    for (let index = 0; index < cloud.length; index++) {
      if (nearCloud[index] && prior.targetBlue[index] - prior.priorBlue[index] > BLUE_BRIGHTENING) {
        cloud[index] = 1;
      }
    }
  }

  const projected = projectCloud(item, cloud, width, height, cellMetres);
  const combined = new Uint8Array(cloud.length);
  for (let index = 0; index < cloud.length; index++) {
    const dark = prior
      ? nearInfrared[index] < DARK_NEAR_INFRARED_WITH_PRIOR &&
        nearInfrared[index] < SHADOW_NEAR_INFRARED_RATIO * prior.nearInfrared[index]
      : nearInfrared[index] < DARK_NEAR_INFRARED;
    combined[index] = Number(
      cloud[index] || (dark && classification[index] !== 6 && projected[index])
    );
  }

  const erosion = EROSION_METRES / cellMetres;
  const outsideCore = dilate(combined, width, height, erosion, 0);
  const core = new Uint8Array(cloud.length);
  const cloudCore = new Uint8Array(cloud.length);
  for (let row = erosion; row < height - erosion; row++) {
    for (let column = erosion; column < width - erosion; column++) {
      const index = row * width + column;
      core[index] = 1 - outsideCore[index];
      cloudCore[index] = core[index] & cloud[index];
    }
  }
  const dilation = DILATION_METRES / cellMetres;
  const final = dilate(core, width, height, dilation);
  const cloudFinal = dilate(cloudCore, width, height, dilation);
  for (let index = 0; index < final.length; index++) {
    final[index] =
      !classification[index] || Number.isNaN(nearInfrared[index])
        ? 255
        : cloudFinal[index]
          ? 1
          : final[index] * 2;
  }
  return final;
}

/** Dilate by a discrete Euclidean disk, using horizontal run endpoints for each disk row. */
function dilate(
  source: Uint8Array,
  width: number,
  height: number,
  radius: number,
  foreground = 1
): Uint8Array {
  const stride = width + 1;
  const ranges = new Int32Array(stride * height);
  const verticalRadius = Math.floor(radius);
  const extents = Array.from({length: verticalRadius + 1}, (_, offset) =>
    Math.floor(Math.sqrt(radius * radius - offset * offset))
  );
  forEachRun(source, width, foreground, (row, start, end) => {
    const firstRow = Math.max(0, row - verticalRadius);
    const lastRow = Math.min(height - 1, row + verticalRadius);
    for (let destination = firstRow; destination <= lastRow; destination++) {
      const extent = extents[Math.abs(destination - row)];
      ranges[destination * stride + Math.max(0, start - extent)]++;
      ranges[destination * stride + Math.min(width, end + extent)]--;
    }
  });
  return fillRanges(ranges, width, height);
}

function projectCloud(
  item: StacItem,
  cloud: Uint8Array,
  width: number,
  height: number,
  cellMetres: number
): Uint8Array {
  const azimuth = item.properties['view:sun_azimuth'];
  const elevation = item.properties['view:sun_elevation'];
  if (
    typeof azimuth !== 'number' ||
    !Number.isFinite(azimuth) ||
    typeof elevation !== 'number' ||
    !Number.isFinite(elevation) ||
    elevation <= 0 ||
    elevation > 90
  ) {
    throw new Error(`${EARTH_SEARCH.name} ${itemUrl(item)}: invalid sun angles`);
  }
  const radians = Math.PI / 180;
  const columnDirection = -Math.sin(azimuth * radians);
  const rowDirection = Math.cos(azimuth * radians);
  const steps = Math.floor(
    (MAX_CLOUD_HEIGHT_METRES * Math.tan((90 - elevation) * radians)) / cellMetres
  );
  const stride = width + 1;
  const ranges = new Int32Array(stride * height);
  const shifts: {
    left: number;
    right: number;
    top: number;
    bottom: number;
    column: number;
    row: number;
  }[] = [];
  for (let step = 0; step <= steps; step++) {
    const columnShift = step * columnDirection;
    const rowShift = step * rowDirection;
    // Inverse nearest-neighbour lookup with SciPy's constant boundary condition.
    const left = Math.max(0, Math.ceil(columnShift));
    const right = Math.min(width, Math.floor(width - 1 + columnShift) + 1);
    const top = Math.max(0, Math.ceil(rowShift));
    const bottom = Math.min(height, Math.floor(height - 1 + rowShift) + 1);
    if (left >= right || top >= bottom) break;
    shifts.push({
      left,
      right,
      top,
      bottom,
      column: -Math.floor(0.5 - columnShift),
      row: -Math.floor(0.5 - rowShift)
    });
  }
  forEachRun(cloud, width, 1, (row, start, end) => {
    for (const shift of shifts) {
      const destination = row + shift.row;
      if (destination < shift.top || destination >= shift.bottom) continue;
      const left = Math.max(shift.left, start + shift.column);
      const right = Math.min(shift.right, end + shift.column);
      if (left >= right) continue;
      ranges[destination * stride + left]++;
      ranges[destination * stride + right]--;
    }
  });
  return fillRanges(ranges, width, height);
}

function forEachRun(
  source: Uint8Array,
  width: number,
  foreground: number,
  visit: (row: number, start: number, end: number) => void
): void {
  for (let base = 0; base < source.length; base += width) {
    let column = 0;
    while (column < width) {
      const start = column;
      const value = source[base + column++];
      while (column < width && source[base + column] === value) column++;
      if (value === foreground) visit(base / width, start, column);
    }
  }
}

function fillRanges(ranges: Int32Array, width: number, height: number): Uint8Array {
  const result = new Uint8Array(width * height);
  for (let row = 0; row < height; row++) {
    let count = 0;
    for (let column = 0; column < width; column++) {
      count += ranges[row * (width + 1) + column];
      result[row * width + column] = Number(count > 0);
    }
  }
  return result;
}

export default rebuild;
