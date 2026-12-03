// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {LoadedDataset, LoadedRaster} from '../../data/catalog';
import {UNAVAILABLE_REPAIR_CLASS} from '../../data/remote/recipes/sentinel-cloud-repair';
import {importGraphBuffer} from '../../engine/graph-buffers';
import {SpatialAnalysisRasterLayer} from '../../engine/layers';
import {SpatialAnalysisResources} from '../../engine/resources';
import type {SceneContext, SceneInstance} from '../scene';
import {
  FRONTIER_RESIDUAL_PARAMETER_LENGTH,
  FrontierResidualDiffusion,
  getFrontierResidualDiffusionParameterValues
} from './frontier-neural';
import {prepareCloudRepairStyle, type CloudRepairStyle} from './cloud-repair-style';
import {clamp} from '@math.gl/core/matrix';

export type CloudRepairPlace = 'pilbara' | 'plateau';
export type CloudRepairDisplay = 'cloudy' | 'diffusion' | 'naive' | 'prior';

/** Live controls of the temporal cloud-repair field. */
export type ResidualRepairOptions = {
  place: CloudRepairPlace;
  display: CloudRepairDisplay;
  play: boolean;
  stepScale: number;
  opacity: number;
};

type PlaceRasters = {
  title: string;
  targetDate: string;
  priorDate: string;
  target: LoadedRaster;
  prior: LoadedRaster;
  mask: LoadedRaster;
};

type PreparedPlace = PlaceRasters & {
  origin: [number, number];
  bounds: [number, number, number, number];
  state: Float32Array;
  priorValues: Float32Array;
  cloudyDisplay: Uint32Array;
  diffusionDisplay: Uint32Array;
  naiveDisplay: Uint32Array;
  priorDisplay: Uint32Array;
  maskedPixels: number;
  cloudPixels: number;
  shadowPixels: number;
  unavailablePixels: number;
  guardedPixels: number;
  style: CloudRepairStyle;
};

const STEPS_PER_FRAME = 16;
const PLACE_TITLES = {
  pilbara: 'Hamersley Range, Pilbara',
  plateau: 'Colorado Plateau, Utah'
};
/** Mask class written by the dataset build for cloud; 2 is cloud shadow, 0 clear. */
const CLOUD_CLASS = 1;

function packRgba(red: number, green: number, blue: number, alpha: number): number {
  return (
    (Math.round(clamp(red, 0, 1) * 255) |
      (Math.round(clamp(green, 0, 1) * 255) << 8) |
      (Math.round(clamp(blue, 0, 1) * 255) << 16) |
      (alpha << 24)) >>>
    0
  );
}

function validatePlace(place: PlaceRasters): void {
  const {target, prior, mask} = place;
  if (target.encoding !== 'rgba8' || target.bands !== 4) {
    throw new Error(`${place.title} target is not an rgba8 raster`);
  }
  if (
    prior.encoding !== 'rgba8' ||
    prior.bands !== 4 ||
    prior.width !== target.width ||
    prior.height !== target.height
  ) {
    throw new Error(`${place.title} prior does not match its target`);
  }
  if (
    mask.encoding !== 'uint8-classes' ||
    mask.bands !== 1 ||
    target.width % mask.width !== 0 ||
    target.height % mask.height !== 0 ||
    mask.bounds.some((edge, index) => edge !== target.bounds[index]) ||
    prior.bounds.some((edge, index) => edge !== target.bounds[index])
  ) {
    throw new Error(`${place.title} cloud mask does not match its target`);
  }
}

/** Average the full display footprint onto the analysis grid, with aligned cell edges. */
function reduceImagery(raster: LoadedRaster, width: number, height: number): Uint8Array {
  const source = raster.values as Uint8Array<ArrayBuffer>;
  const columns = raster.width / width;
  const rows = raster.height / height;
  if (columns === 1 && rows === 1) return source;
  const reduced = new Uint8Array(width * height * 4);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const destination = (row * width + column) * 4;
      let red = 0;
      let green = 0;
      let blue = 0;
      let coverage = 0;
      for (let rowOffset = 0; rowOffset < rows; rowOffset++) {
        for (let columnOffset = 0; columnOffset < columns; columnOffset++) {
          const index =
            ((row * rows + rowOffset) * raster.width + column * columns + columnOffset) * 4;
          const alpha = source[index + 3];
          red += source[index] * alpha;
          green += source[index + 1] * alpha;
          blue += source[index + 2] * alpha;
          coverage += alpha;
        }
      }
      if (coverage) {
        reduced[destination] = Math.round(red / coverage);
        reduced[destination + 1] = Math.round(green / coverage);
        reduced[destination + 2] = Math.round(blue / coverage);
        reduced[destination + 3] = Math.round(coverage / (rows * columns));
      }
    }
  }
  return reduced;
}

function getPackedImagery(raster: LoadedRaster): Uint32Array<ArrayBuffer> {
  const bytes = raster.values as Uint8Array<ArrayBuffer>;
  return new Uint32Array(bytes.buffer, bytes.byteOffset, raster.width * raster.height);
}

function preparePlace(dataset: LoadedDataset, place: PlaceRasters): PreparedPlace {
  validatePlace(place);
  const {target, prior, mask} = place;
  const {width, height} = mask;
  const cellCount = width * height;
  const after = reduceImagery(target, width, height);
  const before = reduceImagery(prior, width, height);
  const cloudMask = (mask.values as Uint8Array).slice();
  for (let cell = 0; cell < cellCount; cell++) {
    const alphaIndex = cell * 4 + 3;
    if (!(after[alphaIndex] && before[alphaIndex])) cloudMask[cell] = UNAVAILABLE_REPAIR_CLASS;
  }
  const {state, priorValues, repairMask, style} = prepareCloudRepairStyle(
    after,
    before,
    cloudMask,
    width,
    height,
    {
      unavailableClass: UNAVAILABLE_REPAIR_CLASS,
      cellSizeGroundM: mask.spec.cellSizeGroundM
    }
  );
  const cloudyDisplay = getPackedImagery(target);
  const diffusionDisplay = new Uint32Array(cellCount);
  const naiveDisplay = new Uint32Array(cellCount);
  const priorDisplay = getPackedImagery(prior);
  let maskedPixels = 0;
  let cloudPixels = 0;
  let shadowPixels = 0;
  let guardedPixels = 0;
  let unavailablePixels = 0;

  for (let cell = 0; cell < cellCount; cell++) {
    const pixelBase = cell * 4;
    const stateBase = cell * 4;
    const priorBase = cell * 3;
    const beforeRed = before[pixelBase] / 255;
    const beforeGreen = before[pixelBase + 1] / 255;
    const beforeBlue = before[pixelBase + 2] / 255;
    const afterRed = after[pixelBase] / 255;
    const afterGreen = after[pixelBase + 1] / 255;
    const afterBlue = after[pixelBase + 2] / 255;
    const unavailable = cloudMask[cell] === UNAVAILABLE_REPAIR_CLASS;
    const masked = !unavailable && repairMask[cell] !== 0;
    if (masked) maskedPixels++;
    if (unavailable) unavailablePixels++;
    else if (cloudMask[cell] === CLOUD_CLASS) cloudPixels++;
    else if (cloudMask[cell]) shadowPixels++;
    else if (masked) guardedPixels++;
    const alpha = after[pixelBase + 3];
    const observed = packRgba(afterRed, afterGreen, afterBlue, alpha);
    naiveDisplay[cell] = masked ? packRgba(beforeRed, beforeGreen, beforeBlue, alpha) : observed;
    diffusionDisplay[cell] = masked
      ? packRgba(
          priorValues[priorBase] + state[stateBase],
          priorValues[priorBase + 1] + state[stateBase + 1],
          priorValues[priorBase + 2] + state[stateBase + 2],
          alpha
        )
      : observed;
  }

  const [west, south, east, north] = target.bounds;
  const origin: [number, number] = [(west + east) / 2, (south + north) / 2];
  const projection = dataset.getDisplayProjection(origin);
  const [minX, minY] = projection.project(west, south);
  const [maxX, maxY] = projection.project(east, north);
  return {
    ...place,
    origin,
    bounds: [minX, minY, maxX, maxY],
    state,
    priorValues,
    cloudyDisplay,
    diffusionDisplay,
    naiveDisplay,
    priorDisplay,
    maskedPixels,
    cloudPixels,
    shadowPixels,
    guardedPixels,
    unavailablePixels,
    style
  };
}

/** Deterministic cellular residual diffusion over two Sentinel-2 cloud/clear pairs. */
export async function createResidualRepair(
  ctx: SceneContext<ResidualRepairOptions>
): Promise<SceneInstance<ResidualRepairOptions>> {
  const dataset = ctx.datasets.get('sentinel-cloud-repair');
  const pilbaraTarget = dataset.raster;
  if (!pilbaraTarget) throw new Error('sentinel-cloud-repair has no primary Pilbara target');
  const places = new Map<CloudRepairPlace, Promise<PreparedPlace>>();
  const loadPlace = (place: CloudRepairPlace): Promise<PreparedPlace> => {
    const cached = places.get(place);
    if (cached) return cached;
    const report = (ready: number) => {
      if (!ctx.signal.aborted && ctx.options.place === place) {
        ctx.setStatus(`Loading ${PLACE_TITLES[place]} (${ready} of 3 rasters ready)…`);
      }
    };
    const pending = (async () => {
      report(0);
      const target =
        place === 'pilbara' ? pilbaraTarget : await dataset.loadRaster('plateauTarget', ctx.signal);
      report(1);
      const prior = await dataset.loadRaster(`${place}Prior`, ctx.signal);
      report(2);
      const mask = await dataset.loadRaster(`${place}Mask`, ctx.signal);
      report(3);
      ctx.signal.throwIfAborted();
      return preparePlace(dataset, {
        title: PLACE_TITLES[place],
        targetDate: String(target.spec['date']),
        priorDate: String(prior.spec['date']),
        target,
        prior,
        mask
      });
    })();
    places.set(place, pending);
    void pending.catch(() => places.delete(place));
    return pending;
  };
  let activePlace = ctx.options.place;
  let active = await loadPlace(activePlace);
  const {width, height} = active.mask;
  const {width: displayWidth, height: displayHeight} = active.target;
  const cellCount = width * height;
  const {device} = ctx;
  const resources = new SpatialAnalysisResources(device, 'neural-growth');
  const upload = <T extends Float32Array | Uint32Array>(name: string, values: T) => {
    const buffer = resources.createBuffer(name, values.byteLength);
    buffer.write(values);
    return buffer;
  };
  const stateA = upload('state-a', active.state);
  const stateB = upload('state-b', active.state);
  const prior = upload('prior', active.priorValues);
  const cloudyDisplay = upload('cloudy-display', active.cloudyDisplay);
  const naiveDisplay = upload('naive-display', active.naiveDisplay);
  const referenceDisplay = upload('reference-display', active.priorDisplay);
  const display = upload('display', active.diffusionDisplay);
  const parameters = resources.createParameterBuffer(
    'parameters',
    'float32',
    FRONTIER_RESIDUAL_PARAMETER_LENGTH
  );
  const buildGraph = async (id: string, input: typeof stateA, output: typeof stateB) => {
    const graph = new GPUCommandGraph<void>(device, {id});
    graph.add(
      new FrontierResidualDiffusion({
        id,
        width,
        height,
        state: importGraphBuffer(graph, `${id}-state`, input, 'float32', cellCount * 4),
        parameters: parameters.importToGraph(graph),
        prior: importGraphBuffer(graph, `${id}-prior`, prior, 'float32', cellCount * 3),
        nextState: importGraphBuffer(graph, `${id}-next`, output, 'float32', cellCount * 4),
        display: importGraphBuffer(graph, `${id}-display`, display, 'uint32', cellCount),
        boundary: 'clamp'
      })
    );
    return resources.track(await graph.compileAsync());
  };
  const graphs = [
    await buildGraph('residual-repair-a', stateA, stateB),
    await buildGraph('residual-repair-b', stateB, stateA)
  ];
  let generation = 0;

  const updateReadouts = () => {
    ctx.setReadout('iterations', generation);
    const percent = (pixels: number) => `${((pixels / cellCount) * 100).toFixed(1)}%`;
    ctx.setReadout(
      'cloud',
      `${percent(active.maskedPixels)} (${percent(active.cloudPixels)} cloud · ${percent(active.shadowPixels)} shadow · ${percent(active.guardedPixels)} guard). ${percent(active.unavailablePixels)} lacks a reliable prior.`
    );
    ctx.setReadout(
      'style',
      `${active.style.sampleCount.toLocaleString()} clear pairs · RGB gains ${active.style.gain.map(value => value.toFixed(2)).join(' / ')}`
    );
    ctx.setReadout('image', `${active.title} · ${active.targetDate} / ${active.priorDate}`);
  };
  const reportReady = () =>
    ctx.setStatus(
      `Observations ${displayWidth} × ${displayHeight} at ${active.target.spec.cellSizeGroundM} m. Repair ${width} × ${height} at ${active.mask.spec.cellSizeGroundM} m over the same area.`
    );
  const reset = () => {
    stateA.write(active.state);
    stateB.write(active.state);
    display.write(active.diffusionDisplay);
    generation = 0;
    updateReadouts();
  };
  let selection = 0;
  const selectPlace = async (place: CloudRepairPlace) => {
    const requested = ++selection;
    if (place === activePlace) {
      reportReady();
      return;
    }
    const next = await loadPlace(place);
    if (requested !== selection || ctx.signal.aborted) return;
    if (
      next.mask.width !== width ||
      next.mask.height !== height ||
      next.target.width !== displayWidth ||
      next.target.height !== displayHeight
    ) {
      throw new Error('Cloud repair locations must share the declared image and analysis sizes');
    }
    activePlace = place;
    active = next;
    prior.write(active.priorValues);
    cloudyDisplay.write(active.cloudyDisplay);
    naiveDisplay.write(active.naiveDisplay);
    referenceDisplay.write(active.priorDisplay);
    reset();
    ctx.fitBounds(active.target.bounds, {transitionMs: 700, maxZoom: 12});
    reportReady();
    ctx.requestLayers();
  };

  ctx.setReadout('cells', cellCount);
  updateReadouts();
  ctx.fitBounds(active.target.bounds, {transitionMs: 0, maxZoom: 12});
  reportReady();

  return {
    getCompiledGraphs: () => graphs as CompiledGPUCommandGraph<never>[],
    encode(commandEncoder, frame) {
      if (!ctx.options.play || ctx.options.display !== 'diffusion') return;
      parameters.write(
        getFrontierResidualDiffusionParameterValues({
          stepScale: ctx.options.stepScale
        })
      );
      for (let step = 0; step < STEPS_PER_FRAME; step++) {
        graphs[generation & 1].encode(commandEncoder, {parameters: undefined});
        generation++;
      }
      if (frame.frameIndex % 15 === 0) ctx.setReadout('iterations', generation);
    },
    getLayers(): Layer[] {
      const observation = ctx.options.display === 'cloudy' || ctx.options.display === 'prior';
      const values =
        ctx.options.display === 'cloudy'
          ? cloudyDisplay
          : ctx.options.display === 'naive'
            ? naiveDisplay
            : ctx.options.display === 'prior'
              ? referenceDisplay
              : display;
      return [
        new SpatialAnalysisRasterLayer({
          id: 'residual-repair-field',
          coordinateOrigin: [active.origin[0], active.origin[1], 0],
          gridSize: observation ? [displayWidth, displayHeight] : [width, height],
          bounds: active.bounds,
          rowOrigin: 'north',
          values,
          valueFormat: 'uint32',
          colormap: 'rgba',
          color: [255, 255, 255, Math.round(ctx.options.opacity * 255)]
        })
      ];
    },
    setOption(id) {
      if (id === 'place') {
        const place = ctx.options.place;
        void selectPlace(place).catch(error => {
          if (ctx.signal.aborted || ctx.options.place !== place) return;
          ctx.setOptions({place: activePlace});
          ctx.setStatus(error instanceof Error ? error.message : String(error));
        });
      }
      if (id === 'display' || id === 'opacity') ctx.requestLayers();
    },
    onAction(id) {
      if (id === 'restart') reset();
    },
    onThemeChange() {
      ctx.requestLayers();
    },
    destroy() {
      resources.destroy();
    }
  };
}
