// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_RASTER_COMPONENT_NO_LABEL} from '@luma-contributors/analysis/raster-analysis';
import {rasterResult, type RasterGrid} from '../raster-grid';
import type {ToolRun} from '../types';

/** Encode exact class identity independently of the class values' magnitude or precision. */
export function packPatchClasses(band: Float64Array) {
  const classes = new Map<number, number>();
  const cells = Uint32Array.from(band, value => {
    if (!Number.isFinite(value)) return GPU_RASTER_COMPONENT_NO_LABEL;
    let index = classes.get(value);
    if (index === undefined) {
      index = classes.size;
      classes.set(value, index);
    }
    return index;
  });
  return {cells, classCount: classes.size};
}

export function packPatchLabels(labels: Uint32Array) {
  return Uint32Array.from(labels, label =>
    label === GPU_RASTER_COMPONENT_NO_LABEL ? 0 : label + 1
  );
}

export function assemblePatches(
  input: ToolRun,
  grid: RasterGrid,
  labels: Uint32Array,
  patchClasses: Uint32Array,
  patchSizes: Uint32Array,
  areas: Float32Array,
  edges: Float32Array,
  classSizes: Uint32Array,
  contributors: readonly string[]
) {
  function copyBand(valueAt: (patch: number) => number) {
    return Float64Array.from(labels, label => (label ? valueAt(label - 1) : NaN));
  }
  return rasterResult(
    input,
    grid,
    'Landscape patches',
    'Patch cells',
    {
      'Patch ID': copyBand(patch => patch + 1),
      'Patch cells': copyBand(patch => patchSizes[patch]),
      'Patch km²': Float32Array.from(copyBand(patch => areas[patch] / 1e6)),
      'Patch edge km': Float32Array.from(copyBand(patch => edges[patch] / 1000)),
      'Patches in class': copyBand(patch => classSizes[patchClasses[patch]])
    },
    `${input.values['field']} · ${patchClasses.length} patches · ${classSizes.length} classes · WebGPU (${contributors.join(', ')})`,
    'Ember'
  );
}
