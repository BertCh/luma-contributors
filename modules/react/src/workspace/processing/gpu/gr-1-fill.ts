// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUGraphDataView} from '@luma.gl/graph/api';
import {
  getGPUFocalStatisticsParameterValues,
  GPUFocalStatistics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getGPURasterConditionalParameterValues,
  GPURasterConditional
} from '@luma-contributors/analysis/raster-analysis';
import type {RasterGrid} from '../raster-grid';
import {fillResult} from '../raster-local';
import type {ToolRun} from '../types';
import {type BandPrecision, publishGridPrecision} from './gr-1-precision';
import type {createRasterStorage} from './raster-graph';
import type {ResidentRasterStep} from './resident-raster';

type Storage = ReturnType<typeof createRasterStorage>;
type FloatBand = GPUGraphDataView<'float32'>;
const MAXIMUM_FLOAT32 = Math.fround(3.4028234663852886e38);
export const FILL_CONTRIBUTORS = ['GPUFocalStatistics', 'GPURasterConditional'] as const;

/** Each pass reads the preceding surface and writes a separate band. */
export function buildFill(
  {graph, grid, cellCount, storage, parameters, temporary, prefix}: Storage,
  source: FloatBand,
  {passes, minimum}: Extract<ResidentRasterStep, {kind: 'fill'}>,
  publish: boolean,
  last: boolean,
  eligibility?: Uint32Array,
  signal?: AbortSignal
) {
  const surface =
    publish || last
      ? storage('surface', 'float32')
      : {view: temporary('surface'), buffer: undefined};
  const filled = publish ? storage('provenance', 'float32') : undefined;
  const mask = eligibility && storage('eligibility', 'uint32', eligibility).view;
  const windowSettings = parameters(
    'window',
    getGPUFocalStatisticsParameterValues({radius: 1, minimumCount: minimum})
  );
  const finiteSettings = parameters(
    'finite-settings',
    getGPURasterConditionalParameterValues({
      comparison: 'between',
      threshold: -MAXIMUM_FLOAT32,
      upperThreshold: MAXIMUM_FLOAT32
    })
  );
  const selectSettings = parameters(
    'select-settings',
    getGPURasterConditionalParameterValues({constantB: NaN})
  );
  let current = source;
  let provenance: FloatBand | undefined;
  for (let pass = 1; pass <= passes; pass++) {
    signal?.throwIfAborted();
    const valid = createTransientView(graph, prefix + 'valid-' + pass, 'uint32', cellCount);
    graph.add(
      new GPURasterConditional({
        id: prefix + 'check-' + pass,
        cellCount,
        conditionValues: current,
        parameters: finiteSettings,
        output: {values: temporary('validity-values-' + pass), conditionResult: valid}
      })
    );
    const mean = temporary('mean-' + pass);
    graph.add(
      new GPUFocalStatistics({
        id: prefix + 'window-' + pass,
        grid,
        values: current,
        maximumRadius: 1,
        parameters: windowSettings,
        output: {mean}
      })
    );
    // Excluded cells can never accept a mean, so they cannot become donors later.
    const candidate = mask ? temporary('candidate-' + pass) : mean;
    if (mask)
      graph.add(
        new GPURasterConditional({
          id: prefix + 'eligible-' + pass,
          cellCount,
          mask,
          a: mean,
          parameters: selectSettings,
          output: {values: candidate}
        })
      );
    const next = pass === passes ? surface.view : temporary('surface-' + pass);
    graph.add(
      new GPURasterConditional({
        id: prefix + 'fill-' + pass,
        cellCount,
        mask: valid,
        a: current,
        b: candidate,
        parameters: selectSettings,
        output: {values: next}
      })
    );
    if (filled) {
      const nextPass = pass === passes ? filled.view : temporary('provenance-' + pass);
      // The first pass with a value freezes both the surface and its pass number.
      // Still-missing cells carry a provisional pass number that publication discards.
      graph.add(
        new GPURasterConditional({
          id: prefix + 'record-' + pass,
          cellCount,
          mask: valid,
          a: provenance,
          parameters: parameters(
            'record-settings-' + pass,
            getGPURasterConditionalParameterValues({constantA: 0, constantB: pass})
          ),
          output: {values: nextPass}
        })
      );
      provenance = nextPass;
    }
    current = next;
  }
  return {surface, filled};
}

export function prepareFillResult(
  layout: RasterGrid,
  original: Float32Array | Float64Array,
  originalPrecision: BandPrecision,
  surface: Float32Array,
  provenance: Float32Array,
  passes: number
) {
  const band = new Float64Array(original.length).fill(NaN);
  const maximumPass = Math.fround(passes);
  const float32Cells: number[] = [];
  let hasDouble = false;
  let remaining = 0;
  const filled = Float64Array.from(original, (value, index) => {
    if (layout.rows[index] < 0) return NaN;
    if (Number.isFinite(value)) {
      band[index] = value;
      if (originalPrecision === true || originalPrecision?.has(index)) float32Cells.push(index);
      else hasDouble = true;
      return 0;
    }
    if (!Number.isFinite(surface[index])) {
      remaining++;
      return NaN;
    }
    const pass = provenance[index];
    if (!Number.isInteger(pass) || pass < 1 || pass > maximumPass)
      throw new Error('WebGPU returned an invalid fill pass.');
    band[index] = surface[index];
    float32Cells.push(index);
    return pass;
  });
  return {
    band,
    filled,
    remaining,
    float32Cells,
    allFloat32: !hasDouble && float32Cells.length > 0
  };
}

export function assembleFill(
  input: ToolRun,
  layout: RasterGrid,
  {band, filled, remaining, float32Cells, allFloat32}: ReturnType<typeof prepareFillResult>
) {
  const result = fillResult(input, layout, band, filled, remaining);
  result.source += ' · WebGPU (' + FILL_CONTRIBUTORS.join(', ') + ')';
  return publishGridPrecision(
    result,
    layout,
    ['Filled', 'Fill pass', 'Still missing'],
    allFloat32 ? ['Filled'] : [],
    input.layer,
    !allFloat32 && float32Cells.length > 0 ? {Filled: float32Cells} : undefined
  );
}
