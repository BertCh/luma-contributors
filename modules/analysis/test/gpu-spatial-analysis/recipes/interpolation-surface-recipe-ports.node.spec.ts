// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, expectTypeOf, it, vi} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import type {GPURecipeStatusPort} from '../../../src/analysis-core/contracts/status';
import {addInterpolationDiagnosticsRecipe} from '../../../src/gpu-spatial-analysis/recipes/interpolation-diagnostics-recipe';
import {addSurfacePreparationRecipe} from '../../../src/gpu-spatial-analysis/recipes/surface-preparation-recipe';
import {GPU_KRIGING_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-interpolation/kriging-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [1, 0, 0, 0, -1, 2],
  pixelInterpretation: 'area'
};

function createRecipeGraph() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const computePasses = vi.spyOn(graph, 'addComputePass');
  const getResources = () => computePasses.mock.calls.flatMap(([node]) => node.resources);
  const getView = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const expectWriter = (view: GraphDataView, name: string) =>
    expect(
      getResources().some(
        resource =>
          resource &&
          'buffer' in resource &&
          resource.buffer === view &&
          (resource.usage === 'storage-write' || resource.usage === 'storage-read-write')
      ),
      name
    ).toBe(true);
  const expectStatusWriters = ({stages}: GPURecipeStatusPort) => {
    for (const {stage, status} of stages) {
      for (const [name, view] of Object.entries(status)) {
        expect(view?.format, `${stage}.${name}`).toBe('uint32');
        expect(view?.length, `${stage}.${name}`).toBe(1);
        if (view) expectWriter(view, `${stage}.${name}`);
      }
    }
  };
  const expectDestinations = <Outputs extends Record<string, GraphDataView>>(
    outputs: Outputs,
    destinations: Outputs
  ) => {
    for (const name in destinations) {
      expect(outputs[name], name).toBe(destinations[name]);
      expectWriter(destinations[name], name);
    }
  };
  return {device, graph, getView, expectWriter, expectStatusWriters, expectDestinations};
}

it.each([
  false,
  true
])('diagnostics exposes its grid and uses caller destinations (mask=%s)', masked => {
  const {device, graph, getView, expectDestinations, expectStatusWriters} = createRecipeGraph();
  try {
    const spatialContext: GPUSpatialContext | undefined = masked
      ? {coordinateSpace: 'planar', metric: 'native', units: 'meters'}
      : undefined;
    const output = {
      values: getView('values-destination', 'float32', 6),
      variance: getView('variance-destination', 'float32', 6),
      predictions: getView('predictions-destination', 'float32', 4),
      predictionVariance: getView('prediction-variance-destination', 'float32', 4),
      residuals: getView('residuals-destination', 'float32', 4),
      standardizedResiduals: getView('standardized-residuals-destination', 'float32', 4),
      validCount: getView('valid-count-destination', 'uint32', 1),
      standardizedCount: getView('standardized-count-destination', 'uint32', 1),
      bias: getView('bias-destination', 'float32', 1),
      meanAbsoluteError: getView('absolute-error-destination', 'float32', 1),
      rootMeanSquaredError: getView('root-error-destination', 'float32', 1)
    };
    const result = addInterpolationDiagnosticsRecipe(graph, {
      kriging: {
        positions: getView('positions', 'float32x2', 4),
        values: getView('observations', 'float32', 4),
        parameters: getView('parameters', 'float32', GPU_KRIGING_PARAMETER_LENGTH),
        mask: masked ? getView('mask', 'uint32', 4) : undefined,
        grid: GRID,
        spatialContext,
        indexGridSize: [2, 2],
        indexBounds: [0, 0, 3, 2],
        maximumNeighborCount: 4
      },
      output
    });
    expectTypeOf(result.intermediates).toEqualTypeOf<{
      grid: GPURasterMetadata;
      spatialContext: GPUSpatialContext | undefined;
    }>();
    expect(result.intermediates).toEqual({grid: GRID, spatialContext});
    expectDestinations(result.outputs, output);
    expect(result.status.stages.map(({stage}) => stage)).toEqual(['kriging', 'validation-summary']);
    const [kriging] = result.status.stages;
    expectTypeOf(kriging.status.unresolvedCount).toEqualTypeOf<GraphDataView<'uint32'>>();
    expect(Object.keys(kriging.status)).toEqual(['invalidCount', 'unresolvedCount']);
    expect(result.status.stages[1].status).toHaveProperty('invalidCount');
    expectStatusWriters(result.status);
  } finally {
    device.destroy();
  }
});

it.each([
  false,
  true
])('surface preparation exposes fill views and writes status (filter=%s)', filter => {
  const {device, graph, getView, expectWriter, expectDestinations, expectStatusWriters} =
    createRecipeGraph();
  try {
    const output = {
      values: getView('values-destination', 'float32', 6),
      validity: getView('validity-destination', 'uint32', 6),
      originalValidity: getView('original-validity-destination', 'uint32', 6),
      filled: getView('filled-destination', 'uint32', 6),
      filtered: getView('filtered-destination', 'uint32', 6),
      unresolvedCount: getView('unresolved-destination', 'uint32', 1)
    };
    const result = addSurfacePreparationRecipe(graph, {
      grid: GRID,
      input: {
        id: 'surface',
        format: 'float32',
        storage: {kind: 'buffer', values: getView('surface-values', 'float32', 6)}
      },
      maximumDistance: 1,
      filter: filter ? {radius: 1, quantile: 0.5} : undefined,
      output
    });
    expectTypeOf(result.intermediates).toEqualTypeOf<{
      fillValues: GraphDataView<'float32'>;
      fillValidity: GraphDataView<'uint32'>;
      grid: GPURasterMetadata;
    }>();
    expect(result.intermediates.grid).toEqual(GRID);
    for (const name of ['fillValues', 'fillValidity'] as const) {
      const view = result.intermediates[name];
      const destination = name === 'fillValues' ? output.values : output.validity;
      expect(view === destination, name).toBe(!filter);
      expectWriter(view, name);
    }
    expectDestinations(result.outputs, output);
    expect(result.band.storage.values).toBe(output.values);
    expect(result.band.validity).toBe(output.validity);
    expect(result.status.stages.map(({stage}) => stage)).toEqual([
      'fill-nodata',
      'prepared-surface'
    ]);
    expect(result.status.stages[0].status).toHaveProperty('invalidCount');
    expect(result.status.stages[1].status.invalidCount).toBe(output.unresolvedCount);
    expectStatusWriters(result.status);
  } finally {
    device.destroy();
  }
});
