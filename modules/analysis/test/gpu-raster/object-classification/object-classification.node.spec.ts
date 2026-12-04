// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {readScikitLearnForestModel} from '../../../src/dataframe-analysis/forest-inference/index';
import {GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH} from '../../../src/raster-analysis/mask-polygons/index';
import {
  addRasterObjectClassificationRecipe,
  type GPURasterObjectClassificationRecipeProps,
  type GPURasterObjectClassificationRecipeResult
} from '../../../src/raster-analysis/object-classification/index';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  CELL_COUNT,
  EXPECTED_FEATURES,
  EXPECTED_PREDICTIONS,
  EXPECTED_REGIONS,
  EXPECTED_ROUTED_PREDICTIONS,
  EXPECTED_ROUTED_REGIONS,
  EXPECTED_SEGMENT_IDS,
  GRID,
  MISSING,
  SECOND_BAND_ABOVE_THRESHOLD,
  SECOND_BAND_WITH_MISSING_SEGMENT,
  SEGMENT_LABELS,
  SKLEARN_FOREST,
  computeObjectsOnCPU,
  makeObjectClassificationOutput
} from './object-classification-reference';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextId = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `fixture-${nextId++}`, format, length);
  const band = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', CELL_COUNT)}
  });
  const model = readScikitLearnForestModel(SKLEARN_FOREST);
  const props: GPURasterObjectClassificationRecipeProps = {
    id: 'object-test',
    grid: GRID,
    input: band('elevation'),
    markers: view('uint32', CELL_COUNT),
    bands: [band('first'), band('second')],
    forest: {
      model,
      nodes: view('uint32', model.nodes.length),
      trees: view('uint32', model.trees.length),
      leafValues: view('float32', model.leafValues.length),
      parameters: view('float32', model.parameters.length)
    },
    output: makeObjectClassificationOutput((_name, length, format) => view(format, length))
  };
  return {graph, props, view};
}

it('matches the hand-checked sparse IDs, calibrated features, classes, and connected regions', () => {
  const result = computeObjectsOnCPU(SEGMENT_LABELS, 4);
  expect(result.requiredCount).toBe(3);
  expect(result.ids).toEqual(EXPECTED_SEGMENT_IDS);
  expect(result.features).toEqual(EXPECTED_FEATURES);
  expect(result.predictions).toEqual(EXPECTED_PREDICTIONS);
  expect(result.regions).toEqual(EXPECTED_REGIONS);
  expect(result.classIds[7]).toBe(MISSING);
  expect(result.classIds[4]).toBe(0);

  const partial = computeObjectsOnCPU(SEGMENT_LABELS, 2);
  expect(partial.requiredCount).toBe(3);
  expect(partial.ids).toEqual([7, 16777216]);
  expect(partial.features).toEqual(EXPECTED_FEATURES.slice(0, 2));
  expect(partial.regions).toEqual(EXPECTED_REGIONS.slice(1));

  const missing = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
    secondBandValidity: SECOND_BAND_WITH_MISSING_SEGMENT
  });
  expect(missing.predictions).toEqual(EXPECTED_ROUTED_PREDICTIONS);
  expect(missing.regions).toEqual(EXPECTED_ROUTED_REGIONS);
  const aboveThreshold = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
    secondBand: SECOND_BAND_ABOVE_THRESHOLD
  });
  expect(aboveThreshold.predictions).toEqual(EXPECTED_ROUTED_PREDICTIONS);
  expect(aboveThreshold.regions).toEqual(EXPECTED_ROUTED_REGIONS);

  const invalid = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
    secondBandValidity: SECOND_BAND_WITH_MISSING_SEGMENT,
    routeMissing: false
  });
  expect(invalid.predictions).toEqual([NaN, 0, 1]);
  expect(invalid.regions[1]).toEqual({classId: 0, sourceRow: 5, cells: [5, 11, 17]});
});

it('refuses incompatible recipe sizes, model types, views and aliases during declaration', () => {
  const {graph, props, view} = createFixture();
  const {output, forest} = props;
  const declare = (overrides: Partial<GPURasterObjectClassificationRecipeProps>) =>
    addRasterObjectClassificationRecipe(graph, {...props, ...overrides});
  expect(() => declare({grid: {...GRID, width: 0}})).toThrow(
    /^object-test grid dimensions must be positive integers/
  );
  expect(() => declare({grid: {...GRID, width: 262145, height: 1}})).toThrow(
    /^object-test grid cell count must be at most 262144/
  );
  expect(() => declare({grid: {...GRID, affine: undefined as never}})).toThrow(
    /^object-test grid.affine must be six finite values/
  );
  expect(() => declare({bands: undefined as never})).toThrow(
    /^object-test bands must be an array of raster bands/
  );
  expect(() => declare({bands: []})).toThrow(
    /^object-test bands.length must be an integer in \[1, 16\]/
  );
  expect(() => declare({bands: Array.from({length: 17}, () => props.bands[0])})).toThrow(
    /^object-test bands.length must be an integer in \[1, 16\]/
  );
  expect(() =>
    declare({forest: {...forest, model: {...forest.model, task: 'regression'}}})
  ).toThrow(/^object-test forest.model.task must be classification/);
  expect(() => declare({bands: props.bands.slice(0, 1)})).toThrow(
    /^object-test forest.model.featureCount must equal bands.length \+ 2 \(3\)/
  );
  expect(() => declare({bands: [undefined as never, props.bands[1]]})).toThrow(
    /^object-test bands\[0\].storage.kind must be buffer or texture/
  );
  expect(() => declare({forest: {...forest, model: undefined as never}})).toThrow(
    /^object-test forest.model must be a classification forest shape/
  );
  expect(() => declare({output: undefined as never})).toThrow(
    /^object-test output must provide caller-owned raster, segment and polygon views/
  );
  expect(() => declare({output: {...output, status: undefined as never}})).toThrow(
    /^object-test output.status must provide watershed, segments, classification and complete views/
  );
  expect(() =>
    declare({output: {...output, status: {...output.status, segments: undefined as never}}})
  ).toThrow(/^object-test output.status.segments must provide named uint32 scalar views/);
  expect(() => declare({output: {...output, polygons: undefined as never}})).toThrow(
    /^object-test output.polygons must be a caller-owned polygon port/
  );
  expect(() =>
    declare({output: {...output, polygons: {...output.polygons, status: undefined as never}}})
  ).toThrow(/^object-test output.polygons.status must provide named uint32 scalar views/);
  expect(() => declare({output: {...output, segmentIds: view('uint32', CELL_COUNT + 1)}})).toThrow(
    /^object-test output.segmentIds.length must be an integer in \[1, 24\]/
  );
  expect(() => declare({output: {...output, classIds: view('uint32', CELL_COUNT - 1)}})).toThrow(
    /^object-test output.classIds must have 24 rows/
  );
  expect(() => declare({output: {...output, features: view('float32', 12)}})).toThrow(
    /^object-test output.features must have 16 rows/
  );
  expect(() =>
    declare({output: {...output, status: {...output.status, complete: view('uint32', 2)}}})
  ).toThrow(/^object-test output.status.complete must have 1 rows?/);
  expect(() => declare({output: {...output, classIds: output.segmentLabels}})).toThrow(
    /^object-test .*logical.*ranges must not overlap/
  );
  expect(() => declare({output: {...output, classIds: props.markers}})).toThrow(
    /^object-test outputs must not share buffers with inputs/
  );
  expect(() => declare({watershed: {maximumSteps: 0}})).toThrow(
    /^object-test-internal-watershed maximumSteps must be a positive integer/
  );
  expect(() => declare({localOrigin: [1e10, 1e10]})).toThrow(
    /^object-test grid.affine relative to localOrigin must be finite and resolve cell edges/
  );
  expect(() => declare({polygonParameters: view('float32', 1)})).toThrow(
    `object-test polygonParameters must have ${GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH} rows`
  );
  expect(() =>
    declare({
      localOrigin: [10, 20],
      polygonParameters: view('float32', GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH)
    })
  ).toThrow(/^object-test polygonParameters and localOrigin are mutually exclusive/);
  expect(() => declare({})).not.toThrow();
});

it('rejects equal-area transposed textures and short masked feature buffers', () => {
  const {graph, props, view} = createFixture();
  const texture = graph.createTransientTexture({
    id: 'transposed',
    width: GRID.height,
    height: GRID.width,
    format: 'r32float',
    usage: Texture.SAMPLE
  });
  expect(() =>
    addRasterObjectClassificationRecipe(graph, {
      ...props,
      bands: [
        {
          id: 'transposed',
          format: 'float32',
          storage: {kind: 'texture', view: graph.createTextureView(texture)}
        },
        props.bands[1]
      ]
    })
  ).toThrow(/^object-test bands\[0\] transposed texture extent must match the raster grid/);
  for (const [valueCount, validityCount, message] of [
    [CELL_COUNT - 1, CELL_COUNT, 'values must contain exactly one sample per pixel'],
    [CELL_COUNT, CELL_COUNT - 1, 'validity must contain exactly one flag per pixel']
  ] as const) {
    expect(() =>
      addRasterObjectClassificationRecipe(graph, {
        ...props,
        bands: [
          {
            id: 'masked',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', valueCount)},
            validity: view('uint32', validityCount)
          },
          props.bands[1]
        ]
      })
    ).toThrow(`object-test bands[0] masked ${message}`);
  }
});

it('rejects shared gather and completion read/write buffers even at disjoint aligned offsets', () => {
  const {graph, props, view} = createFixture();
  const {output} = props;
  const gatherBuffer = view('uint32', 64 + CELL_COUNT).buffer;
  const segmentPredictions = graph.createDataView(gatherBuffer, {
    format: 'float32',
    length: output.segmentIds.length
  });
  const classIds = graph.createDataView(gatherBuffer, {
    format: 'uint32',
    length: CELL_COUNT,
    byteOffset: 256
  });
  expect(() =>
    addRasterObjectClassificationRecipe(graph, {
      ...props,
      output: {...output, segmentPredictions, classIds}
    })
  ).toThrow(/^object-test classIds must not share a buffer with read-only segmentPredictions/);

  const writableBuffer = view('uint32', CELL_COUNT * 2).buffer;
  const classRaster = graph.createDataView(writableBuffer, {format: 'uint32', length: CELL_COUNT});
  const validity = graph.createDataView(writableBuffer, {
    format: 'uint32',
    length: CELL_COUNT,
    byteOffset: CELL_COUNT * 4
  });
  expect(() =>
    addRasterObjectClassificationRecipe(graph, {
      ...props,
      output: {...output, classIds: classRaster, validity}
    })
  ).toThrow(/^object-test .*aligned binding byte ranges must not overlap/);

  const completionBuffer = view('uint32', 65).buffer;
  const converged = graph.createDataView(completionBuffer, {format: 'uint32', length: 1});
  const complete = graph.createDataView(completionBuffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  expect(() =>
    addRasterObjectClassificationRecipe(graph, {
      ...props,
      output: {
        ...output,
        status: {...output.status, complete, watershed: {...output.status.watershed, converged}}
      }
    })
  ).toThrow(
    /^object-test status.complete must not share a buffer with read-only status.watershed.converged/
  );
});

it('accepts adjacent status words that are only read together', () => {
  const {graph, props, view} = createFixture();
  const {output} = props;
  const statusBuffer = view('uint32', 2).buffer;
  const converged = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
  const invalidCount = graph.createDataView(statusBuffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const result = addRasterObjectClassificationRecipe(graph, {
    ...props,
    output: {
      ...output,
      status: {
        ...output.status,
        watershed: {...output.status.watershed, converged},
        classification: {invalidCount}
      }
    }
  });
  expect(result.outputs.status.watershed.converged).toBe(converged);
  expect(result.outputs.status.classification.invalidCount).toBe(invalidCount);
});

it.each([
  'scikit-image',
  'minimum-spanning-forest'
] as const)('declares one sort-and-scan mapping and stays within the node estimate for %s', method => {
  const {graph, props} = createFixture();
  let result: GPURasterObjectClassificationRecipeResult | undefined;
  const nodes = captureGraphCommandNodes(graph, () => {
    result = addRasterObjectClassificationRecipe(graph, {...props, watershed: {method}});
  });
  expect(result?.outputs.features).toBe(props.output.features);
  expect(result?.intermediates.segmentRows.length).toBe(CELL_COUNT);
  expect(result?.status.stages.map(({stage}) => stage)).toEqual([
    'watershed',
    'segment-rows',
    'features',
    'classification',
    'polygonization',
    'object-classification'
  ]);
  expect(nodes.length).toBeLessThanOrEqual(result!.estimatedCommandNodeCount);
  const match = (suffix: string) =>
    nodes.filter(node => node.id === `object-test-internal-${suffix}`);
  expect(match('mapping-sort-inputs')).toHaveLength(1);
  expect(match('mapping-run-heads')).toHaveLength(1);
  const kernels = recordComputePipelines([
    ...match('mapping-scatter'),
    ...match('shape-features'),
    ...match('class-raster-gather')
  ]);
  expect(kernels).toHaveLength(3);
  for (const {source} of kernels) expect(() => new WgslReflect(source)).not.toThrow();
  expect(kernels[0].source).toContain('row = denseLabel - 1u');
  expect(kernels[0].source).toContain('segmentRows[segmentRowsOffset + cell] = row');
  expect(kernels[1].source).toContain('featuresOffset + 12u + index');
  expect(kernels[2].source).toContain('row != 0xffffffffu && segmentValidity');
});
