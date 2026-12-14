// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
import {expect, it, vi} from 'vitest';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  addContourBoxplotVectorRecipe,
  type GPUContourBoxplotVectorRecipeProps,
  type GPUContourBoxplotVectorRecipeResult
} from '../../../src/raster-analysis/contour-boxplot/contour-boxplot-vector-recipe';
import {GPUContourBoxplot} from '../../../src/raster-analysis/contour-boxplot/gpu-contour-boxplot';
import {
  materializeGPURasterMaskPolygonsGeoArrow,
  type GPURasterMaskPolygonsOutput
} from '../../../src/raster-analysis/mask-polygons/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {computeContourBoxplot, contourGrid, contourOutput} from './contour-boxplot-oracle';
import {
  computeVectorMasks,
  createPolygonDestination,
  getMaskComponents,
  nonNestedVectorScene,
  rasterizePolygonCenters,
  VECTOR_BANDS,
  vectorScene
} from './contour-boxplot-vector-oracle';

const ID = 'vector-boxplot-test';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `fixture-${sequence++}`, format, length);
  const polygon = () => createPolygonDestination(view, 3, 5, 25);
  const props = {
    id: ID,
    grid: contourGrid(3, 2),
    input: contourOutput(view, 6, 6),
    output: {
      median: polygon(),
      centralLower: polygon(),
      centralUpper: polygon(),
      nonOutlierLower: polygon(),
      nonOutlierUpper: polygon(),
      centralRegion: polygon(),
      nonOutlierEnvelope: polygon()
    }
  } satisfies GPUContourBoxplotVectorRecipeProps;
  const reject = (
    changes: Partial<typeof props> & Pick<GPUContourBoxplotVectorRecipeProps, 'localOrigin'>,
    message: RegExp
  ) => expect(() => addContourBoxplotVectorRecipe(graph, {...props, ...changes})).toThrow(message);
  return {device, graph, view, props, reject};
}

it('validates vector placement, the boxplot ports and common support at declaration', () => {
  const {device, view, props, reject} = createFixture();
  try {
    reject({grid: null as never}, /^vector-boxplot-test grid must describe the boxplot raster/);
    reject(
      {grid: undefined as never},
      /^vector-boxplot-test grid must describe the boxplot raster/
    );
    reject(
      {grid: {...props.grid, affine: [1] as never}},
      /^vector-boxplot-test grid\.affine must contain six finite values/
    );
    reject(
      {grid: {...props.grid, width: 0}},
      /^vector-boxplot-test grid dimensions must be positive integers/
    );
    reject(
      {grid: {...props.grid, width: 65537, height: 1}},
      /^vector-boxplot-test grid cell count must be at most 65536/
    );
    reject(
      {grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}},
      /^vector-boxplot-test grid\.affine must be invertible/
    );
    reject(
      {localOrigin: [0, NaN]},
      /^vector-boxplot-test localOrigin must contain two finite coordinates/
    );
    reject(
      {grid: {...props.grid, affine: [1, 0, 1e12, 0, 1, -1e12]}, localOrigin: [0, 0]},
      /^vector-boxplot-test grid\.affine relative to localOrigin must be finite and resolve cell edges/
    );
    reject({input: null as never}, /^vector-boxplot-test input must be a GPUContourBoxplot or/);
    reject(
      {input: {...props.input, topology: null as never}},
      /^vector-boxplot-test input\.topology must contain the boxplot topology/
    );
    reject(
      {input: {...props.input, status: null as never}},
      /^vector-boxplot-test input\.status must contain boxplot status views/
    );
    reject(
      {input: {...props.input, medianMember: view('float32', 1) as never}},
      /^vector-boxplot-test input\.medianMember must be packed, uint32-aligned uint32/
    );
    reject(
      {input: {...props.input, status: {...props.input.status, validCount: view('uint32', 2)}}},
      /^vector-boxplot-test input\.status\.validCount must have 1 rows/
    );
    reject(
      {
        input: {
          ...props.input,
          status: {...props.input.status, complete: view('float32', 1) as never}
        }
      },
      /^vector-boxplot-test input\.status\.complete must be packed, uint32-aligned uint32/
    );
    reject(
      {input: {...props.input, centralUpper: view('uint32', 5)}},
      /^vector-boxplot-test-centralUpper input\.storage\.values must have 6 rows/
    );
    reject(
      {input: {...props.input, validity: view('float32', 6) as never}},
      /^vector-boxplot-test input\.validity must be packed, uint32-aligned uint32/
    );
    reject(
      {input: {...props.input, validity: undefined as never}},
      /^vector-boxplot-test input\.validity must be one packed view/
    );
  } finally {
    device.destroy();
  }
});

it('uses the producer lattice and rejects same-sized grids with conflicting placement or CRS', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const originalGrid = {
      ...props.grid,
      coordinateReferenceSystem: {
        authority: 'EPSG:3857',
        projectionJson: {name: 'projected grid', axes: [{unit: 'metre'}]}
      }
    };
    const input = new GPUContourBoxplot({
      grid: originalGrid,
      members: Array.from({length: 3}, (_, index) => ({
        id: `lattice-member-${index}`,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: view('float32', 6)}
      })),
      parameters: view('float32', 2),
      output: contourOutput(view, 3, 6)
    });
    graph.add(input);
    const rejectGrid = (grid: typeof props.grid, message: RegExp) =>
      expect(() => addContourBoxplotVectorRecipe(graph, {...props, grid, input})).toThrow(message);
    rejectGrid(
      {...originalGrid, width: 2, height: 3},
      /^vector-boxplot-test grid dimensions must match the source GPUContourBoxplot/
    );
    rejectGrid(
      {...originalGrid, affine: [3, 1, 125, 0.5, -2, 40]},
      /^vector-boxplot-test grid\.affine must match the source GPUContourBoxplot/
    );
    rejectGrid(
      {...originalGrid, pixelInterpretation: 'point'},
      /^vector-boxplot-test grid\.pixelInterpretation must match the source GPUContourBoxplot/
    );
    for (const coordinateReferenceSystem of [
      undefined,
      {...originalGrid.coordinateReferenceSystem, authority: 'EPSG:32610'},
      {...originalGrid.coordinateReferenceSystem, wellKnownText: 'different WKT'},
      {
        ...originalGrid.coordinateReferenceSystem,
        projectionJson: {name: 'projected grid', axes: [{unit: 'foot'}]}
      }
    ]) {
      rejectGrid(
        {...originalGrid, coordinateReferenceSystem},
        /^vector-boxplot-test grid\.coordinateReferenceSystem must match the source GPUContourBoxplot/
      );
    }

    const expectedGrid = {
      ...originalGrid,
      coordinateReferenceSystem: {
        authority: 'EPSG:3857',
        projectionJson: {axes: [{unit: 'metre'}], name: 'projected grid'}
      }
    };
    originalGrid.width = 2;
    originalGrid.height = 3;
    originalGrid.affine = [1, 0, 0, 0, 1, 0];
    originalGrid.coordinateReferenceSystem.projectionJson.axes[0].unit = 'foot';
    const {id, output} = props;
    const recipe = addContourBoxplotVectorRecipe(graph, {id, input, output});
    expect(recipe.grid).toEqual(expectedGrid);
    expect(recipe.localOrigin).toEqual([25, 40]);
    const matchingOutput = {
      median: createPolygonDestination(view, 3, 5, 25),
      centralLower: createPolygonDestination(view, 3, 5, 25),
      centralUpper: createPolygonDestination(view, 3, 5, 25),
      nonOutlierLower: createPolygonDestination(view, 3, 5, 25),
      nonOutlierUpper: createPolygonDestination(view, 3, 5, 25)
    };
    const matchingRecipe = addContourBoxplotVectorRecipe(graph, {
      id: `${id}-matching-grid`,
      grid: expectedGrid,
      input,
      output: matchingOutput
    });
    expect(matchingRecipe.grid).toEqual(expectedGrid);
  } finally {
    device.destroy();
  }
});

it('keeps unrelated graph resources at the recipe placement and mask labels', () => {
  const {device, graph, props} = createFixture();
  const addCopyPass = vi.spyOn(graph, 'addCopyPass');
  try {
    const occupied = [
      `${ID}-polygon-placement`,
      `${ID}-centralRegion-mask`,
      `${ID}-centralRegion-mask-1`,
      `${ID}-nonOutlierEnvelope-mask`
    ].map(id => createTransientView(graph, id, 'uint32', 1));
    const recipe = addContourBoxplotVectorRecipe(graph, props);
    expect(addCopyPass).toHaveBeenCalledWith(
      expect.objectContaining({id: `${ID}-polygon-placement-1-upload`})
    );
    expect(recipe.status.stages.map(stage => stage.stage)).toEqual(['boxplot', ...VECTOR_BANDS]);
    for (const view of occupied) {
      const preserved = graph.createDataView(view.buffer, {format: 'uint32', length: 1});
      expect(preserved.buffer).toBe(view.buffer);
    }
  } finally {
    addCopyPass.mockRestore();
    device.destroy();
  }
});

it('refuses malformed polygon destinations and aliases to any existing raster words', () => {
  const {device, view, props, reject} = createFixture();
  const {output} = props;
  const rejectMedian = (changes: Partial<GPURasterMaskPolygonsOutput>, message: RegExp) =>
    reject({output: {...output, median: {...output.median, ...changes}}}, message);
  try {
    reject({output: null as never}, /^vector-boxplot-test output must contain the five polygon/);
    reject(
      {output: {...output, centralLower: undefined as never}},
      /^vector-boxplot-test output\.centralLower must be a polygon port/
    );
    reject(
      {output: {...output, centralRegion: null as never}},
      /^vector-boxplot-test output\.centralRegion must be a polygon port/
    );
    rejectMedian(
      {status: null as never},
      /^vector-boxplot-test output\.median\.status must contain the eight named/
    );
    rejectMedian(
      {positions: view('float32', 25) as never},
      /^vector-boxplot-test-median output\.positions must be packed, uint32-aligned float32x2/
    );
    rejectMedian(
      {polygonArea: view('float32', 2)},
      /^vector-boxplot-test-median output\.polygonArea must have at least 3 rows/
    );
    rejectMedian(
      {status: {...output.median.status, requiredCount: view('uint32', 2)}},
      /^vector-boxplot-test-median output\.status\.requiredCount must contain one uint32 row/
    );
    rejectMedian(
      {status: {...output.median.status, converged: view('uint32', 1)} as never},
      /^vector-boxplot-test output\.median\.status\.converged has no writer/
    );
    rejectMedian(
      {polygonArea: props.input.depth},
      /^vector-boxplot-test outputs must not share buffers with inputs: output\.median\.polygonArea conflicts with input\.depth/
    );
    rejectMedian(
      {sourceFeatureRows: props.input.centralUpper},
      /^vector-boxplot-test outputs must not share buffers with inputs: output\.median\.sourceFeatureRows conflicts with input\.centralUpper/
    );
    rejectMedian(
      {sourceFeatureRows: output.centralLower.sourceFeatureRows},
      /^vector-boxplot-test .*output\.median\.sourceFeatureRows.*output\.centralLower\.sourceFeatureRows.*logical byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it('refuses aliases to producer parameters, member values and validity before graph execution', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const grid = {...contourGrid(2, 1), affine: [1, 0, 0, 0, 1, 0] as const};
    const parameters = view('float32', 2);
    const members = Array.from({length: 3}, (_, index) => ({
      id: `replay-member-${index}`,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 2)},
      validity: view('uint32', 2)
    }));
    const input = new GPUContourBoxplot({
      grid,
      members,
      parameters,
      output: contourOutput(view, 3, 2)
    });
    graph.add(input);
    const median = createPolygonDestination(view, 1, 1, 5);
    const rejects = (override: Partial<GPURasterMaskPolygonsOutput>, message: RegExp) =>
      expect(() =>
        addContourBoxplotVectorRecipe(graph, {
          ...props,
          grid,
          input,
          output: {...props.output, median: {...median, ...override}}
        })
      ).toThrow(message);
    rejects(
      {polygonArea: parameters},
      /^vector-boxplot-test outputs must not share buffers with inputs: output\.median\.polygonArea conflicts with source\.parameters/
    );
    rejects(
      {polygonArea: members[0].storage.values},
      /output\.median\.polygonArea conflicts with source\.members\[0\]\.storage\.values/
    );
    rejects(
      {sourceFeatureRows: members[2].validity},
      /output\.median\.sourceFeatureRows conflicts with source\.members\[2\]\.validity/
    );
  } finally {
    device.destroy();
  }
});

it('declares one bounded polygonizer per band and publishes borrowed lineage views', () => {
  const {device, graph, props, view} = createFixture();
  try {
    const medianMember = props.input.medianMember;
    const localOrigin: [number, number] = [25, 40];
    let result: GPUContourBoxplotVectorRecipeResult | undefined;
    const nodes = captureGraphCommandNodes(graph, () => {
      result = addContourBoxplotVectorRecipe(graph, {...props, localOrigin});
    });
    props.input.medianMember = view('uint32', 1);
    props.grid.width = 30;
    localOrigin[0] = -100;
    expect(result?.grid.width).toBe(3);
    expect(result?.localOrigin).toEqual([25, 40]);
    expect(result?.outputs.validity).toBe(props.input.validity);
    expect(result?.outputs.validCount).toBe(props.input.status.validCount);
    expect(result?.outputs.medianMember).toBe(medianMember);
    expect(result?.status.stages.map(stage => stage.stage)).toEqual(['boxplot', ...VECTOR_BANDS]);
    const sourceStatus = result?.status.stages[0].status;
    expect(sourceStatus?.complete).toBe(props.input.status.complete);
    expect(sourceStatus?.converged).toBe(props.input.status.converged);
    expect(sourceStatus?.iterationCount).toBe(props.input.status.iterationCount);
    expect(sourceStatus?.iterationLimitReached).toBe(props.input.status.iterationLimitReached);
    expect(result?.outputs.polygons.nonOutlierUpper.positions).toBe(
      props.output.nonOutlierUpper.positions
    );
    expect(nodes.length).toBeGreaterThan(0);
    expect(nodes.length).toBeLessThanOrEqual(result!.estimatedCommandNodeCount);
    const differences = result!.contributors.filter(contributor => contributor instanceof GPUMask);
    expect(differences).toHaveLength(2);
    for (const [name, upper, lower] of [
      ['centralRegion', 'centralUpper', 'centralLower'],
      ['nonOutlierEnvelope', 'nonOutlierUpper', 'nonOutlierLower']
    ] as const) {
      const difference = differences.find(mask => mask.id === `${ID}-${name}-difference`);
      expect(difference?.operation).toBe('difference');
      expect(difference?.inputs[0]).toBe(props.input[upper]);
      expect(difference?.inputs[1]).toBe(props.input[lower]);
      const classify = nodes.find(node => node.id === `${ID}-${name}-classify`);
      expect(
        classify?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === difference?.output &&
            resource.usage === 'storage-read'
        )
      ).toBe(true);
    }
  } finally {
    device.destroy();
  }
});

it('distinguishes the nested bands, a true hole and diagonal contacts in the CPU reference', () => {
  const scene = vectorScene();
  const grid = {...contourGrid(scene.width, scene.height), affine: [1, 0, 25, 0, 1, 40] as const};
  const result = computeVectorMasks(computeContourBoxplot(scene, {isovalue: 0}));
  expect(result.depth).toEqual([0, 0.4, 0.6, 0.6, 0.4, 0]);
  expect(result.outliers).toEqual([1, 0, 0, 0, 0, 1]);
  expect(result.medianMember).toBe(2);
  expect(result.validCount).toBe(53);
  expect(result.median[20]).toBe(0);
  expect(result.validity[20]).toBe(1);
  expect(getMaskComponents(grid, result.centralRegion).map(cells => cells[0])).toEqual([8]);
  expect(getMaskComponents(grid, result.nonOutlierEnvelope).map(cells => cells[0])).toEqual([
    8, 16, 23
  ]);
  expect(getMaskComponents(grid, result.nonOutlierUpper).map(cells => cells[0])).toEqual([
    8, 10, 16
  ]);

  // Explicit 3 × 3 square minus its center, in the local affine frame.
  const donut = rasterizePolygonCenters(grid, [25, 40], {
    positions: [1, 1, 4, 1, 4, 4, 1, 4, 1, 1, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2],
    ringOffsets: [0, 5, 10],
    polygonOffsets: [0, 2]
  });
  expect(donut.flatMap((value, cell) => (value ? [cell] : []))).toEqual([
    10, 11, 12, 19, 21, 28, 29, 30
  ]);
});

it('keeps the median distinct from the central intersection for incomparable deepest regions', () => {
  const result = computeVectorMasks(computeContourBoxplot(nonNestedVectorScene(), {isovalue: 0}));
  expect(result.depth).toEqual([1 / 3, 1 / 3, 1 / 3, 1 / 3]);
  expect(result.medianMember).toBe(0);
  expect(result.median).toEqual([1, 1, 0]);
  expect(result.centralLower).toEqual([0, 1, 0]);
  expect(result.centralUpper).toEqual([1, 1, 1]);
  expect(result.centralRegion).toEqual([1, 0, 1]);
});

it('materializes valid local rings and refuses an absolute origin that collapses an edge', () => {
  const ring = {
    positions: Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1, 0, 0),
    ringOffsets: Uint32Array.of(0, 5),
    polygonOffsets: Uint32Array.of(0, 1),
    count: 1,
    ringCount: 1,
    vertexCount: 5
  };
  expect(materializeGPURasterMaskPolygonsGeoArrow(ring).numRows).toBe(1);
  expect(() => materializeGPURasterMaskPolygonsGeoArrow(ring, {localOrigin: [2 ** 53, 0]})).toThrow(
    /^materializeGPURasterMaskPolygonsGeoArrow localOrigin must preserve distinct edge endpoints/
  );
});
