// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  addPromptExtractionImageRecipe,
  addPromptExtractionRecipe,
  getGPUPromptExtractionParameterValues,
  type GPUPromptExtractionRecipeProps
} from '../../../src/raster-analysis/prompt-extraction/index';
import {
  createKernelAuditContext,
  getDeclaredNodes
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {createPromptExtractionRecipeProps} from './prompt-extraction-fixture';
import {
  createPromptExtractionTestOutput,
  PROMPT_TEST_GRID,
  PROMPT_TEST_MIXED,
  PROMPT_TEST_ORIGIN,
  thresholdPromptMasksOnCPU
} from './prompt-extraction-oracle';

it('packs both click labels and all four corners of a sheared, reflected area raster', () => {
  const grid = {
    width: 8,
    height: 6,
    affine: [2, 1, 100, 1, -3, 200],
    pixelInterpretation: 'area'
  } as const;
  // For box [108,192,112,196], col=(3*(X-100)+(Y-200))/7 and
  // row=((X-100)-2*(Y-200))/7. Each axis reaches its extremes at different corners.
  const words = getGPUPromptExtractionParameterValues(grid, {
    points: [
      {coordinates: [105, 192], label: 1},
      {coordinates: [107, 200], label: 0}
    ],
    box: [108, 192, 112, 196],
    threshold: -0.25
  });
  const floats = new Float32Array(words.buffer);
  expect(Array.from(floats.slice(0, 5))).toEqual([-0.25, 0.5, 2.5, 2.5, 0.5]);
  expect(Array.from(words.slice(5, 7))).toEqual([1, 0]);
  expect(Array.from(floats.slice(7, 11))).toEqual(
    Array.from(Float32Array.of(16 / 7 - 0.5, 16 / 7 - 0.5, 32 / 7 - 0.5, 4 - 0.5))
  );
  expect(words[11]).toBe(0);
});

it('requires actual box overlap and envelopes only the clipped polygon on a rotated grid', () => {
  const grid = {
    width: 4,
    height: 4,
    affine: [1, 1, 0, 1, -1, 0],
    pixelInterpretation: 'area'
  } as const;
  expect(() => getGPUPromptExtractionParameterValues(grid, {box: [-2, -4, -1, 4]})).toThrow(
    /prompt-extraction box must intersect the raster footprint with positive area/
  );
  expect(() => getGPUPromptExtractionParameterValues(grid, {box: [-2, -4, 0, 4]})).toThrow(
    /prompt-extraction box must intersect the raster footprint with positive area/
  );
  // In world XY the intersection is the triangle (0,0), (2,0), (2,2).
  const words = getGPUPromptExtractionParameterValues(grid, {box: [0, 0, 2, 4]});
  expect(Array.from(new Float32Array(words.buffer).slice(1, 5))).toEqual([0, 0, 1.5, 0.5]);
  expect(words[5]).toBe(1);
});

it('uses the original double-precision origin and observes the point and area footprint rules', () => {
  const packed = getGPUPromptExtractionParameterValues(PROMPT_TEST_GRID, PROMPT_TEST_MIXED);
  const floats = new Float32Array(packed.buffer);
  expect(Array.from(floats.slice(1, 5))).toEqual([8.5, 4.5, 2, 7]);
  expect(Array.from(packed.slice(5, 7))).toEqual([1, 0]);
  expect(Array.from(floats.slice(7, 11))).toEqual([2, 1, 16, 9]);
  expect(packed[11]).toBe(0);

  const grid = {width: 2, height: 3, affine: [1, 0, 0, 0, 1, 0]} as const;
  const pointWords = getGPUPromptExtractionParameterValues(
    {...grid, pixelInterpretation: 'point'},
    {
      points: [{coordinates: [0, 0], label: 1}],
      box: [-1, -1, 1, 2]
    }
  );
  expect(Array.from(new Float32Array(pointWords.buffer).slice(1, 3))).toEqual([0, 0]);
  expect(Array.from(new Float32Array(pointWords.buffer).slice(4, 8))).toEqual([0, 0, 1, 2]);
  expect(pointWords[8]).toBe(1);

  const areaWords = getGPUPromptExtractionParameterValues(
    {...grid, pixelInterpretation: 'area'},
    {
      points: [{coordinates: [0.25, 0.75], label: 0}],
      box: [-1, 1, 3, 4]
    }
  );
  expect(Array.from(new Float32Array(areaWords.buffer).slice(1, 3))).toEqual([0, 0.25]);
  expect(Array.from(new Float32Array(areaWords.buffer).slice(4, 8))).toEqual([0, 0.5, 1.5, 2.5]);
  expect(areaWords[8]).toBe(1);
});

it('packs the same first-center coordinates with different approximation words', () => {
  const grid = {
    width: 2,
    height: 2,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  } as const;
  const center = getGPUPromptExtractionParameterValues(grid, {
    points: [{coordinates: [0.5, 0.5], label: 1}]
  });
  const edge = getGPUPromptExtractionParameterValues(grid, {
    points: [{coordinates: [0, 0.5], label: 1}]
  });
  expect(Array.from(center)).toEqual([0, 0, 0, 1, 0]);
  expect(Array.from(edge)).toEqual([0, 0, 0, 1, 1]);
});

it('refuses invalid world prompts with named bounds', () => {
  const grid = {...PROMPT_TEST_GRID, affine: [1, 0, 0, 0, 1, 0] as const};
  expect(() => getGPUPromptExtractionParameterValues(grid, {})).toThrow(
    /prompt-extraction pointCount or hasBox must supply a prompt/
  );
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      points: Array.from({length: 33}, () => ({coordinates: [1, 1] as const, label: 1 as const}))
    })
  ).toThrow(/prompt-extraction pointCount.*32/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      points: [{coordinates: [NaN, 1], label: 1}]
    })
  ).toThrow(/prompt-extraction points\[0\].coordinates must contain two finite/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      points: [{coordinates: [1, 1], label: 2 as unknown as 1}]
    })
  ).toThrow(/prompt-extraction points\[0\].label must be 0 or 1/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      points: [{coordinates: [grid.width, 1], label: 1}]
    })
  ).toThrow(/prompt-extraction points\[0\].coordinates must map inside/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      box: [1, 1, Infinity, 2]
    })
  ).toThrow(/prompt-extraction box must contain four finite/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      box: [2, 1, 1, 2]
    })
  ).toThrow(/prompt-extraction box must have increasing world bounds/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      box: [20, 1, 21, 2]
    })
  ).toThrow(/prompt-extraction box must intersect the raster footprint with positive area/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      box: [0, 1, 0.25, 2]
    })
  ).toThrow(/prompt-extraction box must cover a positive pixel extent/);
  expect(() =>
    getGPUPromptExtractionParameterValues(grid, {
      box: [1, 1, 2, 2],
      threshold: Infinity
    })
  ).toThrow(/prompt-extraction threshold must be a finite number/);
  expect(() =>
    getGPUPromptExtractionParameterValues(
      grid,
      {
        box: [1, 1, 2, 2]
      },
      {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
    )
  ).toThrow(/prompt-extraction does not support longitude-latitude/);
});

it('selects the earliest highest-score mask and distinguishes invalid cells from background', () => {
  const logits = [5, 5, 5, 5, -0.5, 0.25, 0.5, Infinity, -1, -1, -1, -1];
  const scores = [-3, -1, -1];
  expect(thresholdPromptMasksOnCPU(logits, scores, 4, 0.25)).toEqual({
    values: [0, 0, 1, 0],
    validity: [1, 1, 1, 0],
    complete: 0
  });
  expect(thresholdPromptMasksOnCPU(logits, scores, 4, 0.25, 0)).toEqual({
    values: [0, 0, 0, 0],
    validity: [0, 0, 0, 0],
    complete: 0
  });
});

function createFixture() {
  const context = createKernelAuditContext('prompt-extraction-test');
  return {context, ...createPromptExtractionRecipeProps(context.graph)};
}

it('rejects incompatible recipes before adding nodes to the caller graph', () => {
  const {context, imageProps, recipeProps} = createFixture();
  const {graph, view, device} = context;
  const {cache, output} = recipeProps;
  const {mask, polygons} = output;
  try {
    expect(() =>
      addPromptExtractionImageRecipe(graph, {
        ...imageProps,
        output: {...imageProps.output, embedding: view('float32', cache.embedding.length)}
      })
    ).toThrow(
      /prompt-extraction-image output.embedding and output.status.complete must be imported/
    );
    const refusals: readonly [Partial<GPUPromptExtractionRecipeProps>, RegExp][] = [
      [{pointCount: 0, hasBox: false}, /pointCount or hasBox must supply a prompt/],
      [{pointCount: 33}, /pointCount.*32/],
      [{hasBox: 'yes' as unknown as boolean}, /hasBox must be a boolean/],
      [{multimask: 1 as unknown as boolean}, /multimask must be a boolean/],
      [
        {cache: {...cache, grid: {...cache.grid, width: 0}}},
        /grid dimensions must be positive integers/
      ],
      [{cache: {...cache, grid: {...cache.grid, height: 1025}}}, /grid.height.*1024/],
      [
        {cache: {...cache, grid: {...cache.grid, width: 1024, height: 257}}},
        /grid cell count.*262144/
      ],
      [
        {cache: {...cache, grid: {...cache.grid, affine: [1, 1, 0, 1, 1, 0]}}},
        /grid.affine must be invertible/
      ],
      [
        {cache: {...cache, embedding: view('float32', cache.embedding.length + 1)}},
        /cache.embedding must have 64 rows/
      ],
      [
        {cache: {...cache, status: {complete: view('uint32', 2)}}},
        /cache.status.complete must have 1 rows/
      ],
      [{parameters: view('uint32', 11)}, /parameters must have 12 rows/],
      [
        {parameters: view('float32', 12) as unknown as typeof recipeProps.parameters},
        /parameters must be packed.*uint32/
      ],
      [
        {parameters: graph.createDataView(mask.values.buffer, {format: 'uint32', length: 12})},
        /outputs must not share buffers with inputs.*output.mask.values conflicts with parameters/
      ],
      [
        {output: {...output, mask: {...mask, validity: mask.values}}},
        /output.mask\.(values|validity).*overlap/
      ],
      [
        {output: {...output, mask: {...mask, validity: view('uint32', 1)}}},
        /output.mask.validity must have 209 rows/
      ],
      [
        {output: {...output, mask: {...mask, status: {complete: view('uint32', 2)}}}},
        /output.mask.status.complete must have 1 rows/
      ],
      [
        {
          output: {
            ...output,
            mask: {...mask, status: {...mask.status, approximation: view('uint32', 2)}}
          }
        },
        /output.mask.status.approximation must have 1 rows/
      ],
      [
        {
          output: {
            ...output,
            polygons: {...polygons, status: {...polygons.status, complete: view('uint32', 2)}}
          }
        },
        /output.polygons.status.complete must have 1 rows/
      ],
      [{polygonLocalOrigin: [Infinity, 0]}, /polygonLocalOrigin must contain two finite/]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => addPromptExtractionRecipe(graph, {...recipeProps, ...overrides})).toThrow(
        message
      );
      expect(getDeclaredNodes(context)).toHaveLength(0);
    }
  } finally {
    device.destroy();
  }
});

it('rejects a nonplanar spatial declaration even with prepacked parameters', () => {
  const {context, recipeProps} = createFixture();
  const {device, graph} = context;
  const words = getGPUPromptExtractionParameterValues(PROMPT_TEST_GRID, PROMPT_TEST_MIXED);
  const parameters = new GPUParameterBuffer(device, {
    id: 'prepacked-prompt',
    format: 'uint32',
    length: words.length,
    values: words
  });
  try {
    expect(() =>
      addPromptExtractionRecipe(graph, {
        ...recipeProps,
        parameters: parameters.importToGraph(graph),
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
    ).toThrow(/prompt-extraction does not support longitude-latitude/);
    expect(getDeclaredNodes(context)).toHaveLength(0);
  } finally {
    parameters.destroy();
    device.destroy();
  }
});

it('rejects a mask destination that would overwrite an inherited decoder weight', () => {
  const {context, recipeProps} = createFixture();
  const {graph, view, device} = context;
  try {
    const {weights, output} = recipeProps;
    const cellCount = output.mask.values.length;
    const groupLength = weights['prompt_encoder'].length;
    const handle = view('float32', Math.max(groupLength, cellCount)).buffer;
    const hiddenGroup = graph.createDataView(handle, {format: 'float32', length: groupLength});
    const inherited: typeof weights = Object.assign(
      Object.create({prompt_encoder: hiddenGroup}),
      Object.fromEntries(Object.entries(weights).filter(([name]) => name !== 'prompt_encoder'))
    );
    const values = graph.createDataView(handle, {format: 'uint32', length: cellCount});
    expect(() =>
      addPromptExtractionRecipe(graph, {
        ...recipeProps,
        weights: inherited,
        output: {...output, mask: {...output.mask, values}}
      })
    ).toThrow(
      /prompt-extraction outputs must not share buffers with inputs.*weights.prompt_encoder/
    );
    expect(getDeclaredNodes(context)).toHaveLength(0);
  } finally {
    device.destroy();
  }
});

it('declares one encoder and two decoders against one cache, bounded by each recipe estimate', () => {
  const {context, imageProps, recipeProps} = createFixture();
  const {graph, device, view} = context;
  const other = createKernelAuditContext('encoder-weight-graph');
  try {
    const encoding = addPromptExtractionImageRecipe(graph, imageProps);
    const cache = encoding.outputs.cache;
    expect(encoding.contributors).toHaveLength(1);
    expect(encoding.status.stages[0].status.complete).toBe(imageProps.output.status.complete);
    const beforeDecodes = getDeclaredNodes(context).length;
    const first = addPromptExtractionRecipe(graph, {...recipeProps, cache, multimask: true});
    const afterFirstDecode = getDeclaredNodes(context).length;
    const weights = {...recipeProps.weights, 'image_encoder.patch_embed': other.view('float32', 1)};
    let groupReads = 0;
    Object.defineProperty(weights, 'prompt_encoder', {
      enumerable: false,
      get() {
        groupReads++;
        return recipeProps.weights['prompt_encoder'];
      }
    });
    const second = addPromptExtractionRecipe(graph, {
      ...recipeProps,
      cache,
      weights,
      id: 'second-prompt',
      pointCount: 1,
      hasBox: false,
      parameters: view('uint32', 5),
      output: createPromptExtractionTestOutput(
        (name, format, length) => view(format, length, `second-${name}`),
        PROMPT_TEST_GRID.width * PROMPT_TEST_GRID.height
      )
    });
    expect(groupReads).toBe(1);
    expect(first.status.stages.map(stage => stage.stage)).toEqual([
      'image-cache',
      'prompt',
      'decode',
      'mask',
      'polygons'
    ]);
    expect(second.status.stages.map(stage => stage.stage)).toEqual([
      'image-cache',
      'prompt',
      'decode',
      'mask',
      'polygons'
    ]);
    expect(first.status.stages[0].status.complete).toBe(cache.status.complete);
    expect(second.status.stages[0].status.complete).toBe(cache.status.complete);
    expect(first.status.stages[1].status.approximation).toBe(
      recipeProps.output.mask.status.approximation
    );
    expect(second.status.stages[1].status.approximation).toBe(
      second.outputs.mask.status.approximation
    );
    expect(first.outputs.mask.band.storage.values).toBe(recipeProps.output.mask.values);
    expect(first.outputs.mask.grid).toEqual(cache.grid);
    expect(first.outputs.polygonLocalOrigin).toEqual(PROMPT_TEST_ORIGIN);
    const nodes = getDeclaredNodes(context) as {id: string}[];
    expect(afterFirstDecode - beforeDecodes).toBeLessThanOrEqual(first.estimatedCommandNodeCount);
    expect(nodes.length - afterFirstDecode).toBeLessThanOrEqual(second.estimatedCommandNodeCount);
    expect(
      nodes.slice(beforeDecodes).some(node => node.id.startsWith('prompt-extraction-image-encode'))
    ).toBe(false);
    const shaders = getGPUCommandNodeKernelSources(
      nodes.filter(node =>
        ['prompt-extraction-threshold-mask', 'prompt-extraction-polygon-complete'].includes(node.id)
      )
    );
    expect(shaders).toHaveLength(2);
    for (const shader of shaders)
      expect(new WgslReflect(shader.source).entry.compute).toHaveLength(1);
    const [maskShader, polygonShader] = shaders;
    expect(maskShader.source).toContain('selectedMask * 209u + index');
    expect(maskShader.source).toContain('logit > threshold');
    expect(polygonShader.source).toContain('maskComplete[maskCompleteOffset] == 1u');
  } finally {
    other.device.destroy();
    device.destroy();
  }
});
