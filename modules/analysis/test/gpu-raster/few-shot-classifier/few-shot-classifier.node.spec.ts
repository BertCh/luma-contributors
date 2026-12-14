// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {getFewShotInverseAffine} from '../../../src/raster-analysis/few-shot-classifier/few-shot-classifier-parameters';
import {
  getGPUEmbeddingFewShotClassifierParameterValues,
  getGPUEmbeddingFewShotClassifierStateWordCount,
  GPUEmbeddingFewShotClassifier,
  type GPUEmbeddingFewShotClassifierProps
} from '../../../src/raster-analysis/few-shot-classifier/index';
import {
  createKernelAuditContext,
  recordShaderModules,
  type RecordedShaderModule
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getStorageBindingCount} from '../../utils/gpu-contributor-test-utils';
import {
  CORRECTIONS,
  createFewShotFixtureProps,
  FEW_SHOT_GRID,
  FEW_SHOT_MASK,
  FEW_SHOT_VECTORS,
  FIRST_EDITS,
  MISSING_CLASS,
  MIXED_EDITS,
  REPEATED_SLOT_EDITS
} from './few-shot-classifier-fixture';
import {runFewShotReference} from './few-shot-classifier-reference';

const ID = 'embedding-few-shot-classifier';

function createFixture() {
  const context = createKernelAuditContext(ID);
  const view = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    name: string
  ) =>
    context.graph.createDataView(
      context.graph.importBuffer({
        id: name,
        byteLength: Math.max(1, length) * 4,
        usage: Buffer.STORAGE
      }),
      {format, length}
    );
  return {context, props: createFewShotFixtureProps(view, 'prototype', {...FEW_SHOT_GRID})};
}

it('refuses invalid shapes, unsupported selections, and nested status without writers at construction', () => {
  const {context, props} = createFixture();
  try {
    const cases: readonly [GPUEmbeddingFewShotClassifierProps, string][] = [
      [{...props, grid: {...props.grid, width: 0}}, 'grid.width'],
      [{...props, grid: {...props.grid, height: 0}}, 'grid.height'],
      [
        {...props, grid: {...props.grid, level: -1}},
        'grid.level must be a nonnegative safe integer'
      ],
      [
        {...props, grid: {...props.grid, levelZeroOrigin: [NaN, 0]}},
        'grid.levelZeroOrigin must contain two finite coordinates'
      ],
      [
        {...props, grid: {...props.grid, levelZeroOrigin: [0, Infinity]}},
        'grid.levelZeroOrigin must contain two finite coordinates'
      ],
      [
        {
          ...props,
          grid: {...props.grid, levelZeroOrigin: 1 as unknown as readonly [number, number]}
        },
        'grid.levelZeroOrigin must contain two finite coordinates'
      ],
      [
        {
          ...props,
          grid: {...props.grid, levelZeroOrigin: [0] as unknown as readonly [number, number]}
        },
        'grid.levelZeroOrigin must contain two finite coordinates'
      ],
      [{...props, grid: {...props.grid, width: 1024, height: 1025}}, 'pixelCount'],
      [
        {...props, grid: {...props.grid, pixelInterpretation: 'other' as unknown as 'area'}},
        'grid.pixelInterpretation'
      ],
      [
        {...props, grid: {...props.grid, affine: [0, 1, 0, 0, 2, 0]}},
        'grid.affine must have a finite nonzero determinant'
      ],
      [
        {...props, grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}},
        'grid.affine must have six finite coefficients'
      ],
      [
        {...props, grid: {...props.grid, affine: [1e-40, 0, 0, 0, 1, 0]}},
        'grid.affine inverse must have a nonsingular normal float32 linear part'
      ],
      [
        {
          ...props,
          spatialContext: {coordinateSpace: 'discrete-grid', metric: 'none', gridFamily: 'h3'}
        },
        'spatialContext does not support discrete-grid coordinates'
      ],
      [{...props, dimensions: 1025}, 'dimensions'],
      [{...props, classCount: 33}, 'classCount'],
      [{...props, labelCapacity: 1025}, 'labelCapacity'],
      [{...props, editCapacity: 33}, 'editCapacity'],
      [{...props, method: 'other' as unknown as 'knn'}, 'method must be prototype or knn'],
      [{...props, method: 'knn'}, 'neighborCount'],
      [{...props, method: 'knn', neighborCount: 5}, 'neighborCount'],
      [{...props, neighborCount: 1}, 'neighborCount is only accepted for knn'],
      [
        {
          ...props,
          method: 'knn',
          neighborCount: 1,
          dimensions: 1024,
          labelCapacity: 1024,
          grid: {...props.grid, width: 257, height: 1}
        },
        'pixelCount times labelCapacity times dimensions must be at most 268435456'
      ],
      [
        {...props, vectors: props.edits as unknown as GraphDataView<'float32'>},
        'vectors must be packed'
      ],
      [
        {...props, positions: props.output.margin},
        'output.margin must use a distinct physical buffer from positions'
      ],
      [{...props, positions: props.vectors}, 'positions must have 12 rows'],
      [{...props, mask: props.state.memoryClasses}, 'mask must have 12 rows'],
      [{...props, edits: props.state.memoryClasses}, 'edits must have 12 rows'],
      [{...props, parameters: props.state.memoryClasses}, 'parameters must have 3 rows'],
      [{...props, state: {...props.state, words: props.edits}}, 'state.words must have 75 rows'],
      [
        {...props, state: {...props.state, memoryVectors: props.vectors}},
        'state.memoryVectors must have 8 rows'
      ],
      [
        {...props, state: {...props.state, memoryClasses: props.edits}},
        'state.memoryClasses must have 4 rows'
      ],
      [
        {...props, output: {...props.output, labels: props.state.memoryClasses}},
        'output.labels must have 12 rows'
      ],
      [
        {...props, output: {...props.output, probabilities: props.vectors}},
        'output.probabilities must have 36 rows'
      ],
      [
        {...props, output: {...props.output, margin: props.vectors}},
        'output.margin must have 12 rows'
      ],
      [
        {...props, output: {...props.output, validity: props.state.memoryClasses}},
        'output.validity must have 12 rows'
      ],
      [
        {...props, output: {...props.output, prototypes: props.vectors}},
        'output.prototypes must have 6 rows'
      ],
      [
        {...props, output: {...props.output, classCounts: props.edits}},
        'output.classCounts must have 3 rows'
      ],
      [
        {
          ...props,
          output: {...props.output, status: {...props.output.status, complete: props.edits}}
        },
        'output.status.complete must have 1 rows'
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              approximation: props.output.status.complete
            } as typeof props.output.status
          }
        },
        'output.status.approximation has no writer'
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            suggestions: {...props.output.suggestions, ids: props.state.words}
          }
        },
        'output.suggestions.ids.length'
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            suggestions: {
              ...props.output.suggestions,
              status: {...props.output.suggestions.status, count: props.edits}
            }
          }
        },
        'output.suggestions.status.count must have 1 rows'
      ],
      [
        {...props, output: {...props.output, labels: props.mask!}},
        'output.labels must use a distinct physical buffer from mask'
      ],
      [
        {...props, output: {...props.output, validity: props.output.labels}},
        'output.validity must use a distinct physical buffer from output.labels'
      ],
      [
        {
          ...props,
          state: {...props.state, words: context.view('uint32', props.state.words.length)}
        },
        'state.words must be imported persistent storage'
      ],
      [
        {
          ...props,
          output: {
            ...props.output,
            prototypes: context.view('float32', props.output.prototypes.length)
          }
        },
        'output.prototypes must be imported persistent storage'
      ]
    ];
    for (const [invalid, message] of cases) {
      expect(() => new GPUEmbeddingFewShotClassifier(invalid), message).toThrow(message);
      expect(() => new GPUEmbeddingFewShotClassifier(invalid), message).toThrow(
        new RegExp(`^${ID} `)
      );
    }
    expect(() => new GPUEmbeddingFewShotClassifier(props)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});

it('packs exact replay words and sizes the persistent accumulator and occupancy state', () => {
  expect(
    getGPUEmbeddingFewShotClassifierParameterValues({temperature: 0.5, editCount: 4, reset: true})
  ).toEqual(Uint32Array.of(0x3f000000, 4, 1));
  expect(getGPUEmbeddingFewShotClassifierStateWordCount(12, 2, 3, 4)).toBe(
    2 + 3 + 9 * 3 * 2 + 4 + 12
  );
  for (const temperature of [0, -1, Infinity, NaN, 2 ** -127, 2 ** 127]) {
    expect(() => getGPUEmbeddingFewShotClassifierParameterValues({temperature})).toThrow(
      new RegExp(`^${ID} temperature`)
    );
  }
  expect(() => getGPUEmbeddingFewShotClassifierParameterValues({editCount: 0.5})).toThrow(
    new RegExp(`^${ID} editCount`)
  );
  expect(() =>
    getGPUEmbeddingFewShotClassifierParameterValues({reset: 1 as unknown as boolean})
  ).toThrow(new RegExp(`^${ID} reset`));
});

it('packs the origin residual separately from the float32 origin', () => {
  const affine = getFewShotInverseAffine(ID, {
    width: 2,
    height: 1,
    affine: [1 / 32, 0, 500000 + 1 / 128, 0, 1, -500000 - 1 / 128],
    pixelInterpretation: 'area'
  });
  expect(affine).toHaveLength(8);
  expect(Array.from(affine.slice(4))).toEqual([500000, -500000, 1 / 128, -1 / 128]);
});

it('declares the captured eight-binding kNN graph, a gated reset and bounded ordered deltas', () => {
  const {context, props} = createFixture();
  try {
    props.method = 'knn';
    props.neighborCount = 2;
    const contributor = new GPUEmbeddingFewShotClassifier(props);
    props.method = 'prototype';
    props.neighborCount = undefined;
    props.grid.width = 1;
    props.grid.affine = [1, 0, 0, 0, 1, 0];
    props.state.memoryClasses = props.edits;
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.find(node => node.id === `${ID}-reset`)?.condition).toMatchObject({
      source: 'gpu',
      mode: 'indirect'
    });
    const shaders: RecordedShaderModule[] = [];
    recordShaderModules([...nodes], shader => shaders.push(shader));
    const find = (name: string) => shaders.find(shader => shader.nodeId === `${ID}-${name}`)!;
    expect(find('map-edits').constants).toMatchObject({WIDTH: 4, HEIGHT: 3, EDIT_CAPACITY: 6});
    expect(find('apply-deltas').source).toContain('SUM_WORD_COUNT: u32 = 9u');
    expect(find('apply-deltas').source).toContain('editIndex < getEditCount()');
    expect(find('publish-prototypes').source).toContain('dirtyClasses & (1u << classIndex)');
    expect(find('classify').constants).toMatchObject({MATCH_COUNT: 2});
    expect(find('classify').source).toContain('memoryClasses[memoryClassesOffset + matchId]');
    expect(shaders.some(shader => shader.nodeId.includes('-similarity-search-dataset-'))).toBe(
      true
    );
    expect(shaders.some(shader => shader.nodeId.includes('-sort-uncertainty-'))).toBe(true);
    for (const {source, nodeId} of shaders) {
      expect(() => new WgslReflect(source), nodeId).not.toThrow();
      expect(getStorageBindingCount(source), nodeId).toBeLessThanOrEqual(8);
    }
  } finally {
    context.device.destroy();
  }
});

it('checks world lookup, analytic cosine probabilities, and stable compact margin ordering', () => {
  const reference = runFewShotReference(
    {
      grid: FEW_SHOT_GRID,
      dimensions: 2,
      classCount: 3,
      labelCapacity: 4,
      editCapacity: 6,
      suggestionCapacity: 2,
      vectors: FEW_SHOT_VECTORS,
      mask: FEW_SHOT_MASK
    },
    {edits: FIRST_EDITS, temperature: 1, reset: true}
  );

  expect(reference.classCounts).toEqual([1, 1, 0]);
  expect(reference.prototypes).toEqual([1, 0, 0, 1, NaN, NaN]);
  expect(reference.probabilities[0]).toBeCloseTo(Math.E / (Math.E + 1), 12);
  expect(reference.probabilities.slice(6, 9)).toEqual([0.5, 0.5, 0]);
  expect(reference.labels[2]).toBe(0);
  expect(reference.labels[5]).toBe(MISSING_CLASS);
  expect(reference.labels[7]).toBe(1);
  expect(reference.labels[8]).toBe(MISSING_CLASS);
  expect(reference.margin[2]).toBe(0);
  expect(reference.margin[8]).toBeNaN();
  expect(reference.suggestions).toEqual({ids: [2, 3], count: 2, requiredCount: 8, overflow: 1});
  expect(reference.status).toEqual({invalidCount: 0, candidateOverflow: 0, complete: 0});
});

it('checks relabel, relocation, duplicate occupancy, failed replacements, and last edit wins', () => {
  const inputs = {
    grid: FEW_SHOT_GRID,
    dimensions: 2,
    classCount: 3,
    labelCapacity: 4,
    editCapacity: 6,
    suggestionCapacity: 2,
    vectors: FEW_SHOT_VECTORS,
    mask: FEW_SHOT_MASK
  };
  const original = runFewShotReference(inputs, {edits: FIRST_EDITS, temperature: 1});
  const corrected = runFewShotReference(
    inputs,
    {edits: CORRECTIONS, temperature: 1},
    original.occupiedSlots
  );
  expect(corrected.classCounts).toEqual([2, 1, 1]);
  expect(corrected.prototypes).toEqual([3, 0, 0, -1, 0, 1]);
  expect(corrected.suggestions.requiredCount).toBe(7);

  const mixed = runFewShotReference(
    inputs,
    {edits: MIXED_EDITS, editCount: 7, temperature: 1},
    corrected.occupiedSlots
  );
  expect(mixed.status).toEqual({invalidCount: 5, candidateOverflow: 1, complete: 0});
  expect(mixed.classCounts).toEqual([1, 1, 1]);
  expect(mixed.suggestions.requiredCount).toBe(7);

  const repeated = runFewShotReference(
    inputs,
    {edits: REPEATED_SLOT_EDITS, temperature: 1},
    mixed.occupiedSlots
  );
  expect(repeated.classCounts).toEqual([0, 1, 1]);
  expect(repeated.prototypes).toEqual([NaN, NaN, 0, -1, 0, 1]);
  expect(repeated.suggestions.requiredCount).toBe(8);
});

it('checks that kNN pools distance-softmax mass, which can disagree with a majority vote', () => {
  const reference = runFewShotReference(
    {
      grid: {
        ...FEW_SHOT_GRID,
        width: 4,
        height: 1,
        affine: [1, 0, 0, 0, 1, 0],
        pixelInterpretation: 'point'
      },
      dimensions: 2,
      classCount: 2,
      labelCapacity: 4,
      editCapacity: 4,
      suggestionCapacity: 2,
      vectors: [1, 0, 0, 1, 1, 0, 0, 1],
      neighborCount: 3
    },
    {
      edits: [
        {slot: 0, classIndex: 0, position: [0, 0]},
        {slot: 1, classIndex: 1, position: [1, 0]},
        {slot: 2, classIndex: 1, position: [3, 0]}
      ],
      temperature: 1
    }
  );
  expect(reference.labels[2]).toBe(0);
  expect(reference.probabilities[4]).toBeCloseTo(Math.E / (Math.E + 2), 12);
  expect(reference.margin[2]).toBeCloseTo((Math.E - 2) / (Math.E + 2), 12);
  expect(reference.suggestions).toEqual({
    ids: [2, MISSING_CLASS],
    count: 1,
    requiredCount: 1,
    overflow: 0
  });
});

it('ranks neighbours by similarity when both cosine distances round to one', () => {
  const reference = runFewShotReference(
    {
      grid: {width: 3, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'},
      dimensions: 2,
      classCount: 2,
      labelCapacity: 2,
      editCapacity: 2,
      suggestionCapacity: 2,
      vectors: [0, 1, 2 ** -55, 1, 1, 0],
      neighborCount: 1
    },
    {
      edits: [
        {slot: 0, classIndex: 0, position: [0, 0]},
        {slot: 1, classIndex: 1, position: [1, 0]}
      ],
      temperature: 1
    }
  );
  expect(1 - 2 ** -55).toBe(1);
  expect(reference.labels[2]).toBe(1);
  expect(reference.probabilities.slice(4, 6)).toEqual([0, 1]);
  expect(reference.status.complete).toBe(1);
});
