// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {CPUVector, GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {addPreparedRecipe} from '../../../src/analysis-core/graph-support/prepared-recipe';
import {CPUPopulationSupportAlignmentOperation} from '../../../src/gpu-spatial-analysis/landscape-ecology/cpu-population-support-alignment-operation';
import {addSegregationCounterfactualRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual';
import {addSegregationDecompositionRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-decomposition';
import {
  CPUSegregationCounterfactualOperation,
  GPUSegregationCounterfactualOperation,
  GPUTwoGroupSegregationChangeOperation
} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/index';
import {GPUSegregationChange} from '../../../src/gpu-spatial-analysis/segregation-change/gpu-segregation-change';
import {getGPUSegregationLayout} from '../../../src/gpu-spatial-analysis/segregation/segregation-layout';
import {
  getCPUVectorRows,
  makeCPUVector,
  runOperationGraph,
  type OperationGraphRows
} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from '../recipes/recipe-harness';
import {
  BASELINE,
  BASELINE_IDS,
  COMPOSITION,
  COMPOSITION_DECOMPOSITION,
  COMPOSITION_INDICES,
  DUAL_COMPOSITION,
  EXTREME_COMPOSITION_INPUT,
  EXTREME_COMPOSITION_LEGACY,
  FINAL,
  REORDERED_FINAL,
  REORDERED_FINAL_IDS,
  SHARE,
  UNMATCHED_FINAL,
  UNMATCHED_FINAL_IDS,
  ZERO_CORRECTION_BASELINE,
  ZERO_CORRECTION_COMPOSITION,
  ZERO_CORRECTION_FINAL,
  getDissimilarity
} from './segregation-counterfactual-oracle';
import {addRetainedCounterfactual} from './segregation-counterfactual-retained';

const UNIT_COUNT = 4;
const CHANGE_OUTPUT_NAMES = {
  indices: 'indices',
  validity: 'changeValidity',
  decomposition: 'decomposition',
  status: {complete: 'complete'}
};
const CHANGE_OUTPUTS = ['indices', 'changeValidity', 'decomposition', 'complete'];
const GENERATION_OUTPUT_NAMES = {
  compositionOnly: 'composition',
  spatialOnly: 'spatial',
  validity: 'generationValidity'
};

function asBits(values: OperationGraphRows): Uint32Array {
  return new Uint32Array(values.buffer, values.byteOffset, values.length);
}

function expectNumbers(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number
): void {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `element ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `element ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

function expectDissimilarity(
  result: Record<string, OperationGraphRows>,
  indices: readonly number[],
  decomposition: readonly number[]
): void {
  const layout = getGPUSegregationLayout(2);
  const dissimilarity = layout.dissimilarity;
  expectNumbers(
    indices.map((_, scenario) => result['indices'][scenario * layout.stride + dissimilarity]),
    indices,
    1e-6
  );
  expectNumbers(
    result['decomposition'].subarray(4 * dissimilarity, 4 * dissimilarity + 4),
    decomposition,
    1e-6
  );
  expect(
    indices.map((_, scenario) => result['changeValidity'][scenario * layout.stride + dissimilarity])
  ).toEqual(indices.map(Number.isFinite).map(Number));
}

it.each([
  ['composition', COMPOSITION],
  ['dual-composition', DUAL_COMPOSITION],
  ['share', SHARE]
] as const)('feeds %s tables from both generation stages through GPUSegregationChange', async (method, expected) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const change = () =>
    new GPUTwoGroupSegregationChangeOperation({
      populations: ['baseline', 'composition', 'spatial', 'final'],
      unitCount: UNIT_COUNT,
      supportId: 'four-unit-support',
      counterfactualMethod: method,
      output: CHANGE_OUTPUT_NAMES
    });
  const manual = await runOperationGraph(device, {
    inputs: {
      baseline: {format: 'float32x2', values: BASELINE},
      final: {format: 'float32x2', values: FINAL},
      composition: {format: 'float32x2', values: expected.compositionOnly},
      spatial: {format: 'float32x2', values: expected.spatialOnly}
    },
    operations: [change()],
    outputs: CHANGE_OUTPUTS
  });
  for (const Generate of [
    GPUSegregationCounterfactualOperation,
    CPUSegregationCounterfactualOperation
  ]) {
    const generated = await runOperationGraph(device, {
      inputs: {
        baseline: {format: 'float32x2', values: BASELINE},
        finalInput: {format: 'float32x2', values: REORDERED_FINAL},
        baselineIds: {format: 'uint32', values: BASELINE_IDS},
        finalIds: {format: 'uint32', values: REORDERED_FINAL_IDS}
      },
      operations: [
        new CPUPopulationSupportAlignmentOperation({
          populations: 'finalInput',
          sourceIds: 'finalIds',
          targetIds: 'baselineIds',
          targetCount: UNIT_COUNT,
          output: {
            populations: 'final',
            alignmentCode: 'codes',
            matchedMask: 'matched',
            status: 'alignmentStatus'
          }
        }),
        new Generate({
          baseline: 'baseline',
          final: 'final',
          unitCount: UNIT_COUNT,
          method,
          output: GENERATION_OUTPUT_NAMES
        }),
        change()
      ],
      outputs: [
        'final',
        'alignmentStatus',
        'composition',
        'spatial',
        'generationValidity',
        ...CHANGE_OUTPUTS
      ]
    });
    expect(generated['final']).toEqual(FINAL);
    expect(Array.from(generated['alignmentStatus'])).toEqual([1, 0, 0, 0]);
    expect(Array.from(generated['generationValidity'])).toEqual([1, 1]);
    expect(Array.from(generated['complete'])).toEqual([1]);
    const tableTolerance = method === 'share' ? 2e-6 : 0;
    expectNumbers(generated['composition'], expected.compositionOnly, tableTolerance);
    expectNumbers(generated['spatial'], expected.spatialOnly, tableTolerance);
    if (method !== 'share') {
      for (const output of CHANGE_OUTPUTS) {
        expect(asBits(generated[output]), output).toEqual(asBits(manual[output]));
      }
    } else {
      expectNumbers(generated['indices'], manual['indices'], 2e-6);
      expectNumbers(generated['decomposition'], manual['decomposition'], 2e-6);
      expect(generated['changeValidity']).toEqual(manual['changeValidity']);
      expect(generated['complete']).toEqual(manual['complete']);
    }
    if (method === 'composition') {
      expectDissimilarity(generated, COMPOSITION_INDICES, COMPOSITION_DECOMPOSITION);
    } else {
      const indices = [BASELINE, expected.compositionOnly, expected.spatialOnly, FINAL].map(
        getDissimilarity
      );
      const [baseline, compositionOnly, spatialOnly, final] = indices;
      expectDissimilarity(generated, indices, [
        final - baseline,
        (compositionOnly - baseline + (final - spatialOnly)) / 2,
        (spatialOnly - baseline + (final - compositionOnly)) / 2,
        0
      ]);
    }
  }
});

it.each([
  GPUSegregationCounterfactualOperation,
  CPUSegregationCounterfactualOperation
])('%s preserves an unmatched aligned row and withholds the affected Shapley terms', async Generate => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const change = () =>
    new GPUTwoGroupSegregationChangeOperation({
      populations: ['baseline', 'composition', 'spatial', 'final'],
      unitCount: UNIT_COUNT,
      supportId: 'four-unit-support',
      counterfactualMethod: 'composition',
      output: CHANGE_OUTPUT_NAMES
    });
  const generated = await runOperationGraph(device, {
    inputs: {
      baseline: {format: 'float32x2', values: BASELINE},
      finalInput: {format: 'float32x2', values: REORDERED_FINAL},
      baselineIds: {format: 'uint32', values: BASELINE_IDS},
      finalIds: {format: 'uint32', values: UNMATCHED_FINAL_IDS}
    },
    operations: [
      new CPUPopulationSupportAlignmentOperation({
        populations: 'finalInput',
        sourceIds: 'finalIds',
        targetIds: 'baselineIds',
        targetCount: UNIT_COUNT,
        output: {
          populations: 'final',
          alignmentCode: 'codes',
          matchedMask: 'matched',
          status: 'alignmentStatus'
        }
      }),
      new Generate({
        baseline: 'baseline',
        final: 'final',
        method: 'composition',
        unitCount: UNIT_COUNT,
        output: GENERATION_OUTPUT_NAMES
      }),
      change()
    ],
    outputs: [
      'final',
      'codes',
      'matched',
      'alignmentStatus',
      'composition',
      'spatial',
      'generationValidity',
      ...CHANGE_OUTPUTS
    ]
  });
  expect(generated['final']).toEqual(UNMATCHED_FINAL);
  expect(Array.from(generated['codes'])).toEqual([0, 1, 0, 0]);
  expect(Array.from(generated['matched'])).toEqual([1, 0, 1, 1]);
  expect(Array.from(generated['alignmentStatus'])).toEqual([0, 1, 0, 1]);
  expect(Array.from(generated['generationValidity'])).toEqual([0, 0]);
  expect(Array.from(generated['complete'])).toEqual([0]);

  const missing = new Float32Array(2 * UNIT_COUNT).fill(NaN);
  expect(generated['composition']).toEqual(missing);
  expect(generated['spatial']).toEqual(missing);
  const manual = await runOperationGraph(device, {
    inputs: {
      baseline: {format: 'float32x2', values: BASELINE},
      final: {format: 'float32x2', values: UNMATCHED_FINAL},
      composition: {format: 'float32x2', values: missing},
      spatial: {format: 'float32x2', values: missing}
    },
    operations: [change()],
    outputs: CHANGE_OUTPUTS
  });
  for (const output of CHANGE_OUTPUTS) {
    expect(asBits(generated[output]), output).toEqual(asBits(manual[output]));
  }
  expectDissimilarity(generated, [3 / 8, NaN, NaN, NaN], [NaN, NaN, NaN, NaN]);
});

it('withholds the zero-correction share column and retains the reverse table and observed change', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runOperationGraph(device, {
    inputs: {
      baseline: {format: 'float32x2', values: ZERO_CORRECTION_BASELINE},
      final: {format: 'float32x2', values: ZERO_CORRECTION_FINAL}
    },
    operations: [
      new GPUSegregationCounterfactualOperation({
        baseline: 'baseline',
        final: 'final',
        method: 'share',
        unitCount: UNIT_COUNT,
        output: GENERATION_OUTPUT_NAMES
      }),
      new GPUTwoGroupSegregationChangeOperation({
        populations: ['baseline', 'composition', 'spatial', 'final'],
        unitCount: UNIT_COUNT,
        supportId: 'four-unit-support',
        counterfactualMethod: 'share',
        output: CHANGE_OUTPUT_NAMES
      })
    ],
    outputs: ['composition', 'spatial', 'generationValidity', ...CHANGE_OUTPUTS]
  });
  expect(result['composition']).toEqual(ZERO_CORRECTION_COMPOSITION);
  expect(result['spatial']).toEqual(ZERO_CORRECTION_BASELINE);
  expect(Array.from(result['generationValidity'])).toEqual([0, 1]);
  expect(Array.from(result['complete'])).toEqual([0]);
  expectDissimilarity(result, [0, NaN, 0, 3 / 4], [3 / 4, NaN, NaN, NaN]);
});

it('pins the direct recipe result at the documented extreme group-size ratio', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'counterfactual-small-complement');
  try {
    const population = fixture.input('population', EXTREME_COMPOSITION_INPUT, 'float32x2', 1);
    const compositionOnly = fixture.output('composed', 'float32x2', 1);
    const spatialOnly = fixture.output('spatial', 'float32x2', 1);
    const validity = fixture.output('validity', 'uint32', 4);
    const decomposition = fixture.output('decomposition', 'float32x4', 1);
    addSegregationCounterfactualRecipe(fixture.graph, {
      baseline: population,
      final: population,
      supportId: 'one-unit',
      method: 'composition',
      output: {
        compositionOnly: compositionOnly.view,
        spatialOnly: spatialOnly.view,
        validity: validity.view,
        decomposition: decomposition.view
      }
    });
    fixture.run();
    expect(await fixture.readFloat32(compositionOnly, 2)).toEqual(
      Array.from(EXTREME_COMPOSITION_LEGACY)
    );
    expect(await fixture.readFloat32(spatialOnly, 2)).toEqual(
      Array.from(EXTREME_COMPOSITION_LEGACY)
    );
    expect(await fixture.readUint32(validity, 4)).toEqual([1, 0, 0, 1]);
    expectNumbers(await fixture.readFloat32(decomposition, 4), [0, NaN, NaN, NaN], 0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {method: 'composition', prepared: false, expected: COMPOSITION},
  {method: 'composition', prepared: true, expected: COMPOSITION},
  {method: 'dual-composition', prepared: false, expected: DUAL_COMPOSITION},
  {method: 'share', prepared: false, expected: SHARE}
] as const)('preserves $method legacy words and both terms (prepared: $prepared)', async ({
  method,
  prepared,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'direct-counterfactual');
  try {
    const baseline = fixture.input('baseline', BASELINE, 'float32x2', UNIT_COUNT);
    const final = fixture.input('final', FINAL, 'float32x2', UNIT_COUNT);
    const compositionOnly = fixture.output('composed', 'float32x2', UNIT_COUNT);
    const spatialOnly = fixture.output('spatial', 'float32x2', UNIT_COUNT);
    const indices = fixture.output('indices', 'float32', 4);
    const validity = fixture.output('packed-status', 'uint32', 4);
    const decomposition = fixture.output('decomposition', 'float32x4', 1);
    const props = {
      baseline,
      final,
      supportId: 'four-unit-support',
      method,
      output: {
        compositionOnly: compositionOnly.view,
        spatialOnly: spatialOnly.view,
        indices: indices.view,
        validity: validity.view,
        decomposition: decomposition.view
      }
    };
    const result = prepared
      ? addPreparedRecipe(fixture.graph, props, (graph, captured) =>
          addSegregationCounterfactualRecipe(graph, captured)
        )
      : addSegregationCounterfactualRecipe(fixture.graph, props);
    const retainedComposition = fixture.output('retained-composed', 'float32x2', UNIT_COUNT);
    const retainedSpatial = fixture.output('retained-spatial', 'float32x2', UNIT_COUNT);
    const retainedIndices = fixture.output('retained-indices', 'float32', 4);
    const retainedValidity = fixture.output('retained-status', 'uint32', 4);
    const retainedDecomposition = fixture.output('retained-decomposition', 'float32x4', 1);
    addRetainedCounterfactual(fixture.graph, baseline, final, method, {
      compositionOnly: retainedComposition.view,
      spatialOnly: retainedSpatial.view,
      indices: retainedIndices.view,
      validity: retainedValidity.view,
      decomposition: retainedDecomposition.view
    });
    const manualIndices = fixture.output('manual-indices', 'float32', 4);
    const manualValidity = fixture.output('manual-status', 'uint32', 4);
    const manualDecomposition = fixture.output('manual-decomposition', 'float32x4', 1);
    addSegregationDecompositionRecipe(fixture.graph, {
      supportId: 'four-unit-support',
      counterfactualMethod: 'supplied',
      populations: [
        baseline,
        fixture.input('manual-composed', expected.compositionOnly, 'float32x2', UNIT_COUNT),
        fixture.input('manual-spatial', expected.spatialOnly, 'float32x2', UNIT_COUNT),
        final
      ],
      output: {
        indices: manualIndices.view,
        validity: manualValidity.view,
        decomposition: manualDecomposition.view
      }
    });
    fixture.run();
    expect(result.contributors).toHaveLength(2);
    expect(result.outputs.validity).toBe(validity.view);
    expect(result.counterfactuals.compositionOnly).toBe(compositionOnly.view);
    expect(result.counterfactuals.spatialOnly).toBe(spatialOnly.view);
    const tableTolerance = method === 'share' ? 2e-6 : 0;
    expectNumbers(
      await fixture.readFloat32(compositionOnly, 8),
      expected.compositionOnly,
      tableTolerance
    );
    expectNumbers(await fixture.readFloat32(spatialOnly, 8), expected.spatialOnly, tableTolerance);
    expect(await fixture.readUint32(validity, 4)).toEqual([1, 1, 1, 1]);
    expect(await fixture.readUint32(validity, 4)).toEqual(
      await fixture.readUint32(manualValidity, 4)
    );
    for (const [actual, retained, length] of [
      [compositionOnly, retainedComposition, 8],
      [spatialOnly, retainedSpatial, 8],
      [indices, retainedIndices, 4],
      [validity, retainedValidity, 4],
      [decomposition, retainedDecomposition, 4]
    ] as const) {
      expect(await fixture.readUint32(actual, length)).toEqual(
        await fixture.readUint32(retained, length)
      );
    }
    if (method === 'share') {
      expectNumbers(
        await fixture.readFloat32(indices, 4),
        await fixture.readFloat32(manualIndices, 4),
        1e-6
      );
      expectNumbers(
        await fixture.readFloat32(decomposition, 4),
        await fixture.readFloat32(manualDecomposition, 4),
        1e-6
      );
    } else {
      expect(await fixture.readUint32(indices, 4)).toEqual(
        await fixture.readUint32(manualIndices, 4)
      );
      expect(await fixture.readUint32(decomposition, 4)).toEqual(
        await fixture.readUint32(manualDecomposition, 4)
      );
    }
    if (method === 'composition') {
      expectNumbers(await fixture.readFloat32(decomposition, 4), COMPOSITION_DECOMPOSITION, 1e-6);
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves a GPU-resident population byte offset on aspatial and weighted local scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'direct-two-group-change');
  const tables = [BASELINE, COMPOSITION.compositionOnly, COMPOSITION.spatialOnly, FINAL] as const;
  const offsets = Uint32Array.of(0, 1, 2, 3, 4);
  const neighbors = Uint32Array.of(1, 0, 3, 2);
  const weights = Float32Array.of(2, 2, 1, 1);
  const valueCount = 2 * UNIT_COUNT;
  // A whole plausible population precedes the intended rows, so an offset of zero reads valid
  // but different counts and changes the baseline local Theil values.
  const prefix = Float32Array.of(7, 1, 7, 1, 7, 1, 7, 1);
  const backing = device.createBuffer({
    data: Float32Array.of(...prefix, ...tables[0]),
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const layout = {buffer: backing, byteOffset: prefix.byteLength, ownsBuffer: false};
  const directBaseline = new GPUData({...layout, format: 'float32', length: 2 * UNIT_COUNT});
  const baseline = new GPUVector({
    type: 'data',
    name: 'baseline',
    format: 'float32x2',
    data: [new GPUData({...layout, format: 'float32x2', length: UNIT_COUNT})],
    ownsData: true
  });
  try {
    const indices = fixture.output('indices', 'float32', 4 * valueCount);
    const validity = fixture.output('validity', 'uint32', 4 * valueCount);
    const decomposition = fixture.output('decomposition', 'float32x4', valueCount);
    const complete = fixture.output('complete', 'uint32', 1);
    fixture.graph.add(
      new GPUSegregationChange({
        scope: 'localTheil',
        groupCount: 2,
        supportId: 'four-unit-support',
        counterfactualMethod: 'composition',
        populations: [
          fixture.graph.importGPUData('baseline', directBaseline),
          fixture.input('composition', tables[1], 'float32', 2 * UNIT_COUNT),
          fixture.input('spatial', tables[2], 'float32', 2 * UNIT_COUNT),
          fixture.input('final', tables[3], 'float32', 2 * UNIT_COUNT)
        ],
        scales: [
          null,
          {
            offsets: fixture.input('offsets', offsets, 'uint32', 5),
            neighbors: fixture.input('neighbors', neighbors, 'uint32', 4),
            weights: fixture.input('weights', weights, 'float32', 4)
          }
        ],
        output: {
          indices: indices.view,
          validity: validity.view,
          decomposition: decomposition.view,
          status: {complete: complete.view}
        }
      })
    );
    fixture.run();

    const graph = new GPUGraph({id: 'offset-mixed-counterfactual'});
    graph.addInput('baseline', gpuGraph.vector('float32x2', {length: UNIT_COUNT}));
    const inputRows = {
      final: {format: 'float32x2', values: tables[3]},
      offsets: {format: 'uint32', values: offsets},
      neighbors: {format: 'uint32', values: neighbors},
      weights: {format: 'float32', values: weights}
    } as const;
    const inputs = Object.fromEntries(
      Object.entries(inputRows).map(([name, {format, values}]) => {
        const vector = makeCPUVector(format, values);
        graph.addInput(name, gpuGraph.vector(format, {length: vector.length}));
        return [name, vector] as const;
      })
    );
    const generator = new GPUSegregationCounterfactualOperation({
      baseline: 'baseline',
      final: 'final',
      method: 'composition',
      unitCount: UNIT_COUNT,
      output: GENERATION_OUTPUT_NAMES
    });
    const change = new GPUTwoGroupSegregationChangeOperation({
      scope: 'localTheil',
      supportId: 'four-unit-support',
      counterfactualMethod: 'composition',
      unitCount: UNIT_COUNT,
      populations: ['baseline', 'composition', 'spatial', 'final'],
      scales: [null, {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'}],
      output: CHANGE_OUTPUT_NAMES
    });
    graph.add(generator);
    graph.add(change);
    const compiled = graph.compile(device, {
      outputs: CHANGE_OUTPUTS,
      outputLocations: Object.fromEntries(CHANGE_OUTPUTS.map(name => [name, 'cpu' as const]))
    });
    try {
      const result = await compiled.run({inputs: {baseline, ...inputs}});
      for (const [name, direct, length] of [
        ['indices', indices, 4 * valueCount],
        ['changeValidity', validity, 4 * valueCount],
        ['decomposition', decomposition, 4 * valueCount],
        ['complete', complete, 1]
      ] as const) {
        const actual = result[name];
        if (!(actual instanceof CPUVector)) throw new Error(`Expected CPU output ${name}`);
        expect(Array.from(asBits(getCPUVectorRows(actual))), name).toEqual(
          await fixture.readUint32(direct, length)
        );
      }
      const baselineTheil = await fixture.readFloat32(indices, 4 * valueCount);
      expect(baselineTheil[0]).toBeGreaterThan(0);
    } finally {
      compiled.destroy();
      change.destroy();
      generator.destroy();
    }
  } finally {
    fixture.destroy();
    baseline.destroy();
    directBaseline.destroy();
    backing.destroy();
  }
});
