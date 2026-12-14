// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUViewshedCoveragePlacement,
  type GPUViewshedCoveragePlacementProps
} from '../../../src/gpu-terrain/sensor-placement/gpu-viewshed-coverage-placement';
import {getGPUViewshedCoveragePlacementParameterValues} from '../../../src/gpu-terrain/sensor-placement/coverage-placement-parameters';
import {
  COVERAGE_WEIGHT_WGSL,
  ROUND_COVERAGE_WEIGHT_WGSL,
  WEIGHTED_COVERAGE_WORD_WGSL
} from '../../../src/gpu-terrain/sensor-placement/coverage-weight-wgsl';
import {
  addViewshedCoverageMasksRecipe,
  type GPUViewshedCoverageMasksRecipeProps
} from '../../../src/gpu-terrain/sensor-placement/viewshed-coverage-masks-recipe';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeTerrainViewshedWithTolerance} from '../terrain-analysis/terrain-analysis-oracle';
import {makeAsymmetricTerrainFixture, makeCoverageOutputs} from './coverage-placement-fixture';
import {
  BUDGETED_COVERAGE,
  EXACT_RANKING_CASES,
  FIXED_COVERAGE,
  NESTED_COVERAGE,
  SUBOPTIMAL_GREEDY_COVERAGE,
  WEIGHTED_COVERAGE,
  computeGreedyCoverage,
  computeOptimalCoverage,
  packCandidateMasks
} from './coverage-placement-oracle';

describe('viewshed coverage CPU reference', () => {
  it.each(EXACT_RANKING_CASES)('$name', ({fixture, coveredWeight, coverageCounts}) => {
    const result = computeGreedyCoverage(fixture);
    expect(result.chosenSites).toEqual([1]);
    expect(result.coverageCounts).toEqual(coverageCounts);
    expect(result.coveredWeight).toBe(coveredWeight);
    expect(result.marginalGains).toEqual([coveredWeight]);
  });

  it('breaks ties by index, skips nested sets and counts overlapping coverage', () => {
    const result = computeGreedyCoverage(NESTED_COVERAGE);
    expect(result.chosenSites).toEqual([0, 3]);
    expect(result.marginalGains).toEqual([4, 1]);
    expect(result.coveredWeight).toBe(5);
    expect(result.coverageCounts[31]).toBe(2);
    expect(result.coverageCounts[33]).toBe(0);
  });

  it('uses fixed sites before scoring and changes its order for weighted targets', () => {
    expect(computeGreedyCoverage(FIXED_COVERAGE).chosenSites).toEqual([1, 2]);
    const result = computeGreedyCoverage(WEIGHTED_COVERAGE);
    expect(result.chosenSites).toEqual([4, 1]);
    expect(result.marginalGains).toEqual([11.5, 2]);
    expect(result.coveredWeight).toBe(15.5);
    expect(result.coverageCounts[34]).toBe(2);
  });

  it('uses gain per cost, then updates affordability and retains raw marginal gains', () => {
    const result = computeGreedyCoverage(BUDGETED_COVERAGE);
    expect(result.chosenSites).toEqual([2, 1, 3]);
    expect(result.marginalGains).toEqual([2, 3, 1]);
    expect(result.coveredWeight).toBe(6);
    expect(computeGreedyCoverage({...BUDGETED_COVERAGE, costBudget: 2}).chosenSites).toEqual([
      2, 3
    ]);
  });

  it('distinguishes greedy from exhaustive search and checks the cardinality guarantee', () => {
    expect(computeGreedyCoverage(SUBOPTIMAL_GREEDY_COVERAGE).coveredWeight).toBe(5);
    expect(computeOptimalCoverage(SUBOPTIMAL_GREEDY_COVERAGE)).toBe(6);
    for (const fixture of [
      NESTED_COVERAGE,
      FIXED_COVERAGE,
      WEIGHTED_COVERAGE,
      SUBOPTIMAL_GREEDY_COVERAGE
    ]) {
      const optimum = computeOptimalCoverage(fixture);
      expect(computeGreedyCoverage(fixture).coveredWeight).toBeGreaterThanOrEqual(
        (1 - 1 / Math.E) * optimum
      );
    }
  });
});

it('executes the WGSL weighted sums and float32 publication against exact expectations', () => {
  for (const {name, fixture, coveredWeight} of EXACT_RANKING_CASES) {
    const masks = packCandidateMasks(fixture.targetsByCandidate, fixture.targetCount);
    const shader = /* wgsl */ `
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> masks: array<u32>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
const weightsOffset = 0u;
const WEIGHT_UNIT_EXPONENT = -123i;
const WORD_COUNT = ${masks.length / 2}u;
${COVERAGE_WEIGHT_WGSL}
${WEIGHTED_COVERAGE_WORD_WGSL}
${ROUND_COVERAGE_WEIGHT_WGSL}
@compute @workgroup_size(1) fn main() {
  var first: CoverageWeight;
  var second: CoverageWeight;
  for (var word = 0u; word < WORD_COUNT; word++) {
    first = addCoverageWeights(first, getWordWeight(masks[word], word));
    second = addCoverageWeights(second, getWordWeight(masks[WORD_COUNT + word], word));
  }
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    result[limb] = first.words[limb];
    result[WEIGHT_LIMB_COUNT + limb] = second.words[limb];
  }
  result[2u * WEIGHT_LIMB_COUNT] = bitcast<u32>(roundCoverageWeight(second));
}`;
    const limbCount = 8;
    const result = new Uint32Array(2 * limbCount + 1);
    const weights = Float32Array.from(fixture.weights ?? []);
    new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', 1, {
      0: {0: weights, 1: masks, 2: result}
    });
    for (const [candidate, targets] of fixture.targetsByCandidate.entries()) {
      const limbs = result.subarray(candidate * limbCount, (candidate + 1) * limbCount);
      const exactSum = limbs.reduceRight((sum, limb) => (sum << 32n) + BigInt(limb), 0n);
      const expectedSum = targets.reduce(
        (sum, targetIndex) => sum + BigInt(weights[targetIndex] * 2 ** 123),
        0n
      );
      expect(exactSum, `${name}, candidate ${candidate}`).toBe(expectedSum);
    }
    expect(new Float32Array(result.buffer)[2 * limbCount], name).toBe(coveredWeight);
  }
});

function makeNodeFixture() {
  const device = createNullWebGPUDevice();
  // Compile the graph schedule without creating GPU pipelines in the Node project.
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: () => ({id: 'null-pipeline', hash: '', destroy: () => {}})
  });
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${name}-${serial++}`, format, length);
  const props: GPUViewshedCoveragePlacementProps = {
    id: 'placement-check',
    candidateCount: 4,
    targetCount: 35,
    maximumSiteCount: 3,
    visibilityMasks: view('masks', 'uint32', 8),
    output: makeCoverageOutputs(view, 35, 3)
  };
  return {device, graph, view, props};
}

it('refuses invalid construction counts, formats, lengths and optional cost ports', () => {
  const {device, props, view} = makeNodeFixture();
  try {
    const cases: [Partial<GPUViewshedCoveragePlacementProps>, string][] = [
      [{candidateCount: 0}, 'candidateCount must be an integer in [1, 4096]'],
      [{targetCount: 2 ** 20 + 1}, 'targetCount must be an integer in [1, 1048576]'],
      [
        {candidateCount: 4096, targetCount: 2 ** 20},
        'visibilityMasks required length must be at most 4194304'
      ],
      [{maximumSiteCount: 5}, 'maximumSiteCount must be an integer in [0, 4]'],
      [{maximumIterations: 4}, 'maximumIterations must be an integer in [0, 3]'],
      [{fixedSites: view('fixed', 'uint32', 4)}, 'fixedSites.length must be at most 3'],
      [{visibilityMasks: view('masks', 'uint32', 7)}, 'visibilityMasks must have 8 rows'],
      [
        {visibilityMasks: view('masks', 'float32', 8) as unknown as GraphDataView<'uint32'>},
        'visibilityMasks must be packed'
      ],
      [{targetWeights: view('weights', 'float32', 34)}, 'targetWeights must have 35 rows'],
      [{costs: view('costs', 'uint32', 4)}, 'costs and parameters must be supplied together'],
      [
        {parameters: view('parameters', 'uint32', 1)},
        'costs and parameters must be supplied together'
      ],
      [
        {costs: view('costs', 'uint32', 3), parameters: view('parameters', 'uint32', 1)},
        'costs must have 4 rows'
      ],
      [
        {costs: view('costs', 'uint32', 4), parameters: view('parameters', 'uint32', 2)},
        'parameters must have 1 rows'
      ],
      [{output: {...props.output, ids: view('sites', 'uint32', 2)}}, 'output.ids must have 3 rows'],
      [
        {output: {...props.output, marginalGains: view('gains', 'float32', 2)}},
        'output.marginalGains must have 3 rows'
      ],
      [
        {output: {...props.output, coveredWeight: view('total', 'float32', 2)}},
        'output.coveredWeight must have 1 rows'
      ],
      [
        {output: {...props.output, coverageCounts: view('counts', 'uint32', 34)}},
        'output.coverageCounts must have 35 rows'
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, count: view('count', 'uint32', 2)}
          }
        },
        'output.status.count must contain one uint32 row'
      ]
    ];
    for (const [changes, message] of cases) {
      expect(() => new GPUViewshedCoveragePlacement({...props, ...changes})).toThrow(
        `placement-check ${message}`
      );
    }
    expect(() => getGPUViewshedCoveragePlacementParameterValues(-1)).toThrow(
      'GPUViewshedCoveragePlacement costBudget must be an integer in [0, 4294967295]'
    );
    expect(getGPUViewshedCoveragePlacementParameterValues(17)).toEqual(new Uint32Array([17]));
  } finally {
    device.destroy();
  }
});

it('refuses aliased ports, unsupported writable status and foreign graph views', () => {
  const {device, props, view} = makeNodeFixture();
  try {
    expect(
      () =>
        new GPUViewshedCoveragePlacement({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, overflow: props.output.status.count}
          }
        })
    ).toThrow(/placement-check.*output.status.count.*output.status.overflow/);
    expect(
      () =>
        new GPUViewshedCoveragePlacement({
          ...props,
          fixedSites: props.output.status.count,
          output: {...makeCoverageOutputs(view, 35, 2), status: props.output.status}
        })
    ).toThrow(/placement-check.*output.status.count.*fixedSites/);
    const status = {...props.output.status, uncertainCount: view('unsupported', 'uint32', 1)};
    expect(
      () => new GPUViewshedCoveragePlacement({...props, output: {...props.output, status}})
    ).toThrow(/placement-check.*output.status.uncertainCount has no writer; supported fields/);
    const contributor = new GPUViewshedCoveragePlacement(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'placement-check views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('accepts aliased backing for disjoint writes in separate dispatches', () => {
  const {device, graph, props, view} = makeNodeFixture();
  try {
    const backing = view('shared-scalars', 'uint32', 2).buffer;
    const coveredWeight = graph.createDataView(backing, {format: 'float32', length: 1});
    const count = graph.createDataView(backing, {format: 'uint32', length: 1, byteOffset: 4});
    const {output} = props;
    const contributor = new GPUViewshedCoveragePlacement({
      ...props,
      output: {...output, coveredWeight, status: {...output.status, count}}
    });
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);

    const overflow = graph.createDataView(backing, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUViewshedCoveragePlacement({
          ...props,
          output: {...output, status: {...output.status, count, overflow}}
        })
    ).toThrow(/placement-check.*output.status.count.*output.status.overflow.*aligned binding/);
  } finally {
    device.destroy();
  }
});

it('requires disjoint writable imports of the same buffer to use one graph handle', () => {
  const {device, graph, props} = makeNodeFixture();
  const buffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const coveredWeight = importGraphBuffer(graph, 'shared-weight', buffer, 'float32', 1);
    const second = importGraphBuffer(graph, 'shared-count', buffer, 'uint32', 1);
    const count = graph.createDataView(second.buffer, {
      format: 'uint32',
      byteOffset: 256,
      length: 1
    });
    const {output} = props;
    expect(
      () =>
        new GPUViewshedCoveragePlacement({
          ...props,
          output: {...output, coveredWeight, status: {...output.status, count}}
        })
    ).toThrow(
      'placement-check output.status.count and output.coveredWeight must use one graph handle for their shared default buffer'
    );

    const sameHandleCount = graph.createDataView(coveredWeight.buffer, {
      format: 'uint32',
      byteOffset: 256,
      length: 1
    });
    graph.add(
      new GPUViewshedCoveragePlacement({
        ...props,
        output: {...output, coveredWeight, status: {...output.status, count: sameHandleCount}}
      })
    );
    graph.compile().destroy();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it.each([0, 1])('accepts empty slices at the end of buffers with %i fixed sites', fixedCount => {
  const {device, graph, props, view} = makeNodeFixture();
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  try {
    const backing = importGraphBuffer(graph, 'empty-ports', buffer, 'uint32').buffer;
    const output = makeCoverageOutputs(view, 35, 0);
    output.ids = graph.createDataView(backing, {format: 'uint32', byteOffset: 4, length: 0});
    output.marginalGains = graph.createDataView(backing, {
      format: 'float32',
      byteOffset: 4,
      length: 0
    });
    const fixedSites = fixedCount
      ? view('fixed', 'uint32', fixedCount)
      : graph.createDataView(view('fixed-backing', 'uint32', 1).buffer, {
          format: 'uint32',
          byteOffset: 4,
          length: 0
        });
    const placement = {...props, maximumSiteCount: fixedCount, fixedSites, output};
    const foreignIds = createTransientView(new GPUCommandGraph(device), 'foreign-ids', 'uint32', 0);
    expect(() =>
      graph.add(
        new GPUViewshedCoveragePlacement({...placement, output: {...output, ids: foreignIds}})
      )
    ).toThrow('placement-check views must belong to the target graph');
    graph.add(new GPUViewshedCoveragePlacement(placement));
    graph.compile().destroy();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('can retry cardinality-only placement after a budgeted route exceeds the binding limit', () => {
  const {device, graph, props, view} = makeNodeFixture();
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 6});
    const budgeted = new GPUViewshedCoveragePlacement({
      ...props,
      costs: view('costs', 'uint32', 4),
      parameters: view('parameters', 'uint32', 1)
    });
    expect(() => graph.add(budgeted)).toThrow(/placement-check.*storage.*6/);
    graph.add(new GPUViewshedCoveragePlacement(props));
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it('can retry a no-round route when the device fits reductions but cannot fit the chooser', () => {
  const {device, graph, props, view} = makeNodeFixture();
  try {
    Object.assign(device.limits, {maxComputeWorkgroupStorageSize: 8192});
    expect(() => graph.add(new GPUViewshedCoveragePlacement(props))).toThrow(
      /placement-check.*workgroup storage bytes.*8192/
    );
    graph.add(
      new GPUViewshedCoveragePlacement({
        ...props,
        maximumSiteCount: 0,
        output: makeCoverageOutputs(view, 35, 0)
      })
    );
    graph.compile().destroy();
  } finally {
    device.destroy();
  }
});

it('names missing output containers before snapshotting them', () => {
  const {device, props} = makeNodeFixture();
  try {
    const {output, ...missingOutput} = props;
    const {status: _status, ...missingStatus} = output;
    expect(
      () => new GPUViewshedCoveragePlacement(missingOutput as GPUViewshedCoveragePlacementProps)
    ).toThrow('placement-check output must be an object with caller-owned destinations');
    expect(
      () =>
        new GPUViewshedCoveragePlacement({
          ...props,
          output: missingStatus
        } as GPUViewshedCoveragePlacementProps)
    ).toThrow('placement-check output.status must be an object with named scalar destinations');
  } finally {
    device.destroy();
  }
});

it('snapshots topology, fits its node estimate, and gates every expensive greedy stage', () => {
  const {device, graph, props, view} = makeNodeFixture();
  try {
    props.targetWeights = view('weights', 'float32', 35);
    props.fixedSites = view('fixed', 'uint32', 1);
    props.costs = view('costs', 'uint32', 4);
    props.parameters = view('parameters', 'uint32', 1);
    props.maximumIterations = 1;
    props.output = makeCoverageOutputs(view, 35, 2);
    const contributor = new GPUViewshedCoveragePlacement(props);
    props.maximumIterations = 0;
    props.output.status.count = view('mutated-count', 'uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(
      nodes
        .filter(node => node.condition?.source === 'gpu' && node.condition.mode === 'indirect')
        .map(node => node.id)
    ).toEqual(
      [
        'score-tiles-0',
        'score-candidates-0',
        'choose-0',
        'update-0',
        'score-tiles-1',
        'score-candidates-1',
        'choose-1'
      ].map(suffix => `placement-check-${suffix}`)
    );
    const kernels = getGPUCommandNodeKernelSources(nodes);
    for (const {id, source, constants} of kernels) {
      expect(() => new WgslReflect(source), id).not.toThrow();
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    const source = (stage: string) => kernels.find(kernel => kernel.id.endsWith(stage))?.source;
    expect(source('score-tiles-0')).toContain('visible & ~covered');
    expect(source('score-tiles-0')).toContain('firstTrailingBit');
    expect(source('choose-0')).toContain('first.candidate < second.candidate');
    expect(source('choose-0')).toContain('multiplyUint32Wide(left.words[limb], secondCost)');
    expect(source('commit-1')).not.toContain('chosenSites[');
  } finally {
    device.destroy();
  }
});

it('preflights device binding lengths and audits the unit-weight path with no iterations', () => {
  const {device, graph, props, view} = makeNodeFixture();
  try {
    const contributor = new GPUViewshedCoveragePlacement({
      ...props,
      maximumSiteCount: 0,
      output: makeCoverageOutputs(view, 35, 0)
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.condition)).toBe(false);
    for (const {id, source, constants} of getGPUCommandNodeKernelSources(nodes)) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    Object.assign(device.limits, {maxStorageBufferBindingSize: 128});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'placement-check output.coverageCounts chunk 0 needs 140 bytes in one binding (limit 128)'
    );
  } finally {
    device.destroy();
  }
});

it('bounds and preflights the viewshed mask recipe', () => {
  const {device, graph, view} = makeNodeFixture();
  try {
    const grid = makeGPURasterMetadata({width: 35, height: 1});
    const values = view('elevation', 'float32', 35);
    const parameters = view('observer', 'float32', 10);
    const recipe = {
      id: 'mask-check',
      grid,
      elevation: {
        id: 'elevation',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values}
      },
      candidateParameters: [parameters, parameters],
      output: {visibilityMasks: view('packed', 'uint32', 4)}
    };
    const {candidateParameters: _candidateParameters, ...missingCandidates} = recipe;
    expect(() =>
      addViewshedCoverageMasksRecipe(
        graph,
        missingCandidates as GPUViewshedCoverageMasksRecipeProps
      )
    ).toThrow('mask-check candidateParameters must be an array of observer parameter views');
    const {output: _output, ...missingOutput} = recipe;
    expect(() =>
      addViewshedCoverageMasksRecipe(
        graph,
        missingOutput as unknown as GPUViewshedCoverageMasksRecipeProps
      )
    ).toThrow('mask-check output must be an object with a visibilityMasks destination');
    expect(() =>
      addViewshedCoverageMasksRecipe(graph, {...recipe, candidateParameters: []})
    ).toThrow('mask-check candidateParameters.length must be an integer in [1, 32]');
    expect(() =>
      addViewshedCoverageMasksRecipe(graph, {
        ...recipe,
        candidateParameters: Array(33).fill(parameters)
      })
    ).toThrow('mask-check candidateParameters.length must be an integer in [1, 32]');
    expect(() =>
      addViewshedCoverageMasksRecipe(graph, {
        ...recipe,
        grid: makeGPURasterMetadata({width: 1024, height: 1024})
      })
    ).toThrow('mask-check grid worst-case samples per candidate must be at most 134217728');
    expect(() =>
      addViewshedCoverageMasksRecipe(graph, {
        ...recipe,
        output: {visibilityMasks: view('short', 'uint32', 3)}
      })
    ).toThrow('mask-check output.visibilityMasks must have 4 rows');
    expect(() =>
      addViewshedCoverageMasksRecipe(graph, {
        ...recipe,
        candidateParameters: [parameters, view('short-observer', 'float32', 9)]
      })
    ).toThrow('mask-check-candidate-1 parameters must contain at least 10 values');
    // A failed declaration must not reserve the recipe visibility scratch ID.
    const result = addViewshedCoverageMasksRecipe(graph, recipe);
    expect(result.outputs.visibilityMasks).toBe(recipe.output.visibilityMasks);
    expect(result.contributors).toHaveLength(4);
    expect(result.status.stages).toEqual([
      {stage: 'viewshed-candidate-0', status: {}},
      {stage: 'pack-candidate-0', status: {}},
      {stage: 'viewshed-candidate-1', status: {}},
      {stage: 'pack-candidate-1', status: {}}
    ]);
    const pack = getGPUCommandNodeKernelSources(
      result.contributors[3].getCommandNodes(graph as never)
    );
    expect(pack[0].constants['CANDIDATE_INDEX']).toBe(1);
    expect(pack[0].source).toContain('== VISIBLE_CODE');
    expect(auditWGSLModule(pack[0].source, pack[0].constants)).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('checks the asymmetric packing fixture has distinct hidden, marginal and visible codes', () => {
  const {grid, heights, parameters, tolerance, codesByCandidate} = makeAsymmetricTerrainFixture();
  const codes = parameters.map(settings =>
    computeTerrainViewshedWithTolerance(
      heights,
      undefined,
      grid.width,
      grid.height,
      settings,
      tolerance
    ).map(result => result.code)
  );
  expect(codes).toEqual(codesByCandidate);
});
