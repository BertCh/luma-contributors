// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPUSegmentationTopologyCleanup,
  getGPUSegmentationTopologyCleanupParameterValues,
  type GPUSegmentationTopologyCleanupProps
} from '../../../src/raster-analysis/segmentation-topology-cleanup/index';
import {
  createNullWebGPUDevice,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  adjacencyScene,
  componentScene,
  holeScene,
  incompatibleHoleScene,
  reopenedHoleScene,
  twoDonorScene
} from './segmentation-topology-cleanup-fixtures';
import {computeTopologyCleanupOracle, MISSING} from './segmentation-topology-cleanup-oracle';

function createFixture(width = 5, height = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const cellCount = width * height;
  const words = (name: string, length = cellCount) =>
    createTransientView(graph, name, 'uint32', length);
  const props: GPUSegmentationTopologyCleanupProps = {
    id: 'cleanup-check',
    grid: makeGPURasterMetadata({width, height}),
    probability: {
      id: 'probability',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'probabilities', 'float32', cellCount)
      },
      validity: words('mask')
    },
    classes: words('input-classes'),
    instanceIds: words('input-instances'),
    instanceCount: Math.min(3, cellCount),
    parameters: createTransientView(graph, 'parameters', 'float32', 2),
    output: {
      classes: words('output-classes'),
      instanceIds: words('output-instances'),
      validity: words('output-validity'),
      status: {
        iterationCount: words('iteration-count', 1),
        converged: words('converged', 1),
        iterationLimitReached: words('iteration-limit-reached', 1),
        complete: words('complete', 1)
      }
    }
  };
  return {graph, props, words};
}

it('validates normalized bands, packed ports, status, layout bounds, and named rules', () => {
  const {graph, props, words} = createFixture();
  const {grid, probability, output} = props;
  const rule = {name: 'class contact', firstClass: 1, secondClass: 2};
  const cases: [Partial<GPUSegmentationTopologyCleanupProps>, string][] = [
    [{grid: undefined!}, 'grid must be raster metadata'],
    [{grid: {...grid, pixelInterpretation: undefined!}}, 'grid.pixelInterpretation'],
    [{grid: {...grid, level: -1}}, 'grid.level'],
    [{grid: {...grid, levelZeroOrigin: [0, NaN]}}, 'grid.levelZeroOrigin'],
    [{grid: {...grid, width: 0}}, 'grid.width'],
    [{grid: {...grid, affine: [1, 0, 0, 1, 0, 0]}}, 'grid.affine must be invertible'],
    [{grid: {...grid, width: 512, height: 512}}, '(grid.width + 2) * (grid.height + 2)'],
    [{instanceCount: 0}, 'instanceCount'],
    [{instanceCount: 16}, 'instanceCount'],
    [{maximumIterations: 0}, 'maximumIterations'],
    [{maximumIterations: 65}, 'maximumIterations'],
    [{forbiddenAdjacencies: null!}, 'forbiddenAdjacencies must be an array'],
    [{forbiddenAdjacencies: Array(33).fill(rule)}, 'forbiddenAdjacencies.length'],
    [{forbiddenAdjacencies: [undefined!]}, 'forbiddenAdjacencies[0] must be a named class pair'],
    [{forbiddenAdjacencies: [{...rule, name: ' '}]}, 'forbiddenAdjacencies[0].name'],
    [{forbiddenAdjacencies: [{...rule, firstClass: 0}]}, 'forbiddenAdjacencies[0].firstClass'],
    [
      {forbiddenAdjacencies: [{...rule, secondClass: MISSING}]},
      'forbiddenAdjacencies[0].secondClass'
    ],
    [{forbiddenAdjacencies: [rule, {...rule, secondClass: 3}]}, 'forbiddenAdjacencies[1].name'],
    [
      {forbiddenAdjacencies: [rule, {name: 'reverse', firstClass: 2, secondClass: 1}]},
      'unique unordered class pair'
    ],
    [{probability: undefined!}, 'probability must be a raster band'],
    [{probability: {...probability, id: ''}}, 'probability.id'],
    [{probability: {...probability, storage: undefined!}}, 'probability.storage.kind'],
    [{probability: {...probability, format: 'uint32' as 'float32'}}, 'probability.format'],
    [{probability: {...probability, scale: 2}}, 'probability.scale and probability.offset'],
    [{probability: {...probability, noDataValue: Infinity}}, 'probability.noDataValue'],
    [
      {probability: {...probability, validity: words('short-mask', 3)}},
      'probability.validity must have 15 rows'
    ],
    [{classes: words('short-class', 2)}, 'classes must have 15 rows'],
    [{instanceIds: undefined!}, 'instanceIds must be one packed view'],
    [
      {parameters: createTransientView(graph, 'short-parameters', 'float32', 1)},
      'parameters must have 2 rows'
    ],
    [{output: undefined!}, 'output must provide classes, instanceIds, validity and status'],
    [{output: {...output, status: undefined!}}, 'output.status must provide iterationCount'],
    [
      {output: {...output, validity: words('short-output', 14)}},
      'output.validity must have 15 rows'
    ],
    [
      {output: {...output, status: {...output.status, converged: words('long-convergence', 2)}}},
      'output.status.converged must have 1 rows'
    ],
    [
      {
        output: {
          ...output,
          status: {
            ...output.status,
            overflow: words('unsupported-overflow', 1)
          } as typeof output.status
        }
      },
      'output.status.overflow'
    ],
    [{output: {...output, classes: props.classes}}, 'output.classes conflicts with classes'],
    [{output: {...output, classes: output.instanceIds}}, 'logical byte ranges']
  ];
  for (const [overrides, message] of cases) {
    const construct = () => new GPUSegmentationTopologyCleanup({...props, ...overrides});
    expect(construct, message).toThrow(/^cleanup-check /);
    expect(construct, message).toThrow(message);
  }
  expect(getGPUSegmentationTopologyCleanupParameterValues()).toEqual(new Float32Array([0.5, 0]));
  expect(getGPUSegmentationTopologyCleanupParameterValues(0.25, 1)).toEqual(
    new Float32Array([0.25, 1])
  );
  for (const invalid of [-1, 2, NaN, Infinity, 2 ** -149, -(2 ** -149)]) {
    expect(() => getGPUSegmentationTopologyCleanupParameterValues(invalid)).toThrow(
      /^segmentation-topology-cleanup probabilityThreshold/
    );
    expect(() => getGPUSegmentationTopologyCleanupParameterValues(0.5, invalid)).toThrow(
      /^segmentation-topology-cleanup persistenceThreshold/
    );
  }
});

it('captures rules and destinations, and declares bounded reduction and component passes', () => {
  const {graph, props, words} = createFixture();
  const firstRule = {name: 'contact', firstClass: 1, secondClass: 2};
  props.forbiddenAdjacencies = [firstRule];
  props.maximumIterations = 3;
  const destination = props.output.classes;
  const contributor = new GPUSegmentationTopologyCleanup(props);
  firstRule.firstClass = 8;
  props.grid.width = 10;
  props.maximumIterations = 64;
  props.output.classes = words('mutated-destination');
  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.includes('-background-persistence-'))).toBe(true);
  expect(nodes.some(node => node.id.includes('-foreground-persistence-'))).toBe(true);
  const resolve = getWGSLKernelNodeRecord(graph, 'cleanup-check-resolve-adjacencies');
  expect(resolve?.source).toContain('const WIDTH: u32 = 5u;');
  expect(resolve?.source).toContain('lowerClass == 1u && upperClass == 2u');
  const selection = getWGSLKernelNodeRecord(graph, 'cleanup-check-break-instance-size-ties');
  expect(selection?.source).toContain('atomicMin(&winningRoots');
  const labels = getWGSLKernelNodeRecord(graph, 'cleanup-check-publish-labels');
  expect(labels?.bindings.find(binding => binding.name === 'classes')?.view).toBe(destination);
  const status = getWGSLKernelNodeRecord(graph, 'cleanup-check-publish-status');
  expect(getStorageBindingCount(status!.source)).toBe(8);
  for (const stage of ['foreground-cut', 'background-cut', 'instance', 'repair']) {
    const name = `cleanup-check-${stage}-components`;
    const initialize = getWGSLKernelNodeRecord(graph, `${name}-initialize`);
    expect(initialize?.source).toContain('let run = enabled[enabledOffset] != 0u');
    expect(initialize?.source).toContain('iterationCount[iterationCountOffset] = 0u');
    const propose = getWGSLKernelNodeRecord(graph, `${name}-round-0-propose`);
    expect(propose?.indirect).toBe(true);
    expect(propose?.bindings.find(binding => binding.name === 'roots')?.access).toBe('read');
    expect(propose?.source).toContain('atomicMin(&proposals');
    const apply = getWGSLKernelNodeRecord(graph, `${name}-round-0-apply`);
    expect(apply?.bindings.find(binding => binding.name === 'proposals')?.access).toBe('read');
  }

  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(/^cleanup-check .*target graph/);
});

it('accepts separately written words in one allocation and rejects co-bound aligned overlap', () => {
  const {graph, props, words} = createFixture(1, 1);
  const allocation = words('packed-output', 2);
  const classes = graph.createDataView(allocation.buffer, {format: 'uint32', length: 1});
  const secondWord = graph.createDataView(allocation.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: Uint32Array.BYTES_PER_ELEMENT
  });
  const compatible = {...props.output, classes, validity: secondWord};
  expect(() => new GPUSegmentationTopologyCleanup({...props, output: compatible})).not.toThrow();
  expect(
    () =>
      new GPUSegmentationTopologyCleanup({
        ...props,
        output: {...props.output, classes, instanceIds: secondWord}
      })
  ).toThrow(/aligned binding/);
  expect(
    () =>
      new GPUSegmentationTopologyCleanup({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, complete: classes, converged: secondWord}
        }
      })
  ).toThrow(/aligned binding/);
});

it('captures only the original indexed rule count despite custom iterators and growing getters', () => {
  const {graph, props} = createFixture();
  const firstRule = {name: 'first', firstClass: 1, secondClass: 2};
  const rules = [firstRule];
  Object.defineProperty(rules, Symbol.iterator, {
    value: function* () {
      for (let index = 0; index < 33; index++) {
        yield {name: String(index), firstClass: index + 100, secondClass: 1000};
      }
    }
  });
  Object.defineProperty(rules, 0, {
    get: () => {
      rules.push({name: 'appended', firstClass: 3, secondClass: 4});
      return firstRule;
    }
  });
  const contributor = new GPUSegmentationTopologyCleanup({...props, forbiddenAdjacencies: rules});
  recordWGSLKernelNodes(graph);
  contributor.getCommandNodes(graph);
  const resolve = getWGSLKernelNodeRecord(graph, 'cleanup-check-resolve-adjacencies');
  expect(resolve?.source).toContain('lowerClass == 1u && upperClass == 2u');
  expect(resolve?.source).not.toContain('upperClass == 1000u');
  expect(resolve?.source).not.toContain('lowerClass == 3u');
});

it('removes an entire short-lived island, keeps an exact cutoff, and keeps the larger instance piece', () => {
  // The peak at cell 2 dies at 3/8, so its lifetime is exactly 1/4.
  expect(
    computeTopologyCleanupOracle({...componentScene, persistenceThreshold: 0.25}).classes
  ).toEqual([0, 0, 2, 0, 3, 3, 0, 1, 1]);
  expect(
    computeTopologyCleanupOracle({...componentScene, persistenceThreshold: 0.375}).classes
  ).toEqual([0, 0, 0, 0, 3, 3, 0, 1, 1]);
  const joinedPeaks = {
    ...componentScene,
    width: 3,
    probabilities: [0.875, 0.5, 0.625],
    classes: [1, 1, 1],
    instances: [1, 1, 1],
    persistenceThreshold: 0.25
  };
  // The younger peak has lifetime 1/8, but already belongs to the elder's component at the cut.
  expect(computeTopologyCleanupOracle(joinedPeaks).classes).toEqual([1, 1, 1]);
});

it('uses the dual exterior to pair holes and protects diagonal openings and missing seams', () => {
  const shortHole = 16;
  const deepHole = 18;
  const afterShort = computeTopologyCleanupOracle({...holeScene, persistenceThreshold: 0.375});
  expect([
    afterShort.classes[0],
    afterShort.classes[shortHole],
    afterShort.classes[deepHole]
  ]).toEqual([0, 7, 0]);
  const afterBoth = computeTopologyCleanupOracle({...holeScene, persistenceThreshold: 0.75});
  expect([afterBoth.classes[0], afterBoth.classes[shortHole], afterBoth.classes[deepHole]]).toEqual(
    [0, 7, 7]
  );

  const probabilities = [...holeScene.probabilities];
  probabilities[8] = 0.375; // Diagonal escape from cell 16 through cell 8 to the exterior.
  expect(
    computeTopologyCleanupOracle({...holeScene, probabilities, persistenceThreshold: 0.75}).classes[
      shortHole
    ]
  ).toBe(0);
  const validity = Array<number>(35).fill(1);
  validity[12] = 0; // Missing diagonal neighbor of the deep hole.
  const masked = computeTopologyCleanupOracle({...holeScene, validity, persistenceThreshold: 0.75});
  expect([masked.classes[12], masked.classes[deepHole]]).toEqual([MISSING, 0]);
});

it('clears the lower-probability side, breaks contact and instance ties, and never wraps raster rows', () => {
  const cleaned = computeTopologyCleanupOracle(adjacencyScene);
  expect(cleaned.classes).toEqual([0, 0, 30, 0, 0, 50, 50, 0, 0, 0]);
  expect(cleaned.instanceIds).toEqual([0, 0, 2, 0, 0, 1, 1, 0, 0, 0]);
  expect(
    computeTopologyCleanupOracle({
      ...adjacencyScene,
      width: 2,
      height: 2,
      instanceCount: 2,
      probabilities: [0, 0.875, 0.75, 0],
      classes: [0, 10, 20, 0],
      instances: [0, 1, 2, 0]
    }).classes
  ).toEqual([0, 10, 20, 0]);
});

it('repairs the hole after pruning, chooses both donor labels, and withholds completion on conflict', () => {
  const repaired = computeTopologyCleanupOracle(reopenedHoleScene);
  expect([
    repaired.classes[9],
    repaired.classes[16],
    repaired.instanceIds[9],
    repaired.instanceIds[16]
  ]).toEqual([1, 1, 1, 1]);
  expect([repaired.instanceIds[6], repaired.instanceIds[13], repaired.instanceIds[20]]).toEqual([
    2, 2, 2
  ]);
  expect(repaired.complete).toBe(true);

  const donor = computeTopologyCleanupOracle(twoDonorScene);
  expect([donor.classes[16], donor.instanceIds[16]]).toEqual([10, 2]);

  const incompatible = computeTopologyCleanupOracle(incompatibleHoleScene);
  expect([incompatible.classes[16], incompatible.instanceIds[16]]).toEqual([0, 0]);
  expect(incompatible.complete).toBe(false);
});

it('treats subnormal inputs as missing while preserving signed zeros', () => {
  const oracle = computeTopologyCleanupOracle({
    width: 4,
    height: 1,
    probabilities: [-(2 ** -149), 2 ** -149, -0, 0],
    classes: [7, 7, 7, 7],
    instances: [1, 1, 1, 1],
    instanceCount: 1,
    probabilityThreshold: 0,
    noDataValue: 2 ** -149
  });
  expect(oracle.classes).toEqual([MISSING, MISSING, 7, 7]);
  expect(oracle.validity).toEqual([0, 0, 1, 1]);
});
