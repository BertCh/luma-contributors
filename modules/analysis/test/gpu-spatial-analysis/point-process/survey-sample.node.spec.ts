// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {getGPUAnalysisOperator} from '../../../src/gpu-spatial-analysis/ontology/index';
import {
  GPUSpatialBalancedSample,
  type GPUSpatialBalancedSampleProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample';
import {
  computeSpatialSampleLocalVarianceOnCPU,
  GPUSpatialSampleLocalVariance,
  type GPUSpatialSampleLocalVarianceProps
} from '../../../src/gpu-spatial-analysis/point-process/index';
import {getSurveyReversePoolOrder} from '../../../src/gpu-spatial-analysis/point-process/survey-sample/survey-replacement-design';
import {getDeclaredNodes} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  auditKernelCase,
  formatKernelAuditFindings,
  getKernelAuditResultFailures
} from '../../analysis-core/kernel-audit/kernel-audit-runner';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  estimateSurveyVarianceOnCPU,
  orderSurveyPoolOnCPU,
  resolveSurveyPoolOnCPU
} from './survey-sample-reference';

it('publishes the local variance contributor with its reference tier and status', () => {
  expect(
    getGPUAnalysisOperator({
      package: '@luma-contributors/analysis/gpu-spatial-analysis',
      exportName: GPUSpatialSampleLocalVariance.name
    })
  ).toMatchObject({
    primaryCapability: 'point-process-inference-and-sampling',
    tier: 'reference',
    status: ['invalidCount'],
    limits: [{name: 'sites', maximum: 32}]
  });
});

it('pins the padded reverse order and skips unavailable reserves without changing the reserve list', () => {
  const hierarchy = [0, 1, 2, 3, 4, 5];
  expect(orderSurveyPoolOnCPU(hierarchy)).toEqual([0, 1, 3, 4, 2, 5]);
  expect(resolveSurveyPoolOnCPU(hierarchy, 3, Uint32Array.of(0, 2, 0, 1, 0, 1))).toEqual({
    sourceRows: [1, 3, 5],
    oversampleRows: [4, 2, 5],
    status: [3, 0]
  });
  expect(resolveSurveyPoolOnCPU(hierarchy, 3, Uint32Array.of(0, 2, 0, 1, 0, 0))).toEqual({
    sourceRows: [1, 3, 0xffffffff],
    oversampleRows: [4, 2, 5],
    status: [2, 3]
  });
});

it('enumerates the base inclusion frequency of every rank and every unequal ticket row', () => {
  const rankCounts = [0, 0, 0, 0, 0, 0];
  for (let phase = 0; phase < rankCounts.length; phase++) {
    for (const rank of getSurveyReversePoolOrder(rankCounts.length, phase).slice(0, 3))
      rankCounts[rank]++;
  }
  expect(rankCounts).toEqual([3, 3, 3, 3, 3, 3]);
  // Ticket intervals [0,1), [1,3), [3,6). Every pool has two units and chooses one base unit.
  const rowCounts = [0, 0, 0];
  for (const pool of [
    [0, 2],
    [1, 2],
    [1, 2]
  ]) {
    for (let phase = 0; phase < 2; phase++)
      rowCounts[pool[getSurveyReversePoolOrder(2, phase)[0]]]++;
  }
  expect(rowCounts).toEqual([1, 2, 3]);
});

it('derives local variance for four sites with a column correction, and sums separate neighborhoods', () => {
  const positions = Float32Array.of(0, 0, 1, 0, 3, 0, 7, 0);
  const probabilities = Float32Array.of(0.5, 0.5, 0.5, 0.5);
  // The impulse has weighted response 2. Its adjusted column is [.175, .175, .175, .475].
  // Summing 4*w*(1-w) over that column gives 2.73. Row normalization alone gives 2.04.
  expect(
    estimateSurveyVarianceOnCPU(positions, Float32Array.of(0, 0, 0, 1), probabilities)
  ).toBeCloseTo(2.73, 12);
  expect(
    estimateSurveyVarianceOnCPU(
      Float32Array.of(...positions, 100, 0, 101, 0, 103, 0, 107, 0),
      Float32Array.of(0, 0, 0, 1, 0, 0, 0, 2),
      new Float32Array(8).fill(0.5)
    )
  ).toBeCloseTo(13.65, 12);
  expect(
    estimateSurveyVarianceOnCPU(positions, Float32Array.of(2, 2, 2, 2), probabilities)
  ).toBeCloseTo(0, 12);
  expect(
    estimateSurveyVarianceOnCPU(Float32Array.of(0, 0), Float32Array.of(5), Float32Array.of(1))
  ).toBe(0);
  expect(
    estimateSurveyVarianceOnCPU(Float32Array.of(0, 0), Float32Array.of(5), Float32Array.of(0.5))
  ).toBeNaN();
});

it('validates replacement shape, writable views and aliasing before declaring graph nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const reserve = createTransientView(graph, 'reserve', 'uint32', 2);
    const mask = createTransientView(graph, 'response', 'uint32', 5);
    const props = {
      id: 'survey',
      positions: createTransientView(graph, 'frame-positions', 'float32x2', 5),
      frameIds: createTransientView(graph, 'frame-ids', 'uint32', 5),
      allocations: [{stratumId: 0, sampleCount: 2}],
      bounds: [0, 0, 1, 1],
      seed: 79,
      replacement: {oversampleCounts: [2], mask},
      output: {
        frameIds: createTransientView(graph, 'selected', 'uint32', 2),
        inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 2),
        designWeights: createTransientView(graph, 'weights', 'float32', 2),
        oversampleFrameIds: reserve,
        status: createTransientView(graph, 'selected-status', 'uint32', 2)
      }
    } satisfies GPUSpatialBalancedSampleProps;
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          replacement: {oversampleCounts: null as never}
        })
    ).toThrow(/^survey replacement\.oversampleCounts must be an array/);
    expect(
      () => new GPUSpatialBalancedSample({...props, replacement: {oversampleCounts: []}})
    ).toThrow(/^survey replacement\.oversampleCounts must have one entry per allocation/);
    for (const invalidCount of [-1, 0.5, 4, NaN]) {
      expect(
        () =>
          new GPUSpatialBalancedSample({
            ...props,
            replacement: {oversampleCounts: [invalidCount]}
          })
      ).toThrow(/^survey replacement\.oversampleCounts\[0\] must be an integer in \[0, 3\]/);
    }
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          strata: mask,
          allocations: [
            {stratumId: 0, sampleCount: 1},
            {stratumId: 1, sampleCount: 1}
          ],
          replacement: {oversampleCounts: [2, 2]}
        })
    ).toThrow(
      /^survey replacement\.oversampleCounts plus allocations sampleCount must be an integer in \[1, 5\]/
    );
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          replacement: {oversampleCounts: [2], mask: reserve}
        })
    ).toThrow(/^survey replacement\.mask must have exactly 5 rows/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          replacement: {oversampleCounts: [2], mask: props.positions as never}
        })
    ).toThrow(/^survey replacement\.mask must be packed.*uint32/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {...props.output, oversampleFrameIds: undefined}
        })
    ).toThrow(/^survey output\.oversampleFrameIds must be supplied exactly when/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          replacement: {oversampleCounts: [0], mask}
        })
    ).toThrow(/^survey output\.oversampleFrameIds must be supplied exactly when/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {...props.output, oversampleFrameIds: mask}
        })
    ).toThrow(/^survey output\.oversampleFrameIds must have exactly 2 rows/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {...props.output, sourceRows: mask}
        })
    ).toThrow(/^survey output\.sourceRows must have exactly 2 rows/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {...props.output, poolInclusionProbabilities: mask as never}
        })
    ).toThrow(/^survey output\.poolInclusionProbabilities must be packed.*float32/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {...props.output, sourceRows: reserve}
        })
    ).toThrow(/^survey .*must not overlap/);
    expect(
      () =>
        new GPUSpatialBalancedSample({
          ...props,
          output: {
            ...props.output,
            sourceRows: graph.createDataView(mask.buffer, {format: 'uint32', length: 2})
          }
        })
    ).toThrow(
      /^survey outputs must not share buffers with inputs: sourceRows conflicts with replacement\.mask/
    );

    const sample = new GPUSpatialBalancedSample(props);
    props.replacement.oversampleCounts[0] = 0;
    props.replacement.mask = reserve;
    expect(sample.props.replacement?.oversampleCounts).toEqual([2]);
    expect(sample.props.replacement?.mask).toBe(mask);
    const nodes = sample.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(sample.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual(
      expect.arrayContaining([
        'survey-select-0',
        'survey-replacement-0',
        'survey-publish-oversample',
        'survey-publish'
      ])
    );
    expect(nodes.find(node => node.id === 'survey-replacement-0')?.workload).toMatchObject({
      maximumInvocationCount: 1,
      variant: 'reverse-hierarchical-replacement'
    });
    const publisher = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id === 'survey-publish')
    )[0];
    expect(publisher.source).toMatch(
      /if \(row == 0xffffffffu\) \{[^}]*inclusion\[[^\]]+\] = missing;[^}]*weights\[[^\]]+\] = missing;[^}]*return;/
    );
    const ordinary = new GPUSpatialBalancedSample({
      ...props,
      id: 'ordinary',
      replacement: undefined,
      output: {...props.output, oversampleFrameIds: undefined}
    }).getCommandNodes(graph);
    expect(
      ordinary.some(node => node.id.includes('replacement') || node.id.includes('oversample'))
    ).toBe(false);
  } finally {
    device.destroy();
  }
});

it('audits the maximum variance shape and the replacement kernel with every binding', () => {
  const variance = auditKernelCase({
    exportName: 'GPUSpatialSampleLocalVariance',
    name: '32-site local variance',
    build: ({graph, view}) =>
      graph.add(
        new GPUSpatialSampleLocalVariance({
          positions: view('float32x2', 32),
          values: view('float32', 32),
          inclusionProbabilities: view('float32', 32),
          output: {
            variance: view('float32', 1),
            validity: view('uint32', 1),
            status: {invalidCount: view('uint32', 1)}
          }
        })
      )
  });
  const replacement = auditKernelCase({
    exportName: 'GPUSpatialBalancedSample',
    name: '4096-row replacement with resident response mask',
    build: context => {
      const {graph, view} = context;
      const sample = new GPUSpatialBalancedSample({
        positions: view('float32x2', 4096),
        frameIds: view('uint32', 4096),
        bounds: [0, 0, 1, 1],
        allocations: [{stratumId: 0, sampleCount: 2048}],
        parameters: view('uint32', 2),
        replacement: {oversampleCounts: [2048], mask: view('uint32', 4096)},
        output: {
          frameIds: view('uint32', 2048),
          sourceRows: view('uint32', 2048),
          oversampleFrameIds: view('uint32', 2048),
          inclusionProbabilities: view('float32', 2048),
          designWeights: view('float32', 2048),
          poolInclusionProbabilities: view('float32', 2048),
          poolDesignWeights: view('float32', 2048),
          status: view('uint32', 2)
        }
      });
      graph.add(sample);
      expect(getDeclaredNodes(context).length).toBeLessThanOrEqual(
        sample.estimatedCommandNodeCount
      );
    }
  });
  for (const result of [variance, replacement]) {
    const failures = getKernelAuditResultFailures(result);
    expect(failures, formatKernelAuditFindings(failures)).toEqual([]);
  }
});

it('validates local variance caps, input lengths, output formats and named status', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const wrongLength = createTransientView(graph, 'length-three', 'float32', 3);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 4);
    const props: GPUSpatialSampleLocalVarianceProps = {
      id: 'survey-variance',
      positions: createTransientView(graph, 'positions', 'float32x2', 4),
      values: createTransientView(graph, 'values', 'float32', 4),
      inclusionProbabilities: createTransientView(graph, 'probabilities', 'float32', 4),
      output: {
        variance: createTransientView(graph, 'variance', 'float32', 1),
        validity: createTransientView(graph, 'validity', 'uint32', 1),
        status: {invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)}
      }
    };
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          positions: createTransientView(graph, 'above-cap', 'float32x2', 33)
        })
    ).toThrow(/^survey-variance positions rows must be an integer in \[1, 32\]/);
    expect(() => new GPUSpatialSampleLocalVariance({...props, values: wrongLength})).toThrow(
      /^survey-variance values must have exactly 4 rows/
    );
    expect(
      () => new GPUSpatialSampleLocalVariance({...props, inclusionProbabilities: wrongLength})
    ).toThrow(/^survey-variance inclusionProbabilities must have exactly 4 rows/);
    expect(
      () => new GPUSpatialSampleLocalVariance({...props, values: wrongFormat as never})
    ).toThrow(/^survey-variance values must be packed.*float32/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          output: {...props.output, variance: wrongLength}
        })
    ).toThrow(/^survey-variance output\.variance must have exactly 1 rows/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          output: {...props.output, validity: wrongFormat}
        })
    ).toThrow(/^survey-variance output\.validity must have exactly 1 rows/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          output: {...props.output, status: {invalidCount: wrongFormat}}
        })
    ).toThrow(/^survey-variance output\.status\.invalidCount must have exactly 1 rows/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          output: {
            ...props.output,
            status: Object.assign({complete: props.output.validity}, props.output.status)
          }
        })
    ).toThrow(/^survey-variance .*output\.status\.complete/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          output: {...props.output, status: {invalidCount: props.output.validity}}
        })
    ).toThrow(/^survey-variance .*must not overlap/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'none'}
        })
    ).toThrow(/^survey-variance does not support the none metric/);
    expect(
      () => new GPUSpatialSampleLocalVariance({...props, positions: undefined as never})
    ).toThrow(/^survey-variance positions must be one packed view/);
    expect(
      () =>
        new GPUSpatialSampleLocalVariance({
          ...props,
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            frame: {id: 'equal-area', kind: 'local-lambert-equal-area'}
          }
        })
    ).toThrow(/^survey-variance measures distance/);
    const contributor = new GPUSpatialSampleLocalVariance(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.workload?.maximumInvocationCount)).toEqual([16, 4, 4, 1]);
    const estimate = getGPUCommandNodeKernelSources(nodes.slice(-1))[0];
    expect(estimate.source).toContain('quotientExponent > 128');
    expect(estimate.source).not.toContain('response / probability');
  } finally {
    device.destroy();
  }
});

it('rejects the signed negative bridge estimate despite having eight valid rows', () => {
  const positions = Float32Array.of(0, 0, -20, 0, -22, 0, -24, 0, 23, 0, 43, 0, 45, 0, 47, 0);
  const values = Float32Array.of(1 / 32, 0.5, 0.5, 0.5, 0, 0, 0, 0);
  const probabilities = Float32Array.of(1 / 32, 0.5, 0.5, 0.5, 1 / 32, 0.5, 0.5, 0.5);
  const bridgeWeight = -32 / 575;
  expect(estimateSurveyVarianceOnCPU(positions, values, probabilities)).toBeCloseTo(
    2 * bridgeWeight * (1 - bridgeWeight),
    10
  );
  const result = computeSpatialSampleLocalVarianceOnCPU(positions, values, probabilities);
  expect([...result.validity]).toEqual([0]);
  expect([...result.variance]).toEqual([NaN]);
  expect([...result.status.invalidCount]).toEqual([0]);
});
