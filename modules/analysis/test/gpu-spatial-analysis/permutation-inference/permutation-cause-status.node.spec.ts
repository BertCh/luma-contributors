// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPULocalPermutationTest,
  validateLocalPermutationSettings
} from '../../../src/gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test';
import {
  GPUGlobalPermutationTest,
  type GPUGlobalPermutationTestOutput
} from '../../../src/gpu-spatial-analysis/permutation-inference/gpu-global-permutation-test';
import {GPUQuantileLISA} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa';
import {GPULOSHResidualPermutationTest} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/gpu-losh-residual-permutation-test';
import {
  getGPUCommandNodeKernelSources,
  createNullWebGPUDevice,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

it('SSR-113 retains separately written cause ports without exceeding eight bindings', () => {
  for (const scope of ['local', 'global'] as const) {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
      createTransientView(graph, `status-${serial++}`, format, length);
    const sharedStatus = createTransientView(graph, 'shared-status', 'uint32', 193).buffer;
    const statusWord = (byteOffset: number) =>
      graph.createDataView(sharedStatus, {format: 'uint32', length: 1, byteOffset});
    const status = {
      overflow: statusWord(0),
      complete: scope === 'local' ? statusWord(256) : view('uint32', 1),
      invalidCount: view('uint32', 1),
      weightsOverflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      invalidInput: scope === 'local' ? statusWord(512) : view('uint32', 1)
    };
    const props = {
      weights: {
        offsets: view('uint32', 5),
        neighbors: view('uint32', 6),
        weights: view('float32', 6),
        status: {overflow: view('uint32', 1), candidateOverflow: view('uint32', 1)}
      },
      values: view('float32', 4),
      parameters: view('uint32', 4),
      maximumPermutations: 9
    };
    const ineligibleCount = statusWord(768);
    const contributor =
      scope === 'local'
        ? new GPULocalPermutationTest({
            ...props,
            statistic: 'localMoran',
            output: {
              exceedances: view('uint32', 4),
              pseudoPValues: view('float32', 4),
              permutationCounts: view('uint32', 4),
              status: {...status, neighborOverflow: view('uint32', 1), ineligibleCount}
            }
          })
        : new GPUGlobalPermutationTest({
            ...props,
            statistic: 'moran',
            output: {summary: view('float32', 12), status}
          });
    const nodes = contributor.getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    for (const [name, port] of Object.entries(status)) {
      expect(contributor.props.output.status?.[name as keyof typeof status]).toBe(port);
    }
    expect(sources.find(({id}) => id.endsWith('-cause-settings'))!.source).toContain(
      scope === 'local'
        ? 'u32(!isPermutationCountValid() || !isPermutationSignificanceValid())'
        : 'u32(!isPermutationCountValid())'
    );
    expect(sources.find(({id}) => id.endsWith('-count-validity'))!.source).toContain(
      'overflow[overflowOffset] = 0u;'
    );
    for (const suffix of [
      'cause-weights-0',
      'cause-candidates-0',
      'cause-settings',
      'count-validity',
      'invalid-clear'
    ])
      expect(sources.some(({id}) => id.endsWith(suffix))).toBe(true);
    if (contributor instanceof GPULocalPermutationTest) {
      // The maintainer decision of 2026-12-01 (item 5) requires classifying design exclusions.
      expect(contributor.props.output.status.ineligibleCount).toBe(ineligibleCount);
      expect(sources.filter(({id}) => id.includes('-eligibility-'))).toHaveLength(6);
      // WebGPU checks storage access on the whole buffer, even at distinct aligned offsets.
      const nodesUsingSharedStatus = nodes.flatMap(node => {
        const accesses = (node.resources ?? []).flatMap(resource =>
          'buffer' in resource &&
          'buffer' in resource.buffer &&
          resource.buffer.buffer === sharedStatus
            ? [resource.usage]
            : []
        );
        return accesses.length ? [{id: node.id, accesses}] : [];
      });
      expect(nodesUsingSharedStatus.some(({accesses}) => accesses.length === 2)).toBe(true);
      for (const {id, accesses} of nodesUsingSharedStatus)
        expect(new Set(accesses).size, id).toBe(1);
      expect(sources.find(({id}) => id.endsWith('-eligibility-publish'))?.source).toContain(
        'ineligibleCount[ineligibleCountOffset] = eligibility[eligibilityOffset];'
      );
      const withoutEligibility = new GPULocalPermutationTest({
        ...contributor.props,
        output: {
          ...contributor.props.output,
          status: {
            ...contributor.props.output.status,
            complete: undefined,
            ineligibleCount: undefined
          }
        }
      });
      expect(
        contributor.estimatedCommandNodeCount - withoutEligibility.estimatedCommandNodeCount
      ).toBe(6);
      expect(sources.some(({id}) => id.endsWith('cause-neighbors-0'))).toBe(true);
    } else {
      expect(sources.filter(({id}) => id.includes('-complete'))).toHaveLength(1);
    }
    for (const {id, source} of sources)
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    device.destroy();
  }
});

it.each([
  ['localMoran', 2],
  ['localG', 1],
  ['localJoinCount', 0]
] as const)('%s budgets exactly the requested eligibility passes', (statistic, evidenceNodes) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `budget-${serial++}`, format, length);
  const base = new GPULocalPermutationTest({
    weights: {
      offsets: view('uint32', 5),
      neighbors: view('uint32', 8),
      weights: view('float32', 8)
    },
    values: view('float32', 4),
    parameters: view('uint32', 4),
    maximumPermutations: 9,
    statistic,
    output: {
      exceedances: view('uint32', 4),
      pseudoPValues: view('float32', 4),
      status: {overflow: view('uint32', 1)}
    }
  });
  try {
    for (const destinations of [
      {complete: view('uint32', 1)},
      {ineligibleCount: view('uint32', 1)},
      {complete: view('uint32', 1), ineligibleCount: view('uint32', 1)}
    ]) {
      const contributor = new GPULocalPermutationTest({
        ...base.props,
        id: `budget-test-${serial++}`,
        output: {
          ...base.props.output,
          status: {...base.props.output.status, ...destinations}
        }
      });
      const expected = 3 + evidenceNodes + Number(Boolean(destinations.complete));
      const eligibilityNodes = contributor
        .getCommandNodes(graph)
        .filter(({id}) => id.includes('-eligibility-'));
      expect(eligibilityNodes).toHaveLength(expected);
      expect(contributor.estimatedCommandNodeCount - base.estimatedCommandNodeCount).toBe(expected);
      for (const {id, source} of getGPUCommandNodeKernelSources(eligibilityNodes))
        expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

it('rejects unknown permutation status keys in both tests and their wrappers', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `invalid-status-${serial++}`, format, length);
  const props = {
    weights: {
      offsets: view('uint32', 5),
      neighbors: view('uint32', 6),
      weights: view('float32', 6)
    },
    values: view('float32', 4),
    parameters: view('uint32', 4),
    maximumPermutations: 9
  };
  try {
    for (const scope of ['local', 'global'] as const) {
      const build = (requestedStatus: object) => {
        const status = {overflow: view('uint32', 1), ...requestedStatus};
        return scope === 'local'
          ? new GPULocalPermutationTest({
              ...props,
              statistic: 'localMoran',
              output: {exceedances: view('uint32', 4), pseudoPValues: view('float32', 4), status}
            })
          : new GPUGlobalPermutationTest({
              ...props,
              statistic: 'moran',
              output: {summary: view('float32', 12), status}
            });
      };
      for (const field of ['complete', 'overflow', 'invalidCount']) {
        expect(() => build({[field]: view('uint32', 2)})).toThrow(
          new RegExp(`${scope}-permutation-test.*output.status.${field}.*length`)
        );
      }
      expect(() => build({unresolvedCount: view('uint32', 1)})).toThrow(
        /output.status.unresolvedCount has no writer/
      );
      if (scope === 'local') {
        const ineligibleCount = view('uint32', 1);
        expect(build({ineligibleCount}).props.output.status).toHaveProperty(
          'ineligibleCount',
          ineligibleCount
        );
        expect(() => build({ineligibleCount: view('uint32', 2)})).toThrow(
          /output.status.ineligibleCount.*length/
        );
      } else {
        expect(() => build({ineligibleCount: view('uint32', 1)})).toThrow(
          /output.status.ineligibleCount has no writer/
        );
      }
    }
    const unsupportedGlobalOutput: GPUGlobalPermutationTestOutput = {
      summary: view('float32', 12),
      status: {
        // @ts-expect-error The global test has no local ineligible-row count.
        ineligibleCount: view('uint32', 1)
      }
    };
    expect(
      () =>
        new GPUGlobalPermutationTest({
          ...props,
          statistic: 'moran',
          output: unsupportedGlobalOutput
        })
    ).toThrow(/output.status.ineligibleCount has no writer/);

    const buildInference = (extraStatus: object) => ({
      exceedances: view('uint32', 4),
      pseudoPValues: view('float32', 4),
      status: {overflow: view('uint32', 1), ...extraStatus}
    });
    const buildQuantileLISA = (extraStatus: object) =>
      new GPUQuantileLISA({
        ...props,
        alternative: 'greater',
        quantileParameters: view('uint32', 2),
        output: {
          ...buildInference(extraStatus),
          membership: view('uint32', 4),
          boundaries: view('float32', 2),
          validCount: view('uint32', 1),
          classes: view('uint32', 4),
          invalidQuantile: view('uint32', 1)
        }
      });
    const buildLOSH = (extraStatus: object) =>
      new GPULOSHResidualPermutationTest({
        ...props,
        alternative: 'greater',
        output: {
          statistic: view('float32', 4),
          status: view('uint32', 4),
          inference: buildInference(extraStatus)
        }
      });
    expect(() => buildQuantileLISA({})).not.toThrow();
    expect(() => buildLOSH({})).not.toThrow();
    const ineligibleCount = view('uint32', 1);
    expect(buildLOSH({ineligibleCount}).props.output.inference.status.ineligibleCount).toBe(
      ineligibleCount
    );
    const extraStatus = {unresolvedCount: view('uint32', 1)};
    expect(() => buildQuantileLISA(extraStatus)).toThrow(
      'quantile-lisa output.status.unresolvedCount has no writer'
    );
    expect(() => buildLOSH(extraStatus)).toThrow(
      'losh-residual-permutation-test output.inference.status.unresolvedCount has no writer'
    );
  } finally {
    device.destroy();
  }
});

it('rejects unsupported weights evidence at the root and in child chunks', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `stopping-evidence-${serial++}`, format, length);
  const makeWeights = () => ({
    offsets: view('uint32', 3),
    neighbors: view('uint32', 2),
    weights: view('float32', 2)
  });
  const props = {
    values: view('float32', 2),
    parameters: view('uint32', 4),
    maximumPermutations: 9
  };
  try {
    for (const field of [
      'iterationLimitReached',
      'converged',
      'unresolvedCount',
      'requiredCount'
    ] as const) {
      const status = {complete: view('uint32', 1), [field]: view('uint32', 1)};
      const whole = {...makeWeights(), status};
      const chunked = {
        rowCount: 2,
        chunks: [{rowStart: 0, rowCount: 2, weights: whole}]
      };
      for (const [weights, path] of [
        [whole, 'weights.status'],
        [
          {...chunked, status, chunks: [{rowStart: 0, rowCount: 2, weights: makeWeights()}]},
          'weights.status'
        ],
        [chunked, 'weights.chunks[0].weights.status']
      ] as const) {
        expect(
          () =>
            new GPULocalPermutationTest({
              ...props,
              weights,
              statistic: 'localMoran',
              output: {
                exceedances: view('uint32', 2),
                pseudoPValues: view('float32', 2),
                status: {overflow: view('uint32', 1), complete: view('uint32', 1)}
              }
            })
        ).toThrow(`local-permutation-test ${path}.${field}`);
        expect(
          () =>
            new GPUGlobalPermutationTest({
              ...props,
              weights,
              statistic: 'moran',
              output: {summary: view('float32', 12), status: {complete: view('uint32', 1)}}
            })
        ).toThrow(`global-permutation-test ${path}.${field}`);
      }
    }
  } finally {
    device.destroy();
  }
});

it('VAL-08 exposes device-independent local permutation settings for composing parents', () => {
  expect(() =>
    validateLocalPermutationSettings('parent', {maximumPermutations: 9, maximumNeighbors: NaN})
  ).toThrow(/parent.*maximumNeighbors/);
  expect(() =>
    validateLocalPermutationSettings('parent', {maximumPermutations: 9, maximumNeighbors: 32})
  ).not.toThrow();
});
