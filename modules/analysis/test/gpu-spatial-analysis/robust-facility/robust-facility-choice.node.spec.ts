// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  getGPURobustFacilityChoiceParameterValues,
  GPURobustFacilityChoice,
  type GPURobustFacilityChoiceProps
} from '../../../src/gpu-spatial-analysis/robust-facility/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BOUNDARY_ALPHA,
  BOUNDARY_COSTS,
  CANCELLATION_COSTS,
  computeRobustFacilityChoiceReference,
  DISTINCT_WINNERS_COSTS,
  FRACTIONAL_TAIL_ALPHA,
  ROUNDED_TIE_COSTS,
  WORST_SCENARIO_COSTS
} from './robust-facility-reference';

function createProps(decisionCount = 3, scenarioCount = 4) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'robust-facility-test'});
  const props = {
    decisionCount,
    scenarioCount,
    costs: createTransientView(graph, 'costs', 'float32', decisionCount * scenarioCount),
    parameters: createTransientView(graph, 'parameters', 'float32', 1),
    costsComplete: createTransientView(graph, 'costs-complete', 'uint32', 1),
    output: {
      scenarioMinimum: createTransientView(graph, 'scenario-minimum', 'float32', scenarioCount),
      regrets: createTransientView(graph, 'regrets', 'float32', decisionCount * scenarioCount),
      maximumRegret: createTransientView(graph, 'maximum-regret', 'float32', decisionCount),
      conditionalValueAtRisk: createTransientView(graph, 'tail-risk', 'float32', decisionCount),
      expectedCost: createTransientView(graph, 'expected-cost', 'float32', decisionCount),
      selectedDecisions: createTransientView(graph, 'selected-decisions', 'uint32', 3),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
      }
    }
  } satisfies GPURobustFacilityChoiceProps;
  return {graph, props};
}

describe('GPURobustFacilityChoice', () => {
  const id = 'robust-facility-choice';

  it('accepts the bounded shape and refuses each out-of-range count', () => {
    expect(() => new GPURobustFacilityChoice(createProps(2047, 256).props)).not.toThrow();
    const {props} = createProps();
    for (const decisionCount of [0, 1.5, 2048]) {
      expect(() => new GPURobustFacilityChoice({...props, decisionCount})).toThrow(
        `${id} decisionCount must be an integer in [1, 2047]`
      );
    }
    for (const scenarioCount of [0, 1.5, 257]) {
      expect(() => new GPURobustFacilityChoice({...props, scenarioCount})).toThrow(
        `${id} scenarioCount must be an integer in [1, 256]`
      );
    }
  });

  it('accepts status metadata and refuses a destination installed by a supported getter', () => {
    const {props} = createProps();
    const {output} = props;
    const labelledStatus = {...output.status, label: 'baseline'};
    expect(
      () => new GPURobustFacilityChoice({...props, output: {...output, status: labelledStatus}})
    ).not.toThrow();

    const mutatingStatus = {...output.status};
    let getterReads = 0;
    Object.defineProperty(mutatingStatus, 'complete', {
      get() {
        getterReads++;
        Object.defineProperty(mutatingStatus, 'overflow', {value: output.status.invalidCount});
        return output.status.complete;
      }
    });
    expect(
      () => new GPURobustFacilityChoice({...props, output: {...output, status: mutatingStatus}})
    ).toThrow(
      `${id} output.status.overflow was added or removed while output.status was being read`
    );
    expect(getterReads).toBe(1);
  });

  it('requires each named view to have the exact shape and packed format', () => {
    const {graph, props} = createProps();
    const oneWord = createTransientView(graph, 'one-word', 'uint32', 1);
    const twoWords = createTransientView(graph, 'two-words', 'uint32', 2);
    const oneFloat = createTransientView(graph, 'one-float', 'float32', 1);
    const twoFloats = createTransientView(graph, 'two-floats', 'float32', 2);
    const {output} = props;
    const replacements = {
      costs: (view: unknown) => ({...props, costs: view}),
      parameters: (view: unknown) => ({...props, parameters: view}),
      costsComplete: (view: unknown) => ({...props, costsComplete: view}),
      'output.scenarioMinimum': (view: unknown) => ({
        ...props,
        output: {...output, scenarioMinimum: view}
      }),
      'output.regrets': (view: unknown) => ({...props, output: {...output, regrets: view}}),
      'output.maximumRegret': (view: unknown) => ({
        ...props,
        output: {...output, maximumRegret: view}
      }),
      'output.conditionalValueAtRisk': (view: unknown) => ({
        ...props,
        output: {...output, conditionalValueAtRisk: view}
      }),
      'output.expectedCost': (view: unknown) => ({
        ...props,
        output: {...output, expectedCost: view}
      }),
      'output.selectedDecisions': (view: unknown) => ({
        ...props,
        output: {...output, selectedDecisions: view}
      }),
      'output.status.complete': (view: unknown) => ({
        ...props,
        output: {...output, status: {...output.status, complete: view}}
      }),
      'output.status.invalidCount': (view: unknown) => ({
        ...props,
        output: {...output, status: {...output.status, invalidCount: view}}
      })
    };
    const cases = [
      ['costs', 'float32', 12],
      ['parameters', 'float32', 1],
      ['costsComplete', 'uint32', 1],
      ['output.scenarioMinimum', 'float32', 4],
      ['output.regrets', 'float32', 12],
      ['output.maximumRegret', 'float32', 3],
      ['output.conditionalValueAtRisk', 'float32', 3],
      ['output.expectedCost', 'float32', 3],
      ['output.selectedDecisions', 'uint32', 3],
      ['output.status.complete', 'uint32', 1],
      ['output.status.invalidCount', 'uint32', 1]
    ] as const;
    for (const [port, format, length] of cases) {
      const wrongFormat = format === 'float32' ? 'uint32' : 'float32';
      const wrongFormatView = createTransientView(
        graph,
        `wrong-format-${port}`,
        wrongFormat,
        length
      );
      const wrongLengthView =
        length === 1
          ? format === 'float32'
            ? twoFloats
            : twoWords
          : format === 'float32'
            ? oneFloat
            : oneWord;
      const wrongFormatProps = replacements[port](wrongFormatView) as GPURobustFacilityChoiceProps;
      const wrongLengthProps = replacements[port](wrongLengthView) as GPURobustFacilityChoiceProps;
      expect(() => new GPURobustFacilityChoice(wrongFormatProps)).toThrow(
        `${id} ${port} must be packed, uint32-aligned ${format} GPU data`
      );
      expect(() => new GPURobustFacilityChoice(wrongLengthProps)).toThrow(
        `${id} ${port} must have ${length} rows`
      );
    }
    const storage = createTransientView(graph, 'strided-storage', 'float32', 24);
    const stridedCosts = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 12,
      byteStride: 8
    });
    expect(() => new GPURobustFacilityChoice({...props, costs: stridedCosts})).toThrow(
      `${id} costs must be packed, uint32-aligned float32 GPU data`
    );
  });

  it('refuses aliases, foreign views and unsupported status words', () => {
    const {graph, props} = createProps();
    const {output} = props;
    const missingOutput = {...props, output: null} as unknown as GPURobustFacilityChoiceProps;
    const missingStatus = {
      ...props,
      output: {...output, status: null}
    } as unknown as GPURobustFacilityChoiceProps;
    expect(() => new GPURobustFacilityChoice(missingOutput)).toThrow(
      `${id} output must contain the caller-owned views`
    );
    expect(() => new GPURobustFacilityChoice(missingStatus)).toThrow(
      `${id} output.status must contain complete and invalidCount`
    );
    const aliasedInput = {...props, output: {...output, regrets: props.costs}};
    const aliasedOutput = {...props, output: {...output, expectedCost: output.maximumRegret}};
    expect(() => new GPURobustFacilityChoice(aliasedInput)).toThrow(
      `${id} outputs must not share buffers with inputs: output.regrets conflicts with costs`
    );
    expect(() => new GPURobustFacilityChoice(aliasedOutput)).toThrow(
      `${id} output.maximumRegret chunk 0 and output.expectedCost chunk 0 aligned binding byte ranges must not overlap`
    );
    const status = {...output.status, overflow: output.status.invalidCount};
    expect(() => new GPURobustFacilityChoice({...props, output: {...output, status}})).toThrow(
      `${id} output.status.overflow has no writer; supported fields: complete, invalidCount`
    );
    const foreignCosts = createProps().props.costs;
    expect(() =>
      new GPURobustFacilityChoice({...props, costs: foreignCosts}).getCommandNodes(graph)
    ).toThrow(`${id} views must belong to the target graph`);
  });

  it.each([
    ['maxStorageBufferBindingSize', 32, 'decisionCount and scenarioCount scratch needs 36 bytes'],
    ['maxBufferSize', 32, 'scratch byteLength must be at most 32'],
    ['maxStorageBuffersPerShaderStage', 7, 'storage bindings per kernel must be at most 7'],
    ['maxComputeWorkgroupSizeX', 128, 'segmented reduction workgroupSize must be at most 128'],
    [
      'maxComputeWorkgroupStorageSize',
      8192,
      'cost accumulation workgroup storage bytes must be at most 8192'
    ]
  ] as const)('preflights %s before graph declaration', (limit, value, message) => {
    const {graph, props} = createProps(3, 1);
    Object.defineProperty(graph.device.limits, limit, {value});
    const contributor = new GPURobustFacilityChoice(props);
    expect(() => contributor.getCommandNodes(graph)).toThrow(`${id} ${message}`);
  });

  it('checks the representable alpha endpoints and packs one float32 word', () => {
    expect(getGPURobustFacilityChoiceParameterValues(-0)).toEqual(Float32Array.of(0));
    const largestAlpha = 1 - 2 ** -24;
    expect(getGPURobustFacilityChoiceParameterValues(largestAlpha)).toEqual(
      Float32Array.of(largestAlpha)
    );
    expect(getGPURobustFacilityChoiceParameterValues(FRACTIONAL_TAIL_ALPHA)).toEqual(
      Float32Array.of(0.625)
    );
    for (const alpha of [-Number.MIN_VALUE, 1 - 2 ** -27, 1, Infinity, NaN]) {
      expect(() => getGPURobustFacilityChoiceParameterValues(alpha)).toThrow(
        `${id} alpha must be in [0, 1) and round to a float32 value below 1`
      );
    }
  });

  it('snapshots views and shape and declares one portable sort plus bounded reductions', () => {
    const {graph, props} = createProps();
    const contributor = new GPURobustFacilityChoice(props);
    const originalCertificate = props.costsComplete;
    const originalComplete = props.output.status.complete;
    props.decisionCount = 20;
    props.scenarioCount = 1;
    props.costsComplete = createProps().props.costsComplete;
    props.output.status.complete = createProps().props.output.status.complete;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.constantsById.get(`${id}-prepare-costs`)).toMatchObject({
      DECISION_COUNT: 3,
      SCENARIO_COUNT: 4,
      INVOCATION_COUNT: 12
    });
    expect(
      kernels.get(`${id}-scenario-sort-bitonic-local-4`)?.match(/\bSortSegment\(/g)
    ).toHaveLength(3);
    expect(getStorageBindingCount(kernels.get(`${id}-publish-status`) ?? '')).toBe(8);
    for (const variant of ['publish-status', 'regret-profiles', 'publish-scores']) {
      const shader = kernels.get(`${id}-${variant}`);
      expect(shader).toContain('fn getNaN()');
      expect(shader).not.toContain('bitcast<f32>(0x7fc00000u)');
    }
    expect(nodes.find(node => node.id === `${id}-publish-status`)?.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({buffer: originalCertificate, usage: 'storage-read'}),
        expect.objectContaining({buffer: originalComplete, usage: 'storage-read-write'})
      ])
    );
  });
});

describe('robust facility choice exhaustive oracle', () => {
  it('distinguishes column regret from cost and fractional CVaR from quantile or rounded tail', () => {
    const result = computeRobustFacilityChoiceReference(
      DISTINCT_WINNERS_COSTS,
      FRACTIONAL_TAIL_ALPHA
    );
    expect(result.scenarioMinimum).toEqual([-8, -2, 10, 6]);
    expect(result.regrets).toEqual([0, 4, 4, 4, 6, 0, 1, 1, 7, 3, 0, 0]);
    expect(result.maximumRegret).toEqual([4, 6, 7]);
    expect(result.expectedCost).toEqual([4.5, 3.5, 4]);
    // Mean of the worst 1.5 scenarios: one full top loss and half of the next.
    expect(result.conditionalValueAtRisk).toEqual([38 / 3, 29 / 3, 26 / 3].map(Math.fround));
    expect(result.selectedDecisions).toEqual([0, 2, 1]);
  });

  it('uses the full mean at alpha zero and the maximum when the tail is smaller than a scenario', () => {
    expect(
      computeRobustFacilityChoiceReference(DISTINCT_WINNERS_COSTS, 0).conditionalValueAtRisk
    ).toEqual([4.5, 3.5, 4]);
    expect(
      computeRobustFacilityChoiceReference(DISTINCT_WINNERS_COSTS, 0.875).conditionalValueAtRisk
    ).toEqual([14, 11, 10]);
    const oneDecision = computeRobustFacilityChoiceReference([[-9]], 0.75);
    expect(oneDecision.regrets).toEqual([0]);
    expect(oneDecision.conditionalValueAtRisk).toEqual([-9]);
    expect(oneDecision.selectedDecisions).toEqual([0, 0, 0]);
  });

  it('retains exact dyadic terms through the risk, cancellation and tie fixtures', () => {
    const boundary = computeRobustFacilityChoiceReference(BOUNDARY_COSTS, BOUNDARY_ALPHA);
    expect(boundary.conditionalValueAtRisk).toEqual([-0.5, -0.25]);
    expect(boundary.selectedDecisions[1]).toBe(0);
    const cancellation = computeRobustFacilityChoiceReference(CANCELLATION_COSTS, 0);
    expect(cancellation.expectedCost).toEqual([0.25, 0.125]);
    expect(cancellation.conditionalValueAtRisk).toEqual([0.25, 0.125]);
    expect(cancellation.selectedDecisions.slice(1)).toEqual([1, 1]);
    const tie = computeRobustFacilityChoiceReference(ROUNDED_TIE_COSTS, 0);
    expect(tie.expectedCost).toEqual([1, 1]);
    expect(tie.selectedDecisions).toEqual([1, 0, 0]);
    const worst = computeRobustFacilityChoiceReference(WORST_SCENARIO_COSTS, 0.5);
    expect(worst.conditionalValueAtRisk).toEqual([1, -0.25]);
    expect(worst.selectedDecisions[1]).toBe(1);
  });
});
