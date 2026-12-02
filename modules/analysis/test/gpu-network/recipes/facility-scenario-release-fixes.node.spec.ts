// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {addFacilityScenarioRecipe} from '../../../src/gpu-network/recipes/network-scenarios-recipe';
import {
  createNullWebGPUDevice,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

function createFixture(demandCount = 3, facilityCount = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  recordWGSLKernelNodes(graph);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `facility-release-${sequence++}`, format, length);
  const props = {
    id: 'facility-release',
    demand: view('float32', demandCount),
    supply: view('float32', facilityCount),
    facilityMask: view('uint32', facilityCount),
    parameters: view('float32', 4)
  };
  const matrix = {
    values: view('float32', demandCount * facilityCount),
    rowCount: facilityCount,
    columnCount: demandCount,
    startNodes: view('uint32', facilityCount),
    startsPerRow: 1,
    direction: 'target-to-start' as const,
    converged: view('uint32', 1),
    sourceComplete: view('uint32', 1),
    costLimit: view('float32', 1)
  };
  const run = (stage: string, data: Record<string, Uint32Array | Float32Array>) => {
    const record = getWGSLKernelNodeRecord(graph, `facility-release-${stage}`)!;
    const source = record.source
      .replace(/^\s*_\s*=[^;]*;/gm, '')
      .replace(/@workgroup_size\(\d+\)/, '@workgroup_size(1)')
      .replace(
        /workgroupIndex \* \d+u \+ localInvocationIndex/,
        'workgroupIndex + localInvocationIndex'
      );
    const bindings = Object.fromEntries(
      record.bindings.map((binding, index) => [index, data[binding.name]])
    );
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      'main',
      [record.invocationCount, 1, 1],
      {0: bindings},
      {constants: record.constants}
    );
  };
  return {device, graph, props, matrix, view, run};
}

it('confirms demand is uncovered when its only facility is closed and routing is incomplete', () => {
  const {device, graph, props, matrix, run} = createFixture(1, 1);
  try {
    addFacilityScenarioRecipe(graph, {
      ...props,
      matrix: {...matrix, sourceComplete: undefined, costLimit: undefined}
    });
    const converged = Uint32Array.of(0);
    const complete = Uint32Array.of(1);
    const parameters = Float32Array.of(1, 0, 0, 1);
    const nearest = new Float32Array(1);
    const facility = new Uint32Array(1);
    const covered = new Float32Array(1);
    const uncovered = new Float32Array(1);
    const unknown = new Float32Array(1);
    run('accessibility-complete', {costsComplete: converged, complete, parameters});
    for (const open of [1, 0, 1]) {
      run('nearest', {
        costs: Float32Array.of(1),
        mask: Uint32Array.of(open),
        nearest,
        facility,
        complete: converged
      });
      run('summary', {
        demand: Float32Array.of(7),
        nearest,
        parameters,
        covered,
        uncovered,
        unknown,
        complete,
        invalidValues: new Uint32Array(1)
      });
      expect(nearest[0]).toBe(open ? NaN : Infinity);
      expect(facility[0]).toBe(0xffffffff);
      expect([covered[0], uncovered[0], unknown[0]]).toEqual(open ? [0, 0, 7] : [0, 7, 0]);
      expect(converged[0]).toBe(0);
      expect(complete[0]).toBe(0);
    }
  } finally {
    device.destroy();
  }
});

it('classifies missing costs against live source evidence and the scoring threshold', () => {
  const {device, graph, props, matrix, run} = createFixture();
  try {
    addFacilityScenarioRecipe(graph, {...props, matrix});
    const routingComplete = new Uint32Array(1);
    const complete = new Uint32Array(1);
    const costLimit = Float32Array.of(2);
    const nearest = new Float32Array(3);
    const facility = new Uint32Array(3);
    const covered = new Float32Array(3);
    const uncovered = new Float32Array(3);
    const unknown = new Float32Array(3);
    const invalidValues = new Uint32Array(3);
    for (const scenario of [
      {
        sourceComplete: 0,
        threshold: 2,
        complete: 0,
        nearest: NaN,
        covered: [0, 0, 0],
        uncovered: [0, 0, 0],
        unknown: [2, 3, 0]
      },
      {
        sourceComplete: 1,
        threshold: 6,
        complete: 0,
        nearest: 2,
        covered: [2, 0, 0],
        uncovered: [0, 0, 0],
        unknown: [0, 3, 0]
      },
      {
        sourceComplete: 1,
        threshold: 2,
        complete: 1,
        nearest: 2,
        covered: [2, 0, 0],
        uncovered: [0, 3, 0],
        unknown: [0, 0, 0]
      }
    ]) {
      const parameters = Float32Array.of(scenario.threshold, 0, 0, 1);
      run('routing-complete', {
        converged: Uint32Array.of(1),
        sourceComplete: Uint32Array.of(scenario.sourceComplete),
        complete: routingComplete
      });
      run('accessibility-complete', {
        costsComplete: routingComplete,
        costLimit,
        complete,
        parameters
      });
      run('nearest', {
        costs: Float32Array.of(2, Infinity, Infinity, Infinity, Infinity, Infinity),
        mask: Uint32Array.of(1, 1),
        nearest,
        facility,
        complete: routingComplete,
        limit: costLimit
      });
      run('summary', {
        demand: Float32Array.of(2, 3, NaN),
        nearest,
        parameters,
        covered,
        uncovered,
        unknown,
        complete,
        invalidValues
      });
      expect(Array.from(complete)).toEqual([scenario.complete]);
      expect(Array.from(nearest)).toEqual([scenario.nearest, NaN, NaN]);
      expect(Array.from(facility)).toEqual([
        scenario.sourceComplete ? 0 : 0xffffffff,
        0xffffffff,
        0xffffffff
      ]);
      expect(Array.from(covered)).toEqual(scenario.covered);
      expect(Array.from(uncovered)).toEqual(scenario.uncovered);
      expect(Array.from(unknown)).toEqual(scenario.unknown);
      expect(Array.from(invalidValues)).toEqual([0, 0, 1]);
    }
  } finally {
    device.destroy();
  }
});

it('wires inherited matrix evidence and caller destinations through all dependent stages', () => {
  const {device, graph, props, matrix, view} = createFixture();
  const complete = view('uint32', 1);
  const unknownDemand = view('float32', 1);
  const readHorizon = {count: 0};
  const inheritedMatrix = Object.create({
    ...matrix,
    get costLimit() {
      readHorizon.count++;
      return matrix.costLimit;
    }
  }) as typeof matrix;
  const inheritedOutputs = Object.create({complete, unknownDemand}) as {
    complete: typeof complete;
    unknownDemand: typeof unknownDemand;
  };
  try {
    const result = addFacilityScenarioRecipe(graph, {
      ...props,
      matrix: inheritedMatrix,
      outputs: inheritedOutputs
    });
    expect(readHorizon.count).toBe(1);
    expect(result.intermediates['costs']).toBe(matrix.values);
    expect(result.outputs.complete).toBe(complete);
    expect(result.outputs.unknownDemand).toBe(unknownDemand);
    const binding = (stage: string, name: string) => {
      const record = getWGSLKernelNodeRecord(graph, `facility-release-${stage}`);
      expect(record).toBeDefined();
      return record?.bindings.find(current => current.name === name)?.view;
    };
    const routingComplete = binding('routing-complete', 'complete');
    expect(routingComplete).toBeDefined();
    expect(binding('routing-complete', 'converged')).toBe(matrix.converged);
    expect(binding('routing-complete', 'sourceComplete')).toBe(matrix.sourceComplete);
    expect(routingComplete).not.toBe(matrix.converged);
    expect(binding('nearest', 'complete')).toBe(routingComplete);
    expect(binding('nearest', 'limit')).toBe(matrix.costLimit);
    expect(binding('accessibility-complete', 'costsComplete')).toBe(routingComplete);
    expect(binding('accessibility-complete', 'costLimit')).toBe(matrix.costLimit);
    expect(binding('summary', 'complete')).toBe(complete);
    expect(result.status.stages.map(stage => [stage.stage, stage.status.complete])).toEqual([
      ['routing', routingComplete],
      ['accessibility', complete],
      ['demand-summary', complete]
    ]);
    for (const stage of ['routing-complete', 'nearest', 'summary', 'accessibility-complete']) {
      const record = getWGSLKernelNodeRecord(graph, `facility-release-${stage}`)!;
      expect(() => new WgslReflect(record.source)).not.toThrow();
      expect(getStorageBindingCount(record.source)).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

it('rejects malformed matrix evidence before declaring any stages and retains the raw costs path', () => {
  const {device, graph, props, matrix, view} = createFixture();
  try {
    for (const [invalidMatrix, message] of [
      [{...matrix, converged: undefined}, /facility-release.*matrix\.converged.*one uint32 row/],
      [{...matrix, converged: view('uint32', 2)}, /facility-release.*matrix\.converged rows/],
      [{...matrix, sourceComplete: view('float32', 1)}, /facility-release.*matrix\.sourceComplete/],
      [{...matrix, costLimit: view('float32', 2)}, /facility-release.*matrix\.costLimit rows/],
      [{...matrix, direction: 'start-to-target'}, /facility-release.*matrix\.direction/],
      [{...matrix, rowCount: 3}, /facility-release.*matrix\.rowCount/]
    ] as const) {
      expect(() =>
        addFacilityScenarioRecipe(graph, {...props, matrix: invalidMatrix as typeof matrix})
      ).toThrow(message);
    }
    expect(() =>
      addFacilityScenarioRecipe(graph, {...props, matrix, costs: matrix.values} as never)
    ).toThrow(/facility-release.*matrix and costs require exactly one/);
    expect(() =>
      addFacilityScenarioRecipe(graph, {...props, matrix, outputs: {complete: matrix.converged}})
    ).toThrow(/facility-release.*share buffers/);
    expect(getWGSLKernelNodeRecord(graph, 'facility-release-supply')).toBeUndefined();
    const result = addFacilityScenarioRecipe(graph, {...props, costs: matrix.values});
    expect(result.outputs.complete).toBeUndefined();
    expect(result.outputs.unknownDemand).toBeUndefined();
    expect(result.status.stages.map(stage => stage.stage)).toEqual(['demand-summary']);
  } finally {
    device.destroy();
  }
});

it.each([
  {axis: 'startNodes', inputIndex: 4},
  {axis: 'startRows', inputIndex: 5},
  {axis: 'targetNodes', inputIndex: 6}
] as const)('rejects matrix.$axis as outputs.nearestFacilities', ({axis, inputIndex}) => {
  const {device, graph, props, matrix, view} = createFixture(1, 1);
  const axisMatrix = {...matrix, startRows: view('uint32', 1), targetNodes: view('uint32', 1)};
  try {
    expect(() =>
      addFacilityScenarioRecipe(graph, {
        ...props,
        matrix: axisMatrix,
        outputs: {nearestFacilities: axisMatrix[axis]}
      })
    ).toThrow(
      `facility-release outputs must not share buffers with inputs: outputs[2] conflicts with inputs[${inputIndex}]`
    );
  } finally {
    device.destroy();
  }
});

it('rejects a separate nearestFacilities import of the matrix.targetNodes buffer', () => {
  const {device, graph, props, matrix} = createFixture(1, 1);
  const buffer = device.createBuffer({data: Uint32Array.of(1), usage: Buffer.STORAGE});
  try {
    const targetNodes = importGraphBuffer(graph, 'target-nodes', buffer, 'uint32');
    const nearestFacilities = importGraphBuffer(graph, 'nearest-facilities', buffer, 'uint32');
    expect(() =>
      addFacilityScenarioRecipe(graph, {
        ...props,
        matrix: {...matrix, targetNodes},
        outputs: {nearestFacilities}
      })
    ).toThrow(
      'facility-release outputs must not share buffers with inputs: outputs[2] conflicts with inputs[6]'
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});
