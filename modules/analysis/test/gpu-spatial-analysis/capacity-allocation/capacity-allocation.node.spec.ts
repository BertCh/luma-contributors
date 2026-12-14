// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {validateGPUStatusPort} from '../../../src/analysis-core/contracts/status';
import {
  GPUCapacityConstrainedAllocation,
  type GPUCapacityConstrainedAllocationProps,
  getGPUCapacityConstrainedAllocationParameterValues,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS
} from '../../../src/gpu-spatial-analysis/capacity-allocation';
import {
  ALLOCATION_MASS_DIGIT_COUNT,
  ALLOCATION_MASS_WGSL
} from '../../../src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-mass-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CANCELLING_POWER_COST_FIXTURE,
  INDIVISIBLE_FIXTURE,
  OUTLYING_PERPENDICULAR_FIXTURE,
  QUANTILE_FIXTURE,
  solveCapacityAllocationOnCPU,
  SYMMETRIC_FIXTURE,
  WEIGHTED_FIXTURE
} from './capacity-allocation-oracle';

function createProps(graph = new GPUCommandGraph(createNullWebGPUDevice())) {
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const props: GPUCapacityConstrainedAllocationProps = {
    demandPositions: createTransientView(graph, 'demand-positions', 'float32x2', 8),
    demandMass: createTransientView(graph, 'demand-mass', 'float32', 8),
    facilityPositions: createTransientView(graph, 'facility-positions', 'float32x2', 2),
    capacities: createTransientView(graph, 'capacities', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 2),
    maximumIterations: 2,
    output: {
      facilityIds: createTransientView(graph, 'facility-ids', 'uint32', 8),
      achievedMass: createTransientView(graph, 'achieved-mass', 'float32', 2),
      weights: createTransientView(graph, 'weights', 'float32', 2),
      maximumRelativeCapacityError: createTransientView(graph, 'maximum-error', 'float32', 1),
      status: {
        iterationCount: scalar('iteration-count'),
        converged: scalar('converged'),
        iterationLimitReached: scalar('iteration-limit'),
        approximation: scalar('approximation'),
        validity: scalar('validity')
      }
    }
  };
  return {graph, props};
}

const ID = 'capacity-constrained-allocation';

describe('capacity-constrained allocation oracle', () => {
  it('places the one-dimensional boundary between the requested second and third samples', () => {
    const result = solveCapacityAllocationOnCPU(QUANTILE_FIXTURE);
    expect(result.facilityIds).toEqual([0, 0, 1, 1, 1, 1, 1, 1]);
    expect(result.achievedMass).toEqual([2, 6]);
    expect(result.weights).toEqual([0, 32]);
    expect(result.maximumRelativeCapacityError).toBe(0);
    expect(result.iterationCount).toBe(1);
    expect(result.converged).toBe(1);
    expect(result.iterationLimitReached).toBe(0);
  });

  it('uses weighted mass in three cells and gives symmetric uniform cells equal area', () => {
    const weighted = solveCapacityAllocationOnCPU(WEIGHTED_FIXTURE);
    expect(weighted.facilityIds).toEqual([0, 0, 1, 1, 1, 1, 1, 2, 2]);
    expect(weighted.achievedMass).toEqual([2, 6, 8]);
    expect(weighted.weights).toEqual([0, 5, 2.5]);
    const symmetric = solveCapacityAllocationOnCPU(SYMMETRIC_FIXTURE);
    expect(symmetric.facilityIds).toEqual([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]);
    expect(symmetric.achievedMass).toEqual([8, 8]);
    expect(symmetric.iterationCount).toBe(0);
  });

  it('retains a unit perpendicular cost difference beyond the precision of absolute squared costs', () => {
    const result = solveCapacityAllocationOnCPU(OUTLYING_PERPENDICULAR_FIXTURE);
    expect(result.facilityIds).toEqual([0, 1]);
    expect(result.achievedMass).toEqual([1, 1]);
    expect(result.iterationCount).toBe(0);
    expect(result.converged).toBe(1);
  });

  it('resolves a cancelling squared distance and weight to opposite assignments', () => {
    const result = solveCapacityAllocationOnCPU(CANCELLING_POWER_COST_FIXTURE);
    // At the updated weights the candidate cost minus the incumbent is -2 * L * x.
    expect(result.facilityIds).toEqual([0, 1]);
    expect(result.achievedMass).toEqual([1, 1]);
    expect(result.weights).toEqual([0, 2 ** 60]);
    expect(result.converged).toBe(1);
    expect(result.iterationCount).toBe(1);
  });

  it('publishes the initial result at zero budget and the last evaluated result when indivisible', () => {
    const initial = solveCapacityAllocationOnCPU({...QUANTILE_FIXTURE, maximumIterations: 0});
    expect(initial.achievedMass).toEqual([4, 4]);
    expect(initial.maximumRelativeCapacityError).toBe(1);
    expect(initial.iterationLimitReached).toBe(1);
    const exhausted = solveCapacityAllocationOnCPU(INDIVISIBLE_FIXTURE);
    expect(exhausted.facilityIds).toEqual([1]);
    expect(exhausted.achievedMass).toEqual([0, 3]);
    expect(exhausted.maximumRelativeCapacityError).toBe(1);
    expect(exhausted.iterationCount).toBe(1);
    expect(exhausted.converged).toBe(0);
    expect(exhausted.iterationLimitReached).toBe(1);
  });
});

it('rounds the production WGSL error quotient to binary32', () => {
  const errorFunction = ALLOCATION_MASS_WGSL.slice(
    ALLOCATION_MASS_WGSL.indexOf('fn getAllocationErrorBits(')
  );
  // Keep the quotient out of loop-filled private arrays. Some GPU back ends can lose those stores.
  expect(errorFunction).not.toMatch(/array\s*</);
  // Residual numerators are exact multiples of 2^-149. Capacities are binary32 values.
  const unitMass = 1n << 149n;
  const overflowMidpoint = 4n * unitMass - (1n << 126n);
  const cases = [
    {residual: 0n, capacity: 1, bits: 0},
    {residual: unitMass, capacity: 1, bits: 0x3f800000},
    {residual: unitMass, capacity: 3, bits: 0x3eaaaaab},
    {residual: unitMass, capacity: 2 ** 26, bits: 0x32800000},
    {residual: (5n * unitMass) / 2n, capacity: 4, bits: 0x3f200000},
    {
      residual: 12n * unitMass - (7n << 125n) - (3n << 23n),
      capacity: 3 * 2 ** -126,
      bits: 0x7f7fffff
    },
    {residual: overflowMidpoint - 1n, capacity: 2 ** -126, bits: 0x7f7fffff},
    {residual: overflowMidpoint, capacity: 2 ** -126, bits: 0x7f800000},
    {residual: 1n << 99n, capacity: 2 ** 100, bits: 0},
    {residual: 3n << 99n, capacity: 2 ** 100, bits: 2},
    {residual: (1n << 249n) - (1n << 23n), capacity: 2 ** -126, bits: 0x7f800000}
  ];
  const residualDigits = Uint32Array.from(
    cases.flatMap(({residual}) =>
      Array.from({length: ALLOCATION_MASS_DIGIT_COUNT}, (_, digit) =>
        Number((residual >> BigInt(digit * 8)) & 0xffn)
      )
    )
  );
  const capacities = Float32Array.from(cases.map(({capacity}) => capacity));
  const outputs = new Uint32Array(cases.length);
  const source = /* wgsl */ `
${ALLOCATION_MASS_WGSL}
@group(0) @binding(0) var<storage, read> residualDigits: array<u32>;
@group(0) @binding(1) var<storage, read> capacityBits: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) invocation: vec3u) {
  let row = invocation.x;
  var residual: AllocationMass;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    residual[digit] = residualDigits[row * MASS_DIGIT_COUNT + digit];
  }
  outputs[row] = getAllocationErrorBits(residual, capacityBits[row]);
}`;
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', [cases.length, 1, 1], {
    0: {0: residualDigits, 1: new Uint32Array(capacities.buffer), 2: outputs}
  });
  expect([...outputs]).toEqual(cases.map(({bits}) => bits));
});

describe('GPUCapacityConstrainedAllocation construction', () => {
  it('uses the shared uint32 status layout with a separate float32 diagnostic', () => {
    const {props} = createProps();
    expect(() => new GPUCapacityConstrainedAllocation(props)).not.toThrow();
    expect(() => validateGPUStatusPort(ID, props.output.status)).not.toThrow();
    expect(props.output.maximumRelativeCapacityError.format).toBe('float32');
  });

  it.each([-1, 0.5, 129, Infinity])('refuses maximumIterations %s', maximumIterations => {
    const {props} = createProps();
    expect(() => new GPUCapacityConstrainedAllocation({...props, maximumIterations})).toThrow(
      `${ID} maximumIterations must be an integer in [0, 128]`
    );
  });

  it.each([
    ['demandPositions', 0, 262144],
    ['demandPositions', 262145, 262144],
    ['facilityPositions', 0, 64],
    ['facilityPositions', 65, 64]
  ] as const)('enforces %s row count %s', (name, length, maximum) => {
    const {graph, props} = createProps();
    props[name] = createTransientView(graph, 'invalid-positions', 'float32x2', length);
    expect(() => new GPUCapacityConstrainedAllocation(props)).toThrow(
      `${ID} ${name}.length must be an integer in [1, ${maximum}]`
    );
  });

  it('requires packed float32x2 coordinates and rejects incompatible spatial contexts', () => {
    const {graph, props} = createProps();
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 8);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          demandPositions: wrongFormat as unknown as GraphDataView<'float32x2'>
        })
    ).toThrow(/capacity-constrained-allocation demandPositions must be packed.*float32x2/);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(`${ID} spatialContext does not support longitude-latitude coordinates`);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'none'}
        })
    ).toThrow(`${ID} spatialContext does not support the none metric`);
  });

  it.each([
    ['demandMass', 'float32', 8],
    ['capacities', 'float32', 2],
    ['parameters', 'float32', 2]
  ] as const)('checks the packed %s length', (name, format, length) => {
    const {graph, props} = createProps();
    props[name] = createTransientView(graph, 'wrong-length', format, length + 1);
    expect(() => new GPUCapacityConstrainedAllocation(props)).toThrow(
      `${ID} ${name} must have ${length} rows`
    );
  });

  it.each([
    ['facilityIds', 'uint32', 8],
    ['achievedMass', 'float32', 2],
    ['weights', 'float32', 2],
    ['maximumRelativeCapacityError', 'float32', 1]
  ] as const)('checks the packed output %s length', (name, format, length) => {
    const {graph, props} = createProps();
    const wrongLength = createTransientView(graph, 'wrong-length', format, length + 1);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, [name]: wrongLength}
        })
    ).toThrow(`${ID} output.${name} must have ${length} rows`);
  });

  it.each([
    ['iterationCount', 'uint32'],
    ['converged', 'uint32'],
    ['iterationLimitReached', 'uint32'],
    ['approximation', 'uint32'],
    ['validity', 'uint32']
  ] as const)('requires exactly one scalar row for status.%s', (name, format) => {
    const {graph, props} = createProps();
    const wrongLength = createTransientView(graph, 'wrong-length', format, 2);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, status: {...props.output.status, [name]: wrongLength}}
        })
    ).toThrow(`${ID} output.status.${name} must have 1 rows`);
  });

  it('rejects absent maps, unknown status fields and output aliases', () => {
    const {props} = createProps();
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: undefined as unknown as GPUCapacityConstrainedAllocationProps['output']
        })
    ).toThrow(`${ID} output must supply caller-owned views`);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, status: undefined as unknown as typeof props.output.status}
        })
    ).toThrow(`${ID} output.status must supply five uint32 scalar views`);
    const oldStatus = {
      ...props.output.status,
      maximumRelativeCapacityError: props.output.maximumRelativeCapacityError
    };
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, status: oldStatus}
        })
    ).toThrow(`${ID} output.status.maximumRelativeCapacityError has no writer`);
    const status = {...props.output.status, complete: props.output.status.validity};
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, status}
        })
    ).toThrow(`${ID} output.status.complete has no writer; supported fields are`);
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, achievedMass: props.capacities}
        })
    ).toThrow(
      `${ID} outputs must not share buffers with inputs: output.achievedMass conflicts with capacities`
    );
    expect(
      () =>
        new GPUCapacityConstrainedAllocation({
          ...props,
          output: {...props.output, weights: props.output.achievedMass}
        })
    ).toThrow(`${ID} output.weights must use a buffer distinct from output.achievedMass`);
  });

  it('refuses foreign graph inputs and device binding limits before allocating scratch', () => {
    const {graph, props} = createProps();
    expect(() =>
      new GPUCapacityConstrainedAllocation(props).getCommandNodes(
        new GPUCommandGraph(createNullWebGPUDevice())
      )
    ).toThrow(/capacity-constrained-allocation views must belong to the target graph/);
    const limitedDevice = createNullWebGPUDevice();
    Object.defineProperty(limitedDevice, 'limits', {
      value: {...limitedDevice.limits, maxComputeWorkgroupSizeX: 32}
    });
    const limited = createProps(new GPUCommandGraph(limitedDevice));
    expect(() =>
      new GPUCapacityConstrainedAllocation(limited.props).getCommandNodes(limited.graph)
    ).toThrow(`${ID} demandPositions and facilityPositions require 64 workgroup invocations`);
    expect(new GPUCapacityConstrainedAllocation(props).getCommandNodes(graph)).toHaveLength(19);
  });

  it('packs the per-frame controls and rejects invalid float32 values and target shapes', () => {
    expect([...getGPUCapacityConstrainedAllocationParameterValues(64, 0.125)]).toEqual([64, 0.125]);
    expect(() => getGPUCapacityConstrainedAllocationParameterValues(0)).toThrow(
      `${ID} stepSize must be a finite number in [`
    );
    expect(() => getGPUCapacityConstrainedAllocationParameterValues(1, NaN)).toThrow(
      `${ID} relativeTolerance must be a finite number in [0, 1]`
    );
    expect(() =>
      getGPUCapacityConstrainedAllocationParameterValues(1, 0, new Float32Array(1))
    ).toThrow(`${ID} target must have 2 rows`);
  });

  it('snapshots the budget and nested output view identities and gates every round pass', () => {
    const {graph, props} = createProps();
    const published = props.output.status.converged;
    const producer = new GPUCapacityConstrainedAllocation(props);
    props.maximumIterations = 0;
    props.output.status.converged = props.output.status.validity;
    graph.add({
      getCommandNodes(targetGraph) {
        const nodes = producer.getCommandNodes(targetGraph);
        expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
        const roundNodes = nodes.filter(node => node.id.includes('-round-'));
        expect(roundNodes).toHaveLength(14);
        expect(roundNodes.every(node => node.condition?.source === 'gpu')).toBe(true);
        for (const node of roundNodes.filter(node => node.id.endsWith('-measure'))) {
          const condition = node.condition;
          expect(condition?.source).toBe('gpu');
          if (condition?.source !== 'gpu') throw new Error('expected a GPU dispatch gate');
          expect(
            node.resources?.some(
              resource =>
                'buffer' in resource &&
                'buffer' in resource.buffer &&
                resource.buffer.buffer === condition.buffer &&
                resource.usage === 'storage-read-write'
            )
          ).toBe(false);
        }
        expect(
          nodes.at(-1)?.resources?.some(use => 'buffer' in use && use.buffer === published)
        ).toBe(true);
        const shaders = getParsedKernelSources(nodes);
        expect(shaders.get(`${ID}-round-0-assign`)).toContain(
          'return isExactAllocationPowerLower(position, site, bestSite, weight, bestWeight);'
        );
        return nodes;
      }
    });
  });

  it('stores non-finite sentinels as float32 bits without converting them in WGSL', () => {
    const {graph, props} = createProps();
    const producer = new GPUCapacityConstrainedAllocation({...props, maximumIterations: 0});
    const shaders = getParsedKernelSources(producer.getCommandNodes(graph));
    expect(shaders.get(`${ID}-initialize`)).toContain(
      'var<storage, read_write> weightBits: array<u32>'
    );
    expect(shaders.get(`${ID}-round-0-assign`)).toContain(
      'if (encodedWeight == NEGATIVE_INFINITY_BITS)'
    );
    expect(shaders.get(`${ID}-publish-result`)).toContain(
      'var<storage, read_write> weightsOut: array<u32>'
    );
    expect(shaders.get(`${ID}-publish-result`)).toContain('select(QUIET_NAN_BITS, weightBits');
    expect(shaders.get(`${ID}-publish-status`)).toContain(
      'var<storage, read_write> errorOut: array<u32>'
    );
    expect(shaders.get(`${ID}-publish-status`)).toContain('select(POSITIVE_INFINITY_BITS, state');
  });

  it('keeps maximal configurations within the declared command budget', () => {
    const {graph, props} = createProps();
    const demandCount = 262144;
    const facilityCount = 64;
    const producer = new GPUCapacityConstrainedAllocation({
      ...props,
      maximumIterations: GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS,
      demandPositions: createTransientView(graph, 'max-demand-pos', 'float32x2', demandCount),
      demandMass: createTransientView(graph, 'max-demand-mass', 'float32', demandCount),
      facilityPositions: createTransientView(graph, 'max-facility-pos', 'float32x2', facilityCount),
      capacities: createTransientView(graph, 'max-capacities', 'float32', facilityCount),
      output: {
        ...props.output,
        facilityIds: createTransientView(graph, 'max-facility-ids', 'uint32', demandCount),
        achievedMass: createTransientView(graph, 'max-achieved-mass', 'float32', facilityCount),
        weights: createTransientView(graph, 'max-weights', 'float32', facilityCount)
      }
    });
    expect(producer.getCommandNodes(graph)).toHaveLength(producer.estimatedCommandNodeCount);
  });
});
