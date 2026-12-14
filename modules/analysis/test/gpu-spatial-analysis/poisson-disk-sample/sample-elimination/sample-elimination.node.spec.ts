// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  computePoissonDiskSampleEliminationOnCPU,
  CPUPoissonDiskSampleEliminationOperation
} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/cpu-poisson-disk-sample-elimination-operation';
import {
  GPUPoissonDiskSampleEliminationOperation,
  type PoissonDiskSampleEliminationOperationProps
} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/gpu-poisson-disk-sample-elimination-operation';
import {
  GPUPoissonDiskSampleElimination,
  type GPUPoissonDiskSampleEliminationProps
} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/gpu-poisson-disk-sample-elimination';
import {getGPUPoissonDiskSampleEliminationParameterValues} from '../../../../src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/sample-elimination-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {makePoissonTestOutput} from '../poisson-disk-sample-test-utils';
import {
  getFourUnitCutoffArea,
  orderSampleEliminationOnCPU,
  PLANAR_COORDINATE_CLOUD,
  RECALCULATION_CLOUD,
  TIED_CLOUD,
  WEAK_WEIGHT_CASES,
  WEIGHT_LIMIT_CLOUD
} from './sample-elimination-oracle';

function makeFixture(candidateCount = 6, capacity = 6) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props: GPUPoissonDiskSampleEliminationProps = {
    id: 'elimination',
    candidatePositions: createTransientView(graph, 'candidates', 'float32x2', candidateCount),
    sampleCount: 4,
    domainArea: getFourUnitCutoffArea(4),
    output: makePoissonTestOutput(capacity, (name, format, length) =>
      createTransientView(graph, name, format, length)
    )
  };
  return {device, graph, props};
}

type Fixture = ReturnType<typeof makeFixture>;

function makeOperationProps(): PoissonDiskSampleEliminationOperationProps {
  return {
    id: 'elimination-operation',
    candidatePositions: 'candidates',
    domainArea: 10,
    sampleCount: 1,
    capacity: 1,
    output: {
      ids: 'ids',
      positions: 'positions',
      status: {
        count: 'count',
        requiredCount: 'required',
        overflow: 'overflow',
        complete: 'complete',
        unresolvedCount: 'unresolved',
        iterationCount: 'iterations',
        converged: 'converged',
        iterationLimitReached: 'limited',
        approximation: 'approximate'
      }
    }
  };
}

describe('weighted sample elimination construction', () => {
  it.each<[RegExp, (fixture: Fixture) => Partial<GPUPoissonDiskSampleEliminationProps>]>([
    [/domainArea must be a finite number in/, () => ({domainArea: 0})],
    [/domainArea must be a finite number in/, () => ({domainArea: Infinity})],
    [/domainArea must be a finite number in/, () => ({domainArea: 2 ** 101})],
    [/sampleCount must be an integer in \[0, 128\]/, () => ({sampleCount: -1})],
    [/sampleCount must be an integer in \[0, 128\]/, () => ({sampleCount: 1.5})],
    [/sampleCount must be an integer in \[0, 128\]/, () => ({sampleCount: 129})],
    [/maximumIterations must be an integer in \[0, 128\]/, () => ({maximumIterations: 129})],
    [/seed must be an integer in \[0, 4294967295\]/, () => ({seed: 2 ** 32})],
    [
      /does not support longitude-latitude coordinates/,
      () => ({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ],
    [
      /planar positions need the native metric/,
      () => ({spatialContext: {coordinateSpace: 'planar', metric: 'none'}})
    ],
    [/candidatePositions must be one packed view/, () => ({candidatePositions: undefined})],
    [
      /candidatePositions must be packed/,
      ({props}) => ({candidatePositions: props.output.ids as unknown as GraphDataView<'float32x2'>})
    ],
    [
      /candidatePositions rows must be an integer in \[0, 128\]/,
      ({graph}) => ({candidatePositions: createTransientView(graph, 'oversize', 'float32x2', 129)})
    ],
    [/parameters must have 2 rows/, ({props}) => ({parameters: props.output.status.count})],
    [
      /parameters must be packed/,
      ({props}) => ({parameters: props.candidatePositions as unknown as GraphDataView<'uint32'>})
    ],
    [/output must contain positions, ids and status/, () => ({output: undefined})],
    [
      /output\.status must contain the named uint32 scalars/,
      ({props}) => ({output: {...props.output, status: undefined!}})
    ],
    [
      /output\.status\.candidateOverflow is unsupported/,
      ({props}) => ({
        output: {
          ...props.output,
          status: Object.assign({}, props.output.status, {
            candidateOverflow: props.output.status.count
          })
        }
      })
    ],
    [
      /output\.ids must be one packed view/,
      ({props}) => ({output: {...props.output, ids: undefined!}})
    ],
    [
      /output\.ids must be packed/,
      ({props}) => ({
        output: {...props.output, ids: props.output.positions as unknown as GraphDataView<'uint32'>}
      })
    ],
    [
      /output\.ids capacity must be an integer in \[0, 1048576\]/,
      ({graph, props}) => ({
        output: {...props.output, ids: createTransientView(graph, 'oversize', 'uint32', 1048577)}
      })
    ],
    [
      /output\.positions must be packed/,
      ({props}) => ({
        output: {
          ...props.output,
          positions: props.output.ids as unknown as GraphDataView<'float32x2'>
        }
      })
    ],
    [
      /output\.positions must have 6 rows/,
      ({graph, props}) => ({
        output: {...props.output, positions: createTransientView(graph, 'short', 'float32x2', 5)}
      })
    ],
    [
      /output\.status\.count must have 1 rows/,
      ({props}) => ({
        output: {...props.output, status: {...props.output.status, count: props.output.ids}}
      })
    ],
    [
      /output\.status\.converged must be one packed view/,
      ({props}) => ({
        output: {...props.output, status: {...props.output.status, converged: undefined!}}
      })
    ],
    [
      /output\.status\.count must be packed/,
      ({graph, props}) => ({
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            count: createTransientView(
              graph,
              'status-float',
              'float32',
              1
            ) as unknown as GraphDataView<'uint32'>
          }
        }
      })
    ],
    [
      /outputs must not share buffers with inputs: output\.positions conflicts with candidatePositions/,
      ({props}) => ({output: {...props.output, positions: props.candidatePositions}})
    ],
    [
      /output\.status\.count and output\.status\.complete must not overlap/,
      ({props}) => ({
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.count}
        }
      })
    ]
  ])('refuses %s', (message, change) => {
    const fixture = makeFixture();
    try {
      expect(
        () => new GPUPoissonDiskSampleElimination({...fixture.props, ...change(fixture)})
      ).toThrow(new RegExp(`^elimination ${message.source}`));
    } finally {
      fixture.device.destroy();
    }
  });

  it('checks graph ownership and the pair-table binding before declaring nodes', () => {
    const {props, graph, device} = makeFixture(128);
    try {
      const contributor = new GPUPoissonDiskSampleElimination(props);
      expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
        /^elimination views must belong to the target graph/
      );
      Object.assign(device.limits, {maxStorageBufferBindingSize: 4096});
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        /^elimination candidatePositions pair weight matrix needs 65536 bytes in one binding \(limit 4096\)/
      );
    } finally {
      device.destroy();
    }
  });

  it('checks score storage when it is larger than the pair table', () => {
    const {props, graph, device} = makeFixture(3);
    try {
      props.sampleCount = 2;
      Object.assign(device.limits, {maxStorageBufferBindingSize: 56});
      const contributor = new GPUPoissonDiskSampleElimination(props);
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        /^elimination candidatePositions elimination scores needs 60 bytes in one binding \(limit 56\)/
      );
    } finally {
      device.destroy();
    }
  });

  it('keeps a bounded one-workgroup argmax and disarms excess rounds on the GPU', () => {
    const {props, graph, device} = makeFixture(128);
    try {
      props.sampleCount = 1;
      const count = props.output.status.count;
      const contributor = new GPUPoissonDiskSampleElimination(props);
      props.sampleCount = 64;
      props.output.status.count = props.output.status.complete;
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const rounds = nodes.filter(node => /^elimination-round-\d+$/.test(node.id));
      expect(rounds).toHaveLength(127);
      expect(rounds.every(node => node.condition?.source === 'gpu')).toBe(true);
      const publication = nodes.find(node => node.id === 'elimination-publish-cardinality');
      expect(
        publication?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === count &&
            resource.usage === 'storage-read-write'
        )
      ).toBe(true);
      const kernels = getParsedKernelSources(
        nodes.filter(node => !node.id.includes('-round-') || node.id.includes('-round-0'))
      );
      const firstRound = kernels.configurations.find(kernel =>
        /elimination-round-0$/.test(kernel.id)
      );
      expect(firstRound?.source).toMatch(/@workgroup_size\(128\)/);
      expect(firstRound?.source).toMatch(/workgroupBarrier\(\)/);
      expect(firstRound?.source).toMatch(
        /pairWeightsOffset \+ lane \* CANDIDATE_COUNT \+ removedRow/
      );
      const open = kernels.configurations.find(kernel => /elimination-open$/.test(kernel.id));
      expect(open?.constants['SAMPLE_COUNT']).toBe(1);
      expect(
        kernels.configurations.every(kernel => getStorageBindingCount(kernel.source) <= 8)
      ).toBe(true);
    } finally {
      device.destroy();
    }
  });

  it('accepts empty inputs, a zero-sized output and impossible requests within the declared limit', () => {
    const {props, graph, device} = makeFixture(0, 0);
    try {
      const candidateBuffer = props.candidatePositions.buffer;
      const idsBuffer = props.output.ids.buffer;
      const positionsBuffer = props.output.positions.buffer;
      props.candidatePositions = graph.createDataView(candidateBuffer, {
        format: 'float32x2',
        length: 0,
        byteOffset: candidateBuffer.byteLength
      });
      props.output.ids = graph.createDataView(idsBuffer, {
        format: 'uint32',
        length: 0,
        byteOffset: idsBuffer.byteLength
      });
      props.output.positions = graph.createDataView(positionsBuffer, {
        format: 'float32x2',
        length: 0,
        byteOffset: positionsBuffer.byteLength
      });
      const contributor = new GPUPoissonDiskSampleElimination(props);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.some(node => node.id.includes('-round-') || node.id.includes('-scatter'))).toBe(
        false
      );
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      props.candidatePositions = createTransientView(
        new GPUCommandGraph(device),
        'foreign-empty',
        'float32x2',
        0
      );
      const foreign = new GPUPoissonDiskSampleElimination(props);
      expect(() => foreign.getCommandNodes(graph)).toThrow(
        /^elimination views must belong to the target graph/
      );
    } finally {
      device.destroy();
    }
  });

  it('classifies raw coordinate and resident-area words before any floating-point conversion', () => {
    const {props, graph, device} = makeFixture();
    try {
      props.parameters = createTransientView(graph, 'parameters', 'uint32', 2);
      const kernels = getParsedKernelSources(
        new GPUPoissonDiskSampleElimination(props).getCommandNodes(graph)
      );
      const classify = kernels.get('elimination-classify');
      expect(classify).toContain('isFiniteValueBits(candidatePositions[base])');
      expect(classify).toContain('isFiniteValueBits(candidatePositions[base + 1u])');
      expect(classify).not.toContain('bitcast<f32>');
      const open = kernels.get('elimination-open');
      expect(open).toMatch(
        /let areaBits = parameters\[parametersOffset \+ 1u\];\s*\/\/[^\n]*\s*let valid = isFiniteValueBits\(areaBits\)/
      );
      expect(open).toMatch(
        /if \(SAMPLE_COUNT > 0u && total > SAMPLE_COUNT\) \{\s*let area = bitcast<f32>\(areaBits\)/
      );
    } finally {
      device.destroy();
    }
  });
});

describe.each([
  {name: 'GPU', Operation: GPUPoissonDiskSampleEliminationOperation, maximum: 128},
  {name: 'CPU', Operation: CPUPoissonDiskSampleEliminationOperation, maximum: 2048}
])('$name named sample elimination construction', ({Operation, maximum}) => {
  it.each<[string, Partial<PoissonDiskSampleEliminationOperationProps>, string]>([
    ['nonpositive area', {domainArea: 0}, 'domainArea must be a finite number in'],
    ['negative count', {sampleCount: -1}, `sampleCount must be an integer in [0, ${maximum}]`],
    [
      'count above the limit',
      {sampleCount: maximum + 1},
      `sampleCount must be an integer in [0, ${maximum}]`
    ],
    [
      'budget above the limit',
      {maximumIterations: maximum + 1},
      `maximumIterations must be an integer in [0, ${maximum}]`
    ],
    ['seed outside uint32', {seed: 2 ** 32}, 'seed must be an integer in [0, 4294967295]'],
    [
      'geographic coordinates',
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      'does not support longitude-latitude coordinates'
    ]
  ])('rejects %s before lowering', (_description, invalid, message) => {
    expect(() => new Operation({...makeOperationProps(), ...invalid})).toThrow(
      `elimination-operation ${message}`
    );
  });

  it('accepts its maximum count and budget', () => {
    expect(
      () =>
        new Operation({...makeOperationProps(), sampleCount: maximum, maximumIterations: maximum})
    ).not.toThrow();
  });

  it('rejects an omitted status destination', () => {
    type Status = PoissonDiskSampleEliminationOperationProps['output']['status'];
    const props = makeOperationProps();
    const status: Partial<Status> = {...props.output.status};
    delete status.count;
    expect(
      () => new Operation({...props, output: {...props.output, status: status as Status}})
    ).toThrow(/^elimination-operation outputs\.count\.value must be a non-empty graph value name/);
  });
});

describe('weighted sample elimination CPU reference', () => {
  it('updates sums after removing the first crowding maximum', () => {
    const area = getFourUnitCutoffArea(4);
    const oracle = orderSampleEliminationOnCPU(RECALCULATION_CLOUD, 4, area);
    expect(oracle.removedRows[0]).toBe(1);
    expect([3, 4]).toContain(oracle.removedRows[1]);
    const result = computePoissonDiskSampleEliminationOnCPU(RECALCULATION_CLOUD, {
      sampleCount: 4,
      domainArea: area,
      capacity: 6
    });
    expect([...result.ids.slice(0, 4)]).toEqual(oracle.retainedRows);
    expect(result.status).toEqual({
      count: 4,
      requiredCount: 4,
      overflow: 0,
      complete: 1,
      unresolvedCount: 0,
      iterationCount: 2,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
  });

  it('caps the close-pair weight enough to remove the center of a nearby cluster first', () => {
    const area = getFourUnitCutoffArea(5);
    const oracle = orderSampleEliminationOnCPU(WEIGHT_LIMIT_CLOUD, 5, area);
    expect(oracle.removedRows).toEqual([3]);
    const unlimited = orderSampleEliminationOnCPU(WEIGHT_LIMIT_CLOUD, 5, area, 0, Infinity, false);
    expect([0, 1]).toContain(unlimited.removedRows[0]);
    const result = computePoissonDiskSampleEliminationOnCPU(WEIGHT_LIMIT_CLOUD, {
      sampleCount: 5,
      domainArea: area,
      capacity: 5
    });
    expect([...result.ids]).toEqual([0, 1, 2, 4, 5]);
  });

  it.each(WEAK_WEIGHT_CASES)('retains the geometric endpoints $retainedRows', ({
    positions,
    retainedRows
  }) => {
    const area = getFourUnitCutoffArea(2);
    expect(orderSampleEliminationOnCPU(positions, 2, area).retainedRows).toEqual(retainedRows);
    const result = computePoissonDiskSampleEliminationOnCPU(positions, {
      sampleCount: 2,
      domainArea: area,
      capacity: 2
    });
    expect([...result.ids]).toEqual(retainedRows);
  });

  it('uses both planar axes when scoring a crowded cluster', () => {
    const area = getFourUnitCutoffArea(5);
    const retained = [0, 1, 2, 3, 5];
    expect(orderSampleEliminationOnCPU(PLANAR_COORDINATE_CLOUD, 5, area).retainedRows).toEqual(
      retained
    );
    const result = computePoissonDiskSampleEliminationOnCPU(PLANAR_COORDINATE_CLOUD, {
      sampleCount: 5,
      domainArea: area,
      capacity: 5
    });
    expect([...result.ids]).toEqual(retained);
  });

  it('orders zero-weight ties and respects resident parameter precedence', () => {
    const area = getFourUnitCutoffArea(6);
    const seed = 37;
    const oracle = orderSampleEliminationOnCPU(TIED_CLOUD, 6, area, seed);
    const result = computePoissonDiskSampleEliminationOnCPU(
      TIED_CLOUD,
      {sampleCount: 6, domainArea: area * 2, capacity: 6, seed: 12},
      getGPUPoissonDiskSampleEliminationParameterValues(area, seed)
    );
    expect([...result.ids]).toEqual(oracle.retainedRows);
  });

  it('publishes candidate shortages, capacity loss and budget exhaustion separately', () => {
    const shortage = computePoissonDiskSampleEliminationOnCPU(
      Float32Array.of(1, 0, NaN, 2, 3, 4, 5, Infinity),
      {sampleCount: 4, domainArea: 20, capacity: 3}
    );
    expect([...shortage.ids.slice(0, shortage.status.count)]).toEqual([0, 2]);
    expect(shortage.status).toMatchObject({
      count: 2,
      requiredCount: 2,
      unresolvedCount: 2,
      overflow: 0,
      complete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    const exhausted = computePoissonDiskSampleEliminationOnCPU(RECALCULATION_CLOUD, {
      sampleCount: 4,
      domainArea: 20,
      capacity: 3,
      maximumIterations: 0
    });
    expect([...exhausted.ids]).toEqual([0, 1, 2]);
    expect(exhausted.status).toMatchObject({
      count: 3,
      requiredCount: 6,
      unresolvedCount: 2,
      overflow: 1,
      complete: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });
    const empty = computePoissonDiskSampleEliminationOnCPU(RECALCULATION_CLOUD, {
      sampleCount: 0,
      domainArea: 20,
      capacity: 0,
      maximumIterations: 0
    });
    expect(empty.status).toMatchObject({count: 0, complete: 1, iterationCount: 0, converged: 1});
  });

  it('refuses malformed CPU row and parameter layouts', () => {
    const options = {sampleCount: 2, domainArea: 8, capacity: 2};
    expect(() => computePoissonDiskSampleEliminationOnCPU(Float32Array.of(1), options)).toThrow(
      /^poisson-disk-sample-elimination candidatePositions must contain two components per row/
    );
    expect(() =>
      computePoissonDiskSampleEliminationOnCPU(new Float32Array(4), options, Uint32Array.of(0))
    ).toThrow(/^poisson-disk-sample-elimination parameters must have 2 rows/);
  });
});
