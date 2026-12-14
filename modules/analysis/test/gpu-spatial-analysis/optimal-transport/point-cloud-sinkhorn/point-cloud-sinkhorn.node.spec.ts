// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUPointCloudSinkhornParameterValues,
  GPUPointCloudSinkhorn,
  GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
  type GPUPointCloudSinkhornProps
} from '../../../../src/gpu-spatial-analysis/optimal-transport/point-cloud-sinkhorn/index';
import {createNullWebGPUDevice} from '../../../utils/gpu-contributor-test-utils';
import {
  ANALYTIC_LINE_CLOUDS,
  computeDensePointCloudTransport,
  getAnalyticLineDiagonal
} from './point-cloud-sinkhorn-reference';

function makeProps(graph: GPUCommandGraph, sourceCount = 3, targetCount = 2) {
  const float = (name: string, length = 1) => createTransientView(graph, name, 'float32', length);
  const unsigned = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    id: 'cloud',
    maximumIterations: 2,
    sourcePositions: createTransientView(graph, 'source-position', 'float32x2', sourceCount),
    targetPositions: createTransientView(graph, 'target-position', 'float32x2', targetCount),
    sourceMass: float('source-mass', sourceCount),
    targetMass: float('target-mass', targetCount),
    parameters: float('parameters', GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH),
    output: {
      sourceLogMass: float('source-log', sourceCount),
      sourcePotential: float('source-potential', sourceCount),
      sourceMarginal: float('source-marginal', sourceCount),
      targetLogMass: float('target-log', targetCount),
      targetPotential: float('target-potential', targetCount),
      targetMarginal: float('target-marginal', targetCount),
      transportCost: float('cost'),
      marginalError: float('error'),
      validity: unsigned('validity'),
      status: {
        converged: unsigned('converged'),
        iterationLimitReached: unsigned('limit'),
        iterationCount: unsigned('iterations'),
        invalidCount: unsigned('invalid')
      }
    }
  } satisfies GPUPointCloudSinkhornProps;
}

it('matches the dense oracle to a closed-form 1D coupling and the one-to-many transport plan', () => {
  const answer = computeDensePointCloudTransport(ANALYTIC_LINE_CLOUDS, 100);
  const diagonal = getAnalyticLineDiagonal();
  expect(answer.plan[0][0]).toBeCloseTo(diagonal, 12);
  expect(answer.plan[1][1]).toBeCloseTo(diagonal, 12);
  expect(answer.plan[1][0]).toBeCloseTo(0.5 - diagonal, 12);
  expect(answer.transportCost).toBeCloseTo(5 * diagonal + 17 * (0.5 - diagonal), 12);
  expect(answer.marginalError).toBeLessThan(1e-12);
  // With one source, the unique balanced 1D coupling is [1/4, 3/4] even with epsilon = 1
  // and an underflowing unscaled Gibbs row exp(-900), exp(-961).
  const oneRow = computeDensePointCloudTransport(
    {
      sourcePositions: [[0, 0]],
      targetPositions: [
        [30, 0],
        [31, 0]
      ],
      sourceMass: [5],
      targetMass: [2, 6],
      epsilon: 1
    },
    1
  );
  expect(oneRow.plan[0][0]).toBeCloseTo(0.25, 12);
  expect(oneRow.plan[0][1]).toBeCloseTo(0.75, 12);
  expect(oneRow.transportCost).toBeCloseTo(945.75, 9);
});

it('rejects invalid shapes, layouts, budgets, contexts, statuses and aliases with named errors', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const reject = (patch: Partial<GPUPointCloudSinkhornProps>, message: RegExp) =>
      expect(() => new GPUPointCloudSinkhorn({...props, ...patch})).toThrow(message);
    for (const maximumIterations of [0, 1.5, 1001]) {
      reject({maximumIterations}, /^cloud maximumIterations.*1.*1000/);
    }
    for (const sourceCount of [0, 16385]) {
      reject(
        {
          sourcePositions: createTransientView(
            graph,
            `size-${sourceCount}`,
            'float32x2',
            sourceCount
          )
        },
        /^cloud sourcePositions.length.*1.*16384/
      );
    }
    reject(
      {sourcePositions: props.sourceMass as unknown as GraphDataView<'float32x2'>},
      /^cloud sourcePositions.*packed.*float32x2/
    );
    reject({targetMass: props.sourceMass}, /^cloud targetMass must have 2 rows/);
    reject({parameters: props.output.transportCost}, /^cloud parameters must hold at least 4/);
    reject(
      {parameters: props.output.validity as unknown as GraphDataView<'float32'>},
      /^cloud parameters.*packed.*float32/
    );
    reject(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /^cloud .*native|^cloud .*none/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^cloud .*longitude-latitude/
    );
    reject(
      {output: {...props.output, sourceMarginal: props.output.targetMarginal}},
      /^cloud output.sourceMarginal must have 3 rows/
    );
    reject(
      {output: {...props.output, transportCost: props.output.targetMarginal}},
      /^cloud output.transportCost must have 1 rows/
    );
    reject(
      {output: {...props.output, targetPotential: props.targetMass}},
      /^cloud outputs must not share buffers with inputs: output.targetPotential conflicts with targetMass/
    );
    reject(
      {output: {...props.output, sourcePotential: props.output.sourceLogMass}},
      /^cloud .*sourceLogMass.*sourcePotential.*overlap/
    );
    reject(
      {
        output: {
          ...props.output,
          validity: props.output.marginalError as unknown as GraphDataView<'uint32'>
        }
      },
      /^cloud output.validity.*packed.*uint32/
    );
    reject(
      {
        output: {
          ...props.output,
          validity: createTransientView(graph, 'invalid-scalar', 'uint32', 2)
        }
      },
      /^cloud output.validity must have 1 rows/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            converged: undefined
          } as unknown as typeof props.output.status
        }
      },
      /^cloud output.status.converged.*one packed uint32/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            invalidCount: props.output.marginalError as unknown as GraphDataView<'uint32'>
          }
        }
      },
      /^cloud output.status.invalidCount.*packed.*uint32/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            iterationCount: createTransientView(graph, 'invalid-count-shape', 'uint32', 2)
          }
        }
      },
      /^cloud output.status.iterationCount must have 1 rows/
    );
    const status = {
      ...props.output.status,
      complete: createTransientView(graph, 'unsupported', 'uint32', 1)
    };
    reject(
      {output: {...props.output, status}},
      /^cloud output.status.complete.*(unsupported|writable|supported)/
    );
    expect(
      () =>
        new GPUPointCloudSinkhorn({
          ...props,
          output: undefined
        } as unknown as GPUPointCloudSinkhornProps)
    ).toThrow(/^cloud output must provide caller-owned coupling/);
    expect(
      () =>
        new GPUPointCloudSinkhorn({
          ...props,
          output: {...props.output, status: undefined}
        } as unknown as GPUPointCloudSinkhornProps)
    ).toThrow(/^cloud output.status must provide the four/);
  } finally {
    device.destroy();
  }
});

it('packs normal finite parameters and refuses float32 overflow, underflow and short output', () => {
  const destination = Float32Array.of(0, 0, 0, 0, 70);
  expect(getGPUPointCloudSinkhornParameterValues({epsilon: 3, tolerance: 0.125}, destination)).toBe(
    destination
  );
  expect(destination).toEqual(Float32Array.of(3, 0.125, 1 / 3, 0, 70));
  expect(getGPUPointCloudSinkhornParameterValues({epsilon: 0.75})).toEqual(
    Float32Array.of(0.75, 1e-4, 4 / 3, 0)
  );
  for (const epsilon of [0, 2 ** -127, 2 ** 127, Number.MAX_VALUE, NaN]) {
    expect(() => getGPUPointCloudSinkhornParameterValues({epsilon})).toThrow(
      /^point-cloud-sinkhorn epsilon must be a finite number in/
    );
  }
  for (const tolerance of [0, 2.01, Infinity]) {
    expect(() => getGPUPointCloudSinkhornParameterValues({epsilon: 1, tolerance})).toThrow(
      /^point-cloud-sinkhorn tolerance must be a finite number in/
    );
  }
  expect(() => getGPUPointCloudSinkhornParameterValues({epsilon: 1}, new Float32Array(3))).toThrow(
    /^point-cloud-sinkhorn destination must hold at least 4/
  );
});

it('preflights the streamed partial binding separately from the smaller input views', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 1024});
    const graph = new GPUCommandGraph(device);
    const solver = new GPUPointCloudSinkhorn(makeProps(graph, 3, 67));
    // The largest input binding is 67 * 8 bytes. The column pass needs one four-word summary
    // for each of its 67 rows, so its scratch binding exceeds this test device's storage budget.
    expect(() => solver.getCommandNodes(graph)).toThrow(
      /^cloud partials needs 1072 bytes in one binding \(limit 1024\)/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots views, emits bounded cooperative tiles and gates both sweeps and residual evaluation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph, 3, 1027);
    const solver = new GPUPointCloudSinkhorn(props);
    const originalOutput = props.output.sourceMarginal;
    const originalMass = props.targetMass;
    const originalConverged = props.output.status.converged;
    props.maximumIterations = 1;
    props.targetMass = createTransientView(graph, 'different-mass', 'float32', 5);
    props.output.sourceMarginal = props.sourceMass;
    props.output.status.converged = props.output.status.invalidCount;
    const nodes = solver.getCommandNodes(graph);
    expect(solver.output.sourceMarginal).toBe(originalOutput);
    expect(solver.output.status.converged).toBe(originalConverged);
    expect(solver.props.targetMass).toBe(originalMass);
    expect(solver.maximumIterations).toBe(2);
    expect(nodes.length).toBeLessThanOrEqual(solver.estimatedCommandNodeCount);

    const rows = getWGSLKernelNodeRecord(graph, 'cloud-iteration-0-rows-tiles');
    const columns = getWGSLKernelNodeRecord(graph, 'cloud-iteration-0-columns-tiles');
    const measured = getWGSLKernelNodeRecord(graph, 'cloud-iteration-0-measure-source-tiles');
    const measuredTarget = getWGSLKernelNodeRecord(graph, 'cloud-iteration-0-measure-target-tiles');
    expect(rows?.workgroupSize).toEqual([64, 1, 1]);
    expect(rows?.constants).toMatchObject({
      PARTITION_COUNT: 16,
      TILES_PER_PARTITION: 2,
      OPPOSITE_COUNT: 1027,
      MEASURE_COST: 0
    });
    expect(columns?.constants).toMatchObject({
      PARTITION_COUNT: 1,
      TILES_PER_PARTITION: 1,
      OPPOSITE_COUNT: 3
    });
    expect(measured?.constants['MEASURE_COST']).toBe(1);
    expect(measuredTarget?.constants).toMatchObject({MEASURE_COUPLING: 1, MEASURE_COST: 0});
    expect(rows?.bindings.find(binding => binding.name === 'partials')?.view.length).toBe(1027 * 4);
    expect(rows?.source).toContain('workgroupBarrier()');
    expect(rows?.source).toContain('oppositeRow < OPPOSITE_COUNT');
    expect(rows?.source).toContain('exp(first.x - largest)');
    expect(rows?.source).toContain('ownPositionsOffset + 2u * row');
    expect(measured?.source).toContain('logCost = score + log(cost)');
    expect(measured?.source).toContain('mergeLogCosts(first.z, second.z)');
    const shiftedCosts = getWGSLKernelNodeRecord(graph, 'cloud-sum-shifted-costs-tiles');
    expect(shiftedCosts?.source).toContain('exp(logCost - maximumLogCost');
    expect(shiftedCosts?.indirect).toBe(false);
    expect(getWGSLKernelNodeRecord(graph, 'cloud-iteration-1-diagnostics-merge')?.indirect).toBe(
      true
    );
    expect(rows?.indirect).toBe(true);
    expect(columns?.indirect).toBe(true);
    expect(measured?.indirect).toBe(true);
    expect(measuredTarget?.indirect).toBe(true);
    expect(getWGSLKernelNodeRecord(graph, 'cloud-iteration-1-check')?.indirect).toBe(false);
  } finally {
    device.destroy();
  }
});
