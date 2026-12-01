// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUNetworkCostWeightsParameterValues,
  GPUNetworkCostWeights
} from '../../../src/gpu-network/network-cost-weights/gpu-network-cost-weights';
import {
  getGPUPermutationParameterValues,
  GPUGlobalPermutationTest,
  GPU_GLOBAL_PERMUTATION_SUMMARY
} from '../../../src/gpu-spatial-analysis/permutation-inference/index';
import {GPUChunkedSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-algebra';
import {GPUChunkedSpatialWeightsTranspose} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transpose';
import {GPUSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra';
import {
  describeGPUSpatialWeights,
  type GPUSpatialWeights
} from '../../../src/gpu-spatial-analysis/spatial-weights/spatial-weights';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {WeightsRig} from './spatial-weights-harness';

function observeWeightsStatus(rig: WeightsRig, status: NonNullable<GPUSpatialWeights['status']>) {
  const fields = (['overflow', 'candidateOverflow', 'complete'] as const).filter(
    field => status[field]
  );
  const observed = rig.output('uint32', fields.length);
  rig.graph.add(
    createWGSLKernelNode(rig.graph, {
      id: 'read-derived-weights-status',
      operation: 'TestObserveCertificate',
      invocationCount: 1,
      bindings: [
        ...fields.map(name => ({name, view: status[name]!, type: 'u32', access: 'read'}) as const),
        {name: 'observed', view: observed.view, type: 'u32', access: 'read_write'}
      ],
      body: fields
        .map((name, index) => `observed[observedOffset + ${index}u] = ${name}[${name}Offset];`)
        .join('\n')
    })
  );
  return () => readUint32(observed.buffer, fields.length);
}

it.each([
  ['packed', 'complete', 0, 1],
  ['packed', 'candidateOverflow', 1, 0],
  ['chunked', 'complete', 0, 1],
  ['chunked', 'candidateOverflow', 1, 0]
] as const)('%s algebra carries described %s and recovers on the next clean frame', async (layout, field, incomplete, clean) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  let compiled: ReturnType<typeof rig.graph.compile> | undefined;
  try {
    const input = rig.uploadWeights({
      offsets: [0, 1, 2],
      neighbors: [1, 0],
      weights: [2, 4],
      distances: []
    });
    const evidence = rig.input(Uint32Array.of(clean), 'uint32', 1);
    const suppliedCertificate =
      field === 'complete' ? evidence : rig.input(Uint32Array.of(1), 'uint32', 1);
    const inputIncomplete = rig.output('uint32', 1);
    const weights = describeGPUSpatialWeights(
      {...input, status: {complete: suppliedCertificate, [field]: evidence}},
      {
        information: {rowCount: 2, transform: 'raw', symmetric: false},
        status: {[field]: undefined}
      }
    );
    const destination = rig.weightsOutput(2, 4);
    const output = {
      ...destination.spatialWeights,
      status: {
        overflow: rig.output('uint32', 1).view,
        candidateOverflow: rig.output('uint32', 1).view
      }
    };
    const operation = {operation: 'selfWeight', selfWeight: 1} as const;
    const producer =
      layout === 'packed'
        ? new GPUSpatialWeightsAlgebra({
            ...operation,
            weights,
            output: {...output, status: {...output.status, inputIncomplete: inputIncomplete.view}}
          })
        : new GPUChunkedSpatialWeightsAlgebra({
            ...operation,
            weights: {rowCount: 2, chunks: [{rowStart: 0, rowCount: 2, weights}]},
            output: {
              status: {inputIncomplete: inputIncomplete.view},
              chunks: [{rowStart: 0, rowCount: 2, weights: output}]
            }
          });
    const published = producer.outputWeights.status!;
    rig.graph.add(producer);
    const readStatus = observeWeightsStatus(rig, published);
    expect(published.complete).toBeDefined();
    expect(published.complete).not.toBe(suppliedCertificate);
    compiled = rig.graph.compile();
    for (const value of [incomplete, clean]) {
      rig.bufferOf(evidence).write(Uint32Array.of(value));
      submitGraph(device, compiled, undefined);
      // Maintainer decision of 2026-12-01 (item 6) reverses CPL-03: candidateOverflow is capacity only.
      expect(await readStatus()).toEqual(
        field === 'complete' ? [0, 0, value] : [0, value, 1 - value]
      );
      expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([
        field === 'complete' ? 1 - value : 0
      ]);
    }
    expect(await destination.read()).toStrictEqual({
      offsets: [0, 2, 4],
      neighbors: [0, 1, 0, 1],
      weights: [1, 2, 4, 1],
      distances: []
    });
  } finally {
    compiled?.destroy();
    rig.destroy();
  }
});

it.each([
  [1, 1],
  [2, 0]
] as const)('chunked transpose combines the input certificate and destination loss at capacity %i', async (capacity, expectedOverflow) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  let compiled: ReturnType<typeof rig.graph.compile> | undefined;
  try {
    const input = rig.uploadWeights({
      offsets: [0, 1, 2, 2],
      neighbors: [2, 2],
      weights: [3, 5],
      distances: []
    });
    const rootComplete = rig.input(Uint32Array.of(1), 'uint32', 1);
    const childComplete = rig.input(Uint32Array.of(1), 'uint32', 1);
    const childOverflow = rig.input(Uint32Array.of(0), 'uint32', 1);
    const destination = rig.weightsOutput(3, capacity);
    const inputIncomplete = rig.output('uint32', 1);
    const transpose = new GPUChunkedSpatialWeightsTranspose({
      weights: {
        rowCount: 3,
        status: {complete: rootComplete},
        chunks: [
          {
            rowStart: 0,
            rowCount: 3,
            weights: {...input, status: {complete: childComplete, overflow: childOverflow}}
          }
        ]
      },
      output: {
        status: {inputIncomplete: inputIncomplete.view},
        chunks: [
          {
            rowStart: 0,
            rowCount: 3,
            weights: {
              ...destination.spatialWeights,
              status: {
                count: rig.output('uint32', 1).view,
                requiredCount: rig.output('uint32', 1).view,
                overflow: rig.output('uint32', 1).view
              }
            }
          }
        ]
      }
    });
    const published = transpose.outputWeights.status!;
    rig.graph.add(transpose);
    expect(published.complete).toBeDefined();
    expect(published.complete).not.toBe(rootComplete);
    expect(published.complete).not.toBe(childComplete);
    const readStatus = observeWeightsStatus(rig, published);
    compiled = rig.graph.compile();
    // Maintainer decision of 2026-12-01 (item 6) reverses CPL-03: candidateOverflow is capacity only.
    for (const [root, child, inheritedOverflow, expectedCandidate, expectedComplete] of [
      [0, 1, 0, 0, 0],
      [1, 0, 0, 0, 0],
      [1, 1, 1, 1, 0],
      [1, 1, 0, 0, 1]
    ]) {
      rig.bufferOf(rootComplete).write(Uint32Array.of(root));
      rig.bufferOf(childComplete).write(Uint32Array.of(child));
      rig.bufferOf(childOverflow).write(Uint32Array.of(inheritedOverflow));
      submitGraph(device, compiled, undefined);
      expect(await readStatus()).toEqual([
        expectedOverflow,
        expectedCandidate,
        expectedOverflow ? 0 : expectedComplete
      ]);
      expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([root && child ? 0 : 1]);
    }
    expect(await destination.read()).toStrictEqual({
      offsets: [0, 0, 0, capacity],
      neighbors: [0, 1].slice(0, capacity),
      weights: [3, 5].slice(0, capacity),
      distances: []
    });
  } finally {
    compiled?.destroy();
    rig.destroy();
  }
});

it('network weights through packed transpose report an inherited failed certificate and suppress permutation inference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  let compiled: ReturnType<typeof rig.graph.compile> | undefined;
  try {
    const missing = Infinity;
    const costsComplete = rig.input(Uint32Array.of(0), 'uint32', 1);
    const network = new GPUNetworkCostWeights({
      costs: rig.input(
        Float32Array.of(missing, 1, missing, missing, missing, 1, 1, missing, missing),
        'float32',
        9
      ),
      rowCount: 3,
      costsComplete,
      parameters: rig.input(getGPUNetworkCostWeightsParameterValues({costLimit: 2}), 'float32', 4),
      output: {
        ...rig.weightsOutput(3, 4).spatialWeights,
        status: {overflow: rig.output('uint32', 1).view, complete: rig.output('uint32', 1).view}
      }
    });
    const inputIncomplete = rig.output('uint32', 1);
    const transpose = new GPUChunkedSpatialWeightsTranspose({
      weights: {rowCount: 3, chunks: [{rowStart: 0, rowCount: 3, weights: network.outputWeights}]},
      output: {
        ...rig.weightsOutput(3, 4).spatialWeights,
        status: {inputIncomplete: inputIncomplete.view}
      }
    });
    rig.graph.add(network);
    rig.graph.add(transpose);
    const readStatus = observeWeightsStatus(rig, transpose.outputWeights.status!);
    const analysisCount = rig.output('uint32', 1);
    const candidateOverflow = rig.output('uint32', 1);
    const complete = rig.output('uint32', 1);
    const summary = rig.output('float32', GPU_GLOBAL_PERMUTATION_SUMMARY.length);
    rig.graph.add(
      new GPUGlobalPermutationTest({
        weights: transpose.outputWeights,
        values: rig.input(Float32Array.of(1, 2, 4), 'float32', 3),
        statistic: 'moran',
        maximumPermutations: 3,
        parameters: rig.input(
          getGPUPermutationParameterValues({seed: 7, permutationCount: 3}),
          'uint32',
          4
        ),
        output: {
          summary: summary.view,
          analysisCount: analysisCount.view,
          status: {candidateOverflow: candidateOverflow.view, complete: complete.view}
        }
      })
    );
    compiled = rig.graph.compile();
    for (const certified of [1, 0, 1]) {
      rig.bufferOf(costsComplete).write(Uint32Array.of(certified));
      submitGraph(device, compiled, undefined);
      // Maintainer decision of 2026-12-01 (item 6) reverses CPL-03: candidateOverflow is capacity only.
      expect(await readStatus()).toEqual([0, certified]);
      expect(await readUint32(inputIncomplete.buffer, 1)).toEqual([1 - certified]);
      expect(await readUint32(candidateOverflow.buffer, 1)).toEqual([0]);
      expect(await readUint32(complete.buffer, 1)).toEqual([certified]);
      expect(await readUint32(analysisCount.buffer, 1)).toEqual([certified ? 3 : 0]);
      const result = await readFloat32(summary.buffer, GPU_GLOBAL_PERMUTATION_SUMMARY.length);
      const probability = result[GPU_GLOBAL_PERMUTATION_SUMMARY.pseudoPValue];
      if (certified) expect(Number.isFinite(probability)).toBe(true);
      else expect(probability).toBeNaN();
    }
  } finally {
    compiled?.destroy();
    rig.destroy();
  }
});
