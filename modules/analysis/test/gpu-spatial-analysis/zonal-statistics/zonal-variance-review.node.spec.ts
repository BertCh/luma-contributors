// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {GPUZonalStatistics} from '../../../src/gpu-spatial-analysis/zonal-statistics/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeZonalStatistics} from './zonal-statistics-oracle';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

it('atomic public sums use stable tree reductions for the two variance passes (B4)', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const pointCount = 500000;
  const contributor = new GPUZonalStatistics({
    id: 'z',
    sumOrder: 'atomic',
    features: {
      kind: 'feature-rows',
      featureCount: 17,
      pointFeatureRows: createTransientView(graph, 'rows', 'uint32', pointCount)
    },
    values: createTransientView(graph, 'values', 'float32', pointCount),
    output: {variance: createTransientView(graph, 'variances', 'float32', 17)}
  });
  const nodes = contributor.getCommandNodes(graph);
  const identifiers = nodes.map(node => node.id);
  expect(identifiers).toContain('z-mean-refinement-reduce-first-linear-deviation');
  expect(identifiers).toContain('z-variance-reduce-deviation');
  expect(identifiers).toContain('z-variance-reduce-linear-deviation');
  expect(
    identifiers.some(identifier => identifier.startsWith('z-first-linear-deviation-aggregation'))
  ).toBe(false);
});

it('weighted variance distinguishes signed weights before applying its nonnegative roundoff clamp', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const scalar = (name: string) => createTransientView(graph, name, 'float32', 1);
  const contributor = new GPUZonalStatistics({
    id: 'signed',
    features: {
      kind: 'feature-rows',
      featureCount: 1,
      pointFeatureRows: createTransientView(graph, 'rows', 'uint32', 4)
    },
    values: createTransientView(graph, 'values', 'float32', 4),
    weights: createTransientView(graph, 'weights', 'float32', 4),
    output: {variance: scalar('variances'), standardDeviation: scalar('deviations')}
  });
  const sources = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  const variance = sources.find(source => source.id === 'signed-variances')!.source;
  expect(variance).toContain('minimumWeights[minimumWeightsOffset + index] >= 0.0');
  expect(new WgslReflect(variance).storage.length).toBeLessThanOrEqual(8);
  // Hand calculation: weighted mean -1, squared sum -30, V1=5, V2=13,
  // denominator 5-13/5=2.4; -30/2.4=-12.5, whose real square root is undefined.
  const reference = computeZonalStatistics({
    featureRows: [0, 0, 0, 0],
    featureCount: 1,
    values: [0, 0, 0, 5],
    weights: [2, 2, 2, -1]
  });
  expect(reference.variance).toEqual([-12.5]);
  expect(reference.standardDeviation[0]).toBeNaN();
});

it.each([
  'sorted',
  'atomic'
] as const)('uses stable weighted denominators and preserves ordinary words (%s)', sumOrder => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const featureCount = 5;
  const pointCount = 13;
  const featureRows = (name: string) => createTransientView(graph, name, 'float32', featureCount);
  const variances = featureRows('variance');
  const standardDeviations = featureRows('standard-deviation');
  try {
    const nodes = new GPUZonalStatistics({
      id: 'unequal',
      sumOrder,
      features: {
        kind: 'feature-rows',
        featureCount,
        pointFeatureRows: createTransientView(graph, 'rows', 'uint32', pointCount)
      },
      values: createTransientView(graph, 'values', 'float32', pointCount),
      weights: createTransientView(graph, 'weights', 'float32', pointCount),
      output: {variance: variances, standardDeviation: standardDeviations}
    }).getCommandNodes(graph);
    const denominator = nodes.find(node => node.id === 'unequal-variance-weight-denominators')!;
    const finalizer = nodes.find(node => node.id === 'unequal-variances')!;
    if (denominator.type !== 'compute' || finalizer.type !== 'compute') {
      throw new Error('Expected variance compute nodes');
    }
    for (const {source, constants} of getGPUCommandNodeKernelSources([denominator, finalizer])) {
      expect(new WgslReflect(source).storage.length).toBeLessThanOrEqual(8);
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    const memory = createCPUGraphMemory();
    const write = (node: typeof finalizer, name: string, values: ArrayBufferView) => {
      const index = node.kernel!.bindings.findIndex(binding => binding.name === name);
      memory.write((node.resources![index] as {buffer: GraphDataView}).buffer, values);
    };
    // Seed the fixed-order sums and stable sort output. Their cooperative kernels execute in the
    // headless spec. These five zones cover cancellation, ordinary, signed, single-weight and
    // extreme-exponent inputs, respectively.
    const ordinarySquaredDeviationSum = 10.75;
    const ordinaryLinearDeviationSum = 0.375;
    const tinyWeight = 2 ** -40;
    write(
      denominator,
      'weights',
      Float32Array.of(2 ** 25, 1, 3, 2, 1, 2, 2, 2, -1, 2 ** 25, 0, 2 ** 127, tinyWeight)
    );
    write(
      denominator,
      'valueMask',
      Uint32Array.from({length: pointCount}, () => 1)
    );
    write(
      denominator,
      'sortedIndices',
      Uint32Array.from({length: pointCount}, (_, index) => index)
    );
    write(denominator, 'segmentOffsets', Uint32Array.of(0, 2, 5, 9, 11, 13));
    write(denominator, 'weightSums', Float32Array.of(2 ** 25, 6, 5, 2 ** 25, 2 ** 127));
    write(denominator, 'weightSquareSums', Float32Array.of(2 ** 50, 14, 13, 2 ** 50, Infinity));
    write(denominator, 'minimumWeights', Float32Array.of(1, 1, -1, 0, tinyWeight));
    write(finalizer, 'valueCounts', Uint32Array.of(2, 3, 4, 2, 2));
    write(
      finalizer,
      'squaredDeviationSums',
      Float32Array.of(4, ordinarySquaredDeviationSum, -30, 0, 4 * tinyWeight)
    );
    write(
      finalizer,
      'linearDeviationSums',
      Float32Array.of(0, ordinaryLinearDeviationSum, 0, 0, 0)
    );
    // Run the production pair merge and finalization with one lane per zone. The interpreter has
    // no workgroup barriers, so this adaptation folds every leaf into the one partial.
    const serialDenominator = {
      ...denominator,
      compile: (context: Parameters<typeof denominator.compile>[0]) => {
        const {device} = context;
        const createShader = device.createShader;
        device.createShader = props =>
          createShader.call(device, {
            ...props,
            source: props.source
              .replace('@workgroup_size(256)', '@workgroup_size(1, 1, 1)')
              .replaceAll('var<workgroup>', 'var<private>')
              .replace('workgroupUniformLoad(&usePairs)', 'usePairs')
              .replace('row += 256u', 'row += 1u')
              .replace('var stride = 128u', 'var stride = 0u')
              .replaceAll('workgroupBarrier();', '')
          });
        try {
          return denominator.compile(context);
        } finally {
          device.createShader = createShader;
        }
      }
    };
    executeCommandNodesOnCPU([serialDenominator, finalizer], memory);
    const actualVariances = memory.readFloat32(variances);
    const actualDeviations = memory.readFloat32(standardDeviations);
    const rounded = Math.fround;
    const ordinaryDenominator = rounded(6 - rounded(14 / 6));
    const ordinaryCorrection = rounded(
      rounded(ordinaryLinearDeviationSum / 6) * ordinaryLinearDeviationSum
    );
    const oldVariance = rounded(
      rounded(ordinarySquaredDeviationSum - ordinaryCorrection) / ordinaryDenominator
    );
    const expectedOrdinaryWords = new Uint32Array(
      Float32Array.of(oldVariance, Math.sqrt(oldVariance)).buffer
    );
    expect(memory.readUint32(variances)[1]).toBe(expectedOrdinaryWords[0]);
    expect(memory.readUint32(standardDeviations)[1]).toBe(expectedOrdinaryWords[1]);
    expect(actualVariances[0]).toBeCloseTo(2, 6);
    expect(actualDeviations[0]).toBeCloseTo(Math.sqrt(2), 6);
    expect(actualVariances[2]).toBe(rounded(-30 / rounded(5 - rounded(13 / 5))));
    expect(actualDeviations[2]).toBeNaN();
    expect(actualVariances[3]).toBeNaN();
    expect(actualDeviations[3]).toBeNaN();
    expect(actualVariances[4]).toBeCloseTo(2, 6);
    expect(actualDeviations[4]).toBeCloseTo(Math.sqrt(2), 6);
  } finally {
    device.destroy();
  }
});
