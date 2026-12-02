// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUPointCloudChangeParameterValues,
  GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_CHANGE_STATUS_VALID,
  GPUPointCloudChange,
  type GPUPointCloudChangeProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

function batchCoincidentPairs(declarations: string, indexed: boolean, support: number): string {
  // Keep the generated outer traversal, per-row initialization, block flushes and publication.
  // For this all-coincident fixture, batch only the inner walk's identical unit correlations.
  const inner = indexed
    ? /for \(var depthSecond[^]*?let separation=firstPoint-secondPoint;\s*(\w+)\s*\+=.*?;\s*}\s*}\s*}\s*}/
    : /for\s*\(var second\s*=\s*first\s*\+\s*1u[^]*?let separation=firstPoint-secondPoint;\s*(\w+)\s*\+=.*?;\s*}/;
  expect(declarations).toMatch(inner);
  return declarations.replace(inner, (_loop, sum: string) =>
    indexed
      ? `${sum} = min(${sum} + f32(${support - 1}u), 16777216.0);`
      : `let pairTotal = u32(${sum}) + 2u * (${support - 1}u - first);
// The first odd total above 2^24 rounds down to 2^24; every later +2 is exact here.
${sum} = f32(pairTotal - select(0u, 1u, pairTotal > 16777216u && (pairTotal & 1u) != 0u));`
  );
}

function getChange(
  referenceCoordinates: number[],
  comparisonCoordinates: number[],
  {
    referenceVariance,
    comparisonVariance = 0,
    correlationLength = 1,
    uncertaintyCombination = 'linear',
    registrationError = 0,
    indexed,
    resident = false,
    batchReferencePairs = false
  }: {
    referenceVariance: number;
    comparisonVariance?: number;
    correlationLength?: number;
    uncertaintyCombination?: GPUPointCloudChangeProps['uncertaintyCombination'];
    registrationError?: number;
    indexed: boolean;
    resident?: boolean;
    batchReferencePairs?: boolean;
  }
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const memory = createCPUGraphMemory();
    const reference = createTransientView(
      graph,
      'reference',
      'float32x3',
      referenceCoordinates.length
    );
    const comparison = createTransientView(
      graph,
      'comparison',
      'float32x3',
      comparisonCoordinates.length
    );
    const cores = createTransientView(graph, 'cores', 'float32x3', 1);
    const normals = createTransientView(graph, 'normals', 'float32x3', 1);
    const parameters = resident
      ? createTransientView(graph, 'parameters', 'uint32', GPU_POINT_CLOUD_CHANGE_PARAMETER_LENGTH)
      : undefined;
    const output = {
      changes: createTransientView(graph, 'changes', 'float32x3', 1),
      roughness: createTransientView(graph, 'roughness', 'float32x3', 1),
      counts: createTransientView(graph, 'counts', 'uint32', 2),
      status: createTransientView(graph, 'status', 'uint32', 1)
    };
    memory.write(
      reference,
      referenceCoordinates.flatMap(x => [x, 0, 0])
    );
    memory.write(
      comparison,
      comparisonCoordinates.flatMap(z => [0, 0, z])
    );
    memory.write(normals, [0, 0, 1]);
    const samplingCovariance = {
      referenceVariance,
      comparisonVariance,
      correlationLength
    };
    if (parameters) {
      memory.write(
        parameters,
        getGPUPointCloudChangeParameterValues({
          samplingCovariance,
          confidenceMultiplier: 1,
          registrationError
        })
      );
    }
    const contributor = new GPUPointCloudChange({
      reference,
      comparison,
      cores,
      normals,
      parameters,
      alignment: 'already-aligned',
      radius: 1,
      halfDepth: 2,
      confidenceMultiplier: 1,
      uncertaintyCombination,
      registrationError,
      samplingCovariance: resident
        ? {...samplingCovariance, referenceVariance: 0, comparisonVariance: 0}
        : samplingCovariance,
      grid: indexed ? {origin: [-3, -3, -3], cellSize: 6, dimensions: [1, 1, 1]} : undefined,
      output
    });
    const nodes = contributor.getCommandNodes(graph);
    for (const [name, cloud] of [
      ['reference', reference],
      ['comparison', comparison]
    ] as const) {
      if (!indexed) continue;
      // All rows are in one cell. Seed the index so only point-cloud kernels run in the interpreter.
      const record = getWGSLKernelNodeRecord(graph, `${contributor.id}-${name}`)!;
      const getBinding = (bindingName: string) =>
        record.bindings.find(binding => binding.name === bindingName)!.view;
      memory.write(getBinding('offsets'), Uint32Array.of(0, cloud.length));
      memory.write(
        getBinding('sortedIndices'),
        Uint32Array.from({length: cloud.length}, (_, row) => row)
      );
    }
    const referenceKernel = getWGSLKernelNodeRecord(graph, `${contributor.id}-reference`)!;
    executeCommandNodesOnCPU(
      nodes
        .filter(
          node =>
            !node.id.startsWith(`${contributor.id}-reference-grid`) &&
            !node.id.startsWith(`${contributor.id}-comparison-grid`)
        )
        .map(node =>
          batchReferencePairs && node.id === referenceKernel.id
            ? createWGSLKernelNode(graph, {
                ...referenceKernel,
                workgroupSize: referenceKernel.workgroupSize[0],
                constants: undefined,
                declarations: batchCoincidentPairs(
                  referenceKernel.declarations!,
                  indexed,
                  reference.length
                )
              })
            : node
        ),
      memory
    );
    const moments = referenceKernel.bindings.find(binding => binding.name === 'moments')!.view;
    return {
      correlationSumWord: memory.readUint32(moments)[2],
      detectionWord: memory.readUint32(output.roughness)[2],
      detection: memory.readFloat32(output.roughness)[2],
      counts: Array.from(memory.readUint32(output.counts)),
      lower: memory.readFloat32(output.changes)[1],
      status: memory.readUint32(output.status)[0]
    };
  } finally {
    device.destroy();
  }
}

const round = Math.fround;
const word = (value: number) => new Uint32Array(Float32Array.of(value).buffer)[0];

function getLegacyCorrelationSum(
  coordinates: number[],
  correlationLength: number,
  indexed: boolean
) {
  let sum = 0;
  for (const [row, first] of coordinates.entries()) {
    sum = round(sum + 1);
    for (let other = indexed ? 0 : row + 1; other < coordinates.length; other++) {
      if (other === row) continue;
      const difference = round(first - coordinates[other]);
      const quotient = round(round(difference ** 2) / round(2 * correlationLength ** 2));
      sum = round(sum + (indexed ? 1 : 2) * round(Math.exp(-quotient)));
    }
  }
  return sum;
}

for (const indexed of [false, true]) {
  it(`preserves legacy correlation and detection words on ordinary inputs, indexed=${indexed}`, () => {
    for (const coordinates of [
      [0, 0, 0],
      [0, 0.125, 0.75],
      [-0.5, 0.25, 0.5, 0.75]
    ]) {
      for (const correlationLength of [0.25, 0.5, 1, 2]) {
        for (const variance of [0.03125, 0.75, 17]) {
          const actual = getChange(coordinates, [0.25, 0.25, 0.25], {
            referenceVariance: variance,
            correlationLength,
            indexed
          });
          const correlationSum = getLegacyCorrelationSum(coordinates, correlationLength, indexed);
          const samplingVariance = round(
            round(variance * correlationSum) / coordinates.length ** 2
          );
          expect(actual.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
          expect(actual.correlationSumWord).toBe(word(correlationSum));
          expect(actual.detectionWord).toBe(word(Math.sqrt(samplingVariance)));
        }
      }
    }
  });

  it.each([
    'linear',
    'quadrature'
  ] as const)(`preserves ordinary %s detection words with both epochs and registration, indexed=${indexed}`, uncertaintyCombination => {
    for (let sample = 1; sample <= 8; sample++) {
      const referenceVariance = sample * 0.03125;
      const comparisonVariance = sample * 0.375;
      const registrationError = sample * 0.21875;
      const actual = getChange([0, 0, 0], [0, 0, 0], {
        referenceVariance,
        comparisonVariance,
        indexed,
        uncertaintyCombination,
        registrationError
      });
      const sampling = round(referenceVariance + comparisonVariance);
      const registration = round(registrationError ** 2);
      const expected =
        uncertaintyCombination === 'linear'
          ? round(Math.sqrt(sampling)) + round(Math.sqrt(registration))
          : Math.sqrt(round(sampling + registration));
      expect(actual.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
      expect(actual.detectionWord).toBe(word(expected));
    }
  });

  it.each([
    false,
    true
  ])(`normalizes the high-variance epoch before multiplying, indexed=${indexed}, resident=%s`, resident => {
    const variance = 2 ** 125;
    expect(round(variance * 9)).toBe(Infinity);
    const actual = getChange([0, 0, 0], [0.9, 0.9, 0.9], {
      referenceVariance: variance,
      indexed,
      resident
    });
    expect(actual.correlationSumWord).toBe(word(9));
    expect(actual.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
    expect(Number.isFinite(actual.detection)).toBe(true);
    expect(actual.detectionWord).toBe(word(Math.sqrt(variance)));
  });

  for (const resident of [false, true]) {
    for (const uncertaintyCombination of ['linear', 'quadrature'] as const) {
      it.each([
        ['negative zero and high variance', -0, 2 ** 126, 2 ** 63],
        ['two negative zeros', -0, -0, 0],
        ['ordinary positive variances', 0.25, 0.75, 1]
      ] as const)(`publishes valid uncertainty with %s, indexed=${indexed}, resident=${resident}, combination=${uncertaintyCombination}`, (_scenario, referenceVariance, comparisonVariance, detection) => {
        const result = getChange([0, 0, 0], [0, 0, 0], {
          referenceVariance,
          comparisonVariance,
          indexed,
          resident,
          uncertaintyCombination
        });
        expect(result.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
        expect(result.detectionWord).toBe(word(detection));
      });
    }
  }

  it.each([
    false,
    true
  ])(`keeps the detection limit finite when both sampling variances are 2^127, indexed=${indexed}, resident=%s`, resident => {
    const variance = 2 ** 127;
    for (const uncertaintyCombination of ['linear', 'quadrature'] as const) {
      const result = getChange([0, 0, 0], [0, 0, 0], {
        referenceVariance: variance,
        comparisonVariance: variance,
        indexed,
        resident,
        uncertaintyCombination
      });
      expect(result.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
      expect(result.detectionWord).toBe(word(2 ** 64));
    }
    const withRegistration = getChange([0, 0, 0], [0, 0, 0], {
      referenceVariance: variance,
      comparisonVariance: variance / 2,
      indexed,
      resident,
      uncertaintyCombination: 'quadrature',
      registrationError: 2 ** 63
    });
    expect(withRegistration.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
    expect(withRegistration.detectionWord).toBe(word(2 ** 64));
  });
}

it.each([
  false,
  true
])('the generated kernels retain 5000-point covariance support, indexed=%s', indexed => {
  const support = 5000;
  const result = getChange(new Array<number>(support).fill(0), [0.9, 0.9, 0.9], {
    referenceVariance: 1,
    indexed,
    batchReferencePairs: true
  });
  expect(result.counts).toEqual([support, 3]);
  expect(result.status).toBe(GPU_POINT_CLOUD_CHANGE_STATUS_VALID);
  expect(result.correlationSumWord).toBe(word(support ** 2));
  expect(result.detectionWord).toBe(word(1));
  expect(result.lower).toBeCloseTo(-0.1, 7);
});
