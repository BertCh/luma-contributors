// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUSpatialCrossValidationOperation} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  BALANCED_FIXTURES,
  getExpectedFoldOutputs,
  HIERARCHICAL_FIXTURES,
  MISSING_FOLD
} from './spatial-block-design-oracle';

const OUTPUT = {
  folds: 'folds',
  training: 'training',
  testing: 'testing',
  counts: 'counts',
  status: 'status'
};
const OUTPUT_NAMES = [...Object.values(OUTPUT), 'diagnostics'];

it.each(BALANCED_FIXTURES)('compares GPU and CPU when the design $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, design, foldCount, seed} = fixture;
  const inputs = {
    positions: {format: 'float32x2', values: input.positions},
    blocks: {format: 'uint32', values: input.blocks},
    ...(input.mask ? {mask: {format: 'uint32' as const, values: input.mask}} : {}),
    response: {
      format: design.responseKind === 'classes' ? 'uint32' : 'float32',
      values: input.response
    }
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount: fixture.folds.length,
    positions: 'positions',
    blocks: 'blocks',
    mask: input.mask ? 'mask' : undefined,
    foldCount,
    seed,
    design: {...design, response: 'response', diagnostics: 'diagnostics'},
    output: OUTPUT
  };
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUSpatialCrossValidationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  const expected = getExpectedFoldOutputs(input.positions, fixture.folds, 0, foldCount);
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(cpu[port])).toEqual(expected[port]);
    expect(gpu[port]).toEqual(cpu[port]);
  }
  expect(Array.from(gpu['diagnostics'])).toEqual(fixture.diagnostics);
  expect(gpu['diagnostics']).toEqual(cpu['diagnostics']);
});

it.each(HIERARCHICAL_FIXTURES)('compares CPU and GPU when $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const foldCount = fixture.foldCount ?? 2;
  const inputs = {
    positions: {format: 'float32x2', values: fixture.positions},
    blocks: {format: 'uint32', values: new Uint32Array(fixture.folds.length)},
    predictionPositions: {format: 'float32x2', values: fixture.predictionPositions}
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount: fixture.folds.length,
    positions: 'positions',
    blocks: 'blocks',
    foldCount,
    bufferDistance: fixture.bufferDistance,
    design: {
      mode: 'knndm',
      candidateMethod: 'hierarchical',
      predictionPositions: 'predictionPositions',
      predictionRowCount: 1,
      candidateCount: fixture.candidateCount,
      maximumFoldFraction: fixture.maximumFoldFraction,
      diagnostics: 'diagnostics'
    },
    output: OUTPUT
  };
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUSpatialCrossValidationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  const expected = getExpectedFoldOutputs(
    fixture.positions,
    fixture.folds,
    fixture.bufferDistance,
    foldCount
  );
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(cpu[port])).toEqual(expected[port]);
    expect(gpu[port]).toEqual(cpu[port]);
  }
  for (const word of [0, 1, 3]) {
    expect(gpu['diagnostics'][word]).toBe(fixture.diagnostics[word]);
    expect(gpu['diagnostics'][word]).toBe(cpu['diagnostics'][word]);
  }
  const objective = gpu['diagnostics'][2];
  if (Number.isNaN(fixture.diagnostics[2])) {
    expect(objective).toBeNaN();
    expect(cpu['diagnostics'][2]).toBeNaN();
  } else {
    const tolerance = fixture.objectiveTolerance ?? 2e-5;
    expect(Number.isFinite(objective)).toBe(true);
    expect(Math.abs(objective - fixture.diagnostics[2])).toBeLessThanOrEqual(tolerance);
    expect(Math.abs(objective - cpu['diagnostics'][2])).toBeLessThanOrEqual(tolerance);
  }
});

it.each([
  0, 1
])('flags underflow in a hierarchical score with prediction x=%s', async prediction => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const positions = Float32Array.of(0, 0, 1e-30, 0);
  const inputs = {
    positions: {format: 'float32x2', values: positions},
    blocks: {format: 'uint32', values: Uint32Array.of(0, 1)},
    predictionPositions: {format: 'float32x2', values: Float32Array.of(prediction, 0)}
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    design: {
      mode: 'knndm',
      candidateMethod: 'hierarchical',
      predictionPositions: 'predictionPositions',
      predictionRowCount: 1,
      diagnostics: 'diagnostics'
    },
    output: OUTPUT
  };
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUSpatialCrossValidationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  // At prediction x=0 the small distance is also evaluated while building prediction NNDs.
  // At x=1 it is first evaluated while scoring distances between folds.
  expect(Array.from(cpu['diagnostics'])).toEqual([0, 1, prediction === 0 ? positions[2] : 1, 0]);
  expect(Array.from(gpu['diagnostics'])).toEqual([1, 0, NaN, NaN]);
  const expected = getExpectedFoldOutputs(positions, [MISSING_FOLD, MISSING_FOLD], 0);
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(Array.from(gpu[port])).toEqual(expected[port]);
  }
});

it('rejects a bound prediction view with a different row count in either named operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    positions: {format: 'float32x2', values: Float32Array.of(0, 0, 1, 0)},
    blocks: {format: 'uint32', values: Uint32Array.of(0, 1)},
    predictionPositions: {format: 'float32x2', values: Float32Array.of(0, 0, 1, 0)}
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount: 2,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    design: {
      mode: 'knndm',
      candidateMethod: 'hierarchical',
      predictionPositions: 'predictionPositions',
      predictionRowCount: 1
    },
    output: OUTPUT
  };
  for (const Operation of [
    CPUSpatialCrossValidationOperation,
    GPUSpatialCrossValidationOperation
  ]) {
    await expect(
      runOperationGraph(device, {
        inputs,
        outputs: Object.values(OUTPUT),
        operations: [new Operation(props)]
      })
    ).rejects.toThrow(/spatial-cross-validation design\.predictionPositions must have 1 rows/);
  }
});

it('rewrites folds, masks and diagnostics when replay makes the balanced design infeasible', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const positions = Float32Array.of(0, 0, 1, 0, 5, 0, 6, 0);
  const blocks = Uint32Array.of(0, 0, 2000, 2000);
  const response = Uint32Array.of(0, 1, 0, 1);
  const positionBuffer = createInputBuffer(device, positions);
  const blockBuffer = createInputBuffer(device, blocks);
  const responseBuffer = createInputBuffer(device, response);
  const buffers = {
    folds: createOutputBuffer(device, 4),
    training: createOutputBuffer(device, 8),
    testing: createOutputBuffer(device, 8),
    counts: createOutputBuffer(device, 6),
    status: createOutputBuffer(device, 2),
    diagnostics: createOutputBuffer(device, 4)
  };
  try {
    graph.add(
      new GPUSpatialCrossValidation({
        foldCount: 2,
        positions: importGraphBuffer(graph, 'positions', positionBuffer, 'float32x2', 4),
        blocks: importGraphBuffer(graph, 'blocks', blockBuffer, 'uint32', 4),
        design: {
          mode: 'balanced-blocks',
          responseKind: 'classes',
          classCount: 2,
          response: importGraphBuffer(graph, 'response', responseBuffer, 'uint32', 4),
          diagnostics: importGraphBuffer(graph, 'diagnostics', buffers.diagnostics, 'float32', 4)
        },
        output: {
          folds: importGraphBuffer(graph, 'folds', buffers.folds, 'uint32', 4),
          training: importGraphBuffer(graph, 'training', buffers.training, 'uint32', 8),
          testing: importGraphBuffer(graph, 'testing', buffers.testing, 'uint32', 8),
          counts: importGraphBuffer(graph, 'counts', buffers.counts, 'uint32', 6),
          status: importGraphBuffer(graph, 'status', buffers.status, 'uint32', 2)
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(buffers.diagnostics)).toEqual([0, 2, 0, NaN]);
      expect(await readUint32(buffers.counts)).toEqual([2, 2, 0, 2, 2, 0]);
      response.fill(MISSING_FOLD, 2);
      responseBuffer.write(response);
      submitGraph(device, compiled, undefined);
      const cpu = await runOperationGraph(device, {
        inputs: {
          positions: {format: 'float32x2', values: positions},
          blocks: {format: 'uint32', values: blocks},
          response: {format: 'uint32', values: response}
        },
        outputs: OUTPUT_NAMES,
        operations: [
          new CPUSpatialCrossValidationOperation({
            rowCount: 4,
            positions: 'positions',
            blocks: 'blocks',
            foldCount: 2,
            design: {
              mode: 'balanced-blocks',
              responseKind: 'classes',
              classCount: 2,
              response: 'response',
              diagnostics: 'diagnostics'
            },
            output: OUTPUT
          })
        ]
      });
      const diagnostics = await readFloat32(buffers.diagnostics);
      expect(diagnostics).toEqual([2, 1, NaN, NaN]);
      expect(diagnostics).toEqual(Array.from(cpu['diagnostics']));
      const expected = getExpectedFoldOutputs(
        positions,
        [MISSING_FOLD, MISSING_FOLD, MISSING_FOLD, MISSING_FOLD],
        0
      );
      for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
        const actual = await readUint32(buffers[port]);
        expect(actual).toEqual(expected[port]);
        expect(actual).toEqual(Array.from(cpu[port]));
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [positionBuffer, blockBuffer, responseBuffer, ...Object.values(buffers)])
      buffer.destroy();
  }
});
