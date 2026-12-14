// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  CPUInstanceDeduplicationOperation,
  computeBoxInstanceDeduplicationOnCPU,
  GPUInstanceDeduplication,
  DEDUPLICATION_BACKGROUND,
  GPUInstanceDeduplicationOperation,
  getGPUInstanceDeduplicationParameterValues,
  type GPUInstanceDeduplicationBoxProps,
  type GPUInstanceDeduplicationMaskOutput,
  type GPUInstanceDeduplicationOperationProps
} from '../../../src/raster-analysis/instance-deduplication/index';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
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
  CHAIN_BOXES,
  CHAIN_CLASSES,
  CHAIN_SCORES,
  computeMaskReference,
  COMPETING_MASK_HOOKS,
  FIVE_OF_SIX_THRESHOLD,
  FIVE_OF_SIX_TILES,
  PORTABLE_SPAN_BOXES,
  SEAM_TILES,
  SOFT_BOXES,
  SOFT_CLASSES,
  SOFT_SCORES,
  type ReferenceTile
} from './instance-deduplication-reference';

const pack = (intersectionOverUnionThreshold: number) =>
  getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold});

function fixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  const parameters = new GPUParameterBuffer(device, {
    id: 'dedup-parameters',
    format: 'float32',
    length: 3,
    values: pack(0.4)
  });
  const parameterView = parameters.importToGraph(graph);
  const input = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    id: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      id,
      buffer,
      format,
      values.length / (format === 'float32x4' ? 4 : 1)
    );
  };
  const output = <Format extends 'float32' | 'uint32'>(
    id: string,
    length: number,
    format: Format
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    outputBuffers.set(id, buffer);
    return importGraphBuffer(graph, id, buffer, format, length);
  };
  const scalar = (name: string) => output(name, 1, 'uint32');
  const readStatus = async (names: readonly string[]) =>
    Object.fromEntries(
      await Promise.all(
        names.map(async name => [name, (await readUint32(outputBuffers.get(name)!, 1))[0]] as const)
      )
    );
  const destroy = () => {
    for (const buffer of buffers) buffer.destroy();
    parameters.destroy();
  };
  return {
    graph,
    input,
    output,
    scalar,
    readStatus,
    outputBuffers,
    parameters,
    parameterView,
    destroy
  };
}

it('hard NMS keeps the end of a suppression chain and honors class policy and equality on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const classAgnostic of [false, true]) {
    const {
      graph,
      input,
      output,
      scalar,
      outputBuffers,
      parameters,
      parameterView,
      readStatus,
      destroy
    } = fixture(device);
    try {
      const capacity = 3;
      const statuses = ['count', 'requiredCount', 'overflow', 'complete', 'invalidCount'] as const;
      const props: GPUInstanceDeduplicationBoxProps = {
        mode: 'boxes',
        classAgnostic,
        boxes: input('boxes', CHAIN_BOXES, 'float32x4'),
        scores: input('input-scores', CHAIN_SCORES, 'float32'),
        classIds: input('class-ids', CHAIN_CLASSES, 'uint32'),
        parameters: parameterView,
        output: {
          ids: output('ids', capacity, 'uint32'),
          scores: output('scores', capacity, 'float32'),
          status: {
            count: scalar('count'),
            requiredCount: scalar('requiredCount'),
            overflow: scalar('overflow'),
            complete: scalar('complete'),
            invalidCount: scalar('invalidCount')
          }
        }
      };
      graph.add(new GPUInstanceDeduplication(props));
      const compiled = graph.compile();
      try {
        for (const threshold of [0.4, 0.5, NaN, 0.4]) {
          const parameterValues = Number.isNaN(threshold)
            ? Float32Array.of(NaN, 0.001, 0.5)
            : pack(threshold);
          parameters.write(parameterValues);
          const idsBuffer = outputBuffers.get('ids')!;
          idsBuffer.write(new Uint32Array(capacity).fill(DEDUPLICATION_BACKGROUND));
          submitGraph(device, compiled, undefined);
          const expected = computeBoxInstanceDeduplicationOnCPU(
            {
              boxes: CHAIN_BOXES,
              scores: CHAIN_SCORES,
              classIds: CHAIN_CLASSES,
              parameters: parameterValues
            },
            {classAgnostic, capacity}
          );
          expect(await readStatus(statuses)).toEqual(
            Object.fromEntries(statuses.map(name => [name, expected[name][0]]))
          );
          expect(await readUint32(idsBuffer)).toEqual([...expected.ids]);
          const scores = await readFloat32(outputBuffers.get('scores')!);
          expect(scores.slice(0, expected.count[0])).toEqual([
            ...expected.selectedScores.slice(0, expected.count[0])
          ]);
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      destroy();
    }
  }
});

function operationProps(
  boxCount: number,
  capacity: number
): GPUInstanceDeduplicationOperationProps {
  return {
    boxCount,
    capacity,
    boxes: 'boxes',
    scores: 'scores',
    classIds: 'classIds',
    parameters: 'parameters',
    output: {
      ids: 'ids',
      scores: 'selectedScores',
      status: {
        count: 'count',
        requiredCount: 'requiredCount',
        overflow: 'overflow',
        complete: 'complete',
        invalidCount: 'invalidCount'
      }
    }
  };
}

async function compareBoxOperations(
  device: Device,
  props: GPUInstanceDeduplicationOperationProps,
  inputs: Record<string, OperationGraphInput>
) {
  const outputs = [
    'ids',
    'selectedScores',
    'count',
    'requiredCount',
    'overflow',
    'complete',
    'invalidCount'
  ] as const;
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUInstanceDeduplicationOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUInstanceDeduplicationOperation(props)]
  });
  const count = cpu['count'][0];
  for (const name of outputs) {
    if (name === 'selectedScores') {
      const actual = gpu[name].subarray(0, count);
      for (const [index, value] of actual.entries()) {
        expect(Number.isFinite(value)).toBe(true);
        // Soft scores allow float32 decay and exp rounding, in absolute score units.
        expect(Math.abs(value - cpu[name][index])).toBeLessThanOrEqual(2e-6);
      }
    } else if (name === 'ids') {
      expect(gpu[name].subarray(0, count)).toEqual(cpu[name].subarray(0, count));
    } else {
      expect(gpu[name]).toEqual(cpu[name]);
    }
  }
  return [...gpu['ids'].subarray(0, count)];
}

it.each([
  'linear',
  'gaussian'
] as const)('soft %s NMS reranks and matches the float64 twin after capacity loss', async suppression => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    boxes: {format: 'float32x4', values: SOFT_BOXES},
    scores: {format: 'float32', values: SOFT_SCORES},
    classIds: {format: 'uint32', values: SOFT_CLASSES},
    parameters: {format: 'float32', values: pack(0.5)}
  } as const;
  expect(
    await compareBoxOperations(device, {...operationProps(3, 3), suppression}, inputs)
  ).toEqual([0, 2, 1]);
  expect(
    await compareBoxOperations(device, {...operationProps(3, 2), suppression}, inputs)
  ).toEqual([0, 2]);
});

it('a suppression word can clear a later 32-bit word without mishandling equal signed zeros', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const count = 35;
  const boxes = new Float32Array(count * 4);
  for (let row = 0; row < count; row++) {
    const column = row === count - 1 ? 0 : row * 5;
    boxes.set([column, 0, column + 3, 2], row * 4);
  }
  const scores = new Float32Array(count);
  scores[0] = -0;
  const ids = await compareBoxOperations(device, operationProps(count, count), {
    boxes: {format: 'float32x4', values: boxes},
    scores: {format: 'float32', values: scores},
    classIds: {format: 'uint32', values: new Uint32Array(count)},
    parameters: {format: 'float32', values: pack(0.5)}
  });
  expect(ids).toEqual(Array.from({length: count - 1}, (_, row) => row));
});

type MaskSubmission = {
  threshold: number;
  iterationCount: number;
  converged?: boolean;
  // Explicit exhausted-forest expectations when the full-component oracle cannot be used.
  forest?: {globalIds: number[]; mergedArea: number[]};
};

async function compareMasks(
  device: Device,
  tiles: readonly ReferenceTile[],
  pairCapacity: number,
  submissions: readonly MaskSubmission[],
  textureMiddle = false,
  maximumIterations = 5
) {
  const {
    graph,
    input,
    output,
    scalar,
    outputBuffers,
    parameters,
    parameterView,
    readStatus,
    destroy
  } = fixture(device);
  const textures: Texture[] = [];
  try {
    const instanceCount = tiles.reduce((total, tile) => total + tile.instanceCount, 0);
    const status: GPUInstanceDeduplicationMaskOutput['status'] = {
      candidateOverflow: scalar('candidateOverflow'),
      iterationCount: scalar('iterationCount'),
      converged: scalar('converged'),
      iterationLimitReached: scalar('iterationLimitReached'),
      complete: scalar('complete'),
      invalidCount: scalar('invalidCount')
    };
    graph.add(
      new GPUInstanceDeduplication({
        mode: 'masks',
        grid: makeGPURasterMetadata({
          width: 8,
          height: 4,
          rowDirection: 'north',
          cellSize: [2, 3],
          origin: [40, 20]
        }),
        tiles: tiles.map(({values, validity, noDataValue, ...tile}, index) => {
          const id = `tile-${index}`;
          const metadata = {
            id,
            format: 'uint32' as const,
            noDataValue,
            validity: validity
              ? input(`${id}-validity`, Uint32Array.from(validity), 'uint32')
              : undefined
          };
          let labels: GPURasterBand<'uint32'>;
          if (textureMiddle && index === 1) {
            const dimensions = {width: tile.width, height: tile.height};
            const description = {
              id,
              ...dimensions,
              format: 'r32uint' as const,
              usage: Texture.SAMPLE | Texture.COPY_DST
            };
            const texture = device.createTexture(description);
            textures.push(texture);
            texture.writeData(Uint32Array.from(values));
            labels = {
              ...metadata,
              storage: {
                kind: 'texture',
                view: graph.createTextureView(graph.importTexture(description, texture))
              }
            };
          } else {
            labels = {
              ...metadata,
              storage: {kind: 'buffer', values: input(id, Uint32Array.from(values), 'uint32')}
            };
          }
          return {...tile, labels};
        }),
        parameters: parameterView,
        maximumIterations,
        pairCapacity,
        output: {
          globalIds: output('globalIds', instanceCount, 'uint32'),
          mergedArea: output('mergedArea', instanceCount, 'uint32'),
          status
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const {threshold, iterationCount, converged = true, forest} of submissions) {
        const parameterValues = Number.isNaN(threshold)
          ? Float32Array.of(NaN, 0.001, 0.5)
          : pack(threshold);
        parameters.write(parameterValues);
        submitGraph(device, compiled, undefined);
        const expected = computeMaskReference(tiles, parameterValues[0], pairCapacity);
        expect(await readUint32(outputBuffers.get('globalIds')!)).toEqual(
          (forest ?? expected).globalIds
        );
        expect(await readUint32(outputBuffers.get('mergedArea')!)).toEqual(
          (forest ?? expected).mergedArea
        );
        expect(await readStatus(Object.keys(status))).toEqual({
          candidateOverflow: expected.candidateOverflow,
          complete: converged ? expected.complete : 0,
          invalidCount: expected.invalidCount,
          iterationCount,
          converged: Number(converged),
          iterationLimitReached: Number(!converged)
        });
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
    for (const texture of textures) texture.destroy();
  }
}

it('merges a three-tile seam transitively and counts the union across the full tile extents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const match = {threshold: 0.4, iterationCount: 2};
  const equality = {threshold: 0.5, iterationCount: 2};
  const noMatch = {threshold: 1, iterationCount: 0};
  await compareMasks(device, SEAM_TILES, 2, [match, equality, noMatch, match]);
  await compareMasks(device, SEAM_TILES, 1, [match, equality, match]);
  await compareMasks(device, SEAM_TILES, 0, [{...match, iterationCount: 0}, noMatch]);
  await compareMasks(
    device,
    SEAM_TILES,
    1,
    [{...match, iterationCount: 1, converged: false}, noMatch],
    false,
    1
  );
});

it('mask matching excludes missing observations and distinguishes valid background and malformed labels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const values = [...SEAM_TILES[1].values];
  values[6] = 42;
  values[7] = 99;
  const tiles = [
    SEAM_TILES[0],
    {...SEAM_TILES[1], values, noDataValue: 42, validity: [0, 1, 1, 1, 1, 1, 1, 1]},
    SEAM_TILES[2]
  ];
  expect(computeMaskReference(tiles, 0.5, 2)).toEqual({
    globalIds: [0, 1, 0, 0],
    mergedArea: [8, 1, 8, 8],
    invalidCount: 1,
    complete: 0,
    candidateOverflow: 0
  });
  await compareMasks(
    device,
    tiles,
    2,
    [
      {threshold: 0.5, iterationCount: 2},
      {threshold: 1, iterationCount: 0}
    ],
    true
  );
});

it('invalid box geometry, nonfinite scores and missing class IDs are counted independently of truncation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const boxes = Float32Array.of(0, 0, 1, 1, 2, 0, 2, 1, 4, 0, 5, 1, 6, 0, 7, 1, 8, 0, 9, 1);
  const ids = await compareBoxOperations(device, operationProps(5, 1), {
    boxes: {format: 'float32x4', values: boxes},
    scores: {format: 'float32', values: Float32Array.of(1, 5, NaN, 2, -1)},
    classIds: {format: 'uint32', values: Uint32Array.of(1, 1, 1, DEDUPLICATION_BACKGROUND, 1)},
    parameters: {format: 'float32', values: pack(0.5)}
  });
  expect(ids).toEqual([0]);
});

it('compares the exact integer mask ratio against the stored float32 threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await compareMasks(device, FIVE_OF_SIX_TILES, 1, [
    {
      threshold: FIVE_OF_SIX_THRESHOLD,
      iterationCount: 2,
      forest: {globalIds: [0, 0], mergedArea: [6, 6]}
    },
    {
      threshold: FIVE_OF_SIX_THRESHOLD + 2 ** -24,
      iterationCount: 0,
      forest: {globalIds: [0, 1], mergedArea: [6, 5]}
    }
  ]);
});

it('publishes a repeatable partial forest for competing hooks and converges with another round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const partial = {
    threshold: 0.4,
    iterationCount: 1,
    converged: false,
    forest: {globalIds: [0, 1, 0], mergedArea: [2, 1, 2]}
  };
  await compareMasks(device, COMPETING_MASK_HOOKS, 2, [partial, partial, partial], false, 1);
  // First hook merges 0 and 2, the next merges 1, and the third certifies stability.
  await compareMasks(
    device,
    COMPETING_MASK_HOOKS,
    2,
    [
      {
        threshold: 0.4,
        iterationCount: 3,
        forest: {globalIds: [0, 0, 0], mergedArea: [2, 2, 2]}
      }
    ],
    false,
    64
  );
});

it('skips union rounds for empty adjacencies, disjoint tiles and a raw invalid replay threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const background = FIVE_OF_SIX_TILES.map(tile => ({
    ...tile,
    values: Array.from({length: tile.width}, () => DEDUPLICATION_BACKGROUND)
  }));
  const disjoint = [COMPETING_MASK_HOOKS[0], {...COMPETING_MASK_HOOKS[1], columnOffset: 3}];
  await compareMasks(device, background, 1, [{threshold: 0.4, iterationCount: 0}], false, 64);
  await compareMasks(device, disjoint, 2, [{threshold: 0.4, iterationCount: 0}]);
  const combined = {threshold: 0.4, iterationCount: 2};
  await compareMasks(device, SEAM_TILES, 2, [
    combined,
    {threshold: NaN, iterationCount: 0},
    combined
  ]);
});

it('Gaussian decay keeps a normal adjusted score when the decay factor alone underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scores = Float32Array.of(2e30, 1e30, 0);
  for (const minimumScore of [1e-27, 0]) {
    const gpu = await runOperationGraph(device, {
      inputs: {
        boxes: {format: 'float32x4', values: Float32Array.of(0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1)},
        scores: {format: 'float32', values: scores},
        classIds: {format: 'uint32', values: Uint32Array.of(0, 0, 0)},
        parameters: {
          format: 'float32',
          values: getGPUInstanceDeduplicationParameterValues({
            intersectionOverUnionThreshold: 0.5,
            gaussianSigma: 1 / 128,
            minimumScore
          })
        }
      },
      outputs: [
        'ids',
        'selectedScores',
        'count',
        'requiredCount',
        'overflow',
        'complete',
        'invalidCount'
      ],
      operations: [
        new GPUInstanceDeduplicationOperation({...operationProps(3, 3), suppression: 'gaussian'})
      ]
    });
    const expectedIds = minimumScore > 0 ? [0, 1] : [0, 1, 2];
    expect([...gpu['ids'].subarray(0, expectedIds.length)]).toEqual(expectedIds);
    expect([...gpu['count']]).toEqual([expectedIds.length]);
    expect([...gpu['requiredCount']]).toEqual([expectedIds.length]);
    expect([...gpu['overflow']]).toEqual([0]);
    expect([...gpu['complete']]).toEqual([1]);
    expect([...gpu['invalidCount']]).toEqual([0]);
    const adjusted = gpu['selectedScores'][1];
    expect(adjusted).toBeGreaterThan(1e-27);
    const expected = scores[1] * Math.exp(-128);
    expect(Math.abs(adjusted / expected - 1)).toBeLessThan(3e-5);
    if (minimumScore === 0) expect(gpu['selectedScores'][2]).toBe(0);
  }
});

it('classifies portable box spans before any overlap comparison', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    boxes: {format: 'float32x4', values: PORTABLE_SPAN_BOXES},
    scores: {format: 'float32', values: Float32Array.of(2, 1)},
    classIds: {format: 'uint32', values: Uint32Array.of(0, 0)},
    parameters: {format: 'float32', values: pack(1)}
  } as const;
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: ['ids', 'count', 'invalidCount', 'complete'],
    operations: [new GPUInstanceDeduplicationOperation(operationProps(2, 2))]
  });
  expect(gpu['ids'][0]).toBe(1);
  expect([...gpu['count']]).toEqual([1]);
  expect([...gpu['invalidCount']]).toEqual([1]);
  expect([...gpu['complete']]).toEqual([0]);
});

it.each([2 ** -62, 1, 2 ** 59])('hard NMS resolves a rounded span tie at scale %s', async scale => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The three outer boxes round to the same spans. Only the inset one
  // covers less than four times the inner area and suppresses the inner box.
  for (const inset of [2 ** -24, 0, -(2 ** -24)]) {
    const ids = await compareBoxOperations(device, operationProps(2, 2), {
      boxes: {
        format: 'float32x4',
        values: Float32Array.from([inset, inset, 2, 2, 1, 1, 2, 2], value => value * scale)
      },
      scores: {format: 'float32', values: Float32Array.of(2, 1)},
      classIds: {format: 'uint32', values: Uint32Array.of(0, 0)},
      parameters: {format: 'float32', values: pack(0.25)}
    });
    expect(ids).toEqual(inset > 0 ? [0] : [0, 1]);
  }
});

it.each([
  2 ** -63,
  2 ** 59
])('hard NMS retains only the higher-scored box at side length %s', async side => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // At the smaller scale the individual areas are normal and the unscaled intersection is subnormal.
  const ids = await compareBoxOperations(device, operationProps(2, 2), {
    boxes: {
      format: 'float32x4',
      values: Float32Array.of(0, 0, side, side, side / 2, 0, (3 * side) / 2, side)
    },
    scores: {format: 'float32', values: Float32Array.of(1, 2)},
    classIds: {format: 'uint32', values: Uint32Array.of(0, 0)},
    parameters: {format: 'float32', values: pack(0.25)}
  });
  expect(ids).toEqual([1]);
});

it('Gaussian decay retains the penalty when a small overlap squared is subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallSide = 2 ** -32;
  const gpu = await runOperationGraph(device, {
    inputs: {
      boxes: {format: 'float32x4', values: Float32Array.of(0, 0, 1, 1, 0, 0, smallSide, smallSide)},
      scores: {format: 'float32', values: Float32Array.of(2, 1)},
      classIds: {format: 'uint32', values: Uint32Array.of(0, 0)},
      parameters: {
        format: 'float32',
        values: getGPUInstanceDeduplicationParameterValues({
          intersectionOverUnionThreshold: 0.5,
          gaussianSigma: 2 ** -126
        })
      }
    },
    outputs: ['ids', 'selectedScores', 'count'],
    operations: [
      new GPUInstanceDeduplicationOperation({...operationProps(2, 2), suppression: 'gaussian'})
    ]
  });
  expect([...gpu['ids']]).toEqual([0, 1]);
  expect([...gpu['count']]).toEqual([2]);
  // IoU is 2^-64, so its square divided by sigma is 2^-2.
  expect(gpu['selectedScores'][1]).toBeCloseTo(Math.exp(-0.25), 5);
});
