// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {dirname, join} from 'node:path';
import {scaleThreshold} from 'd3-scale';
import {afterAll, afterEach, expect, test, vi} from 'vitest';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {
  createNativeStylePlan,
  type NativeStyleLayer,
  type NativeStylePlanContext,
  type NativeJenksThresholds
} from '../../../examples/deck/kepler-compute/src/native-style-plan';
import {computeNativeJenksBreaks} from '../../../examples/deck/kepler-compute/src/native-jenks-breaks';
import {computeJenksBreaksInWorker} from '../../../examples/deck/kepler-compute/src/native-jenks-worker-client';
import {
  readNativeJenksThresholds,
  type NativeJenksReadProps
} from '../../../examples/deck/kepler-compute/src/native-jenks-reader';
import {getResidentStyleLegendRows} from '../../../examples/deck/kepler-compute/src/resident-style-legend';
import {getKeplerResidentStyleKey, type KeplerResidentStylePlan} from '../src/styles/style-plan';

vi.hoisted(() => vi.resetModules());
afterAll(() => {
  vi.doUnmock('@kepler.gl/components');
  vi.resetModules();
});

vi.mock('@kepler.gl/components', () => ({LayerColorLegendFactory: () => () => null}));

const require = createRequire(import.meta.url);
const {default: nativeJenks} = require(
  join(dirname(require.resolve('@kepler.gl/utils')), 'jenks.js')
) as {
  default(values: number[] | Float32Array, classCount: number): number[];
};
function runNativeJenks(values: ArrayLike<number>, classCount: number): number[] {
  if (Array.isArray(values) || values instanceof Float32Array)
    return nativeJenks(values, classCount);
  throw new Error('Expected a number array or Float32Array for native Jenks');
}
const source = {datasetId: 'jenks', revision: 4};
const palette = ['#ff0000', '#00ff00', '#0000ff'];
const layer: NativeStyleLayer = {
  id: 'points',
  type: 'point',
  config: {
    dataId: source.datasetId,
    color: [0, 0, 0],
    colorField: {name: 'value'},
    colorScale: 'jenks',
    // Native resident table bridges intentionally publish an empty placeholder here.
    colorDomain: [],
    visConfig: {colorRange: {colors: palette}}
  }
};
const context: NativeStylePlanContext = {source, columns: {value: {format: 'float32'}}, zoom: 12};
function controls(
  values: readonly number[],
  overrides: Partial<NativeJenksThresholds> = {}
): NativeJenksThresholds {
  return {source, column: 'value', classCount: 3, values, ...overrides};
}
function translated(values: readonly number[], options = context): KeplerResidentStylePlan {
  const result = createNativeStylePlan(layer, {
    ...options,
    jenksThresholds: {fillColor: controls(values)}
  });
  if (!result.supported) throw new Error(result.reasons.join(' '));
  const channel = result.plan.channels.fillColor;
  if (channel?.kind !== 'resident') throw new Error('Expected resident color channel');
  return channel.plan;
}

test('pinned Jenks is seeded candidate search, not the existing exact Fisher-Jenks objective', () => {
  const values = Array.from({length: 20}, (_, index) => index);
  const breaks = nativeJenks(values, 5);
  expect(breaks).toEqual([4, 8, 11, 16]);
  const cost = (thresholds: number[]) => {
    let total = 0;
    for (let index = 0; index <= thresholds.length; index++) {
      const group = values.filter(
        value =>
          value >= (thresholds[index - 1] ?? -Infinity) && value < (thresholds[index] ?? Infinity)
      );
      const mean = group.reduce((sum, value) => sum + value, 0) / group.length;
      total += group.reduce((sum, value) => sum + (value - mean) ** 2, 0);
    }
    return total;
  };
  expect(cost(breaks)).toBe(27);
  expect(cost([4, 8, 12, 16])).toBe(25);
});

test.each([
  [7, 7, 7],
  [1, 1, 2, 2],
  [0, 1, 2, 3, 10, 11, 12, 13],
  []
])('explicit pinned Jenks boundaries preserve ties, threshold equality and unused colors for %j', (...values: number[]) => {
  const boundaries = nativeJenks(values, 3);
  const plan = translated(boundaries);
  expect(plan.kind).toBe('color');
  if (plan.kind !== 'color') throw new Error('Expected color plan');
  expect(plan.scale).toBe('threshold');
  expect(plan.domain).toEqual({kind: 'fixed', values: boundaries});
  expect(plan.palette.length).toBe(boundaries.length + 1);
  const original = scaleThreshold<number, string>().domain(boundaries).range(palette);
  const resident = scaleThreshold<number, number>()
    .domain(plan.domain.kind === 'fixed' ? [...plan.domain.values] : [])
    .range([...plan.palette]);
  const colors = [0xff0000ff, 0xff00ff00, 0xffff0000];
  for (const value of [-100, ...values, ...boundaries, 100])
    expect(resident(value)).toBe(colors[palette.indexOf(original(value))]);
  const rows = getResidentStyleLegendRows({
    styleId: plan.id,
    revision: 1,
    source,
    scale: plan.scale,
    domain: boundaries,
    domainStatus: 'valid',
    finiteCount: null,
    palette: plan.palette,
    numericalPolicy: 'float32'
  });
  if (boundaries.length) {
    expect(rows[0].label).toBe(`< ${boundaries[0]}`);
    expect(rows.at(-1)?.label).toBe(`≥ ${boundaries.at(-1)}`);
  } else expect(rows).toEqual([{color: colors[0], label: 'All finite values'}]);
});

test('Jenks controls reject missing, stale and nonrepresentable domains before a resident plan publishes', () => {
  expect(createNativeStylePlan(layer, context)).toMatchObject({
    supported: false,
    reasons: [expect.stringContaining('explicit or host-derived thresholds')]
  });
  for (const changed of [
    controls([1, 2], {source: {...source, revision: 3}}),
    controls([1, 2], {column: 'other'}),
    controls([1, 2], {classCount: 2}),
    controls([1, 2], {selectionRevision: 2}),
    controls([1, 0]),
    controls([0.1, 2]),
    controls([NaN, 2]),
    controls([1, Infinity]),
    controls([1, 2, 3])
  ])
    expect(
      createNativeStylePlan(layer, {...context, jenksThresholds: {fillColor: changed}}).supported
    ).toBe(false);
  expect(
    createNativeStylePlan(layer, {
      ...context,
      domains: {fillColor: {kind: 'selection', revision: 3}},
      jenksThresholds: {fillColor: controls([1, 2], {selectionRevision: 2})}
    }).supported
  ).toBe(false);
  const result = createNativeStylePlan(layer, {
    ...context,
    domains: {fillColor: {kind: 'selection', revision: 3}},
    jenksThresholds: {fillColor: controls([1, 2], {selectionRevision: 3})}
  });
  expect(result).toMatchObject({
    supported: true,
    plan: {
      channels: {
        fillColor: {
          kind: 'resident',
          plan: {domain: {kind: 'fixed', values: [1, 2], selectionRevision: 3}}
        }
      }
    }
  });
});

test('Jenks enforces the declared bounded color capacity instead of silently truncating classes', () => {
  const colors = Array.from({length: 64}, () => '#000000');
  const result = createNativeStylePlan(
    {...layer, config: {...layer.config, visConfig: {colorRange: {colors}}}},
    {...context, jenksThresholds: {fillColor: controls([], {classCount: 64})}}
  );
  expect(result).toMatchObject({supported: false, reasons: [expect.stringContaining('1 to 63')]});
});

test('editing derived Jenks breaks as native custom breaks yields a new matching resident plan', () => {
  const derived = translated([4, 9]);
  const edited = createNativeStylePlan(
    {
      ...layer,
      config: {
        ...layer.config,
        colorScale: 'custom',
        visConfig: {
          colorRange: {
            colors: [],
            colorMap: [
              [4, palette[0]],
              [10, palette[1]],
              [null, palette[2]]
            ]
          }
        }
      }
    },
    context
  );
  if (!edited.supported) throw new Error(edited.reasons.join(' '));
  const channel = edited.plan.channels.fillColor;
  if (channel?.kind !== 'resident' || channel.plan.kind !== 'color')
    throw new Error('Expected resident color channel');
  expect(channel.plan.domain).toMatchObject({kind: 'fixed', values: [4, 4, 10, 10]});
  expect(getKeplerResidentStyleKey(channel.plan)).not.toBe(getKeplerResidentStyleKey(derived));
  expect(channel.plan.palette).toHaveLength(derived.kind === 'color' ? derived.palette.length : 0);
});

const device = new NullDevice({});
const vectors: Array<{destroy(): void}> = [];
afterEach(() => {
  for (const vector of vectors.splice(0)) vector.destroy();
});
afterAll(() => device.destroy());

function makeVector<Format extends 'float32' | 'uint32'>(
  name: string,
  format: Format,
  chunks: readonly number[][]
): GPUVector<Format> {
  const data = chunks.map(chunk => {
    const values = format === 'float32' ? Float32Array.from(chunk) : Uint32Array.from(chunk);
    return new GPUData<Format>({
      format,
      length: values.length,
      buffer: device.createBuffer({data: values}),
      ownsBuffer: true
    });
  });
  const vector = new GPUVector({type: 'data', name, format, data, ownsData: true});
  vectors.push(vector);
  return vector;
}

function makeReservation(
  byteLength: number,
  release: () => void = () => {}
): ReturnType<NativeJenksReadProps['reserveMemory']> {
  return {byteLength, memoryKind: 'cpu', isActive: true, resize() {}, release};
}

function readProps(
  chunks: number[][],
  overrides: Partial<NativeJenksReadProps> = {}
): NativeJenksReadProps {
  return {
    source,
    column: 'value',
    classCount: 3,
    values: makeVector('values', 'float32', chunks),
    reserveMemory: byteLength => makeReservation(byteLength),
    computeBreaks: async (values, classCount) => {
      const response = computeNativeJenksBreaks({values, classCount}, runNativeJenks);
      if ('error' in response) throw new Error(response.error);
      return response.breaks;
    },
    ...overrides
  };
}

test('Jenks respects validity and mask and equals native across chunks', async () => {
  const values = Array.from({length: 1000}, (_, index) => (index * 37) % 101);
  const validity = values.map((_, index) => (index % 10 ? 1 : 0));
  const mask = values.map((_, index) => (index % 7 ? 1 : 0));
  const expected = nativeJenks(
    values.filter((_, index) => validity[index] && mask[index]),
    3
  );
  const result = await readNativeJenksThresholds(
    readProps([values.slice(0, 400), values.slice(400)], {
      validity: makeVector('validity', 'uint32', [validity.slice(0, 400), validity.slice(400)]),
      mask: makeVector('mask', 'uint32', [mask.slice(0, 400), mask.slice(400)])
    })
  );
  expect(result.values).toEqual(expected);
});

test('Jenks skips physical padding and aligns validity and mask chunks by logical row', async () => {
  const firstBuffer = device.createBuffer({data: Float32Array.of(0, 50_000, 1)});
  const secondBuffer = device.createBuffer({data: Float32Array.of(99_999, 100)});
  const firstRead = vi.spyOn(firstBuffer, 'readAsync');
  const values = new GPUVector({
    type: 'data',
    name: 'strided-values',
    format: 'float32',
    ownsData: true,
    data: [
      new GPUData({
        format: 'float32',
        buffer: firstBuffer,
        length: 2,
        byteStride: 8,
        ownsBuffer: true
      }),
      new GPUData({
        format: 'float32',
        buffer: secondBuffer,
        length: 1,
        byteOffset: 4,
        ownsBuffer: true
      })
    ]
  });
  vectors.push(values);
  const computeBreaks = vi.fn(async (packed: Float32Array, classCount: number) =>
    runNativeJenks(packed, classCount)
  );
  const validity = makeVector('validity', 'uint32', [[1, 1, 1]]);
  const mask = makeVector('mask', 'uint32', [[1, 0, 1]]);
  const strided = await readNativeJenksThresholds(
    readProps([], {values, classCount: 2, validity, mask, computeBreaks})
  );
  expect(firstRead).toHaveBeenCalledExactlyOnceWith(0, 12);
  expect(computeBreaks).toHaveBeenLastCalledWith(Float32Array.of(0, 100), 2);
  expect(strided.values).toEqual([100]);

  const reChunked = await readNativeJenksThresholds(
    readProps([], {
      values,
      classCount: 2,
      validity: makeVector('validity-split', 'uint32', [[1, 0], [1]]),
      mask: makeVector('mask-split', 'uint32', [[1], [], [0, 1]]),
      computeBreaks
    })
  );
  expect(computeBreaks).toHaveBeenLastCalledWith(Float32Array.of(0, 100), 2);
  expect(reChunked.values).toEqual([100]);
});

test('Jenks refuses a mask that does not cover all logical source rows', async () => {
  const computeBreaks = vi.fn();
  await expect(
    readNativeJenksThresholds(
      readProps([[0, 1], [100]], {
        classCount: 2,
        mask: makeVector('short-mask', 'uint32', [[1, 0]]),
        computeBreaks
      })
    )
  ).rejects.toThrow('native-jenks mask must cover exactly 3 logical rows');
  expect(computeBreaks).not.toHaveBeenCalled();
});

test('Jenks refuses a physical stride that overlaps a Float32 payload', async () => {
  const values = new GPUVector({
    type: 'data',
    name: 'overlapping-values',
    format: 'float32',
    ownsData: true,
    data: [
      new GPUData({
        format: 'float32',
        length: 2,
        byteStride: 2,
        buffer: device.createBuffer({data: Float32Array.of(1, 2)}),
        ownsBuffer: true
      })
    ]
  });
  vectors.push(values);
  const reserveMemory = vi.fn();
  await expect(readNativeJenksThresholds(readProps([], {values, reserveMemory}))).rejects.toThrow(
    'native-jenks values byte layouts require nonnegative safe offsets and a safe stride of at least 4 bytes'
  );
  expect(reserveMemory).not.toHaveBeenCalled();
});

test('Jenks has no row cap and equals native above 262,144 rows, masked and with non-finite values', async () => {
  const total = 262144 + 50000;
  const values = Array.from({length: total}, (_, index) => {
    const cluster = index % 3;
    return Math.fround(cluster * 1000 + ((index * 7919) % 1000) / 10);
  });
  values[5] = NaN;
  values[6] = Infinity;
  const mask = values.map((_, index) => (index % 11 ? 1 : 0));
  const half = Math.floor(total / 2);
  const reserved: number[] = [];
  const chunks = [values.slice(0, half), values.slice(half)];
  const maskChunks = [mask.slice(0, half), mask.slice(half)];
  for (const masked of [false, true]) {
    const result = await readNativeJenksThresholds(
      readProps(chunks, {
        ...(masked ? {mask: makeVector('mask', 'uint32', maskChunks)} : {}),
        reserveMemory: byteLength => {
          reserved.push(byteLength);
          return makeReservation(byteLength);
        }
      })
    );
    const expected = nativeJenks(
      values.filter((value, index) => Number.isFinite(value) && (!masked || mask[index])),
      3
    );
    expect(result.values).toEqual(expected);
  }
  // The reservation covers the full list; there is no refusal other than the registry's.
  expect(reserved[0]).toBeGreaterThanOrEqual(total * 4);
});

test('Jenks releases its reservation and propagates a registry refusal or worker failure', async () => {
  const release = vi.fn();
  await expect(
    readNativeJenksThresholds(
      readProps([[1, 2, 3]], {
        reserveMemory: byteLength => makeReservation(byteLength, release),
        computeBreaks: async () => {
          throw new Error('worker failed');
        }
      })
    )
  ).rejects.toThrow('worker failed');
  expect(release).toHaveBeenCalledTimes(1);
  await expect(
    readNativeJenksThresholds(
      readProps([[1, 2, 3]], {
        reserveMemory: () => {
          throw new Error('over budget');
        }
      })
    )
  ).rejects.toThrow('over budget');
});

test('pure Jenks core wraps native results and errors for the worker', () => {
  expect(
    computeNativeJenksBreaks(
      {values: new Float32Array([0, 1, 2, 3, 10, 11, 12, 13]), classCount: 3},
      runNativeJenks
    )
  ).toEqual({breaks: nativeJenks([0, 1, 2, 3, 10, 11, 12, 13], 3)});
  expect(
    computeNativeJenksBreaks({values: new Float32Array(1), classCount: 2}, () => {
      throw new Error('boom');
    })
  ).toEqual({error: 'boom'});
});

test('native worker fallback preserves the pinned repeated thresholds and seeded result', async () => {
  vi.stubGlobal('Worker', undefined);
  try {
    const fixtures = [
      {values: Float32Array.of(1, 2, 2), classCount: 4, expected: [2, 2, 2]},
      {
        values: Float32Array.from({length: 20}, (_, row) => row),
        classCount: 5,
        expected: [4, 8, 11, 16]
      }
    ];
    for (const {values, classCount, expected} of fixtures) {
      expect(runNativeJenks(values, classCount)).toEqual(expected);
      await expect(
        computeJenksBreaksInWorker({values, classCount}, async () => runNativeJenks)
      ).resolves.toEqual(expected);
    }
  } finally {
    vi.unstubAllGlobals();
  }
});
