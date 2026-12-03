// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURasterThreshold} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  addGPUPredictionReconciliationPolygonInput,
  GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH,
  GPUPredictionReconciliation,
  getGPUPredictionReconciliationParameterValues,
  getGPUPredictionReconciliationRasterParameterValues,
  type GPUPredictionReconciliationProps
} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {
  getGPURasterMaskPolygonsParameterValues,
  GPURasterMaskPolygons,
  type GPURasterMaskPolygonsOutput
} from '../../../src/raster-analysis/mask-polygons/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getLiveReconciliationReference,
  getLiveReconciliationScene,
  LIVE_RECONCILIATION_CAPACITY,
  LIVE_RECONCILIATION_FRAMES,
  LIVE_RECONCILIATION_GRID,
  LIVE_RECONCILIATION_ZONE_COUNT,
  LIVE_RECONCILIATION_ZONE_GRID,
  LIVE_RECONCILIATION_ZONE_LABELS,
  LIVE_RECONCILIATION_ZONE_POLYGONS
} from './live-reconciliation-reference';
import {
  createReconciliationProps,
  RECONCILIATION_TEST_THRESHOLDS,
  type ReconciliationTestFormat,
  type ReconciliationTestInput,
  type ReconciliationZoneFixture,
  type TestZoneMode
} from './prediction-reconciliation-fixture';
import {
  NO_ROW,
  POLYGON_ZONES,
  RASTER_GRID,
  RASTER_ZONE_COUNT,
  RECONCILIATION_SCENE,
  polygonZone,
  rasterZone,
  referenceReconciliation,
  type ReconciliationScene
} from './prediction-reconciliation-reference';

const COMPONENT_COUNT: Record<ReconciliationTestFormat, number> = {
  float32: 1,
  float32x2: 2,
  float32x3: 3,
  uint32: 1,
  uint32x2: 2,
  uint32x3: 3
};
const CANARY = 79;
const FLOAT_CANARY_WORD = new Uint32Array(Float32Array.of(CANARY).buffer)[0];
const NAN_WORD = 0x7fc00000;
const FLOAT_TOLERANCE = 2e-5;
const LIVE_RECONCILIATION_PARAMETERS = getGPUPredictionReconciliationParameterValues({
  ...RECONCILIATION_TEST_THRESHOLDS,
  conflation: {...RECONCILIATION_TEST_THRESHOLDS.conflation, searchDistance: 0}
});

function createReconciliationGraph(
  device: Device,
  {
    scene = RECONCILIATION_SCENE,
    zoneMode,
    candidateCapacity,
    maximumIterations,
    polygonZoneCapacity,
    zoneFixture,
    configure
  }: {
    scene?: ReconciliationScene;
    zoneMode?: TestZoneMode;
    candidateCapacity?: number;
    maximumIterations?: number;
    polygonZoneCapacity?: number;
    zoneFixture?: ReconciliationZoneFixture;
    configure?: (
      props: GPUPredictionReconciliationProps,
      graph: GPUCommandGraph,
      input: ReconciliationTestInput
    ) => void;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const inputs = new Map<string, Buffer>();
  const outputs = new Map<
    string,
    {buffer: Buffer; slots: number; padding: number; integer: boolean}
  >();
  const destroyBuffers = () => {
    for (const buffer of inputs.values()) buffer.destroy();
    for (const {buffer} of outputs.values()) buffer.destroy();
  };

  try {
    const input: ReconciliationTestInput = (name, format, length, values) => {
      const buffer = values.length
        ? createInputBuffer(device, values)
        : createOutputBuffer(device, COMPONENT_COUNT[format]);
      inputs.set(name, buffer);
      return importGraphBuffer(graph, name, buffer, format, length);
    };
    const props = createReconciliationProps(
      scene,
      input,
      (name, format, length) => {
        const padding = COMPONENT_COUNT[format];
        const slots = length * padding;
        const integer = format.startsWith('uint32');
        const buffer = createOutputBuffer(device, slots + 2 * padding);
        const values = integer
          ? new Uint32Array(slots + 2 * padding)
          : new Float32Array(slots + 2 * padding);
        buffer.write(values.fill(CANARY));
        outputs.set(name, {buffer, slots, padding, integer});
        const storage = importGraphBuffer(graph, name, buffer, format);
        return graph.createDataView(storage.buffer, {format, length, byteOffset: padding * 4});
      },
      zoneMode,
      zoneFixture
    );
    if (candidateCapacity !== undefined) props.candidateCapacity = candidateCapacity;
    if (maximumIterations !== undefined) props.maximumIterations = maximumIterations;
    if (polygonZoneCapacity !== undefined && props.zones?.kind === 'polygons') {
      props.zones.candidateCapacity = polygonZoneCapacity;
    }
    configure?.(props, graph, input);
    graph.add(new GPUPredictionReconciliation(props));
    const compiled = graph.compile();
    return {
      async run(readWords = false): Promise<Record<string, number[]>> {
        submitGraph(device, compiled, undefined);
        return Object.fromEntries(
          await Promise.all(
            [...outputs].map(async ([name, {buffer, slots, padding, integer}]) => {
              const values =
                integer || readWords ? await readUint32(buffer) : await readFloat32(buffer);
              const canary = readWords && !integer ? FLOAT_CANARY_WORD : CANARY;
              const canaries = Array(padding).fill(canary);
              expect(values.slice(0, padding), `${name} leading canary`).toEqual(canaries);
              expect(values.slice(padding + slots), `${name} trailing canary`).toEqual(canaries);
              return [name, values.slice(padding, padding + slots)] as const;
            })
          )
        );
      },
      write(name: string, values: Float32Array | Uint32Array) {
        inputs.get(name)!.write(values);
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

function expectFloats(actual: number[], expected: number[], name: string) {
  expect(actual, name).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    const context = `${name}[${index}]`;
    if (Number.isNaN(value)) {
      expect(actual[index], context).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), context).toBe(true);
      expect(Math.abs(actual[index] - value), context).toBeLessThanOrEqual(FLOAT_TOLERANCE);
    }
  }
}

function expectSummary(
  actual: Record<string, number[]>,
  name: 'summary' | 'zones',
  groups: ReturnType<typeof referenceReconciliation>['zones']
) {
  expect(actual[`${name}.counts`]).toEqual(groups.flatMap(group => group.counts));
  expect(actual[`${name}.changeCounts`]).toEqual(groups.flatMap(group => group.changeCounts));
  expect(actual[`${name}.validity`]).toEqual(groups.map(() => 1));
  expectFloats(
    actual[`${name}.metrics`],
    groups.flatMap(group => group.metrics),
    `${name}.metrics`
  );
}

function expectReference(
  actual: Record<string, number[]>,
  oracle: ReturnType<typeof referenceReconciliation>,
  checkComponentStatus = true
) {
  for (const side of ['prediction', 'reference'] as const) {
    const rows = oracle[side];
    expect(actual[`${side}.matchRows`]).toEqual(rows.map(row => row.matchRow));
    expect(actual[`${side}.changeFlags`]).toEqual(rows.map(row => row.flags));
    expect(actual[`${side}.zoneRows`]).toEqual(rows.map(row => row.zone));
    expect(actual[`${side}.validity`]).toEqual(rows.map(() => 1));
    expectFloats(
      actual[`${side}.metrics`],
      rows.flatMap(row => row.metrics),
      `${side}.metrics`
    );
    expectFloats(
      actual[`${side}.distances`],
      rows.flatMap(row => row.distances),
      `${side}.distances`
    );
  }
  expectSummary(actual, 'summary', [oracle.summary]);
  if (oracle.zones.length) expectSummary(actual, 'zones', oracle.zones);
  expect(actual['status.complete']).toEqual([1]);
  expect(actual['status.inputIncomplete']).toEqual([0]);
  expect(actual['status.candidateOverflow']).toEqual([0]);
  expect(actual['status.invalidCount']).toEqual([0]);
  expect(actual['status.unresolvedCount']).toEqual([0]);
  expect(actual['status.approximation']).toEqual([1]);
  if (checkComponentStatus) {
    expect(actual['status.converged']).toEqual([1]);
    expect(actual['status.iterationLimitReached']).toEqual([0]);
  }
}

function expectWithheld(actual: Record<string, number[]>) {
  expect(actual['status.complete']).toEqual([0]);
  expect(actual['summary.validity']).toEqual([0]);
  expect(actual['summary.counts']).toEqual([0, 0, 0]);
  expect(actual['summary.changeCounts']).toEqual([0, 0]);
  expectFloats(actual['summary.metrics'], [NaN, NaN, NaN], 'summary.metrics');
  for (const side of ['prediction', 'reference'] as const) {
    expect(actual[`${side}.validity`].every(value => value === 0)).toBe(true);
    expect(actual[`${side}.matchRows`].every(value => value === NO_ROW)).toBe(true);
    expect(actual[`${side}.changeFlags`].every(value => value === NO_ROW)).toBe(true);
    expect(actual[`${side}.zoneRows`].every(value => value === NO_ROW)).toBe(true);
    expect(actual[`${side}.metrics`].every(Number.isNaN)).toBe(true);
    expect(actual[`${side}.distances`].every(Number.isNaN)).toBe(true);
  }
}

function getSyntheticImage(columns: readonly number[]): Float32Array {
  const {width, height} = LIVE_RECONCILIATION_GRID;
  const image = new Float32Array(width * height).fill(0.25);
  for (const column of columns) image[width + column] = 0.75;
  return image;
}

function createImageReconciliationGraph(
  device: Device,
  zoneMode: 'area' | 'polygons',
  imageColumns: readonly number[],
  fixedCount?: number
) {
  const grid = LIVE_RECONCILIATION_GRID;
  const cellCount = grid.width * grid.height;
  const capacity = LIVE_RECONCILIATION_CAPACITY;
  // The fixture allocator sizes the feature outputs from this scene. The prediction geometry
  // itself is supplied by the polygonizer below.
  const scene = getLiveReconciliationScene(
    fixedCount === undefined ? [1, 3, 5, 7] : imageColumns
  );
  return createReconciliationGraph(device, {
    scene,
    zoneMode,
    candidateCapacity: 3,
    polygonZoneCapacity: 6, // Three references and at most three live centroids.
    zoneFixture: {
      polygons: LIVE_RECONCILIATION_ZONE_POLYGONS,
      raster: {
        grid: LIVE_RECONCILIATION_ZONE_GRID,
        labels: LIVE_RECONCILIATION_ZONE_LABELS,
        zoneCount: LIVE_RECONCILIATION_ZONE_COUNT
      }
    },
    configure: (props, graph, input) => {
      props.parameters = input(
        'live-comparison-parameters',
        'float32',
        LIVE_RECONCILIATION_PARAMETERS.length,
        LIVE_RECONCILIATION_PARAMETERS
      );
      const image = input('image', 'float32', cellCount, getSyntheticImage(imageColumns));
      const mask = createTransientView(graph, 'foreground-mask', 'uint32', cellCount);
      new GPURasterThreshold({
        width: grid.width,
        height: grid.height,
        input: {
          id: 'image-intensity',
          format: 'float32',
          storage: {kind: 'buffer', values: image}
        },
        threshold: 0.5,
        output: mask
      }).addToGraph(graph);

      const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
      const polygons: GPURasterMaskPolygonsOutput = {
        positions: createTransientView(graph, 'polygon-vertices', 'float32x2', capacity * 5),
        ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', capacity + 1),
        polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', capacity + 1),
        polygonClassValue: createTransientView(graph, 'polygon-classes', 'uint32', capacity),
        polygonArea: createTransientView(graph, 'polygon-areas', 'float32', capacity),
        sourceFeatureRows: createTransientView(graph, 'polygon-source-rows', 'uint32', capacity),
        status: {
          count: scalar('polygon-count'),
          requiredCount: scalar('required-polygon-count'),
          ringCount: scalar('ring-count'),
          requiredRingCount: scalar('required-ring-count'),
          vertexCount: scalar('vertex-count'),
          requiredVertexCount: scalar('required-vertex-count'),
          overflow: scalar('polygon-overflow'),
          complete: scalar('polygon-complete')
        }
      };
      const parameters = getGPURasterMaskPolygonsParameterValues({noDataValue: 0}, grid);
      graph.add(
        new GPURasterMaskPolygons({
          grid,
          input: {id: 'foreground', format: 'uint32', storage: {kind: 'buffer', values: mask}},
          output: polygons,
          parameters: input('polygon-parameters', 'float32', parameters.length, parameters)
        })
      );
      // Exercise applying numeric adapter ports to props that still carry a prior live count.
      if (fixedCount !== undefined) {
        props.predictionCount = input('previous-count', 'uint32', 1, Uint32Array.of(0));
      }
      Object.assign(
        props,
        addGPUPredictionReconciliationPolygonInput(
          graph,
          'polygon-input',
          fixedCount ?? polygons.status.count,
          polygons
        )
      );
    }
  });
}

it.each(['area', 'polygons'] as const)(
  'replays imagery through a resident polygon prefix and matches fixed-count %s output words',
  async zoneMode => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const live = createImageReconciliationGraph(device, zoneMode, LIVE_RECONCILIATION_FRAMES[0]);
    try {
      for (const columns of LIVE_RECONCILIATION_FRAMES) {
        live.write('image', getSyntheticImage(columns));
        const actual = await live.run(true);
        const prefix = {...actual};
        for (const [field, width, sentinel] of [
          ['matchRows', 1, NO_ROW],
          ['changeFlags', 1, NO_ROW],
          ['zoneRows', 1, NO_ROW],
          ['validity', 1, 0],
          ['metrics', 3, NAN_WORD],
          ['distances', 2, NAN_WORD]
        ] as const) {
          const name = `prediction.${field}`;
          const end = columns.length * width;
          expect(actual[name].slice(end), `${name} inactive words`).toEqual(
            Array((LIVE_RECONCILIATION_CAPACITY - columns.length) * width).fill(sentinel)
          );
          prefix[name] = actual[name].slice(0, end);
        }
        const fixed = createImageReconciliationGraph(device, zoneMode, columns, columns.length);
        try {
          expect(prefix).toEqual(await fixed.run(true));
        } finally {
          fixed.destroy();
        }
        const decoded = Object.fromEntries(
          Object.entries(prefix).map(([name, words]) => [
            name,
            name.endsWith('.metrics') || name.endsWith('.distances')
              ? Array.from(new Float32Array(Uint32Array.from(words).buffer))
              : words
          ])
        );
        expectReference(decoded, getLiveReconciliationReference(columns));
      }
    } finally {
      live.destroy();
    }
  },
  60_000
);

it('preserves correspondence and zonal results with competing overlap edges and one round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const footprint = [1, 1, 2, 2] as const;
  const scene: ReconciliationScene = {
    prediction: [footprint, footprint],
    reference: [footprint],
    predictionForReference: [0]
  };
  const zoneFixture = {polygons: LIVE_RECONCILIATION_ZONE_POLYGONS};
  const configuration = {
    zoneMode: 'polygons',
    candidateCapacity: 2,
    maximumIterations: 1,
    polygonZoneCapacity: 3,
    zoneFixture
  } as const;
  const live = createReconciliationGraph(device, {
    ...configuration,
    scene: {...scene, prediction: [...scene.prediction, footprint]},
    configure: (props, _graph, input) => {
      props.predictionCount = input('count', 'uint32', 1, Uint32Array.of(2));
    }
  });
  try {
    const fixed = createReconciliationGraph(device, {...configuration, scene});
    try {
      const expected = referenceReconciliation(scene, {
        getZone: () => 0,
        zoneCount: LIVE_RECONCILIATION_ZONE_COUNT
      });
      const fixedResult = await fixed.run();
      const liveResult = await live.run();
      for (const [field, width] of [
        ['matchRows', 1],
        ['changeFlags', 1],
        ['zoneRows', 1],
        ['validity', 1],
        ['metrics', 3],
        ['distances', 2]
      ] as const) {
        const name = `prediction.${field}`;
        liveResult[name] = liveResult[name].slice(0, 2 * width);
      }
      for (const result of [fixedResult, liveResult]) {
        expect(result['status.iterationCount']).toEqual([1]);
        const [converged] = result['status.converged'];
        const [limitReached] = result['status.iterationLimitReached'];
        expect([[1, 0], [0, 1]]).toContainEqual([converged, limitReached]);
        // Either component schedule leaves the mutual-best tie decided by prediction row zero.
        expectReference(result, expected, false);
        delete result['status.converged'];
        delete result['status.iterationLimitReached'];
      }
      expect(liveResult).toEqual(fixedResult);
      live.write('count', Uint32Array.of(0));
      const empty = await live.run();
      expect(empty['status.iterationCount']).toEqual([0]);
      expect(empty['status.converged']).toEqual([1]);
      expect(empty['status.iterationLimitReached']).toEqual([0]);
      expect(empty['summary.counts']).toEqual([0, 1, 0]);

      live.write('count', Uint32Array.of(2));
      const recovered = await live.run();
      expect(recovered['status.iterationCount']).toEqual([1]);
      expect(recovered['summary.counts']).toEqual(expected.summary.counts);
    } finally {
      fixed.destroy();
    }
  } finally {
    live.destroy();
  }
});

it('ignores poisoned offsets beyond the live terminal and rewrites loss on each submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createReconciliationGraph(device, {
    scene: getLiveReconciliationScene([1, 3, 5]),
    configure: (props, commandGraph, input) => {
      props.prediction.featureOffsets = input(
        'poisoned-feature-offsets',
        'uint32',
        4,
        Uint32Array.of(0, 1, NO_ROW, NO_ROW)
      );
      const storage = input('count-storage', 'uint32', 3, Uint32Array.of(NO_ROW, 1, NO_ROW));
      props.predictionCount = commandGraph.createDataView(storage.buffer, {
        format: 'uint32',
        byteOffset: 4,
        length: 1
      });
    }
  });
  try {
    graph.write('comparison-parameters', LIVE_RECONCILIATION_PARAMETERS);
    const first = await graph.run();
    expect(first['status.complete']).toEqual([1]);
    expect(first['status.invalidCount']).toEqual([0]);
    expect(first['summary.counts']).toEqual([1, 2, 0]);
    expect(first['prediction.validity']).toEqual([1, 0, 0]);

    graph.write('count-storage', Uint32Array.of(NO_ROW, 2, NO_ROW));
    const malformed = await graph.run();
    expectWithheld(malformed);
    expect(malformed['status.invalidCount']).toEqual([1]);
    expect(malformed['status.inputIncomplete']).toEqual([0]);

    graph.write('count-storage', Uint32Array.of(NO_ROW, NO_ROW, NO_ROW));
    const overCapacity = await graph.run();
    expectWithheld(overCapacity);
    expect(overCapacity['status.invalidCount']).toEqual([0]);
    expect(overCapacity['status.inputIncomplete']).toEqual([1]);

    graph.write('count-storage', Uint32Array.of(NO_ROW, 0, NO_ROW));
    const empty = await graph.run();
    expect(empty['status.complete']).toEqual([1]);
    expect(empty['status.inputIncomplete']).toEqual([0]);
    expect(empty['summary.counts']).toEqual([0, 3, 0]);
    expect(empty['prediction.validity']).toEqual([0, 0, 0]);

    graph.write('poisoned-feature-offsets', Uint32Array.of(0, 1, 2, 3));
    graph.write('count-storage', Uint32Array.of(NO_ROW, 3, NO_ROW));
    const full = await graph.run();
    expect(full['status.complete']).toEqual([1]);
    expect(full['summary.counts']).toEqual([2, 1, 1]);
    expect(full['prediction.validity']).toEqual([1, 1, 1]);

    graph.write('poisoned-feature-offsets', Uint32Array.of(0, 1, NO_ROW, NO_ROW));
    graph.write('count-storage', Uint32Array.of(NO_ROW, 1, NO_ROW));
    graph.write('prediction-complete', Uint32Array.of(0));
    const upstreamLoss = await graph.run();
    expectWithheld(upstreamLoss);
    expect(upstreamLoss['status.inputIncomplete']).toEqual([1]);

    graph.write('prediction-complete', Uint32Array.of(1));
    expect(await graph.run()).toEqual(first);
  } finally {
    graph.destroy();
  }
});

it.each([
  'polygons',
  'area',
  'point'
] as const)('matches independent footprint and object scores for %s zoning', async zoneMode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createReconciliationGraph(device, {zoneMode});
  try {
    expectReference(
      await graph.run(),
      referenceReconciliation(RECONCILIATION_SCENE, {
        getZone: zoneMode === 'polygons' ? polygonZone : point => rasterZone(point, zoneMode),
        zoneCount: zoneMode === 'polygons' ? POLYGON_ZONES.length : RASTER_ZONE_COUNT
      })
    );
  } finally {
    graph.destroy();
  }
});

it('replays thresholds, loss certificates and the raster affine with fresh outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createReconciliationGraph(device, {zoneMode: 'area'});
  const settings = {getZone: rasterZone, zoneCount: RASTER_ZONE_COUNT};
  try {
    const direct = await graph.run();
    expectReference(direct, referenceReconciliation(RECONCILIATION_SCENE, settings));
    expect(direct['status.iterationCount'][0]).toBeGreaterThan(0);
    expect(direct['status.iterationCount'][0]).toBeLessThanOrEqual(8);

    graph.write(
      'comparison-parameters',
      getGPUPredictionReconciliationParameterValues({
        ...RECONCILIATION_TEST_THRESHOLDS,
        maximumUnshiftedDistance: 0.5,
        maximumUnreshapedDistance: 1.5
      })
    );
    const replay = await graph.run();
    expect(replay['prediction.changeFlags'][3]).toBe(4);
    expectReference(
      replay,
      referenceReconciliation(RECONCILIATION_SCENE, {
        ...settings,
        shiftDistance: 0.5,
        shapeDistance: 1.5
      })
    );

    graph.write('prediction-complete', Uint32Array.of(0));
    const incomplete = await graph.run();
    expectWithheld(incomplete);
    expect(incomplete['status.inputIncomplete']).toEqual([1]);
    expect(incomplete['zones.validity']).toEqual([0, 0, 0, 0, 0]);

    graph.write('prediction-complete', Uint32Array.of(1));
    const malformedParameters = getGPUPredictionReconciliationParameterValues(
      RECONCILIATION_TEST_THRESHOLDS
    );
    malformedParameters[malformedParameters.length - 1] = NaN;
    graph.write('comparison-parameters', malformedParameters);
    expectWithheld(await graph.run());

    graph.write(
      'comparison-parameters',
      getGPUPredictionReconciliationParameterValues(RECONCILIATION_TEST_THRESHOLDS)
    );
    graph.write(
      'raster-parameters',
      new Float32Array(GPU_PREDICTION_RECONCILIATION_RASTER_PARAMETER_LENGTH)
    );
    const badAffine = await graph.run();
    expect(badAffine['status.complete']).toEqual([0]);
    expect(badAffine['summary.validity']).toEqual([1]);
    expect(badAffine['summary.counts']).toEqual([4, 1, 2]);
    expect(badAffine['zones.validity']).toEqual([0, 0, 0, 0, 0]);
    expect(badAffine['prediction.zoneRows']).toEqual(Array(6).fill(NO_ROW));

    graph.write(
      'raster-parameters',
      getGPUPredictionReconciliationRasterParameterValues(RASTER_GRID)
    );
    graph.write('prediction-feature-offsets', Uint32Array.of(0, 1, 2, 3, 4, 5, 700));
    const invalid = await graph.run();
    expectWithheld(invalid);
    expect(invalid['status.invalidCount']).toEqual([1]);
    expect(invalid['status.inputIncomplete']).toEqual([0]);

    graph.write('prediction-feature-offsets', Uint32Array.of(0, 1, 2, 3, 4, 5, 6));
    expectReference(await graph.run(), referenceReconciliation(RECONCILIATION_SCENE, settings));
  } finally {
    graph.destroy();
  }
});

it('withholds results if the correspondence candidates overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const overflow = createReconciliationGraph(device, {candidateCapacity: 1});
  try {
    const actual = await overflow.run();
    expectWithheld(actual);
    expect(actual['status.candidateOverflow']).toEqual([1]);
  } finally {
    overflow.destroy();
  }
});

it('publishes an identical match at zero component-labelling budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const square = [0, 0, 2, 2] as const;
  const scene = {prediction: [square], reference: [square], predictionForReference: [0]};
  const graph = createReconciliationGraph(device, {scene, maximumIterations: 0});
  try {
    const actual = await graph.run();
    expectSummary(actual, 'summary', [
      {counts: [1, 0, 0], changeCounts: [0, 0], metrics: [1, 1, 1]}
    ]);
    expect(actual['prediction.matchRows']).toEqual([0]);
    expect(actual['reference.matchRows']).toEqual([0]);
    expect(actual['reference.metrics']).toEqual([1, 1, 1]);
    expect(actual['status.complete']).toEqual([1]);
    expect(actual['status.candidateOverflow']).toEqual([0]);
    expect(actual['status.iterationCount']).toEqual([0]);
    expect(actual['status.converged']).toEqual([0]);
    expect(actual['status.iterationLimitReached']).toEqual([1]);
  } finally {
    graph.destroy();
  }
});

it('preserves global counts when the polygon zone candidate page overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createReconciliationGraph(device, {zoneMode: 'polygons', polygonZoneCapacity: 1});
  try {
    const actual = await graph.run();
    expect(actual['status.complete']).toEqual([0]);
    expect(actual['status.candidateOverflow']).toEqual([1]);
    expect(actual['prediction.zoneRows']).toEqual(Array(6).fill(NO_ROW));
    expect(actual['reference.zoneRows']).toEqual(Array(5).fill(NO_ROW));
    expectSummary(actual, 'summary', [referenceReconciliation(RECONCILIATION_SCENE).summary]);
    expect(actual['zones.validity']).toEqual(Array(5).fill(0));
    expect(actual['zones.counts']).toEqual(Array(15).fill(0));
    expectFloats(actual['zones.metrics'], Array(15).fill(NaN), 'zones.metrics');
  } finally {
    graph.destroy();
  }
});

it('counts only one detection in a mutual-best tie and reports the empty dataset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const duplicate: ReconciliationScene = {
    prediction: [
      [0, 0, 4, 2],
      [0, 0, 4, 2]
    ],
    reference: [[0, 0, 4, 2]],
    predictionForReference: [0]
  };
  for (const scene of [
    duplicate,
    {prediction: [], reference: [[0, 0, 4, 2]], predictionForReference: [undefined]} as const,
    {prediction: [], reference: [], predictionForReference: []} as const
  ]) {
    const graph = createReconciliationGraph(device, {scene});
    try {
      expectReference(await graph.run(), referenceReconciliation(scene));
    } finally {
      graph.destroy();
    }
  }
});

it('uses the increasing-index cell at an exact raster edge and withholds uncertain cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const raster = {
    grid: {width: 2, height: 1, pixelInterpretation: 'area', affine: [41, 0, 0, 0, 1, 0]},
    labels: Uint32Array.of(0, 1),
    zoneCount: 2
  } as const;
  const scene = {
    prediction: [],
    reference: [[40, 0, 42, 1]],
    predictionForReference: [undefined]
  } as const;
  const graph = createReconciliationGraph(device, {scene, zoneMode: 'area', zoneFixture: {raster}});
  try {
    const exact = await graph.run();
    expect(exact['reference.zoneRows']).toEqual([1]);
    expect(exact['zones.counts']).toEqual([0, 0, 0, 0, 1, 0]);
    expect(exact['zones.validity']).toEqual([1, 1]);
    expect(exact['status.complete']).toEqual([1]);

    graph.write(
      'raster-parameters',
      getGPUPredictionReconciliationRasterParameterValues({
        affine: [41 + 2 ** -30, 0, 0, 0, 1, 0]
      })
    );
    const uncertain = await graph.run();
    expect(uncertain['reference.zoneRows']).toEqual([NO_ROW]);
    expect(uncertain['zones.validity']).toEqual([0, 0]);
    expect(uncertain['status.complete']).toEqual([0]);
    expect(uncertain['status.unresolvedCount']).toEqual([1]);
    expect(uncertain['summary.counts']).toEqual([0, 1, 0]);
    expect(uncertain['summary.validity']).toEqual([1]);
  } finally {
    graph.destroy();
  }
});

it('keeps a projected centroid residual and includes a truly closed polygon edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    prediction: [],
    reference: [
      [499995, 0, 500004.96875, 1],
      [499995, 2, 500005, 3]
    ],
    predictionForReference: [undefined, undefined]
  } as const;
  const graph = createReconciliationGraph(device, {
    scene,
    zoneMode: 'polygons',
    zoneFixture: {polygons: [[500000, -1, 500020, 4]]}
  });
  try {
    const actual = await graph.run();
    expect(actual['reference.zoneRows']).toEqual([NO_ROW, 0]);
    expect(actual['zones.counts']).toEqual([0, 1, 0]);
    expect(actual['zones.validity']).toEqual([1]);
    expect(actual['status.complete']).toEqual([1]);
  } finally {
    graph.destroy();
  }
});

it('rejects a malformed zone offset even when no centroid is a candidate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    prediction: [],
    reference: [[10, 0, 12, 2]],
    predictionForReference: [undefined]
  } as const;
  const graph = createReconciliationGraph(device, {
    scene,
    zoneMode: 'polygons',
    zoneFixture: {polygons: [[0, 0, 2, 2]]}
  });
  try {
    const valid = await graph.run();
    expect(valid['zones.counts']).toEqual([0, 0, 0]);
    expect(valid['zones.validity']).toEqual([1]);

    graph.write('zones-feature-offsets', Uint32Array.of(0, 2));
    const malformed = await graph.run();
    expect(malformed['zones.validity']).toEqual([0]);
    expect(malformed['status.complete']).toEqual([0]);
    expect(malformed['status.candidateOverflow']).toEqual([0]);
    expect(malformed['status.unresolvedCount']).toEqual([1]);
    expect(malformed['summary.validity']).toEqual([1]);
    expect(malformed['summary.counts']).toEqual([0, 1, 0]);

    graph.write('zones-feature-offsets', Uint32Array.of(0, 1));
    expect((await graph.run())['zones.validity']).toEqual([1]);
  } finally {
    graph.destroy();
  }
});

it('honours unresolved upstream work from a wider status without a complete word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = createReconciliationGraph(device, {
    configure(props, _graph, input) {
      const producerStatus = {
        count: input('upstream-count', 'uint32', 1, Uint32Array.of(6)),
        overflow: input('upstream-overflow', 'uint32', 1, Uint32Array.of(0)),
        unresolvedCount: input('upstream-unresolved', 'uint32', 1, Uint32Array.of(1))
      };
      props.predictionStatus = producerStatus;
    }
  });
  try {
    const incomplete = await graph.run();
    expectWithheld(incomplete);
    expect(incomplete['status.inputIncomplete']).toEqual([1]);

    graph.write('upstream-unresolved', Uint32Array.of(0));
    expectReference(await graph.run(), referenceReconciliation(RECONCILIATION_SCENE));
  } finally {
    graph.destroy();
  }
});

it('adapts polygonizer offsets around a shell and hole and forwards the certificate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const square = [0, 0, 4, 4] as const;
  const scene = {prediction: [square], reference: [square], predictionForReference: [0]};
  const graph = createReconciliationGraph(device, {
    scene,
    configure(props, commandGraph, input) {
      const positions = input(
        'mask-polygon-positions',
        'float32x2',
        10,
        Float32Array.of(0, 0, 4, 0, 4, 4, 0, 4, 0, 0, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1)
      );
      // One live polygon, two live rings, and spare capacity in polygonOffsets.
      const polygonOffsets = input('mask-polygon-offsets', 'uint32', 3, Uint32Array.of(0, 2, 999));
      const ringOffsets = input('mask-ring-offsets', 'uint32', 3, Uint32Array.of(0, 5, 10));
      const complete = input('mask-polygon-complete', 'uint32', 1, Uint32Array.of(1));
      Object.assign(
        props,
        addGPUPredictionReconciliationPolygonInput(commandGraph, 'mask-prefix', 1, {
          positions,
          polygonOffsets,
          ringOffsets,
          status: {complete}
        })
      );
      props.maximumVerticesPerFeature = 12;
    }
  });
  try {
    const actual = await graph.run();
    expect(actual['prediction.matchRows']).toEqual([0]);
    expect(actual['reference.matchRows']).toEqual([0]);
    expectFloats(actual['prediction.metrics'], [0.75, 1, 0.75], 'prediction.metrics');
    expect(actual['summary.counts']).toEqual([1, 0, 0]);
    expect(actual['status.complete']).toEqual([1]);

    graph.write('mask-polygon-complete', Uint32Array.of(0));
    const incomplete = await graph.run();
    expectWithheld(incomplete);
    expect(incomplete['status.inputIncomplete']).toEqual([1]);
  } finally {
    graph.destroy();
  }
});

it('reports undefined smaller-footprint coverage when the area ratio is subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const largeSide = 2 ** 32;
  const smallSide = 2 ** -32;
  const scene = {
    prediction: [[0, 0, smallSide, smallSide]],
    reference: [[-largeSide, 0, 0, largeSide]],
    predictionForReference: [0]
  } as const;
  const graph = createReconciliationGraph(device, {scene});
  try {
    graph.write(
      'comparison-parameters',
      getGPUPredictionReconciliationParameterValues({
        conflation: {searchDistance: 0, minimumMatchScore: 0}
      })
    );
    const actual = await graph.run();
    expect(actual['prediction.matchRows']).toEqual([0]);
    expect(actual['reference.validity']).toEqual([1]);
    expectFloats(actual['reference.metrics'], [0, NaN, 0], 'reference.metrics');
    expect(actual['summary.counts']).toEqual([1, 0, 0]);
    expect(actual['summary.validity']).toEqual([1]);
    expect(actual['status.unresolvedCount']).toEqual([1]);
    expect(actual['status.complete']).toEqual([0]);
  } finally {
    graph.destroy();
  }
});
