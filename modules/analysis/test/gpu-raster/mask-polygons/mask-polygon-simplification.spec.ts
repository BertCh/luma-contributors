// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPULineSimplificationParameterValues,
  GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/line-simplification/index';
import {
  GPURasterMaskPolygons,
  type GPURasterMaskPolygonsStatus
} from '../../../src/raster-analysis/mask-polygons/gpu-raster-mask-polygons';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {
  getGPURasterMaskPolygonsParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
} from '../../../src/raster-analysis/mask-polygons/mask-polygons-parameters';
import {
  GPURasterMaskPolygonSimplification,
  type GPURasterMaskPolygonSimplificationProps,
  type GPURasterMaskPolygonSimplificationStatus
} from '../../../src/gpu-spatial-analysis/index';
import {MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS} from '../../../src/gpu-spatial-analysis/raster-mask-polygon-simplification/mask-polygon-simplification-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {getRingSignedArea, type MaskPolygonScene} from './mask-polygons-oracle';
import {
  computeMaskSimplificationOnCPU,
  DIAGONAL_LOBE_CONTACT,
  DIAGONAL_LOBE_MASK,
  DONUT_MASK,
  DONUT_REMOVED_POINTS,
  DONUT_TOLERANCE,
  getContactLobeSignedAreas,
  getSharedEdgeWords,
  hasUndirectedRingEdge,
  LONG_SHARED_ARC_MASK,
  NODATA_HOLE_MASK,
  reconstructMaskRings,
  ringContainsCellCenter,
  SMALL_FEATURE_MASK,
  SMALL_FEATURE_REMOVED_POINTS,
  STAIRCASE_MASK,
  STAIRCASE_REMOVED_POINTS,
  STAIRCASE_TOLERANCE,
  THIN_CELL_MASK,
  THIN_CELL_WIDTH,
  type Capacities,
  type Position
} from './mask-polygon-simplification-oracle';

const SENTINEL = 0x42424242;
const ROOMY = {polygons: 8, rings: 10, vertices: 80};

function createHarness(
  device: Device,
  scene: MaskPolygonScene,
  capacities: Capacities = ROOMY,
  options: Pick<
    GPURasterMaskPolygonSimplificationProps,
    'simplifyBoundary' | 'topologyPairCapacity' | 'maximumIterations'
  > & {
    inputCapacities?: Capacities;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function createBuffer(length: number) {
    const buffer = createOutputBuffer(device, Math.max(1, length));
    buffer.write(new Uint32Array(Math.max(1, length)).fill(SENTINEL));
    buffers.push(buffer);
    return buffer;
  }
  const classBuffer = createInputBuffer(device, Uint32Array.from(scene.values));
  buffers.push(classBuffer);
  const polygonParameters = new GPUParameterBuffer(device, {
    id: 'mask-parameters',
    format: 'float32',
    length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
    values: getGPURasterMaskPolygonsParameterValues(
      {localOrigin: scene.localOrigin, noDataValue: scene.noDataValue},
      scene.grid
    )
  });
  const simplificationParameters = new GPUParameterBuffer(device, {
    id: 'simplification-parameters',
    format: 'float32',
    length: GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH,
    values: getGPULineSimplificationParameterValues({tolerance: 0})
  });

  function allocateColumns(prefix: string, capacity: Capacities) {
    const {polygons, rings, vertices} = capacity;
    // Leave one float32x2 row in front of both position views to check their word offsets.
    const positionBuffer = createBuffer(2 * (vertices + 1));
    const positionHandle = importGraphBuffer(
      graph,
      `${prefix}-positions`,
      positionBuffer,
      'float32x2'
    ).buffer;
    const positions = graph.createDataView(positionHandle, {
      format: 'float32x2',
      length: vertices,
      byteOffset: 8
    });
    const columns = {
      positions: positionBuffer,
      ringOffsets: createBuffer(rings + 1),
      polygonOffsets: createBuffer(polygons + 1),
      polygonClassValue: createBuffer(polygons),
      sourceFeatureRows: createBuffer(polygons),
      sourcePolygonArea: createBuffer(polygons)
    };
    return {
      columns,
      views: {
        positions,
        ringOffsets: importGraphBuffer(
          graph,
          `${prefix}-rings`,
          columns.ringOffsets,
          'uint32',
          rings + 1
        ),
        polygonOffsets: importGraphBuffer(
          graph,
          `${prefix}-polygons`,
          columns.polygonOffsets,
          'uint32',
          polygons + 1
        ),
        polygonClassValue: importGraphBuffer(
          graph,
          `${prefix}-classes`,
          columns.polygonClassValue,
          'uint32',
          polygons
        ),
        sourceFeatureRows: importGraphBuffer(
          graph,
          `${prefix}-source`,
          columns.sourceFeatureRows,
          'uint32',
          polygons
        ),
        sourcePolygonArea: importGraphBuffer(
          graph,
          `${prefix}-areas`,
          columns.sourcePolygonArea,
          'float32',
          polygons
        )
      }
    };
  }
  function allocateStatus(prefix: string, statusNames: readonly string[]) {
    const buffer = createBuffer(statusNames.length);
    const handle = importGraphBuffer(graph, prefix, buffer, 'uint32').buffer;
    return {
      buffer,
      views: Object.fromEntries(
        statusNames.map((name, word) => [
          name,
          graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 4 * word})
        ])
      )
    };
  }

  const rawColumns = allocateColumns('raw', options.inputCapacities ?? ROOMY);
  const rawStatus = allocateStatus('raw-status', MASK_POLYGON_STATUS_FIELDS);
  const {sourcePolygonArea, ...sourceViews} = rawColumns.views;
  const input = {
    ...sourceViews,
    polygonArea: sourcePolygonArea,
    status: rawStatus.views as GPURasterMaskPolygonsStatus
  };
  graph.add(
    new GPURasterMaskPolygons({
      grid: scene.grid,
      connectivity: scene.connectivity,
      input: {
        id: 'classes',
        format: 'uint32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'mask', classBuffer, 'uint32', scene.values.length)
        }
      },
      parameters: polygonParameters.importToGraph(graph),
      output: input
    })
  );

  const resultColumns = allocateColumns('result', capacities);
  const resultStatus = allocateStatus('result-status', MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS);
  graph.add(
    new GPURasterMaskPolygonSimplification({
      input,
      parameters: simplificationParameters.importToGraph(graph),
      output: {
        ...resultColumns.views,
        status: resultStatus.views as GPURasterMaskPolygonSimplificationStatus
      },
      simplifyBoundary: options.simplifyBoundary,
      topologyPairCapacity: options.topologyPairCapacity,
      maximumIterations: options.maximumIterations ?? 8
    })
  );

  const compiled = graph.compile();
  const readWords = async (buffer: Buffer) => Uint32Array.from(await readUint32(buffer));
  async function readColumns(allocation: ReturnType<typeof allocateColumns>, status: Buffer) {
    const {columns} = allocation;
    const positionWords = await readWords(columns.positions);
    expect([...positionWords.slice(0, 2)]).toEqual([SENTINEL, SENTINEL]);
    return {
      positions: positionWords.subarray(2),
      ringOffsets: await readWords(columns.ringOffsets),
      polygonOffsets: await readWords(columns.polygonOffsets),
      polygonClassValue: await readWords(columns.polygonClassValue),
      sourceFeatureRows: await readWords(columns.sourceFeatureRows),
      sourcePolygonArea: await readWords(columns.sourcePolygonArea),
      status: await readWords(status)
    };
  }
  return {
    async run(tolerance: number) {
      simplificationParameters.write(getGPULineSimplificationParameterValues({tolerance}));
      submitGraph(device, compiled);
      return {
        raw: await readColumns(rawColumns, rawStatus.buffer),
        output: await readColumns(resultColumns, resultStatus.buffer)
      };
    },
    updateMask(values: readonly number[]) {
      classBuffer.write(Uint32Array.from(values));
    },
    destroy() {
      compiled.destroy();
      polygonParameters.destroy();
      simplificationParameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type Readback = Awaited<ReturnType<ReturnType<typeof createHarness>['run']>>['output'];

function expectColumns(
  output: Readback,
  expected: ReturnType<typeof computeMaskSimplificationOnCPU>
) {
  for (const name of [
    'positions',
    'ringOffsets',
    'polygonOffsets',
    'polygonClassValue',
    'sourceFeatureRows',
    'sourcePolygonArea'
  ] as const) {
    expect(output[name].subarray(0, expected[name].length), name).toEqual(expected[name]);
  }
}

function expectReadback(
  output: Readback,
  expected: ReturnType<typeof computeMaskSimplificationOnCPU>,
  diagnostics = [0, 0, 0, 1, 0]
) {
  expectColumns(output, expected);
  expect([...output.status]).toEqual([
    ...MASK_POLYGON_STATUS_FIELDS.map(name => expected[name]),
    ...diagnostics
  ]);
}

function ringsOf(output: Readback): Position[][][] {
  return reconstructMaskRings(
    output.positions,
    output.ringOffsets,
    output.polygonOffsets,
    output.status[0]
  );
}

it('simplifies a shared staircase to the same edge words in opposite order and replays zero bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, STAIRCASE_MASK);
  try {
    const expectedRaw = computeMaskSimplificationOnCPU(STAIRCASE_MASK, ROOMY);
    const expectedSimplified = computeMaskSimplificationOnCPU(
      STAIRCASE_MASK,
      ROOMY,
      STAIRCASE_REMOVED_POINTS
    );
    const {raw, output} = await harness.run(STAIRCASE_TOLERANCE);
    expectColumns(raw, expectedRaw);
    expectReadback(output, expectedSimplified, [0, 0, 1, 1, 0]);
    const rawRelation = getSharedEdgeWords(raw.positions, raw.ringOffsets, raw.polygonOffsets);
    expect(rawRelation.first).toHaveLength(3);
    const actualRelation = getSharedEdgeWords(
      output.positions,
      output.ringOffsets,
      output.polygonOffsets
    );
    const expectedRelation = getSharedEdgeWords(
      expectedSimplified.positions,
      expectedSimplified.ringOffsets,
      expectedSimplified.polygonOffsets
    );
    expect(actualRelation).toEqual(expectedRelation);
    expect(actualRelation.first).toHaveLength(1);
    expect(output.positions[expectedSimplified.positions.length]).toBe(SENTINEL);
    expect(output.ringOffsets[expectedSimplified.ringOffsets.length]).toBe(SENTINEL);
    expect(output.polygonOffsets[expectedSimplified.polygonOffsets.length]).toBe(SENTINEL);
    const replay = await harness.run(0);
    expectReadback(replay.output, expectedRaw);
    for (const name of [
      'positions',
      'ringOffsets',
      'polygonOffsets',
      'polygonClassValue',
      'sourceFeatureRows',
      'sourcePolygonArea'
    ] as const) {
      expect(replay.output[name]).toEqual(replay.raw[name]);
    }
    expect(replay.output.status.subarray(0, 8)).toEqual(replay.raw.status);
  } finally {
    harness.destroy();
  }
});

it('retains the donut shell and hole with the hole edges reversed by the adjacent feature', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, DONUT_MASK);
  try {
    const {raw, output} = await harness.run(DONUT_TOLERANCE);
    const expected = computeMaskSimplificationOnCPU(DONUT_MASK, ROOMY, DONUT_REMOVED_POINTS);
    expectReadback(output, expected, [0, 0, 1, 1, 0]);
    const rings = ringsOf(output);
    expect(rings.map(polygon => polygon.map(getRingSignedArea))).toEqual([[16, -3], [3]]);
    const rawRelation = getSharedEdgeWords(raw.positions, raw.ringOffsets, raw.polygonOffsets);
    expect(rawRelation.first).toHaveLength(6);
    const simplifiedRelation = getSharedEdgeWords(
      output.positions,
      output.ringOffsets,
      output.polygonOffsets
    );
    expect(simplifiedRelation.first).toHaveLength(4);
    expect(simplifiedRelation).toEqual(
      getSharedEdgeWords(expected.positions, expected.ringOffsets, expected.polygonOffsets)
    );
    for (const ring of rings.flat()) expect(ring.at(-1)).toEqual(ring[0]);
  } finally {
    harness.destroy();
  }
});

it('keeps a small feature at high tolerance and drops stale rows when the source feature disappears', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, SMALL_FEATURE_MASK, ROOMY, {simplifyBoundary: true});
  try {
    const expected = computeMaskSimplificationOnCPU(
      SMALL_FEATURE_MASK,
      ROOMY,
      SMALL_FEATURE_REMOVED_POINTS
    );
    const {output} = await harness.run(100);
    expectReadback(output, expected, [0, 0, 1, 1, 0]);
    const retained = ringsOf(output);
    expect(retained).toHaveLength(2);
    for (const [shell] of retained) {
      expect(shell.length).toBeGreaterThanOrEqual(4);
      expect(shell.at(-1)).toEqual(shell[0]);
      expect(getRingSignedArea(shell)).toBeGreaterThan(0);
    }
    const disappeared = {
      ...SMALL_FEATURE_MASK,
      values: SMALL_FEATURE_MASK.values.map(value => (value === 2 ? 0 : value))
    };
    harness.updateMask(disappeared.values);
    expectReadback(
      (await harness.run(0)).output,
      computeMaskSimplificationOnCPU(disappeared, ROOMY)
    );
    const simplifiedReplay = computeMaskSimplificationOnCPU(disappeared, ROOMY, [[0, 2]]);
    expectReadback((await harness.run(100)).output, simplifiedReplay, [0, 0, 1, 1, 0]);
    const empty = {...disappeared, values: disappeared.values.map(() => 0)};
    harness.updateMask(empty.values);
    expectReadback((await harness.run(100)).output, computeMaskSimplificationOnCPU(empty, ROOMY));
  } finally {
    harness.destroy();
  }
});

it('truncates only after simplification and leaves space for no partial polygon or hole', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {
      scene: STAIRCASE_MASK,
      capacities: {polygons: 2, rings: 2, vertices: 9},
      tolerance: STAIRCASE_TOLERANCE,
      removed: STAIRCASE_REMOVED_POINTS,
      approximation: 1
    },
    {
      scene: DONUT_MASK,
      capacities: {polygons: 2, rings: 1, vertices: 16},
      tolerance: DONUT_TOLERANCE,
      removed: DONUT_REMOVED_POINTS,
      approximation: 0
    },
    {
      scene: STAIRCASE_MASK,
      capacities: {...ROOMY, polygons: 0},
      tolerance: STAIRCASE_TOLERANCE,
      removed: STAIRCASE_REMOVED_POINTS,
      approximation: 0
    }
  ];
  for (const {scene, capacities, tolerance, removed, approximation} of cases) {
    const harness = createHarness(device, scene, capacities);
    try {
      const {output} = await harness.run(tolerance);
      const expected = computeMaskSimplificationOnCPU(scene, capacities, removed);
      expectReadback(output, expected, [0, 0, approximation, 1, 0]);
      expect(output.positions[expected.positions.length]).toBe(SENTINEL);
      expect(output.polygonClassValue[expected.count]).toBe(SENTINEL);
    } finally {
      harness.destroy();
    }
  }
});

it('inherits source loss and uses the original rings when the topology pair list overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputCapacities = {...ROOMY, polygons: 1};
  const inputLimited = createHarness(device, STAIRCASE_MASK, ROOMY, {inputCapacities});
  try {
    const partial = computeMaskSimplificationOnCPU(STAIRCASE_MASK, inputCapacities);
    const {raw, output} = await inputLimited.run(STAIRCASE_TOLERANCE);
    expect([...raw.status]).toEqual([1, 2, 1, 2, 7, 14, 1, 0]);
    expectReadback(
      output,
      {
        ...partial,
        requiredCount: partial.count,
        requiredRingCount: partial.ringCount,
        requiredVertexCount: partial.vertexCount,
        overflow: 0
      },
      [1, 0, 0, 1, 0]
    );
  } finally {
    inputLimited.destroy();
  }
  const pairLimited = createHarness(device, STAIRCASE_MASK, ROOMY, {topologyPairCapacity: 1});
  try {
    const {output} = await pairLimited.run(STAIRCASE_TOLERANCE);
    expectReadback(output, computeMaskSimplificationOnCPU(STAIRCASE_MASK, ROOMY), [0, 1, 0, 1, 0]);
  } finally {
    pairLimited.destroy();
  }
});

it('protects the no-data hole when two unshared detours would coincide as one chord', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, NODATA_HOLE_MASK, ROOMY, {simplifyBoundary: true});
  try {
    const {output} = await harness.run(1.1);
    expectReadback(output, computeMaskSimplificationOnCPU(NODATA_HOLE_MASK, ROOMY));
    const shells = ringsOf(output).flat();
    expect(shells.some(shell => hasUndirectedRingEdge(shell, [2, 1], [2, 2]))).toBe(false);
    for (const center of [
      [1.5, 1.5],
      [2.5, 1.5]
    ] as const) {
      expect(shells.some(shell => ringContainsCellCenter(shell, center))).toBe(false);
    }
  } finally {
    harness.destroy();
  }
});

it('keeps the area and winding of both eight-connected lobes at high tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, DIAGONAL_LOBE_MASK, ROOMY, {simplifyBoundary: true});
  try {
    const {output} = await harness.run(100);
    expectReadback(output, computeMaskSimplificationOnCPU(DIAGONAL_LOBE_MASK, ROOMY));
    const [[shell]] = ringsOf(output);
    expect(getContactLobeSignedAreas(shell, DIAGONAL_LOBE_CONTACT)).toEqual([1, 4]);
    expect(shell.at(-1)).toEqual(shell[0]);
  } finally {
    harness.destroy();
  }
});

it('passes through a normal-area cell whose coordinate range cannot support the line metric', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, THIN_CELL_MASK, ROOMY, {simplifyBoundary: true});
  try {
    const {output} = await harness.run(THIN_CELL_WIDTH / 4);
    expectReadback(output, computeMaskSimplificationOnCPU(THIN_CELL_MASK, ROOMY));
    expect(ringsOf(output)[0][0]).toHaveLength(5);
  } finally {
    harness.destroy();
  }
});

it('reports a one-round budget exit with usable geometry and resets both flags on empty replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const capacities = {polygons: 4, rings: 4, vertices: 192};
  const harness = createHarness(device, LONG_SHARED_ARC_MASK, capacities, {
    inputCapacities: capacities,
    maximumIterations: 1
  });
  try {
    // The first split is more than 0.9 units from the full chord. Undecided rows inherit
    // its importance, so a tolerance of 0.125 retains the whole shared boundary in this round.
    const {output} = await harness.run(0.125);
    expectReadback(
      output,
      computeMaskSimplificationOnCPU(LONG_SHARED_ARC_MASK, capacities),
      [0, 0, 0, 0, 1]
    );
    expect(
      getSharedEdgeWords(output.positions, output.ringOffsets, output.polygonOffsets).first
    ).toHaveLength(79);
    const empty = {...LONG_SHARED_ARC_MASK, values: LONG_SHARED_ARC_MASK.values.map(() => 0)};
    harness.updateMask(empty.values);
    expectReadback(
      (await harness.run(0.125)).output,
      computeMaskSimplificationOnCPU(empty, capacities)
    );
  } finally {
    harness.destroy();
  }
});
