// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterMaskPolygons,
  getGPURasterMaskPolygonsParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  type GPURasterMaskPolygonsStatus
} from '../../../src/raster-analysis/mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  createMaskPolygonScene,
  getRingSignedArea,
  NESTED_MASK_SCENE,
  polygonizeMaskOnCPU,
  type MaskPolygonScene,
  TOUCHING_HOLE_SCENES
} from './mask-polygons-oracle';

type Capacities = {polygons: number; rings: number; vertices: number};

function createHarness(device: Device, scene: MaskPolygonScene, capacities: Capacities) {
  const {grid, values, noDataValue, connectivity} = scene;
  const {polygons, rings, vertices} = capacities;
  const graph = new GPUCommandGraph(device);
  const classInput = createInputBuffer(device, Uint32Array.from(values));
  const validity = createInputBuffer(
    device,
    Uint32Array.from(scene.validity ?? values.map(() => 1))
  );
  const parameters = new GPUParameterBuffer(device, {
    id: 'mask-parameters',
    format: 'float32',
    length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
    values: getGPURasterMaskPolygonsParameterValues(
      {localOrigin: scene.localOrigin, noDataValue},
      grid
    )
  });
  const buffers = {
    positions: createOutputBuffer(device, Math.max(2, 2 * vertices)),
    ringOffsets: createOutputBuffer(device, rings + 1),
    polygonOffsets: createOutputBuffer(device, polygons + 1),
    polygonClassValue: createOutputBuffer(device, polygons),
    polygonArea: createOutputBuffer(device, polygons),
    sourceFeatureRows: createOutputBuffer(device, polygons)
  };
  const statusBuffer = createOutputBuffer(device, MASK_POLYGON_STATUS_FIELDS.length);
  const statusHandle = importGraphBuffer(graph, 'status', statusBuffer, 'uint32').buffer;
  const status = Object.fromEntries(
    MASK_POLYGON_STATUS_FIELDS.map((name, word) => [
      name,
      graph.createDataView(statusHandle, {format: 'uint32', length: 1, byteOffset: 4 * word})
    ])
  ) as GPURasterMaskPolygonsStatus;
  statusBuffer.write(new Uint32Array(MASK_POLYGON_STATUS_FIELDS.length).fill(0x42424242));
  for (const buffer of Object.values(buffers)) {
    buffer.write(new Uint32Array(buffer.byteLength / 4).fill(0x42424242));
  }
  graph.add(
    new GPURasterMaskPolygons({
      grid,
      connectivity,
      input: {
        id: 'class-mask',
        format: 'uint32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'classes', classInput, 'uint32', values.length)
        },
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', values.length)
      },
      parameters: parameters.importToGraph(graph),
      output: {
        positions: importGraphBuffer(graph, 'positions', buffers.positions, 'float32x2', vertices),
        ringOffsets: importGraphBuffer(
          graph,
          'ring-offsets',
          buffers.ringOffsets,
          'uint32',
          rings + 1
        ),
        polygonOffsets: importGraphBuffer(
          graph,
          'polygon-offsets',
          buffers.polygonOffsets,
          'uint32',
          polygons + 1
        ),
        polygonClassValue: importGraphBuffer(
          graph,
          'class-values',
          buffers.polygonClassValue,
          'uint32',
          polygons
        ),
        polygonArea: importGraphBuffer(graph, 'areas', buffers.polygonArea, 'float32', polygons),
        sourceFeatureRows: importGraphBuffer(
          graph,
          'source-rows',
          buffers.sourceFeatureRows,
          'uint32',
          polygons
        ),
        status
      }
    })
  );
  const compiled = graph.compile();
  return {
    async run() {
      submitGraph(device, compiled);
      return {
        positions: await readFloat32(buffers.positions),
        ringOffsets: await readUint32(buffers.ringOffsets),
        polygonOffsets: await readUint32(buffers.polygonOffsets),
        polygonClassValue: await readUint32(buffers.polygonClassValue),
        polygonArea: await readFloat32(buffers.polygonArea),
        sourceFeatureRows: await readUint32(buffers.sourceFeatureRows),
        status: await readUint32(statusBuffer)
      };
    },
    setValidity(values: readonly number[]) {
      validity.write(Uint32Array.from(values));
    },
    setNoDataValue(noDataValue: number | undefined) {
      parameters.write(
        getGPURasterMaskPolygonsParameterValues({localOrigin: scene.localOrigin, noDataValue}, grid)
      );
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      classInput.destroy();
      validity.destroy();
      for (const buffer of Object.values(buffers)) buffer.destroy();
      statusBuffer.destroy();
    }
  };
}

type Readback = Awaited<ReturnType<ReturnType<typeof createHarness>['run']>>;

function expectPolygons(readback: Readback, scene: MaskPolygonScene, capacity: Capacities) {
  const reference = polygonizeMaskOnCPU(scene);
  const retained: typeof reference = [];
  const ringOffsets = [0];
  const polygonOffsets = [0];
  const positions: number[] = [];
  let requiredRings = 0;
  let requiredVertices = 0;
  let prefixFits = true;
  for (const polygon of reference) {
    const polygonVertices = polygon.rings.reduce((sum, ring) => sum + ring.positions.length, 0);
    requiredVertices += polygonVertices;
    requiredRings += polygon.rings.length;
    prefixFits &&=
      retained.length < capacity.polygons &&
      requiredRings <= capacity.rings &&
      requiredVertices <= capacity.vertices;
    if (prefixFits) {
      retained.push(polygon);
      for (const {positions: ring} of polygon.rings) {
        positions.push(...ring.flat());
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
  }
  const ringCount = ringOffsets.length - 1;
  const vertexCount = positions.length / 2;
  const complete = Number(retained.length === reference.length);
  expect(readback.status).toEqual([
    retained.length,
    reference.length,
    ringCount,
    requiredRings,
    vertexCount,
    requiredVertices,
    1 - complete,
    complete
  ]);
  expect(readback.ringOffsets.slice(0, ringOffsets.length)).toEqual(ringOffsets);
  expect(readback.polygonOffsets.slice(0, polygonOffsets.length)).toEqual(polygonOffsets);
  expect(readback.polygonClassValue.slice(0, retained.length)).toEqual(
    retained.map(polygon => polygon.classValue)
  );
  expect(readback.sourceFeatureRows.slice(0, retained.length)).toEqual(
    retained.map(polygon => polygon.sourceRow)
  );
  // Compare against the float64 affine and shoelace oracle. These fixtures span at most
  // 270 lattice columns. Two ppm with an absolute floor of 2e-6 allows float32 roundoff.
  const expectNear = (actual: number, expected: number) =>
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(2e-6 * Math.max(1, Math.abs(expected)));
  const positionWords = new Uint32Array(Float32Array.from(readback.positions).buffer);
  const pointBits = (index: number) => [positionWords[2 * index], positionWords[2 * index + 1]];
  const sharedPoints = new Map<string, number[]>();
  for (const [polygon, expected] of retained.entries()) {
    expectNear(readback.polygonArea[polygon], expected.area);
    let net = 0;
    for (let ring = polygonOffsets[polygon]; ring < polygonOffsets[polygon + 1]; ring++) {
      const coordinates: [number, number][] = [];
      const expectedRing = expected.rings[ring - polygonOffsets[polygon]].positions;
      const start = ringOffsets[ring];
      const end = ringOffsets[ring + 1];
      for (let index = start; index < end; index++) {
        const position: [number, number] = [
          readback.positions[2 * index],
          readback.positions[2 * index + 1]
        ];
        const [x, y] = expectedRing[index - start];
        expectNear(position[0], x);
        expectNear(position[1], y);
        coordinates.push(position);
        const key = `${x},${y}`;
        const bits = pointBits(index);
        const previous = sharedPoints.get(key);
        if (previous) expect(bits).toEqual(previous);
        else sharedPoints.set(key, bits);
      }
      expect(pointBits(start)).toEqual(pointBits(end - 1));
      const signedArea = getRingSignedArea(coordinates);
      expect(Math.sign(signedArea)).toBe(ring === polygonOffsets[polygon] ? 1 : -1);
      expectNear(signedArea, getRingSignedArea(expectedRing));
      net += signedArea;
    }
    expectNear(net, expected.area);
  }
}

const diagonal = createMaskPolygonScene([
  [7, 0],
  [0, 7]
]);
const pointGrid = createMaskPolygonScene(
  [
    [5, 5],
    [0, 5]
  ],
  [0, 2, 10, 3, 0, -20]
);
const longRow = new Array<number>(270).fill(4);
const longMiddle = longRow.slice();
longMiddle[1] = 6;
longMiddle[260] = 8;

const scenes: readonly (readonly [string, MaskPolygonScene])[] = [
  [
    'donut with raw nodata',
    {
      ...createMaskPolygonScene([
        [5, 5, 5],
        [5, 42, 5],
        [5, 5, 5]
      ]),
      noDataValue: 42
    }
  ],
  ['nested islands and a chained hole parent', NESTED_MASK_SCENE],
  [
    'fractional shear in a nonzero local frame',
    {
      ...createMaskPolygonScene(
        [
          [1, 2],
          [1, 3]
        ],
        [0.1, 0.025, 1e9 + 0.125, 0.03, 0.2, -2e9 - 0.25]
      ),
      localOrigin: [1e9, -2e9]
    }
  ],
  ['edge adjacency', diagonal],
  ['corner adjacency', {...diagonal, connectivity: 8}],
  [
    '90-degree rotation',
    createMaskPolygonScene(
      [
        [5, 5],
        [2, 5]
      ],
      [0, -2, 10, 3, 0, -20]
    )
  ],
  [
    'reflected point pixels',
    {...pointGrid, grid: {...pointGrid.grid, pixelInterpretation: 'point'}}
  ],
  [
    'border and three-class junction',
    createMaskPolygonScene([
      [1, 2],
      [1, 3],
      [1, 3]
    ])
  ],
  [
    'masked and reserved values',
    {
      ...createMaskPolygonScene([
        [1, 0xffffffff, 1],
        [0, 1, 1]
      ]),
      validity: [1, 1, 0, 8, 1, 1]
    }
  ],
  ['hole parent across scan blocks', createMaskPolygonScene([longRow, longMiddle, longRow])]
];

it.each(
  scenes
)('matches closed CPU rings, winding, row provenance and exact areas for %s', async (_name, scene) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cells = scene.values.length;
  const capacity = {polygons: cells, rings: cells, vertices: 5 * cells};
  const harness = createHarness(device, scene, capacity);
  try {
    expectPolygons(await harness.run(), scene, capacity);
  } finally {
    harness.destroy();
  }
});

it.each([
  {polygons: 1, rings: 10, vertices: 100},
  {polygons: 5, rings: 4, vertices: 100},
  {polygons: 5, rings: 10, vertices: 16},
  {polygons: 0, rings: 0, vertices: 0}
])('retains whole polygons and exact required counts with capacity %j', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, NESTED_MASK_SCENE, capacity);
  try {
    const readback = await harness.run();
    expectPolygons(readback, NESTED_MASK_SCENE, capacity);
    const [count, , ringCount] = readback.status;
    expect(readback.polygonOffsets.slice(count + 1)).toEqual(
      new Array(capacity.polygons - count).fill(0x42424242)
    );
    expect(readback.ringOffsets.slice(ringCount + 1)).toEqual(
      new Array(capacity.rings - ringCount).fill(0x42424242)
    );
  } finally {
    harness.destroy();
  }
});

it('replays all eight packed status words and publishes empty offsets on an empty frame, then reconstructs the next submission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const capacity = {polygons: 5, rings: 4, vertices: 100};
  const scene = NESTED_MASK_SCENE;
  const harness = createHarness(device, scene, capacity);
  try {
    expectPolygons(await harness.run(), scene, capacity);
    const validity = scene.values.map(() => 0);
    harness.setValidity(validity);
    expectPolygons(await harness.run(), {...scene, validity}, capacity);
    harness.setValidity(scene.values.map(() => 1));
    expectPolygons(await harness.run(), scene, capacity);
  } finally {
    harness.destroy();
  }
});

it('changes the exact raw nodata class between submissions of one compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    ...createMaskPolygonScene([[17, 18, 2 ** 24, 2 ** 24 + 1, 0x7fc00001]]),
    noDataValue: 17
  };
  const capacity = {polygons: 5, rings: 5, vertices: 25};
  const harness = createHarness(device, scene, capacity);
  try {
    expectPolygons(await harness.run(), scene, capacity);
    for (const noDataValue of [18, 2 ** 24 + 1, 0x7fc00001, undefined, 17]) {
      harness.setNoDataValue(noDataValue);
      expectPolygons(await harness.run(), {...scene, noDataValue}, capacity);
    }
  } finally {
    harness.destroy();
  }
});

it.each(
  TOUCHING_HOLE_SCENES
)('publishes two separate touching holes and detects four-slot overflow', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const rings of [5, 4]) {
    const capacity = {polygons: 3, rings, vertices: 25};
    const harness = createHarness(device, scene, capacity);
    try {
      const result = await harness.run();
      expect(result.status).toEqual(
        rings === 5 ? [3, 3, 5, 5, 25, 25, 0, 1] : [2, 3, 4, 5, 20, 25, 1, 0]
      );
      expect(result.polygonOffsets.slice(0, rings === 5 ? 4 : 3)).toEqual(
        rings === 5 ? [0, 3, 4, 5] : [0, 3, 4]
      );
      expectPolygons(result, scene, capacity);
    } finally {
      harness.destroy();
    }
  }
});
