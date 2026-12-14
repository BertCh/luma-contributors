// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPU_BACKGROUND_LABEL} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUObjectBoxes3DParameterValues,
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_FLAGS as FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as RECORD,
  GPU_OBJECT_BOX_STATUS as STATUS
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  FULL_PERCENTILE_RANGE,
  getBoxCorners,
  makeInteriorScene,
  makeOverflowScene,
  makeScene,
  makeSeededAxisBoxes,
  TILTED_UP,
  TRIM_SETTINGS
} from './object-boxes-3d-fixtures';
import {fitReferenceBox, type Point, type ReferenceBox} from './object-boxes-3d-reference';

const BYTE_OFFSET = 4;
const SENTINEL = 0x12345678;

function createPorts(
  fixture: ReturnType<typeof makeSpatialFixture>,
  scene: ReturnType<typeof makeScene>
) {
  const labels = fixture.view('uint32', scene.labels, BYTE_OFFSET);
  const pointMap = fixture.view('float32x3', scene.pointMap, BYTE_OFFSET);
  const validity = fixture.view('uint32', scene.validity, BYTE_OFFSET);
  const recordWords = scene.objectCount * RECORD.strideWords;
  const destination = fixture.view(
    'uint32',
    new Uint32Array(recordWords + 3).fill(SENTINEL),
    BYTE_OFFSET
  );
  const boxes = fixture.graph.createDataView(destination.view.buffer, {
    format: 'uint32',
    length: recordWords,
    byteOffset: BYTE_OFFSET
  });
  return {
    props: {
      grid: scene.grid,
      objectCount: scene.objectCount,
      labels: labels.view,
      pointMap: pointMap.view,
      validity: validity.view,
      output: {boxes}
    },
    validity,
    pointMap,
    read: async () => new Uint32Array(await readIntegers(destination.buffer, BYTE_OFFSET))
  };
}

function expectRecord(
  words: Uint32Array,
  object: number,
  reference: ReferenceBox,
  classId = GPU_BACKGROUND_LABEL,
  additionalFlags = 0,
  objectId = object
) {
  const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
  const base = object * RECORD.strideWords;
  const expectFloat = (offset: number, expected: number) => {
    expect(Number.isFinite(floats[base + offset])).toBe(true);
    expect(Math.abs(floats[base + offset] - expected)).toBeLessThan(3e-5);
  };
  expect(words[base + RECORD.objectId]).toBe(objectId);
  expect(words[base + RECORD.classId]).toBe(classId);
  expect(words[base + RECORD.supportPixelCount]).toBe(reference.supportPixelCount);
  expect(words[base + RECORD.status]).toBe(STATUS[reference.status]);
  expect(words[base + RECORD.flags]).toBe(
    (reference.touchesBorder ? FLAGS.touchesImageBorder : 0) |
      (reference.invalidFractionExceeded ? FLAGS.invalidFractionExceeded : 0) |
      (reference.occupied ? FLAGS.occupied : 0) |
      additionalFlags
  );
  expectFloat(RECORD.confidence, reference.confidence);
  reference.up.forEach((component, axis) => expectFloat(RECORD.up + axis, component));
  if (reference.center && reference.size && reference.yaw !== undefined) {
    reference.center.forEach((component, axis) => expectFloat(RECORD.center + axis, component));
    reference.size.forEach((component, axis) => expectFloat(RECORD.size + axis, component));
    expectFloat(RECORD.yaw, reference.yaw);
  } else {
    for (let word = RECORD.center; word <= RECORD.yaw; word++) {
      expect(Number.isNaN(floats[base + word])).toBe(true);
    }
  }
}

it('fits visible support, merges hull tiles, rewrites records and honors replayed percentiles and validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeScene();
  const ports = createPorts(fixture, scene);
  const classes = Uint32Array.from({length: scene.objectCount}, (_, index) => index + 17);
  const classIds = fixture.view('uint32', classes, BYTE_OFFSET);
  const settings = fixture.view(
    'float32',
    getGPUObjectBoxes3DParameterValues(TRIM_SETTINGS),
    BYTE_OFFSET
  );
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...ports.props,
      classIds: classIds.view,
      parameters: settings.view
    })
  );
  const expectScene = (words: Uint32Array, options = TRIM_SETTINGS) => {
    for (let object = 0; object < scene.objectCount; object++) {
      expectRecord(
        words,
        object,
        fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, object, options),
        classes[object]
      );
    }
    expect(Array.from(words.slice(scene.objectCount * RECORD.strideWords))).toEqual([
      SENTINEL,
      SENTINEL,
      SENTINEL
    ]);
  };
  try {
    await fixture.run();
    const first = await ports.read();
    expectScene(first);
    // Slot 1 starts at literal word 16 in v1. Its application class and slot ID differ.
    expect(Array.from(first.slice(16 + 10, 16 + 12))).toEqual([8, 1]);
    // Its eight labeled pixels are all on the top image border.
    expect(Array.from(first.slice(16 + 13, 16 + 16))).toEqual([18, 1, 0x1001]);
    await fixture.run();
    expect(await ports.read()).toEqual(first);

    settings.buffer.write(getGPUObjectBoxes3DParameterValues(FULL_PERCENTILE_RANGE), BYTE_OFFSET);
    await fixture.run();
    const untrimmed = await ports.read();
    expect(new Float32Array(untrimmed.buffer)[RECORD.size + 1]).toBeGreaterThan(100);
    settings.buffer.write(getGPUObjectBoxes3DParameterValues(TRIM_SETTINGS), BYTE_OFFSET);
    await fixture.run();
    const retrimmed = await ports.read();
    expect(new Float32Array(retrimmed.buffer)[RECORD.size + 1]).toBeCloseTo(2, 5);
    expect(retrimmed).toEqual(first);

    settings.buffer.write(
      getGPUObjectBoxes3DParameterValues({
        ...TRIM_SETTINGS,
        invalidFractionThreshold: 0.5
      }),
      BYTE_OFFSET
    );
    await fixture.run();
    const updated = await ports.read();
    expect(updated[5 * RECORD.strideWords + RECORD.status]).toBe(STATUS.ok);
    expect(updated[5 * RECORD.strideWords + RECORD.flags]).toBe(FLAGS.occupied);

    const invalidSettings = getGPUObjectBoxes3DParameterValues(TRIM_SETTINGS);
    invalidSettings[3] = Number.NaN;
    settings.buffer.write(invalidSettings, BYTE_OFFSET);
    await fixture.run();
    const invalid = await ports.read();
    expect(invalid[RECORD.status]).toBe(STATUS.degenerate);
    expect(invalid[RECORD.flags]).toBe(FLAGS.invalidParameters | FLAGS.occupied);

    settings.buffer.write(getGPUObjectBoxes3DParameterValues(TRIM_SETTINGS), BYTE_OFFSET);
    scene.validity.fill(0);
    ports.validity.buffer.write(scene.validity, BYTE_OFFSET);
    await fixture.run();
    expectScene(await ports.read());
  } finally {
    fixture.destroy();
  }
});

it('uses the signed dominant plane in a tilted camera and withholds geometry after plane invalidation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeScene(TILTED_UP);
  const ports = createPorts(fixture, scene);
  const coefficientWords = fixture.view(
    'float32',
    new Float32Array([0, 0.8, 0.6, 15]),
    BYTE_OFFSET
  );
  const coefficients = fixture.graph.createDataView(coefficientWords.view.buffer, {
    format: 'float32x4',
    length: 1,
    byteOffset: BYTE_OFFSET
  });
  const planeValidity = fixture.view('uint32', new Uint32Array([1]), BYTE_OFFSET);
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...ports.props,
      ...TRIM_SETTINGS,
      plane: {coefficients, validity: planeValidity.view}
    })
  );
  try {
    await fixture.run();
    const first = await ports.read();
    expectRecord(
      first,
      0,
      fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, 0, {
        ...TRIM_SETTINGS,
        up: TILTED_UP
      })
    );
    planeValidity.buffer.write(new Uint32Array([0]), BYTE_OFFSET);
    await fixture.run();
    const invalidPlane = await ports.read();
    const floats = new Float32Array(invalidPlane.buffer);
    expect(invalidPlane[RECORD.status]).toBe(STATUS.degenerate);
    expect(invalidPlane[RECORD.flags]).toBe(FLAGS.upUnavailable | FLAGS.occupied);
    expect(invalidPlane[RECORD.supportPixelCount]).toBe(165);
    expect(Number.isNaN(floats[RECORD.up + 1])).toBe(true);
    expect(Number.isNaN(floats[RECORD.center])).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('maps sparse caller IDs including zero and refuses an invalid dictionary on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeScene();
  const ids = new Uint32Array([0, 7, 42, 64, 100, GPU_BACKGROUND_LABEL - 1]);
  const objectIds = fixture.view('uint32', ids, BYTE_OFFSET);
  const idLabels = scene.labels.map(slot =>
    slot < scene.objectCount ? ids[slot] : GPU_BACKGROUND_LABEL
  );
  // A geometry-valid unlisted ID must never enter slot 2, even at the image border.
  idLabels[10] = 2;
  scene.validity[10] = 1;
  const ports = createPorts(fixture, {...scene, labels: idLabels});
  const slotPorts = createPorts(fixture, scene);
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...ports.props,
      ...TRIM_SETTINGS,
      objectIds: objectIds.view,
      labelEncoding: 'object-id'
    })
  );
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...slotPorts.props,
      ...TRIM_SETTINGS,
      objectIds: objectIds.view,
      id: 'fit-ids-from-label-slots'
    })
  );
  try {
    await fixture.run();
    const records = await ports.read();
    expect(await slotPorts.read()).toEqual(records);
    for (let slot = 0; slot < scene.objectCount; slot++) {
      expectRecord(
        records,
        slot,
        fitReferenceBox(
          scene.grid,
          scene.labels,
          scene.pointMap,
          scene.validity,
          slot,
          TRIM_SETTINGS
        ),
        GPU_BACKGROUND_LABEL,
        0,
        ids[slot]
      );
    }
    for (const invalidId of [ids[0], 43, GPU_BACKGROUND_LABEL]) {
      const invalidTable = ids.slice();
      invalidTable[1] = invalidId;
      objectIds.buffer.write(invalidTable, BYTE_OFFSET);
      await fixture.run();
      const missing = await ports.read();
      const missingFromSlots = await slotPorts.read();
      for (let slot = 0; slot < scene.objectCount; slot++) {
        const base = slot * RECORD.strideWords;
        expect(missing[base + RECORD.status]).toBe(STATUS.degenerate);
        expect(missing[base + RECORD.flags]).toBe(FLAGS.invalidObjectIds);
        expect(missing[base + RECORD.objectId]).toBe(GPU_BACKGROUND_LABEL);
        expect(missingFromSlots[base + RECORD.status]).toBe(STATUS.degenerate);
        expect(missingFromSlots[base + RECORD.objectId]).toBe(GPU_BACKGROUND_LABEL);
      }
    }
    objectIds.buffer.write(ids, BYTE_OFFSET);
    await fixture.run();
    expect(await ports.read()).toEqual(records);
  } finally {
    fixture.destroy();
  }
});

it('averages hemisphere-aligned scene normals and rejects a frame with no usable normal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  // One normal contributes (0,-1023,0). The background normal is flipped, then
  // contributes (0,-614,-818) after scaling each component by 1023 and rounding.
  const meanLength = Math.hypot(1637, 818);
  const expectedUp: Point = [0, -1637 / meanLength, -818 / meanLength];
  const scene = makeScene(expectedUp);
  scene.validity[0] = 1;
  const ports = createPorts(fixture, scene);
  const normalValues = new Float32Array(scene.pointMap.length);
  const labeledPixels = Array.from(scene.labels.keys()).filter(pixel => scene.labels[pixel] === 0);
  normalValues.set([0, -1, 0], labeledPixels[0] * 3);
  normalValues.set([0, 0.6, 0.8], 0);
  const normals = fixture.view('float32x3', normalValues, BYTE_OFFSET);
  fixture.graph.add(
    new GPUObjectBoxes3D({...ports.props, ...TRIM_SETTINGS, normals: normals.view})
  );
  try {
    await fixture.run();
    const box = fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, 0, {
      ...TRIM_SETTINGS,
      up: expectedUp
    });
    expect(box.status).toBe('ok');
    expectRecord(
      await ports.read(),
      0,
      {...box, status: 'partial'},
      GPU_BACKGROUND_LABEL,
      FLAGS.approximation
    );

    normalValues.fill(0);
    normals.buffer.write(normalValues, BYTE_OFFSET);
    await fixture.run();
    const missing = await ports.read();
    expect(missing[RECORD.status]).toBe(STATUS.degenerate);
    expect(missing[RECORD.flags]).toBe(FLAGS.upUnavailable | FLAGS.occupied);
  } finally {
    fixture.destroy();
  }
});

it('chooses a retained origin even if a trimmed outlier was the first valid pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const width = 2 ** -15;
  const corners = getBoxCorners([width / 2, 0, 0.5], [width, 2, 1], 0, [0, -1, 0]);
  const inliers = [...corners, ...corners];
  const outlier: Point = [-1024, 0, 0];
  const scenes = [
    makeInteriorScene([outlier, ...inliers]),
    makeInteriorScene([...inliers, outlier])
  ];
  const ports = scenes.map((scene, order) => {
    const input = createPorts(fixture, scene);
    fixture.graph.add(
      new GPUObjectBoxes3D({
        ...input.props,
        ...TRIM_SETTINGS,
        id: `outlier-order-${order}`
      })
    );
    return input;
  });
  try {
    await fixture.run();
    const records = await Promise.all(ports.map(input => input.read()));
    for (const [order, words] of records.entries()) {
      const scene = scenes[order];
      expectRecord(
        words,
        0,
        fitReferenceBox(scene.grid, scene.labels, scene.pointMap, scene.validity, 0, TRIM_SETTINGS)
      );
      expect(words[RECORD.status]).toBe(STATUS.ok);
      expect(new Float32Array(words.buffer)[RECORD.size + 2]).toBeCloseTo(width, 12);
    }
    expect(records[0]).toEqual(records[1]);
  } finally {
    fixture.destroy();
  }
});

it('retains a near-collinear hull corner and measures its nonzero perpendicular extent', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const points: Point[] = [
    [0, 0, 0],
    [4096 / 1024, 0, 4095 / 1024],
    [8193 / 1024, 0, 8191 / 1024],
    [0, -1, 0],
    [4096 / 1024, -1, 4095 / 1024],
    [8193 / 1024, -1, 8191 / 1024]
  ];
  const scene = makeInteriorScene(points);
  const ports = createPorts(fixture, scene);
  const contributor = new GPUObjectBoxes3D({
    ...ports.props,
    ...FULL_PERCENTILE_RANGE,
    minimumExtent: 1e-8
  });
  const tinyEdge = 2 ** -122;
  const unsupported = createPorts(
    fixture,
    makeInteriorScene([
      [0, 0, 0],
      [tinyEdge, 0, 0],
      [0, 0, 1],
      [0, -1, 0],
      [tinyEdge, -1, 0],
      [0, -1, 1]
    ])
  );
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...unsupported.props,
      ...FULL_PERCENTILE_RANGE,
      minimumExtent: 1e-8,
      id: 'unsupported-edge'
    })
  );
  try {
    const nodes = contributor.getCommandNodes(fixture.graph);
    for (const node of nodes) fixture.graph.add(node);
    // Inspect the two internal chain counts without adding a port to the box record.
    const tileWriter = nodes.find(node => node.id === `${contributor.id}-tile-hulls`);
    const hullUse = tileWriter?.resources?.find(use => use.usage === 'storage-read-write');
    if (!hullUse || !('buffer' in hullUse) || !(hullUse.buffer instanceof GraphDataView)) {
      throw new Error('Expected the tile hull kernel to expose its declared write view');
    }
    const chainCounts = fixture.view('uint32', new Uint32Array(2));
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'inspect-triangle-hull',
        operation: contributor.id,
        invocationCount: 2,
        bindings: [
          getWGSLKernelBinding('hullTiles', hullUse.buffer),
          getWGSLKernelBinding('chainCounts', chainCounts.view, 'read_write')
        ],
        body: 'chainCounts[chainCountsOffset + index] = hullTiles[hullTilesOffset + index];'
      })
    );
    await fixture.run();
    expect(await readIntegers(chainCounts.buffer)).toEqual([3, 2]);
    const words = await ports.read();
    expect(words[RECORD.status]).toBe(STATUS.ok);
    expect(words[RECORD.flags]).toBe(FLAGS.occupied);
    const decoded = new Float32Array(words.buffer);
    const yaw = decoded[RECORD.yaw];
    const sine = Math.sin(yaw);
    const cosine = Math.cos(yaw);
    const edge = [8193 / 1024, 8191 / 1024];
    expect(decoded[RECORD.size + 2]).toBeGreaterThanOrEqual(
      Math.abs(cosine * edge[1] - sine * edge[0])
    );
    let maximumCrossRadius = 0;
    let maximumDelta = 0;
    for (const point of points) {
      const [horizontal, vertical, depth] = point.map(
        (value, axis) => value - decoded[RECORD.center + axis]
      );
      const projections = [
        cosine * horizontal + sine * depth,
        -vertical,
        cosine * depth - sine * horizontal
      ];
      maximumCrossRadius = Math.max(maximumCrossRadius, Math.abs(projections[2]));
      maximumDelta = Math.max(
        maximumDelta,
        Math.abs(horizontal) + Math.abs(vertical) + Math.abs(depth)
      );
      projections.forEach((projection, axis) => {
        // Two subtractions, two products, a sum and trig in binary64 on coordinates bounded by 9.
        expect(Math.abs(projection)).toBeLessThanOrEqual(
          decoded[RECORD.size + axis] / 2 + 64 * Number.EPSILON
        );
      });
    }
    // The encoded dot and the outward allowance each cost at most 16 unit
    // roundoffs of the absolute delta. The full extent doubles the radius.
    expect(decoded[RECORD.size + 2]).toBeLessThanOrEqual(
      2 * maximumCrossRadius + 64 * 2 ** -24 * maximumDelta
    );
    const failed = await unsupported.read();
    expect(failed[RECORD.status]).toBe(STATUS.degenerate);
    expect(failed[RECORD.flags]).toBe(FLAGS.uncertifiedGeometry | FLAGS.occupied);
  } finally {
    fixture.destroy();
  }
});

it('compares percentile ranks and partial evidence against the exact packed fractions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const fraction = Math.fround(0.7);
  const rankPoints: Point[] = [
    [-1, 0, 0],
    [-1, 0, 0],
    [-1, 0, 0],
    [-1, 0, 0],
    [-1, 0, 0],
    [-1, 0, 0],
    [0, 0, 0],
    [1, 0, 1],
    [2, 0, 1],
    [2, -1, 0],
    [2, 0, 0]
  ];
  const rankScenes = [
    {points: rankPoints, lowerPercentile: fraction, upperPercentile: 1},
    {
      points: rankPoints.map(
        ([horizontal, vertical, depth]): Point => [-horizontal, -vertical, -depth]
      ),
      lowerPercentile: 0,
      upperPercentile: Math.fround(0.3)
    }
  ].map(({points, ...options}, index) => {
    const scene = makeInteriorScene(points);
    const ports = createPorts(fixture, scene);
    fixture.graph.add(
      new GPUObjectBoxes3D({...ports.props, ...options, id: `exact-rank-${index}`})
    );
    return {scene, ports, options};
  });
  const triangle: Point[] = [
    [0, 0, 0],
    [3, -1, 0],
    [0, 0, 1]
  ];
  const scene = makeInteriorScene([...triangle, ...triangle, ...triangle, triangle[0]], 3);
  const ports = createPorts(fixture, scene);
  const options = {
    ...FULL_PERCENTILE_RANGE,
    minimumPointCount: 3,
    invalidFractionThreshold: fraction
  };
  const settings = fixture.view(
    'float32',
    getGPUObjectBoxes3DParameterValues(options),
    BYTE_OFFSET
  );
  fixture.graph.add(new GPUObjectBoxes3D({...ports.props, parameters: settings.view}));
  try {
    await fixture.run();
    for (const rankScene of rankScenes) {
      const {scene: input, options: rankOptions} = rankScene;
      const words = await rankScene.ports.read();
      expectRecord(
        words,
        0,
        fitReferenceBox(input.grid, input.labels, input.pointMap, input.validity, 0, rankOptions)
      );
      expect(words[RECORD.status]).toBe(STATUS.ok);
      expect(new Float32Array(words.buffer)[RECORD.size]).toBeCloseTo(2, 5);
    }
    const partial = await ports.read();
    const reference = fitReferenceBox(
      scene.grid,
      scene.labels,
      scene.pointMap,
      scene.validity,
      0,
      options
    );
    expect(reference.status).toBe('partial');
    expect(reference.invalidFractionExceeded).toBe(true);
    expect(partial[RECORD.status]).toBe(STATUS.partial);
    expect(partial[RECORD.flags]).toBe(FLAGS.invalidFractionExceeded | FLAGS.occupied);
    expect(new Float32Array(partial.buffer)[RECORD.confidence]).toBeCloseTo(
      reference.confidence,
      6
    );

    const labeledPixels = Array.from(scene.labels.keys()).filter(
      pixel => scene.labels[pixel] === 0
    );
    scene.validity[labeledPixels[3]] = 1;
    scene.validity[labeledPixels[4]] = 1;
    ports.validity.buffer.write(scene.validity, BYTE_OFFSET);
    const broken = getGPUObjectBoxes3DParameterValues({...options, invalidFractionThreshold: 0.75});
    broken[3] = Number.NaN;
    settings.buffer.write(broken, BYTE_OFFSET);
    await fixture.run();
    const invalid = await ports.read();
    expect(invalid[RECORD.supportPixelCount]).toBe(5);
    expect(invalid[RECORD.status]).toBe(STATUS.degenerate);
    expect(invalid[RECORD.flags]).toBe(FLAGS.invalidParameters | FLAGS.occupied);
  } finally {
    fixture.destroy();
  }
});

it('exposes hull-capacity loss instead of publishing a rectangle from an incomplete chain', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeOverflowScene();
  const ports = createPorts(fixture, scene);
  fixture.graph.add(
    new GPUObjectBoxes3D({
      ...ports.props,
      lowerPercentile: 0,
      upperPercentile: 1
    })
  );
  try {
    await fixture.run();
    const words = await ports.read();
    expect(words[RECORD.supportPixelCount]).toBe(160);
    expect(words[RECORD.status]).toBe(STATUS.degenerate);
    expect(words[RECORD.flags]).toBe(FLAGS.candidateOverflow | FLAGS.occupied);
    expect(Number.isNaN(new Float32Array(words.buffer)[RECORD.yaw])).toBe(true);
  } finally {
    fixture.destroy();
  }
});

it('keeps a triangle whose near-coincident vertices round together after anchor subtraction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const offset = 2 ** -16;
  const scene = makeInteriorScene([
    [-512, 0, 1],
    [0, 0, 513],
    [offset, 0, 513],
    [-512, 1, 1]
  ]);
  const ports = createPorts(fixture, scene);
  try {
    fixture.graph.add(new GPUObjectBoxes3D({...ports.props, ...FULL_PERCENTILE_RANGE}));
    await fixture.run();
    const words = await ports.read();
    const decoded = new Float32Array(words.buffer);
    expect(words[RECORD.status]).toBe(STATUS.ok);
    expect(words[RECORD.supportPixelCount]).toBe(4);
    expect(words[RECORD.flags]).toBe(FLAGS.occupied);
    expect(decoded[RECORD.size + 1]).toBe(1);
    // The altitude from the middle vertex to the longest edge is the minimum width.
    expect((512 * offset) / Math.hypot(512 + offset, 512)).toBeGreaterThan(1e-5);
    expect(decoded[RECORD.size + 2]).toBeGreaterThan(1e-5);
  } finally {
    fixture.destroy();
  }
});

it('publishes the near-square tie and micrometre diamond in the encoded yaw frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const squareSize: Point = [1, 1, 1 + 2 ** -22];
  const radius = Math.fround(5e-7);
  const corners: Point[] = [
    [radius, 0, 0],
    [0, 0, radius],
    [-radius, 0, 0],
    [0, 0, -radius]
  ];
  const cases = [
    {
      points: getBoxCorners([0, 0, 0], squareSize, 0, [0, -1, 0]),
      yaw: 0,
      size: squareSize
    },
    {
      points: [
        ...corners,
        ...corners.map(([horizontal, , depth]): Point => [horizontal, -1, depth])
      ],
      yaw: -Math.PI / 4,
      size: [Math.SQRT2 * radius, 1, Math.SQRT2 * radius]
    }
  ];
  try {
    const ports = cases.map(({points}, index) => {
      const ports = createPorts(fixture, makeInteriorScene(points));
      fixture.graph.add(
        new GPUObjectBoxes3D({
          ...ports.props,
          id: `encoded-tie-${index}`,
          ...FULL_PERCENTILE_RANGE,
          minimumExtent: 1e-8
        })
      );
      return ports;
    });
    await fixture.run();
    for (const [index, {yaw, size}] of cases.entries()) {
      const words = await ports[index].read();
      const decoded = new Float32Array(words.buffer);
      expect(words[RECORD.status]).toBe(STATUS.ok);
      // Bounds allow 12 unit roundoffs for normalize, atan2, and the projected span.
      expect(Math.abs(decoded[RECORD.yaw] - yaw)).toBeLessThanOrEqual(12 * 2 ** -24);
      if (index === 0) expect([...decoded.slice(RECORD.size, RECORD.size + 3)]).toEqual(size);
      else
        size.forEach((value, axis) =>
          expect(Math.abs(decoded[RECORD.size + axis] - value)).toBeLessThanOrEqual(
            value * 12 * 2 ** -24
          )
        );
    }
  } finally {
    fixture.destroy();
  }
});

it('fits 24 seeded asymmetric cuboids in one dispatch and replays after an unavailable frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeSeededAxisBoxes();
  const ports = createPorts(fixture, scene);
  try {
    fixture.graph.add(new GPUObjectBoxes3D({...ports.props, ...FULL_PERCENTILE_RANGE}));
    await fixture.run();
    const first = await ports.read();
    const values = new Float32Array(first.buffer);
    for (const [object, {center, size}] of scene.expected.entries()) {
      const base = object * RECORD.strideWords;
      expect(first[base + RECORD.supportPixelCount]).toBe(8);
      expect(first[base + RECORD.status]).toBe(STATUS.ok);
      expect(first[base + RECORD.flags]).toBe(FLAGS.occupied);
      // Dyadic coordinates are exact for this cardinal fit. Allow four ulps of the
      // largest possible intermediate (16 m) for projections and writes.
      expect(Math.abs(values[base + RECORD.yaw])).toBeLessThanOrEqual(4 * 2 ** -24);
      [...center, ...size].forEach((value, word) =>
        expect(Math.abs(values[base + word] - value)).toBeLessThanOrEqual(4 * 2 ** -19)
      );
    }
    ports.validity.buffer.write(new Uint32Array(scene.validity.length), BYTE_OFFSET);
    await fixture.run();
    const empty = await ports.read();
    const emptyFloats = new Float32Array(empty.buffer);
    for (let object = 0; object < scene.objectCount; object++) {
      const base = object * RECORD.strideWords;
      expect(empty[base + RECORD.supportPixelCount]).toBe(0);
      expect(empty[base + RECORD.status]).toBe(STATUS.tooFewPoints);
      expect(empty[base + RECORD.flags]).toBe(FLAGS.invalidFractionExceeded | FLAGS.occupied);
      expect(emptyFloats[base + RECORD.center]).toBeNaN();
      expect(emptyFloats[base + RECORD.confidence]).toBe(0);
    }
    const single = new Uint32Array(scene.validity.length);
    single[scene.grid.width + 1] = 1;
    ports.validity.buffer.write(single, BYTE_OFFSET);
    await fixture.run();
    const one = await ports.read();
    expect(one[RECORD.supportPixelCount]).toBe(1);
    expect(one[RECORD.status]).toBe(STATUS.tooFewPoints);
    expect(one[RECORD.flags]).toBe(FLAGS.invalidFractionExceeded | FLAGS.occupied);
    expect(new Float32Array(one.buffer)[RECORD.center]).toBeNaN();
    ports.validity.buffer.write(scene.validity, BYTE_OFFSET);
    await fixture.run();
    expect(await ports.read()).toEqual(first);
  } finally {
    fixture.destroy();
  }
});

function expectEncodedContainment(words: Uint32Array, points: readonly Point[]) {
  const decoded = new Float32Array(words.buffer);
  const up = [...decoded.slice(RECORD.up, RECORD.up + 3)];
  const magnitude = Math.hypot(...up);
  const unit = up.map(value => value / magnitude);
  const seed = Math.abs(up[0]) > Math.fround(0.9) ? [0, 0, 1] : [1, 0, 0];
  const cross = (first: number[], second: number[]) => [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
  const seedNormal = cross(unit, seed);
  const across = seedNormal.map(value => value / Math.hypot(...seedNormal));
  const reference = cross(across, unit);
  const yaw = decoded[RECORD.yaw];
  const heading = reference.map(
    (value, axis) => value * Math.cos(yaw) + across[axis] * Math.sin(yaw)
  );
  const axes = [heading, unit, cross(unit, heading)];
  for (const point of points) {
    const delta = point.map((value, axis) => value - decoded[RECORD.center + axis]);
    for (const [axis, direction] of axes.entries()) {
      const projection = delta.reduce(
        (sum, value, component) => sum + value * direction[component],
        0
      );
      // Binary64 cross products, normalization, trig and projection take fewer than 64 unit roundoffs.
      const error = 64 * Number.EPSILON * Math.max(1, Math.hypot(...delta));
      expect(Math.abs(projection)).toBeLessThanOrEqual(decoded[RECORD.size + axis] / 2 + error);
    }
  }
}

it('preserves the local footprint detail when a tilted projection mixes coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const up: Point = [3, 4, 0];
  const points: Point[] = [
    [-512, 0, 1],
    [-512, 2 ** -17, 1],
    [-512, 2 ** -16, 1],
    [2 ** -16, 0, 1025]
  ];
  const ports = createPorts(fixture, makeInteriorScene(points));
  try {
    fixture.graph.add(
      new GPUObjectBoxes3D({...ports.props, ...FULL_PERCENTILE_RANGE, up, minimumExtent: 1e-6})
    );
    await fixture.run();
    const words = await ports.read();
    expect(words[RECORD.status]).toBe(STATUS.ok);
    expect(words[RECORD.supportPixelCount]).toBe(4);
    expect(words[RECORD.flags]).toBe(FLAGS.occupied);
    expectEncodedContainment(words, points);
  } finally {
    fixture.destroy();
  }
});

it('rounds out a translated cube while preserving exactly representable cardinal widths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const corners = (minimum: Point, maximum: Point): Point[] =>
    Array.from({length: 8}, (_, index) => [
      index & 1 ? maximum[0] : minimum[0],
      index & 2 ? maximum[1] : minimum[1],
      index & 4 ? maximum[2] : minimum[2]
    ]);
  const side = 17 / 16;
  const cases = [
    {points: corners([0, 0, 8], [side, side, 8 + side]), width: side, length: side},
    {
      points: corners([2 ** 19, 0, 8], [2 ** 19 + side, side, 8 + side]),
      width: side,
      length: 1.125
    },
    {points: corners([-(2 ** 18), 0, 10], [2 ** 18, 1, 11]), width: 1, length: 2 ** 19}
  ];
  const ports = createPorts(fixture, makeInteriorScene(cases[0].points));
  try {
    fixture.graph.add(new GPUObjectBoxes3D({...ports.props, ...FULL_PERCENTILE_RANGE}));
    for (const {points, width, length} of cases) {
      ports.pointMap.buffer.write(makeInteriorScene(points).pointMap, BYTE_OFFSET);
      await fixture.run();
      const words = await ports.read();
      expect(words[RECORD.status]).toBe(STATUS.ok);
      expect(words[RECORD.supportPixelCount]).toBe(8);
      const decoded = new Float32Array(words.buffer);
      expect(Math.abs(decoded[RECORD.yaw])).toBe(0);
      expect(decoded[RECORD.size]).toBe(length);
      expect(decoded[RECORD.size + 2]).toBe(width);
      expectEncodedContainment(words, points);
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps both measured height faces of ordinary rotated boxes in the committed height frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const bottom = -8;
  const points = (top: number): Point[] =>
    [
      [0, 10],
      [8, 16],
      [-3, 14],
      [5, 20]
    ].flatMap(([horizontal, depth]): Point[] => [
      [horizontal, bottom, depth],
      [horizontal, top, depth]
    ]);
  const ports = createPorts(fixture, makeInteriorScene(points(-3.7)));
  try {
    fixture.graph.add(new GPUObjectBoxes3D({...ports.props, ...FULL_PERCENTILE_RANGE}));
    for (const top of [-3.7, -3.2, -2.7]) {
      ports.pointMap.buffer.write(makeInteriorScene(points(top)).pointMap, BYTE_OFFSET);
      await fixture.run();
      const words = await ports.read();
      const decoded = new Float32Array(words.buffer);
      expect(words[RECORD.status]).toBe(STATUS.ok);
      expect(words[RECORD.supportPixelCount]).toBe(8);
      const topPacked = Math.fround(top);
      // The minimum-X observation at Y=-8 supplies the committed height origin.
      const height = Math.fround(topPacked - bottom);
      const center = Math.fround(bottom + height / 2);
      expect(decoded[RECORD.center + 1]).toBe(center);
      expect(decoded[RECORD.size + 1]).toBe(height);
      expect(decoded[RECORD.center + 1] - decoded[RECORD.size + 1] / 2).toBeLessThanOrEqual(bottom);
      expect(decoded[RECORD.center + 1] + decoded[RECORD.size + 1] / 2).toBeGreaterThanOrEqual(
        topPacked
      );
    }
  } finally {
    fixture.destroy();
  }
});
