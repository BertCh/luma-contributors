// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatNormalsParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatNormals,
  GPUSplatShapeStatistics,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatCamera,
  type GPUSplatNormalsProps,
  type GPUSplatOrthographicCamera
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  getSplatTestTerrainElevation,
  packSplatTestScene,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_NADIR_CAMERA,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Vector = readonly [number, number, number];
type Quaternion = readonly [number, number, number, number];
type ProjectedCamera = Exclude<GPUSplatCamera, {kind: 'slice'}>;
type Image = {width: number; height: number; tileSize: number};
type SceneRow = {position: Vector; scale?: Vector; rotation?: Quaternion; opacity?: number};

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const ORTHOGRAPHIC: GPUSplatOrthographicCamera = {
  kind: 'orthographic',
  viewMatrix: IDENTITY,
  pixelSize: [1, 1],
  principalPoint: [0.5, 0.5],
  near: 0,
  far: 10
};

function makeScene(rows: readonly SceneRow[]) {
  return packSplatTestScene({
    positions: rows.flatMap(row => row.position),
    scales: rows.flatMap(row => row.scale ?? [1, 0.8, 0.025]),
    rotations: rows.flatMap(row => row.rotation ?? [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity ?? 0.75),
    mask: rows.map(() => 1)
  });
}

function addFrame(
  fixture: Fixture,
  scene: ReturnType<typeof packSplatTestScene>,
  camera: ProjectedCamera,
  image: Image,
  pairCapacity = scene.opacities.length *
    getSplatTileLayout(image.width, image.height, image.tileSize).tileCount
) {
  const {graph, view} = fixture;
  const rowCount = scene.opacities.length;
  const rotationWords = view('float32', scene.rotations, 12);
  const rotations = graph.createDataView(rotationWords.view.buffer, {
    format: 'float32x4',
    byteOffset: 12,
    length: rowCount
  });
  const mask = view('uint32', scene.mask ?? new Uint32Array(rowCount).fill(1), 4);
  const opacities = view('float32', scene.opacities, 4);
  const positions = view('float32x3', scene.positions, 4);
  const sceneViews = {
    positions: positions.view,
    scales: view('float32x3', scene.scales, 8).view,
    rotations,
    opacities: opacities.view,
    mask: mask.view
  };
  const cameraParameters = view('float32', getGPUSplatCameraParameterValues(camera), 8);
  const frame = new GPUSplatFrame({
    ...image,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    scene: sceneViews,
    output: {
      records: view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE), 4).view,
      tileOffsets: view(
        'uint32',
        new Uint32Array(
          getSplatTileLayout(image.width, image.height, image.tileSize).tileCount + 1
        ),
        4
      ).view,
      pairRows: view('uint32', new Uint32Array(pairCapacity), 8).view,
      status: {
        count: view('uint32', new Uint32Array(1), 4).view,
        requiredCount: view('uint32', new Uint32Array(1), 8).view,
        overflow: view('uint32', new Uint32Array(1), 12).view
      }
    }
  });
  graph.add(frame);
  return {
    frame: frame.port,
    scene: sceneViews,
    positions,
    rotationWords,
    mask,
    opacities,
    cameraParameters
  };
}

function makeOutput(fixture: Fixture, pixels: number) {
  const normals = fixture.view('float32x3', new Float32Array(3 * pixels).fill(NaN), 16);
  const validity = fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff), 8);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 12);
  return {
    output: {
      normals: normals.view,
      validity: validity.view,
      status: {candidateOverflow: candidateOverflow.view}
    },
    async read() {
      const [normalValues, validityValues, loss] = await Promise.all([
        readFloats(normals.buffer, 16),
        readIntegers(validity.buffer, 8),
        readIntegers(candidateOverflow.buffer, 12)
      ]);
      return {normals: normalValues, validity: validityValues, loss};
    }
  };
}

type Readback = Awaited<ReturnType<ReturnType<typeof makeOutput>['read']>>;

function makeDepthOutput(fixture: Fixture, pixels: number) {
  const depth = fixture.view('float32', new Float32Array(pixels).fill(NaN));
  const validity = fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
  return {
    depth,
    validity,
    output: {
      expected: {depth: depth.view, validity: validity.view},
      status: {candidateOverflow: candidateOverflow.view}
    }
  };
}

function expectNormal(
  result: Readback,
  pixel: number,
  expected: Vector | undefined,
  tolerance: number,
  label: string
) {
  const actual = result.normals.slice(3 * pixel, 3 * pixel + 3);
  const evidence = `${label} pixel ${pixel}: normal [${actual}], validity ${result.validity[pixel]}, expected [${expected ?? [0, 0, 0]}] ± ${tolerance}`;
  expect(result.validity[pixel], evidence).toBe(Number(expected !== undefined));
  if (!expected) {
    expect(actual.map(Math.abs), evidence).toEqual([0, 0, 0]);
    return;
  }
  expect(actual.every(Number.isFinite), evidence).toBe(true);
  for (let component = 0; component < 3; component++) {
    expect(Math.abs(actual[component] - expected[component]), evidence).toBeLessThanOrEqual(
      tolerance
    );
  }
}

function unit(vector: Vector): Vector {
  const length = Math.hypot(...vector);
  return [vector[0] / length, vector[1] / length, vector[2] / length];
}

function dot(first: Vector, second: Vector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Vector, second: Vector): Vector {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function covarianceReference(
  scene: SplatReferenceScene,
  camera: ProjectedCamera,
  image: Image,
  space: 'scene' | 'camera',
  minimumOpacity = 1 / 255
): (Vector | undefined)[] {
  const matrix = camera.viewMatrix;
  const forward: Vector = [matrix[2], matrix[6], matrix[10]];
  const rotationRows: Vector[] = [
    [matrix[0], matrix[4], matrix[8]],
    [matrix[1], matrix[5], matrix[9]],
    forward
  ];
  const cameraCentre: Vector = [
    -dot([matrix[0], matrix[1], matrix[2]], [matrix[12], matrix[13], matrix[14]]),
    -dot([matrix[4], matrix[5], matrix[6]], [matrix[12], matrix[13], matrix[14]]),
    -dot([matrix[8], matrix[9], matrix[10]], [matrix[12], matrix[13], matrix[14]])
  ];
  return compositeSplatImageOnCPU(computeSplatFrameOnCPU(scene, camera, image)).map(composite => {
    if (composite.opacity < minimumOpacity) return undefined;
    const sum: [number, number, number] = [0, 0, 0];
    for (const {row, weight} of composite.contributions) {
      const scale = Array.from({length: 3}, (_, axis) => scene.scales[3 * row + axis]);
      const shortest = scale.indexOf(Math.min(...scale));
      const axis: Vector = [Number(shortest === 0), Number(shortest === 1), Number(shortest === 2)];
      const [scalar, imaginaryX, imaginaryY, imaginaryZ] = Array.from(
        {length: 4},
        (_, component) => scene.rotations[4 * row + component]
      );
      const length = Math.hypot(scalar, imaginaryX, imaginaryY, imaginaryZ);
      const imaginary: Vector = [imaginaryX / length, imaginaryY / length, imaginaryZ / length];
      const firstCross = cross(imaginary, axis);
      const secondCross = cross(imaginary, firstCross);
      const normal = axis.map(
        (value, component) =>
          value + 2 * ((scalar / length) * firstCross[component] + secondCross[component])
      ) as unknown as Vector;
      const direction: Vector =
        camera.kind === 'perspective'
          ? [
              scene.positions[3 * row] - cameraCentre[0],
              scene.positions[3 * row + 1] - cameraCentre[1],
              scene.positions[3 * row + 2] - cameraCentre[2]
            ]
          : forward;
      const signedWeight = dot(normal, direction) > 0 ? -weight : weight;
      for (let component = 0; component < 3; component++) {
        sum[component] +=
          signedWeight *
          (space === 'camera' ? dot(rotationRows[component], normal) : normal[component]);
      }
    }
    return Math.hypot(...sum) > 1e-6 ? unit(sum) : undefined;
  });
}

it('faces horizontal and tilted nadir splats in both spaces and rewrites on settings replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const image = {width: 1, height: 1, tileSize: 1};
    const camera = getSplatNadirCamera(
      {...image, westEdge: -0.5, northEdge: 0.5, cellSize: 1},
      {
        topElevation: 4,
        bottomElevation: -1
      }
    );
    const source = addFrame(fixture, makeScene([{position: [0, 0, 0]}]), camera, image);
    const params = fixture.view('float32', getGPUSplatNormalsParameterValues(), 8);
    const scene = makeOutput(fixture, 1);
    const view = makeOutput(fixture, 1);
    const common = {
      method: 'covariance',
      frame: source.frame,
      scene: source.scene,
      parameters: params.view
    } as const;
    fixture.graph.add(
      new GPUSplatNormals({...common, id: 'scene-normals', space: 'scene', output: scene.output})
    );
    fixture.graph.add(
      new GPUSplatNormals({...common, id: 'camera-normals', space: 'camera', output: view.output})
    );
    await fixture.run();
    expectNormal(await scene.read(), 0, [0, 0, 1], 2e-6, 'flat scene normal');
    expectNormal(await view.read(), 0, [0, 0, -1], 2e-6, 'flat camera normal');

    // Using the shortest unrotated local axis would miss the tilt about scene x.
    const angle = Math.PI / 6;
    for (const sign of [1, -1]) {
      source.rotationWords.buffer.write(
        new Float32Array([sign * Math.cos(angle / 2), sign * Math.sin(angle / 2), 0, 0]),
        12
      );
      await fixture.run();
      expectNormal(
        await scene.read(),
        0,
        [0, -0.5, Math.sqrt(3) / 2],
        2e-6,
        `scene quaternion sign ${sign}`
      );
      expectNormal(
        await view.read(),
        0,
        [0, 0.5, -Math.sqrt(3) / 2],
        2e-6,
        `camera quaternion sign ${sign}`
      );
    }
    params.buffer.write(getGPUSplatNormalsParameterValues({maximumSphericity: 0.01}), 8);
    await fixture.run();
    const filtered = await scene.read();
    expectNormal(filtered, 0, undefined, 0, 'sphericity rejected all normal weights');
    expect(filtered.loss).toEqual([0]);
    params.buffer.write(getGPUSplatNormalsParameterValues({minimumOpacity: 0.8}), 8);
    await fixture.run();
    expectNormal(await view.read(), 0, undefined, 0, 'below minimum opacity');
  } finally {
    fixture.destroy();
  }
});

it('matches the float64 walk, uses the centre ray and resolves equal weights or cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const halfAngle = Math.PI / 6;
  const perspective = {
    kind: 'perspective',
    viewMatrix: IDENTITY,
    principalPoint: [0.5, 0.5],
    focalLength: [1, 1],
    near: 0.1,
    far: 8
  } as const;
  const cases: {
    label: string;
    rows: SceneRow[];
    camera: ProjectedCamera;
    expected: Vector | undefined;
  }[] = [
    {
      label: 'equal front-to-back weights yield a 30 degree bisector',
      rows: [
        {position: [0, 0, 1], opacity: 0.4},
        {
          position: [0, 0, 2],
          rotation: [Math.cos(halfAngle), Math.sin(halfAngle), 0, 0],
          opacity: 2 / 3
        }
      ],
      camera: ORTHOGRAPHIC,
      // The raw alpha-weighted average would tilt more than 30 degrees.
      expected: [0, 0.5, -Math.sqrt(3) / 2]
    },
    {
      label: 'opposing edge-on normals cancel',
      rows: [
        {position: [0, 0, 1], scale: [0.025, 1, 0.8], opacity: 0.4},
        {position: [0, 0, 2], scale: [0.025, 1, 0.8], rotation: [0, 0, 0, 1], opacity: 2 / 3}
      ],
      camera: ORTHOGRAPHIC,
      expected: undefined
    },
    {
      label: 'off-axis centre ray controls the sign at a grazing splat',
      rows: [{position: [1, 0, 1], rotation: [0.5, 0, Math.sqrt(3) / 2, 0]}],
      camera: perspective,
      // Facing the pixel's central +z ray would keep (+sqrt(3)/2, 0, -0.5).
      expected: [-Math.sqrt(3) / 2, 0, 0.5]
    }
  ];
  for (const {label, rows, camera, expected} of cases) {
    const fixture = makeSpatialFixture(device);
    try {
      const image = {width: 5, height: 3, tileSize: 2};
      const scene = makeScene(rows);
      const source = addFrame(fixture, scene, camera, image);
      const result = makeOutput(fixture, image.width * image.height);
      fixture.graph.add(
        new GPUSplatNormals({
          method: 'covariance',
          space: 'camera',
          frame: source.frame,
          scene: source.scene,
          output: result.output
        })
      );
      await fixture.run();
      const actual = await result.read();
      expectNormal(actual, 0, expected, 3e-6, label);
      const reference = covarianceReference(scene, camera, image, 'camera');
      for (const [pixel, normal] of reference.entries()) {
        expectNormal(actual, pixel, normal, 2e-5, `${label}, float64 walk`);
      }
      expect(actual.loss).toEqual([0]);
    } finally {
      fixture.destroy();
    }
  }
});

it('propagates independent frame and tile losses and clears rasters on masked and invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      makeScene([{position: [0, 0, 1]}, {position: [0, 0, 2]}, {position: [0, 0, 3]}]),
      ORTHOGRAPHIC,
      {width: 1, height: 1, tileSize: 1},
      2
    );
    const result = makeOutput(fixture, 1);
    const capResult = makeOutput(fixture, 1);
    const common = {
      method: 'covariance',
      space: 'camera',
      frame: source.frame,
      scene: source.scene
    } as const;
    fixture.graph.add(
      new GPUSplatNormals({
        ...common,
        id: 'frame-loss',
        maximumTileSplats: 2,
        output: result.output
      })
    );
    fixture.graph.add(
      new GPUSplatNormals({
        ...common,
        id: 'walk-loss',
        maximumTileSplats: 1,
        output: capResult.output
      })
    );
    await fixture.run();
    expect((await result.read()).loss).toEqual([1]);
    expect((await capResult.read()).loss).toEqual([1]);

    source.mask.buffer.write(new Uint32Array([1, 1, 0]), 4);
    await fixture.run();
    expect((await result.read()).loss).toEqual([0]);
    expect((await capResult.read()).loss).toEqual([1]);
    expectNormal(await capResult.read(), 0, [0, 0, -1], 2e-6, 'truncated normal');

    source.mask.buffer.write(new Uint32Array([1, 0, 0]), 4);
    source.opacities.buffer.write(new Float32Array([NaN, 0.75, 0.75]), 4);
    await fixture.run();
    const cleared = await capResult.read();
    expect(cleared.loss).toEqual([0]);
    expectNormal(cleared, 0, undefined, 0, 'invalid surviving row and two masked rows');
  } finally {
    fixture.destroy();
  }
});

it('preserves 128 tiny positive weights before an opposing splat cancels the blend', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const image = {width: 1, height: 1, tileSize: 1};
    const alongPositiveX: SceneRow = {position: [0, 0, 1], scale: [0.025, 1, 0.8]};
    const scene = makeScene([
      {...alongPositiveX, opacity: 0.25},
      ...Array.from({length: 128}, () => ({...alongPositiveX, opacity: 2 ** -26})),
      {...alongPositiveX, opacity: 0.33333587646484375, rotation: [0, 0, 0, 1]}
    ]);
    const source = addFrame(fixture, scene, ORTHOGRAPHIC, image);
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: source.frame,
        scene: source.scene,
        minimumAlpha: 0,
        output: result.output
      })
    );
    await fixture.run();
    const [composite] = compositeSplatImageOnCPU(
      computeSplatFrameOnCPU(scene, ORTHOGRAPHIC, image),
      {
        minimumAlpha: 0
      }
    );
    expect(composite.contributions).toHaveLength(130);
    const blend = composite.contributions.reduce(
      (sum, {row, weight}) => sum + (row === 129 ? -weight : weight),
      0
    );
    expect(Math.abs(blend), `float64 signed blend ${blend}`).toBeLessThan(1e-10);
    // A plain float32 sum loses the tiny weights and normalizes its residual to -X.
    const actual = await result.read();
    expectNormal(actual, 0, undefined, 0, `130-row cancellation, float64 blend ${blend}`);
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the sign of the tiny quaternion tilt to face near-grazing normals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const tilt = 2 ** -14;
    const image = {width: 1, height: 1, tileSize: 1};
    const source = addFrame(
      fixture,
      makeScene([
        {
          position: [0, 0, 1],
          scale: [1, 0.8, 0.025],
          rotation: [1, 1, tilt, 0]
        }
      ]),
      ORTHOGRAPHIC,
      image
    );
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: source.frame,
        scene: source.scene,
        output: result.output
      })
    );
    await fixture.run();
    // The unnormalized camera-z numerators are -tilt² and +tilt². Forming 1 - 2(x² + y²)
    // after normalization can give both the same sign and make both face the same way.
    expectNormal(
      await result.read(),
      0,
      unit([2 * tilt, -2, -(tilt ** 2)]),
      2e-6,
      'negative grazing tilt'
    );
    source.rotationWords.buffer.write(new Float32Array([1, 1, 0, tilt]), 12);
    await fixture.run();
    const actual = await result.read();
    expectNormal(actual, 0, unit([-2 * tilt, 2, -(tilt ** 2)]), 2e-6, 'positive grazing tilt');
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('shares the inclusive opacity boundary and positive-weight rule with Coverage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rearAlpha = 0.75 - 2 ** -24;
    const source = addFrame(
      fixture,
      makeScene([
        {position: [0, 0, 1], opacity: 0.75},
        {position: [0, 0, 2], opacity: rearAlpha}
      ]),
      ORTHOGRAPHIC,
      {width: 1, height: 1, tileSize: 1}
    );
    const result = makeOutput(fixture, 1);
    const settings = {minimumAlpha: 0, minimumOpacity: 0.9375};
    const parameters = fixture.view('float32', getGPUSplatNormalsParameterValues(settings));
    const coverageValidity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const coverageOpacity = fixture.view('float32', Float32Array.of(NaN));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.frame,
        ...settings,
        output: {
          opacity: coverageOpacity.view,
          validity: coverageValidity.view,
          status: {candidateOverflow: fixture.view('uint32', Uint32Array.of(0)).view}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: source.frame,
        scene: source.scene,
        parameters: parameters.view,
        output: result.output
      })
    );
    const exactOpacity = 1 - 0.25 * (1 - rearAlpha);
    expect(exactOpacity).toBeLessThan(settings.minimumOpacity);
    expect(Math.fround(exactOpacity)).toBe(settings.minimumOpacity);
    await fixture.run();
    expect(await readFloats(coverageOpacity.buffer)).toEqual([settings.minimumOpacity]);
    expect(await readIntegers(coverageValidity.buffer)).toEqual([0]);
    expectNormal(await result.read(), 0, undefined, 0, 'just below the cutoff');

    source.opacities.buffer.write(Float32Array.of(0.75, 0.75), 4);
    await fixture.run();
    expect(await readIntegers(coverageValidity.buffer)).toEqual([1]);
    expectNormal(await result.read(), 0, [0, 0, -1], 2e-6, 'at the inclusive cutoff');

    parameters.buffer.write(
      getGPUSplatNormalsParameterValues({minimumAlpha: 0, minimumOpacity: 0})
    );
    source.opacities.buffer.write(Float32Array.of(0, 0), 4);
    await fixture.run();
    expectNormal(await result.read(), 0, undefined, 0, 'zero cutoff without a positive weight');
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], scale: [3, 2, 2 ** -14], normal: [0.8, 0.6, 0], zeroAxis: 2},
  {rotation: [1, 7, 5, 5], scale: [2 ** -14, 3, 2], normal: [0, -0.8, -0.6], zeroAxis: 0}
] as const)('keeps the exact zero on a thin Gaussian with quaternion $rotation', async ({
  rotation,
  scale,
  normal,
  zeroAxis
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      makeScene([{position: [0, 0, 1], scale, rotation}]),
      ORTHOGRAPHIC,
      {width: 1, height: 1, tileSize: 1}
    );
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: source.frame,
        scene: source.scene,
        output: result.output
      })
    );
    await fixture.run();
    const actual = await result.read();
    expectNormal(actual, 0, normal, 2e-6, 'shared original-word shortest axis');
    expect(actual.normals[zeroAxis] === 0).toBe(true);
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the sign-bearing centre from the compensated Frame camera transform', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const sine = 2 ** -13;
    const camera = {
      kind: 'perspective',
      viewMatrix: [1, -sine, 0, 0, sine, 1, 0, 0, 0, 0, 1, 0, -4096, 0, 0, 1],
      focalLength: [1, 1],
      principalPoint: [0.5, 0.5],
      near: 0.1,
      far: 10
    } as const;
    const source = addFrame(
      fixture,
      makeScene([{position: [4096, 1, 2], scale: [0.25, 1, 1]}]),
      camera,
      {width: 1, height: 1, tileSize: 1}
    );
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'camera',
        frame: source.frame,
        scene: source.scene,
        output: result.output
      })
    );
    await fixture.run();
    // The compensated centre is (sine, 0.5, 2), giving a positive dot with (1, -sine, 0).
    expectNormal(await result.read(), 0, unit([-1, sine, 0]), 2e-6, 'large camera translation');
  } finally {
    fixture.destroy();
  }
});

it('agrees with Shape on both sides of a grazing viewpoint and at tangency', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const offset = 2 ** -26;
    const camera = {
      kind: 'perspective',
      viewMatrix: [0, 0, -1, 0, -1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1],
      focalLength: [1, 1],
      principalPoint: [0.5, 0.5],
      near: 0.1,
      far: 10
    } as const;
    const source = addFrame(
      fixture,
      makeScene([{position: [offset, 0, 0], scale: [3, 2, 1], rotation: [1, 1, 1, 0], opacity: 1}]),
      camera,
      {width: 3, height: 1, tileSize: 1}
    );
    const shapeNormals = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene: source.scene,
        orientation: 'viewpoint',
        viewpoint: [1, 1, 0],
        output: {
          normals: shapeNormals.view,
          rowStatus: fixture.view('uint32', Uint32Array.of(0xffffffff)).view
        }
      })
    );
    const result = makeOutput(fixture, 3);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'covariance',
        space: 'scene',
        frame: source.frame,
        scene: source.scene,
        output: result.output
      })
    );
    for (const centreX of [offset, -offset, 0]) {
      source.positions.buffer.write(Float32Array.of(centreX, 0, 0), 4);
      await fixture.run();
      const expected: Vector = centreX > 0 ? [-2 / 3, 2 / 3, 1 / 3] : [2 / 3, -2 / 3, -1 / 3];
      const actual = await result.read();
      expectNormal(actual, 1, expected, 2e-6, `grazing centre x=${centreX}`);
      const shape = await readFloats(shapeNormals.buffer);
      for (const [component, value] of expected.entries()) {
        expect(Math.abs(shape[component] - value)).toBeLessThan(2e-6);
      }
      expect(actual.loss).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

const DEPTH_IMAGE = {width: 7, height: 5};
const DEPTH_CAMERA = {
  kind: 'perspective',
  viewMatrix: IDENTITY,
  focalLength: [5, 7],
  principalPoint: [3.5, 2.5],
  near: 0.1,
  far: 20
} as const;

it('accepts the real Depth z port, propagates its loss and certificates, and refuses range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...DEPTH_CAMERA,
      focalLength: [1, 1],
      principalPoint: [0.5, 0.5]
    } as const;
    const source = addFrame(
      fixture,
      makeScene([
        {position: [2, 0, 2], scale: [2, 2, 2], opacity: 1},
        {position: [2, 0, 3], scale: [2, 2, 2], opacity: 1}
      ]),
      camera,
      {width: 2, height: 2, tileSize: 2}
    );
    const zOutput = makeDepthOutput(fixture, 4);
    const rangeOutput = makeDepthOutput(fixture, 4);
    const cameraZ = new GPUSplatDepth({
      id: 'camera-z',
      frame: source.frame,
      maximumTileSplats: 1,
      output: zOutput.output
    });
    const range = new GPUSplatDepth({
      id: 'camera-range',
      frame: source.frame,
      depthKind: 'range',
      maximumTileSplats: 1,
      output: rangeOutput.output
    });
    fixture.graph.add(cameraZ);
    fixture.graph.add(range);
    const result = makeOutput(fixture, 4);
    const common = {method: 'depth', space: 'camera', output: result.output} as const;
    expect(() => new GPUSplatNormals({...common, depthRaster: range.port.expected!})).toThrow(
      /^gpu-splat-normals depthKind must be 'z' for depth normals$/
    );
    const raster = cameraZ.port.expected!;
    const completeView = fixture.view('uint32', Uint32Array.of(1), 4);
    const overflowView = fixture.view('uint32', Uint32Array.of(0), 8);
    fixture.graph.add(
      new GPUSplatNormals({
        ...common,
        depthRaster: {
          ...raster,
          status: {...raster.status, complete: completeView.view, overflow: overflowView.view}
        }
      })
    );
    await fixture.run();
    expect((await readIntegers(rangeOutput.validity.buffer))[1]).toBe(1);
    expect((await readFloats(rangeOutput.depth.buffer))[1]).toBeCloseTo(2 * Math.SQRT2, 6);
    const truncated = await result.read();
    expectNormal(truncated, 1, [0, 0, -1], 2e-6, 'off-axis camera-z normal');
    expect(truncated.loss).toEqual([1]);

    source.mask.buffer.write(Uint32Array.of(1, 0), 4);
    await fixture.run();
    const complete = await result.read();
    expectNormal(complete, 1, [0, 0, -1], 2e-6, 'same normal after clearing depth loss');
    expect(complete.loss).toEqual([0]);

    for (const [certificate, overflow, expectedLoss] of [
      [0, 0, 1],
      [1, 1, 1],
      [1, 0, 0]
    ]) {
      completeView.buffer.write(Uint32Array.of(certificate), 4);
      overflowView.buffer.write(Uint32Array.of(overflow), 8);
      await fixture.run();
      const actual = await result.read();
      expect(actual.loss, `certificate=${certificate}, overflow=${overflow}`).toEqual([
        expectedLoss
      ]);
      expect(actual.validity).toEqual(complete.validity);
      expect(actual.normals).toEqual(complete.normals);
    }
  } finally {
    fixture.destroy();
  }
});

it('rewrites raw depth loss when upstream overflow alone changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(fixture, makeScene([{position: [0, 0, 2]}]), ORTHOGRAPHIC, {
      width: 1,
      height: 1,
      tileSize: 1
    });
    const depthOutput = makeDepthOutput(fixture, 1);
    const producer = new GPUSplatDepth({frame: source.frame, output: depthOutput.output});
    fixture.graph.add(producer);
    const {depth, validity, width, height, cameraKind, cameraParameters, depthKind, status} =
      producer.port.expected!;
    const overflow = fixture.view('uint32', Uint32Array.of(1), 4);
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'depth',
        space: 'camera',
        depthKind,
        width,
        height,
        cameraKind,
        cameraParameters,
        depth,
        validity,
        depthStatus: {
          overflow: overflow.view,
          candidateOverflow: status.candidateOverflow
        },
        output: result.output
      })
    );
    for (const word of [1, 0, 1]) {
      overflow.buffer.write(Uint32Array.of(word), 4);
      await fixture.run();
      expect(await readIntegers(depthOutput.validity.buffer)).toEqual([1]);
      expect(await readFloats(depthOutput.depth.buffer)).toEqual([2]);
      const actual = await result.read();
      expect(actual.loss).toEqual([word]);
      expectNormal(actual, 0, undefined, 0, 'one pixel has no normal stencil');
    }
  } finally {
    fixture.destroy();
  }
});

it('rejects zero and negative perspective peaks from the Depth port', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...DEPTH_CAMERA,
      focalLength: [1, 1],
      principalPoint: [0.5, 0.5],
      far: 10
    } as const;
    const source = addFrame(
      fixture,
      makeScene([{position: [1, 0, 1], scale: [2, 2, 2], opacity: 1}]),
      camera,
      {width: 2, height: 2, tileSize: 2}
    );
    const depth = makeDepthOutput(fixture, 4);
    const producer = new GPUSplatDepth({
      frame: source.frame,
      scene: source.scene,
      splatDepth: 'ray-maximum',
      output: depth.output
    });
    fixture.graph.add(producer);
    const result = makeOutput(fixture, 4);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'depth',
        space: 'camera',
        depthRaster: producer.port.expected!,
        output: result.output
      })
    );
    await fixture.run();
    expect((await result.read()).validity).toEqual([1, 1, 1, 1]);

    for (const [principalX, expectedPeak] of [
      [1.5, 0],
      [1.75, -4 / 41]
    ]) {
      source.cameraParameters.buffer.write(
        getGPUSplatCameraParameterValues({...camera, principalPoint: [principalX, 0.5]}),
        8
      );
      await fixture.run();
      expect(await readIntegers(depth.validity.buffer)).toEqual([1, 1, 1, 1]);
      expect((await readFloats(depth.depth.buffer))[0]).toBeCloseTo(expectedPeak, 6);
      const actual = await result.read();
      for (let pixel = 0; pixel < 4; pixel++) {
        expectNormal(actual, pixel, undefined, 0, `unusable left-hand peaks at cx=${principalX}`);
      }
      expect(actual.loss).toEqual([0]);
    }

    // The other reviewed isotropic case has ray (1, 0, 1) and centre (-2, 0, 1).
    source.positions.buffer.write(Float32Array.of(-2, 0, 1), 4);
    source.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(camera), 8);
    await fixture.run();
    expect((await readIntegers(depth.validity.buffer))[1]).toBe(1);
    expect((await readFloats(depth.depth.buffer))[1]).toBe(-0.5);
    expectNormal(await result.read(), 1, undefined, 0, 'negative peak on the right-hand ray');
  } finally {
    fixture.destroy();
  }
});

it.each([
  {width: 2, height: 2, cameraDepth: -2, normal: [0, 0, -1] as const},
  {width: 1, height: 1, cameraDepth: 2, normal: undefined}
])('checks signed orthographic depth and stencil availability at $width×$height', async ({
  width,
  height,
  cameraDepth,
  normal
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = addFrame(
      fixture,
      makeScene([{position: [0, 0, cameraDepth]}]),
      {...ORTHOGRAPHIC, near: -4, far: 4},
      {width, height, tileSize: 2}
    );
    const pixels = width * height;
    const depth = makeDepthOutput(fixture, pixels);
    const producer = new GPUSplatDepth({frame: source.frame, output: depth.output});
    fixture.graph.add(producer);
    const result = makeOutput(fixture, pixels);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'depth',
        space: 'camera',
        depthRaster: producer.port.expected!,
        output: result.output
      })
    );
    await fixture.run();
    expect(await readIntegers(depth.validity.buffer)).toEqual(new Array(pixels).fill(1));
    expect(await readFloats(depth.depth.buffer)).toEqual(new Array(pixels).fill(cameraDepth));
    const actual = await result.read();
    for (let pixel = 0; pixel < pixels; pixel++) {
      expectNormal(actual, pixel, normal, 2e-6, 'orthographic normal raster');
    }
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

function planarDepth(
  column: number,
  row: number,
  base: number,
  slopeX: number,
  slopeY: number
): number {
  // Substitute x = (u - cx) z / fx and y = (v - cy) z / fy into z = base + slopeX*x + slopeY*y.
  const rayX = (column + 0.5 - DEPTH_CAMERA.principalPoint[0]) / DEPTH_CAMERA.focalLength[0];
  const rayY = (row + 0.5 - DEPTH_CAMERA.principalPoint[1]) / DEPTH_CAMERA.focalLength[1];
  return base / (1 - slopeX * rayX - slopeY * rayY);
}

it('unprojects a tilted perspective plane and uses one-sided differences across a depth step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {width, height} = DEPTH_IMAGE;
    const pixels = width * height;
    const plane = new Float32Array(pixels);
    const step = new Float32Array(pixels);
    for (let pixel = 0; pixel < pixels; pixel++) {
      const column = pixel % width;
      const row = Math.floor(pixel / width);
      plane[pixel] = planarDepth(column, row, 3, 0.3, -0.2);
      step[pixel] = column < 3 ? plane[pixel] : planarDepth(column, row, 8, -0.18, 0.25);
    }
    const input = fixture.view('float32', plane, 12);
    const mask = new Uint32Array(pixels).fill(3);
    const valid = fixture.view('uint32', mask, 4);
    const loss = fixture.view('uint32', new Uint32Array([1]), 8);
    const camera = fixture.view('float32', getGPUSplatCameraParameterValues(DEPTH_CAMERA), 4);
    const parameters = fixture.view('float32', getGPUSplatNormalsParameterValues(), 8);
    const result = makeOutput(fixture, pixels);
    const props = {
      method: 'depth',
      depthKind: 'z',
      space: 'camera',
      ...DEPTH_IMAGE,
      cameraKind: DEPTH_CAMERA.kind,
      cameraParameters: camera.view,
      depth: input.view,
      validity: valid.view,
      depthStatus: {candidateOverflow: loss.view},
      parameters: parameters.view,
      output: result.output
    } satisfies GPUSplatNormalsProps;
    fixture.graph.add(new GPUSplatNormals(props));
    await fixture.run();
    const normalA = unit([0.3, -0.2, -1]);
    const normalB = unit([-0.18, 0.25, -1]);
    let actual = await result.read();
    // Differencing z as though x,y were orthographic cannot recover this constant direction.
    for (let pixel = 0; pixel < pixels; pixel++) {
      expectNormal(actual, pixel, normalA, 1e-3, 'perspective plane, including image edges');
    }
    expect(actual.loss).toEqual([1]);

    input.buffer.write(step, 12);
    loss.buffer.write(new Uint32Array([0]), 8);
    await fixture.run();
    actual = await result.read();
    const leftEdge = 2 * width + 2;
    const rightEdge = leftEdge + 1;
    // Independently unproject the stored float32 depths and cross the mixed central stencils.
    expectNormal(
      actual,
      leftEdge,
      [0.977637, -0.074031, -0.19684],
      1e-3,
      'unfiltered left-edge stencil'
    );
    expectNormal(
      actual,
      rightEdge,
      [0.913725, 0.09855, -0.394201],
      1e-3,
      'unfiltered right-edge stencil'
    );

    parameters.buffer.write(getGPUSplatNormalsParameterValues({discontinuityThreshold: 0.2}), 8);
    await fixture.run();
    actual = await result.read();
    expectNormal(actual, leftEdge, normalA, 1e-3, 'one-sided stencil on left plane');
    expectNormal(actual, rightEdge, normalB, 1e-3, 'one-sided stencil on right plane');
    expect(actual.loss).toEqual([0]);

    mask[leftEdge - 1] = 0;
    mask[0] = 0;
    step[rightEdge + 1] = NaN;
    input.buffer.write(step, 12);
    valid.buffer.write(mask, 4);
    await fixture.run();
    actual = await result.read();
    expectNormal(actual, leftEdge, undefined, 0, 'left masked, right rejected across step');
    expectNormal(
      actual,
      rightEdge,
      undefined,
      0,
      'left rejected across step, right depth nonfinite'
    );
    expectNormal(actual, 0, undefined, 0, 'invalid centre mask');
    expectNormal(
      actual,
      rightEdge + 1,
      undefined,
      0,
      'nonfinite centre depth with nonzero input validity'
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    label: 'inclusive relative cutoff at the only horizontal neighbour',
    camera: ORTHOGRAPHIC,
    depths: [64, 67, 64, 67],
    discontinuityThreshold: 3 / 64,
    normal: unit([3, 0, -1])
  },
  {
    label: 'flat plane with an orthographic principal point far from the raster',
    camera: {...ORTHOGRAPHIC, principalPoint: [-33554432, 0], pixelSize: [1 / 8192, 1]} as const,
    depths: [2, 2, 2, 2],
    discontinuityThreshold: undefined,
    normal: [0, 0, -1] as Vector
  }
])('retains a valid orthographic surface for $label', async ({
  label,
  camera,
  depths,
  discontinuityThreshold,
  normal
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const result = makeOutput(fixture, 4);
    fixture.graph.add(
      new GPUSplatNormals({
        method: 'depth',
        depthKind: 'z',
        space: 'camera',
        width: 2,
        height: 2,
        cameraKind: camera.kind,
        cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
        depth: fixture.view('float32', Float32Array.from(depths)).view,
        validity: fixture.view('uint32', new Uint32Array(4).fill(1)).view,
        discontinuityThreshold,
        output: result.output
      })
    );
    await fixture.run();
    // Dividing depths before subtracting can reject the equality. Subtracting absolute
    // orthographic positions can erase their horizontal separation in the second case.
    const actual = await result.read();
    for (let pixel = 0; pixel < 4; pixel++) {
      expectNormal(actual, pixel, normal, 2e-6, label);
    }
    expect(actual.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the transpose of a non-symmetric view rotation for the depth scene normal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Scene-to-camera rotation about X by +90 degrees, column-major.
    const camera: GPUSplatOrthographicCamera = {
      ...ORTHOGRAPHIC,
      viewMatrix: [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1]
    };
    const cameraResult = makeOutput(fixture, 4);
    const sceneResult = makeOutput(fixture, 4);
    const props = {
      method: 'depth',
      depthKind: 'z',
      width: 2,
      height: 2,
      cameraKind: camera.kind,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      depth: fixture.view('float32', new Float32Array(4).fill(2)).view,
      validity: fixture.view('uint32', new Uint32Array(4).fill(1)).view
    } as const;
    fixture.graph.add(
      new GPUSplatNormals({
        ...props,
        id: 'rotated-camera-normal',
        space: 'camera',
        output: cameraResult.output
      })
    );
    fixture.graph.add(
      new GPUSplatNormals({
        ...props,
        id: 'rotated-scene-normal',
        space: 'scene',
        output: sceneResult.output
      })
    );
    await fixture.run();
    const cameraNormals = await cameraResult.read();
    const sceneNormals = await sceneResult.read();
    for (let pixel = 0; pixel < 4; pixel++) {
      expectNormal(cameraNormals, pixel, [0, 0, -1], 2e-6, 'camera normal');
      // Multiplying by the view rotation itself would return +Y.
      expectNormal(sceneNormals, pixel, [0, -1, 0], 2e-6, 'scene normal');
    }
  } finally {
    fixture.destroy();
  }
});

it('agrees within 8.1 degrees on the shared terrain plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const image = {...SPLAT_TEST_TERRAIN_GRID, tileSize: 4};
    const {width, height, cellSize, westEdge, northEdge} = image;
    const camera = SPLAT_TEST_TERRAIN_NADIR_CAMERA;
    const scene = packSplatTestScene(SPLAT_TEST_TERRAIN_SCENE);
    const source = addFrame(fixture, scene, camera, image);
    const covariance = makeOutput(fixture, width * height);
    const estimatedDepth = makeOutput(fixture, width * height);
    // Sample the known terrain plane at the existing nadir camera's pixel centres.
    const depths = new Float32Array(width * height).map(
      (_, pixel) =>
        8 -
        getSplatTestTerrainElevation(
          westEdge + ((pixel % width) + 0.5) * cellSize,
          northEdge - (Math.floor(pixel / width) + 0.5) * cellSize
        )
    );
    fixture.graph.add(
      new GPUSplatNormals({
        id: 'terrain-covariance',
        method: 'covariance',
        space: 'scene',
        ...source,
        output: covariance.output
      })
    );
    fixture.graph.add(
      new GPUSplatNormals({
        id: 'terrain-depth',
        method: 'depth',
        depthKind: 'z',
        space: 'scene',
        width,
        height,
        cameraKind: camera.kind,
        cameraParameters: source.cameraParameters.view,
        depth: fixture.view('float32', depths).view,
        validity: fixture.view('uint32', new Uint32Array(width * height).fill(1)).view,
        output: estimatedDepth.output
      })
    );
    await fixture.run();
    const covariances = await covariance.read();
    const differences = await estimatedDepth.read();
    const reference = covarianceReference(scene, camera, image, 'scene');
    const trueNormal = unit([-1 / 8, -1 / 16, 1]);
    // The fixture uses horizontal Gaussians even on its tilted terrain, a 7.96 degree offset.
    for (const column of [0, 1, 6, 7]) {
      for (let row = 0; row < height; row++) {
        const pixel = row * width + column;
        expectNormal(covariances, pixel, reference[pixel], 2e-5, 'terrain covariance');
        expect(covariances.validity[pixel], `planar terrain pixel ${pixel}`).toBe(1);
        expectNormal(differences, pixel, trueNormal, 1e-3, 'terrain depth');
        const first = covariances.normals.slice(pixel * 3, pixel * 3 + 3) as unknown as Vector;
        const second = differences.normals.slice(pixel * 3, pixel * 3 + 3) as unknown as Vector;
        const cosine = dot(unit(first), unit(second));
        const angle = (Math.acos(Math.min(1, Math.max(-1, cosine))) * 180) / Math.PI;
        expect(
          angle,
          `terrain pixel ${pixel}: covariance [${first}], depth [${second}], angle ${angle}`
        ).toBeLessThanOrEqual(8.1);
      }
    }
    expect(covariances.loss).toEqual([0]);
    expect(differences.loss).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
