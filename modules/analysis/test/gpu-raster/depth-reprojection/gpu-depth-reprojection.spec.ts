// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUDepthReprojection,
  GPUDepthReprojectionOperation,
  getGPUDepthReprojectionParameterValues,
  type GPUDepthReprojectionOutput
} from '../../../src/raster-analysis/depth-reprojection/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  REFLECTED_POSE,
  ROW_GRAM_ONLY_POSE,
  SHEARED_POSE,
  UNIT_CAMERAS,
  atPixelBoundary,
  clippedDepthStep,
  depthStep,
  disjointSourceRay,
  equalCollision,
  makeFrameGapScene,
  magnifiedDepthStep,
  independentFocalEdge,
  missingBorder,
  narrowSourceInterval,
  nearCollision,
  nearRigidSourceRay,
  offAxisTie,
  openSourceEdge,
  referenceDepthReprojection,
  rolledPlane,
  seededRollScenes,
  rotatedCollision,
  shiftedPrincipalPoints,
  sparsePlane,
  translatedAxialTie,
  translatedPixelBoundary,
  translatedPlane,
  translation,
  type DepthReprojectionScene
} from './depth-reprojection-reference';

const GUARD = 0x12345678;
const WORD_BYTES = 4;
const DEPTH_TOLERANCE_METERS = 1e-6;
type Format = 'float32' | 'uint32';

function createRig(device: Device, scene: DepthReprojectionScene) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function upload<ViewFormat extends Format>(
    name: string,
    format: ViewFormat,
    values: Float32Array | Uint32Array
  ) {
    const words = new Uint32Array(values.length + 2).fill(GUARD);
    words.set(new Uint32Array(values.buffer, values.byteOffset, values.length), 1);
    const buffer = device.createBuffer({
      data: words,
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffers.set(name, buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length: values.length, byteOffset: WORD_BYTES});
  }

  function getBuffer(name: string): Buffer {
    const buffer = buffers.get(name);
    if (!buffer) throw new Error(`Missing test buffer ${name}`);
    return buffer;
  }

  function optionalWords(name: string, values: Uint32Array | undefined) {
    return values && upload(name, 'uint32', values);
  }

  const {width, height} = scene.outputGrid ?? scene.grid;
  const length = width * height;
  const output: GPUDepthReprojectionOutput = {
    depth: upload('depth', 'float32', new Float32Array(length).fill(-77)),
    validity: upload('validity', 'uint32', new Uint32Array(length).fill(77)),
    age: upload('age', 'uint32', new Uint32Array(length).fill(77)),
    pixelStatus: upload('pixelStatus', 'uint32', new Uint32Array(length).fill(77)),
    propagatedFraction: upload('propagatedFraction', 'float32', new Float32Array(length).fill(-77)),
    status: {approximation: upload('approximation', 'uint32', Uint32Array.of(77))}
  };
  const rig = {
    write(name: string, values: Float32Array | Uint32Array) {
      getBuffer(name).write(values, WORD_BYTES);
    },
    async readPixel(index: number) {
      return [
        (await readUint32(getBuffer('pixelStatus')))[index + 1],
        (await readUint32(getBuffer('validity')))[index + 1],
        (await readFloat32(getBuffer('depth')))[index + 1]
      ];
    },
    async readOutputWords() {
      const names = [
        'depth',
        'validity',
        'age',
        'pixelStatus',
        'propagatedFraction',
        'approximation'
      ];
      return Promise.all(names.map(name => readUint32(getBuffer(name))));
    },
    async compare(
      expectedScene: DepthReprojectionScene,
      expected = referenceDepthReprojection(expectedScene)
    ) {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
      const depth = await readFloat32(getBuffer('depth'));
      for (const [index, targetDepth] of expected.depth.entries()) {
        const actual = depth[index + 1];
        if (Number.isNaN(targetDepth)) {
          expect(actual, `depth[${index}]`).toBeNaN();
        } else {
          expect(Number.isFinite(actual), `depth[${index}] is finite`).toBe(true);
          expect(Math.abs(actual - targetDepth), `depth[${index}]`).toBeLessThanOrEqual(
            DEPTH_TOLERANCE_METERS
          );
        }
      }
      for (const name of ['validity', 'age', 'pixelStatus'] as const) {
        const actual = await readUint32(getBuffer(name));
        expect(actual.slice(1, -1), name).toEqual(Array.from(expected[name]));
      }
      expect((await readFloat32(getBuffer('propagatedFraction'))).slice(1, -1)).toEqual(
        Array.from(expected.propagatedFraction)
      );
      expect(await readUint32(getBuffer('approximation'))).toEqual([GUARD, 1, GUARD]);
      for (const [name, buffer] of buffers) {
        const words = await readUint32(buffer);
        expect([words[0], words[words.length - 1]], `${name} guard words`).toEqual([GUARD, GUARD]);
      }
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers.values()) buffer.destroy();
      }
    }
  };
  try {
    graph.add(
      new GPUDepthReprojection({
        grid: scene.grid,
        outputGrid: scene.outputGrid,
        input: {
          id: 'previous',
          format: 'float32',
          storage: {kind: 'buffer', values: upload('previous', 'float32', scene.depth)},
          validity: optionalWords('previousValidity', scene.inputValidity)
        },
        previousToCurrent: upload('transform', 'float32', scene.transform),
        previousToCurrentValidity:
          scene.poseUsable === undefined
            ? undefined
            : upload('poseUsable', 'uint32', Uint32Array.of(Number(scene.poseUsable))),
        parameters: upload(
          'parameters',
          'float32',
          getGPUDepthReprojectionParameterValues(scene.parameters)
        ),
        previousAge: optionalWords('previousAge', scene.previousAge),
        frameGap: upload('frameGap', 'uint32', Uint32Array.of(scene.frameGap ?? 1)),
        fillRadius: scene.fillRadius,
        freshDepth: scene.freshDepth && {
          id: 'fresh',
          format: 'float32',
          storage: {kind: 'buffer', values: upload('fresh', 'float32', scene.freshDepth)},
          validity: optionalWords('freshValidity', scene.freshValidity)
        },
        output
      })
    );
  } catch (error) {
    rig.destroy();
    throw error;
  }
  return rig;
}

async function compareScenes(scenes: readonly DepthReprojectionScene[]) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scene of scenes) {
    const rig = createRig(device, scene);
    try {
      await rig.compare(scene);
    } finally {
      rig.destroy();
    }
  }
}

it('reprojects translated and rolled planes and resolves unequal and equal-depth collisions', async () => {
  const halfPixel = {
    grid: {width: 2, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(-1),
    depth: Float32Array.of(2, 2)
  };
  await compareScenes([
    translatedPlane(),
    rolledPlane(),
    shiftedPrincipalPoints(),
    nearCollision(),
    rotatedCollision(),
    equalCollision(),
    halfPixel,
    atPixelBoundary(0.5 - 2 ** -25),
    atPixelBoundary(0.5),
    atPixelBoundary(0.5 - 2 ** -27)
  ]);
}, 30_000);

it('splats to column two just below 2.5 and to column three at the exact tie', async () => {
  await compareScenes([translatedPixelBoundary(-0.5 - 2 ** -24), translatedPixelBoundary(-0.5)]);
});

it('uses integer-centre projection after adapting edge-origin camera inputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const centered = shiftedPrincipalPoints();
  // Different focal lengths make the two half-pixel offsets affect the projection independently.
  const scene = {
    ...centered,
    outputGrid: {width: 4, height: 3},
    parameters: {
      ...centered.parameters,
      current: {...centered.parameters.current, fx: 3, fy: 3}
    }
  };
  const rig = createRig(device, {
    ...scene,
    parameters: {
      previous: {...scene.parameters.previous, cx: 1.5, cy: 1.5},
      current: {...scene.parameters.current, cx: 0.5, cy: 0.5},
      pixelOrigin: 'pixel-edge'
    }
  });
  try {
    await rig.compare(scene);
  } finally {
    rig.destroy();
  }
});

it('marks bounded edge gaps and fills only ordinary holes using original splats', async () => {
  const step = depthStep();
  const overlap = {...step, depth: step.depth.slice()};
  // This foreground pixel splats into another source edge's gap. The splat must win.
  overlap.depth[7] = 1;
  await compareScenes([
    {...translatedPlane(), fillRadius: 1},
    missingBorder(),
    magnifiedDepthStep(),
    sparsePlane(),
    {...step, fillRadius: 4},
    {...step, grid: {width: 1, height: 12}, transform: translation(0, -4)},
    {...step, parameters: {...step.parameters, depthDiscontinuityThreshold: 3}},
    {...step, transform: translation(4)},
    clippedDepthStep(),
    depthStep(true),
    overlap
  ]);
}, 30_000);

it('clears edge evidence when the same graph replays from active gaps to an empty edge list', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...clippedDepthStep(), fillRadius: 2};
  const rig = createRig(device, scene);
  try {
    await rig.compare(scene);
    const closed = {...scene, parameters: {...scene.parameters, depthDiscontinuityThreshold: 3}};
    rig.write('parameters', getGPUDepthReprojectionParameterValues(closed.parameters));
    await rig.compare(closed);
    rig.write('parameters', getGPUDepthReprojectionParameterValues(scene.parameters));
    await rig.compare(scene);
  } finally {
    rig.destroy();
  }
});

it('publishes distinct depths, ages and pixel statuses through the operation factory', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = missingBorder();
  const result = await runOperationGraph(device, {
    inputs: {
      previousDepth: {format: 'float32', values: scene.depth},
      previousValidity: {format: 'uint32', values: Uint32Array.of(0, 1, 1)},
      previousAge: {format: 'uint32', values: Uint32Array.of(4, 8, 12)},
      frameGap: {format: 'uint32', values: Uint32Array.of(4)},
      pose: {format: 'float32', values: packGPUPoseRecord(scene.transform)},
      calibration: {
        format: 'float32',
        values: getGPUDepthReprojectionParameterValues(scene.parameters)
      }
    },
    operations: [
      new GPUDepthReprojectionOperation({
        grid: scene.grid,
        fillRadius: 1,
        input: {values: 'previousDepth', validity: 'previousValidity'},
        previousAge: 'previousAge',
        frameGap: 'frameGap',
        previousToCurrent: 'pose',
        parameters: 'calibration',
        output: {
          depth: 'depth',
          validity: 'validity',
          age: 'age',
          pixelStatus: 'pixelStatus',
          propagatedFraction: 'propagatedFraction',
          status: {approximation: 'approximation'}
        }
      })
    ],
    outputs: ['depth', 'validity', 'age', 'pixelStatus', 'propagatedFraction', 'approximation']
  });
  expect(result['depth']).toEqual(Float32Array.of(2, 2, 2));
  expect(result['validity']).toEqual(Uint32Array.of(1, 1, 1));
  expect(result['age']).toEqual(Uint32Array.of(12, 12, 16));
  expect(result['pixelStatus']).toEqual(Uint32Array.of(1, 0, 0));
  expect(result['propagatedFraction']).toEqual(Float32Array.of(1, 1, 1));
  expect(result['approximation']).toEqual(Uint32Array.of(1));
});

it('uses the submitted frame gap for direct and filled ages, even without a previous-age view', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeFrameGapScene();
  const rig = createRig(device, scene);
  try {
    await rig.compare(scene);
    for (const frameGap of [0xffffffff, 0, 1]) {
      rig.write('frameGap', Uint32Array.of(frameGap));
      await rig.compare({...scene, frameGap});
    }
  } finally {
    rig.destroy();
  }
  await compareScenes([{...scene, previousAge: undefined}]);
});

it('keeps fresh depth when pose rigidity or shared camera availability fails on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = makeFrameGapScene();
  const rig = createRig(device, scene);
  try {
    await rig.compare(scene);
    for (const transform of [REFLECTED_POSE, SHEARED_POSE, ROW_GRAM_ONLY_POSE, scene.transform]) {
      rig.write('transform', transform);
      await rig.compare({...scene, transform});
    }
    rig.write('poseUsable', Uint32Array.of(2));
    await rig.compare({...scene, poseUsable: false});
  } finally {
    rig.destroy();
  }
});

it('replays with fresh-depth overrides, invalid poses, moving intrinsics and cleared scratch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    ...translatedPlane(),
    poseUsable: true,
    freshDepth: Float32Array.of(8, 7, 5, NaN, Infinity, 0, -2, 12),
    freshValidity: Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 0),
    fillRadius: 1
  };
  const rig = createRig(device, scene);
  try {
    await rig.compare(scene);
    rig.write('poseUsable', Uint32Array.of(0));
    await rig.compare({...scene, poseUsable: false});

    const shifted = {
      ...scene,
      parameters: {
        ...scene.parameters,
        current: {...scene.parameters.current, cx: -1}
      },
      freshValidity: new Uint32Array(8)
    };
    rig.write('poseUsable', Uint32Array.of(1));
    rig.write('parameters', getGPUDepthReprojectionParameterValues(shifted.parameters));
    rig.write('freshValidity', shifted.freshValidity);
    await rig.compare(shifted);

    const behind = {...shifted, transform: translation(0, 0, -4)};
    rig.write('transform', behind.transform);
    await rig.compare(behind);

    rig.write('transform', shifted.transform);
    const invalidParameters = getGPUDepthReprojectionParameterValues(shifted.parameters);
    invalidParameters[4] = 0;
    rig.write('parameters', invalidParameters);
    await rig.compare({
      ...shifted,
      parameters: {
        ...shifted.parameters,
        current: {...shifted.parameters.current, fx: 0}
      }
    });

    const extremeParameters = getGPUDepthReprojectionParameterValues(shifted.parameters);
    extremeParameters[0] = 2 ** -126;
    rig.write('parameters', extremeParameters);
    await rig.compare({
      ...shifted,
      parameters: {
        ...shifted.parameters,
        previous: {...shifted.parameters.previous, fx: 2 ** -126}
      }
    });

    const invalidDepth = {
      ...shifted,
      depth: Float32Array.of(NaN, 2, Infinity, -1, 0, 2 ** -126, 2, 2)
    };
    rig.write('parameters', getGPUDepthReprojectionParameterValues(shifted.parameters));
    rig.write('previous', invalidDepth.depth);
    await rig.compare(invalidDepth);

    rig.write('previous', shifted.depth);
    await rig.compare(shifted);
  } finally {
    rig.destroy();
  }
});

it('keeps disjoint frustum intervals, the open edge, and an accepted near-rigid ray distinct', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [scene, pixels] of [
    [
      disjointSourceRay(),
      [
        [2, 0, 1, 4],
        [3, 3, 0, NaN]
      ]
    ],
    [
      openSourceEdge(),
      [
        [0, 0, 1, 4],
        [1, 3, 0, NaN]
      ]
    ],
    [nearRigidSourceRay(), [[513, 1, 0, NaN]]]
  ] as const) {
    const rig = createRig(device, scene);
    try {
      await rig.compare(scene);
      for (const [pixel, status, validity, depth] of pixels) {
        expect(await rig.readPixel(pixel)).toEqual([status, validity, depth]);
      }
    } finally {
      rig.destroy();
    }
  }
});

it('replays an off-axis splat below and at a half-pixel tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = offAxisTie(0.5 - 2 ** -25);
  const rig = createRig(device, scene);
  try {
    for (const [movement, winner] of [
      [scene.transform[3], 1],
      [0.5, 2]
    ] as const) {
      const next = offAxisTie(movement);
      rig.write('transform', next.transform);
      await rig.compare(next);
      for (let pixel = 0; pixel < 3; pixel++) {
        const result = await rig.readPixel(pixel);
        expect(result.slice(1)).toEqual(pixel === winner ? [1, 1] : [0, NaN]);
      }
    }
  } finally {
    rig.destroy();
  }
});

it('replays 24 seeded rectangular camera cases and reproduces every output bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = seededRollScenes();
  const [first] = cases;
  const rig = createRig(device, first.scene);
  try {
    let firstWords: Awaited<ReturnType<typeof rig.readOutputWords>> | undefined;
    for (const {scene, expected} of [...cases, first]) {
      rig.write('transform', scene.transform);
      rig.write('parameters', getGPUDepthReprojectionParameterValues(scene.parameters));
      rig.write('previousValidity', scene.inputValidity!);
      rig.write('previousAge', scene.previousAge!);
      rig.write('previous', scene.depth);
      rig.write('frameGap', Uint32Array.of(scene.frameGap!));
      await rig.compare(scene, expected);
      if (!firstWords) {
        firstWords = await rig.readOutputWords();
      }
    }
    expect(await rig.readOutputWords()).toEqual(firstWords);
  } finally {
    rig.destroy();
  }
}, 30_000);

it('writes the first and last columns of the largest supported camera axis', async () => {
  const depth = new Float32Array(4096).fill(NaN);
  depth[0] = 2;
  depth[4095] = 7;
  await compareScenes([
    {
      grid: {width: 4096, height: 1},
      depth,
      transform: translation(),
      parameters: UNIT_CAMERAS
    }
  ]);
});

it('keeps an exact open horizontal edge excluded as the vertical focal length changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device, independentFocalEdge(512));
  try {
    for (const verticalFocal of [512, 716.8]) {
      const scene = independentFocalEdge(verticalFocal);
      rig.write('parameters', getGPUDepthReprojectionParameterValues(scene.parameters));
      await rig.compare(scene);
      expect(await rig.readPixel(0)).toEqual([0, 1, 4]);
      expect(await rig.readPixel(3)).toEqual([3, 0, NaN]);
    }
  } finally {
    rig.destroy();
  }
});

it('preserves the below-half result when axial translation also contributes to the boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = createRig(device, translatedAxialTie(-0.25));
  try {
    for (const [horizontalTranslation, winner] of [
      [-0.25 - 2 ** -25, 0],
      [-0.25, 1],
      [-0.375, 0],
      [0, 1]
    ]) {
      const scene = translatedAxialTie(horizontalTranslation);
      rig.write('transform', scene.transform);
      await rig.compare(scene);
      for (let pixel = 0; pixel < 2; pixel++) {
        expect((await rig.readPixel(pixel)).slice(1)).toEqual(pixel === winner ? [1, 1] : [0, NaN]);
      }
    }
  } finally {
    rig.destroy();
  }
});

it('fills a narrow but nonempty translated interval with a representable witness depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = narrowSourceInterval();
  const rig = createRig(device, scene);
  try {
    await rig.compare(scene);
    expect(await rig.readPixel(4)).toEqual([0, 1, 2]);
    expect(await rig.readPixel(8)).toEqual([1, 1, 2]);
  } finally {
    rig.destroy();
  }
});
