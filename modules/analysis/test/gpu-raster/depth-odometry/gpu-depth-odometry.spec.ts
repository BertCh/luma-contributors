// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUDepthOdometry,
  type GPUDepthOdometryFrame,
  type GPUDepthOdometryOutput,
  type GPUDepthOdometryPose
} from '../../../src/raster-analysis/image-feature-match/depth-odometry/gpu-depth-odometry';
import {getGPUDepthOdometryParameterValues} from '../../../src/raster-analysis/image-feature-match/depth-odometry/depth-odometry-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  composeReferencePoses,
  FIXTURE_INLIER_RADIUS,
  IDENTITY_CAMERA,
  invertReferencePose,
  makeDepthOdometryScene,
  makeNearestDepthBoundaryScene,
  makeScaledTetrahedronScene,
  makeShallowDepthOdometryScene,
  makeUnpairedInlierScene,
  ODOMETRY_FIXTURE_HEIGHT,
  ODOMETRY_FIXTURE_WIDTH,
  referenceDepthOdometry,
  ROLLED_CAMERA,
  ROTATED_CAMERA,
  TRANSLATED_CAMERA,
  type DepthOdometryScene
} from './depth-odometry-reference';

type Format = 'float32' | 'uint32';
const GUARD = 0x12345678;
const BYTES_PER_WORD = 4;

function makeOdometryRig(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; format: Format; expectedWords: Uint32Array}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function upload<ViewFormat extends Format>(
    name: string,
    format: ViewFormat,
    values: Float32Array | Uint32Array
  ): GraphDataView<ViewFormat> {
    const words = new Uint32Array(values.length + 2).fill(GUARD);
    // Copy bits, including the NaN payload in the input depth image.
    words.set(new Uint32Array(values.buffer, values.byteOffset, values.length), 1);
    const buffer = device.createBuffer({
      data: words,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.set(name, {buffer, format, expectedWords: words});
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {
      format,
      length: values.length,
      byteOffset: BYTES_PER_WORD
    });
  }

  function getBuffer(name: string) {
    const value = buffers.get(name);
    if (!value) throw new Error(`Missing test buffer ${name}`);
    return value;
  }

  return {
    graph,
    upload,
    write(name: string, values: Float32Array | Uint32Array) {
      getBuffer(name).buffer.write(values, BYTES_PER_WORD);
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    async read(name: string) {
      const {buffer, format} = getBuffer(name);
      const values = format === 'float32' ? await readFloat32(buffer) : await readUint32(buffer);
      return values.slice(1, -1);
    },
    async expectUnchanged(name: string) {
      const {buffer, expectedWords} = getBuffer(name);
      expect(await readUint32(buffer), name).toEqual(Array.from(expectedWords));
    },
    async expectGuardWords(name: string) {
      const {buffer} = getBuffer(name);
      const values = await readUint32(buffer);
      expect([values[0], values[values.length - 1]], name).toEqual([GUARD, GUARD]);
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const {buffer} of buffers.values()) buffer.destroy();
      }
    }
  };
}

type Rig = ReturnType<typeof makeOdometryRig>;

function addOdometry(
  rig: Rig,
  id: string,
  scene: DepthOdometryScene,
  pathOptions: {previousPose?: GPUDepthOdometryPose; knownPose?: readonly number[]} = {}
): GPUDepthOdometryOutput {
  const upload = <ViewFormat extends Format>(
    name: string,
    format: ViewFormat,
    values: Float32Array | Uint32Array
  ) => rig.upload(`${id}-${name}`, format, values);
  const frame = (side: 'first' | 'second'): GPUDepthOdometryFrame => ({
    grid: {width: ODOMETRY_FIXTURE_WIDTH, height: ODOMETRY_FIXTURE_HEIGHT},
    coordinates: upload(`${side}-coordinates`, 'float32', scene[side].coordinates),
    depth: {
      id: `${side}-depth`,
      format: 'float32',
      storage: {kind: 'buffer', values: upload(`${side}-depth`, 'float32', scene[side].depth)},
      validity: upload(`${side}-depth-validity`, 'uint32', scene[side].validity)
    }
  });
  const scalar = (name: string, value = 33) => upload(name, 'uint32', Uint32Array.of(value));
  const floats = (name: string, length: number) =>
    upload(name, 'float32', new Float32Array(length));
  const output: GPUDepthOdometryOutput = {
    relativeTransform: floats('relative', 12),
    validity: scalar('validity'),
    inlierCount: scalar('inliers'),
    path: {transform: floats('path', 12), validity: scalar('path-validity')},
    drift: pathOptions.knownPose
      ? {values: floats('drift', 2), validity: scalar('drift-validity')}
      : undefined,
    status: {
      complete: scalar('complete'),
      invalidCount: scalar('invalid-count'),
      inputIncomplete: scalar('input-incomplete'),
      approximation: scalar('approximation')
    }
  };
  rig.graph.add(
    new GPUDepthOdometry({
      id,
      first: frame('first'),
      second: frame('second'),
      matches: {
        leftRows: upload('left-rows', 'uint32', scene.leftRows),
        rightRows: upload('right-rows', 'uint32', scene.rightRows),
        status: {
          count: scalar('match-count', scene.count),
          requiredCount: scalar('required-count', scene.count),
          overflow: scalar('match-overflow', 0),
          candidateOverflow: scalar('candidate-overflow', 0),
          complete: scalar('matches-complete', 1)
        }
      },
      parameters: upload(
        'parameters',
        'float32',
        getGPUDepthOdometryParameterValues({
          first: scene.first.intrinsics,
          second: scene.second.intrinsics,
          inlierRadius: FIXTURE_INLIER_RADIUS
        })
      ),
      previousPose: pathOptions.previousPose,
      knownPose: pathOptions.knownPose
        ? upload('known', 'float32', Float32Array.from(pathOptions.knownPose))
        : undefined,
      output
    })
  );
  return output;
}

function expectClose(actual: readonly number[], expected: readonly number[], tolerance = 2e-4) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `component ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `component ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

async function expectRelative(rig: Rig, id: string, scene: DepthOdometryScene) {
  const reference = referenceDepthOdometry(scene);
  expectClose(await rig.read(`${id}-relative`), reference.relativeTransform);
  expect(await rig.read(`${id}-validity`)).toEqual([Number(reference.valid)]);
  expect(await rig.read(`${id}-inliers`)).toEqual([reference.inlierCount]);
  expect(await rig.read(`${id}-invalid-count`)).toEqual([reference.invalidCount]);
  expect(await rig.read(`${id}-approximation`)).toEqual([Number(reference.valid)]);
  expect(await rig.read(`${id}-input-incomplete`)).toEqual([0]);
}

it('fits translated and rotated cameras and measures drift after composition on the GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const first = makeDepthOdometryScene(TRANSLATED_CAMERA, 'clean');
  const second = makeDepthOdometryScene(ROTATED_CAMERA, 'contaminated');
  const firstPath = first.relative;
  const expectedPath = composeReferencePoses(second.relative, firstPath);
  const knownPose = invertReferencePose([1, 0, 0, 0.5, 0, 1, 0, -0.25, 0, 0, 1, -1]);
  try {
    const firstOutput = addOdometry(rig, 'translated', first);
    addOdometry(rig, 'rotated', second, {previousPose: firstOutput.path, knownPose});
    rig.submit();
    await expectRelative(rig, 'translated', first);
    await expectRelative(rig, 'rotated', second);
    expectClose(await rig.read('translated-path'), firstPath);
    expectClose(await rig.read('rotated-path'), expectedPath);
    expectClose(await rig.read('rotated-drift'), [1.25, Math.PI / 2]);
    for (const name of [
      'translated-complete',
      'rotated-path-validity',
      'rotated-drift-validity',
      'rotated-complete'
    ]) {
      expect(await rig.read(name), name).toEqual([1]);
    }
    for (const name of [
      'left-rows',
      'right-rows',
      'first-depth',
      'second-depth',
      'first-depth-validity',
      'second-depth-validity'
    ]) {
      await rig.expectUnchanged(`rotated-${name}`);
    }
    await rig.expectGuardWords('rotated-relative');
    await rig.expectGuardWords('rotated-drift');

    rig.write('rotated-known', Float32Array.from(expectedPath));
    rig.submit();
    expectClose(await rig.read('rotated-drift'), [0, 0]);

    async function expectMatchLoss() {
      rig.submit();
      expect(await rig.read('rotated-input-incomplete')).toEqual([1]);
      for (const field of [
        'validity',
        'inliers',
        'invalid-count',
        'path-validity',
        'drift-validity',
        'complete',
        'approximation'
      ]) {
        expect(await rig.read(`rotated-${field}`), field).toEqual([0]);
      }
      expectClose(await rig.read('rotated-relative'), new Array<number>(12).fill(NaN));
      expectClose(await rig.read('rotated-path'), new Array<number>(12).fill(NaN));
      expectClose(await rig.read('rotated-drift'), [NaN, NaN]);
    }

    // Each supplied loss word independently withholds the result after successful submissions.
    for (const [name, invalid, original] of [
      ['matches-complete', 0, 1],
      ['match-overflow', 1, 0],
      ['candidate-overflow', 1, 0],
      ['required-count', second.count + 1, second.count]
    ] as const) {
      rig.write(`rotated-${name}`, Uint32Array.of(invalid));
      await expectMatchLoss();
      rig.write(`rotated-${name}`, Uint32Array.of(original));
    }
    // Both counts agree. Only the capacity guard can flag this list.
    const oversizedCount = Uint32Array.of(second.leftRows.length + 1);
    rig.write('rotated-match-count', oversizedCount);
    rig.write('rotated-required-count', oversizedCount);
    await expectMatchLoss();
    rig.write('rotated-match-count', Uint32Array.of(second.count));
    rig.write('rotated-required-count', Uint32Array.of(second.count));

    // Recover the local estimate even with an unusable prior path.
    rig.write('translated-matches-complete', Uint32Array.of(0));
    rig.submit();
    await expectRelative(rig, 'rotated', second);
    expect(await rig.read('rotated-path-validity')).toEqual([0]);
    expect(await rig.read('rotated-drift-validity')).toEqual([0]);
    expect(await rig.read('rotated-complete')).toEqual([0]);

    rig.write('translated-matches-complete', Uint32Array.of(1));
    rig.submit();
    expect(await rig.read('rotated-complete')).toEqual([1]);
    expectClose(await rig.read('rotated-drift'), [0, 0]);

    rig.write('rotated-known', new Float32Array(12));
    rig.submit();
    expect(await rig.read('rotated-path-validity')).toEqual([1]);
    expect(await rig.read('rotated-drift-validity')).toEqual([0]);
    expect(await rig.read('rotated-complete')).toEqual([0]);
    expectClose(await rig.read('rotated-drift'), [NaN, NaN]);
  } finally {
    rig.destroy();
  }
});

it('withholds a slanted planar fit despite positive varying depths and exact residuals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const planar = makeDepthOdometryScene(ROTATED_CAMERA, 'planar');
  try {
    addOdometry(rig, 'planar', planar);
    rig.submit();
    await expectRelative(rig, 'planar', planar);
    expect(await rig.read('planar-path-validity')).toEqual([0]);
    expect(await rig.read('planar-complete')).toEqual([0]);
    expectClose(await rig.read('planar-path'), new Array<number>(12).fill(NaN));
  } finally {
    rig.destroy();
  }
});

it('uses the same shallow-support cutoff before and after camera roll', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const frames = [
    ['identity', IDENTITY_CAMERA],
    ['rolled', ROLLED_CAMERA]
  ] as const;
  try {
    for (const [name, relative] of frames) {
      // The spectral ratios are 1, 1 and weakVariance. After Frobenius normalization,
      // 5e-6 gives about 1.77e-6 and 2e-5 gives about 7.07e-6 for either camera.
      addOdometry(rig, `${name}-weak`, makeShallowDepthOdometryScene(relative, 5e-6));
      addOdometry(rig, `${name}-strong`, makeShallowDepthOdometryScene(relative, 2e-5));
    }
    rig.submit();
    for (const [name, relative] of frames) {
      expect(await rig.read(`${name}-weak-invalid-count`)).toEqual([0]);
      expect(await rig.read(`${name}-weak-validity`)).toEqual([0]);
      expect(await rig.read(`${name}-weak-inliers`)).toEqual([0]);
      expectClose(await rig.read(`${name}-weak-relative`), new Array<number>(12).fill(NaN));
      expect(await rig.read(`${name}-strong-validity`)).toEqual([1]);
      expect(await rig.read(`${name}-strong-inliers`)).toEqual([4]);
      expectClose(await rig.read(`${name}-strong-relative`), relative);
    }
  } finally {
    rig.destroy();
  }
});

it('projects an accepted near-rigid prior before composing a rolled camera path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const relative = [...ROLLED_CAMERA];
  relative[3] = 0.5;
  relative[7] = -0.25;
  const scene = makeDepthOdometryScene(relative, 'clean');
  const expectedPath = relative;
  try {
    // The symmetric positive definite prior has identity as its polar rotation.
    const previousPose = {
      transform: rig.upload(
        'prior-transform',
        'float32',
        Float32Array.of(1.0004, 0.0004, 0, 0, 0.0004, 1.0004, 0, 0, 0, 0, 1, 0)
      ),
      validity: rig.upload('prior-validity', 'uint32', Uint32Array.of(1))
    };
    addOdometry(rig, 'projected', scene, {previousPose, knownPose: expectedPath});
    rig.submit();
    await expectRelative(rig, 'projected', scene);
    expect(await rig.read('projected-path-validity')).toEqual([1]);
    expect(await rig.read('projected-drift-validity')).toEqual([1]);
    expect(await rig.read('projected-complete')).toEqual([1]);
    expectClose(await rig.read('projected-path'), expectedPath, 1e-5);
    expectClose(await rig.read('projected-drift'), [0, 0], 1e-5);
    await rig.expectUnchanged('prior-transform');
  } finally {
    rig.destroy();
  }
});

it('samples the correct depth immediately below, at and above a half-pixel boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const cases = [
    ['below', makeNearestDepthBoundaryScene(0.5 - 2 ** -25)],
    ['tie', makeNearestDepthBoundaryScene(0.5)],
    ['above', makeNearestDepthBoundaryScene(0.5 + 2 ** -24)]
  ] as const;
  try {
    for (const [id, scene] of cases) addOdometry(rig, id, scene);
    rig.submit();
    for (const [id, scene] of cases) {
      await expectRelative(rig, id, scene);
      expect(await rig.read(`${id}-inliers`)).toEqual([5]);
    }
  } finally {
    rig.destroy();
  }
});

it('ignores live-looking tail rows, retains the unpaired inlier and publishes the post-refit count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const prefix = makeDepthOdometryScene(IDENTITY_CAMERA, 'clean');
  const unpaired = makeUnpairedInlierScene();
  const refit = makeDepthOdometryScene(IDENTITY_CAMERA, 'refit');
  try {
    addOdometry(rig, 'prefix', prefix);
    addOdometry(rig, 'unpaired', unpaired);
    addOdometry(rig, 'refit', refit);
    rig.submit();
    await expectRelative(rig, 'prefix', prefix);
    await expectRelative(rig, 'unpaired', unpaired);
    await expectRelative(rig, 'refit', refit);
    expect(await rig.read('prefix-inliers')).toEqual([8]);
    expect(await rig.read('unpaired-inliers')).toEqual([4]);
    expect(await rig.read('refit-inliers')).toEqual([9]);
  } finally {
    rig.destroy();
  }
});

it('withholds microscopic support below the documented covariance floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeOdometryRig(device);
  const supported = makeScaledTetrahedronScene(1e-7);
  try {
    addOdometry(rig, 'supported', supported);
    addOdometry(rig, 'below-floor', makeScaledTetrahedronScene(1e-10));
    addOdometry(rig, 'underflow', makeScaledTetrahedronScene(1e-24));
    rig.submit();
    await expectRelative(rig, 'supported', supported);
    for (const id of ['below-floor', 'underflow']) {
      expect(await rig.read(`${id}-invalid-count`)).toEqual([0]);
      expect(await rig.read(`${id}-input-incomplete`)).toEqual([0]);
      expect(await rig.read(`${id}-validity`)).toEqual([0]);
      expect(await rig.read(`${id}-inliers`)).toEqual([0]);
      expectClose(await rig.read(`${id}-relative`), new Array<number>(12).fill(NaN));
    }
  } finally {
    rig.destroy();
  }
});
