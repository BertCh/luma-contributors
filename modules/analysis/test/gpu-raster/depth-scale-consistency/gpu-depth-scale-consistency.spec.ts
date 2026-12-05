// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  invertPoseRecord,
  packGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUDepthScaleConsistency,
  getGPUDepthScaleConsistencyParameterValues,
  type GPUDepthScaleConsistencyProps
} from '../../../src/raster-analysis/depth-scale-consistency/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  CONDITIONING_AFFINE_FRAME,
  ESTIMATED_POSE,
  INVERSE_DEPTH_FRAMES,
  KNOWN_POSE,
  SCALED_ROTATION_POSE,
  SCALE_NOISE,
  UNBALANCED_AFFINE_FRAME,
  makeAffineFrame,
  makeScaleFrame,
  referenceDepthScale,
  referencePoseDrift,
  type DepthScaleReferenceFrame,
  type DepthScaleReferenceNoise
} from './depth-scale-consistency-reference';

const GUARD_WORD = 0x12345678;
const WORD_BYTES = 4;
type Format = 'float32' | 'uint32';

function makeRig(device: Device, frame: DepthScaleReferenceFrame, withDrift = false) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {format: Format; buffer: Buffer}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function bind<ViewFormat extends Format>(
    name: string,
    format: ViewFormat,
    data: Float32Array | Uint32Array
  ): GraphDataView<ViewFormat> {
    const words = new Uint32Array(data.length + 2).fill(GUARD_WORD);
    words.set(new Uint32Array(data.buffer, data.byteOffset, data.length), 1);
    const buffer = device.createBuffer({
      data: words,
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffers.set(name, {format, buffer});
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length: data.length, byteOffset: WORD_BYTES});
  }

  function getBuffer(name: string) {
    const value = buffers.get(name);
    if (!value) throw new Error(`Missing test buffer ${name}`);
    return value;
  }
  const floats = (name: string, data: ArrayLike<number>) =>
    bind(name, 'float32', Float32Array.from(data));
  const unsigned = (name: string, data: ArrayLike<number>) =>
    bind(name, 'uint32', Uint32Array.from(data));
  const scalar = (name: string, value = 99) => unsigned(name, [value]);
  const floatOutput = (name: string, length = 1) =>
    bind(name, 'float32', new Float32Array(length).fill(-99));
  const band = (
    name: string,
    values: GraphDataView<'float32'>,
    validity?: GraphDataView<'uint32'>
  ) => ({
    id: name,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values},
    validity
  });

  try {
    const output: GPUDepthScaleConsistencyProps['output'] = {
      depth: {
        ...band('corrected', floatOutput('corrected', frame.model.length)),
        validity: bind('corrected-validity', 'uint32', new Uint32Array(frame.model.length).fill(99))
      },
      scale: floatOutput('scale'),
      shift: floatOutput('shift'),
      variance: floatOutput('variance'),
      validity: scalar('usable'),
      inlierCount: scalar('inlier-count'),
      drift: withDrift
        ? {values: floatOutput('drift', 2), validity: scalar('drift-validity')}
        : undefined,
      status: {
        complete: scalar('complete'),
        inputIncomplete: scalar('input-incomplete'),
        invalidCount: scalar('invalid-count'),
        approximation: scalar('approximation')
      }
    };
    const referenceDepth = band(
      'metric',
      floats('metric', frame.metric),
      frame.referenceValidity ? unsigned('reference-validity', frame.referenceValidity) : undefined
    );
    const pixelRows = frame.pixelRows ? unsigned('pixel-rows', frame.pixelRows) : undefined;
    const reference = {
      depth: referenceDepth,
      weights: frame.weights ? unsigned('weights', frame.weights) : undefined,
      propagated:
        frame.propagated === undefined ? undefined : scalar('propagated', Number(frame.propagated)),
      status:
        frame.complete === undefined
          ? undefined
          : {complete: scalar('reference-complete', Number(frame.complete))}
    };
    const model = band(
      'model',
      floats('model', frame.model),
      frame.modelValidity ? unsigned('model-validity', frame.modelValidity) : undefined
    );
    graph.add(
      new GPUDepthScaleConsistency({
        grid: {width: frame.model.length, height: 1},
        ...(frame.depthRepresentation === 'inverse-depth' ? {inverseDepth: model} : {depth: model}),
        reference: frame.packedLandmarks
          ? {...reference, layout: 'landmarks', pixelRows: pixelRows!}
          : {...reference, layout: 'raster', pixelRows},
        estimateShift: frame.estimateShift,
        parameters: bind(
          'parameters',
          'float32',
          getGPUDepthScaleConsistencyParameterValues(SCALE_NOISE)
        ),
        state: bind('state', 'float32', new Float32Array(4)),
        estimatedWorldToCamera: withDrift
          ? {
              transform: floats('estimated-pose', packGPUPoseRecord(ESTIMATED_POSE)),
              validity: scalar('estimated-validity', 1)
            }
          : undefined,
        knownWorldToCamera: withDrift
          ? floats('known-pose', packGPUPoseRecord(KNOWN_POSE))
          : undefined,
        output
      })
    );
  } catch (error) {
    for (const {buffer} of buffers.values()) buffer.destroy();
    throw error;
  }

  return {
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    copyCorrectedToReference() {
      const source = getBuffer('corrected').buffer;
      const destination = getBuffer('metric').buffer;
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer({
        sourceBuffer: source,
        sourceOffset: WORD_BYTES,
        destinationBuffer: destination,
        destinationOffset: WORD_BYTES,
        size: source.byteLength - 2 * WORD_BYTES
      });
      device.submit(encoder.finish());
    },
    write(name: string, values: ArrayLike<number>) {
      const {format, buffer} = getBuffer(name);
      buffer.write(
        format === 'float32' ? Float32Array.from(values) : Uint32Array.from(values),
        WORD_BYTES
      );
    },
    async read(name: string) {
      const {format, buffer} = getBuffer(name);
      const values = format === 'float32' ? await readFloat32(buffer) : await readUint32(buffer);
      return values.slice(1, -1);
    },
    async expectGuards(...names: string[]) {
      for (const name of names) {
        const values = await readUint32(getBuffer(name).buffer);
        expect([values[0], values[values.length - 1]], name).toEqual([GUARD_WORD, GUARD_WORD]);
      }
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

type Rig = ReturnType<typeof makeRig>;
type ReferenceResult = ReturnType<typeof referenceDepthScale>;

function expectFloats(actual: readonly number[], expected: readonly number[], name: string) {
  expect(actual, name).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `${name}[${index}]`).toBeNaN();
    } else {
      expect(Math.abs(actual[index] - value), `${name}[${index}]`).toBeLessThanOrEqual(
        2e-5 * Math.max(1, Math.abs(value))
      );
    }
  }
}

async function expectScale(rig: Rig, result: ReferenceResult, driftValid = true) {
  for (const [name, values] of [
    ['scale', [result.scale]],
    ['shift', [result.shift]],
    ['variance', [result.variance]],
    ['corrected', result.depth]
  ] as const) {
    expectFloats(await rig.read(name), values, name);
  }
  for (const [name, value] of [
    ['usable', result.usable],
    ['inlier-count', result.inlierCount],
    ['invalid-count', result.invalidCount],
    ['input-incomplete', result.inputIncomplete],
    ['approximation', result.approximation],
    ['complete', driftValid ? result.complete : 0]
  ] as const) {
    expect(await rig.read(name), name).toEqual([value]);
  }
  expect(await rig.read('corrected-validity')).toEqual(result.validity);
}

it('persists weighted log-scale, predicts through lost support, and compares rigid camera paths', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = {...makeScaleFrame(), complete: 2};
  const rig = makeRig(device, frame, true);
  let previous: ReferenceResult['posterior'];
  function frameResult(
    next: DepthScaleReferenceFrame,
    noise: DepthScaleReferenceNoise = SCALE_NOISE
  ) {
    const result = referenceDepthScale(next, noise, previous);
    previous = result.posterior;
    return result;
  }
  try {
    rig.submit();
    await expectScale(rig, frameResult(frame));
    expect(await rig.read('state')).toEqual([0, 0, 0, 0]);
    expectFloats(await rig.read('drift'), referencePoseDrift(ESTIMATED_POSE, KNOWN_POSE), 'drift');
    expect(await rig.read('drift-validity')).toEqual([1]);

    // An estimated world-to-camera X translation of -1 means the camera is at world X +1.
    const cameraToWorld = [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0];
    rig.write('estimated-pose', KNOWN_POSE);
    rig.write('known-pose', packGPUPoseRecord(invertPoseRecord(cameraToWorld)));
    rig.submit();
    expect(await rig.read('drift-validity')).toEqual([1]);
    expectFloats(await rig.read('drift'), [0, 0], 'known world-to-camera translation');

    rig.write('reference-complete', [1]);
    const nearlyRigid = packGPUPoseRecord(SCALED_ROTATION_POSE);
    rig.write('estimated-pose', nearlyRigid);
    rig.write('known-pose', nearlyRigid);
    rig.submit();
    await expectScale(rig, frameResult({...frame, complete: true}));
    expect(await rig.read('drift-validity')).toEqual([1]);
    expectFloats(await rig.read('drift'), [0, 0], 'identical accepted poses');
    const changed = {...makeScaleFrame(8), complete: true};
    rig.write('metric', changed.metric);
    rig.submit();
    await expectScale(rig, frameResult(changed));

    const sparse = {...changed, weights: [1, 0, 0, 0, 0, 0, 0, 0]};
    rig.write('weights', sparse.weights);
    rig.submit();
    await expectScale(rig, frameResult(sparse));
    rig.write('reference-complete', [0]);
    rig.submit();
    await expectScale(rig, frameResult({...sparse, complete: false}));

    // A malformed certificate also withholds a supported measurement after initialization.
    rig.write('reference-complete', [2]);
    rig.write('weights', changed.weights!);
    rig.submit();
    await expectScale(rig, frameResult({...changed, complete: 2}));

    const saved = await rig.read('state');
    const invalidNoise = {...SCALE_NOISE, processNoise: NaN};
    rig.write('parameters', [NaN, 0.25, 0.05, 2, 1]);
    rig.write('reference-complete', [1]);
    rig.write('weights', changed.weights!);
    rig.submit();
    await expectScale(rig, frameResult(changed, invalidNoise));
    expect(await rig.read('state')).toEqual(saved);

    const newNoise = {...SCALE_NOISE, processNoise: 0, measurementNoise: 0.5};
    rig.write('parameters', getGPUDepthScaleConsistencyParameterValues(newNoise));
    rig.write('weights', changed.weights!);
    rig.write('reference-complete', [1]);
    rig.write('known-pose', new Float32Array(12));
    rig.submit();
    await expectScale(rig, frameResult(changed, newNoise), false);
    expect(await rig.read('drift-validity')).toEqual([0]);
    expectFloats(await rig.read('drift'), [NaN, NaN], 'invalid drift');
    await rig.expectGuards(
      'state',
      'corrected',
      'corrected-validity',
      'scale',
      'variance',
      'drift',
      'inlier-count'
    );
  } finally {
    rig.destroy();
  }
});

it('uses elapsed source frames for both propagated variance and the scale gain', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = {model: [1, 2, 4], metric: [2, 4, 8], complete: true, propagated: false};
  const changed = {...frame, metric: [8, 16, 32], propagated: true};
  const rig = makeRig(device, frame);
  try {
    for (const frameGap of [5, 6]) {
      const noise = {...SCALE_NOISE, processNoise: 0.02, frameGap};
      rig.write('state', [0, 0, 0, 0]);
      rig.write('metric', frame.metric);
      rig.write('propagated', [0]);
      rig.write('parameters', getGPUDepthScaleConsistencyParameterValues(noise));
      rig.submit();
      const seeded = referenceDepthScale(frame, noise);
      await expectScale(rig, seeded);

      rig.write('metric', changed.metric);
      rig.write('propagated', [1]);
      rig.submit();
      const expected = referenceDepthScale(changed, noise, seeded.posterior);
      await expectScale(rig, expected);
      const variance = frameGap === 5 ? 0.35 : 0.37;
      expect((await rig.read('variance'))[0]).toBeCloseTo(variance, 6);
      expect((await rig.read('scale'))[0]).toBeCloseTo(2 * 4 ** (variance / (variance + 0.25)), 5);

      const saved = await rig.read('state');
      rig.write('parameters', [0.02, 0.25, 0.05, 2, 0]);
      rig.submit();
      await expectScale(
        rig,
        referenceDepthScale(changed, {...noise, frameGap: 0}, expected.posterior)
      );
      expect(await rig.read('state')).toEqual(saved);
    }
  } finally {
    rig.destroy();
  }
});

it('refits shift using the weighted median among inliers at the smoothed slope', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const seed = makeAffineFrame();
  const changed = makeAffineFrame(true);
  const rig = makeRig(device, seed);
  try {
    const first = referenceDepthScale(seed, SCALE_NOISE);
    rig.submit();
    await expectScale(rig, first);
    const second = referenceDepthScale(changed, SCALE_NOISE, first.posterior);
    rig.write('metric', changed.metric);
    rig.submit();
    await expectScale(rig, second);
    // At this slope, both outlier residuals precede all inlier residuals. With all rows the
    // weighted median is 18 - 2*s; unweighted inliers give 22 - 3*s. Inlier weights select x=4.
    const smoothed = 4 ** (2 / 3);
    expect((await rig.read('shift'))[0]).toBeCloseTo(26 - 4 * smoothed, 4);
    expect((await rig.read('corrected'))[3]).toBeCloseTo(26, 3);

    // All well-formed pairs now have zero metric separation. Keep the old affine fit and
    // increase variance despite every individually usable sample having positive metric Z.
    const flat = {...changed, metric: changed.metric.map(() => 50)};
    rig.write('metric', flat.metric);
    rig.submit();
    await expectScale(rig, referenceDepthScale(flat, SCALE_NOISE, second.posterior));
    await rig.expectGuards('pixel-rows', 'state', 'shift', 'corrected');
  } finally {
    rig.destroy();
  }
});

it('finds the majority slope and withholds affine updates supported by one endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = UNBALANCED_AFFINE_FRAME;
  const rig = makeRig(device, frame);
  try {
    rig.submit();
    const result = referenceDepthScale(frame, SCALE_NOISE);
    await expectScale(rig, result);
    expect((await rig.read('scale'))[0]).toBeCloseTo(2, 4);
    expect((await rig.read('shift'))[0]).toBeCloseTo(3, 4);
    expect(await rig.read('inlier-count')).toEqual([7]);
    expectFloats(await rig.read('corrected'), [5, 5, 5, 7, 5, 5, 7, 7], 'axial fit');

    // The four remaining rows agree with scale 4, but only one row is at the deeper model value.
    const unsupported = {...frame, metric: [5, 5, 5, 9, 0, 0, 0, 0]};
    rig.write('metric', unsupported.metric);
    rig.submit();
    await expectScale(rig, referenceDepthScale(unsupported, SCALE_NOISE, result.posterior));
    expect(await rig.read('inlier-count')).toEqual([4]);
    expect(await rig.read('complete')).toEqual([0]);
    expect((await rig.read('scale'))[0]).toBeCloseTo(2, 4);
  } finally {
    rig.destroy();
  }
});

it('counts distinct raster pixels and requires affine support to survive removing a pixel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model = new Array<number>(33).fill(1);
  model[1] = 2;
  model[32] = 3;
  const frame = {
    model,
    metric: model.map(value => 2 * value + 3),
    pixelRows: [0, 0, 1, 1],
    estimateShift: true
  };
  const rig = makeRig(device, frame);
  try {
    // Two distinct pixels meet the inlier minimum, but still cannot certify an affine fit.
    rig.submit();
    await expectScale(rig, referenceDepthScale(frame, SCALE_NOISE));
    expect(await rig.read('inlier-count')).toEqual([2]);
    expect(await rig.read('state')).toEqual([0, 0, 0, 0]);

    // Pixel 32 sits in the second bitmap word. Pixels 0 and 1 must count again on replay.
    const supported = {...frame, pixelRows: [0, 1, 32, 32]};
    rig.write('pixel-rows', supported.pixelRows);
    rig.submit();
    await expectScale(rig, referenceDepthScale(supported, SCALE_NOISE));
    expect(await rig.read('inlier-count')).toEqual([3]);
    expect(await rig.read('complete')).toEqual([1]);
  } finally {
    rig.destroy();
  }

  const scaleOnly = {...frame, estimateShift: false, metric: model.map(value => 2 * value)};
  const scaleRig = makeRig(device, scaleOnly);
  try {
    const noise = {...SCALE_NOISE, minimumInlierCount: 3};
    scaleRig.write('parameters', getGPUDepthScaleConsistencyParameterValues(noise));
    scaleRig.submit();
    await expectScale(scaleRig, referenceDepthScale(scaleOnly, noise));
    expect(await scaleRig.read('inlier-count')).toEqual([2]);
    expect(await scaleRig.read('complete')).toEqual([0]);
  } finally {
    scaleRig.destroy();
  }
});

it('fits inverse-depth scale and shift and withholds depths at nonpositive denominators', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [index, frame] of INVERSE_DEPTH_FRAMES.entries()) {
    const rig = makeRig(device, frame);
    try {
      rig.submit();
      await expectScale(rig, referenceDepthScale(frame, SCALE_NOISE));
      expectFloats(
        await rig.read('corrected'),
        index === 0 ? [1, 2, 4] : [4, 2, 1, NaN, NaN],
        'reciprocal depth'
      );
      expect((await rig.read('shift'))[0]).toBeCloseTo(index === 0 ? 0 : 0.125, 5);
    } finally {
      rig.destroy();
    }
  }
});

it('withholds an affine fit with cancellation below the documented float32 limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = CONDITIONING_AFFINE_FRAME;
  const rig = makeRig(device, frame);
  const noise = {...SCALE_NOISE, minimumInlierCount: 3};
  try {
    rig.write('parameters', getGPUDepthScaleConsistencyParameterValues(noise));
    rig.submit();
    await expectScale(rig, referenceDepthScale(frame, noise));
    expect(await rig.read('inlier-count')).toEqual([2]);
    expect(await rig.read('corrected-validity')).toEqual([0, 0, 0]);
  } finally {
    rig.destroy();
  }
});

it('preserves absolute-scale variance through GPU identity reprojection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = {model: [1, 2, 4], metric: [2, 4, 8], complete: true, propagated: true};
  const rig = makeRig(device, frame);
  const noise = {...SCALE_NOISE, processNoise: 0};
  try {
    rig.write('parameters', getGPUDepthScaleConsistencyParameterValues(noise));
    rig.submit();
    await expectScale(rig, referenceDepthScale(frame, noise));
    expect(await rig.read('state')).toEqual([0, 0, 0, 0]);

    rig.write('propagated', [0]);
    rig.submit();
    let expected = referenceDepthScale({...frame, propagated: false}, noise);
    await expectScale(rig, expected);
    rig.write('propagated', [1]);
    for (const processNoise of [0, 0, 0.125]) {
      // With identity motion, reprojection copies the corrected values into the next reference.
      rig.copyCorrectedToReference();
      rig.write('parameters', getGPUDepthScaleConsistencyParameterValues({...noise, processNoise}));
      rig.submit();
      expected = referenceDepthScale(
        {...frame, metric: expected.depth},
        {...noise, processNoise},
        expected.posterior
      );
      await expectScale(rig, expected);
      expect(await rig.read('variance')).toEqual([0.25 + processNoise]);
    }
    rig.write('propagated', [0]);
    rig.write('parameters', getGPUDepthScaleConsistencyParameterValues(noise));
    rig.write('metric', frame.metric);
    rig.submit();
    await expectScale(
      rig,
      referenceDepthScale({...frame, propagated: false}, noise, expected.posterior)
    );
    expect((await rig.read('variance'))[0]).toBeCloseTo(0.15, 5);
  } finally {
    rig.destroy();
  }
});

it('indexes a full reference raster with nonmonotone rows, respecting masks and invalid weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = {
    model: [1, 2, 3, 4, 5, 6],
    metric: [2, 100, 6, 100, 10, 100],
    pixelRows: [4, 0, 2, 4, 0xffffffff],
    referenceValidity: [1, 1, 0, 1, 1, 1],
    weights: [4095, 1, 1, 4096, 4]
  };
  const rig = makeRig(device, frame);
  try {
    rig.submit();
    await expectScale(rig, referenceDepthScale(frame, SCALE_NOISE));
    expect(await rig.read('invalid-count')).toEqual([3]);
    expect((await rig.read('corrected'))[3]).toBeCloseTo(8, 4);
  } finally {
    rig.destroy();
  }
});

it('selects an exact half-weight tie on the lower score and a weighted rank past the first scan block', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const large = {
    model: new Array<number>(513).fill(1),
    metric: Array.from({length: 513}, (_, index) => [0.25, 1, 4][index % 3]),
    weights: Array.from({length: 513}, (_, index) => [3, 4, 8][index % 3])
  };
  const tie = {model: [1, 1, 1, 1], metric: [4, 1, 4, 1], weights: [2, 2, 2, 2]};
  for (const frame of [tie, large]) {
    const rig = makeRig(device, frame);
    try {
      rig.submit();
      await expectScale(rig, referenceDepthScale(frame, SCALE_NOISE));
      expect((await rig.read('scale'))[0]).toBeCloseTo(frame === tie ? 1 : 4, 4);
    } finally {
      rig.destroy();
    }
  }
});
