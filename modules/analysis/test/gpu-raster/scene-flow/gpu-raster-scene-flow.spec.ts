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
import {GPURasterSceneFlow} from '../../../src/raster-analysis/optical-flow/scene-flow/gpu-raster-scene-flow';
import {GPURasterSceneFlowOperation} from '../../../src/raster-analysis/optical-flow/scene-flow/gpu-raster-scene-flow-operation';
import {
  getGPURasterSceneFlowParameterValues,
  GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH
} from '../../../src/raster-analysis/optical-flow/scene-flow/scene-flow-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeSceneFlowReference,
  createCorrectedCommonCentre,
  createDepthEdges,
  createExtremeSceneRay,
  createFourTapDepth,
  createMovingForeground,
  createNonfiniteFlows,
  createOffCentreSubpixelFlows,
  createRotatingCamera,
  createSmallSubpixelFlows,
  createTranslatingPlane,
  encodeSceneFlowCamera,
  type SceneFlowFixture
} from './scene-flow-reference';

const SENTINEL = 0x3f9e0419;
const ABSOLUTE_DISPLACEMENT_TOLERANCE = 2e-6;

function packScene(scene: SceneFlowFixture): Float32Array {
  const secondCamera = encodeSceneFlowCamera(scene.secondCamera);
  return getGPURasterSceneFlowParameterValues({
    firstCamera: encodeSceneFlowCamera(scene.firstCamera),
    secondCamera: {...secondCamera, viewMatrix: scene.secondViewMatrix ?? secondCamera.viewMatrix},
    maximumDepthDifference: scene.maximumDepthDifference
  });
}

function verifyDisplacement(actual: ArrayLike<number>, expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (const [word, displacement] of expected.entries()) {
    if (Number.isNaN(displacement)) {
      expect(actual[word], `word ${word}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[word]), `word ${word}`).toBe(true);
      expect(Math.abs(actual[word] - displacement), `word ${word}`).toBeLessThanOrEqual(
        ABSOLUTE_DISPLACEMENT_TOLERANCE
      );
    }
  }
}

function createCommandFixture(device: Device, scene: SceneFlowFixture, useCertificate: boolean) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const preserved: {buffer: Buffer; words: Uint32Array}[] = [];
  const pixelCount = scene.grid.width * scene.grid.height;
  const allocate = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = allocate(values.length + 2);
    const words = Uint32Array.of(
      SENTINEL,
      ...new Uint32Array(values.buffer, values.byteOffset, values.length),
      SENTINEL
    );
    buffer.write(words);
    preserved.push({buffer, words});
    return graph.createDataView(importGraphBuffer(graph, name, buffer, format).buffer, {
      format,
      byteOffset: 4,
      length: values.length
    });
  };
  const band = (name: string, values: Float32Array, validity?: Uint32Array) => ({
    id: name,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: input(name, values, 'float32')},
    validity: validity && input(`${name}-validity`, validity, 'uint32')
  });
  const displacement = allocate(3 * pixelCount + 2);
  displacement.write(new Uint32Array(3 * pixelCount + 2).fill(SENTINEL));
  const displacementView = graph.createDataView(
    importGraphBuffer(graph, 'displacement-buffer', displacement, 'float32').buffer,
    {format: 'float32x3', byteOffset: 4, length: pixelCount}
  );
  const validity = allocate(pixelCount);
  const complete = allocate(1);
  const approximation = allocate(1);
  const certificate = useCertificate ? allocate(1) : undefined;
  certificate?.write(Uint32Array.of(1));
  const parameters = new GPUParameterBuffer(device, {
    id: 'scene-flow-calibration',
    format: 'float32',
    length: GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH,
    values: packScene(scene)
  });
  let compiled: ReturnType<typeof graph.compile>;
  try {
    graph.add(new GPURasterSceneFlow({
      grid: scene.grid,
      firstDepth: band('first-depth', scene.firstDepth, scene.firstValidity),
      secondDepth: band('second-depth', scene.secondDepth, scene.secondValidity),
      flow: {
        u: input('horizontal', scene.horizontal, 'float32'),
        v: input('vertical', scene.vertical, 'float32')
      },
      mask: scene.mask && input('mask', scene.mask, 'uint32'),
      inputComplete: certificate && importGraphBuffer(graph, 'input-certificate', certificate, 'uint32'),
      parameters: parameters.importToGraph(graph),
      output: {
        displacement: displacementView,
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
        status: {
          complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
          approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
        }
      }
    }));
    compiled = graph.compile();
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
  return {
    certificate,
    parameters,
    async verify(expected: ReturnType<typeof computeSceneFlowReference>) {
      submitGraph(device, compiled);
      expect(await readUint32(complete)).toEqual([expected.complete]);
      expect(await readUint32(approximation)).toEqual([expected.approximation]);
      expect(await readUint32(validity)).toEqual(expected.validity);
      verifyDisplacement((await readFloat32(displacement)).slice(1, -1), expected.displacement);
      const words = await readUint32(displacement);
      expect([words[0], words[words.length - 1]]).toEqual([SENTINEL, SENTINEL]);
    },
    async verifyInputsPreserved() {
      for (const {buffer, words} of preserved) {
        expect(await readUint32(buffer)).toEqual(Array.from(words));
      }
    },
    destroy() {
      compiled.destroy();
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it.each([
  {name: 'translating plane and camera at a large shared origin', createScene: createTranslatingPlane},
  {name: 'moving foreground and newly occluded background', createScene: createMovingForeground},
  {name: 'rotating camera and unequal intrinsics', createScene: createRotatingCamera},
  {name: 'orthonormalization of a pose with a fixed centre', createScene: createCorrectedCommonCentre},
  {name: 'four unequally weighted depth taps', createScene: createFourTapDepth},
  {name: 'tiny signed flows at image edges and next to missing depth', createScene: createSmallSubpixelFlows},
  {name: 'tiny off-centre displacements', createScene: createOffCentreSubpixelFlows},
  {name: 'nonfinite flow with all depth and mask words valid', createScene: createNonfiniteFlows}
])('matches the analytic CPU reference for $name', async ({createScene}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createScene();
  const fixture = createCommandFixture(device, scene, false);
  try {
    await fixture.verify(computeSceneFlowReference(scene));
    await fixture.verifyInputsPreserved();
  } finally {
    fixture.destroy();
  }
});

it('replays depth edges after updating the maximum depth difference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createDepthEdges();
  const fixture = createCommandFixture(device, scene, false);
  try {
    await fixture.verify(computeSceneFlowReference(scene));
    const relaxed = {...scene, maximumDepthDifference: 4};
    fixture.parameters.write(packScene(relaxed));
    await fixture.verify(computeSceneFlowReference(relaxed));
    await fixture.verifyInputsPreserved();
  } finally {
    fixture.destroy();
  }
});

it('clears every output after each rejection of a fully usable frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createFourTapDepth();
  const accepted = computeSceneFlowReference(scene);
  const rejected = computeSceneFlowReference(scene, 0);
  const fixture = createCommandFixture(device, scene, true);
  try {
    expect(accepted.validity).toEqual([1, 1, 1, 1]);
    for (const certificate of [0, 2]) {
      fixture.certificate?.write(Uint32Array.of(1));
      await fixture.verify(accepted);
      fixture.certificate?.write(Uint32Array.of(certificate));
      await fixture.verify(rejected);
    }

    fixture.certificate?.write(Uint32Array.of(1));
    await fixture.verify(accepted);
    const invalid = packScene(scene);
    invalid[0] = 0; // Zero first focal length must reject the frame.
    fixture.parameters.write(invalid);
    await fixture.verify(rejected);

    fixture.parameters.write(packScene(scene));
    await fixture.verify(accepted);
  } finally {
    fixture.destroy();
  }
});

it('publishes unknown for a ray outside the numeric envelope and keeps the principal ray valid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createExtremeSceneRay();
  const fixture = createCommandFixture(device, scene, false);
  try {
    // Both mathematical displacements are zero, but the off-axis endpoint exceeds the GPU limit.
    const exact = computeSceneFlowReference(scene);
    expect(exact.displacement).toEqual([0, 0, 0, 0, 0, 0]);
    await fixture.verify({
      ...exact,
      displacement: [0, 0, 0, NaN, NaN, NaN],
      validity: [1, 0]
    });
    await fixture.verifyInputsPreserved();
  } finally {
    fixture.destroy();
  }
});

it('lowers the named graph operation and returns packed vectors and named status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createMovingForeground();
  const expected = computeSceneFlowReference(scene);
  const rows = await runOperationGraph(device, {
    inputs: {
      'first-depth': {format: 'float32', values: scene.firstDepth},
      'second-depth': {format: 'float32', values: scene.secondDepth},
      'horizontal': {format: 'float32', values: scene.horizontal},
      'vertical': {format: 'float32', values: scene.vertical},
      'mask-values': {format: 'uint32', values: scene.mask!},
      'camera-words': {format: 'float32', values: packScene(scene)}
    },
    operations: [new GPURasterSceneFlowOperation({
      grid: scene.grid,
      firstDepth: {values: 'first-depth'},
      secondDepth: {values: 'second-depth'},
      flow: {u: 'horizontal', v: 'vertical'},
      mask: 'mask-values',
      parameters: 'camera-words',
      output: {
        displacement: 'motion',
        validity: 'valid',
        status: {complete: 'complete-word', approximation: 'approximation-word'}
      }
    })],
    outputs: ['motion', 'valid', 'complete-word', 'approximation-word']
  });
  verifyDisplacement(rows['motion'], expected.displacement);
  expect(Array.from(rows['valid'])).toEqual(expected.validity);
  expect(Array.from(rows['complete-word'])).toEqual([expected.complete]);
  expect(Array.from(rows['approximation-word'])).toEqual([expected.approximation]);
});
