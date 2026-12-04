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
import {getGPURasterSceneFlowParameterValues} from '../../../src/raster-analysis/optical-flow/scene-flow/scene-flow-parameters';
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
  computeSceneFlowVisibilityReference,
  createAdjacentNormalDepths,
  createCorrectedCommonCentre,
  createDepthEdges,
  createExtremeSceneRay,
  createFourTapDepth,
  createMovingForeground,
  createNonfiniteFlows,
  createOffCentreSubpixelFlows,
  createPairedDepthScene,
  createRotatingCamera,
  createSmallSubpixelFlows,
  createStationaryDepth49,
  createTinyRightEdgeCrossing,
  createTranslatingPlane,
  createVisibilityToleranceBoundary,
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
    maximumDepthDifference: scene.maximumDepthDifference,
    visibilityDepthTolerance: scene.visibility?.tolerance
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
  const rowStatus = scene.visibility ? allocate(pixelCount + 2) : undefined;
  rowStatus?.write(new Uint32Array(pixelCount + 2).fill(SENTINEL));
  const complete = allocate(1);
  const approximation = allocate(1);
  const certificate = useCertificate ? allocate(1) : undefined;
  certificate?.write(Uint32Array.of(1));
  const parameterValues = packScene(scene);
  const parameters = new GPUParameterBuffer(device, {
    id: 'scene-flow-calibration',
    format: 'float32',
    length: parameterValues.length,
    values: parameterValues
  });
  let compiled: ReturnType<typeof graph.compile>;
  try {
    graph.add(
      new GPURasterSceneFlow({
        grid: scene.grid,
        firstDepth: band('first-depth', scene.firstDepth, scene.firstValidity),
        secondDepth: band('second-depth', scene.secondDepth, scene.secondValidity),
        predictedSecondDepth:
          scene.visibility &&
          band(
            'predicted-second-depth',
            scene.visibility.predictedSecondDepth,
            scene.visibility.predictedValidity
          ),
        flow: {
          u: input('horizontal', scene.horizontal, 'float32'),
          v: input('vertical', scene.vertical, 'float32')
        },
        mask: scene.mask && input('mask', scene.mask, 'uint32'),
        inputComplete:
          certificate && importGraphBuffer(graph, 'input-certificate', certificate, 'uint32'),
        parameters: parameters.importToGraph(graph),
        output: {
          displacement: displacementView,
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          rowStatus:
            rowStatus &&
            graph.createDataView(
              importGraphBuffer(graph, 'row-status', rowStatus, 'uint32').buffer,
              {format: 'uint32', byteOffset: 4, length: pixelCount}
            ),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
          }
        }
      })
    );
    compiled = graph.compile();
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
  return {
    certificate,
    parameters,
    async verify(expected: ReturnType<typeof computeSceneFlowReference> & {rowStatus?: number[]}) {
      submitGraph(device, compiled);
      expect(await readUint32(complete)).toEqual([expected.complete]);
      expect(await readUint32(approximation)).toEqual([expected.approximation]);
      expect(await readUint32(validity)).toEqual(expected.validity);
      verifyDisplacement((await readFloat32(displacement)).slice(1, -1), expected.displacement);
      const words = await readUint32(displacement);
      expect([words[0], words[words.length - 1]]).toEqual([SENTINEL, SENTINEL]);
      if (rowStatus) {
        const statusWords = await readUint32(rowStatus);
        expect(statusWords.slice(1, -1)).toEqual(expected.rowStatus);
        expect([statusWords[0], statusWords[statusWords.length - 1]]).toEqual([SENTINEL, SENTINEL]);
      }
      return words.slice(1, -1);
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
  {
    name: 'translating plane and camera at a large shared origin',
    createScene: createTranslatingPlane
  },
  {name: 'moving foreground and newly occluded background', createScene: createMovingForeground},
  {name: 'rotating camera and unequal intrinsics', createScene: createRotatingCamera},
  {
    name: 'orthonormalization of a pose with a fixed centre',
    createScene: createCorrectedCommonCentre
  },
  {name: 'four unequally weighted depth taps', createScene: createFourTapDepth},
  {
    name: 'tiny signed flows at image edges and next to missing depth',
    createScene: createSmallSubpixelFlows
  },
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

it('classifies the two depth layers and preserves common displacement words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createPairedDepthScene();
  const callerMaskScene = {...scene, visibility: undefined};
  const paired = createCommandFixture(device, scene, true);
  try {
    const masked = createCommandFixture(device, callerMaskScene, false);
    try {
      const expected = computeSceneFlowVisibilityReference(scene);
      const maskExpected = computeSceneFlowReference(callerMaskScene);
      const maskWords = await masked.verify(maskExpected);
      const verifyPair = async (frame: typeof scene) => {
        const reference = computeSceneFlowVisibilityReference(frame);
        const pairedWords = await paired.verify(reference);
        for (const [pixel, valid] of reference.validity.entries()) {
          if (valid && maskExpected.validity[pixel]) {
            const offset = pixel * 3;
            expect(pairedWords.slice(offset, offset + 3)).toEqual(
              maskWords.slice(offset, offset + 3)
            );
          }
        }
      };
      await verifyPair(scene);
      const strict = {...scene, visibility: {...scene.visibility, tolerance: 0}};
      paired.parameters.write(packScene(strict));
      await verifyPair(strict);
      const relaxed = {...scene, visibility: {...scene.visibility, tolerance: 6}};
      paired.parameters.write(packScene(relaxed));
      await verifyPair(relaxed);
      const edge = {...scene, maximumDepthDifference: 2};
      paired.parameters.write(packScene(edge));
      await paired.verify(computeSceneFlowVisibilityReference(edge));

      const rejected = computeSceneFlowVisibilityReference(scene, 0);
      for (const invalidTolerance of [-1, 2 ** -149]) {
        const invalid = packScene(scene);
        invalid[invalid.length - 1] = invalidTolerance;
        paired.parameters.write(invalid);
        await paired.verify(rejected);
      }
      paired.parameters.write(packScene(scene));
      paired.certificate?.write(Uint32Array.of(0));
      await paired.verify(rejected);
      paired.certificate?.write(Uint32Array.of(1));
      await paired.verify(expected);
      await paired.verifyInputsPreserved();
      await masked.verifyInputsPreserved();
    } finally {
      masked.destroy();
    }
  } finally {
    paired.destroy();
  }
});

it.each([
  {name: 'the metre-scale tolerance boundary', createScene: createVisibilityToleranceBoundary},
  {name: 'the 49 m exact-centre observation', createScene: createStationaryDepth49},
  {name: 'a tiny crossing past the right edge', createScene: createTinyRightEdgeCrossing},
  {name: 'adjacent normal depths at zero tolerance', createScene: createAdjacentNormalDepths}
])('matches the hand-checked visibility oracle for $name', async ({createScene}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = createScene();
  const fixture = createCommandFixture(device, scene, false);
  try {
    await fixture.verify(computeSceneFlowVisibilityReference(scene));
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
      horizontal: {format: 'float32', values: scene.horizontal},
      vertical: {format: 'float32', values: scene.vertical},
      'mask-values': {format: 'uint32', values: scene.mask!},
      'camera-words': {format: 'float32', values: packScene(scene)}
    },
    operations: [
      new GPURasterSceneFlowOperation({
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
      })
    ],
    outputs: ['motion', 'valid', 'complete-word', 'approximation-word']
  });
  verifyDisplacement(rows['motion'], expected.displacement);
  expect(Array.from(rows['valid'])).toEqual(expected.validity);
  expect(Array.from(rows['complete-word'])).toEqual([expected.complete]);
  expect(Array.from(rows['approximation-word'])).toEqual([expected.approximation]);
});

it('lowers the paired-depth ports through the named graph operation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fullScene = createPairedDepthScene();
  const stationaryPixel = 3;
  const predictedValidity = fullScene.visibility.predictedValidity!.slice();
  predictedValidity[stationaryPixel] = 0;
  const scene = {
    ...fullScene,
    firstValidity: undefined,
    secondValidity: undefined,
    mask: undefined,
    visibility: {...fullScene.visibility, predictedValidity}
  };
  const expected = computeSceneFlowVisibilityReference(scene);
  const rows = await runOperationGraph(device, {
    inputs: {
      'first-depth': {format: 'float32', values: scene.firstDepth},
      'second-depth': {format: 'float32', values: scene.secondDepth},
      'predicted-depth': {format: 'float32', values: scene.visibility.predictedSecondDepth},
      'predicted-validity': {format: 'uint32', values: predictedValidity},
      horizontal: {format: 'float32', values: scene.horizontal},
      vertical: {format: 'float32', values: scene.vertical},
      calibration: {format: 'float32', values: packScene(scene)}
    },
    operations: [
      new GPURasterSceneFlowOperation({
        grid: scene.grid,
        firstDepth: {values: 'first-depth'},
        secondDepth: {values: 'second-depth'},
        predictedSecondDepth: {values: 'predicted-depth', validity: 'predicted-validity'},
        flow: {u: 'horizontal', v: 'vertical'},
        parameters: 'calibration',
        output: {
          displacement: 'motion',
          validity: 'valid',
          rowStatus: 'row-status',
          status: {complete: 'complete-word', approximation: 'approximation-word'}
        }
      })
    ],
    outputs: ['motion', 'valid', 'row-status', 'complete-word', 'approximation-word']
  });
  verifyDisplacement(rows['motion'], expected.displacement);
  expect(Array.from(rows['valid'])).toEqual(expected.validity);
  expect(Array.from(rows['row-status'])).toEqual(expected.rowStatus);
  expect(Array.from(rows['complete-word'])).toEqual([expected.complete]);
  expect(Array.from(rows['approximation-word'])).toEqual([expected.approximation]);
  expect(rows['row-status'][stationaryPixel]).toBe(0); // Unobserved.
  expect(rows['valid'][stationaryPixel]).toBe(0);
  const motionOffset = stationaryPixel * 3;
  expect(Array.from(rows['motion'].slice(motionOffset, motionOffset + 3))).toEqual([NaN, NaN, NaN]);
});
