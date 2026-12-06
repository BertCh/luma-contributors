// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createGPUQueryScene} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-spatial-query-scene';
import type {GPUQueryView} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scene-ports';
import {readMolmoGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import {
  GPUCrossViewPointQuery,
  getGPUCrossViewPointQueryParameterValues
} from '../../../src/raster-analysis/cross-view-point-query/index';
import {
  GPUDepthReprojection,
  getGPUDepthReprojectionParameterValues
} from '../../../src/raster-analysis/depth-reprojection/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it('passes fresh and propagated B depth through cross-view classification to locateInView', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers: Buffer[] = [];
  const input = (data: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return buffer;
  };
  const output = (wordCount: number) => {
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    return buffer;
  };
  try {
    const grid = {width: 3, height: 1};
    const intrinsics = {fx: 2, fy: 2, cx: 0, cy: 0};
    const calibration = getGPUCrossViewPointQueryParameterValues({
      first: intrinsics,
      second: intrinsics,
      relativeDepthTolerance: 0
    });
    const crossParameters = input(calibration);
    const crossPose = input(packGPUPoseRecord([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]));
    const previousToCurrent = input(packGPUPoseRecord([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0]));
    const frameGap = input(Uint32Array.of(2));
    const reprojectionParameters = input(
      getGPUDepthReprojectionParameterValues({
        previous: intrinsics,
        current: intrinsics
      })
    );
    const depthA = input(Float32Array.of(3, 3, 3));
    const previousDepth = input(Float32Array.of(2, NaN, NaN));
    const freshDepth = input(Float32Array.of(2, NaN, NaN));
    const reprojectedDepth = output(3);
    const reprojectedValidity = output(3);
    const provenance = output(3);
    const age = output(3);
    const pixelStatus = output(3);
    const pixels = output(2);
    const lines = output(3);
    const rowStatus = output(1);
    const complete = output(1);
    const approximation = output(1);
    const views = new Map<string, GPUQueryView>([
      ['a', {media: {...grid, kind: 'image', mediaIndex: 0}, metricFrame: 'camera metres'}],
      ['b', {media: {...grid, kind: 'image', mediaIndex: 1}, metricFrame: 'camera metres'}]
    ]);
    const createScene = (excludePropagatedDepth: boolean, useSecondDepth = true) =>
      createGPUQueryScene({
        device,
        bindScene(graph) {
          const float = (id: string, buffer: Buffer) =>
            importGraphBuffer(graph, id, buffer, 'float32');
          const uint = (id: string, buffer: Buffer) =>
            importGraphBuffer(graph, id, buffer, 'uint32');
          const band = (id: string, buffer: Buffer) =>
            ({
              id,
              format: 'float32',
              storage: {kind: 'buffer', values: float(id, buffer)}
            }) as const;
          return {
            views,
            projectPoint(_viewA, _viewB, queryPixels) {
              const reprojected = {
                depth: float('reprojected-depth', reprojectedDepth),
                validity: uint('reprojected-validity', reprojectedValidity),
                propagatedFraction: float('provenance', provenance),
                age: uint('age', age),
                pixelStatus: uint('pixel-status', pixelStatus)
              };
              graph.add(
                new GPUDepthReprojection({
                  grid,
                  input: band('previous-b', previousDepth),
                  freshDepth: band('fresh-b', freshDepth),
                  previousToCurrent: float('previous-to-current', previousToCurrent),
                  frameGap: uint('frame-gap', frameGap),
                  parameters: float('reprojection-parameters', reprojectionParameters),
                  output: reprojected
                })
              );
              const result = {
                pixels: importGraphBuffer(graph, 'projected-pixels', pixels, 'float32x2'),
                rowStatus: uint('row-status', rowStatus),
                ...(useSecondDepth
                  ? {}
                  : {
                      epipolarLines: importGraphBuffer(graph, 'epipolar-lines', lines, 'float32x3')
                    }),
                status: {
                  complete: uint('complete', complete),
                  approximation: uint('approximation', approximation)
                }
              };
              graph.add(
                new GPUCrossViewPointQuery({
                  firstGrid: grid,
                  secondGrid: grid,
                  queryPixels,
                  firstDepth: band('depth-a', depthA),
                  secondDepth: useSecondDepth
                    ? {
                        id: 'depth-b',
                        format: 'float32',
                        storage: {kind: 'buffer', values: reprojected.depth},
                        validity: reprojected.validity
                      }
                    : undefined,
                  secondDepthPropagatedFraction: excludePropagatedDepth
                    ? reprojected.propagatedFraction
                    : undefined,
                  viewAToViewB: float('view-a-to-view-b', crossPose),
                  parameters: float('cross-view-parameters', crossParameters),
                  output: result
                })
              );
              return result;
            }
          };
        }
      });
    const call = (x: number) =>
      ({
        name: 'locateInView',
        arguments: {point: {x, y: 0, view: 'a'}, viewB: 'b'}
      }) as const;

    // The old B sample at (0,0) moves by fx * tx / z = 1 pixel and remains valid.
    // The fresh 2 m depth at (0,0) hides the 3 m A point. The equally near propagated
    // sample at (1,0) must leave the projection available without an occlusion answer.
    const scene = createScene(true);
    expect(await createScene(false).dispatch(call(1))).toMatchObject({
      value: {visibility: 'hidden', point: {x: 1, y: 0, mm_ix: 1}},
      status: {complete: 1, approximation: 1}
    });
    expect(await readFloat32(reprojectedDepth, 2)).toEqual([2, 2]);
    expect(await scene.dispatch(call(0))).toMatchObject({
      value: {visibility: 'hidden', point: {x: 0, y: 0, mm_ix: 1}},
      status: {complete: 1, approximation: 1}
    });
    expect(await scene.dispatch(call(1))).toMatchObject({
      value: {visibility: 'no-depth', point: {x: 1, y: 0, mm_ix: 1}},
      status: {complete: 1, approximation: 1}
    });
    expect(await readUint32(reprojectedValidity)).toEqual([1, 1, 0]);
    expect(await readFloat32(provenance)).toEqual([0, 1, 0]);
    const projected = readMolmoGrounding(await scene.dispatchGrounding(call(1)));
    expect(projected.text).toContain('Correspondence: no-depth.');
    expect(projected.multi_modal).toMatchObject([
      {type: 'points', coordinates: [{mm_ix: 1, x: 1.5, y: 0.5}]}
    ]);

    // Exercise the line-producing mode for both invalid-projection cases.
    const lineScene = createScene(false, false);
    // A malformed focal length arriving through the GPU parameter view invalidates the frame.
    crossParameters.write(Float32Array.of(0));
    expect(await scene.dispatch(call(1))).toMatchObject({
      value: {visibility: 'invalid', point: null, epipolarLine: undefined},
      status: {complete: 0, approximation: 0}
    });
    expect(await lineScene.dispatch(call(1))).toMatchObject({
      value: {visibility: 'invalid', point: null, epipolarLine: undefined},
      status: {complete: 0, approximation: 0}
    });
    const invalid = readMolmoGrounding(await scene.dispatchGrounding(call(1)));
    expect(invalid.text).toContain('Correspondence: invalid.');
    expect(invalid.multi_modal).toEqual([]);
    crossParameters.write(calibration);
    expect((await scene.dispatch(call(0))).value.visibility).toBe('hidden');

    // Calibration is valid, but 4 / 2^-126 exceeds the projection cap. The ray
    // still defines the epipolar line y = 0.
    const unitPinhole = {fx: 1, fy: 1, cx: 0, cy: 0};
    crossParameters.write(
      getGPUCrossViewPointQueryParameterValues({
        first: unitPinhole,
        second: unitPinhole
      })
    );
    crossPose.write(packGPUPoseRecord([1, 0, 0, 4, 0, 1, 0, 0, 0, 0, 1, 0]));
    depthA.write(Float32Array.of(2 ** -126));
    const outsideProjectionRange = await lineScene.dispatch(call(0));
    expect(outsideProjectionRange).toMatchObject({
      value: {visibility: 'invalid', point: null},
      status: {complete: 1}
    });
    expect(outsideProjectionRange.value.epipolarLine?.map(word => word + 0)).toEqual([0, -1, 0]);
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}, 30_000);
