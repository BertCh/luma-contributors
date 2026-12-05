// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUCrossViewPointQuery,
  getGPUCrossViewPointQueryParameterValues
} from '../../../src/raster-analysis/cross-view-point-query/index';
import {GPUSplatDepth} from '../../../src/splat-analysis/operations/gpu-splat-depth';
import {GPUSplatFrame} from '../../../src/splat-analysis/operations/gpu-splat-frame';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatPerspectiveCameraFromCalibration
} from '../../../src/splat-analysis/operations/splat-camera';
import {getSplatTileLayout} from '../../../src/splat-analysis/operations/splat-frame-port';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from '../../../src/splat-analysis/operations/splat-limits';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  IDENTITY_TRANSFORM,
  REFERENCE_STATUS,
  referenceCrossViewPoint
} from './cross-view-point-query-reference';

it('classifies an off-axis correspondence against resident splat camera Z', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {graph, view} = fixture;
    const grid = {width: 4, height: 1};
    const tileSize = 2;
    const {tileCount} = getSplatTileLayout(grid.width, grid.height, tileSize);
    const pose = packGPUPoseRecord([1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0]);
    const intrinsics = {fx: 2, fy: 2, cx: 0, cy: 0};
    const cameraB = getGPUSplatPerspectiveCameraFromCalibration(
      [intrinsics.fx, 0, intrinsics.cx, 0, intrinsics.fy, intrinsics.cy, 0, 0, 1],
      IDENTITY_TRANSFORM,
      {near: 0.1, far: 10}
    );
    const rotation = view('float32', Float32Array.of(1, 0, 0, 0));
    // In B camera coordinates the Gaussian's centre projects to native pixel (2,0).
    // Select a narrow footprint and a high alpha threshold so a half-pixel error loses the hit.
    const frame = new GPUSplatFrame({
      ...grid,
      tileSize,
      lowPassVariance: 0.1,
      scene: {
        positions: view('float32x3', Float32Array.of(3, 0, 3)).view,
        scales: view('float32x3', Float32Array.of(0.15, 0.15, 0.15)).view,
        rotations: graph.createDataView(rotation.view.buffer, {format: 'float32x4', length: 1}),
        opacities: view('float32', Float32Array.of(1)).view
      },
      cameraKind: cameraB.kind,
      cameraParameters: view('float32', getGPUSplatCameraParameterValues(cameraB)).view,
      output: {
        records: view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
        tileOffsets: view('uint32', new Uint32Array(tileCount + 1)).view,
        sceneRows: view('uint32', new Uint32Array(tileCount)).view,
        status: {
          count: view('uint32', Uint32Array.of(99)).view,
          requiredCount: view('uint32', Uint32Array.of(99)).view,
          overflow: view('uint32', Uint32Array.of(99)).view
        }
      }
    });
    graph.add(frame);
    const splatDepth = view('float32', new Float32Array(4));
    const splatValidity = view('uint32', new Uint32Array(4));
    const splatOverflow = view('uint32', Uint32Array.of(99));
    const splatCulls = view('uint32', Uint32Array.of(99));
    const depth = new GPUSplatDepth({
      frame: frame.port,
      depthKind: 'z',
      minimumAlpha: 0.8,
      maximumTileSplats: 4,
      output: {
        expected: {depth: splatDepth.view, validity: splatValidity.view},
        status: {candidateOverflow: splatOverflow.view, precisionCullCount: splatCulls.view}
      }
    });
    graph.add(depth);

    const queryValues = Float32Array.of(1.5, 0, 0, 0);
    const query = view('float32', queryValues);
    const depthA = view('float32', Float32Array.of(4, 4, 4, 4));
    const projected = view('float32', new Float32Array(4));
    const rowStatus = view('uint32', new Uint32Array(2));
    const complete = view('uint32', Uint32Array.of(99));
    const destination = depth.port.expected;
    graph.add(
      new GPUCrossViewPointQuery({
        firstGrid: grid,
        secondGrid: {width: destination.width, height: destination.height},
        queryPixels: graph.createDataView(query.view.buffer, {format: 'float32x2', length: 2}),
        firstDepth: {
          id: 'depth-a',
          format: 'float32',
          storage: {kind: 'buffer', values: depthA.view}
        },
        secondDepth: {
          id: 'splat-camera-z',
          format: 'float32',
          storage: {kind: 'buffer', values: destination.depth},
          validity: destination.validity
        },
        viewAToViewB: view('float32', pose).view,
        parameters: view(
          'float32',
          getGPUCrossViewPointQueryParameterValues({
            first: intrinsics,
            second: intrinsics,
            relativeDepthTolerance: 0
          })
        ).view,
        output: {
          pixels: graph.createDataView(projected.view.buffer, {format: 'float32x2', length: 2}),
          rowStatus: rowStatus.view,
          status: {complete: complete.view, approximation: view('uint32', Uint32Array.of(99)).view}
        }
      })
    );

    const expectedB = {
      grid,
      intrinsics,
      depth: Float32Array.of(0, 0, 3, 0),
      validity: Uint32Array.of(0, 0, 1, 0)
    };
    // With Z=4 the A query projects onto the splat at (2,0) and is hidden by 3 m axial depth.
    // Binding radial range sqrt(3² + 3²) instead would make this point appear visible.
    const cases = [
      [4, REFERENCE_STATUS.hidden],
      [2.5, REFERENCE_STATUS.visible]
    ] as const;
    for (const [queryDepth, expectedStatus] of cases) {
      const updatedDepthA = Float32Array.of(4, 4, queryDepth, 4);
      depthA.buffer.write(updatedDepthA);
      const reference = {
        first: {grid, intrinsics, depth: updatedDepthA},
        second: expectedB,
        useSecondDepth: true,
        queryPixels: queryValues,
        viewAToViewB: pose,
        relativeDepthTolerance: 0
      };
      const expected = [
        referenceCrossViewPoint(reference, [1.5, 0]),
        referenceCrossViewPoint(reference, [0, 0])
      ];
      const expectedRowStatuses = expected.map(result => result.status);
      expect(expectedRowStatuses).toEqual([expectedStatus, REFERENCE_STATUS.unavailable]);
      await fixture.run();
      expect(await readIntegers(splatOverflow.buffer)).toEqual([0]);
      expect(await readIntegers(splatCulls.buffer)).toEqual([0]);
      expect(await readIntegers(splatValidity.buffer)).toEqual(Array.from(expectedB.validity));
      expect((await readFloats(splatDepth.buffer))[2]).toBeCloseTo(3, 5);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
      expect(await readIntegers(rowStatus.buffer)).toEqual(expectedRowStatuses);
      const actual = await readFloats(projected.buffer);
      for (const [word, value] of expected.flatMap(result => result.pixel).entries()) {
        expect(actual[word]).toBeCloseTo(value, 5);
      }
    }
  } finally {
    fixture.destroy();
  }
}, 30_000);
