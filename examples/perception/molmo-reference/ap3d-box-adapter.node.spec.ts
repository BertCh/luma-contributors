// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPU_POSE_RECORD_LAYOUT} from '../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH,
  GPUPerceptionBoxRecordAdapter
} from '../../../modules/analysis/src/pointcloud-analysis/perception-metrics-adapters/index';
import {createNullWebGPUDevice} from '../../../modules/analysis/src/testing/index';
import {createAP3DBoxFixture} from './ap3d-box-fixture';
import {
  adaptMolmoBoxForAP3D,
  adaptObjectBoxForAP3D,
  addAP3DBoxComparison,
  createAP3DGravityFrame,
  packAP3DCameraToGravity
} from './src/index';

it('recovers the same non-cubic box from two cameras and a packed fitter subview', () => {
  const {records, rowIndex, fitterFrame, referenceFrame, reference, expected} =
    createAP3DBoxFixture();
  expect(adaptObjectBoxForAP3D(records, rowIndex, fitterFrame)).toEqual({
    status: 'usable',
    box: expected
  });
  expect(adaptMolmoBoxForAP3D(reference, referenceFrame)).toEqual({
    status: 'usable',
    box: expected
  });
  expect(adaptObjectBoxForAP3D(records, 0, fitterFrame)).toEqual({status: 'unusableFit'});
  expect(adaptMolmoBoxForAP3D({...reference, camera_center: null}, referenceFrame)).toEqual({
    status: 'missingCenter'
  });
});

it('reports physically valid tilted references and refuses non-rotations', () => {
  const {reference, referenceFrame} = createAP3DBoxFixture();
  const diagonal = Math.SQRT1_2;
  const tilted = adaptMolmoBoxForAP3D(
    {
      ...reference,
      rotation: [
        [1, 0, 0],
        [0, diagonal, -diagonal],
        [0, diagonal, diagonal]
      ]
    },
    referenceFrame
  );
  expect(tilted).toEqual({status: 'unsupportedTilt'});
  expect(
    adaptMolmoBoxForAP3D(
      {
        ...reference,
        rotation: [
          [1, 0, 0],
          [0, 1, 1],
          [0, 0, 1]
        ]
      },
      referenceFrame
    )
  ).toEqual({status: 'invalidGeometry'});
  expect(() => createAP3DGravityFrame([0, 0, 0])).toThrow(
    'cameraUp must be a finite nonzero direction'
  );
  expect(() => createAP3DGravityFrame([0, -1, 0], [0, 0, 0], [0, 2, 0])).toThrow(
    'cameraHorizontalX must be finite, nonzero and nonparallel'
  );
});

it('uses camera forward as the fitter yaw reference when camera right is nearly vertical', () => {
  const {records, rowIndex} = createAP3DBoxFixture();
  // Second row of the fixture. Slots 6 to 9 are yaw followed by the camera-frame up vector.
  const fitted = new Float32Array(records.buffer, records.byteOffset + 64, 16);
  fitted.set([0, 1, 0, 0], 6);
  const frame = createAP3DGravityFrame([1, 0, 0]);
  expect(adaptObjectBoxForAP3D(records, rowIndex, frame)).toEqual({
    status: 'usable',
    box: {centerYaw: [7, 1, 3, 0], size: [4, 1, 2]}
  });
});

it('uses the shared row-major pose ABI and requires exact fitter and metric row counts', () => {
  const frame = createAP3DGravityFrame([1, 0, 0], [1, 2, 3]);
  expect(Array.from(packAP3DCameraToGravity(frame), value => value + 0)).toEqual([
    0, 0, 1, -3, 0, -1, 0, 2, 1, 0, 0, -1
  ]);
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => createTransientView(graph, id, format, length);
  const props = {
    boxes: view('boxes', 'uint32', GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
    parameters: view('scoring-frame', 'float32', GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH),
    output: {
      centerYaw: view('center-yaw', 'float32x4', 1),
      size: view('size', 'float32x3', 1),
      confidence: view('scores', 'float32', 1),
      validity: view('validity', 'uint32', 1)
    }
  };
  expect(new GPUPerceptionBoxRecordAdapter(props).getCommandNodes(graph)).toHaveLength(1);
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        boxes: view('partial-record', 'uint32', GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords - 1)
      })
  ).toThrow('perception-box-record-adapter boxes.length / v1 strideWords');
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({...props, parameters: view('short-frame', 'float32', 7)})
  ).toThrow('perception-box-record-adapter parameters');
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        output: {...props.output, confidence: view('extra-score', 'float32', 2)}
      })
  ).toThrow('perception-box-record-adapter output.confidence');
});

it('refuses both AP3D adapter routes when converted centers would overwrite the reference', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    length = 1
  ) => createTransientView(graph, id, format, length);
  const reference = {
    centerYaw: view('reference-center', 'float32x4'),
    size: view('reference-size', 'float32x3')
  };
  const comparison = {
    boxes: view('boxes', 'uint32', GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
    reference,
    thresholds: view('thresholds', 'float32'),
    output: {iou: view('iou', 'float32'), averagePrecision: view('ap', 'float32')}
  };
  const geometry = {centerYaw: reference.centerYaw, size: view('converted-size', 'float32x3')};
  const add = vi.spyOn(graph, 'add');
  expect(() =>
    addAP3DBoxComparison(graph, {
      ...comparison,
      cameraToGravity: view('pose', 'float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      prediction: {...geometry, scores: view('scores', 'float32'), status: view('status', 'uint32')}
    })
  ).toThrow(/ap3d-box-comparison .*prediction.centerYaw conflicts with reference.centerYaw/);
  expect(() =>
    addAP3DBoxComparison(graph, {
      ...comparison,
      parameters: view('parameters', 'float32', GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH),
      prediction: {
        ...geometry,
        confidence: view('confidence', 'float32'),
        validity: view('validity', 'uint32')
      }
    })
  ).toThrow(/ap3d-box-comparison .*prediction.centerYaw conflicts with reference.centerYaw/);
  expect(add).not.toHaveBeenCalled();
});
