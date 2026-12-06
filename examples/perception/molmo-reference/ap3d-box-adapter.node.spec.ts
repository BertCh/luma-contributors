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
import {
  createAP3DBoxFixture,
  createObliqueOriginAP3DFixture,
  createDisplacedAP3DFixture,
  createSeededAP3DBoxRows,
  V1_YAW_BOUNDARY
} from './ap3d-box-fixture';
import {
  adaptMolmoBoxForAP3D,
  adaptObjectBoxForAP3D,
  addAP3DBoxComparison,
  createAP3DGravityFrame,
  GPUAP3DBoxAdapter,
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

it.each([
  [2, 0.5],
  [0, NaN],
  [0, Infinity],
  [0, -0.25],
  [0, 1.25]
])('rejects a fitted row with yaw %s and confidence %s', (yaw, confidence) => {
  const {records, rowIndex, fitterFrame} = createAP3DBoxFixture();
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const values = new Float32Array(records.buffer, records.byteOffset, records.length);
  const offset = rowIndex * layout.strideWords;
  values[offset + layout.yaw] = yaw;
  values[offset + layout.confidence] = confidence;
  expect(adaptObjectBoxForAP3D(records, rowIndex, fitterFrame)).toEqual({
    status: 'invalidGeometry'
  });
});

it('subtracts the packed origin before rotating for the parameterized route', () => {
  const {frame, records, reference} = createObliqueOriginAP3DFixture();
  for (const result of [
    adaptMolmoBoxForAP3D(reference, frame, 'parameters'),
    adaptObjectBoxForAP3D(records, 0, frame, 'parameters')
  ]) {
    expect(result).toEqual({
      status: 'usable',
      box: {centerYaw: [0, 0, 0, 0], size: [0.125, 0.125, 0.125]}
    });
  }
});

it('admits the negative yaw endpoint and excludes the first float above the positive limit', () => {
  const {records, rowIndex, fitterFrame} = createAP3DBoxFixture();
  const values = new Float32Array(records.buffer, records.byteOffset, records.length);
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  values[rowIndex * layout.strideWords + layout.confidence] = 0.75;
  for (const [index, yaw] of V1_YAW_BOUNDARY.entries()) {
    values[rowIndex * layout.strideWords + layout.yaw] = yaw;
    const actual = adaptObjectBoxForAP3D(records, rowIndex, fitterFrame);
    expect(actual.status).toBe(index === 1 ? 'invalidGeometry' : 'usable');
  }
});

it('preserves the committed centers of ordinary oblique, displaced boxes on both routes', () => {
  const {frame, records, expected, references} = createDisplacedAP3DFixture();
  for (const route of ['cameraToGravity', 'parameters'] as const) {
    for (const [row, reference] of references.entries()) {
      // For displacement (dx,dy,dz), the basis gives (dx,(4dy+3dz)/5,(-3dy+4dz)/5).
      for (const adapted of [
        adaptMolmoBoxForAP3D(reference, frame, route),
        adaptObjectBoxForAP3D(records, row, frame, route)
      ]) {
        expect(adapted).toEqual({
          status: 'usable',
          box: {centerYaw: [...expected[row], 0], size: [1, 1, 1]}
        });
      }
    }
  }
});

it('preserves the committed CPU center when the legacy pose rounds a half-ULP translation', () => {
  const frame = createAP3DGravityFrame([0, -1, 0], [0, -(1 + 2 ** -24), 0]);
  const {reference} = createAP3DBoxFixture();
  const result = adaptMolmoBoxForAP3D(
    {
      ...reference,
      camera_center: [0, -2, 2],
      size: [0.125, 0.125, 0.125],
      rotation: [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
      ]
    },
    frame
  );
  expect(result).toEqual({
    status: 'usable',
    box: {centerYaw: [0, 2, 1 - 2 ** -24, 0], size: [0.125, 0.125, 0.125]}
  });
  // Round-to-nearest-even stores the legacy +Z translation as -1. The
  // resident height is therefore 2 - 1, one representable step above the CPU.
  const packed = packAP3DCameraToGravity(frame);
  expect(packed[GPU_POSE_RECORD_LAYOUT.translationZ]).toBe(-1);
  expect((0.125 - 2 ** -24) / (0.125 + 2 ** -24)).toBeLessThan(1);
});

it('declares either AP3D comparison route with zero predictions and one reference', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    length = 1
  ) => createTransientView(graph, id, format, length);
  const ports = {
    boxes: view('no-boxes', 'uint32', 0),
    reference: {
      centerYaw: view('reference-center', 'float32x4'),
      size: view('reference-size', 'float32x3')
    },
    thresholds: view('threshold', 'float32'),
    output: {iou: view('iou', 'float32', 0), averagePrecision: view('ap', 'float32')}
  };
  const rows = {centerYaw: view('center', 'float32x4', 0), size: view('size', 'float32x3', 0)};
  expect(() =>
    addAP3DBoxComparison(graph, {
      ...ports,
      parameters: view('params', 'float32', GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH),
      prediction: {
        ...rows,
        confidence: view('confidence', 'float32', 0),
        validity: view('validity', 'uint32', 0)
      }
    })
  ).not.toThrow();
  expect(() =>
    addAP3DBoxComparison(graph, {
      ...ports,
      id: 'legacy-empty',
      cameraToGravity: view('pose', 'float32', GPU_POSE_RECORD_LAYOUT.wordCount),
      prediction: {
        ...rows,
        scores: view('scores', 'float32', 0),
        status: view('status', 'uint32', 0)
      }
    })
  ).not.toThrow();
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

it('validates each legacy adapter output row count and the exact maximum v1 capacity', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    rows: number
  ) => createTransientView(graph, id, format, rows);
  const maximum = 256;
  const {strideWords} = GPU_OBJECT_BOX_RECORD_LAYOUT;
  const cameraToGravity = view('pose', 'float32', GPU_POSE_RECORD_LAYOUT.wordCount);
  const boxes = (words: number) => view(`boxes-${words}`, 'uint32', words);
  const props = {
    boxes: boxes(maximum * strideWords),
    cameraToGravity,
    output: {
      centerYaw: view('centers', 'float32x4', maximum),
      size: view('sizes', 'float32x3', maximum),
      scores: view('scores', 'float32', maximum),
      status: view('status', 'uint32', maximum)
    }
  };
  expect(new GPUAP3DBoxAdapter(props).getCommandNodes(graph)).toHaveLength(1);
  for (const words of [maximum * strideWords - 1, (maximum + 1) * strideWords]) {
    expect(() => new GPUAP3DBoxAdapter({...props, boxes: boxes(words)})).toThrow(
      'gpu-ap3d-box-adapter boxes row count must be an integer in [0, 256]'
    );
  }
  expect(
    () => new GPUAP3DBoxAdapter({...props, cameraToGravity: view('short-pose', 'float32', 11)})
  ).toThrow('gpu-ap3d-box-adapter cameraToGravity must have 12 rows');
  for (const [name, format] of [
    ['centerYaw', 'float32x4'],
    ['size', 'float32x3'],
    ['scores', 'float32'],
    ['status', 'uint32']
  ] as const) {
    expect(
      () =>
        new GPUAP3DBoxAdapter({
          ...props,
          output: {...props.output, [name]: view(`short-${name}`, format, maximum - 1)}
        })
    ).toThrow(`gpu-ap3d-box-adapter output.${name} must have 256 rows`);
  }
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

it('matches 24 seeded asymmetric fitter rows and their signed scoring axes', () => {
  const {records, frame, expected} = createSeededAP3DBoxRows();
  for (const [row, oracle] of expected.entries()) {
    const result = adaptObjectBoxForAP3D(records, row, frame);
    if (result.status !== 'usable') throw new Error(`Expected usable row ${row}`);
    expect(result.box.centerYaw.slice(0, 3).map(value => value + 0)).toEqual(
      oracle.centerYaw.slice(0, 3)
    );
    // The only rounding for this signed permutation is the final binary32 yaw
    // conversion. |yaw| < pi, so half its largest possible ULP is 2^-23.
    expect(Math.abs(result.box.centerYaw[3] - oracle.centerYaw[3])).toBeLessThanOrEqual(2 ** -23);
    expect(result.box.size).toEqual(oracle.size);
  }
  for (const [index, status] of [
    'invalidGeometry',
    'invalidGeometry',
    'invalidGeometry',
    'invalidGeometry',
    'unusableFit',
    'unsupportedTilt'
  ].entries()) {
    expect(adaptObjectBoxForAP3D(records, expected.length + index, frame)).toEqual({status});
  }
});
