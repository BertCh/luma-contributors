// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {ScalarData, VectorData, WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  computePerceptionHOTAOnCPU,
  getPerceptionHOTAFramesFromObjectTracks,
  getPerceptionHOTAFramesFromStampedObjectTracks,
  readPerceptionHOTAFrameTimeline,
  MAXIMUM_HOTA_FRAME_DETECTIONS
} from '@luma-contributors/analysis/raster-analysis';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {
  getGPUPerceptionBoxRecordParameterValues,
  GPUPerceptionBoxRecordAdapter
} from '../../../src/pointcloud-analysis/perception-metrics-adapters/index';
import {
  getGPUPerceptionAP3DParameterValues,
  GPUPerceptionLabelMaskStack,
  GPUPerceptionMetrics,
  GPUPerceptionMaskLabelStack,
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_MASK_LABEL_FRAME_COUNT,
  MAXIMUM_PERCEPTION_METRIC_ROWS,
  MAXIMUM_PERCEPTION_METRIC_THRESHOLDS,
  MAXIMUM_PERCEPTION_POINT_PREDICTIONS,
  type GPUPerceptionMetricsProps
} from '../../../src/raster-analysis/perception-metrics/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {usePrecisionExecutorHooks} from '../../gpu-spatial-analysis/geometry-refinement/precision-executor-hooks';
import {BOX_INTERSECTION_WGSL} from '../../../src/raster-analysis/perception-metrics/perception-box-kernels';
import {referenceHOTA} from './perception-hota-reference';
import {
  createMetricFixtureRandom,
  referenceAP3D,
  referenceBoxIoU,
  referenceCompactPoints,
  referenceDepth,
  referenceMasks,
  referenceNormals,
  referencePoints,
  type ReferenceBox
} from './perception-metrics-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
usePrecisionExecutorHooks();
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture() {
  const context = createKernelAuditContext('perception-metrics');
  devices.push(context.device);
  const {view} = context;
  const createDepth = (length: number) => ({
    id: 'depth',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32', length)},
    validity: view('uint32', length)
  });
  const createNormals = (length: number) => ({
    values: view('float32x3', length),
    validity: view('uint32', length)
  });
  const denseOutput = () => ({
    metrics: view('float32x4', 1),
    validCount: view('uint32', 1),
    validity: view('uint32', 1)
  });
  const createBoxes = (length: number) => ({
    centerYaw: view('float32x4', length),
    size: view('float32x3', length),
    sceneIds: view('uint32', length)
  });
  const depth = {
    id: 'score',
    metric: 'depth',
    prediction: createDepth(260),
    reference: createDepth(260),
    alignment: 'median',
    output: denseOutput()
  } satisfies GPUPerceptionMetricsProps;
  const normals = {
    id: 'score',
    metric: 'normals',
    prediction: createNormals(3),
    reference: createNormals(3),
    output: denseOutput()
  } satisfies GPUPerceptionMetricsProps;
  const masks = {
    id: 'score',
    metric: 'masks',
    cellCount: 4,
    prediction: view('uint32', 12),
    reference: view('uint32', 12),
    output: {iou: view('float32', 3)}
  } satisfies GPUPerceptionMetricsProps;
  const points = {
    id: 'score',
    metric: 'points',
    width: 2,
    height: 2,
    prediction: view('float32x3', 2),
    reference: view('uint32', 8),
    output: {metrics: view('float32x3', 1), pairCounts: view('uint32x3', 1)}
  } satisfies GPUPerceptionMetricsProps;
  const compactPoints = {
    id: 'score',
    metric: 'points',
    width: 2,
    height: 2,
    compactPrediction: {
      points: view('float32x4', 300),
      confidence: view('float32', 300),
      coordinateConvention: 'pixel-centre',
      status: {
        count: view('uint32', 1),
        complete: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    },
    reference: view('uint32', 8),
    output: {...points.output, status: {complete: view('uint32', 1)}}
  } satisfies GPUPerceptionMetricsProps;
  const boxes = {
    id: 'score',
    metric: 'boxes',
    prediction: createBoxes(4),
    reference: createBoxes(3),
    averagePrecision: {scores: view('float32', 4), thresholds: view('float32', 2)},
    output: {iou: view('float32', 12), averagePrecision: view('float32', 2)}
  } satisfies GPUPerceptionMetricsProps;
  return {...context, depth, normals, masks, points, compactPoints, boxes};
}

describe('GPUPerceptionMetrics construction', () => {
  it('reports the invalid port and named bound before declaring work', () => {
    const {graph, buffer, view, depth, normals, masks, points, compactPoints, boxes} = fixture();
    const invalidAlignment = 'mean' as unknown as typeof depth.alignment;
    const wrongFormat = view('uint32', 260) as unknown as GraphDataView<'float32'>;
    const oversizedInstanceCount = MAXIMUM_PERCEPTION_METRIC_INSTANCES + 1;
    const sharedOutput = buffer(264);
    const overlappingStorage = {
      iou: graph.createDataView(sharedOutput, {format: 'float32', length: 12}),
      averagePrecision: graph.createDataView(sharedOutput, {
        format: 'float32',
        length: 2,
        byteOffset: 256
      })
    };
    const cases: [GPUPerceptionMetricsProps, RegExp][] = [
      [
        {...depth, metric: 'unknown'} as unknown as GPUPerceptionMetricsProps,
        /^score metric must be depth/
      ],
      [
        {...depth, output: undefined} as unknown as GPUPerceptionMetricsProps,
        /^score output must supply/
      ],
      [
        {
          ...depth,
          output: {...depth.output, validity: undefined}
        } as unknown as GPUPerceptionMetricsProps,
        /^score output\.validity must be a packed uint32 view/
      ],
      [
        {
          ...depth,
          prediction: {
            ...depth.prediction,
            storage: {...depth.prediction.storage, values: view('float32', 0)},
            validity: undefined
          }
        },
        /^score prediction\.storage\.values\.length.*4194304/
      ],
      [
        {...depth, alignment: invalidAlignment},
        /^score alignment must be none, median or least-squares/
      ],
      [
        {...depth, prediction: {...depth.prediction, scale: 2}},
        /^score prediction must have identity calibration/
      ],
      [
        {...depth, prediction: {...depth.prediction, format: 'uint32' as unknown as 'float32'}},
        /^score prediction must be a float32 buffer band/
      ],
      [
        {
          ...depth,
          prediction: {
            ...depth.prediction,
            storage: {...depth.prediction.storage, values: wrongFormat}
          }
        },
        /^score prediction\.storage\.values must be packed.*float32/
      ],
      [
        {...depth, prediction: {...depth.prediction, validity: view('uint32', 259)}},
        /^score prediction\.validity must have 260 rows/
      ],
      [
        {
          ...depth,
          reference: {
            ...depth.reference,
            storage: {...depth.reference.storage, values: view('float32', 2)}
          }
        },
        /^score reference\.storage\.values must have 260 rows/
      ],
      [
        {
          ...depth,
          prediction: {
            ...depth.prediction,
            storage: {
              ...depth.prediction.storage,
              values: view('float32', MAXIMUM_PERCEPTION_METRIC_ROWS + 1)
            },
            validity: undefined
          }
        },
        /^score prediction\.storage\.values\.length.*4194304/
      ],
      [
        {...normals, reference: {...normals.reference, values: view('float32x3', 2)}},
        /^score reference\.values must have 3 rows/
      ],
      [
        {...normals, output: {...normals.output, metrics: view('float32x4', 2)}},
        /^score output\.metrics must have 1 rows/
      ],
      [{...normals, mask: view('uint32', 2)}, /^score mask must have 3 rows/],
      [
        {...normals, missingPrediction: 'ignore' as unknown as 'exclude'},
        /^score missingPrediction must be penalize or exclude/
      ],
      [
        {...normals, output: {...normals.output, validity: normals.output.validCount}},
        /^score .*output\.(validity|validCount).*overlap/i
      ],
      [{...masks, cellCount: 0}, /^score cellCount.*4194304/],
      [{...masks, cellCount: 5}, /^score prediction\.length \/ cellCount.*256/],
      [{...masks, reference: view('uint32', 11)}, /^score reference must have 12 rows/],
      [
        {
          ...masks,
          cellCount: MAXIMUM_PERCEPTION_METRIC_ROWS,
          prediction: view('uint32', 2 * MAXIMUM_PERCEPTION_METRIC_ROWS)
        },
        /^score prediction\.length.*4194304/
      ],
      [{...points, width: 0}, /^score width must be an integer/],
      [{...points, height: 0}, /^score height must be an integer/],
      [
        {...points, width: MAXIMUM_PERCEPTION_METRIC_ROWS, height: 2},
        /^score width \* height.*4194304/
      ],
      [
        {...points, prediction: view('float32x3', MAXIMUM_PERCEPTION_POINT_PREDICTIONS + 1)},
        /^score prediction\.length.*300/
      ],
      [
        {
          ...compactPoints,
          compactPrediction: {
            ...compactPoints.compactPrediction,
            points: view('float32x4', MAXIMUM_PERCEPTION_POINT_PREDICTIONS + 1)
          }
        },
        /^score compactPrediction\.points\.length.*300/
      ],
      [
        {
          ...compactPoints,
          compactPrediction: {...compactPoints.compactPrediction, confidence: view('float32', 299)}
        },
        /^score compactPrediction\.confidence must have 300 rows/
      ],
      [
        {
          ...compactPoints,
          compactPrediction: {
            ...compactPoints.compactPrediction,
            status: {...compactPoints.compactPrediction.status, count: view('uint32', 2)}
          }
        },
        /^score compactPrediction\.status\.count must have 1 rows/
      ],
      [
        {...compactPoints, output: points.output} as unknown as GPUPerceptionMetricsProps,
        /^score output\.status must supply complete/
      ],
      [
        {...compactPoints, prediction: points.prediction} as unknown as GPUPerceptionMetricsProps,
        /^score prediction and compactPrediction are mutually exclusive/
      ],
      [
        {
          ...compactPoints,
          compactPrediction: {
            ...compactPoints.compactPrediction,
            coordinateConvention: 'unknown' as unknown as 'pixel-centre'
          }
        },
        /^score compactPrediction\.coordinateConvention must be pixel-centre or pixel-edge/
      ],
      [
        {...points, reference: view('uint32', 7)},
        /^score reference\.length \/ \(width \* height\).*256/
      ],
      [
        {...points, width: 131_072, height: 1, reference: view('uint32', 4_325_376)},
        /^score reference\.length.*4194304/
      ],
      [
        {
          ...boxes,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'} as const
        },
        /^score spatialContext does not support longitude-latitude/
      ],
      [
        {
          ...boxes,
          prediction: {...boxes.prediction, centerYaw: view('float32x4', oversizedInstanceCount)}
        },
        /^score prediction\.centerYaw\.length.*256/
      ],
      [
        {...boxes, reference: {...boxes.reference, size: view('float32x3', 1)}},
        /^score reference\.size must have 3 rows/
      ],
      [
        {...boxes, reference: {...boxes.reference, sceneIds: view('uint32', 2)}},
        /^score reference\.sceneIds must have 3 rows/
      ],
      [
        {...boxes, reference: {...boxes.reference, sceneIds: undefined}},
        /^score prediction\.sceneIds and reference\.sceneIds must be supplied together/
      ],
      [
        {...boxes, output: {...boxes.output, iou: view('float32', 11)}},
        /^score output\.iou must have 12 rows/
      ],
      [
        {...boxes, averagePrecision: undefined},
        /^score averagePrecision and output\.averagePrecision/
      ],
      [
        {...boxes, averagePrecision: {...boxes.averagePrecision, scores: view('float32', 3)}},
        /^score averagePrecision\.scores must have 4 rows/
      ],
      [
        {
          ...boxes,
          averagePrecision: {
            ...boxes.averagePrecision,
            thresholds: view('float32', MAXIMUM_PERCEPTION_METRIC_THRESHOLDS + 1)
          }
        },
        /^score averagePrecision\.thresholds\.length.*32/
      ],
      [
        {...boxes, output: {...boxes.output, averagePrecision: boxes.averagePrecision.thresholds}},
        /^score outputs must not share buffers with inputs.*output\.averagePrecision/
      ],
      [
        {...boxes, output: {...boxes.output, averagePrecision: view('float32', 1)}},
        /^score output\.averagePrecision must have 2 rows/
      ],
      [
        {...boxes, output: overlappingStorage},
        /^score output\.averagePrecision must not share a buffer with read-only output\.iou/
      ]
    ];
    for (const [props, message] of cases) {
      expect(() => new GPUPerceptionMetrics(props)).toThrow(message);
    }
    expect(() => getGPUPerceptionAP3DParameterValues([])).toThrow(
      /^getGPUPerceptionAP3DParameterValues thresholds\.length.*32/
    );
    expect(() => getGPUPerceptionAP3DParameterValues([0.5, 0])).toThrow(
      /^getGPUPerceptionAP3DParameterValues thresholds\[1\].*finite number/
    );
    expect(Array.from(getGPUPerceptionAP3DParameterValues())).toEqual(
      Array.from({length: 10}, (_, index) => Math.fround((index + 1) / 20))
    );
  });

  it('snapshots the selected configuration and checks topology on declaration', () => {
    const {graph, points, view} = fixture();
    const contributor = new GPUPerceptionMetrics(points);
    points.width = 1;
    points.output.metrics = view('float32x3', 2);
    const nodes = contributor.getCommandNodes(graph);
    const membership = getGPUCommandNodeKernelSources(nodes).find(kernel =>
      kernel.id.includes('point-membership')
    );
    expect(membership?.constants['WIDTH']).toBe(2);
    expect(membership?.constants['REFERENCE_COUNT']).toBe(2);
    const other = fixture();
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(/^score views must belong/);
  });

  it('declares all 300 compact point rows with GPU prefix and certificate checks', () => {
    const {graph, compactPoints} = fixture();
    const contributor = new GPUPerceptionMetrics(compactPoints);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.find(kernel => kernel.id.includes('point-membership'))?.source).toContain(
      'predictionRow >= liveCount[liveCountOffset]'
    );
    expect(kernels.find(kernel => kernel.id.includes('score-keys'))?.source).toContain(
      'index < liveCount[liveCountOffset]'
    );
    const publication = kernels.find(kernel => kernel.id.includes('point-complete'));
    expect(publication?.constants['PREDICTION_CAPACITY']).toBe(300);
    expect(getStorageBindingCount(publication?.source ?? '')).toBe(7);
  });

  it('preflights storage usage before registering scratch and allows a same-ID retry', () => {
    const context = fixture();
    const {graph, depth} = context;
    const copyOnly = graph.createTransientBuffer({
      id: 'copy-only-metric',
      byteLength: 16,
      usage: Buffer.COPY_DST
    });
    const invalid = new GPUPerceptionMetrics({
      ...depth,
      output: {
        ...depth.output,
        metrics: graph.createDataView(copyOnly, {format: 'float32x4', length: 1})
      }
    });
    const before = getAuditResourceCounts(context);
    expect(() => graph.add(invalid)).toThrow(
      /^score output\.metrics.*buffer usage must include Buffer\.STORAGE/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(() => graph.add(new GPUPerceptionMetrics(depth))).not.toThrow();
    const after = getAuditResourceCounts(context);
    expect(after.buffers).toBeGreaterThan(before.buffers);
    expect(after.nodes).toBeGreaterThan(before.nodes);
  });

  it('declares the bounded branches and respects the published storage-binding minimum', () => {
    const configurations = [
      {metric: 'depth', alignment: 'none'},
      {metric: 'depth', alignment: 'least-squares'},
      {metric: 'depth', alignment: 'median'},
      {metric: 'normals'},
      {metric: 'masks'},
      {metric: 'points'},
      {metric: 'boxes'}
    ] as const;
    for (const configuration of configurations) {
      const context = fixture();
      const props =
        configuration.metric === 'depth'
          ? {...context.depth, alignment: configuration.alignment}
          : context[configuration.metric];
      const contributor = new GPUPerceptionMetrics(props);
      const nodes = contributor.getCommandNodes(context.graph);
      expect(nodes.length).toBeGreaterThan(0);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      for (const kernel of getGPUCommandNodeKernelSources(nodes)) {
        expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
        expect(new WgslReflect(kernel.source).entry.compute.length, kernel.id).toBe(1);
      }
    }
  });
});

describe('SP metric handoffs', () => {
  it('validates v1 records and caller-owned projected views before declaration', () => {
    const {view} = fixture();
    const parameters = view('float32', 10);
    const output = {
      centerYaw: view('float32x4', 2),
      size: view('float32x3', 2),
      confidence: view('float32', 2),
      validity: view('uint32', 2)
    };
    const props = {
      boxes: view('uint32', 2 * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords),
      parameters,
      output
    };
    expect(() => new GPUPerceptionBoxRecordAdapter(props)).not.toThrow();
    expect(
      () =>
        new GPUPerceptionBoxRecordAdapter({...props, boxes: view('uint32', props.boxes.length - 1)})
    ).toThrow(/perception-box-record-adapter boxes.length \/ v1 strideWords.*256/);
    expect(
      () => new GPUPerceptionBoxRecordAdapter({...props, parameters: view('float32', 9)})
    ).toThrow(/perception-box-record-adapter parameters must have 10 rows/);
    expect(
      () =>
        new GPUPerceptionBoxRecordAdapter({
          ...props,
          output: {...output, size: view('float32x3', 1)}
        })
    ).toThrow(/perception-box-record-adapter output.size must have 2 rows/);
    expect(() =>
      getGPUPerceptionBoxRecordParameterValues({up: [0, -1, 0], horizontalX: [0, 1, 0]})
    ).toThrow(/perception-box-record-adapter horizontalX must have an up-perpendicular projection/);
    expect(
      () =>
        new GPUPerceptionLabelMaskStack({
          labels: view('uint32', 3),
          objectCount: 2,
          output: view('uint32', 5)
        })
    ).toThrow(/perception-label-mask-stack output must have 6 rows/);
  });

  it('compacts object-major observations using original slot indices and refuses partial tracks', () => {
    const reference = {objectId: [0, 0, 0, 8, 8, 8], validity: [0, 1, 1, 1, 1, 0], complete: 1};
    const prediction = {objectId: [4, 4, 4, 2, 2, 2], validity: [1, 1, 0, 0, 1, 1], complete: 1};
    const similarities = [
      [0, 1],
      [1, 0]
    ];
    const locate = (_frame: number, referenceSlot: number, predictionSlot: number) =>
      similarities[referenceSlot][predictionSlot];
    const frames = getPerceptionHOTAFramesFromObjectTracks(reference, prediction, 3, locate);
    expect(
      frames.map(frame => [frame.referenceIds, frame.predictionIds, Array.from(frame.similarities)])
    ).toEqual([
      [[8], [4], [1]],
      [
        [0, 8],
        [4, 2],
        [0, 1, 1, 0]
      ],
      [[0], [2], [1]]
    ]);
    expect(computePerceptionHOTAOnCPU(frames, [0.5]).hota).toBe(1);
    expect(() =>
      getPerceptionHOTAFramesFromObjectTracks({...reference, complete: 0}, prediction, 3, locate)
    ).toThrow(/getPerceptionHOTAFramesFromObjectTracks reference.complete must be 1/);
  });
});

describe('float64 perception references', () => {
  it('distinguishes strict delta thresholds, median scaling and the least-squares optimum', () => {
    const raw = referenceDepth([1, 5, 4, NaN, 8], [2, 4, 5, 8, 8], 'none', [1, 1, 1, 1, 0]);
    expect(raw.validCount).toBe(3);
    expect(raw.metrics[0]).toBeCloseTo(19 / 60, 12);
    expect(raw.metrics[1]).toBeCloseTo(1, 12);
    expect(raw.metrics.slice(2)).toEqual([0, 1]);
    const predicted = [1, 10, 2, 20];
    const expected = [8, 2, 4, 6];
    expect(referenceDepth(predicted, expected, 'median').metrics[3]).toBeCloseTo(1.15, 12);
    expect(referenceDepth(predicted, expected, 'least-squares').metrics[3]).toBeCloseTo(
      156 / 505,
      12
    );
    const invalid = referenceDepth([0, Infinity, 3], [1, 1, 2], 'median', undefined, [1, 1, 0]);
    expect(invalid.validCount).toBe(0);
    expect(invalid.metrics.every(Number.isNaN)).toBe(true);
  });

  it('retains a representable paired median when its upper middle ratio exceeds float32', () => {
    const large = 2 ** 127;
    const two = referenceDepth([1, 0.5], [1, large], 'median');
    expect(Math.fround(two.metrics[3])).toBe(large);
    const ordered = referenceDepth([0.25, 1, 0.5, 1], [large, 1, large, 3], 'median');
    expect(Math.fround(ordered.metrics[3])).toBe(large);
  });

  it('ignores a matchable stale coordinate and confidence outside the compact point prefix', () => {
    const points = [-0.5, 0, 0, 0, 0.5, 1, 0, 0];
    const confidence = [0.25, 0.95];
    const masks = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0];
    expect(
      referenceCompactPoints(points, confidence, 2, masks, 3, 2, 'pixel-centre').pairCounts
    ).toEqual([2, 0, 0]);
    expect(
      referenceCompactPoints(points, confidence, 1, masks, 3, 2, 'pixel-centre').pairCounts
    ).toEqual([1, 0, 1]);
    expect(
      referenceCompactPoints(points, [NaN, 0.95], 2, masks, 3, 2, 'pixel-centre').pairCounts
    ).toEqual([2, 0, 0]);
    // Pixel (0,0) is eligible for both masks. Pixel (1,1) is eligible
    // only for mask zero. Whichever row goes first consumes mask zero.
    const overlapping = [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0];
    expect(
      referenceCompactPoints(points, [0.95, 0.25], 2, overlapping, 3, 2, 'pixel-centre').pairCounts
    ).toEqual([1, 1, 1]);
    expect(
      referenceCompactPoints(points, [NaN, 0.25], 2, overlapping, 3, 2, 'pixel-centre').pairCounts
    ).toEqual([2, 0, 0]);
  });

  it('counts near-boundary depth ratios in both directions and excludes exact equality', () => {
    const epsilon = 2 ** -23;
    const group = referenceDepth(
      [1.25 + epsilon, 1 + epsilon, 1.25, 1],
      [1 + epsilon, 1.25 + epsilon, 1, 1.25]
    );
    expect(group.validCount).toBe(4);
    expect(group.metrics[2]).toBe(0.5);
  });

  it('scores unavailable normals at eligible reference rows and supports explicit exclusion', () => {
    const predicted = [1, 0, 0, 1, 0, 0, 1, 0, 0];
    const expected = [1, 0, 0, 1, 0, 0, 1, 0, 0];
    const predictionValidity = [1, 0, 1];
    const mask = [1, 1, 0];
    expect(referenceNormals(predicted, expected, predictionValidity, undefined, {mask})).toEqual({
      validCount: 2,
      metrics: [90, 0.5, 0.5, 0.5]
    });
    expect(
      referenceNormals(predicted, expected, predictionValidity, undefined, {
        mask,
        missingPrediction: 'exclude'
      })
    ).toEqual({
      validCount: 1,
      metrics: [0, 1, 1, 1]
    });
  });

  it('scores oriented normals, per-instance masks, and greedy point-in-mask coverage', () => {
    const normal = referenceNormals(
      [2, 0, 0, -8, 0, 0, 0, 0, 0],
      [4, 0, 0, 3, 0, 0, 1, 0, 0],
      undefined,
      undefined,
      {missingPrediction: 'exclude'}
    );
    expect(normal).toEqual({validCount: 2, metrics: [90, 0.5, 0.5, 0.5]});
    expect(referenceMasks([1, 2, 0, 0, 0, 0], [0, 7, 1, 0, 0, 0], 3)).toEqual([1 / 3, 1]);
    const masks = [1, 1, 0, 0, 1, 0, 0, 0];
    const result = referencePoints([1, 0, 0.2, 0, 0, 0.9, 2, 0, 0.1, 0, 0, NaN], masks, 2, 2);
    expect(result).toEqual({pairCounts: [1, 2, 1], metrics: [1 / 3, 1 / 2, 2 / 5]});
    expect(referencePoints([], [], 2, 2)).toEqual({pairCounts: [0, 0, 0], metrics: [1, 1, 1]});
  });

  it('measures rotated volume intersection and the discrete AP3D precision envelope', () => {
    const first: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [2, 2, 2]};
    const rotated: ReferenceBox = {...first, centerYaw: [0, 0, 0, Math.PI / 4]};
    expect(referenceBoxIoU(first, rotated)).toBeCloseTo(1 / Math.SQRT2, 12);
    const overlap = 8 * (Math.SQRT2 - 1);
    expect(referenceBoxIoU(first, {...rotated, centerYaw: [0, 0, 1, Math.PI / 4]})).toBeCloseTo(
      overlap / (16 - overlap),
      12
    );
    expect(referenceBoxIoU(first, {...first, centerYaw: [2, 0, 0, 0]})).toBe(0);
    expect(referenceBoxIoU(first, {...first, size: [1, 1, 1]})).toBe(1 / 8);
    const reference = [
      {...first, sceneId: 1},
      {...first, sceneId: 2}
    ];
    const predicted = [
      {...first, centerYaw: [0, 0, 1, 0] as const, sceneId: 2},
      reference[0],
      {...first, sceneId: 3},
      reference[0]
    ];
    expect(referenceAP3D(predicted, reference, [0.6, 0.8, 0.95, 0.7], [0.3, 0.5])).toEqual([
      0.5,
      25.5 / 101
    ]);
  });

  it('uses the last equal-IoU reference and envelopes a rising precision curve', () => {
    const cube = (x: number): ReferenceBox => ({centerYaw: [x, 0, 0, 0], size: [2, 2, 2]});
    expect(referenceAP3D([cube(0), cube(-1)], [cube(-1), cube(1)], [1, 0.5], [0.3])).toEqual([1]);
    expect(
      referenceAP3D([cube(100), cube(0), cube(10)], [cube(0), cube(10)], [1, 0.75, 0.5], [0.3])[0]
    ).toBeCloseTo(2 / 3, 12);
  });

  it('keeps box area under large translations and gives the mathematical IoU for thin boxes', () => {
    const translated: ReferenceBox = {
      centerYaw: [2 ** 20, 2 ** 20, 0, 0],
      size: [2 ** -8, 2 ** -8, 1]
    };
    expect(referenceBoxIoU(translated, translated)).toBe(1);
    const small: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [1e-10, 2e-10, 1]};
    const shifted: ReferenceBox = {...small, centerYaw: [5e-11, 0, 0, 0]};
    expect(referenceBoxIoU(small, shifted)).toBeCloseTo(1 / 3, 12);
    const thin: ReferenceBox = {centerYaw: [0, 0, 0, 0], size: [1e30, 1e-20, 1]};
    const elevated: ReferenceBox = {...thin, centerYaw: [0, 0, 0.5, 0]};
    expect(referenceBoxIoU(thin, elevated)).toBeCloseTo(1 / 3, 12);
    expect(referenceAP3D([thin], [elevated], [1], [0.3]).every(Number.isNaN)).toBe(true);
  });

  it('verifies HOTA global identity, rectangular assignment and the shared threshold matching', () => {
    const identitySwitch = [
      {referenceIds: [11], predictionIds: [9], similarities: [1]},
      {referenceIds: [11], predictionIds: [8], similarities: [0.6]}
    ];
    const thresholds = [0.5, 0.75];
    const switched = computePerceptionHOTAOnCPU(identitySwitch, thresholds);
    expect(switched.perThreshold[0].associationAccuracy).toBe(0.5);
    expect(switched.perThreshold[0].hota).toBeCloseTo(Math.sqrt(1 / 2), 12);
    expect(switched.perThreshold[1].hota).toBeCloseTo(Math.sqrt(1 / 6), 12);
    expect(switched).toEqual(referenceHOTA(identitySwitch, thresholds));

    // A single perfect edge loses to the sum of the two cross edges. At 0.9 the
    // selected cross matches both fail, even though rerunning assignment would find one TP.
    const frames = [
      {referenceIds: [11, 21, 99], predictionIds: [0, 5], similarities: [1, 0.85, 0.85, 0.4, 0, 0]}
    ];
    const assigned = computePerceptionHOTAOnCPU(frames, [0.8, 0.9]);
    expect(assigned).toEqual(referenceHOTA(frames, [0.8, 0.9]));
    expect(assigned.perThreshold.map(row => row.truePositiveCount)).toEqual([2, 0]);
    expect(assigned.perThreshold[0].falseNegativeCount).toBe(1);
    expect(computePerceptionHOTAOnCPU([], [0.5]).perThreshold[0]).toMatchObject({
      hota: 0,
      associationAccuracy: 0,
      detectionAccuracy: 0,
      localizationAccuracy: 1
    });
    expect(
      computePerceptionHOTAOnCPU([{referenceIds: [11], predictionIds: [9], similarities: [1]}]).hota
    ).toBe(1);
  });

  it('keeps global identities through a frame whose raw similarities prefer a swap', () => {
    const aligned = {referenceIds: [11, 22], predictionIds: [31, 42], similarities: [1, 0, 0, 1]};
    const competing = {...aligned, similarities: [0.6, 0.8, 0.8, 0.6]};
    const frames = [aligned, aligned, competing];
    const score = computePerceptionHOTAOnCPU(frames, [0.5]);
    expect(score.hota).toBe(1);
    expect(score.perThreshold[0]).toMatchObject({truePositiveCount: 6, associationAccuracy: 1});
    expect(score.perThreshold[0].localizationAccuracy).toBeCloseTo(
      referenceHOTA(frames, [0.5]).perThreshold[0].localizationAccuracy,
      12
    );
    expect(referenceHOTA(frames, [0.5]).hota).toBe(1);
  });

  it('accepts one positive match just below a threshold within TrackEval tolerance', () => {
    const frames = [
      {referenceIds: [11], predictionIds: [31], similarities: [0.5 - Number.EPSILON / 2]}
    ];
    const score = computePerceptionHOTAOnCPU(frames, [0.5]);
    expect(score.perThreshold[0]).toMatchObject({
      truePositiveCount: 1,
      falsePositiveCount: 0,
      falseNegativeCount: 0,
      hota: 1
    });
    expect(score).toEqual(referenceHOTA(frames, [0.5]));
  });

  it('refuses malformed HOTA populations, similarities and thresholds', () => {
    const frame = {referenceIds: [1], predictionIds: [2], similarities: [0.5]};
    expect(() => computePerceptionHOTAOnCPU([frame], [0])).toThrow(
      /OnCPU thresholds\[0\].*\(0, 1\]/
    );
    expect(() => computePerceptionHOTAOnCPU([frame], [])).toThrow(/OnCPU thresholds\.length/);
    expect(() => computePerceptionHOTAOnCPU([frame], new Array<number>(1))).toThrow(
      /OnCPU thresholds\[0\].*\(0, 1\]/
    );
    expect(() => computePerceptionHOTAOnCPU([{...frame, similarities: []}])).toThrow(
      /OnCPU frames\[0\]\.similarities must have 1 rows/
    );
    expect(() => computePerceptionHOTAOnCPU([{...frame, similarities: [NaN]}])).toThrow(
      /OnCPU frames\[0\]\.similarities\[0\].*\[0, 1\]/
    );
    expect(() =>
      computePerceptionHOTAOnCPU([{...frame, referenceIds: [1, 1], similarities: [1, 1]}])
    ).toThrow(/OnCPU frames\[0\]\.referenceIds must contain unique IDs/);
    expect(() => computePerceptionHOTAOnCPU([{...frame, predictionIds: [0xffffffff]}])).toThrow(
      /OnCPU frames\[0\]\.predictionIds\[0\].*4294967294/
    );
    const oversized = new Uint32Array(MAXIMUM_HOTA_FRAME_DETECTIONS + 1);
    expect(() => computePerceptionHOTAOnCPU([{...frame, predictionIds: oversized}])).toThrow(
      /OnCPU frames\[0\]\.predictionIds\.length.*256/
    );
    const large = Array.from({length: 256}, (_, index) => index);
    const crowded = {
      referenceIds: large,
      predictionIds: large,
      similarities: new Float64Array(65_536)
    };
    expect(() => computePerceptionHOTAOnCPU([crowded, crowded, crowded])).toThrow(
      /OnCPU frames assignment work estimate.*33554432/
    );
  });
});

it('bounds observed HOTA detections after compacting allocated track slots', () => {
  const count = MAXIMUM_HOTA_FRAME_DETECTIONS + 1;
  const tracks = {
    objectId: Array.from({length: count}, (_, slot) => slot),
    validity: Uint32Array.from({length: count}, (_, slot) => Number(slot === count - 1)),
    complete: 1
  };
  const timeline = Uint32Array.of(7, 0, 100, 0);
  const stamped = {
    ...tracks,
    timeline,
    frameStamps: Uint32Array.from({length: count * 4}, (_, word) => timeline[word % 4])
  };
  const ordinalSimilarity = vi.fn(() => 1);
  const stampedSimilarity = vi.fn(() => 1);
  const ordinal = getPerceptionHOTAFramesFromObjectTracks(tracks, tracks, 1, ordinalSimilarity);
  const aligned = getPerceptionHOTAFramesFromStampedObjectTracks(
    stamped,
    stamped,
    stampedSimilarity
  );
  expect(ordinalSimilarity.mock.calls).toEqual([[0, 256, 256]]);
  expect(stampedSimilarity.mock.calls).toEqual([[0, 0, 256, 256]]);
  expect(aligned).toEqual(ordinal);
  expect(computePerceptionHOTAOnCPU(ordinal, [1]).hota).toBe(1);
  const full = {...tracks, validity: new Uint32Array(count).fill(1)};
  ordinalSimilarity.mockClear();
  expect(() => getPerceptionHOTAFramesFromObjectTracks(full, tracks, 1, ordinalSimilarity)).toThrow(
    /getPerceptionHOTAFramesFromObjectTracks reference.*detections.*256/
  );
  expect(ordinalSimilarity).not.toHaveBeenCalled();
});

it.each([
  {name: 'a hole', validity: new Array<number>(1)},
  {name: 'NaN', validity: [NaN]}
])('rejects $name in HOTA validity before similarity', ({validity}) => {
  const similarity = vi.fn(() => 1);
  const prediction = {objectId: [9], validity: [1], complete: 1};
  expect(() =>
    getPerceptionHOTAFramesFromObjectTracks(
      {objectId: [7], validity, complete: 1},
      prediction,
      1,
      similarity
    )
  ).toThrow(/getPerceptionHOTAFramesFromObjectTracks reference\.validity\[0\].*4294967295/);
  expect(similarity).not.toHaveBeenCalled();
});

it('matches tiny positive HOTA similarities independently of prediction order', () => {
  const similarity = 2 ** -55;
  const forward = {
    referenceIds: [7, 19],
    predictionIds: [41, 53],
    similarities: [0, similarity, similarity, 0]
  };
  const reverse = {
    ...forward,
    predictionIds: [53, 41],
    similarities: [similarity, 0, 0, similarity]
  };
  for (const frame of [forward, reverse]) {
    const result = computePerceptionHOTAOnCPU([frame], [similarity]);
    expect(result.hota).toBe(1);
    expect(result.perThreshold[0]).toMatchObject({
      truePositiveCount: 2,
      falsePositiveCount: 0,
      falseNegativeCount: 0,
      detectionAccuracy: 1,
      associationAccuracy: 1,
      localizationAccuracy: similarity
    });
  }
});

it('passes empty stamped selections through to the HOTA scorer', () => {
  const timeline = Uint32Array.of(17, 0, 500, 0);
  const empty = {
    objectId: [],
    validity: [],
    complete: 1,
    timeline: new Uint32Array(),
    frameStamps: new Uint32Array()
  };
  const prediction = {
    objectId: [9],
    validity: [1],
    complete: 1,
    timeline,
    frameStamps: timeline
  };
  const similarity = vi.fn(() => 1);
  const emptySelections = [
    getPerceptionHOTAFramesFromStampedObjectTracks(empty, empty, similarity),
    getPerceptionHOTAFramesFromStampedObjectTracks(empty, prediction, similarity, 'reference')
  ];
  for (const selected of emptySelections) {
    expect(selected).toEqual([]);
    expect(computePerceptionHOTAOnCPU(selected, [0.5]).perThreshold[0]).toMatchObject({
      hota: 0,
      detectionAccuracy: 0,
      associationAccuracy: 0,
      localizationAccuracy: 1,
      truePositiveCount: 0,
      falsePositiveCount: 0,
      falseNegativeCount: 0
    });
  }
  expect(similarity).not.toHaveBeenCalled();
});

it('requires separate physical storage for depth inputs and public outputs, even at disjoint offsets', () => {
  const {graph, buffer, view, depth} = fixture();
  const shared = buffer(272);
  const values = graph.createDataView(shared, {format: 'float32', length: 1});
  const metrics = graph.createDataView(shared, {
    format: 'float32x4',
    length: 1,
    byteOffset: 256
  });
  expect(
    () =>
      new GPUPerceptionMetrics({
        ...depth,
        prediction: {
          ...depth.prediction,
          storage: {kind: 'buffer', values},
          validity: undefined
        },
        reference: {
          ...depth.reference,
          storage: {kind: 'buffer', values: view('float32', 1)},
          validity: undefined
        },
        output: {...depth.output, metrics}
      })
  ).toThrow(
    /score outputs must not share buffers with inputs: output\.metrics conflicts with prediction\.storage\.values/
  );
});

it.each([
  {
    label: 'exact AP threshold',
    size: [1, 1, 3],
    center: [0, 0, 1, 0],
    referenceSize: [1, 1, 3],
    expected: 0.5
  },
  {
    label: 'contained box',
    size: [1, 1, 1],
    center: [2 ** 24, 0, 0, 0],
    referenceSize: [2 ** 26, 2 ** 26, 1],
    expected: 2 ** -52
  },
  {
    label: 'the default 0.40 AP threshold',
    size: [1, 1, 15],
    center: [0, 0, Math.fround(45 / 7), 0],
    referenceSize: [1, 1, 15],
    expected: Math.fround((15 - Math.fround(45 / 7)) / (15 + Math.fround(45 / 7)))
  },
  {
    label: 'the exact half-overlap of different heights',
    size: [1, 1, 5],
    center: [0, 0, 1.5, 0],
    referenceSize: [1, 1, 4],
    expected: 0.5
  },
  {
    label: 'near-face containment with collapsed rounded corners',
    size: [1, 1, 1],
    center: [2 ** 25 - 16, 0, 0, 0],
    referenceSize: [2 ** 26, 2 ** 26, 1],
    expected: 2 ** -52
  }
])('uses representable volume IoU for $label in both input orders', ({
  size,
  center,
  referenceSize,
  expected
}) => {
  const source = `
${BOX_INTERSECTION_WGSL}
@group(0) @binding(0) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1) fn main() {
  let first = vec4f(inputs[0], inputs[1], inputs[2], inputs[3]);
  let second = vec4f(0.0);
  let firstSize = vec3f(inputs[4], inputs[5], inputs[6]);
  let secondSize = vec3f(inputs[7], inputs[8], inputs[9]);
  output[0] = metricBoxIoU(first, firstSize, second, secondSize);
  output[1] = metricBoxIoU(second, secondSize, first, firstSize);
}`;
  const output = new Float32Array(2).fill(NaN);
  for (const reassociate of [false, true]) {
    output.fill(NaN);
    createMetricExecutor(source, reassociate).dispatchWorkgroups('main', 1, {
      0: {
        0: Float32Array.of(...center, ...size, ...referenceSize),
        1: output
      }
    });
    expect(Array.from(output), `reassociated: ${reassociate}`).toEqual([expected, expected]);
  }
});

function createMetricExecutor(source: string, reassociate = false) {
  // Model cancellation of the old floating expansion's residuals under reassociation.
  const lowered = reassociate
    ? source
        .replace('return vec2f(high, low);', 'return vec2f(high, 0.0);')
        .replace('return vec2f(high, (sum - high) + low);', 'return vec2f(high, 0.0);')
    : source;
  const execution = new WgslExec(new WgslParser().parse(lowered));
  // The interpreter uses JavaScript's signed right shift and stores vector
  // complements as float32. Preserve WGSL's unsigned words and carry bits.
  const evaluateBinary = execution._evalBinaryOp.bind(execution);
  execution._evalBinaryOp = (expression, context) => {
    if (expression.operator === '>>') {
      const left = execution.evalExpression(expression.left, context);
      const right = execution.evalExpression(expression.right, context);
      if (
        left instanceof ScalarData &&
        right instanceof ScalarData &&
        left.typeInfo.name === 'u32'
      ) {
        return new ScalarData(left.value >>> right.value, left.typeInfo);
      }
    }
    return evaluateBinary(expression, context);
  };
  const evaluateUnary = execution._evalUnaryOp.bind(execution);
  execution._evalUnaryOp = (expression, context) => {
    if (expression.operator === '~') {
      const value = execution.evalExpression(expression.right, context);
      if (value instanceof VectorData && value.data instanceof Uint32Array) {
        return new VectorData(
          Uint32Array.from(value.data, word => ~word),
          value.typeInfo
        );
      }
    }
    return evaluateUnary(expression, context);
  };
  // The interpreter lacks scalar ldexp. Round once after exact binary scaling.
  execution.builtins.Ldexp = (call, context) => {
    const [valueArgument, exponentArgument] = call.args ?? [];
    const value = execution.evalExpression(valueArgument, context);
    const exponent = execution.evalExpression(exponentArgument, context);
    if (!(value instanceof ScalarData) || !(exponent instanceof ScalarData)) {
      throw new Error('Metric audit requires scalar ldexp operands');
    }
    return new ScalarData(Math.fround(value.value * 2 ** exponent.value), value.typeInfo);
  };
  return execution;
}

function executeMetricKernel(
  nodes: readonly GPUCommandNode[],
  variant: string,
  memory: Record<string, Float32Array | Uint32Array>,
  flushReciprocals = false,
  reassociate = false
) {
  const [kernel] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id.endsWith(`-${variant}`))
  );
  expect(kernel, variant).toBeDefined();
  // Work around the interpreter's phony-assignment handling and workgroup dimension parser.
  const source = kernel.source
    .replace(/^\s*_ = .*;$/gm, '')
    .replace(/@workgroup_size\((\d+)\)/, '@workgroup_size($1, 1, 1)')
    // The interpreter lacks ldexp. For this fixture the power of two and result are normal.
    .replace(
      'ldexp(significand, predictionExponent + referenceExponent - peakExponent)',
      'significand * pow(2.0, f32(predictionExponent + referenceExponent - peakExponent))'
    )
    .replace(
      'ldexp(depthSignificand(significand, significandExponent), scaleExponent)',
      'depthSignificand(significand, significandExponent) * pow(2.0, f32(scaleExponent))'
    );
  const bindings = Object.fromEntries(
    new WgslReflect(source).storage.map(binding => {
      expect(memory[binding.name], binding.name).toBeDefined();
      return [binding.binding, memory[binding.name]];
    })
  );
  const execution = createMetricExecutor(source, reassociate);
  if (flushReciprocals) {
    const evaluateBinary = execution._evalBinaryOp.bind(execution);
    execution._evalBinaryOp = (expression, context) => {
      if (expression.operator === '/') {
        const numerator = execution.evalExpression(expression.left, context);
        const denominator = execution.evalExpression(expression.right, context);
        if (
          numerator instanceof ScalarData &&
          denominator instanceof ScalarData &&
          numerator.typeInfo.name === 'f32' &&
          denominator.typeInfo.name === 'f32'
        ) {
          // Model a binary32 division lowered to multiplication by an FTZ reciprocal.
          const reciprocal = Math.fround(1 / denominator.value);
          return new ScalarData(
            Math.fround(numerator.value * (Math.abs(reciprocal) < 2 ** -126 ? 0 : reciprocal)),
            numerator.typeInfo
          );
        }
      }
      return evaluateBinary(expression, context);
    };
  }
  execution.dispatchWorkgroups(
    kernel.entryPoint,
    [1, 1, 1],
    {0: bindings},
    {constants: kernel.constants}
  );
}

it('keeps finite depth metric terms when a reciprocal of the reference or peak error flushes', () => {
  const {graph, depth, view} = fixture();
  const makeBand = () => ({
    ...depth.prediction,
    storage: {kind: 'buffer' as const, values: view('float32', 2)},
    validity: undefined
  });
  const nodes = new GPUPerceptionMetrics({
    ...depth,
    prediction: makeBand(),
    reference: makeBand()
  }).getCommandNodes(graph);
  const large = 2 ** 127;
  const relativeRows = new Float32Array(2).fill(NaN);
  const squareRows = new Float32Array(2).fill(NaN);
  const faultRows = new Uint32Array(2).fill(0xdeadbeef);
  executeMetricKernel(
    nodes,
    'depth-metric-terms',
    {
      referenceValues: Float32Array.of(1, large),
      errorRows: Float32Array.of(large, large / 2),
      errorMaximum: Float32Array.of(large),
      includedTotal: Uint32Array.of(2),
      relativeRows,
      squareRows,
      faultRows
    },
    true
  );
  // For prediction [1, 0.5] at scale L the packed residuals are L and L/2.
  // Dividing by L gives 1 and 1/2, whose squares sum to 5/4.
  expect.soft(Array.from(squareRows)).toEqual([1, 1 / 4]);
  // Relative errors divided by the two-row population are L/2 and 1/4.
  expect.soft(Array.from(relativeRows)).toEqual([large / 2, 1 / 4]);
  expect(Array.from(faultRows)).toEqual([0, 0]);
});

it('classifies the two packed normal rows by their squared 30-degree predicate', () => {
  const {graph, normals, view} = fixture();
  const props = {
    ...normals,
    prediction: {values: view('float32x3', 2)},
    reference: {values: view('float32x3', 2)}
  };
  const prediction = Float32Array.of(1, 0.5773502588272095, 0, 5, 2.886751413345337, 0);
  const angleRows = new Float32Array(2).fill(NaN);
  const underThirty = new Uint32Array(2).fill(0xdeadbeef);
  const normalFlags = new Uint32Array(2).fill(0xdeadbeef);
  const nodes = new GPUPerceptionMetrics(props).getCommandNodes(graph);
  executeMetricKernel(nodes, 'normal-angles', {
    prediction,
    reference: Float32Array.of(1, 0, 0, 1, 0, 0),
    angleRows,
    normalFlags
  });
  executeMetricKernel(nodes, 'normal-thresholds', {
    angleRows,
    normalFlags,
    underThirty,
    usableAngles: new Float32Array(2),
    underEleven: new Uint32Array(2),
    underTwentyTwo: new Uint32Array(2),
    includedRows: new Uint32Array(2)
  });
  // In the first quadrant with a positive X reference, tan(30 degrees)^2 = 1/3.
  expect(Array.from(underThirty)).toEqual(
    [0, 3].map(offset => Number(3 * prediction[offset + 1] ** 2 < prediction[offset] ** 2))
  );
});

it('keeps the power-of-two fit representable for anticorrelated maximum depths', () => {
  const {graph, depth, view} = fixture();
  const makeBand = () => ({
    ...depth.prediction,
    storage: {kind: 'buffer' as const, values: view('float32', 2)},
    validity: undefined
  });
  const nodes = new GPUPerceptionMetrics({
    ...depth,
    alignment: 'least-squares',
    prediction: makeBand(),
    reference: makeBand()
  }).getCommandNodes(graph);
  const prediction = Float32Array.of(2 ** 50, 2 ** -110);
  const reference = Float32Array.of(2 ** -70, 2 ** 90);
  const predictionMaximum = Float32Array.of(prediction[0]);
  const referenceMaximum = Float32Array.of(reference[1]);
  const productRows = new Float32Array(2).fill(NaN);
  const squaredRows = new Float32Array(2).fill(NaN);
  const productExponents = new Uint32Array(2).fill(0xdeadbeef);
  executeMetricKernel(nodes, 'depth-least-squares-terms', {
    predictionValues: prediction,
    referenceValues: reference,
    predictionMaximum,
    referenceMaximum,
    productRows,
    squaredRows,
    productExponents
  });
  const productSum = Float32Array.of(productRows[0] + productRows[1]);
  const maximumExponent = Uint32Array.of(Math.max(...productExponents));
  const fallbackProducts = new Float32Array(2).fill(NaN);
  executeMetricKernel(nodes, 'depth-least-squares-fallback-products', {
    predictionValues: prediction,
    referenceValues: reference,
    maximumExponent,
    productSum,
    fallbackProducts
  });
  const alignmentScale = Float32Array.of(NaN);
  executeMetricKernel(nodes, 'depth-least-squares-scale', {
    productSum,
    maximumExponent,
    fallbackSum: Float32Array.of(fallbackProducts[0] + fallbackProducts[1]),
    squaredSum: Float32Array.of(squaredRows[0] + squaredRows[1]),
    predictionMaximum,
    referenceMaximum,
    alignmentScale
  });
  // The binary64 products and squares are in range. Round only the fitted result.
  const numerator = prediction[0] * reference[0] + prediction[1] * reference[1];
  const denominator = prediction[0] ** 2 + prediction[1] ** 2;
  expect(alignmentScale[0]).toBe(Math.fround(numerator / denominator));
});

it('matches exhaustive float64 HOTA assignments for seeded rectangular clips', () => {
  const random = createMetricFixtureRandom(0x84ed2461);
  const thresholds = [0.2, 0.51, 0.83];
  for (let scene = 0; scene < 24; scene++) {
    const frames = Array.from({length: scene % 5}, () => {
      const referenceIds = [3, 17, 42, 79].filter(() => random() > 0.27);
      const predictionIds = [23, 9, 81].filter(() => random() > 0.33);
      return {
        referenceIds,
        predictionIds,
        similarities: Array.from({length: referenceIds.length * predictionIds.length}, random)
      };
    });
    const expected = referenceHOTA(frames, thresholds);
    const actual = computePerceptionHOTAOnCPU(frames, thresholds);
    const compare = (value: number, reference: number) => {
      // At most 12 matched edges per clip. Two passes of sums and individual
      // quotients, followed by one square root and the three-threshold mean.
      expect(Math.abs(value - reference), `clip ${scene}`).toBeLessThanOrEqual(64 * Number.EPSILON);
    };
    compare(actual.hota, expected.hota);
    actual.perThreshold.forEach((row, index) => {
      const wanted = expected.perThreshold[index];
      expect(row).toMatchObject({
        threshold: wanted.threshold,
        truePositiveCount: wanted.truePositiveCount,
        falsePositiveCount: wanted.falsePositiveCount,
        falseNegativeCount: wanted.falseNegativeCount
      });
      compare(row.detectionAccuracy, wanted.detectionAccuracy);
      compare(row.associationAccuracy, wanted.associationAccuracy);
      compare(row.localizationAccuracy, wanted.localizationAccuracy);
      compare(row.hota, wanted.hota);
    });
    expect(computePerceptionHOTAOnCPU(frames, thresholds)).toEqual(actual);
  }
});

it('decodes gapped uint64 frame indices and signed int64 times without Number conversion', () => {
  const high = 2 ** 31;
  const timeline = Uint32Array.of(
    17,
    2 ** 21,
    7,
    0xffffffff,
    28,
    2 ** 21,
    0,
    0,
    3,
    high,
    7,
    high - 1
  );
  expect(readPerceptionHOTAFrameTimeline(timeline)).toEqual([
    {frameIndex: 2n ** 53n + 17n, timestampMicroseconds: -4294967289n},
    {frameIndex: 2n ** 53n + 28n, timestampMicroseconds: 0n},
    {
      frameIndex: 2n ** 63n + 3n,
      timestampMicroseconds: 2n ** 63n - 4294967289n
    }
  ]);
  expect(() => readPerceptionHOTAFrameTimeline(timeline.subarray(0, 11))).toThrow(
    /readPerceptionHOTAFrameTimeline timeline\.length/
  );
  const repeatedTime = timeline.slice(0, 8);
  repeatedTime.set(timeline.subarray(2, 4), 6);
  expect(() => readPerceptionHOTAFrameTimeline(repeatedTime)).toThrow(
    /readPerceptionHOTAFrameTimeline timeline frame indices and timestamps must both increase strictly/
  );
});

it('validates packed mask labeling output, input lengths, slot uniqueness and declared capacities', () => {
  const {graph, view} = fixture();
  const complete = view('uint32', 1);
  const mask = {slot: 1, maskLogits: view('float32', 3), complete};
  const props = {
    id: 'label-contract',
    cellCount: 3,
    objectCount: 2,
    frames: [[mask]],
    inputComplete: complete,
    output: {
      labels: view('uint32', 3),
      status: {complete: view('uint32', 1)}
    }
  };
  const numberOfFrames = MAXIMUM_PERCEPTION_MASK_LABEL_FRAME_COUNT;
  const cases: [Partial<typeof props>, RegExp][] = [
    [{frames: []}, /label-contract frames\.length.*256/],
    [
      {frames: Array.from({length: numberOfFrames + 1}, () => [])},
      /label-contract frames\.length.*256/
    ],
    [{cellCount: 0}, /label-contract cellCount.*4194304/],
    [{objectCount: 257}, /label-contract objectCount.*256/],
    [{frames: [[mask, mask, mask]]}, /label-contract frames\[0\]\.length.*2/],
    [{frames: [[mask, mask]]}, /label-contract frames\[0\]\[1\]\.slot must be unique/],
    [{frames: [[{...mask, slot: 2}]]}, /label-contract frames\[0\]\[0\]\.slot.*1/],
    [
      {frames: [[{...mask, maskLogits: view('float32', 2)}]]},
      /label-contract frames\[0\]\[0\]\.maskLogits.*3 rows/
    ],
    [
      {frames: [[{...mask, complete: view('uint32', 2)}]]},
      /label-contract frames\[0\]\[0\]\.complete.*1 rows/
    ],
    [{inputComplete: view('uint32', 2)}, /label-contract inputComplete.*1 rows/],
    [
      {output: {...props.output, labels: view('uint32', 2)}},
      /label-contract output\.labels.*3 rows/
    ],
    [
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /label-contract output\.status\.complete.*1 rows/
    ]
  ];
  for (const [changes, message] of cases) {
    expect(() => new GPUPerceptionMaskLabelStack({...props, ...changes})).toThrow(message);
  }
  const maximumFrames = new GPUPerceptionMaskLabelStack({
    ...props,
    objectCount: MAXIMUM_PERCEPTION_METRIC_INSTANCES,
    cellCount: 1,
    frames: Array.from({length: numberOfFrames}, () => []),
    output: {...props.output, labels: view('uint32', numberOfFrames)}
  });
  expect(maximumFrames.getCommandNodes(graph)).toHaveLength(numberOfFrames + 1);
  expect(
    () =>
      new GPUPerceptionMaskLabelStack({
        ...props,
        cellCount: MAXIMUM_PERCEPTION_METRIC_ROWS,
        frames: [[], []]
      })
  ).toThrow(/label-contract frames\.length \* cellCount.*4194304/);
  const emptyPlanes = new GPUPerceptionLabelMaskStack({
    labels: view('uint32', 1),
    objectCount: 0,
    output: view('uint32', 0)
  });
  expect(emptyPlanes.getCommandNodes(graph)).toEqual([]);
});

it('accepts exact dense-row, instance and AP threshold capacities on the null device', () => {
  const {view, depth, normals, points, boxes} = fixture();
  const maximum = MAXIMUM_PERCEPTION_METRIC_ROWS;
  const band = {
    ...depth.prediction,
    storage: {kind: 'buffer' as const, values: view('float32', maximum)},
    validity: view('uint32', maximum)
  };
  const vectors = {values: view('float32x3', maximum), validity: view('uint32', maximum)};
  expect(
    () => new GPUPerceptionMetrics({...depth, prediction: band, reference: band})
  ).not.toThrow();
  expect(
    () => new GPUPerceptionMetrics({...normals, prediction: vectors, reference: vectors})
  ).not.toThrow();
  expect(
    () =>
      new GPUPerceptionMetrics({
        ...points,
        width: 1,
        height: 1,
        prediction: view('float32x3', MAXIMUM_PERCEPTION_POINT_PREDICTIONS),
        reference: view('uint32', MAXIMUM_PERCEPTION_METRIC_INSTANCES)
      })
  ).not.toThrow();
  const thresholds = view('float32', MAXIMUM_PERCEPTION_METRIC_THRESHOLDS);
  expect(
    () =>
      new GPUPerceptionMetrics({
        ...boxes,
        averagePrecision: {...boxes.averagePrecision, thresholds},
        output: {...boxes.output, averagePrecision: view('float32', thresholds.length)}
      })
  ).not.toThrow();
});

it.each([
  false,
  true
])('distinguishes packed normals at strict cutoffs with reassociation=%s', reassociate => {
  const {graph, normals, view} = fixture();
  const prediction = Float32Array.of(
    4,
    0.7956494688987732,
    0,
    5,
    0.9945618510246277,
    0,
    4,
    1.656854271888733,
    0,
    5,
    2.0710678100585938,
    0,
    1,
    0.5773502588272095,
    0,
    5,
    2.886751413345337,
    0
  );
  const rowCount = prediction.length / 3;
  const nodes = new GPUPerceptionMetrics({
    ...normals,
    prediction: {values: view('float32x3', rowCount)},
    reference: {values: view('float32x3', rowCount)}
  }).getCommandNodes(graph);
  const angleRows = new Float32Array(rowCount).fill(NaN);
  const normalFlags = new Uint32Array(rowCount).fill(0xdeadbeef);
  const underEleven = new Uint32Array(rowCount).fill(0xdeadbeef);
  const underTwentyTwo = new Uint32Array(rowCount).fill(0xdeadbeef);
  const underThirty = new Uint32Array(rowCount).fill(0xdeadbeef);
  executeMetricKernel(
    nodes,
    'normal-angles',
    {
      prediction,
      reference: Float32Array.from(prediction, (_, index) => Number(index % 3 === 0)),
      angleRows,
      normalFlags
    },
    false,
    reassociate
  );
  executeMetricKernel(nodes, 'normal-thresholds', {
    angleRows,
    normalFlags,
    underEleven,
    underTwentyTwo,
    underThirty,
    includedRows: new Uint32Array(rowCount),
    usableAngles: new Float32Array(rowCount)
  });
  const slopes = Array.from(
    {length: rowCount},
    (_, row) => prediction[row * 3 + 1] / prediction[row * 3]
  );
  expect
    .soft(Array.from(underEleven))
    .toEqual(slopes.map(slope => Number(slope < Math.tan(Math.PI / 16))));
  expect
    .soft(Array.from(underTwentyTwo))
    .toEqual(slopes.map(slope => Number(slope < Math.tan(Math.PI / 8))));
  expect.soft(Array.from(underThirty)).toEqual(slopes.map(slope => Number(3 * slope ** 2 < 1)));
});

it('keeps a unit least-squares fit when reciprocal lowering flushes the depth maximum', () => {
  const {graph, depth, view} = fixture();
  const band = () => ({
    ...depth.prediction,
    storage: {kind: 'buffer' as const, values: view('float32', 1)},
    validity: undefined
  });
  const nodes = new GPUPerceptionMetrics({
    ...depth,
    alignment: 'least-squares',
    prediction: band(),
    reference: band()
  }).getCommandNodes(graph);
  const large = Float32Array.of(2 ** 127);
  const productRows = Float32Array.of(NaN);
  const squaredRows = Float32Array.of(NaN);
  const productExponents = Uint32Array.of(0xdeadbeef);
  executeMetricKernel(
    nodes,
    'depth-least-squares-terms',
    {
      predictionValues: large,
      referenceValues: large,
      predictionMaximum: large,
      referenceMaximum: large,
      productRows,
      squaredRows,
      productExponents
    },
    true
  );
  const alignmentScale = Float32Array.of(NaN);
  executeMetricKernel(
    nodes,
    'depth-least-squares-scale',
    {
      productSum: productRows,
      squaredSum: squaredRows,
      maximumExponent: productExponents,
      fallbackSum: Float32Array.of(1),
      predictionMaximum: large,
      referenceMaximum: large,
      alignmentScale
    },
    true
  );
  expect.soft(productRows[0]).toBe(1);
  expect.soft(squaredRows[0]).toBe(1);
  expect(alignmentScale[0]).toBe(1);
});

it('retains HOTA matches whose unscaled weights round below the smallest positive double', () => {
  const similarity = Number.MIN_VALUE;
  for (const {predictionIds, similarities} of [
    {predictionIds: [41, 53], similarities: [0, similarity, similarity, 0]},
    {predictionIds: [53, 41], similarities: [similarity, 0, 0, similarity]}
  ]) {
    const first = {referenceIds: [7, 19], predictionIds, similarities};
    const second = {...first, similarities: [0, 0, 0, 0]};
    const score = computePerceptionHOTAOnCPU([first, second], [similarity]);
    // Each chosen pair occurs once across two occurrences of each track.
    expect.soft(score.hota).toBe(1 / 3);
    expect.soft(score.perThreshold[0]).toMatchObject({
      truePositiveCount: 2,
      falsePositiveCount: 2,
      falseNegativeCount: 2,
      associationAccuracy: 1 / 3,
      detectionAccuracy: 1 / 3
    });
  }
});

it('scores 257 distinct stamped tracks spread across two legal frame populations', () => {
  const timeline = Uint32Array.of(0, 0, 0, 0, 1, 0, 500_000, 0);
  const slotCount = 257;
  const objectId = Uint32Array.from({length: 2 * slotCount}, (_, row) => Math.floor(row / 2));
  const validity = Uint32Array.from({length: objectId.length}, (_, row) =>
    Number((row % 2 === 0) === objectId[row] < 129)
  );
  const frameStamps = Uint32Array.from(
    {length: slotCount * timeline.length},
    (_, word) => timeline[word % timeline.length]
  );
  const tracks = {timeline, frameStamps, objectId, validity, complete: 1};
  const frames = getPerceptionHOTAFramesFromStampedObjectTracks(
    tracks,
    tracks,
    (_referenceFrame, _predictionFrame, referenceSlot, predictionSlot) =>
      Number(referenceSlot === predictionSlot)
  );
  expect(frames.map(frame => frame.referenceIds.length)).toEqual([129, 128]);
  const result = computePerceptionHOTAOnCPU(frames, [0.5]);
  expect(result.hota).toBe(1);
  expect(result.perThreshold[0]).toMatchObject({
    truePositiveCount: 257,
    falsePositiveCount: 0,
    falseNegativeCount: 0
  });
});
