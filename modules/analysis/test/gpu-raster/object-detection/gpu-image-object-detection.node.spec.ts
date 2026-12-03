// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphVectorFormat, GraphDataView, GraphVectorView} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUImageObjectDetection,
  GPUImageObjectDetectionOperation,
  getGPUImageObjectDetectionParameterValues,
  getImageObjectDetectionWeightLayout,
  type GPUImageObjectDetectionProps,
  type ImageObjectDetectionModel
} from '../../../src/raster-analysis/object-detection/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  DEFORMABLE_FIXTURE,
  deformableAttentionOnCPU,
  selectDetectionsOnCPU
} from './object-detection-reference';

function fixture(
  model: ImageObjectDetectionModel = 'nano',
  maximumBufferBytes?: number,
  maxStorageBufferBindingSize?: number
) {
  const context = createKernelAuditContext('object-detection');
  const {device, view} = context;
  Object.defineProperty(device, 'limits', {
    value: {
      ...device.limits,
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256,
      maxStorageBufferBindingSize:
        maxStorageBufferBindingSize ?? device.limits.maxStorageBufferBindingSize
    }
  });
  const side = model === 'nano' ? 384 : 512;
  const layout = getImageObjectDetectionWeightLayout({model, maximumBufferBytes});
  const grid: GPURasterMetadata = {
    width: side,
    height: side,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'area'
  };
  const makeBand = (id: string): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', side ** 2)}
  });
  const props: GPUImageObjectDetectionProps = {
    id: 'rf-test',
    device,
    grid,
    model,
    image: [makeBand('red'), makeBand('green'), makeBand('blue')],
    weights: {
      buffers: layout.bufferLengths.map(length => view('float32', length)),
      maximumBufferBytes
    },
    parameters: view('float32', 7),
    output: {
      boxes: view('float32x4', 300),
      scores: view('float32', 300),
      classIds: view('uint32', 300),
      queryIds: view('uint32', 300),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  return {...context, props, layout};
}

it.each([
  'nano',
  'small'
] as const)('declares stock %s topology and a sufficient command budget', model => {
  const {device, graph, props, layout} = fixture(model);
  try {
    expect(layout.tensors['backbone.pos_embed'].shape).toEqual([
      (props.grid.width / 16) ** 2 + 1,
      384
    ]);
    expect(layout.tensors['backbone.patch_embed.proj.weight'].shape).toEqual([768, 384]);
    expect(layout.tensors['class_embed.weight'].shape).toEqual([256, 91]);
    expect(
      layout.tensors['transformer.decoder.layers.1.cross_attn.sampling_offsets.weight'].shape
    ).toEqual([256, 64]);
    expect(Object.hasOwn(layout.tensors, 'transformer.decoder.layers.2.linear2.weight')).toBe(
      model === 'small'
    );
    expect(Object.values(layout.tensors).every(({offset}) => offset % 64 === 0)).toBe(true);
    const before = getAuditResourceCounts({device, graph});
    const producer = new GPUImageObjectDetection(props);
    expect(getAuditResourceCounts({device, graph})).toEqual(before);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.length).toBeGreaterThan(250);
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    expect(producer.getCommandNodes(graph)).toBe(nodes);
  } finally {
    device.destroy();
  }
});

it('checks packed formats, exact lengths, shape, licences, parameter limits and aliasing', () => {
  const {device, graph, view, props} = fixture();
  const refusal = (changes: Partial<GPUImageObjectDetectionProps>, message: RegExp) =>
    expect(() => new GPUImageObjectDetection({...props, ...changes})).toThrow(
      new RegExp(`^rf-test.*${message.source}`)
    );
  try {
    refusal({model: 'xl' as ImageObjectDetectionModel}, /model must be 'nano' or 'small'/);
    refusal({grid: {...props.grid, width: 383}}, /grid.width.*384/);
    refusal({grid: {...props.grid, height: 512}}, /grid.height.*384/);
    refusal({grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}}, /grid.affine.*determinant/);
    refusal({grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}}, /grid.affine.*finite/);
    const malformedAffine = [1, 0, null, 0, 1, 0] as unknown as GPURasterMetadata['affine'];
    refusal({grid: {...props.grid, affine: malformedAffine}}, /grid.affine.*finite numeric/);
    expect(() =>
      getGPUImageObjectDetectionParameterValues({...props.grid, affine: malformedAffine})
    ).toThrow(/^image-object-detection.*grid.affine.*finite numeric/);
    refusal(
      {grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}},
      /grid.coordinateReferenceSystem.*planar linear/
    );
    const projectedGrid = {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}};
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {kind: 'crs', id: 'utm', crs: 'EPSG:32610'}
    } as const;
    refusal(
      {grid: projectedGrid, spatialContext},
      /grid.coordinateReferenceSystem.*spatialContext.frame.crs/
    );
    expect(
      () =>
        new GPUImageObjectDetection({
          ...props,
          grid: projectedGrid,
          spatialContext: {
            ...spatialContext,
            frame: {kind: 'crs', id: 'mercator', crs: 'epsg:3857'}
          }
        })
    ).not.toThrow();
    refusal(
      {grid: {...props.grid, pixelInterpretation: 'edge' as 'point'}},
      /pixelInterpretation.*area.*point/
    );
    refusal({classCount: 257}, /classCount.*256/);
    refusal({weights: {buffers: []}}, /weights.buffers.*rows/);
    refusal({weights: {...props.weights, maximumBufferBytes: 256}}, /weights.*bytes.*at most/);
    refusal({parameters: view('float32', 6)}, /parameters.*7 rows/);
    refusal(
      {parameters: view('uint32', 7) as unknown as GraphDataView<'float32'>},
      /parameters.*packed.*float32/
    );
    refusal(
      {image: [{...props.image[0], noDataValue: 0}, props.image[1], props.image[2]]},
      /image\[0\].*noDataValue/
    );
    refusal(
      {image: [{...props.image[0], validity: view('uint32', 1)}, props.image[1], props.image[2]]},
      /image\[0\].validity.*147456/
    );
    refusal(
      {output: {...props.output, boxes: view('float32x4', 301)}},
      /output.boxes capacity.*300/
    );
    refusal({output: {...props.output, scores: view('float32', 299)}}, /output.scores.*300 rows/);
    refusal(
      {output: {...props.output, status: {...props.output.status, count: view('uint32', 2)}}},
      /status.count.*1 rows/
    );
    const unsupportedStatus = {...props.output.status, approximation: view('uint32', 1)};
    refusal({output: {...props.output, status: unsupportedStatus}}, /status.approximation/);
    refusal(
      {output: {...props.output, queryIds: props.output.classIds}},
      /classIds.*queryIds|queryIds.*classIds/
    );
    const sharedScores = props.image[0].storage.values;
    const scores = graph.createDataView(sharedScores.buffer, {format: 'float32', length: 300});
    refusal({output: {...props.output, scores}}, /output.scores.*red/);
    expect(() => getGPUImageObjectDetectionParameterValues(props.grid, NaN)).toThrow(
      /^image-object-detection.*scoreThreshold.*\[0, 1\]/
    );
  } finally {
    device.destroy();
  }
});

it('preflights tiled decoder attention before graph resources are registered', () => {
  const fourMiB = 4 * 1024 * 1024;
  const {device, graph, props} = fixture('nano', fourMiB, fourMiB);
  try {
    const before = getAuditResourceCounts({device, graph});
    expect(() => new GPUImageObjectDetection(props)).toThrow(
      /^rf-test decoder self-attention.*attention summary scratch/
    );
    expect(getAuditResourceCounts({device, graph})).toEqual(before);
  } finally {
    device.destroy();
  }
});

it('snapshots bindings and emits box-relative, half-pixel deformable sampling', () => {
  const {device, graph, props, view} = fixture();
  try {
    const producer = new GPUImageObjectDetection(props);
    const capturedParameters = props.parameters;
    const capturedBoxes = props.output.boxes;
    props.parameters = view('float32', 2);
    props.output.boxes = view('float32x4', 1);
    props.grid.width = 1;
    const nodes = producer.getCommandNodes(graph);
    const selectedNodes = nodes.filter(node =>
      /deformable-sampling|prepare-affine-boxes|publish-detections/.test(node.id)
    );
    const sources = getGPUCommandNodeKernelSources(selectedNodes);
    const source = sources.map(entry => entry.source).join('\n');
    expect(source).toContain('center + learned * extent * 0.25');
    expect(source).toContain('normalized * 24.0 - vec2f(0.5)');
    expect(source).toContain('first * 384.0');
    expect(source).toContain(
      'maximum = origin + max(columnFirst, columnLast) + max(rowFirst, rowLast)'
    );
    expect(
      selectedNodes.some(node =>
        node.resources?.some(
          resource => 'buffer' in resource && resource.buffer === capturedParameters
        )
      )
    ).toBe(true);
    expect(
      selectedNodes.some(node =>
        node.resources?.some(resource => 'buffer' in resource && resource.buffer === capturedBoxes)
      )
    ).toBe(true);
  } finally {
    device.destroy();
  }
});

it('validates the operation and forwards distinct RGB and validity views through lowering', () => {
  const {device, graph, props, view} = fixture();
  try {
    const options = {
      device,
      grid: props.grid,
      image: [{values: 'red', validity: 'red-mask'}, {values: 'green'}, {values: 'blue'}] as const,
      weights: {buffers: props.weights.buffers.map((_, index) => `shard-${index}`)},
      parameters: 'parameters',
      outputCapacity: 300,
      output: {
        boxes: 'boxes',
        scores: 'scores',
        classIds: 'classIds',
        queryIds: 'queryIds',
        status: {
          count: 'count',
          requiredCount: 'requiredCount',
          overflow: 'overflow',
          invalidCount: 'invalidCount',
          complete: 'complete'
        }
      }
    };
    const sparseImage = new Array<(typeof options.image)[number]>(3);
    sparseImage[0] = options.image[0];
    sparseImage[2] = options.image[2];
    expect(
      () =>
        new GPUImageObjectDetectionOperation({
          ...options,
          image: sparseImage as unknown as typeof options.image
        })
    ).toThrow(/^image-object-detection.*image\[1\].*graph value name/);
    expect(
      () =>
        new GPUImageObjectDetectionOperation({
          ...options,
          grid: {...options.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}
        })
    ).toThrow(/^image-object-detection.*grid.coordinateReferenceSystem.*planar linear/);
    expect(() => new GPUImageObjectDetectionOperation({...options, outputCapacity: 0})).toThrow(
      /^image-object-detection.*outputCapacity.*300/
    );

    const operation = new GPUImageObjectDetectionOperation(options);
    const redMask = view('uint32', props.grid.width * props.grid.height);
    const [red, green, blue] = props.image.map(band => band.storage.values);
    const bindings: Record<string, GraphDataView> = {
      red,
      green,
      blue,
      'red-mask': redMask,
      parameters: props.parameters,
      ...Object.fromEntries(
        props.weights.buffers.map((weight, index) => [`shard-${index}`, weight])
      ),
      boxes: props.output.boxes,
      scores: props.output.scores,
      classIds: props.output.classIds,
      queryIds: props.output.queryIds,
      ...props.output.status
    };
    const unexpectedPort = (): never => {
      throw new Error('Expected a vector operation');
    };
    const lowered = operation.createNodes({
      graph,
      resolveVector: <Format extends GPUGraphVectorFormat>(port: string) =>
        ({
          data: [bindings[operation.ports[port]]]
        }) as unknown as GraphVectorView<Format>,
      resolveScalar: unexpectedPort,
      resolveTexture: unexpectedPort,
      resolveTextureView: unexpectedPort
    });
    expect(lowered).toBeInstanceOf(GPUImageObjectDetection);
    if (!(lowered instanceof GPUImageObjectDetection)) throw new Error('Expected image detection');
    recordWGSLKernelNodes(graph);
    const patch = lowered.getCommandNodes(graph).find(node => node.id.includes('-patch-input-'));
    expect(patch).toBeDefined();
    const record = getWGSLKernelNodeRecord(graph, patch!.id);
    expect(record?.bindings.map(binding => [binding.name, binding.view]).slice(0, 4)).toEqual([
      ['red', red],
      ['green', green],
      ['blue', blue],
      ['redMask', redMask]
    ]);
    operation.destroy();
  } finally {
    device.destroy();
  }
});

it('checks the oracle against independent weighted half-pixel, zero-padding and affine calculations', () => {
  const {values, references, offsets, logits, expected} = DEFORMABLE_FIXTURE;
  const [sampled] = deformableAttentionOnCPU(values, 2, references, offsets, logits, 2);
  // Head 0 takes the y midpoint in two columns with weights 1:3. Head 1 uses one
  // half-covered column and one completely off-grid sample at equal weights.
  sampled.forEach((value, channel) => expect(value).toBeCloseTo(expected[channel], 12));
  const {detections, invalidCount} = selectDetectionsOnCPU(
    [
      [0, 0.5, 0.5, 0.5],
      [2, 0.5, 0.2, 0.2]
    ],
    [
      [2, 2, 0],
      [-1, -1, -1]
    ],
    4,
    [2, 1, 10, 1, -2, 20],
    'point',
    0.5
  );
  expect(invalidCount).toBe(0);
  expect(detections.map(({classId, queryId, bounds}) => [classId, queryId, bounds])).toEqual([
    [0, 0, [9.5, 14.5, 13.5, 19.5]],
    [1, 0, [9.5, 14.5, 13.5, 19.5]]
  ]);
});

it('models saturated float32 scores, whole-query rejection and counts at the publication boundary', () => {
  const {detections, invalidCount} = selectDetectionsOnCPU(
    [
      [0.25, 0.25, 0.25, 0.25],
      [0.75, 0.75, 0.25, 0.25],
      [0.5, 0.5, 0.25, 0.25],
      [NaN, 0.5, 0.25, 0.25]
    ],
    [
      [20, -1],
      [21, -1],
      [NaN, 2],
      [3, 3]
    ],
    4,
    [1, 0, 0, 0, 1, 0],
    'area',
    0.5
  );
  expect(invalidCount).toBe(2);
  expect(detections.map(({queryId, classId, score}) => [queryId, classId, score])).toEqual([
    [0, 0, 1],
    [1, 0, 1]
  ]);
});

it('counts the stock 300-pair limit before clipping and never promotes rank 301', () => {
  const boxes = Array.from({length: 300}, () => [0.5, 0.5, 0.125, 0.125]);
  const logits = Array.from({length: 300}, () => [0, 0]);
  const detect = () => selectDetectionsOnCPU(boxes, logits, 384, [1, 0, 0, 0, 1, 0], 'area', 0.4);
  const first = detect();
  expect(first.detections).toHaveLength(300);
  expect(first.detections[299]).toMatchObject({queryId: 149, classId: 1, score: 0.5});
  boxes[0][0] = 2;
  const clipped = detect();
  expect(clipped.invalidCount).toBe(0);
  expect(clipped.detections).toHaveLength(298);
  expect(clipped.detections[0]).toMatchObject({queryId: 1, classId: 0});
  expect(clipped.detections[297]).toMatchObject({queryId: 149, classId: 1});
});
