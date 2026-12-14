// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  GPUGraph,
  GPUGraphCompiler,
  gpuGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUVector} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getDFineObjectDetectionHeadWeightLayout,
  type DFineObjectDetectionHeadModel
} from '../../../src/raster-analysis/object-detection/dfine/dfine-head-parameters';
import {
  GPUDFineObjectDetectionHead,
  type GPUDFineObjectDetectionHeadProps
} from '../../../src/raster-analysis/object-detection/dfine/gpu-d-fine-object-detection-head';
import {
  GPUDFineObjectDetectionHeadOperation,
  type DFineObjectDetectionHeadOperationProps
} from '../../../src/raster-analysis/object-detection/dfine/gpu-d-fine-object-detection-head-operation';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  DFINE_COLLAPSED_WORLD_GRID,
  DFINE_TEST_GRID,
  makeDFineHeadInputs,
  makeSaturatedDFineHeadInputs,
  referenceDFineHead,
  referenceDFineHeadQuery
} from './dfine-head-reference';

function fixture(
  model: DFineObjectDetectionHeadModel = 'nano',
  classCount = 2,
  maximumBufferBytes = 140_000
) {
  const context = createKernelAuditContext('dfine-head');
  const {device, view} = context;
  Object.defineProperty(device, 'limits', {
    value: {
      ...device.limits,
      minStorageBufferOffsetAlignment: 256,
      maxBindingsPerBindGroup: 1000,
      maxBindGroups: 4
    }
  });
  const layout = getDFineObjectDetectionHeadWeightLayout({model, classCount, maximumBufferBytes});
  const hiddenWidth = model === 'nano' ? 128 : 256;
  const decoderQueries = Array.from({length: 3}, () => view('float32', 300 * hiddenWidth));
  const weightViews = layout.bufferLengths.map(length => view('float32', length));
  const props: GPUDFineObjectDetectionHeadProps = {
    id: 'dfine-test',
    device,
    grid: DFINE_TEST_GRID,
    model,
    classCount,
    decoderQueries,
    referenceBoxes: view('float32', 1200),
    weights: {buffers: weightViews, maximumBufferBytes},
    parameters: view('float32', 7),
    output: {
      boxes: view('float32x4', 2),
      scores: view('float32', 2),
      classIds: view('uint32', 2),
      queryIds: view('uint32', 2),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  return {...context, props, layout, decoderQueries, weightViews};
}

it('checks the sparse reference against hand-derived bin means, box edges, and ranking', () => {
  const inputs = makeDFineHeadInputs(128);
  const query = referenceDFineHeadQuery(inputs, 128, 0);
  // The right side has masses 16, 8, 4, 2 at bins 24, 32, 16, 1. Its other 29 bins
  // have unit mass. Left, top and bottom integrate to -7/10, 2/17 and 1/17.
  const rightMean = (15 * (3 ** (8 / 15) - 1) + 26) / 59;
  const rightEdge = 11 / 12 + rightMean / 8;
  // The initial extent is 1/2 by 1/4, so only the horizontal corrections use 1/8.
  [121 / 240, -1 / 136, rightEdge, 69 / 272].forEach((edge, index) => {
    expect(query.edges?.[index]).toBeCloseTo(edge, 7);
  });
  // Rank coefficients contribute (-8 + 2 + 2 + 1.5)/59 and the mean adds 7.5/59.
  const quality = 4 / 5 + 1 / 17 + 5 / 59 + Math.fround(-0.22);
  expect(query.scores[0]).toBeCloseTo(1 / (1 + Math.exp(-2 - quality)), 6);
  expect(query.scores[1]).toBeCloseTo(1 / (1 + Math.exp(1 - quality)), 6);
  const selected = referenceDFineHead(inputs, 128, DFINE_TEST_GRID, 0.5, 2);
  expect(selected.rows.map(({queryId, classId}) => [queryId, classId])).toEqual([
    [299, 0],
    [0, 0]
  ]);
  const pixelBox = selected.rows[1].pixelBox;
  expect(pixelBox?.[0]).toBeCloseTo((640 * 121) / 240, 4);
  expect(pixelBox?.[1]).toBe(0);
  expect(pixelBox?.[2]).toBeCloseTo(640 * rightEdge, 4);
  expect(pixelBox?.[3]).toBeCloseTo((640 * 69) / 272, 4);
  expect(selected.status).toEqual({
    count: 2,
    requiredCount: 3,
    overflow: 1,
    invalidCount: 0,
    complete: 0
  });
});

it('excludes out-of-domain references and clears every status word on an invalid frame', () => {
  const inputs = makeDFineHeadInputs(128);
  for (const invalidCenter of [1.25, Number.NaN]) {
    inputs.referenceBoxes[0] = invalidCenter;
    const result = referenceDFineHead(inputs, 128, DFINE_TEST_GRID, 0.5, 2);
    expect(result.rows.map(({queryId}) => queryId)).toEqual([299, 299]);
    expect(result.status).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      invalidCount: 1,
      complete: 0
    });
    expect(referenceDFineHeadQuery(inputs, 128, 0).scores[0]).toBeGreaterThan(0.9);
  }
  inputs.referenceBoxes[0] = 0.5;
  const invalidFrame = {
    rows: [],
    status: {count: 0, requiredCount: 0, overflow: 0, invalidCount: 0, complete: 0}
  };
  expect(referenceDFineHead(inputs, 128, DFINE_TEST_GRID, Number.NaN, 2)).toEqual(invalidFrame);
  const singularGrid = {...DFINE_TEST_GRID, affine: [1, 1, 0, 1, 1, 0]} as const;
  expect(referenceDFineHead(inputs, 128, singularGrid, 0.9, 2)).toEqual(invalidFrame);
  inputs.scoreBiases[0] = Number.NaN;
  expect(referenceDFineHead(inputs, 128, DFINE_TEST_GRID, 0.9, 2)).toEqual(invalidFrame);
});

it('counts float32 world collapse without admitting a live pixel row', () => {
  const inputs = makeDFineHeadInputs(128);
  // At 6000000 the nearest distinct float32 words are 0.5 away. The whole tile spans
  // 0.16 horizontally, and one of the 300 decoded boxes lies entirely outside the tile.
  expect(referenceDFineHead(inputs, 128, DFINE_COLLAPSED_WORLD_GRID, 0.5, 2)).toEqual({
    rows: [],
    status: {count: 0, requiredCount: 0, overflow: 0, invalidCount: 299, complete: 0}
  });
});

it('ranks equal float32 sigmoid keys by query index at capacity one', () => {
  const inputs = makeSaturatedDFineHeadInputs(128);
  const first = referenceDFineHeadQuery(inputs, 128, 0);
  const last = referenceDFineHeadQuery(inputs, 128, 299);
  expect([first.logits[0], last.logits[0]]).toEqual([20, 23]);
  expect([first.scores[0], last.scores[0]]).toEqual([1, 1]);
  const result = referenceDFineHead(inputs, 128, DFINE_TEST_GRID, 0.9999999, 1);
  expect(result.rows.map(({queryId, classId, score}) => [queryId, classId, score])).toEqual([
    [0, 0, 1]
  ]);
  expect(result.status).toEqual({
    count: 1,
    requiredCount: 2,
    overflow: 1,
    invalidCount: 0,
    complete: 0
  });
});

it.each([
  'nano',
  'small'
] as const)('plans %s tensors and captures views before graph declaration', model => {
  const {device, graph, props, layout, view, decoderQueries, weightViews} = fixture(
    model,
    256,
    350_000
  );
  try {
    const hiddenWidth = model === 'nano' ? 128 : 256;
    expect(layout.tensors['pre_bbox_head.layers.2.weight'].shape).toEqual([hiddenWidth, 4]);
    expect(layout.tensors['dec_bbox_head.2.layers.2.weight'].shape).toEqual([hiddenWidth, 132]);
    expect(layout.tensors['dec_score_head.2.weight'].shape).toEqual([hiddenWidth, 256]);
    expect(layout.tensors['decoder.lqe_layers.2.reg_conf.layers.0.weight'].shape).toEqual([20, 64]);
    expect(Object.values(layout.tensors).every(tensor => tensor.offset % 64 === 0)).toBe(true);
    expect(layout.bufferLengths.every(length => length * 4 <= 350_000)).toBe(true);
    expect(layout.bufferLengths.length).toBeGreaterThan(1);

    const replacement = view('float32', hiddenWidth * 300);
    const originalQuery = decoderQueries[1];
    const pixelBoxes = view('float32x4', 2);
    props.output.pixelBoxes = pixelBoxes;
    const before = getAuditResourceCounts({device, graph});
    const producer = new GPUDFineObjectDetectionHead(props);
    expect(getAuditResourceCounts({device, graph})).toEqual(before);
    decoderQueries[1] = replacement;
    weightViews[0] = replacement;
    props.classCount = 1;
    props.output.status.requiredCount = props.output.status.count;
    props.output.pixelBoxes = undefined;
    recordWGSLKernelNodes(graph);
    const nodes = producer.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
    expect(producer.getCommandNodes(graph)).toBe(nodes);
    const getRecord = (stage: string) => {
      const node = nodes.find(candidate => candidate.id.includes(`-${stage}-`));
      return node && getWGSLKernelNodeRecord(graph, node.id);
    };
    expect(
      getRecord('residual-sum')?.bindings.find(binding => binding.name === 'first')?.view
    ).toBe(originalQuery);
    const integration = getRecord('integrate-corner-distributions');
    expect(integration?.body).toContain('index * 33u');
    expect(integration?.body).toContain('index * 5u');
    expect(integration?.declarations).toContain('array<f32, 33>');
    expect(getRecord('initial-reference-boxes')?.body).toContain('var probability = -1.0');
    expect(integration?.body).toContain('distances[distancesOffset + index] = -5.0');
    expect(getRecord('decode-corner-distances')?.body).toMatch(
      /any\(center == vec2f\(-1\.0\)\)[\s\S]*?any\(nearCorrection == vec2f\(-5\.0\)\)[\s\S]*?boxes\[outputWord \+ 3u\] = 0\.0;\s+return;\s+\}\s+let unit/
    );
    const records = nodes.map(node => getWGSLKernelNodeRecord(graph, node.id));
    expect(records.some(record => /bitcast<f32>\(0x7fc00000u\)/.test(record?.source ?? ''))).toBe(
      false
    );
    const scoreBias = getRecord('check-score-bias')?.bindings[0].view;
    expect(scoreBias).toBeDefined();
    const scoreAffine = records.find(
      record =>
        record?.id.endsWith('-compute') &&
        record.bindings.some(binding => binding.name === 'bias' && binding.view === scoreBias)
    );
    const scoreStatus = records
      .find(record => record?.id === `${scoreAffine?.operation}-publish-status`)
      ?.bindings.find(binding => binding.name === 'complete')?.view;
    expect(scoreStatus).toBeDefined();
    expect(
      records.some(
        record =>
          record?.id.includes('-check-neural-status-') && record.bindings[0].view === scoreStatus
      )
    ).toBe(true);
    expect(getRecord('quality-adjusted-class-logits')?.body).toContain('index / 256u');
    expect(
      getRecord('publish-pixel-boxes')?.bindings.find(binding => binding.name === 'pixelBoxes')
        ?.view
    ).toBe(pixelBoxes);
  } finally {
    device.destroy();
  }
});

it('rejects invalid model, port layouts, aliases, and device limits with named errors', () => {
  const {device, graph, view, buffer, props, layout} = fixture();
  const reject = (overrides: Partial<GPUDFineObjectDetectionHeadProps>, message: RegExp) => {
    expect(() => new GPUDFineObjectDetectionHead({...props, ...overrides})).toThrow(
      new RegExp(`^dfine-test.*${message.source}`)
    );
  };
  try {
    reject({model: 'large' as DFineObjectDetectionHeadModel}, /model must be 'nano' or 'small'/);
    reject({grid: {...props.grid, width: 639}}, /grid.width.*640/);
    reject({grid: {...props.grid, height: 641}}, /grid.height.*640/);
    reject({grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}}, /grid.affine.*determinant/);
    reject({classCount: 0}, /classCount.*256/);
    reject({decoderQueries: props.decoderQueries.slice(1)}, /decoderQueries.*3 rows/);
    reject(
      {decoderQueries: [view('float32', 300 * 127), ...props.decoderQueries.slice(1)]},
      /decoderQueries\[0\].*38400 rows/
    );
    reject(
      {referenceBoxes: view('uint32', 1200) as unknown as GraphDataView<'float32'>},
      /referenceBoxes.*packed.*float32/
    );
    reject({referenceBoxes: view('float32', 1199)}, /referenceBoxes.*1200 rows/);
    reject({parameters: view('float32', 6)}, /parameters.*7 rows/);
    reject(
      {weights: {...props.weights, maximumBufferBytes: 4_194_305}},
      /weights.maximumBufferBytes.*4194304/
    );
    reject(
      {weights: {...props.weights, maximumBufferBytes: 32}},
      /weights.pre_bbox_head.layers.0.weight bytes.*32/
    );
    reject({weights: {...props.weights, buffers: []}}, /weights.buffers.*rows/);
    reject(
      {
        weights: {
          ...props.weights,
          buffers: [view('float32', 1), ...props.weights.buffers.slice(1)]
        }
      },
      /weights.buffers\[0\].*rows/
    );
    const shardLength = layout.bufferLengths[0];
    const misaligned = graph.createDataView(buffer(shardLength * 4 + 4), {
      format: 'float32',
      byteOffset: 4,
      length: shardLength
    });
    reject(
      {weights: {...props.weights, buffers: [misaligned, ...props.weights.buffers.slice(1)]}},
      /weights.buffers\[0\].byteOffset.*256/
    );
    reject(
      {output: {...props.output, boxes: view('float32x4', 301)}},
      /output.boxes capacity.*300/
    );
    reject({output: {...props.output, scores: view('float32', 1)}}, /output.scores.*2 rows/);
    reject(
      {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
      /output.status.complete.*1 rows/
    );
    const unsupported = {...props.output.status, candidateOverflow: view('uint32', 1)};
    reject({output: {...props.output, status: unsupported}}, /output.status.*candidateOverflow/);
    reject(
      {output: {...props.output, queryIds: props.output.classIds}},
      /output.classIds.*output.queryIds.*overlap/
    );
    const borrowedScores = graph.createDataView(props.referenceBoxes.buffer, {
      format: 'float32',
      length: 2
    });
    reject({output: {...props.output, scores: borrowedScores}}, /output.scores.*referenceBoxes/);
    reject(
      {
        output: {
          ...props.output,
          pixelBoxes: view('float32', 2) as unknown as GraphDataView<'float32x4'>
        }
      },
      /output.pixelBoxes.*packed.*float32x4/
    );
    reject(
      {output: {...props.output, pixelBoxes: view('float32x4', 3)}},
      /output.pixelBoxes.*2 rows/
    );
    reject(
      {output: {...props.output, pixelBoxes: props.output.boxes}},
      /output.boxes.*output.pixelBoxes.*overlap/
    );
    const sharedBoxBuffer = buffer(32);
    const adjacentOutput = {
      ...props.output,
      boxes: graph.createDataView(sharedBoxBuffer, {format: 'float32x4', length: 1}),
      pixelBoxes: graph.createDataView(sharedBoxBuffer, {
        format: 'float32x4',
        byteOffset: 16,
        length: 1
      }),
      scores: view('float32', 1),
      classIds: view('uint32', 1),
      queryIds: view('uint32', 1)
    };
    expect(() => new GPUDFineObjectDetectionHead({...props, output: adjacentOutput})).not.toThrow();
    const borrowedPixels = graph.createDataView(props.referenceBoxes.buffer, {
      format: 'float32x4',
      length: 2
    });
    reject(
      {output: {...props.output, pixelBoxes: borrowedPixels}},
      /output.pixelBoxes.*referenceBoxes/
    );

    const wrongGraph = new GPUCommandGraph(device);
    expect(() => new GPUDFineObjectDetectionHead(props).getCommandNodes(wrongGraph)).toThrow(
      /^dfine-test views must belong to the target graph/
    );
    const limits = device.limits;
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 7}
    });
    reject({}, /kernel storage bindings.*7/);
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBufferBindingSize: 156_000}
    });
    // At this size all caller views fit. The 132-column distribution scratch exceeds
    // the 128-column Nano decoder input and must be checked in its own right.
    reject({}, /largest planned scratch needs 158400 bytes.*156000/);
  } finally {
    device.destroy();
  }

  const limited = fixture('nano', 256);
  try {
    Object.defineProperty(limited.device, 'limits', {
      value: {...limited.device.limits, maxStorageBufferBindingSize: 200_000}
    });
    expect(() => new GPUDFineObjectDetectionHead(limited.props)).toThrow(
      /^dfine-test largest planned scratch needs 524288 bytes.*200000/
    );
  } finally {
    limited.device.destroy();
  }
});

it('checks graph names and declares one output shape per port', () => {
  const {device, props, layout} = fixture();
  try {
    const options: DFineObjectDetectionHeadOperationProps = {
      device,
      grid: props.grid,
      model: props.model,
      classCount: props.classCount,
      decoderQueries: ['firstQuery', 'secondQuery', 'thirdQuery'],
      referenceBoxes: 'referenceBoxes',
      weights: {
        buffers: layout.bufferLengths.map((_, index) => `shard-${index}`),
        maximumBufferBytes: props.weights.maximumBufferBytes
      },
      parameters: 'parameters',
      outputCapacity: 2,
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
    expect(() => new GPUDFineObjectDetectionHeadOperation({...options, outputCapacity: 0})).toThrow(
      /^dfine-object-detection-head outputCapacity.*300/
    );
    expect(
      () =>
        new GPUDFineObjectDetectionHeadOperation({
          ...options,
          decoderQueries: ['first', '', 'third']
        })
    ).toThrow(/^dfine-object-detection-head inputs.decoderQueries\[1\].*graph value name/);
    expect(
      () =>
        new GPUDFineObjectDetectionHeadOperation({
          ...options,
          output: {...options.output, scores: options.output.boxes}
        })
    ).toThrow(/^dfine-object-detection-head outputs.scores.*no other port uses/);
    expect(
      () =>
        new GPUDFineObjectDetectionHeadOperation({
          ...options,
          output: {...options.output, pixelBoxes: ''}
        })
    ).toThrow(/^dfine-object-detection-head outputs.pixelBoxes.value.*non-empty graph value name/);
    expect(
      () =>
        new GPUDFineObjectDetectionHeadOperation({
          ...options,
          output: {...options.output, pixelBoxes: options.referenceBoxes}
        })
    ).toThrow(/^dfine-object-detection-head outputs.pixelBoxes.*no other port uses/);
    const operation = new GPUDFineObjectDetectionHeadOperation(options);
    expect(operation.inputs['decoderQueries[2]']).toBe('thirdQuery');
    expect(operation.outputs['boxes']).toEqual({value: 'boxes', format: 'float32x4', length: 2});
    expect(operation.outputs['pixelBoxes']).toBeUndefined();
    const tileOperation = new GPUDFineObjectDetectionHeadOperation({
      ...options,
      output: {...options.output, pixelBoxes: 'tile-pixels'}
    });
    expect(tileOperation.outputs['pixelBoxes']).toEqual({
      value: 'tile-pixels',
      format: 'float32x4',
      length: 2
    });
    expect(operation.outputs['requiredCount']).toEqual({
      value: 'requiredCount',
      format: 'uint32',
      length: 1
    });
  } finally {
    device.destroy();
  }
});

it('lowers two default-ID D-FINE heads beside caller buffers named like scratch', () => {
  const {device, layout, props} = fixture();
  const program = new GPUGraph();
  const vectors: Record<string, GPUVector> = {};
  const buffers: Buffer[] = [];
  const bind = (name: string, length: number) => {
    program.addInput(name, gpuGraph.vector('float32', {length}));
    const buffer = device.createBuffer({byteLength: 4 * length, usage: Buffer.STORAGE});
    buffers.push(buffer);
    vectors[name] = new GPUVector({
      type: 'buffer',
      name,
      buffer,
      format: 'float32',
      length,
      ownsBuffer: false
    });
    return name;
  };
  const addHead = (name: string, referenceBoxes: string) => {
    const operation = new GPUDFineObjectDetectionHeadOperation({
      device,
      model: props.model,
      grid: props.grid,
      classCount: props.classCount,
      decoderQueries: props.decoderQueries.map(({length}, index) =>
        bind(`${name}-query-${index}`, length)
      ),
      referenceBoxes: bind(referenceBoxes, props.referenceBoxes.length),
      parameters: bind(`${name}-parameters`, props.parameters.length),
      weights: {
        buffers: layout.bufferLengths.map((length, index) =>
          bind(`${name}-weight-${index}`, length)
        ),
        maximumBufferBytes: props.weights.maximumBufferBytes
      },
      outputCapacity: 2,
      output: {
        boxes: `${name}-boxes`,
        scores: `${name}-scores`,
        classIds: `${name}-class-ids`,
        queryIds: `${name}-query-ids`,
        status: {
          count: `${name}-count`,
          requiredCount: `${name}-required-count`,
          overflow: `${name}-overflow`,
          complete: `${name}-complete`,
          invalidCount: `${name}-invalid-count`
        }
      }
    });
    program.add(operation);
  };

  try {
    const firstReference = 'dfine-object-detection-head-scratch-0-invalid-head-0';
    const secondReference = 'dfine-object-detection-head-invalid-head-0';
    // This vector is outside either head's port map and occupies the second head's preferred scratch ID.
    program.vector('dfine-object-detection-head-scratch-1-invalid-head-0', 'uint32', 1);
    addHead('first', firstReference);
    addHead('second', secondReference);
    const compiled = new GPUGraphCompiler(device).compile(program, {vectors});
    expect(compiled.vectors.get(firstReference)?.data[0].buffer.id).toBe(firstReference);
    expect(compiled.vectors.get(secondReference)?.data[0].buffer.id).toBe(secondReference);
    const publications = compiled.lowering.nodes.filter(node =>
      node.nodeId.includes('-publish-detections-')
    );
    expect(publications.map(node => node.operationPath)).toEqual([
      ['dfine-object-detection-head'],
      ['dfine-object-detection-head']
    ]);
    expect(new Set(publications.map(node => node.nodeId)).size).toBe(2);
  } finally {
    for (const vector of Object.values(vectors)) vector.destroy();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
});
