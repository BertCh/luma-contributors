// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  addInstanceSegmentationRecipe,
  getGPUInstanceSegmentationParameterValues,
  type GPUInstanceSegmentationRecipeProps
} from '../../../src/raster-analysis/instance-segmentation/index';
import {GPUInstanceDeduplication} from '../../../src/raster-analysis/instance-deduplication/index';
import {GPURasterMaskPolygons} from '../../../src/raster-analysis/mask-polygons/index';
import {GPUImageSegmentAnything} from '../../../src/raster-analysis/segment-anything/index';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  createInstanceRecipeFixture,
  getReferenceFixtureTiles
} from './instance-segmentation-fixture';
import {instanceSegmentationReference} from './instance-segmentation-reference';

it('rejects malformed recipe ports and budgets before scheduling the caller graph', () => {
  const device = createNullWebGPUDevice();
  const fixture = createInstanceRecipeFixture(device);
  const {graph, props} = fixture;
  const [firstTile, secondTile] = props.tiles;
  const {output} = props;
  const shortScalar = createTransientView(graph, 'short-floats', 'float32', 1);
  const twoWords = createTransientView(graph, 'two-words', 'uint32', 2);
  const splitStatus = createTransientView(graph, 'split-status', 'uint32', 65);
  const labeling = {
    invalidCount: graph.createDataView(splitStatus.buffer, {format: 'uint32', length: 1}),
    complete: graph.createDataView(splitStatus.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    })
  };
  const inheritedWeights: GPUInstanceSegmentationRecipeProps['weights'] = Object.create(
    props.weights
  );
  const aliasedWeight = props.weights['image_encoder.patch_embed'];
  const labelsAliasingWeight = graph.createDataView(aliasedWeight.buffer, {
    format: 'uint32',
    length: output.labels.length
  });
  const detections = secondTile.detections!;
  const liveDetectorCount = detections.status!.count!;
  const unsupportedEvidence = {count: liveDetectorCount, unresolvedCount: liveDetectorCount};
  const parametersAliasingLabels = graph.createDataView(output.labels.buffer, {
    format: 'float32',
    length: 4
  });
  const refusalCases: readonly [unknown, string][] = [
    [{...props, grid: {...props.grid, affine: []}}, 'grid.affine must contain six finite values'],
    [
      {...props, grid: {...props.grid, pixelInterpretation: 'point'}},
      "grid.pixelInterpretation must be 'area'"
    ],
    [
      {...props, grid: {...props.grid, affine: [1, 1, 0, 1, 1, 0]}},
      'grid.affine must be invertible'
    ],
    [
      {...props, grid: {...props.grid, width: 262145}},
      'grid cell count must be an integer in [1, 262144]'
    ],
    [{...props, parameters: shortScalar}, 'parameters must have 4 rows'],
    [
      {...props, polygonParameters: shortScalar},
      'polygonParameters must be a graph-device GPUParameterBuffer'
    ],
    [{...props, weights: null}, 'weights must supply the packed MobileSAM groups'],
    [
      {...props, localOrigin: [0, Infinity]},
      'localOrigin must contain two finite native coordinates'
    ],
    [{...props, maximumIterations: 0}, 'maximumIterations must be an integer in [1, 64]'],
    [{...props, pairCapacity: 7}, 'pairCapacity must be an integer in [0, 6]'],
    [{...props, tiles: []}, 'tiles.length must be an integer in [1, 4]'],
    [
      {...props, tiles: Array.from({length: 5}, () => firstTile)},
      'tiles.length must be an integer in [1, 4]'
    ],
    [{...props, tiles: [null]}, 'tiles[0] must be a placed RGB tile'],
    [
      {...props, tiles: [{...firstTile, columnOffset: -1}]},
      'tiles[0].columnOffset must be an integer in [0, 4]'
    ],
    [
      {...props, tiles: [{...firstTile, rowOffset: 2}]},
      'tiles[0].height must be an integer in [1, 1]'
    ],
    [
      {...props, tiles: [{...firstTile, image: [firstTile.image[0]]}]},
      'tiles[0].image must contain three planar RGB bands'
    ],
    [
      {...props, tiles: [{...firstTile, prompts: []}]},
      'tiles[0] prompt slots must be an integer in [1, 8]'
    ],
    [
      {...props, tiles: [{...firstTile, prompts: [{}]}]},
      'tiles[0].prompts[0] must specify points or a box'
    ],
    [
      {...props, tiles: [{...firstTile, prompts: [{box: shortScalar}]}]},
      'tiles[0].prompts[0].box must have 4 rows'
    ],
    [
      {...props, tiles: [{...firstTile, prompts: [{points: {count: 0}}]}]},
      'tiles[0].prompts[0].points.count must be an integer in [1,'
    ],
    [
      {...props, tiles: [{...secondTile, detections: {boxes: shortScalar}}]},
      'tiles[0].detections.boxes must be packed, uint32-aligned float32x4 GPU data'
    ],
    [
      {
        ...props,
        tiles: [{...secondTile, detections: {...secondTile.detections, status: {count: twoWords}}}]
      },
      'tiles[0].detections.status.count must have 1 rows'
    ],
    [
      {
        ...props,
        tiles: [
          firstTile,
          {...secondTile, detections: {...detections, status: unsupportedEvidence}}
        ]
      },
      'tiles[1].detections.status.unresolvedCount is unsupported'
    ],
    [
      {
        ...props,
        tiles: [
          {...firstTile, prompts: Array.from({length: 8}, () => firstTile.prompts![0])},
          secondTile
        ]
      },
      'total prompt slots must be an integer in [1, 8]'
    ],
    [{...props, output: undefined}, 'output must provide caller-owned destinations'],
    [
      {...props, output: {...output, lineage: {...output.lineage, validity: twoWords}}},
      'output.lineage.validity must have 4 rows'
    ],
    [
      {...props, output: {...output, polygons: {...output.polygons, scores: shortScalar}}},
      'output.polygons.scores must have 2 rows'
    ],
    [
      {...props, output: {...output, polygons: {...output.polygons, status: undefined}}},
      'output.polygons.status must provide named scalar views'
    ],
    [
      {...props, output: {...output, status: {...output.status, count: twoWords}}},
      'output.status.count has no writer'
    ],
    [
      {...props, output: {...output, status: {...output.status, labeling: undefined}}},
      'output.status.labeling must provide named scalar views'
    ],
    [
      {
        ...props,
        output: {
          ...output,
          status: {...output.status, labeling: {complete: output.status.labeling.complete}}
        }
      },
      'output.status.labeling.invalidCount must be one packed view'
    ],
    [
      {
        ...props,
        output: {...output, status: {...output.status, labeling}}
      },
      'output.status.labeling.complete must not share a buffer with read-only output.status.labeling.invalidCount in one dispatch'
    ],
    [
      {
        ...props,
        weights: inheritedWeights,
        output: {...output, labels: labelsAliasingWeight}
      },
      'outputs must not share buffers with inputs: output.labels conflicts with weights.image_encoder.patch_embed'
    ],
    [
      {...props, parameters: parametersAliasingLabels},
      'outputs must not share buffers with inputs: output.labels conflicts with parameters'
    ]
  ];

  const add = vi.spyOn(graph, 'add');
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  const upload = vi.spyOn(props.polygonParameters, 'write');
  try {
    for (const [candidate, message] of refusalCases) {
      expect(() =>
        addInstanceSegmentationRecipe(graph, candidate as GPUInstanceSegmentationRecipeProps)
      ).toThrow(`instance-test ${message}`);
    }
    expect(add).not.toHaveBeenCalled();
    expect(allocate).not.toHaveBeenCalled();
    expect(upload).not.toHaveBeenCalled();
  } finally {
    upload.mockRestore();
    allocate.mockRestore();
    add.mockRestore();
    fixture.destroy();
    device.destroy();
  }
});

it('packs replayable thresholds and refuses out-of-range, nonfinite or subnormal settings', () => {
  expect(
    getGPUInstanceSegmentationParameterValues({
      intersectionOverUnionThreshold: 0.5,
      maskLogitThreshold: -2
    })
  ).toEqual(new Float32Array([0.5, 0.001, 0.5, -2]));
  expect(() =>
    getGPUInstanceSegmentationParameterValues({intersectionOverUnionThreshold: 1.1})
  ).toThrow(
    /^instance-segmentation-recipe intersectionOverUnionThreshold must be a finite number in \[0, 1\]/
  );
  expect(() =>
    getGPUInstanceSegmentationParameterValues({
      intersectionOverUnionThreshold: 0.5,
      maskLogitThreshold: Infinity
    })
  ).toThrow(/^instance-segmentation-recipe maskLogitThreshold must be a finite number/);
  expect(() =>
    getGPUInstanceSegmentationParameterValues({
      intersectionOverUnionThreshold: 0.5,
      maskLogitThreshold: -(2 ** -149)
    })
  ).toThrow(
    /^instance-segmentation-recipe maskLogitThreshold must encode as zero or a normal float32 value/
  );
});

it('declares one encoding per tile, one decode per slot, and bounded GPU adapter kernels', () => {
  const device = createNullWebGPUDevice();
  const fixture = createInstanceRecipeFixture(device);
  const {graph, props} = fixture;
  const shared = createTransientView(graph, 'read-only-certificates', 'uint32', 2);
  const labelingComplete = graph.createDataView(shared.buffer, {format: 'uint32', length: 1});
  const deduplicationComplete = graph.createDataView(shared.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const {output} = props;
  const computePass = vi.spyOn(graph, 'addComputePass');
  const copyPass = vi.spyOn(graph, 'addCopyPass');
  try {
    const result = addInstanceSegmentationRecipe(graph, {
      ...props,
      weights: Object.create(props.weights),
      output: {
        ...output,
        status: {
          ...output.status,
          labeling: {...output.status.labeling, complete: labelingComplete},
          deduplication: {...output.status.deduplication, complete: deduplicationComplete}
        }
      }
    });
    expect(result.outputs.labels).toBe(props.output.labels);
    expect(result.outputs.status.labeling.complete).toBe(labelingComplete);
    expect(result.outputs.status.deduplication.complete).toBe(deduplicationComplete);
    expect(result.promptTileOffsets).toEqual([0, 2, 4]);
    expect(result.callerPromptCounts).toEqual([2, 0]);
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'labeling',
      'deduplication',
      'polygonization',
      'instance-segmentation'
    ]);
    const model = result.contributors.filter(stage => stage instanceof GPUImageSegmentAnything);
    expect(model.filter(stage => stage.id.endsWith('-encode'))).toHaveLength(2);
    expect(model.filter(stage => !stage.id.endsWith('-encode'))).toHaveLength(4);
    expect(
      result.contributors.filter(stage => stage instanceof GPUInstanceDeduplication)
    ).toHaveLength(1);
    expect(
      result.contributors.filter(stage => stage instanceof GPURasterMaskPolygons)
    ).toHaveLength(1);
    expect(
      result.contributors.findIndex(stage => stage instanceof GPUInstanceDeduplication)
    ).toBeLessThan(result.contributors.findIndex(stage => stage instanceof GPURasterMaskPolygons));
    const adapterNodes = computePass.mock.calls
      .map(([node]) => node)
      .filter(node => node.workload?.operation === 'GPUInstanceSegmentation')
      .map(node => ({...node, type: 'compute' as const}));
    const sources = recordComputePipelines(adapterNodes);
    expect(sources.length).toBeGreaterThan(10);
    for (const {source, id} of sources) {
      expect(() => new WgslReflect(source), id).not.toThrow();
      expect(source.match(/@binding\(/g)?.length ?? 0, id).toBeLessThanOrEqual(8);
    }
    expect(sources.find(source => source.id.endsWith('-tile-1-prompt-1-load-box'))?.source).toMatch(
      /boxesOffset \+ 4u \+ index/
    );
    expect(sources.find(source => source.id.endsWith('-mosaic-1'))?.source).toMatch(
      /row \* 5u \+ column/
    );
    expect(sources.find(source => source.id.endsWith('-component-keys'))?.source).toContain(
      GET_ORDERED_KEY_WGSL.trim()
    );
    const componentPublication = sources.find(source =>
      source.id.endsWith('-component-keys-publish')
    );
    expect(componentPublication?.source).toContain(DECODE_ORDERED_KEY_WGSL.trim());
    expect(componentPublication?.source).toContain(GET_NAN_WGSL.trim());
    expect(componentPublication?.source).toContain('= getNaN();');
    const promptScoreSources = sources.filter(source => source.id.endsWith('-mask-score'));
    expect(promptScoreSources).toHaveLength(4);
    for (const {source} of promptScoreSources) {
      expect(source).toContain(GET_NAN_WGSL.trim());
      expect(source).toContain('select(getNaN(), value');
    }
    expect(computePass.mock.calls.length + copyPass.mock.calls.length).toBeLessThanOrEqual(
      result.estimatedCommandNodeCount
    );
  } finally {
    copyPass.mockRestore();
    computePass.mockRestore();
    fixture.destroy();
    device.destroy();
  }
});

it('joins an IoU chain using overlap cells and assigns the best member score to the minimum ID', () => {
  const grid = {
    width: 5,
    height: 1,
    affine: [2, 0, 0, 0, -3, 0],
    pixelInterpretation: 'area'
  } as const;
  const result = instanceSegmentationReference(
    grid,
    [
      {
        columnOffset: 0,
        rowOffset: 0,
        width: 2,
        height: 1,
        prompts: [{bits: [true, true], score: 0.25}]
      },
      {
        columnOffset: 1,
        rowOffset: 0,
        width: 3,
        height: 1,
        prompts: [{bits: [true, true, true], score: 0.75}]
      },
      {
        columnOffset: 3,
        rowOffset: 0,
        width: 2,
        height: 1,
        prompts: [{bits: [true, true], score: 0.5}]
      }
    ],
    0.5
  );
  // Each neighboring pair has IoU 1 in its sole common cell and <= 1/4 on whole masks.
  expect(result.labels).toEqual([0, 0, 0, 0, 0]);
  expect(result.instanceIds).toEqual([0, 0, 0]);
  expect(result.scores).toEqual([0.25, 0.75, 0.5]);
  expect(result.polygons.map(({area, score}) => [area, score])).toEqual([[30, 0.75]]);
});

it('awards each same-tile overlap to the higher score with first-row ties, and keeps threshold-equal classes distinct', () => {
  const grid = {
    width: 5,
    height: 3,
    affine: [2, 1, 100, 0.5, -3, 200],
    pixelInterpretation: 'area'
  } as const;
  const result = instanceSegmentationReference(grid, getReferenceFixtureTiles(), 1);
  expect(result.instanceIds).toEqual([0, 0, 2, 0xffffffff]);
  expect(result.scores).toEqual([0.625, 0.625, 0.625, NaN]);
  expect(result.validity).toEqual([1, 1, 1, 0]);
  expect(result.ownership).toEqual([1, 0, 1, 0]);
  expect(result.labels[7]).toBe(0);
  expect(result.polygons.map(({classValue, cellCount}) => [classValue, cellCount])).toEqual([
    [0, 6],
    [2, 5]
  ]);
  const scorePriority = instanceSegmentationReference(
    grid,
    [
      {
        columnOffset: 0,
        rowOffset: 0,
        width: 3,
        height: 1,
        prompts: [
          {bits: [true, true, false], score: -1},
          {bits: [false, true, true], score: 0}
        ]
      }
    ],
    0.5
  );
  expect(scorePriority.labels.slice(0, 3)).toEqual([0, 1, 1]);
  expect(scorePriority.polygons.map(polygon => polygon.score)).toEqual([-1, 0]);
});

it('compares seven shared cells out of ten against the encoded float32 IoU threshold', () => {
  const grid = {
    width: 10,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'area'
  } as const;
  const placement = {columnOffset: 0, rowOffset: 0, width: 10, height: 1};
  const tiles = [
    {...placement, prompts: [{bits: Array.from({length: 10}, () => true), score: 0.5}]},
    {...placement, prompts: [{bits: Array.from({length: 10}, (_, cell) => cell < 7), score: 0.75}]}
  ];
  expect(Math.fround(0.7)).toBeLessThan(7 / 10);
  expect(instanceSegmentationReference(grid, tiles, 0.7).instanceIds).toEqual([0, 0]);
  expect(instanceSegmentationReference(grid, tiles, 0.7000000476837158).instanceIds).toEqual([
    0, 1
  ]);
});
