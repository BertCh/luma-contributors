// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUInstanceSegmentationParameterValues,
  INSTANCE_SEGMENTATION_PARAMETER_LENGTH,
  type GPUInstanceSegmentationRecipeProps
} from '../../../src/raster-analysis/instance-segmentation/index';
import {INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD} from '../../../src/raster-analysis/instance-segmentation/instance-segmentation-parameters';
import {
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  type GPURasterMaskPolygonsStatus
} from '../../../src/raster-analysis/mask-polygons/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {prepareMobileSAMWeights} from '../../../src/raster-analysis/segment-anything/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {
  band,
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from '../segment-anything/mobile-sam-test-data';
import type {ReferenceTile} from './instance-segmentation-reference';

const TILE_WIDTH = 3;
const TILE_HEIGHT = 2;
const TILE_CELL_COUNT = TILE_WIDTH * TILE_HEIGHT;

export const INSTANCE_RECIPE_TEST_SCORE = 0.625;

function constantMaskWeights() {
  const {values, layout} = getSyntheticMobileSAMWeights();
  const replace = (name: keyof typeof layout.tensors, contents: readonly number[]) => {
    const {offset, shape} = layout.tensors[name];
    const length = shape.reduce((count, axis) => count * axis, 1);
    values.fill(0, offset, offset + length);
    values.set(contents, offset);
  };
  // Last transposed convolution yields [1, 0] before GELU at every pixel.
  // Mask token zero projects to [1, 0], so all logits are GELU(1), independently of the prompt.
  // The last IoU head layer yields the given score independently of the image or prompt.
  replace('mask_decoder.output_upscaling.3.weight', []);
  replace('mask_decoder.output_upscaling.3.bias', [1, 0]);
  replace('mask_decoder.output_hypernetworks_mlps.0.layers.2.weight', []);
  replace('mask_decoder.output_hypernetworks_mlps.0.layers.2.bias', [1, 0]);
  replace('mask_decoder.iou_prediction_head.layers.2.weight', []);
  replace('mask_decoder.iou_prediction_head.layers.2.bias', [INSTANCE_RECIPE_TEST_SCORE]);
  return prepareMobileSAMWeights(values, layout, SYNTHETIC_MOBILE_SAM_CONFIGURATION);
}

export function createInstanceRecipeFixture(
  device: Device,
  polygonCapacity = 2,
  graph = new GPUCommandGraph(device)
) {
  const owned: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; integer: boolean; length: number}>();
  let nextInput = 0;
  function input(values: Float32Array | Uint32Array) {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  }
  const floats = (values: readonly number[]) =>
    importGraphBuffer(
      graph,
      `floats-${nextInput++}`,
      input(Float32Array.from(values)),
      'float32',
      values.length
    );
  const integers = (values: readonly number[]) =>
    importGraphBuffer(
      graph,
      `integers-${nextInput++}`,
      input(Uint32Array.from(values)),
      'uint32',
      values.length
    );
  const destination = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const wordCount = length * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, wordCount);
    owned.push(buffer);
    outputs.set(name, {buffer, integer: format === 'uint32', length: wordCount});
    return importGraphBuffer(graph, name, buffer, format, length);
  };

  const detectorCountBuffer = input(new Uint32Array([1]));
  const detectorRequiredCountBuffer = input(new Uint32Array([1]));
  const detectorCompleteBuffer = input(new Uint32Array([1]));
  const detectorCount = importGraphBuffer(
    graph,
    'detector-count',
    detectorCountBuffer,
    'uint32',
    1
  );
  const detectorRequiredCount = importGraphBuffer(
    graph,
    'detector-required-count',
    detectorRequiredCountBuffer,
    'uint32',
    1
  );
  const detectorComplete = importGraphBuffer(
    graph,
    'detector-complete',
    detectorCompleteBuffer,
    'uint32',
    1
  );
  // Nonzero offset and an invalid unused box distinguish row strides and detector prefix handling.
  const boxBuffer = input(new Float32Array([99, 0, 0, 3, 2, -1, 0, 1, 1]));
  const boxes = graph.createDataView(
    graph.importBuffer(
      {id: 'detector-boxes', byteLength: boxBuffer.byteLength, usage: boxBuffer.usage},
      boxBuffer
    ),
    {format: 'float32x4', length: 2, byteOffset: 4}
  );

  const parameterBuffer = input(
    getGPUInstanceSegmentationParameterValues({intersectionOverUnionThreshold: 0.5})
  );
  const polygonParameters = new GPUParameterBuffer(device, {
    id: 'polygon-parameters',
    format: 'float32',
    length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
  });
  const weights = Object.fromEntries(
    Object.entries(constantMaskWeights()).map(([name, values]) => [
      name,
      importGraphBuffer(graph, `weight-${name}`, input(values), 'float32', values.length)
    ])
  );
  const image = (start: number) =>
    [
      band(floats(Array.from({length: TILE_CELL_COUNT}, (_, cell) => start + cell))),
      band(floats(Array.from({length: TILE_CELL_COUNT}, (_, cell) => start + 10 + cell))),
      band(floats(Array.from({length: TILE_CELL_COUNT}, (_, cell) => start + 20 + cell)))
    ] as const;
  const grid = {
    width: 5,
    height: 3,
    affine: [2, 1, 100, 0.5, -3, 200],
    pixelInterpretation: 'area'
  } as const;
  const localOrigin = [100, 200] as const;
  const props: GPUInstanceSegmentationRecipeProps = {
    id: 'instance-test',
    grid,
    localOrigin,
    configuration: SYNTHETIC_MOBILE_SAM_CONFIGURATION,
    weights,
    parameters: importGraphBuffer(
      graph,
      'thresholds',
      parameterBuffer,
      'float32',
      INSTANCE_SEGMENTATION_PARAMETER_LENGTH
    ),
    polygonParameters,
    tiles: [
      {
        width: TILE_WIDTH,
        height: TILE_HEIGHT,
        columnOffset: 0,
        rowOffset: 0,
        image: image(0),
        prompts: [
          {points: {count: 1, coordinates: floats([1, 1]), labels: integers([1])}},
          {box: floats([0, 0, 3, 2])}
        ]
      },
      {
        width: TILE_WIDTH,
        height: TILE_HEIGHT,
        columnOffset: 2,
        rowOffset: 1,
        image: image(30),
        detections: {
          boxes,
          status: {
            count: detectorCount,
            requiredCount: detectorRequiredCount,
            complete: detectorComplete
          }
        }
      }
    ],
    output: {
      labels: destination('labels', 'uint32', 15),
      lineage: {
        instanceIds: destination('lineage.instanceIds', 'uint32', 4),
        scores: destination('lineage.scores', 'float32', 4),
        validity: destination('lineage.validity', 'uint32', 4),
        ownership: destination('lineage.ownership', 'uint32', 4)
      },
      polygons: {
        positions: destination('polygons.positions', 'float32x2', 60),
        ringOffsets: destination('polygons.ringOffsets', 'uint32', 5),
        polygonOffsets: destination('polygons.polygonOffsets', 'uint32', polygonCapacity + 1),
        polygonClassValue: destination('polygons.polygonClassValue', 'uint32', polygonCapacity),
        polygonArea: destination('polygons.polygonArea', 'float32', polygonCapacity),
        sourceFeatureRows: destination('polygons.sourceFeatureRows', 'uint32', polygonCapacity),
        scores: destination('polygons.scores', 'float32', polygonCapacity),
        status: Object.fromEntries(
          MASK_POLYGON_STATUS_FIELDS.map(name => [
            name,
            destination(`polygons.status.${name}`, 'uint32', 1)
          ])
        ) as GPURasterMaskPolygonsStatus
      },
      status: {
        complete: destination('complete', 'uint32', 1),
        labeling: {
          complete: destination('labeling.complete', 'uint32', 1),
          invalidCount: destination('labeling.invalidCount', 'uint32', 1)
        },
        deduplication: {
          candidateOverflow: destination('deduplication.candidateOverflow', 'uint32', 1),
          iterationCount: destination('deduplication.iterationCount', 'uint32', 1),
          converged: destination('deduplication.converged', 'uint32', 1),
          iterationLimitReached: destination('deduplication.iterationLimitReached', 'uint32', 1),
          complete: destination('deduplication.complete', 'uint32', 1),
          invalidCount: destination('deduplication.invalidCount', 'uint32', 1)
        }
      }
    }
  };

  return {
    graph,
    props,
    async read(name: string): Promise<number[]> {
      const output = outputs.get(name);
      if (!output) throw new Error(`Missing test output ${name}`);
      return output.integer
        ? readUint32(output.buffer, output.length)
        : readFloat32(output.buffer, output.length);
    },
    setDetectorCount(count: number, requiredCount = count) {
      detectorCountBuffer.write(new Uint32Array([count]));
      detectorRequiredCountBuffer.write(new Uint32Array([requiredCount]));
    },
    setDetectorComplete(complete: boolean) {
      detectorCompleteBuffer.write(new Uint32Array([Number(complete)]));
    },
    setThresholds(intersectionOverUnionThreshold: number, maskLogitThreshold = 0) {
      parameterBuffer.write(
        getGPUInstanceSegmentationParameterValues({
          intersectionOverUnionThreshold,
          maskLogitThreshold
        })
      );
    },
    setRawMaskThreshold(bits: number) {
      parameterBuffer.write(new Uint32Array([bits]), INSTANCE_SEGMENTATION_MASK_THRESHOLD_WORD * 4);
    },
    destroy() {
      polygonParameters.destroy();
      for (const buffer of owned) buffer.destroy();
    }
  };
}

export function getReferenceFixtureTiles(detectorCount = 1, foreground = true): ReferenceTile[] {
  const prompt = {
    bits: Array.from({length: TILE_CELL_COUNT}, () => foreground),
    score: INSTANCE_RECIPE_TEST_SCORE
  };
  return [
    {
      width: TILE_WIDTH,
      height: TILE_HEIGHT,
      columnOffset: 0,
      rowOffset: 0,
      prompts: [prompt, prompt]
    },
    {
      width: TILE_WIDTH,
      height: TILE_HEIGHT,
      columnOffset: 2,
      rowOffset: 1,
      prompts: [detectorCount >= 1 ? prompt : null, null]
    }
  ];
}
