// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPointCloudRuleClassificationParameterValues,
  GPUPointCloudRuleClassification,
  GPU_POINT_CLOUD_RULE_CLASS,
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {legend, parameters} from './pointcloud-rule-classification.parameters';

const {unknown, ground, vegetation, building} = GPU_POINT_CLOUD_RULE_CLASS;
const CLASS_COLORS = Array.from({length: 8}, (_, index) => {
  const color = legend[[ground, building, vegetation, unknown].indexOf(index)]?.color ?? '#808080';
  return [1, 3, 5].map(offset => Number.parseInt(color.slice(offset, offset + 2), 16) / 255) as [
    number,
    number,
    number
  ];
});

export default defineOperationRun({
  parameters,
  caption:
    'GPU labels on generated lidar returns with supplied roof membership, ground labels, and local shape and height evidence. Unknown marks a usable return that matches neither rule.',
  createInputs({world}) {
    const footprints: number[] = [];
    const shapes: number[] = [];
    const heights: number[] = [];
    const groundMask: number[] = [];
    const returnNumbers: number[] = [];
    const sourceRows: number[] = [];
    // Like the fixed-evidence GPU spec, supply an ordered plane prefix in original row order.
    for (let row = 0; row < 12; row++) {
      for (let column = 0; column < 18; column++) {
        const roof = row >= 4 && row <= 8 && column >= 3 && column <= 8;
        const canopy = ((column - 13) / 3) ** 2 + ((row - 6) / 4) ** 2 <= 1;
        const lowReturn = row === 2 && column >= 6 && column <= 11;
        const variation = ((column * 5 + row * 3) % 11) / 10;
        if (roof) sourceRows.push(heights.length);
        footprints.push((world.width * (column + 1)) / 19, (row + 1) / 13);
        shapes.push(0.9, roof ? 0.4 + variation * 0.55 : 0.125 + variation * 0.55, 0.1);
        heights.push(roof ? 3 : canopy ? 1.25 + 2 * variation : lowReturn ? 0.75 : 0);
        groundMask.push(Number(!roof && !canopy && !lowReturn));
        returnNumbers.push(roof ? 1 : 2);
      }
    }
    return {
      footprints: Float32Array.from(footprints),
      shapes: Float32Array.from(shapes),
      heights: Float32Array.from(heights),
      groundMask: Uint32Array.from(groundMask),
      returnNumbers: Uint32Array.from(returnNumbers),
      sourceRows: Uint32Array.from(sourceRows)
    };
  },
  build(builder, inputs) {
    const pointCount = inputs.heights.length;
    const word = (id: string, value: number) => builder.upload(id, 'uint32', Uint32Array.of(value));
    const footprints = builder.upload('footprints', 'float32x2', inputs.footprints);
    const cleanEvidence = builder.allocate('clean-evidence', 'uint32', pointCount);
    const thresholdBuffer = builder.allocate(
      'thresholds',
      'float32',
      GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH
    );
    const classifications = builder.allocate('classifications', 'uint32', pointCount);
    builder.graph.add(
      new GPUPointCloudRuleClassification({
        returnNumber: builder.upload('return-numbers', 'uint32', inputs.returnNumbers).view,
        features: {
          shapes: builder.upload('shapes', 'float32x3', inputs.shapes).view,
          status: cleanEvidence.view
        },
        height: {
          heights: builder.upload('heights', 'float32', inputs.heights).view,
          status: cleanEvidence.view
        },
        ground: {
          kind: 'ground',
          groundMask: builder.upload('ground-mask', 'uint32', inputs.groundMask).view,
          status: cleanEvidence.view
        },
        plane: {
          sourceRows: builder.upload('source-rows', 'uint32', inputs.sourceRows).view,
          validity: word('plane-validity', 1).view,
          status: {
            count: word('plane-count', inputs.sourceRows.length).view,
            requiredCount: word('plane-required-count', inputs.sourceRows.length).view,
            overflow: word('plane-overflow', 0).view,
            code: word('plane-code', 0).view,
            iterationCount: word('plane-iterations', 1).view,
            converged: word('plane-converged', 0).view,
            iterationLimitReached: word('plane-iteration-limit-reached', 1).view,
            approximation: word('plane-approximation', 1).view
          }
        },
        parameters: thresholdBuffer.view,
        output: {
          classifications: classifications.view,
          validity: builder.allocate('validity', 'uint32', pointCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {footprints, classifications},
      update: ({minimumBuildingPlanarity, maximumVegetationPlanarity}) =>
        thresholdBuffer.write(
          getGPUPointCloudRuleClassificationParameterValues({
            minimumBuildingPlanarity,
            minimumBuildingHeight: 2,
            maximumBuildingReturnNumber: 2,
            minimumPlaneSupport: 7,
            maximumVegetationPlanarity,
            minimumVegetationHeight: 1,
            minimumVegetationReturnNumber: 2
          })
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust planarity thresholds',
    x: 'minimumBuildingPlanarity',
    y: 'maximumVegetationPlanarity',
    decorate({minimumBuildingPlanarity, maximumVegetationPlanarity}, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `Building ≥ ${minimumBuildingPlanarity.toFixed(3)} · Vegetation ≤ ${maximumVegetationPlanarity.toFixed(3)}`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.footprints, radius: 2},
    {
      layer: 'dots',
      positions: outputs.footprints,
      values: outputs.classifications,
      ramp: 'categorical',
      range: [0, 7],
      categories: CLASS_COLORS,
      radius: 3
    }
  ]
});
