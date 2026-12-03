// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPULinearNetworkConflation,
  getGPULinearNetworkConflationParameterValues
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './linear-network-conflation.parameters';
import {
  addPackedSegments,
  createPackedSegments,
  findNearestLine,
  OUTPUT_COLOR
} from './shared/lines';

function packRoads(roads: number[][], width: number) {
  const offsets = [0];
  for (const road of roads) offsets.push(offsets[offsets.length - 1] + road.length / 2);
  const positions = Float32Array.from(roads.flat(), (coordinate, index) =>
    index % 2 === 0 ? coordinate * width : coordinate
  );
  const lineOffsets = Uint32Array.from(offsets);
  return {positions, lineOffsets, segments: createPackedSegments(positions, lineOffsets, false)};
}

type RoadNetwork = ReturnType<typeof packRoads>;
type RunInputs = {source: RoadNetwork; revised: RoadNetwork};
type RunOutputs = {
  source: RunBuffer<'float32x4'>;
  revised: RunBuffer<'float32x4'>;
  assigned: RunBuffer<'float32x4'>;
  coveredFraction: RunBuffer<'float32'>;
  attribute: RunBuffer<'uint32'>;
};

export default defineOperationRun({
  parameters,
  caption: 'Synthetic roads. Blue marks assigned roads. Hover for coverage and source class.',
  createInputs({world}) {
    const angleRun = 0.4 * Math.min(world.width, 1);
    const source = packRoads(
      [
        [0.12, 0.79, 0.42, 0.79, 0.88, 0.79],
        [0.12, 0.61, 0.88, 0.61],
        [0.12, 0.39, 0.39, 0.39, 0.39, 0.24, 0.61, 0.24, 0.61, 0.39, 0.88, 0.39],
        [0.12, 0.13, 0.88, 0.13]
      ],
      world.width
    );
    const revised = packRoads(
      [
        [0.16, 0.83, 0.34, 0.83, 0.46, 0.83],
        [0.49, 0.86, 0.83, 0.86],
        [0.83, 0.655, 0.17, 0.655],
        [0.16, 0.435, 0.84, 0.435],
        [0.74, 0.32, 0.74, 0.52],
        [0.26, 0.155, 0.26 + angleRun / world.width, 0.155 + 0.42 * angleRun]
      ],
      world.width
    );
    return {source, revised};
  },
  build(builder, {source, revised}) {
    const sourcePositions = builder.upload('source-positions', 'float32x2', source.positions);
    const sourceOffsets = builder.upload('source-offsets', 'uint32', source.lineOffsets);
    const targetPositions = builder.upload('target-positions', 'float32x2', revised.positions);
    const targetOffsets = builder.upload('target-offsets', 'uint32', revised.lineOffsets);
    const sourceAttribute = builder.upload('source-class', 'uint32', Uint32Array.of(1, 2, 3, 4));
    const parameterView = builder.allocate('parameters', 'float32', 3);
    const targetCount = targetOffsets.length - 1;
    const coveredFraction = builder.allocate('covered-fraction', 'float32', targetCount);
    const validity = builder.allocate('validity', 'uint32', targetCount);
    const attribute = builder.allocate('transferred-class', 'uint32', targetCount);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPULinearNetworkConflation({
        source: {positions: sourcePositions.view, lineOffsets: sourceOffsets.view},
        target: {positions: targetPositions.view, lineOffsets: targetOffsets.view},
        parameters: parameterView.view,
        candidateCapacity: (source.segments.length / 4) * (revised.segments.length / 4),
        sourceAttribute: sourceAttribute.view,
        output: {
          matchedSourceRows: builder.allocate('matched-source-rows', 'uint32', targetCount).view,
          matchedLength: builder.allocate('matched-length', 'float32', targetCount).view,
          coveredFraction: coveredFraction.view,
          matchedSourceInterval: builder.allocate('source-interval', 'float32x2', targetCount).view,
          maximumDeviation: builder.allocate('maximum-deviation', 'float32', targetCount).view,
          validity: validity.view,
          attribute: attribute.view,
          status: {
            candidateOverflow: status('candidate-overflow'),
            requiredCandidateCount: status('candidate-count'),
            invalidCount: status('invalid-count'),
            complete: status('complete')
          }
        }
      })
    );
    const assigned = addPackedSegments(builder, 'assigned', targetPositions, targetOffsets, {
      lineFlags: validity
    });
    return {
      outputs: {
        source: builder.upload('source-segments', 'float32x4', source.segments),
        revised: builder.upload('target-segments', 'float32x4', revised.segments),
        assigned: assigned.segments,
        coveredFraction,
        attribute
      },
      update: current =>
        parameterView.write(
          getGPULinearNetworkConflationParameterValues({
            bufferDistance: current.bufferDistance,
            maximumDirectionAngle: current.maximumDirectionAngle,
            ignoreDirection: current.ignoreDirection === 1
          })
        )
    };
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'lines',
      context: true,
      segments: outputs.source,
      color: [...theme.ink, 0.7],
      radius: 4
    },
    {layer: 'lines', context: true, segments: outputs.revised, radius: 2},
    {
      layer: 'lines',
      segments: outputs.assigned,
      color: OUTPUT_COLOR,
      radius: 4
    }
  ],
  interaction: bindAxes<RunInputs, RunOutputs>(parameters, {
    kind: 'pad',
    hint: 'set distance and angle',
    x: 'bufferDistance',
    y: 'maximumDirectionAngle',
    decorate({bufferDistance, maximumDirectionAngle}, pointer, {inputs, outputs, peek}) {
      const hit = findNearestLine(inputs.revised, pointer.x, pointer.y);
      const fraction = peek(outputs.coveredFraction)?.[hit?.line ?? -1];
      const sourceClass = peek(outputs.attribute)?.[hit?.line ?? -1];
      const coverage = fraction === undefined ? '…' : `${Math.round(fraction * 100)}%`;
      const assignment =
        sourceClass === undefined || sourceClass === 0xffffffff ? '' : ` · class ${sourceClass}`;
      return {
        glyphs: [{shape: 'ring', at: [pointer.x, pointer.y], radius: bufferDistance, dashed: true}],
        readout: `${coverage} covered${assignment} · ${bufferDistance.toFixed(3)} / ${maximumDirectionAngle.toFixed(2)} rad`
      };
    }
  })
});
