// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSplatFromTriplet} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addSplatDisplayKernel, DISPLAY_NO_DATA} from './_lib/display';
import {parameters} from './splat-from-triplet.parameters';

const FIRST_EDGE_X = 0.75;
const FIRST_EDGE_Y = 0.25;
const OUTLINE_SEGMENTS = 48;

type Inputs = {centreX: number; centreY: number; scale: number};
type Outputs = {
  triangle: RunBuffer<'float32x4'>;
  ellipse: RunBuffer<'float32x4'>;
  displayCentre: RunBuffer<'float32x2'>;
  segmentCount: RunBuffer<'uint32'>;
  normals: RunBuffer<'float32x3'>;
  unresolvedCount: RunBuffer<'uint32'>;
  invalidCount: RunBuffer<'uint32'>;
};

export default defineOperationRun<Inputs, Outputs>({
  parameters,
  caption:
    'Muted edges show the deformed input. The outline shows the recovered one-sigma covariance.',
  createInputs({world}) {
    return {centreX: world.width * 0.5, centreY: 0.53, scale: Math.min(world.width, 1) * 0.34};
  },
  build(builder, {centreX, centreY, scale}) {
    const positions = builder.allocate('triplet', 'float32x3', 3);
    const covariance = builder.allocate('covariance', 'float32x3', 2);
    const centre = builder.allocate('reconstructed-centre', 'float32x3', 1);
    const normals = builder.allocate('normals', 'float32x3', 1);
    const validity = builder.allocate('validity', 'uint32', 1);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    const unresolvedCount = builder.allocate('unresolved-count', 'uint32', 1);
    builder.graph.add(
      new GPUSplatFromTriplet({
        triplets: {
          positions: positions.view,
          materialIds: builder.upload('materials', 'uint32', Uint32Array.of(7)).view,
          sourceIds: builder.upload('sources', 'uint32', Uint32Array.of(42)).view
        },
        output: {
          positions: centre.view,
          covariance: covariance.view,
          normals: normals.view,
          validity: validity.view,
          degenerate: builder.allocate('degenerate', 'uint32', 1).view,
          materialIds: builder.allocate('reconstructed-materials', 'uint32', 1).view,
          sourceIds: builder.allocate('reconstructed-sources', 'uint32', 1).view,
          status: {invalidCount: invalidCount.view, unresolvedCount: unresolvedCount.view}
        }
      })
    );
    const triangle = builder.allocate('deformed-edges', 'float32x4', 3);
    const ellipse = builder.allocate('covariance-outline', 'float32x4', OUTLINE_SEGMENTS);
    const segmentCount = builder.allocate('outline-segment-count', 'uint32', 1);
    const displayCentre = builder.allocate('display-centre', 'float32x2', 1);

    // The XY covariance's Cholesky factor maps a unit circle to the one-sigma ellipse.
    addSplatDisplayKernel(builder, {
      id: 'display-covariance-outline',
      count: OUTLINE_SEGMENTS,
      bindings: {
        covariance: {buffer: covariance, type: 'f32', access: 'read'},
        centres: {buffer: centre, type: 'f32', access: 'read'},
        validRows: {buffer: validity, type: 'u32', access: 'read'},
        invalidRows: {buffer: invalidCount, type: 'u32', access: 'read'},
        displayCentre: {buffer: displayCentre, type: 'f32', access: 'read_write'},
        segments: {buffer: ellipse, type: 'f32', access: 'read_write'},
        segmentCount: {buffer: segmentCount, type: 'u32', access: 'read_write'}
      },
      body: `
  let usable = validRows[validRowsOffset] != 0u;
  let origin = vec2<f32>(${centreX}, ${centreY}) +
    ${scale} * vec2<f32>(centres[centresOffset], centres[centresOffset + 1u]);
  if (index == 0u) {
    segmentCount[segmentCountOffset] = select(0u, ${OUTLINE_SEGMENTS}u, usable);
    let keepCentre = invalidRows[invalidRowsOffset] == 0u;
    let noData = ${DISPLAY_NO_DATA};
    displayCentre[displayCentreOffset] = select(noData, origin.x, keepCentre);
    displayCentre[displayCentreOffset + 1u] = select(noData, origin.y, keepCentre);
  }
  if (usable) {
    let angleStep = 6.283185307 / f32(${OUTLINE_SEGMENTS}u);
    let firstAngle = angleStep * f32(index);
    let secondAngle = angleStep * f32(index + 1u);
    let factorXX = sqrt(covariance[covarianceOffset]);
    let factorYX = covariance[covarianceOffset + 1u] / factorXX;
    let factorYY = sqrt(max(0.0, covariance[covarianceOffset + 3u] - factorYX * factorYX));
    let factor = mat2x2<f32>(vec2<f32>(factorXX, factorYX), vec2<f32>(0.0, factorYY));
    let startPoint = origin + ${scale} * (factor * vec2<f32>(cos(firstAngle), sin(firstAngle)));
    let endPoint = origin + ${scale} * (factor * vec2<f32>(cos(secondAngle), sin(secondAngle)));
    let segmentIndex = segmentsOffset + 4u * index;
    segments[segmentIndex] = startPoint.x;
    segments[segmentIndex + 1u] = startPoint.y;
    segments[segmentIndex + 2u] = endPoint.x;
    segments[segmentIndex + 3u] = endPoint.y;
  }
`
    });
    return {
      outputs: {
        triangle,
        ellipse,
        displayCentre,
        segmentCount,
        normals,
        unresolvedCount,
        invalidCount
      },
      update(values) {
        const secondX = values['triplets.positions.2.x'];
        const secondY = values['triplets.positions.2.y'];
        positions.write(
          Float32Array.of(0, 0, 0, FIRST_EDGE_X, FIRST_EDGE_Y, 0, secondX, secondY, 0)
        );
        const firstX = centreX + scale * FIRST_EDGE_X;
        const firstY = centreY + scale * FIRST_EDGE_Y;
        const endpointX = centreX + scale * secondX;
        const endpointY = centreY + scale * secondY;
        triangle.write(
          Float32Array.of(
            centreX,
            centreY,
            firstX,
            firstY,
            centreX,
            centreY,
            endpointX,
            endpointY,
            firstX,
            firstY,
            endpointX,
            endpointY
          )
        );
      }
    };
  },
  interaction: bindAxes<Inputs, Outputs>(parameters, {
    kind: 'drag',
    hint: 'move second endpoint',
    x: 'triplets.positions.2.x',
    y: 'triplets.positions.2.y',
    decorate(values, _pointer, {inputs, outputs, peek}) {
      const normal = peek(outputs.normals)?.[2];
      const unresolved = peek(outputs.unresolvedCount)?.[0];
      const invalid = peek(outputs.invalidCount)?.[0];
      let status = '';
      if (unresolved) status = ' · degenerate';
      else if (invalid) status = ' · invalid';
      else if (normal) status = normal > 0 ? ' · +Z' : ' · −Z';
      const secondX = values['triplets.positions.2.x'];
      const secondY = values['triplets.positions.2.y'];
      return {
        glyphs: [
          {
            shape: 'dot',
            at: [inputs.centreX + inputs.scale * secondX, inputs.centreY + inputs.scale * secondY]
          }
        ],
        readout: `X ${secondX.toFixed(2)} · Y ${secondY.toFixed(2)}${status}`
      };
    }
  }),
  draw: ({outputs, theme}) => [
    {layer: 'lines', context: true, segments: outputs.triangle, radius: 1.5},
    {
      layer: 'lines',
      segments: outputs.ellipse,
      count: outputs.segmentCount,
      color: [...theme.categories[4], 1],
      radius: 2
    },
    {layer: 'dots', positions: outputs.displayCentre, color: [...theme.ink, 1], radius: 4}
  ]
});
