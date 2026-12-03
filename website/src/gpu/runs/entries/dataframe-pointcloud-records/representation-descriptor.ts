// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  AnalysisValidationError,
  type GPURepresentationDescriptor,
  validateGPURepresentationDescriptor
} from '@luma-contributors/analysis/analysis-core';
import {GPUSplatToPointCloud} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './representation-descriptor.parameters';

const POINT_COUNT = 72;
const PACKED_STRIDE = 12;

function projectCenters(centers: Float32Array, width: number, offset: number): Float32Array {
  return Float32Array.from({length: POINT_COUNT * 2}, (_, index) => {
    const row = Math.floor(index / 2) * 3;
    return index % 2 === 0 ? centers[row] * width + offset : centers[row + 1];
  });
}

export default defineOperationRun({
  parameters,
  caption: 'Validate a packed XYZ view before sampling synthetic splat centres on the GPU.',
  createInputs({world}) {
    const centers = new Float32Array(POINT_COUNT * 3);
    const rotations = new Float32Array(POINT_COUNT * 4);
    const mask = new Uint32Array(POINT_COUNT);
    for (let row = 0; row < POINT_COUNT; row++) {
      const angle = row * Math.PI * (3 - Math.sqrt(5));
      const radius = Math.sqrt(row / POINT_COUNT);
      centers.set(
        [0.25 + 0.19 * radius * Math.cos(angle), 0.5 + 0.32 * radius * Math.sin(angle), 0],
        row * 3
      );
      rotations[row * 4] = 1;
      mask[row] = row % 3 === 1 ? 0 : 1;
    }
    const display = projectCenters(centers, world.width, 0);
    return {
      centers,
      rotations,
      mask,
      display,
      index: createPointIndex(display),
      hovered: -1,
      worldWidth: world.width
    };
  },
  build(builder, {centers, rotations, mask, display}, values) {
    const input = builder.upload('centres', 'float32x2', display);
    const positions = builder.allocate('positions', 'float32x3', POINT_COUNT);
    const sourceRows = builder.allocate('source-rows', 'uint32', POINT_COUNT);
    const validity = builder.allocate('validity', 'uint32', POINT_COUNT);
    const output = {
      positions: positions.view,
      sourceRows: sourceRows.view,
      validity: validity.view
    };
    const byteStride = values['descriptor.fields.positions.byteStride'];
    const rowByteLength = values['views.positions.rowByteLength'];
    const descriptor: GPURepresentationDescriptor = {
      kind: 'point-cloud',
      frame: {id: 'sample-scene', axes: ['x', 'y', 'z'], units: ['native', 'native', 'native']},
      fields: {
        positions: {
          format: 'float32x3',
          byteStride,
          rowDomain: 'points',
          unit: 'native',
          empty: {kind: 'validity', field: 'validity', invalidValue: NaN}
        },
        sourceRows: {
          format: 'uint32',
          byteStride: 4,
          rowDomain: 'points',
          unit: 'index',
          empty: {kind: 'sentinel', value: 0xffffffff}
        },
        validity: {
          format: 'uint32',
          byteStride: 4,
          rowDomain: 'points',
          unit: 'flag',
          empty: {kind: 'none'}
        }
      }
    };
    const positionView = builder.graph.createDataView(positions.view.buffer, {
      format: 'float32x3',
      length: POINT_COUNT,
      byteStride: PACKED_STRIDE,
      rowByteLength
    });
    const outputs = {input, positions, sourceRows, validity, refusal: null as string | null};
    try {
      validateGPURepresentationDescriptor('splat-to-point-cloud', descriptor, {
        ...output,
        positions: positionView
      });
    } catch (error) {
      if (!(error instanceof AnalysisValidationError)) throw error;
      if (error.path === 'views.positions.byteStride') outputs.refusal = 'Stride mismatch';
      else if (error.path === 'views.positions.rowByteLength')
        outputs.refusal = 'XYZ row too short';
      else throw error;
      return {outputs};
    }
    const scalar = (id: string) => builder.allocate(id, 'uint32', 1).view;
    builder.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: builder.upload('splat-positions', 'float32x3', centers).view,
          scales: builder.upload(
            'splat-scales',
            'float32x3',
            new Float32Array(centers.length).fill(1)
          ).view,
          rotations: builder.upload('splat-rotations', 'float32x4', rotations).view,
          opacities: builder.upload(
            'splat-opacities',
            'float32',
            new Float32Array(POINT_COUNT).fill(1)
          ).view,
          mask: builder.upload('splat-mask', 'uint32', mask).view
        },
        samplesPerSplat: 1,
        includeCenters: true,
        output: {
          ...output,
          positions: positionView,
          status: {
            count: scalar('count'),
            requiredCount: scalar('required-count'),
            overflow: scalar('overflow'),
            invalidCount: scalar('invalid-count'),
            approximation: scalar('approximation'),
            complete: scalar('complete')
          }
        }
      })
    );
    return {outputs};
  },
  async afterRun({outputs, inputs, upload}) {
    if (outputs.refusal) return null;
    const bytes = await outputs.positions.buffer.readAsync();
    const centers = new Float32Array(bytes.buffer, bytes.byteOffset, POINT_COUNT * 3);
    return upload(
      'samples',
      'float32x2',
      projectCenters(centers, inputs.worldWidth, inputs.worldWidth / 2)
    );
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a slot',
    rest: [0.25, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const halfWidth = world.width / 2;
      const overOutput = pointer.x >= halfWidth;
      const x = overOutput ? pointer.x - halfWidth : pointer.x;
      const row = chooseSticky(inputs.index, x, pointer.y, inputs.hovered);
      inputs.hovered = row;
      const at: [number, number] = [inputs.display[row * 2], inputs.display[row * 2 + 1]];
      const glyphs: RunGlyph[] = [{shape: 'crosshair', at}];
      if (outputs.refusal) return {glyphs, readout: outputs.refusal, spotlight: null};
      const validity = peek(outputs.validity)?.[row];
      const source = peek(outputs.sourceRows)?.[row];
      const sampleAt: [number, number] = [at[0] + halfWidth, at[1]];
      if (validity) glyphs.push({shape: 'crosshair', at: sampleAt});
      const status =
        validity === undefined
          ? 'reading…'
          : validity
            ? `source row ${source ?? '…'}`
            : 'masked · NaN XYZ';
      return {
        glyphs,
        readout: `Slot ${row} · ${status}`,
        spotlight: {at: overOutput ? sampleAt : at, radius: 0.19}
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'dots', context: true, positions: outputs.input, radius: 5.5},
    ...(extra && !outputs.refusal
      ? [
          {
            layer: 'dots' as const,
            positions: extra,
            radius: 8.5,
            color: [...theme.categories[0], 1] as [number, number, number, number]
          }
        ]
      : []),
    {
      layer: 'text',
      labels: [
        {text: 'Splat centres', space: 'canvas', at: [0.25, 0.12]},
        {text: outputs.refusal ?? 'GPU point slots', space: 'canvas', at: [0.75, 0.12]}
      ]
    }
  ]
});
