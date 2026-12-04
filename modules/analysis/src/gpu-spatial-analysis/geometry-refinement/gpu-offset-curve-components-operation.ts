// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUOffsetCurveComponents,
  type GPUOffsetCurveComponentsProps
} from './gpu-offset-curve-components';

/** Graph names and explicit output lengths; all properties are compile-time. */
export type OffsetCurveComponentsOperationProps = Pick<
  GPUOffsetCurveComponentsProps,
  | 'id'
  | 'distance'
  | 'tolerance'
  | 'rowsPerVertex'
  | 'intersectionCapacity'
  | 'segmentCapacity'
  | 'maximumIterations'
> & {
  original: {positions: string; lineOffsets: string; featureOffsets?: string};
  raw: {positions: string; lineOffsets: string; featureOffsets?: string};
  lineCount: number;
  vertexCapacity: number;
  componentCapacity: number;
  output: {positions: string; components: string; sourceEdges: string; status: string};
};

/** GPU component operation. */
export class GPUOffsetCurveComponentsOperation extends GPUContributorOperation {
  constructor(props: OffsetCurveComponentsOperationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'original',
      'raw',
      'lineCount',
      'distance',
      'tolerance',
      'rowsPerVertex',
      'intersectionCapacity',
      'segmentCapacity',
      'maximumIterations',
      'vertexCapacity',
      'componentCapacity',
      'output'
    ]);
    props = Object.freeze({
      ...snapshot,
      original: captureConstructionFields(snapshot.original, [
        'positions',
        'lineOffsets',
        'featureOffsets'
      ]),
      raw: captureConstructionFields(snapshot.raw, ['positions', 'lineOffsets', 'featureOffsets']),
      output: captureConstructionFields(snapshot.output, [
        'positions',
        'components',
        'sourceEdges',
        'status'
      ])
    });
    const id = props.id ?? 'offset-curve-components';
    validateCapacity(id, 'lineCount', props.lineCount);
    validateCapacity(id, 'maximumIterations', props.maximumIterations ?? 0, 0);
    validateRequirement(
      id,
      Boolean(props.original.featureOffsets) === Boolean(props.raw.featureOffsets),
      'original.featureOffsets and raw.featureOffsets must both be absent or both name identical feature-to-part grouping; provide both input values'
    );
    super({
      id,
      inputs: {
        originalPositions: props.original.positions,
        originalOffsets: props.original.lineOffsets,
        rawPositions: props.raw.positions,
        rawOffsets: props.raw.lineOffsets,
        ...(props.original.featureOffsets ? {originalFeatures: props.original.featureOffsets} : {}),
        ...(props.raw.featureOffsets ? {rawFeatures: props.raw.featureOffsets} : {})
      },
      outputs: {
        positions: {
          value: props.output.positions,
          format: 'float32x2',
          length: props.vertexCapacity
        },
        components: {
          value: props.output.components,
          format: 'uint32x4',
          length: props.componentCapacity
        },
        sourceEdges: {
          value: props.output.sourceEdges,
          format: 'uint32',
          length: props.vertexCapacity
        },
        status: {value: props.output.status, format: 'uint32x4', length: 2}
      },
      createContributor: getView => {
        const originalOffsets = getView('originalOffsets', 'uint32');
        const rawOffsets = getView('rawOffsets', 'uint32');
        const offsetCount = props.lineCount + 1;
        validateViewLength(
          id,
          'original.lineOffsets',
          originalOffsets,
          offsetCount,
          'lineCount + 1'
        );
        validateViewLength(id, 'raw.lineOffsets', rawOffsets, offsetCount, 'lineCount + 1');
        return new GPUOffsetCurveComponents({
          ...props,
          original: {
            positions: getView('originalPositions', 'float32x2'),
            lineOffsets: originalOffsets,
            featureOffsets: props.original.featureOffsets
              ? getView('originalFeatures', 'uint32')
              : undefined
          },
          raw: {
            positions: getView('rawPositions', 'float32x2'),
            lineOffsets: rawOffsets,
            featureOffsets: props.raw.featureOffsets ? getView('rawFeatures', 'uint32') : undefined
          },
          output: {
            positions: getView<'float32x2'>('positions'),
            components: getView<'uint32x4'>('components'),
            sourceEdges: getView<'uint32'>('sourceEdges'),
            status: getView<'uint32x4'>('status')
          }
        });
      },
      emptyOutputPorts: ['positions', 'components', 'sourceEdges']
    });
  }
}
