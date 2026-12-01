// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPULocalFrameProjection,
  type GPULocalFrameProjectionProps
} from './gpu-local-frame-projection';

/** Packed single-chunk graph inputs; raw binary64 positions use uint32x4 word rows. */
export type LocalFrameProjectionOperationProps = Pick<
  GPULocalFrameProjectionProps,
  'id' | 'frame' | 'bounds' | 'tolerance'
> & {
  positions: string;
  /** Expected graph vector format. Defaults to float32x2. */
  positionsFormat?: 'float32x2' | 'uint32x4';
  rowCount: number;
  output: string;
  validity?: string;
};

/** @internal Capture the logical shape and bounds shared by both projection forms. */
export function captureLocalFrameProjectionOperationProps(
  props: LocalFrameProjectionOperationProps
) {
  const captured = captureConstructionFields(props, [
    'id',
    'frame',
    'bounds',
    'tolerance',
    'positions',
    'positionsFormat',
    'rowCount',
    'output',
    'validity'
  ]);
  return {...captured, bounds: Object.freeze([...captured.bounds]) as typeof captured.bounds};
}

/** Operation form of GPULocalFrameProjection. */
export class GPULocalFrameProjectionOperation extends GPUContributorOperation {
  constructor(props: LocalFrameProjectionOperationProps) {
    props = captureLocalFrameProjectionOperationProps(props);
    const id = props.id ?? 'gpu-local-frame-projection';
    const {positionsFormat} = props;
    validateRequirement(
      id,
      positionsFormat === undefined ||
        positionsFormat === 'float32x2' ||
        positionsFormat === 'uint32x4',
      'positionsFormat must be float32x2 or uint32x4'
    );
    super({
      id,
      inputs: {positions: props.positions},
      outputs: {
        output: {value: props.output, format: 'float32x2', length: props.rowCount},
        ...(props.validity === undefined
          ? {}
          : {
              validity: {
                value: props.validity,
                format: 'uint32',
                length: props.rowCount
              }
            })
      },
      createContributor: getView =>
        new GPULocalFrameProjection({
          ...props,
          id,
          positions:
            positionsFormat === 'uint32x4'
              ? getView('positions', 'uint32x4')
              : getView('positions', 'float32x2'),
          output: getView<'float32x2'>('output'),
          validity: props.validity === undefined ? undefined : getView<'uint32'>('validity')
        })
    });
  }
}
