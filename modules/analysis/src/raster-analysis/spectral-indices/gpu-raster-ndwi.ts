// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  RasterSpectralIndex,
  snapshotSpectralIndexProps,
  type SpectralIndexProps
} from './raster-spectral-index';

/**
 * Explicit NDWI convention: Gao vegetation liquid water versus McFeeters open water (OTB NDWI2).
 * The original Gao bands center around 0.86 and 1.24 micrometers; a different shortwave band is
 * a sensor-specific adaptation. McFeeters uses visible green and near infrared.
 */
export type GPURasterNDWIProps = SpectralIndexProps &
  (
    | {
        method: 'gao';
        nearInfrared: GPURasterBand;
        shortwaveInfrared: GPURasterBand;
      }
    | {
        method: 'mcfeeters';
        green: GPURasterBand;
        nearInfrared: GPURasterBand;
      }
  );

/** Calibrated `(green - NIR)/(green + NIR)` or `(NIR - SWIR)/(NIR + SWIR)`. */
export class GPURasterNDWI
  extends RasterSpectralIndex<GPURasterNDWIProps>
  implements GPUCommandNodeProducer
{
  constructor(inputProps: GPURasterNDWIProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'width',
      'height',
      'output',
      'outputValidity',
      'epsilon',
      'clamp',
      'method'
    ]);
    const {method} = captured;
    if (method !== 'gao' && method !== 'mcfeeters')
      throw new Error('GPURasterNDWI requires an explicit gao or mcfeeters method');
    // Use the captured discriminator to select the source fields without reading the live method again.
    let props: Readonly<GPURasterNDWIProps>;
    if (method === 'gao') {
      const sources = captureConstructionFields(
        inputProps as Pick<
          Extract<GPURasterNDWIProps, {method: 'gao'}>,
          'nearInfrared' | 'shortwaveInfrared'
        >,
        ['nearInfrared', 'shortwaveInfrared']
      );
      props = snapshotSpectralIndexProps({...captured, method, ...sources}, [
        'method',
        'nearInfrared',
        'shortwaveInfrared'
      ]);
    } else {
      const sources = captureConstructionFields(
        inputProps as Pick<
          Extract<GPURasterNDWIProps, {method: 'mcfeeters'}>,
          'nearInfrared' | 'green'
        >,
        ['nearInfrared', 'green']
      );
      props = snapshotSpectralIndexProps({...captured, method, ...sources}, [
        'method',
        'nearInfrared',
        'green'
      ]);
    }
    super(props, 'gpu-raster-ndwi', [
      props.nearInfrared,
      props.method === 'gao' ? props.shortwaveInfrared : props.green
    ]);
  }

  /** Adds one public band-math pass; sensor selection and quality-bit decoding stay caller-owned. */
  protected addIndexNodes<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    const props = this.props;
    this.addOutput(
      graph,
      props.method === 'gao' ? props.nearInfrared : props.green,
      props.method === 'gao' ? props.shortwaveInfrared : props.nearInfrared,
      'normalized-difference'
    );
  }
}
