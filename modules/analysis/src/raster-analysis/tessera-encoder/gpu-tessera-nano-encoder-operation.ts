// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUTesseraNanoEncoder, type GPUTesseraNanoEncoderProps} from './gpu-tessera-nano-encoder';
import {
  captureTesseraNanoConfiguration,
  TESSERA_NANO_EMBEDDING_DIMENSIONS
} from './tessera-nano-parameters';

type ObservationPorts = {observationCount: number; observations: string; mask?: string};

/** Logical graph values for the same packed rows used by the command-node contributor. */
export type TesseraNanoEncoderOperationProps = Pick<
  GPUTesseraNanoEncoderProps,
  'id' | 'pixelCount' | 'standardize' | 'weightLayout'
> & {
  sentinel2?: ObservationPorts;
  sentinel1Ascending?: ObservationPorts;
  sentinel1Descending?: ObservationPorts;
  weights: string;
  output: {
    vectors: string;
    validity: string;
    status: {invalidCount: string};
    quantized?: {words: string; scales: string};
  };
};

/** TESSERA Nano inference as a published graph command operation. */
export class GPUTesseraNanoEncoderOperation extends GPUContributorOperation {
  constructor(props: TesseraNanoEncoderOperationProps) {
    const {
      id,
      pixelCount,
      standardize,
      weights,
      weightLayout,
      sentinel2,
      sentinel1Ascending,
      sentinel1Descending,
      output
    } = captureTesseraNanoConfiguration(props);
    const {status, quantized} = output;
    const dimensions = TESSERA_NANO_EMBEDDING_DIMENSIONS;
    super({
      id,
      inputs: {
        weights,
        ...(sentinel2 ? {opticalObservations: sentinel2.observations} : {}),
        ...(sentinel2?.mask === undefined ? {} : {opticalMask: sentinel2.mask}),
        ...(sentinel1Ascending ? {ascendingObservations: sentinel1Ascending.observations} : {}),
        ...(sentinel1Ascending?.mask === undefined ? {} : {ascendingMask: sentinel1Ascending.mask}),
        ...(sentinel1Descending ? {descendingObservations: sentinel1Descending.observations} : {}),
        ...(sentinel1Descending?.mask === undefined
          ? {}
          : {descendingMask: sentinel1Descending.mask})
      },
      outputs: {
        vectors: {value: output.vectors, format: 'float32', length: pixelCount * dimensions},
        validity: {value: output.validity, format: 'uint32', length: pixelCount},
        invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
        ...(quantized
          ? {
              words: {
                value: quantized.words,
                format: 'uint32',
                length: (pixelCount * dimensions) / 4
              },
              scales: {value: quantized.scales, format: 'float32', length: pixelCount}
            }
          : {})
      },
      emptyOutputPorts: ['vectors', 'validity', 'words', 'scales'],
      createContributor: getView =>
        new GPUTesseraNanoEncoder({
          id,
          pixelCount,
          standardize,
          weightLayout,
          weights: getView('weights', 'float32'),
          sentinel2: sentinel2 && {
            observationCount: sentinel2.observationCount,
            observations: getView('opticalObservations', 'float32'),
            mask: sentinel2.mask === undefined ? undefined : getView('opticalMask', 'uint32')
          },
          sentinel1Ascending: sentinel1Ascending && {
            observationCount: sentinel1Ascending.observationCount,
            observations: getView('ascendingObservations', 'float32'),
            mask:
              sentinel1Ascending.mask === undefined ? undefined : getView('ascendingMask', 'uint32')
          },
          sentinel1Descending: sentinel1Descending && {
            observationCount: sentinel1Descending.observationCount,
            observations: getView('descendingObservations', 'float32'),
            mask:
              sentinel1Descending.mask === undefined
                ? undefined
                : getView('descendingMask', 'uint32')
          },
          output: {
            vectors: getView<'float32'>('vectors'),
            validity: getView<'uint32'>('validity'),
            status: {invalidCount: getView<'uint32'>('invalidCount')},
            quantized: quantized && {
              words: getView<'uint32'>('words'),
              scales: getView<'float32'>('scales')
            }
          }
        })
    });
  }
}
