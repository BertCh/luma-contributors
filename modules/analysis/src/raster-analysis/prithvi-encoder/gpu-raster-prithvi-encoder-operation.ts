// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterPrithviEncoder,
  requirePrithviComplete,
  validatePrithviLocationContext,
  type GPURasterPrithviEncoderProps,
  type PrithviHLSBand,
  type PrithviRasterFrame
} from './gpu-raster-prithvi-encoder';
import {
  capturePrithviFrames,
  planPrithviEncoderWeights,
  PRITHVI_ENCODER_ID,
  PRITHVI_HLS_BANDS,
  resolvePrithviGrid
} from './prithvi-encoder-parameters';

type BandPorts = {values: string; validity?: string};

export type RasterPrithviEncoderOperationProps = Pick<
  GPURasterPrithviEncoderProps,
  'id' | 'grid' | 'standardize' | 'spatialContext' | 'maximumWeightBufferBytes'
> & {
  frames: readonly Readonly<Record<PrithviHLSBand, BandPorts>>[];
  temporalCoordinates?: string;
  locationCoordinates?: string;
  weights: readonly string[];
  output: {vectors: string; validity: string; status: {complete: string}};
};

/** Named graph ports for the Prithvi HLS encoder. */
export class GPURasterPrithviEncoderOperation extends GPUContributorOperation {
  constructor(props: RasterPrithviEncoderOperationProps) {
    const {
      id = PRITHVI_ENCODER_ID,
      grid,
      standardize = true,
      spatialContext,
      maximumWeightBufferBytes,
      frames,
      temporalCoordinates,
      locationCoordinates,
      weights,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'standardize',
      'spatialContext',
      'maximumWeightBufferBytes',
      'frames',
      'temporalCoordinates',
      'locationCoordinates',
      'weights',
      'output'
    ]);
    const frameReferences = capturePrithviFrames(id, frames);
    const shape = resolvePrithviGrid(id, grid, frameReferences.length);
    validateRequirement(id, typeof standardize === 'boolean', 'standardize must be boolean');
    const locationContext = validatePrithviLocationContext(
      id,
      locationCoordinates !== undefined,
      spatialContext
    );
    validateRequirement(
      id,
      Boolean(output),
      'output must supply vectors, validity and status.complete'
    );
    const {vectors, validity, status} = captureConstructionFields(output, [
      'vectors',
      'validity',
      'status'
    ]);
    const complete = requirePrithviComplete(id, status, 'resource-names');

    const inputs: Record<string, string> = {};
    const addInput = (name: string, value: string): string => {
      inputs[name] = value;
      return name;
    };
    const framePorts = frameReferences.map((frame, frameIndex) =>
      PRITHVI_HLS_BANDS.map(bandName => {
        const port = frame?.[bandName];
        const path = `frames[${frameIndex}].${bandName}`;
        validateRequirement(id, Boolean(port), `${path} must supply a values graph name`);
        const {values, validity: bandValidity} = captureConstructionFields(port, [
          'values',
          'validity'
        ]);
        return {
          bandName,
          values: addInput(`${path}.values`, values),
          validity:
            bandValidity === undefined ? undefined : addInput(`${path}.validity`, bandValidity)
        };
      })
    );
    const timePort =
      temporalCoordinates === undefined
        ? undefined
        : addInput('temporalCoordinates', temporalCoordinates);
    const locationPort =
      locationCoordinates === undefined
        ? undefined
        : addInput('locationCoordinates', locationCoordinates);
    const weightLayout = planPrithviEncoderWeights(id, maximumWeightBufferBytes);
    validateRequirement(
      id,
      Array.isArray(weights),
      'weights must be an array of graph value names'
    );
    validateViewLength(id, 'weights', weights, weightLayout.bufferLengths.length);
    const weightPorts = weightLayout.bufferLengths.map((_, index) =>
      addInput(`weights[${index}]`, weights[index])
    );
    const outputPorts = {
      vectors: {value: vectors, format: 'float32', length: shape.patchCount * shape.dimensions},
      validity: {value: validity, format: 'uint32', length: shape.patchCount},
      complete: {value: complete, format: 'uint32', length: 1}
    } as const;
    super({
      id,
      inputs,
      outputs: outputPorts,
      createContributor: getView =>
        new GPURasterPrithviEncoder({
          id,
          grid: shape.inputGrid,
          standardize,
          spatialContext: locationContext,
          maximumWeightBufferBytes,
          frames: framePorts.map(
            frame =>
              Object.fromEntries(
                frame.map(({bandName, values, validity: bandValidity}) => [
                  bandName,
                  {
                    id: bandName,
                    format: 'float32',
                    storage: {kind: 'buffer', values: getView(values, 'float32')},
                    validity:
                      bandValidity === undefined ? undefined : getView(bandValidity, 'uint32')
                  }
                ])
              ) as PrithviRasterFrame
          ),
          temporalCoordinates: timePort === undefined ? undefined : getView(timePort, 'float32'),
          locationCoordinates:
            locationPort === undefined ? undefined : getView(locationPort, 'float32'),
          weights: weightPorts.map(port => getView(port, 'float32')),
          output: {
            vectors: getView<'float32'>('vectors'),
            validity: getView<'uint32'>('validity'),
            status: {complete: getView<'uint32'>('complete')}
          }
        })
    });
  }
}
