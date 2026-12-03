// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureGalileoComplete,
  GPURasterGalileoEncoder,
  resolveGalileoShape,
  type GPURasterGalileoEncoderProps
} from './gpu-raster-galileo-encoder';
import {captureGalileoGroupShapes, type GalileoEncoderGroup} from './galileo-parameters';

type BandPort = {values: string; validity?: string; noDataValue?: number};
type EmbeddingPorts = {vectors: string; validity: string};

export type GPURasterGalileoEncoderOperationProps = Pick<
  GPURasterGalileoEncoderProps,
  'id' | 'model' | 'grid' | 'patchSize' | 'timeCount'
> & {
  months?: string;
  groups: Partial<Readonly<Record<GalileoEncoderGroup, readonly BandPort[]>>>;
  parameters: string;
  weights: string;
  output: {
    patches: EmbeddingPorts;
    pixels?: EmbeddingPorts;
    status: {complete: string};
  };
};

/** Galileo encoding through named one-chunk graph values in a published GPUGraph. */
export class GPURasterGalileoEncoderOperation extends GPUContributorOperation {
  constructor(props: GPURasterGalileoEncoderOperationProps) {
    const {id, grid, model, patchSize, timeCount, patchCount, pixelCount, embeddingWidth} =
      resolveGalileoShape(props);
    const {groups, weights, parameters, months, output} = captureConstructionFields(props, [
      'groups',
      'weights',
      'parameters',
      'months',
      'output'
    ]);
    const {groupShapes, hasTemporal} = captureGalileoGroupShapes(
      id,
      groups,
      patchCount,
      patchSize,
      timeCount
    );
    const inputs: Record<string, string> = {weights, parameters};
    if (months !== undefined) inputs['months'] = months;
    const bandPorts = new Map<GalileoEncoderGroup, BandPort[]>();
    for (const {name, bands} of groupShapes) {
      bandPorts.set(
        name,
        bands.map((band, index) => {
          const path = `groups.${name}[${index}]`;
          validateRequirement(id, Boolean(band), `${path} must supply a graph value name`);
          const {values, validity, noDataValue} = captureConstructionFields(band, [
            'values',
            'validity',
            'noDataValue'
          ]);
          const valuePort = `${path}.values`;
          const validityPort = validity === undefined ? undefined : `${path}.validity`;
          inputs[valuePort] = values;
          if (validityPort !== undefined && validity !== undefined) inputs[validityPort] = validity;
          return {values: valuePort, validity: validityPort, noDataValue};
        })
      );
    }
    validateRequirement(
      id,
      !hasTemporal || months !== undefined,
      'months must name a graph value for temporal groups'
    );

    validateRequirement(id, Boolean(output), 'output must supply patches and status.complete');
    const {patches, pixels, status} = captureConstructionFields(output, [
      'patches',
      'pixels',
      'status'
    ]);
    const complete = captureGalileoComplete(id, status, 'resource-names');
    const outputs: Record<string, GPUContributorOperationOutput> = {
      complete: {value: complete, format: 'uint32', length: 1}
    };
    const addEmbeddingPorts = (
      name: 'patches' | 'pixels',
      ports: EmbeddingPorts,
      count: number
    ) => {
      validateRequirement(id, Boolean(ports), `output.${name} must supply vectors and validity`);
      const {vectors, validity} = captureConstructionFields(ports, ['vectors', 'validity']);
      outputs[`${name}.vectors`] = {
        value: vectors,
        format: 'float32',
        length: count * embeddingWidth
      };
      outputs[`${name}.validity`] = {value: validity, format: 'uint32', length: count};
    };
    addEmbeddingPorts('patches', patches, patchCount);
    const hasPixels = pixels !== undefined;
    if (hasPixels) addEmbeddingPorts('pixels', pixels, pixelCount);

    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const resolvedGroups: Partial<
          Record<GalileoEncoderGroup, GPURasterBufferBand<'float32'>[]>
        > = {};
        for (const [name, bands] of bandPorts) {
          resolvedGroups[name] = bands.map(({values, validity, noDataValue}, index) => ({
            id: `${name}-${index}`,
            format: 'float32',
            storage: {kind: 'buffer', values: getView(values, 'float32')},
            validity: validity === undefined ? undefined : getView(validity, 'uint32'),
            noDataValue
          }));
        }
        const readEmbedding = (name: 'patches' | 'pixels') => ({
          vectors: getView<'float32'>(`${name}.vectors`),
          validity: getView<'uint32'>(`${name}.validity`)
        });
        return new GPURasterGalileoEncoder({
          id,
          grid,
          model,
          patchSize,
          timeCount,
          groups: resolvedGroups,
          months: months === undefined ? undefined : getView('months', 'uint32'),
          parameters: getView('parameters', 'float32'),
          weights: getView('weights', 'float32'),
          output: {
            patches: readEmbedding('patches'),
            pixels: hasPixels ? readEmbedding('pixels') : undefined,
            status: {complete: getView<'uint32'>('complete')}
          }
        });
      }
    });
  }
}
