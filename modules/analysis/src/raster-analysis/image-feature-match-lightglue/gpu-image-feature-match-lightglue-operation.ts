// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUContributorOperation,
  validateCapacity,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPUContributorOperationOutput,
  GPUContributorOperationViewGetter
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureLightGlueGrid,
  captureLightGlueStatus,
  GPUImageFeatureMatchLightGlue,
  type GPUImageFeatureMatchLightGlueKeypoints,
  type GPUImageFeatureMatchLightGlueOutput,
  type GPUImageFeatureMatchLightGlueProps,
  type GPUImageFeatureMatchLightGlueWeights,
  LIGHTGLUE_FEATURE_FIELDS,
  LIGHTGLUE_MATCH_FIELDS,
  MAXIMUM_LIGHTGLUE_STORAGE_INDEX
} from './gpu-image-feature-match-lightglue';
import {
  ALIKED_DESCRIPTOR_DIMENSIONS,
  LIGHTGLUE_ID,
  LIGHTGLUE_LAYER_COUNT
} from './image-feature-match-lightglue-parameters';

type GraphValueNames<Port> = Port extends GraphDataView
  ? string
  : {[Name in keyof Port]: GraphValueNames<Port[Name]>};
type BandPorts = {values: string; validity?: string};
type ImagePorts = {
  grid: GPUImageFeatureMatchLightGlueProps['first']['grid'];
  bands: readonly [BandPorts] | readonly [BandPorts, BandPorts, BandPorts];
};

export type ImageFeatureMatchLightGlueOperationProps = Pick<
  GPUImageFeatureMatchLightGlueProps,
  'id' | 'keypointCount' | 'maximumIterations'
> & {
  first: ImagePorts;
  second: ImagePorts;
  weights: GraphValueNames<GPUImageFeatureMatchLightGlueWeights>;
  parameters: string;
  matchCapacity: number;
  output: GraphValueNames<GPUImageFeatureMatchLightGlueOutput>;
};

/** ALIKED-n16 and adaptive LightGlue as one command operation in a published GPUGraph. */
export class GPUImageFeatureMatchLightGlueOperation extends GPUContributorOperation {
  constructor(props: ImageFeatureMatchLightGlueOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'first',
      'second',
      'weights',
      'parameters',
      'keypointCount',
      'maximumIterations',
      'matchCapacity',
      'output'
    ]);
    const id = fields.id ?? LIGHTGLUE_ID;
    const capacity = fields.keypointCount ?? 1024;
    const iterations = fields.maximumIterations ?? LIGHTGLUE_LAYER_COUNT;
    validateCapacity(id, 'keypointCount', capacity, 1, MAXIMUM_LIGHTGLUE_STORAGE_INDEX);
    validateCapacity(id, 'maximumIterations', iterations, 1, LIGHTGLUE_LAYER_COUNT);
    validateCapacity(id, 'matchCapacity', fields.matchCapacity, 1, capacity);
    validateRequirement(
      id,
      Boolean(fields.weights),
      'weights must supply ALIKED and LightGlue value names'
    );
    const weights = captureConstructionFields(fields.weights, [
      'aliked',
      'projection',
      'layers',
      'assignment'
    ]);
    validateRequirement(
      id,
      weights.layers?.length === iterations,
      `weights.layers must have exactly maximumIterations (${iterations}) entries`
    );
    const inputs: Record<string, string> = {
      parameters: fields.parameters,
      aliked: weights.aliked,
      projection: weights.projection,
      assignment: weights.assignment
    };
    const layerPorts = Array.from(weights.layers, (value, layer) => {
      const port = `weights.layers[${layer}]`;
      inputs[port] = value;
      return port;
    });

    function declareImage(name: string, image: ImagePorts) {
      const grid = captureLightGlueGrid(id, name, image?.grid);
      validateRequirement(
        id,
        image.bands?.length === 1 || image.bands?.length === 3,
        `${name}.bands must supply one grayscale or three RGB bands`
      );
      const bands = Array.from(image.bands, (band, index) => {
        validateRequirement(
          id,
          Boolean(band),
          `${name}.bands[${index}] must declare packed raster value names`
        );
        const source = captureConstructionFields(band, ['values', 'validity']);
        const values = `${name}.bands[${index}].values`;
        inputs[values] = source.values;
        const validity =
          source.validity === undefined ? undefined : `${name}.bands[${index}].validity`;
        if (validity) inputs[validity] = source.validity as string;
        return {values, validity};
      });
      return (
        getView: GPUContributorOperationViewGetter
      ): GPUImageFeatureMatchLightGlueProps['first'] => {
        const views = bands.map(({values, validity}) => ({
          id: values,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: getView(values, 'float32')},
          validity: validity ? getView(validity, 'uint32') : undefined
        }));
        return {grid, bands: views.length === 1 ? [views[0]] : [views[0], views[1], views[2]]};
      };
    }
    const first = declareImage('first', fields.first);
    const second = declareImage('second', fields.second);

    validateRequirement(
      id,
      Boolean(fields.output?.matches),
      'output must supply first, second and matches'
    );
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    function declare<Format extends 'uint32' | 'float32'>(
      port: string,
      value: string,
      format: Format,
      length: number
    ) {
      outputs[port] = {value, format, length};
      return (getView: GPUContributorOperationViewGetter) => getView<Format>(port);
    }
    function statusPort(prefix: string, field: string, value: string) {
      return declare(`${prefix}.status.${field}`, value, 'uint32', 1);
    }
    function declareCounts(
      prefix: string,
      status: {count: string; requiredCount: string; overflow: string}
    ) {
      const count = statusPort(prefix, 'count', status.count);
      const requiredCount = statusPort(prefix, 'requiredCount', status.requiredCount);
      const overflow = statusPort(prefix, 'overflow', status.overflow);
      return (getView: GPUContributorOperationViewGetter) => ({
        count: count(getView),
        requiredCount: requiredCount(getView),
        overflow: overflow(getView)
      });
    }
    function declareFeatures(
      prefix: string,
      source: GraphValueNames<GPUImageFeatureMatchLightGlueKeypoints>
    ) {
      validateRequirement(id, Boolean(source), `output.${prefix} must supply keypoint value names`);
      const {status, coordinates, scores, descriptors, validity} = captureConstructionFields(
        source,
        ['status', 'coordinates', 'scores', 'descriptors', 'validity']
      );
      const viewStatus = captureLightGlueStatus(
        id,
        `output.${prefix}.status`,
        status,
        LIGHTGLUE_FEATURE_FIELDS
      );
      const counts = declareCounts(prefix, viewStatus);
      const invalidCount =
        viewStatus.invalidCount === undefined
          ? undefined
          : statusPort(prefix, 'invalidCount', viewStatus.invalidCount);
      const getCoordinates = declare(`${prefix}.coordinates`, coordinates, 'float32', capacity * 2);
      const getScores = declare(`${prefix}.scores`, scores, 'float32', capacity);
      const getDescriptors = declare(
        `${prefix}.descriptors`,
        descriptors,
        'float32',
        capacity * ALIKED_DESCRIPTOR_DIMENSIONS
      );
      const getValidity = declare(`${prefix}.validity`, validity, 'uint32', capacity);
      return (
        getView: GPUContributorOperationViewGetter
      ): GPUImageFeatureMatchLightGlueKeypoints => ({
        coordinates: getCoordinates(getView),
        scores: getScores(getView),
        descriptors: getDescriptors(getView),
        validity: getValidity(getView),
        status: {...counts(getView), invalidCount: invalidCount?.(getView)}
      });
    }
    const firstOutput = declareFeatures('first', fields.output.first);
    const secondOutput = declareFeatures('second', fields.output.second);
    const pairs = captureConstructionFields(fields.output.matches, [
      'scores',
      'leftRows',
      'rightRows',
      'status'
    ]);
    const pairStatus = captureLightGlueStatus(
      id,
      'output.matches.status',
      pairs.status,
      LIGHTGLUE_MATCH_FIELDS
    );
    const counts = declareCounts('matches', pairStatus);
    const complete =
      pairStatus.complete === undefined
        ? undefined
        : statusPort('matches', 'complete', pairStatus.complete);
    const iterationCount = statusPort('matches', 'iterationCount', pairStatus.iterationCount);
    const converged = statusPort('matches', 'converged', pairStatus.converged);
    const iterationLimitReached = statusPort(
      'matches',
      'iterationLimitReached',
      pairStatus.iterationLimitReached
    );
    const leftRows = declare('matches.leftRows', pairs.leftRows, 'uint32', fields.matchCapacity);
    const rightRows = declare('matches.rightRows', pairs.rightRows, 'uint32', fields.matchCapacity);
    const scores = declare('matches.scores', pairs.scores, 'float32', fields.matchCapacity);

    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUImageFeatureMatchLightGlue({
          id,
          keypointCount: capacity,
          maximumIterations: iterations,
          first: first(getView),
          second: second(getView),
          weights: {
            aliked: getView('aliked', 'float32'),
            projection: getView('projection', 'float32'),
            layers: layerPorts.map(port => getView(port, 'float32')),
            assignment: getView('assignment', 'float32')
          },
          parameters: getView('parameters', 'float32'),
          output: {
            first: firstOutput(getView),
            second: secondOutput(getView),
            matches: {
              leftRows: leftRows(getView),
              rightRows: rightRows(getView),
              scores: scores(getView),
              status: {
                ...counts(getView),
                complete: complete?.(getView),
                iterationCount: iterationCount(getView),
                converged: converged(getView),
                iterationLimitReached: iterationLimitReached(getView)
              }
            }
          }
        })
    });
  }
}
