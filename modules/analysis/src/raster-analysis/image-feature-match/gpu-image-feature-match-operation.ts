// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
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
  AFFINE_STATUS_FIELDS,
  captureXFeatGrid,
  captureXFeatMatchOptions,
  captureXFeatStatus,
  captureXFeatWeightLayout,
  FEATURE_STATUS_FIELDS,
  GPUImageFeatureMatch,
  MATCH_STATUS_FIELDS,
  type GPUImageFeatureMatchAffine,
  type GPUImageFeatureMatchImage,
  type GPUImageFeatureMatchKeypoints,
  type GPUImageFeatureMatchPairs,
  type GPUImageFeatureMatchProps
} from './gpu-image-feature-match';
import {
  XFEAT_DESCRIPTOR_DIMENSIONS,
  type XFeatWeightLayout
} from './image-feature-match-parameters';

type GraphValueNames<Port> = Port extends GraphDataView
  ? string
  : {[Name in keyof Port]: GraphValueNames<Port[Name]>};
type BandPorts = {values: string; validity?: string};
type ImagePorts = {
  grid: GPUImageFeatureMatchImage['grid'];
  bands: readonly [BandPorts] | readonly [BandPorts, BandPorts, BandPorts];
};

/** The same XFeat operation with logical GPUGraph value names in place of packed views. */
export type ImageFeatureMatchOperationProps = Pick<
  GPUImageFeatureMatchProps,
  'id' | 'channels' | 'keypointCount' | 'maximumIterations'
> & {
  first: ImagePorts;
  second: ImagePorts;
  weights: {shards: readonly string[]; layout: XFeatWeightLayout};
  parameters: string;
  matchCapacity: number;
  output: {
    first: GraphValueNames<GPUImageFeatureMatchKeypoints>;
    second: GraphValueNames<GPUImageFeatureMatchKeypoints>;
    matches: GraphValueNames<GPUImageFeatureMatchPairs>;
    affine?: GraphValueNames<GPUImageFeatureMatchAffine>;
  };
};

/** Sparse XFeat as a command operation in a published GPUGraph. */
export class GPUImageFeatureMatchOperation extends GPUContributorOperation {
  constructor(props: ImageFeatureMatchOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'channels',
      'keypointCount',
      'maximumIterations',
      'first',
      'second',
      'weights',
      'parameters',
      'matchCapacity',
      'output'
    ]);
    const {id, keypointCount, maximumIterations, channels, architecture} =
      captureXFeatMatchOptions(fields);
    validateCapacity(id, 'matchCapacity', fields.matchCapacity, 1, keypointCount);
    validateRequirement(id, Boolean(fields.weights), 'weights must supply shards and layout');
    const weights = captureConstructionFields(fields.weights, ['shards', 'layout']);
    const layout = captureXFeatWeightLayout(
      id,
      weights.shards,
      weights.layout,
      Object.values(architecture).flat()
    );
    const inputs: Record<string, string> = {parameters: fields.parameters};
    const weightPorts = Array.from(weights.shards, (value, index) => {
      const port = `weightShard${index}`;
      inputs[port] = value;
      return port;
    });
    const first = declareImage(id, inputs, 'first', fields.first);
    const second = declareImage(id, inputs, 'second', fields.second);
    validateRequirement(id, Boolean(fields.output), 'output must supply first, second and matches');
    const names = captureConstructionFields(fields.output, [
      'first',
      'second',
      'matches',
      'affine'
    ]);
    validateRequirement(
      id,
      Boolean(names.affine) === maximumIterations > 0,
      'output.affine and maximumIterations must be supplied together'
    );

    const outputs: Record<string, GPUContributorOperationOutput> = {};
    function declareOutput<Format extends 'float32' | 'uint32'>(
      port: string,
      format: Format,
      length: number,
      value: string
    ) {
      outputs[port] = {value, format, length};
      return (getView: GPUContributorOperationViewGetter) => getView<Format>(port);
    }
    function declareStatus(prefix: string, status: Readonly<Record<string, string | undefined>>) {
      for (const [name, value] of Object.entries(status)) {
        if (value !== undefined) declareOutput(`${prefix}.${name}`, 'uint32', 1, value);
      }
      return (getView: GPUContributorOperationViewGetter) => ({
        count: getView<'uint32'>(`${prefix}.count`),
        requiredCount: getView<'uint32'>(`${prefix}.requiredCount`),
        overflow: getView<'uint32'>(`${prefix}.overflow`)
      });
    }
    function declareFeatures(
      prefix: string,
      value: GraphValueNames<GPUImageFeatureMatchKeypoints>
    ) {
      validateRequirement(id, Boolean(value), `output.${prefix} must supply keypoint value names`);
      const names = captureConstructionFields(value, [
        'coordinates',
        'scores',
        'descriptors',
        'validity',
        'status'
      ]);
      const status = captureXFeatStatus(
        id,
        `output.${prefix}.status`,
        names.status,
        FEATURE_STATUS_FIELDS
      );
      const bindStatus = declareStatus(`${prefix}.status`, status);
      const coordinates = declareOutput(
        `${prefix}.coordinates`,
        'float32',
        keypointCount * 2,
        names.coordinates
      );
      const scores = declareOutput(`${prefix}.scores`, 'float32', keypointCount, names.scores);
      const descriptors = declareOutput(
        `${prefix}.descriptors`,
        'float32',
        keypointCount * XFEAT_DESCRIPTOR_DIMENSIONS,
        names.descriptors
      );
      const validity = declareOutput(`${prefix}.validity`, 'uint32', keypointCount, names.validity);
      return (getView: GPUContributorOperationViewGetter): GPUImageFeatureMatchKeypoints => ({
        coordinates: coordinates(getView),
        scores: scores(getView),
        descriptors: descriptors(getView),
        validity: validity(getView),
        status: {
          ...bindStatus(getView),
          ...(status.invalidCount === undefined
            ? {}
            : {invalidCount: getView<'uint32'>(`${prefix}.status.invalidCount`)})
        }
      });
    }
    function declareMatches(value: GraphValueNames<GPUImageFeatureMatchPairs>) {
      validateRequirement(id, Boolean(value), 'output.matches must supply match value names');
      const names = captureConstructionFields(value, ['leftRows', 'rightRows', 'scores', 'status']);
      const status = captureXFeatStatus(
        id,
        'output.matches.status',
        names.status,
        MATCH_STATUS_FIELDS
      );
      const bindStatus = declareStatus('matches.status', status);
      const leftRows = declareOutput(
        'matches.leftRows',
        'uint32',
        fields.matchCapacity,
        names.leftRows
      );
      const rightRows = declareOutput(
        'matches.rightRows',
        'uint32',
        fields.matchCapacity,
        names.rightRows
      );
      const scores = declareOutput('matches.scores', 'float32', fields.matchCapacity, names.scores);
      return (getView: GPUContributorOperationViewGetter): GPUImageFeatureMatchPairs => ({
        leftRows: leftRows(getView),
        rightRows: rightRows(getView),
        scores: scores(getView),
        status: {
          ...bindStatus(getView),
          ...(status.complete === undefined
            ? {}
            : {
                complete: getView<'uint32'>('matches.status.complete')
              })
        }
      });
    }
    function declareAffine(value: GraphValueNames<GPUImageFeatureMatchAffine>) {
      const names = captureConstructionFields(value, [
        'coefficients',
        'inlierCount',
        'validity',
        'status'
      ]);
      const status = captureXFeatStatus(
        id,
        'output.affine.status',
        names.status,
        AFFINE_STATUS_FIELDS
      );
      for (const name of AFFINE_STATUS_FIELDS)
        declareOutput(`affine.status.${name}`, 'uint32', 1, status[name]);
      const coefficients = declareOutput('affine.coefficients', 'float32', 6, names.coefficients);
      const inlierCount = declareOutput('affine.inlierCount', 'uint32', 1, names.inlierCount);
      const validity = declareOutput('affine.validity', 'uint32', 1, names.validity);
      return (getView: GPUContributorOperationViewGetter): GPUImageFeatureMatchAffine => ({
        coefficients: coefficients(getView),
        inlierCount: inlierCount(getView),
        validity: validity(getView),
        status: {
          iterationCount: getView('affine.status.iterationCount'),
          converged: getView('affine.status.converged'),
          iterationLimitReached: getView('affine.status.iterationLimitReached'),
          approximation: getView('affine.status.approximation')
        }
      });
    }
    const firstOutput = declareFeatures('first', names.first);
    const secondOutput = declareFeatures('second', names.second);
    const matches = declareMatches(names.matches);
    const affine = names.affine && declareAffine(names.affine);

    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUImageFeatureMatch({
          id,
          channels,
          keypointCount,
          maximumIterations: maximumIterations || undefined,
          first: first(getView),
          second: second(getView),
          weights: {shards: weightPorts.map(port => getView(port, 'float32')), layout},
          parameters: getView('parameters', 'float32'),
          output: {
            first: firstOutput(getView),
            second: secondOutput(getView),
            matches: matches(getView),
            affine: affine?.(getView)
          }
        })
    });
  }
}

function declareImage(
  id: string,
  inputs: Record<string, string>,
  prefix: string,
  image: ImagePorts
) {
  validateRequirement(id, Boolean(image), `${prefix} must supply a grid and bands`);
  const fields = captureConstructionFields(image, ['grid', 'bands']);
  const grid = captureXFeatGrid(id, prefix, fields.grid);
  validateRequirement(
    id,
    Array.isArray(fields.bands) && (fields.bands.length === 1 || fields.bands.length === 3),
    `${prefix}.bands must contain one grayscale or three RGB bands`
  );
  const ports = Array.from(fields.bands, (band, index) => {
    validateRequirement(
      id,
      Boolean(band),
      `${prefix}.bands[${index}] must supply a graph value name`
    );
    const source = captureConstructionFields(band, ['values', 'validity']);
    const values = `${prefix}.bands[${index}].values`;
    inputs[values] = source.values;
    if (source.validity === undefined) return {values};
    const validity = `${prefix}.bands[${index}].validity`;
    inputs[validity] = source.validity;
    return {values, validity};
  });
  return (getView: GPUContributorOperationViewGetter): GPUImageFeatureMatchImage => {
    const bind = ({values, validity}: BandPorts): GPURasterBufferBand<'float32'> => ({
      id: values,
      format: 'float32',
      storage: {kind: 'buffer', values: getView(values, 'float32')},
      validity: validity === undefined ? undefined : getView(validity, 'uint32')
    });
    const [first, second, third] = ports;
    return {
      grid,
      bands: ports.length === 1 ? [bind(first)] : [bind(first), bind(second), bind(third)]
    };
  };
}
