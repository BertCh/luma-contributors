// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUImageFeatureMatch,
  XFEAT_DESCRIPTOR_DIMENSIONS,
  type GPUImageFeatureMatchAffine,
  type GPUImageFeatureMatchCountStatus,
  type GPUImageFeatureMatchImage,
  type GPUImageFeatureMatchKeypoints
} from '@luma-contributors/analysis/raster-analysis';
import {importGraphBuffer, submitGraph} from '../../spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../spatial-analysis-shared/resources';
import {addProvidedFeatureRegistration, addRegistrationFeatureValidity} from './provided-features';
import {
  IMAGE_REGISTRATION_ID,
  prepareRegistrationInputs,
  type ImageRegistrationProps,
  type RegistrationFeatures,
  type RegistrationImage
} from './registration-inputs';

type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type FeatureOutput = Pick<GPUImageFeatureMatchKeypoints, 'coordinates' | 'validity'> &
  Partial<Pick<GPUImageFeatureMatchKeypoints, 'scores' | 'status'>>;

/** Owns the example's buffers and graph for one submission. The caller owns the device. */
export async function runImageRegistration(device: Device, props: ImageRegistrationProps) {
  const {first, second, input, maximumIterations, parameters, matchCapacity} =
    prepareRegistrationInputs(props);
  const graph = new GPUCommandGraph<void>(device);
  const resources = new SpatialAnalysisResources(device, `${IMAGE_REGISTRATION_ID}-buffer`);
  const outputBuffers = new Map<GraphDataView, Buffer>();
  try {
    const parameterView = uploadFloat('parameters', parameters);
    const matches = {
      leftRows: createWordOutput('matches-first-rows', matchCapacity),
      rightRows: createWordOutput('matches-second-rows', matchCapacity),
      scores: createFloatOutput('matches-scores', matchCapacity),
      status: {...createCountStatus('matches'), complete: createWordOutput('matches-complete')}
    };
    const affine: GPUImageFeatureMatchAffine = {
      coefficients: createFloatOutput('affine-coefficients', 6),
      inlierCount: createWordOutput('affine-inlier-count'),
      validity: createWordOutput('affine-validity'),
      status: {
        iterationCount: createWordOutput('affine-iteration-count'),
        converged: createWordOutput('affine-converged'),
        iterationLimitReached: createWordOutput('affine-iteration-limit-reached'),
        approximation: createWordOutput('affine-approximation')
      }
    };

    let firstOutput: FeatureOutput;
    let secondOutput: FeatureOutput;
    if (input.kind === 'features') {
      const firstFeatures = importFeatures('first', first, input.first);
      const secondFeatures = importFeatures('second', second, input.second);
      firstOutput = firstFeatures;
      secondOutput = secondFeatures;
      addProvidedFeatureRegistration(
        graph,
        firstFeatures,
        secondFeatures,
        parameterView,
        maximumIterations,
        matches,
        affine
      );
    } else {
      const firstFeatures = createXFeatOutput('first', matchCapacity);
      const secondFeatures = createXFeatOutput('second', matchCapacity);
      firstOutput = firstFeatures;
      secondOutput = secondFeatures;
      graph.add(
        new GPUImageFeatureMatch({
          id: IMAGE_REGISTRATION_ID,
          first: importImage('first', first),
          second: importImage('second', second),
          weights: {
            layout: input.layout,
            shards: input.shards.map((shard, index) => uploadFloat(`weight-${index}`, shard))
          },
          channels: input.channels,
          keypointCount: matchCapacity,
          maximumIterations,
          parameters: parameterView,
          output: {first: firstFeatures, second: secondFeatures, matches, affine}
        })
      );
    }

    const compiled = resources.track(await graph.compileAsync());
    submitGraph(device, compiled);
    const [
      firstResult,
      secondResult,
      matchStatus,
      complete,
      leftRows,
      rightRows,
      scores,
      affineResult
    ] = await Promise.all([
      readFeatures(firstOutput),
      readFeatures(secondOutput),
      readCountStatus(matches.status),
      readWord(matches.status.complete),
      readWords(matches.leftRows),
      readWords(matches.rightRows),
      readFloats(matches.scores),
      readAffine(affine)
    ]);
    const {count} = matchStatus;
    return {
      first: firstResult,
      second: secondResult,
      matches: {
        leftRows: leftRows.subarray(0, count),
        rightRows: rightRows.subarray(0, count),
        scores: scores.subarray(0, count),
        status: {...matchStatus, complete}
      },
      affine: affineResult,
      inlierRadius: parameters[2],
      nodeOrder: compiled.stats.nodeOrder
    };
  } finally {
    resources.destroy();
  }

  function uploadFloat(name: string, values: Float32Array) {
    const buffer = resources.createBuffer(name, values);
    const view = importGraphBuffer(graph, buffer.id, buffer, 'float32');
    outputBuffers.set(view, buffer);
    return view;
  }

  function createOutput<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = resources.createBuffer(name, 4 * length);
    const view = importGraphBuffer(graph, buffer.id, buffer, format, length);
    outputBuffers.set(view, buffer);
    return view;
  }

  function createFloatOutput(name: string, length: number) {
    return createOutput(name, 'float32', length);
  }

  function createWordOutput(name: string, length = 1) {
    return createOutput(name, 'uint32', length);
  }

  function createCountStatus(name: string) {
    return {
      count: createWordOutput(`${name}-count`),
      requiredCount: createWordOutput(`${name}-required-count`),
      overflow: createWordOutput(`${name}-overflow`)
    };
  }

  function createXFeatOutput(name: string, capacity: number): GPUImageFeatureMatchKeypoints {
    return {
      coordinates: createFloatOutput(`${name}-coordinates`, capacity * 2),
      scores: createFloatOutput(`${name}-scores`, capacity),
      descriptors: createFloatOutput(`${name}-descriptors`, capacity * XFEAT_DESCRIPTOR_DIMENSIONS),
      validity: createWordOutput(`${name}-validity`, capacity),
      status: {...createCountStatus(name), invalidCount: createWordOutput(`${name}-invalid-count`)}
    };
  }

  function importFeatures(name: string, image: RegistrationImage, features: RegistrationFeatures) {
    const buffer = resources.createBuffer(`${name}-supplied-validity`, features.validity);
    const input = {
      coordinates: uploadFloat(`${name}-coordinates`, features.coordinates),
      descriptors: uploadFloat(`${name}-descriptors`, features.descriptors),
      validity: importGraphBuffer(graph, buffer.id, buffer, 'uint32')
    };
    const validity = createWordOutput(`${name}-validity`, features.validity.length);
    addRegistrationFeatureValidity(graph, name, image, input, validity);
    return {...input, validity};
  }

  function importImage(name: string, image: RegistrationImage): GPUImageFeatureMatchImage {
    return {
      grid: {width: image.width, height: image.height},
      bands: [
        {
          id: name,
          format: 'float32',
          storage: {kind: 'buffer', values: uploadFloat(`${name}-pixels`, image.values)}
        }
      ]
    };
  }

  async function readFloats(view: FloatView) {
    const bytes = await outputBuffers.get(view)!.readAsync();
    return new Float32Array(bytes.buffer, bytes.byteOffset, view.length);
  }

  async function readWords(view: WordView) {
    const bytes = await outputBuffers.get(view)!.readAsync();
    return new Uint32Array(bytes.buffer, bytes.byteOffset, view.length);
  }

  async function readWord(view: WordView) {
    return (await readWords(view))[0];
  }

  async function readCountStatus(status: GPUImageFeatureMatchCountStatus) {
    const [count, requiredCount, overflow] = await Promise.all([
      readWord(status.count),
      readWord(status.requiredCount),
      readWord(status.overflow)
    ]);
    return {count, requiredCount, overflow};
  }

  async function readFeatures(output: FeatureOutput) {
    const [coordinates, validity, scores, counts, invalidCount] = await Promise.all([
      readFloats(output.coordinates),
      readWords(output.validity),
      output.scores && readFloats(output.scores),
      output.status && readCountStatus(output.status),
      output.status?.invalidCount && readWord(output.status.invalidCount)
    ]);
    const count = counts?.count ?? validity.length;
    return {
      coordinates: coordinates.subarray(0, 2 * count),
      validity: validity.subarray(0, count),
      scores: scores?.subarray(0, count),
      status: counts && {...counts, invalidCount}
    };
  }

  async function readAffine(output: GPUImageFeatureMatchAffine) {
    const [
      coefficients,
      inlierCount,
      validity,
      iterationCount,
      converged,
      iterationLimitReached,
      approximation
    ] = await Promise.all([
      readFloats(output.coefficients),
      readWord(output.inlierCount),
      readWord(output.validity),
      readWord(output.status.iterationCount),
      readWord(output.status.converged),
      readWord(output.status.iterationLimitReached),
      readWord(output.status.approximation)
    ]);
    return {
      coefficients,
      inlierCount,
      validity,
      status: {iterationCount, converged, iterationLimitReached, approximation}
    };
  }
}

export type ImageRegistrationResult = Awaited<ReturnType<typeof runImageRegistration>>;
