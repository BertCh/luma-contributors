// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {
  GPUPromptExtractionImageRecipeProps,
  GPUPromptExtractionRecipeProps
} from '../../../src/raster-analysis/prompt-extraction/index';
import {getMobileSAMOutputSizes} from '../../../src/raster-analysis/segment-anything/index';
import {
  band,
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from '../segment-anything/mobile-sam-test-data';
import {createPromptExtractionTestOutput, PROMPT_TEST_GRID} from './prompt-extraction-oracle';

export function createPromptExtractionRecipeProps(graph: GPUCommandGraph) {
  let nextView = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number,
    id = `input-${nextView++}`
  ) => createTransientView(graph, id, format, length);
  const configuration = SYNTHETIC_MOBILE_SAM_CONFIGURATION;
  const grid = PROMPT_TEST_GRID;
  const size = getMobileSAMOutputSizes(grid, 2, true, true, configuration);
  const cellCount = grid.width * grid.height;
  const weights = Object.fromEntries(
    Object.entries(getSyntheticMobileSAMWeights().groups).map(([name, words]) => [
      name,
      view('float32', words.length, name)
    ])
  );
  const persistentView = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(graph.importBuffer({id, byteLength: 4 * length, usage: Buffer.STORAGE}), {
      format,
      length
    });
  const embedding = persistentView('embedding', 'float32', size.embedding);
  const complete = persistentView('encode-complete', 'uint32', 1);
  const imageProps: GPUPromptExtractionImageRecipeProps = {
    grid,
    configuration,
    weights,
    image: [
      band(view('float32', cellCount)),
      band(view('float32', cellCount)),
      band(view('float32', cellCount))
    ],
    output: {embedding, status: {complete}}
  };
  const recipeProps: GPUPromptExtractionRecipeProps = {
    cache: {grid, configuration, embedding, status: {complete}},
    weights,
    pointCount: 2,
    hasBox: true,
    parameters: view('uint32', 12),
    output: createPromptExtractionTestOutput(
      (name, format, length) => view(format, length, name),
      cellCount
    )
  };
  return {imageProps, recipeProps};
}
