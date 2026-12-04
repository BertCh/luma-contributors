// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {
  createParallelWorldsEnsembleProps,
  ParallelWorldsResources,
  type ParallelWorldsEnsembleInputs
} from '../../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-ensemble';
import {GPURasterFireSpreadEnsemble} from '../../../src/raster-analysis/fire-spread/scenario-ensemble/index';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';

/** Minimal Parallel Worlds example. Only the summary is read back by run(). */
export function createParallelWorldsExample(device: Device, options: ParallelWorldsEnsembleInputs) {
  const resources = new ParallelWorldsResources(device);
  let ensemble: GPURasterFireSpreadEnsemble | undefined;
  let destroyed = false;
  try {
    const props = createParallelWorldsEnsembleProps(resources, options);
    async function readSummary() {
      const [probability, validCount] = await Promise.all([
        readFloat32(props.summary.mean),
        readUint32(props.summary.validCount)
      ]);
      return {probability, validCount};
    }
    return {
      props,
      readSummary,
      async run() {
        if (destroyed) throw new Error('parallel-worlds example must be live');
        ensemble ??= resources.track(new GPURasterFireSpreadEnsemble(props));
        ensemble.submit();
        return await readSummary();
      },
      destroy() {
        destroyed = true;
        resources.destroy();
      }
    };
  } catch (error) {
    resources.destroy();
    throw error;
  }
}
