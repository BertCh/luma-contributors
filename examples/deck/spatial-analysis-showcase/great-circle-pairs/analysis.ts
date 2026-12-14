// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ScatterplotLayer} from '@deck.gl/layers';
import {gpuGreatCirclePairs} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import {GPUGraph, gpuExpression, type GPUVector} from '@luma.gl/graph/api';

type Routes = {origins: GPUVector<'float32x2'>; targets: GPUVector<'float32x2'>};

/** Borrow Deck's device and two aligned longitude/latitude columns. */
export async function createRouteMidpoints(device: Device, routes: Routes) {
  const graph = new GPUGraph({id: 'route-midpoints'});
  // Deck's binary attributes each take one concrete buffer. Keep that shape on updates.
  const length = routes.origins.length;
  const positions = {type: 'vector', format: 'float32x2', length, chunkLengths: [length]} as const;
  graph.addInput('origins', positions);
  graph.addInput('targets', positions);
  graph
    .add(gpuGreatCirclePairs, {
      origins: 'origins',
      targets: 'targets',
      distances: 'meters',
      midpoints: 'centers',
      approximation: 'ambiguous'
    })
    .add(gpuExpression, {
      output: 'radii',
      // Suppress near-antipodal midpoints without changing the picking index.
      expression: 'meters * (1 - float32(ambiguous))'
    });
  const compiled = graph.compile(device, {
    outputs: {
      centers: {type: 'vector', format: 'float32x2'},
      radii: {type: 'vector', format: 'float32'}
    }
  });
  try {
    const outputs = await compiled.run({inputs: routes});
    const releaseOutputs = () => {
      outputs.centers.destroy();
      outputs.radii.destroy();
    };
    try {
      const layer = new ScatterplotLayer({
        id: 'route-midpoints',
        data: {length, attributes: {getPosition: outputs.centers, getRadius: outputs.radii}},
        radiusUnits: 'pixels',
        radiusScale: 4 / 100000,
        radiusMaxPixels: 20,
        getFillColor: [0, 148, 150, 220],
        pickable: true
      });
      return {
        layer,
        /** Submit new coordinates into the existing attributes, then request a Deck redraw. */
        async update(next: Routes) {
          await compiled.run({inputs: next, outputTargets: outputs});
        },
        /** Remove the layer or finalize Deck before releasing its borrowed attributes. */
        destroy() {
          compiled.destroy();
          releaseOutputs();
        }
      };
    } catch (error) {
      releaseOutputs();
      throw error;
    }
  } catch (error) {
    compiled.destroy();
    throw error;
  }
}
