// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatClustering,
  GPUSplatDensity,
  GPUSplatOutlierDetection,
  GPUSplatOverlap
} from '@luma-contributors/analysis/splat-analysis';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createInputBuffer, createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {makeClusteringProps} from './gpu-splat-clustering-test-utils';

it('accepts a neighborhood result only for the same positions handle and range', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `neighborhood-scene-${nextView++}`, format, length);
  const rowCount = 2;
  const defaultPositions = createInputBuffer(device, new Float32Array((rowCount + 1) * 3));
  try {
    const clustering = makeClusteringProps(view, rowCount, 1);
    const importPositions = (id: string) =>
      graph.importBuffer(
        {id, byteLength: defaultPositions.byteLength, usage: defaultPositions.usage},
        defaultPositions
      );
    const sceneHandle = importPositions('scene-positions');
    const layout = {format: 'float32x3', length: rowCount} as const;
    const scene = {...clustering.scene, positions: graph.createDataView(sceneHandle, layout)};
    const overlapOutput = {
      overlaps: view('float32', rowCount),
      maximumOverlaps: view('float32', rowCount),
      maximumOverlapRows: view('uint32', rowCount),
      overlapSums: view('float32', rowCount),
      overlapCounts: view('uint32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
    };
    const densityOutput = {
      fieldDensities: view('float32', rowCount),
      neighborDensities: view('float32', rowCount),
      supportCounts: view('uint32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
    };
    const outlierOutput = {
      reasons: view('uint32', rowCount),
      mask: view('uint32', rowCount),
      scores: view('float32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: {
        candidateOverflow: view('uint32', 1),
        invalidCount: view('uint32', 1),
        flaggedCount: view('uint32', 1)
      }
    };
    const sameRange = graph.createDataView(sceneHandle, layout);
    const shiftedRange = graph.createDataView(sceneHandle, {...layout, byteOffset: 12});
    const separateHandle = importPositions('independently-rebindable-positions');
    const sameDefault = graph.createDataView(separateHandle, layout);
    expect(sameRange).not.toBe(scene.positions);
    expect(separateHandle).not.toBe(sceneHandle);
    const foreignPositions = view('float32x3', rowCount);
    function getNeighborhood(positions: typeof scene.positions) {
      return new GPUPointCloudNeighborhoods({
        positions,
        capacity: 1,
        radius: 1,
        output: {
          indices: view('uint32', rowCount),
          counts: view('uint32', rowCount),
          squaredDistances: view('float32', rowCount),
          status: view('uint32', rowCount)
        }
      }).outputNeighbors;
    }
    const matched = getNeighborhood(sameRange);
    const mismatched = [foreignPositions, shiftedRange, sameDefault].map(getNeighborhood);
    const consumers = {
      'gpu-splat-clustering': (neighbors: typeof matched) =>
        new GPUSplatClustering({...clustering, scene, neighbors}),
      'gpu-splat-overlap': (neighbors: typeof matched) =>
        new GPUSplatOverlap({scene, neighbors, output: overlapOutput}),
      'gpu-splat-density': (neighbors: typeof matched) =>
        new GPUSplatDensity({scene, neighbors, output: densityOutput}),
      'gpu-splat-outlier-detection': (neighbors: typeof matched) =>
        new GPUSplatOutlierDetection({
          scene,
          neighbors,
          criteria: {isolated: true},
          output: outlierOutput
        })
    };
    for (const [id, create] of Object.entries(consumers)) {
      expect(() => create(matched), id).not.toThrow();
      for (const neighbors of mismatched) {
        expect(() => create(neighbors), `${id} with ${neighbors.positions.buffer.id}`).toThrow(
          `${id} neighbors.positions must match`
        );
      }
    }
  } finally {
    defaultPositions.destroy();
    device.destroy();
  }
});
