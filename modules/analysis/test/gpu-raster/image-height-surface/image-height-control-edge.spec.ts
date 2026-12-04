// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUImageHeightSurfaceControlParameterValues} from '../../../src/raster-analysis/image-height-surface/image-height-control-parameters';
import {GPUImageHeightSurface} from '../../../src/raster-analysis/image-height-surface/gpu-image-height-surface';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BACKUP_CONTROL_CASE,
  FAR_PLANE_CONTROL_CASE,
  makeCornerControlCase,
  POOLED_CONTROL_CASE,
  UNEVEN_TILE_CONTROL_CASE
} from './image-height-control-edge-fixtures';
import {
  computePackedHeightControls,
  MISSING_HEIGHT_CONTROL
} from './image-height-control-reference';

type EdgeCase = {
  name: string;
  fixture: typeof POOLED_CONTROL_CASE;
  anchors: number[];
  unresolvedCount: number;
  checkHeight?: {cell: number; height: number};
  suppliedAnchors?: number[];
};

const cases: EdgeCase[] = [
  {
    name: 'a ridge in a rounded-away corner interval',
    fixture: makeCornerControlCase(false),
    anchors: Array.from({length: 6}, () => MISSING_HEIGHT_CONTROL),
    unresolvedCount: 1
  },
  {
    name: 'a DEM hole in a rounded-away corner interval',
    fixture: makeCornerControlCase(true),
    anchors: Array.from({length: 6}, () => MISSING_HEIGHT_CONTROL),
    unresolvedCount: 1
  },
  {
    name: 'consensus found by the pooled least-squares seed',
    fixture: POOLED_CONTROL_CASE,
    anchors: [0, 0, 1, 1, 2, 2],
    unresolvedCount: 0,
    checkHeight: {cell: 0, height: 10 - 1 / 0.101}
  },
  {
    name: 'a high-confidence outlier with an inlier backup in the same tile',
    fixture: BACKUP_CONTROL_CASE,
    anchors: [0, 0, 6, 1, 14, 2],
    unresolvedCount: 0
  },
  {
    name: 'a far-plane hit in the next cell',
    fixture: FAR_PLANE_CONTROL_CASE,
    anchors: [0, 1, 1, 2, 2, 4, ...new Array<number>(18).fill(MISSING_HEIGHT_CONTROL), 3, 25],
    unresolvedCount: 0,
    checkHeight: {cell: 1, height: 0},
    // One other anchor would be insufficient to fit if the explicit route rejected [0, 1].
    suppliedAnchors: [0, 1, 1, 2]
  },
  {
    name: 'two competing cells in the last tile of an uneven lattice',
    fixture: UNEVEN_TILE_CONTROL_CASE,
    anchors: [0, 0, 2, 3, MISSING_HEIGHT_CONTROL, MISSING_HEIGHT_CONTROL, 7, 14],
    unresolvedCount: 0
  }
];

it.each(cases)('handles $name', async ({
  fixture,
  anchors,
  unresolvedCount,
  checkHeight,
  suppliedAnchors
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'height-control-edges'});
  const {scene, inputs, tileShape} = fixture;
  const {grid, imageGrid, terrain, terrainValidity, imageValidity, cameraWords} = scene;
  const buffers: Buffer[] = [];
  const upload = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const download = (words: number) => {
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  const makeBand = (name: string, values: Float32Array, validity: Uint32Array) => ({
    id: name,
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: importGraphBuffer(graph, name, upload(values), 'float32')
    },
    validity: importGraphBuffer(graph, `${name}-validity`, upload(validity), 'uint32')
  });
  const makeOutputs = (name: string) => {
    const heights = download(terrain.length);
    const validity = download(terrain.length);
    const complete = download(1);
    const approximation = download(1);
    return {
      heights,
      validity,
      complete,
      approximation,
      views: {
        heights: importGraphBuffer(graph, `${name}-heights`, heights, 'float32'),
        validity: importGraphBuffer(graph, `${name}-validity`, validity, 'uint32'),
        status: {
          complete: importGraphBuffer(graph, `${name}-complete`, complete, 'uint32'),
          approximation: importGraphBuffer(graph, `${name}-approximation`, approximation, 'uint32')
        }
      }
    };
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const common = {
      mode: 'oblique' as const,
      depthKind: 'relative-inverse-z' as const,
      grid,
      imageGrid,
      terrain: makeBand('terrain', terrain, terrainValidity),
      depth: makeBand('depth', inputs.predictions, imageValidity),
      parameters: importGraphBuffer(graph, 'camera', upload(cameraWords), 'float32')
    };
    const discovered = makeOutputs('discovered');
    const anchorBuffer = download(anchors.length);
    const unresolvedBuffer = download(1);
    graph.add(
      new GPUImageHeightSurface({
        ...common,
        id: 'edge-discovery',
        output: discovered.views,
        groundControls: {
          ...tileShape,
          mask: importGraphBuffer(graph, 'eligibility', upload(inputs.mask), 'uint32'),
          confidence: importGraphBuffer(graph, 'confidence', upload(inputs.confidence), 'float32'),
          parameters: importGraphBuffer(
            graph,
            'thresholds',
            upload(getGPUImageHeightSurfaceControlParameterValues()),
            'float32'
          ),
          output: {
            anchors: importGraphBuffer(graph, 'discovered-anchors', anchorBuffer, 'uint32x2'),
            status: {
              unresolvedCount: importGraphBuffer(graph, 'unresolved', unresolvedBuffer, 'uint32')
            }
          }
        }
      })
    );
    const supplied = suppliedAnchors ? makeOutputs('supplied') : undefined;
    if (supplied && suppliedAnchors) {
      graph.add(
        new GPUImageHeightSurface({
          ...common,
          id: 'edge-supplied',
          output: supplied.views,
          anchors: importGraphBuffer(
            graph,
            'supplied-anchors',
            upload(Uint32Array.from(suppliedAnchors)),
            'uint32x2'
          )
        })
      );
    }
    compiled = graph.compile();
    submitGraph(device, compiled);
    const reference = computePackedHeightControls(scene, inputs, tileShape);
    expect(Array.from(reference.anchors)).toEqual(anchors);
    expect(await readUint32(anchorBuffer)).toEqual(anchors);
    expect(await readUint32(unresolvedBuffer)).toEqual([unresolvedCount]);
    const validFit = Number(anchors.some(word => word !== MISSING_HEIGHT_CONTROL));
    expect(await readUint32(discovered.complete)).toEqual([unresolvedCount ? 0 : validFit]);
    expect(await readUint32(discovered.approximation)).toEqual([validFit]);
    if (checkHeight) {
      const heights = await readFloat32(discovered.heights);
      expect((await readUint32(discovered.validity))[checkHeight.cell]).toBe(1);
      expect(Math.abs(heights[checkHeight.cell] - checkHeight.height)).toBeLessThanOrEqual(3e-5);
    }
    if (supplied) {
      expect(await readUint32(supplied.complete)).toEqual([1]);
      expect(await readUint32(supplied.approximation)).toEqual([1]);
      expect((await readUint32(supplied.validity))[1]).toBe(1);
      expect((await readFloat32(supplied.heights))[1]).toBe(0);
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
