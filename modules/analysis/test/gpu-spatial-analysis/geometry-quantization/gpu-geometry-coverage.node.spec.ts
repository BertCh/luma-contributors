// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUGeometryQuantization,
  type GPUGeometryQuantizationProps
} from '../../../src/gpu-spatial-analysis/geometry-quantization/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ADJACENT_PARCELS,
  DISJOINT_SNAP_CONTACT,
  ESCAPING_HOLE,
  SHORTCUT_OVER_HOLE,
  WINDING_FLIP,
  NARROW_NECK,
  inspectRingEdges,
  inspectSharedSourceChains,
  locateInRing,
  signedRingArea,
  snapCoverageRingToUnitGrid
} from './geometry-coverage-oracle';
import {createCodecOutput, type CreateCodecView} from './geometry-quantization-test-utils';

it('distinguishes legitimate shared edges, a contained hole and a severed neck', () => {
  const [left, right] = ADJACENT_PARCELS;
  expect(inspectRingEdges([left[0].vertices, left[1].vertices, right[0].vertices])).toEqual({
    invalidContacts: 0,
    sharedEdges: 2
  });
  expect(signedRingArea(left[0].vertices)).toBe(18);
  expect(signedRingArea(left[1].vertices)).toBe(-4);
  expect(locateInRing([1, 1], left[0].vertices)).toBe('inside');
  expect(locateInRing([2, 2], left[1].vertices)).toBe('inside');

  const neck = NARROW_NECK[0][0].vertices;
  expect(locateInRing([5, 2.125], neck)).toBe('inside');
  expect(locateInRing([5, 1.875], neck)).toBe('outside');
  expect(inspectRingEdges([neck]).invalidContacts).toBe(0);
  const step = 15.9375 / 15;
  const pinched = neck.map(
    ([x, y]) => [Math.round(x / step) * step, Math.round(y / step) * step] as const
  );
  expect(pinched[2][1]).toBe(2.125);
  expect(pinched[8][1]).toBe(2.125);
  expect(pinched[2][0]).not.toBe(pinched[3][0]);
  expect(locateInRing([5, 2.25], pinched)).toBe('outside');
  expect(inspectRingEdges([pinched]).invalidContacts).toBeGreaterThan(0);
  const bowTie = [
    [0, 0],
    [4, 4],
    [0, 4],
    [4, 0],
    [0, 0]
  ] as const;
  expect(inspectRingEdges([bowTie]).invalidContacts).toBe(1);
});

it('validates the coverage option and its bounded packed tile shape by contributor ID', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const view: CreateCodecView = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const props = {
      id: 'parcel-codec',
      simplification: 'coverage',
      positions: view('positions', 'float32x2', 12),
      featureOffsets: view('features', 'uint32', 3),
      partOffsets: view('parts', 'uint32', 4),
      partKinds: view('kinds', 'uint32', 3),
      parameters: view('parameters', 'float32', 5),
      output: createCodecOutput(view, 12, 3, 2, [8])
    } satisfies GPUGeometryQuantizationProps;
    expect(
      () =>
        new GPUGeometryQuantization({
          ...props,
          simplification: 'unknown' as GPUGeometryQuantizationProps['simplification']
        })
    ).toThrow(/^parcel-codec simplification must be coverage when supplied/);
    expect(
      () =>
        new GPUGeometryQuantization({
          ...props,
          positions: view('short-positions', 'float32x2', 11)
        })
    ).toThrow(/^parcel-codec positions rows for coverage simplification.*\[12, 96\]/);
    expect(
      () =>
        new GPUGeometryQuantization({
          ...props,
          positions: view('long-positions', 'float32x2', 97)
        })
    ).toThrow(/^parcel-codec positions rows for coverage simplification.*\[12, 96\]/);
  } finally {
    device.destroy();
  }
});

it('snapshots coverage mode and declares budgeted kernels at the maximum tile and level shapes', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const view: CreateCodecView = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const props: GPUGeometryQuantizationProps = {
      id: 'parcel-codec',
      simplification: 'coverage',
      positions: view('positions', 'float32x2', 96),
      featureOffsets: view('features', 'uint32', 25),
      partOffsets: view('parts', 'uint32', 25),
      partKinds: view('kinds', 'uint32', 24),
      parameters: view('parameters', 'float32', 8),
      output: createCodecOutput(view, 96, 24, 24, [8, 8, 8, 8])
    };
    const codec = new GPUGeometryQuantization(props);
    delete props.simplification;
    const nodes = codec.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(codec.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get('parcel-codec-level-3-coverage-check-segments')).toContain(
      'sameSourceChain('
    );
    expect(kernels.get('parcel-codec-level-3-coverage-check-containment')).toContain(
      'relations.x != relations.y'
    );
    expect(kernels.get('parcel-codec-level-3-coverage-check-orientation')).toContain(
      'directions.x != directions.y'
    );
    expect(kernels.get('parcel-codec-level-3-coverage-check-junctions')).toContain(
      'if (!junctionPairIsSafe(first, firstEnd, second, secondEnd, route))'
    );
    expect(
      kernels.configurations.some(kernel =>
        kernel.source.includes('if (step != 0u) {\n      vertex = vertexNext[')
      )
    ).toBe(true);
    expect(
      kernels.configurations.some(kernel =>
        /if \(pointId != 4294967295u\) \{\s+keep = keepPoint/.test(kernel.source)
      )
    ).toBe(true);
    expect(kernels.get('parcel-codec-level-3-coverage-check-error')).toContain(
      'measureDirectedError('
    );
    expect(kernels.get('parcel-codec-level-3-encode-plan')).not.toContain('firstAnchor');
    expect(kernels.configurations.some(kernel => kernel.id.includes('-coverage-arcs-'))).toBe(true);
  } finally {
    device.destroy();
  }
});

it('separates winding, containment and source-edge identity from intersection counts', () => {
  const triangle = WINDING_FLIP[0][0].vertices;
  const snappedTriangle = snapCoverageRingToUnitGrid(triangle);
  expect(inspectRingEdges([triangle]).invalidContacts).toBe(0);
  expect(inspectRingEdges([snappedTriangle]).invalidContacts).toBe(0);
  expect(signedRingArea(triangle)).toBe(-0.34375);
  expect(signedRingArea(snappedTriangle)).toBe(0.5);

  const [shell, hole] = ESCAPING_HOLE[0].map(part => part.vertices);
  const snappedShell = snapCoverageRingToUnitGrid(shell);
  const snappedHole = snapCoverageRingToUnitGrid(hole);
  expect(inspectRingEdges([snappedShell, snappedHole]).invalidContacts).toBe(0);
  expect(locateInRing(hole[0], shell)).toBe('inside');
  expect(locateInRing(snappedHole[0], snappedShell)).toBe('outside');

  const swept = SHORTCUT_OVER_HOLE;
  expect(inspectRingEdges([swept.shortcut, swept.hole]).invalidContacts).toBe(0);
  expect(locateInRing(swept.hole[0], swept.shell)).toBe('inside');
  expect(locateInRing(swept.hole[0], swept.shortcut)).toBe('outside');

  const sources = DISJOINT_SNAP_CONTACT.map(feature => feature[0].vertices);
  const snapped = sources.map(snapCoverageRingToUnitGrid);
  expect(inspectRingEdges(snapped)).toEqual({invalidContacts: 0, sharedEdges: 1});
  expect(inspectSharedSourceChains(snapped, sources)).toEqual({shared: 0, introduced: 1});
});

it('preflights the small tile segment table before declaring any graph resources', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const view: CreateCodecView = (name, format, length) =>
      createTransientView(graph, name, format, length);
    const codec = new GPUGeometryQuantization({
      id: 'triangle-codec',
      simplification: 'coverage',
      positions: view('positions', 'float32x2', 4),
      featureOffsets: view('features', 'uint32', 2),
      partOffsets: view('parts', 'uint32', 2),
      partKinds: view('kinds', 'uint32', 1),
      parameters: view('parameters', 'float32', 5),
      output: createCodecOutput(view, 4, 1, 1, [2])
    });
    Object.assign(device.limits, {maxStorageBufferBindingSize: 64});
    const declareBuffer = vi.spyOn(graph, 'createTransientBuffer');
    try {
      expect(() => codec.getCommandNodes(graph)).toThrow(
        /^triangle-codec positions-derived coverage segment table.*96.*64/
      );
      expect(declareBuffer).not.toHaveBeenCalled();
    } finally {
      declareBuffer.mockRestore();
    }
  } finally {
    device.destroy();
  }
});
