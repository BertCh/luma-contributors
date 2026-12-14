// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSplatMeasurement,
  type GPUSplatMeasurementPage,
  type GPUSplatMeasurementPagedProps
} from '../../../src/splat-analysis/measurement/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  makePagedReferenceRows,
  pagedGaussianDensity,
  PAGED_GRID,
  PAGED_ISOVALUE,
  referencePagedArea,
  referencePagedComparison,
  referencePagedPointDistance,
  referencePagedSignedField,
  referencePagedStrip
} from './paged-splat-measurement-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const word = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
  const scalar = (name: string, length = 1) => createTransientView(graph, name, 'float32', length);
  const page = (name: string, length: number): GPUSplatMeasurementPage => ({
    scene: {
      positions: createTransientView(graph, `${name}-positions`, 'float32x3', length),
      scales: createTransientView(graph, `${name}-scales`, 'float32x3', length),
      rotations: createTransientView(graph, `${name}-rotations`, 'float32x4', length),
      opacities: scalar(`${name}-opacities`, length),
      semanticIds: word(`${name}-semantic-ids`, length)
    },
    ownershipMask: word(`${name}-ownership`, length)
  });
  const props = {
    grid: PAGED_GRID,
    output: {
      surfaceArea: scalar('area'),
      status: {
        invalidCount: word('invalid'),
        candidateOverflow: word('overflow'),
        unresolvedCount: word('unresolved'),
        approximation: word('approximation'),
        complete: word('complete')
      }
    }
  };
  return {device, graph, page, word, scalar, props};
}

it('requires halo density at both grid exits and counts each unit-width strip once', () => {
  const outer = [0.5, 0.5, 0.5] as const;
  const rows = makePagedReferenceRows(0.45);
  const local = 0.45 * Math.exp(-0.625);
  const halo = 0.45 * Math.exp(-((32 / 17) ** 2 + 0.25) / 2);
  expect(pagedGaussianDensity(outer, rows[0])).toBeCloseTo(local, 7);
  expect(pagedGaussianDensity(outer, rows[1])).toBeCloseTo(halo, 7);
  expect(local).toBeLessThan(PAGED_ISOVALUE);
  expect(local + halo).toBeGreaterThan(PAGED_ISOVALUE);
  const farOuter = [3.5, 0.5, 0.5] as const;
  expect(pagedGaussianDensity(farOuter, rows[1])).toBeLessThan(PAGED_ISOVALUE);
  expect(
    pagedGaussianDensity(farOuter, rows[0]) + pagedGaussianDensity(farOuter, rows[1])
  ).toBeGreaterThan(PAGED_ISOVALUE);

  const strip = referencePagedStrip(rows);
  const outerElevation =
    0.5 + (local + halo - PAGED_ISOVALUE) / ((local + halo) * (1 - Math.exp(-2)));
  expect(strip[0][1]).toBeCloseTo(outerElevation, 6);
  const farDensity = 0.45 * (Math.exp(-((16 / 17) ** 2 + 0.25) / 2) + Math.exp(-2.125));
  expect(strip[3][1]).toBeCloseTo(
    0.5 + (farDensity - PAGED_ISOVALUE) / (farDensity * (1 - Math.exp(-2))),
    6
  );
  const length =
    Math.hypot(1, strip[1][1] - strip[0][1]) +
    Math.hypot(1, strip[2][1] - strip[1][1]) +
    Math.hypot(1, strip[3][1] - strip[2][1]);
  expect(referencePagedArea(strip)).toBeCloseTo(length, 14);
  const peak = strip[1][1] >= strip[2][1] ? strip[1] : strip[2];
  expect(referencePagedPointDistance([peak[0], 1, 2], strip)).toBeCloseTo(2 - peak[1], 14);
  expect(
    referencePagedComparison(strip, referencePagedStrip(makePagedReferenceRows(0.42)))
  ).toBeGreaterThan(0.02);
  const field = referencePagedSignedField(strip);
  expect(field).toHaveLength(16);
  expect(field.slice(0, 8).every(value => value < 0)).toBe(true);
  expect(field.slice(8).every(value => value > 0)).toBe(true);
  expect(field.slice(0, 4)).toEqual(field.slice(4, 8));
});

it('rejects invalid page topology, malformed ownership masks and output aliasing at construction', () => {
  const {device, page, word, scalar, props} = makeFixture();
  try {
    const single = page('single', 1);
    const construct = (scene: GPUSplatMeasurementPagedProps['scene']) =>
      new GPUSplatMeasurement({...props, scene});
    const malformedPages = (pages: unknown) => ({pages}) as GPUSplatMeasurementPagedProps['scene'];
    expect(() => construct(malformedPages(null))).toThrow(
      /^gpu-splat-measurement scene\.pages must be an array/
    );
    expect(() => construct({pages: []})).toThrow(
      /^gpu-splat-measurement scene\.pages count must be an integer in \[1, 256\]/
    );
    expect(() => construct({pages: Array<GPUSplatMeasurementPage>(257).fill(single)})).toThrow(
      /^gpu-splat-measurement scene\.pages count must be an integer in \[1, 256\]/
    );
    expect(() => construct(malformedPages([null]))).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\] must be a page/
    );
    expect(() => construct(malformedPages([{...single, scene: undefined}]))).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\]\.scene must be given as an object$/
    );
    expect(() => construct(malformedPages([{...single, scene: 7}]))).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\]\.scene must be given as an object$/
    );
    expect(() => construct(malformedPages([{...single, ownershipMask: undefined}]))).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\]\.ownershipMask must be given/
    );
    const wrongMask = scalar('float-mask') as unknown as GraphDataView<'uint32'>;
    expect(() => construct({pages: [{...single, ownershipMask: wrongMask}]})).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\]\.ownershipMask must be packed, uint32-aligned uint32 GPU data/
    );
    expect(() => construct({pages: [{...single, ownershipMask: word('long-mask', 2)}]})).toThrow(
      /^gpu-splat-measurement scene\.pages\[0\]\.ownershipMask must have 1 rows/
    );
    const large = page('large', 4_194_305);
    expect(() => construct({pages: [large, large]})).toThrow(
      /^gpu-splat-measurement scene\.pages total row count must be at most 8388608/
    );
    expect(() =>
      construct({
        pages: [{...single, ownershipMask: props.output.status.complete}]
      })
    ).toThrow(/^gpu-splat-measurement .*complete.*ownershipMask/);
    expect(() =>
      construct({
        pages: [{...single, scene: {...single.scene, semanticIds: props.output.status.complete}}]
      })
    ).toThrow(/^gpu-splat-measurement .*complete.*semanticIds/);
    expect(
      () =>
        new GPUSplatMeasurement({
          ...props,
          scene: single.scene,
          comparisonScene: {pages: []}
        })
    ).toThrow(
      /^gpu-splat-measurement comparisonScene\.pages count must be an integer in \[1, 256\]/
    );
  } finally {
    device.destroy();
  }
});

it('uses the validated indexed page extent before invoking nested getters', () => {
  const {device, graph, page, props} = makeFixture();
  try {
    const populated = page('indexed', 1);
    const indexed = [populated];
    Object.defineProperty(indexed, Symbol.iterator, {
      value: () => [][Symbol.iterator]()
    });
    const fromIndex = new GPUSplatMeasurement({...props, id: 'indexed', scene: {pages: indexed}});
    expect(fromIndex.getCommandNodes(graph).some(node => node.id.endsWith('-voxel-scatter'))).toBe(
      true
    );

    const empty = page('empty', 0);
    const grown = Array<GPUSplatMeasurementPage>(256).fill(empty);
    grown[0] = {
      ...populated,
      get scene() {
        grown.push(populated);
        grown[1] = populated;
        return populated.scene;
      }
    };
    const bounded = new GPUSplatMeasurement({...props, id: 'bounded', scene: {pages: grown}});
    expect(grown).toHaveLength(257);
    expect(bounded.minimumIsovalue).toBe(2 ** -93);
    expect(bounded.getCommandNodes(graph).some(node => node.id.includes('-pages-'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('uses the declared row capacity for the isovalue floor even when a row can be masked', () => {
  const {device, page, props} = makeFixture();
  try {
    const first = page('first', 1);
    const padding = page('padding', 1);
    const padded = page('padded', 2);
    const paged = {pages: [first, padding]};
    const isovalue = 2 ** -92;
    expect(new GPUSplatMeasurement({...props, scene: first.scene, isovalue}).minimumIsovalue).toBe(
      2 ** -93
    );
    expect(new GPUSplatMeasurement({...props, scene: paged}).minimumIsovalue).toBe(2 ** -91);
    for (const scene of [paged, {...padded.scene, mask: padded.ownershipMask}]) {
      expect(() => new GPUSplatMeasurement({...props, scene, isovalue})).toThrow(
        /^gpu-splat-measurement isovalue must be a finite number in/
      );
    }
  } finally {
    device.destroy();
  }
});

it.each([
  {
    firstPageLength: 2,
    tripleOffset: 6,
    rotationOffset: 8,
    scalarOffset: 2,
    writeBytes: [80, 16, 120, 24]
  },
  // The last page starts at bytes 288, 384 and 96 for triples, quaternions and scalars.
  // The vector bindings start at byte 256 while the scalar bindings still start at zero.
  {
    firstPageLength: 24,
    tripleOffset: 8,
    rotationOffset: 32,
    scalarOffset: 24,
    writeBytes: [960, 192, 120, 24]
  }
])('snapshots and stages page slices before localization with $firstPageLength first-page rows', ({
  firstPageLength,
  tripleOffset,
  rotationOffset,
  scalarOffset,
  writeBytes
}) => {
  const {device, graph, page, word, props} = makeFixture();
  try {
    const first = page('first', firstPageLength);
    first.scene.mask = word('first-mask', firstPageLength);
    const firstOwnership = first.ownershipMask;
    const pages = [first, page('empty', 0), page('last', 3)];
    const contributor = new GPUSplatMeasurement({...props, scene: {pages}});
    first.ownershipMask = word('replacement', 1);
    first.scene.positions = page('replacement', 1).scene.positions;
    pages.splice(1);

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const {configurations} = getParsedKernelSources(nodes);
    const staging = configurations.filter(kernel => kernel.id.includes('-primary-pages-'));
    expect(staging.map(({id}) => id.split('-').slice(-2).join('-'))).toEqual([
      '0-geometry',
      '0-eligibility',
      '2-geometry',
      '2-eligibility'
    ]);
    for (const {source, constants} of staging) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
    expect(staging[0].source).toContain('sourceRotations: array<u32>');
    expect(staging[1].source).toContain('owned && included');
    expect(staging[2].source).toContain(`const packedPositionsOffset: u32 = ${tripleOffset}u;`);
    expect(staging[2].source).toContain(`const packedScalesOffset: u32 = ${tripleOffset}u;`);
    expect(staging[2].source).toContain(`const packedRotationsOffset: u32 = ${rotationOffset}u;`);
    expect(staging[3].source).toContain(`const packedMaskOffset: u32 = ${scalarOffset}u;`);
    expect(staging[3].source).toContain(`const packedOpacitiesOffset: u32 = ${scalarOffset}u;`);
    const stagingNodes = nodes.filter(node => node.id.includes('-primary-pages-'));
    expect(stagingNodes.map(node => node.workload?.writeByteLength)).toEqual(writeBytes);
    const eligibility = nodes.find(node => node.id.endsWith('-0-eligibility'));
    expect(
      eligibility?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === firstOwnership
      )
    ).toBe(true);
    expect(nodes.filter(node => node.id.endsWith('-voxel-scatter'))).toHaveLength(1);
    const firstConsumer = nodes.findIndex(node => node.id.endsWith('-primary-localize'));
    const lastStaging = nodes.lastIndexOf(stagingNodes[stagingNodes.length - 1]);
    expect(lastStaging).toBeGreaterThanOrEqual(0);
    expect(firstConsumer).toBeGreaterThan(lastStaging);
  } finally {
    device.destroy();
  }
});

it('borrows the geometry of a single populated page and skips staging for zero rows', () => {
  const {device, graph, page, props} = makeFixture();
  try {
    const empty = page('empty', 0);
    const populated = page('populated', 2);
    const single = new GPUSplatMeasurement({
      ...props,
      id: 'single',
      scene: {pages: [empty, populated, empty]}
    });
    const singleNodes = single.getCommandNodes(graph);
    expect(singleNodes.length).toBeLessThanOrEqual(single.estimatedCommandNodeCount);
    expect(singleNodes.filter(node => node.id.includes('-pages-'))).toEqual([]);
    expect(
      singleNodes
        .find(node => node.id.endsWith('-localize'))
        ?.resources?.some(
          resource => 'buffer' in resource && resource.buffer === populated.ownershipMask
        )
    ).toBe(true);
    expect(
      singleNodes
        .find(node => node.id.endsWith('-voxel-scatter'))
        ?.resources?.some(
          resource => 'buffer' in resource && resource.buffer === populated.scene.positions
        )
    ).toBe(true);

    const both = new GPUSplatMeasurement({
      ...props,
      id: 'both',
      scene: {pages: [{...populated, scene: {...populated.scene, mask: populated.ownershipMask}}]}
    });
    const bothNodes = both.getCommandNodes(graph);
    expect(both.estimatedCommandNodeCount).toBe(single.estimatedCommandNodeCount + 1);
    expect(bothNodes.length).toBeLessThanOrEqual(both.estimatedCommandNodeCount);
    expect(bothNodes.filter(node => node.id.includes('-pages-')).map(node => node.id)).toEqual([
      'both-primary-pages-intersect'
    ]);

    const vacant = new GPUSplatMeasurement({
      ...props,
      id: 'vacant',
      scene: {pages: [empty, empty]}
    });
    const vacantNodes = vacant.getCommandNodes(graph);
    expect(
      vacantNodes.some(node => node.id.includes('-pages-') || node.id.endsWith('-voxel-scatter'))
    ).toBe(false);
  } finally {
    device.destroy();
  }
});

it('preflights the combined column when each page fits the storage binding limit', () => {
  const {device, graph, page, props} = makeFixture();
  try {
    Object.assign(device.limits, {maxStorageBufferBindingSize: 1024});
    const contributor = new GPUSplatMeasurement({
      ...props,
      scene: {pages: [page('left', 40), page('right', 40)]}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^gpu-splat-measurement scene\.pages staging needs 1280 bytes in one binding \(limit 1024\)/
    );
  } finally {
    device.destroy();
  }
});
