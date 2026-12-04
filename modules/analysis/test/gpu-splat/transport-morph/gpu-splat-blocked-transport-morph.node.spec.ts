// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatBlockedTransportMorph,
  type GPUSplatBlockedTransportMorphProps,
  type GPUSplatTransportBlock
} from '../../../src/splat-analysis/transport-morph/blocked/gpu-splat-blocked-transport-morph';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  referenceBlockedMarginals,
  sumMass,
  tiledTransportScenes
} from './splat-blocked-transport-morph-reference';
import {
  makeTransportDiagnostics,
  makeTransportPairOutput,
  type TransportTestFormat
} from './splat-blocked-transport-morph-test-utils';
import {splat} from './splat-transport-morph-reference';

const ID = 'blocked-transport-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewIndex = 0;
  const view = <Format extends TransportTestFormat>(format: Format, length: number) =>
    createTransientView(graph, `blocked-test-view-${viewIndex++}`, format, length);
  const scene = (length: number) => ({
    positions: view('float32x3', length),
    scales: view('float32x3', length),
    rotations: view('float32x4', length),
    opacities: view('float32', length),
    colors: view('unorm8x4', length),
    mask: view('uint32', length)
  });
  function props(
    blocks: readonly GPUSplatTransportBlock[] = tiledTransportScenes().blocks
  ): GPUSplatBlockedTransportMorphProps {
    const sourceCount = sumMass(blocks.map(block => block.sourceCount));
    const destinationCount = sumMass(blocks.map(block => block.destinationCount));
    const pairCount = sumMass(blocks.map(block => block.sourceCount * block.destinationCount));
    return {
      id: ID,
      search: 'exhaustive',
      blocks,
      source: scene(sourceCount),
      destination: scene(destinationCount),
      parameters: view('float32', 3),
      maximumIterations: 2,
      output: {
        ...makeTransportPairOutput(view, pairCount, sourceCount),
        blockDiagnostics: makeTransportDiagnostics(view, blocks.length)
      }
    };
  }
  return {device, graph, view, scene, props};
}

it('validates consecutive compatible partitions and the combination of block and sweep budgets', () => {
  const fixture = makeFixture();
  try {
    const base = fixture.props();
    expect(() => new GPUSplatBlockedTransportMorph({...base, search: undefined!})).toThrow(
      /^blocked-transport-test search must be 'exhaustive'/
    );
    expect(
      () => new GPUSplatBlockedTransportMorph({...base, search: 'grid' as 'exhaustive'})
    ).toThrow(/^blocked-transport-test search must be 'exhaustive'/);
    expect(() => new GPUSplatBlockedTransportMorph({...base, blocks: undefined!})).toThrow(
      /^blocked-transport-test blocks must be an array/
    );
    expect(() => new GPUSplatBlockedTransportMorph({...base, blocks: []})).toThrow(
      /^blocked-transport-test blocks\.length must be an integer in \[1, 64\]/
    );
    const smallest = {sourceCount: 1, destinationCount: 1};
    const many = Array.from({length: 64}, () => smallest);
    expect(() => new GPUSplatBlockedTransportMorph({...base, blocks: [...many, smallest]})).toThrow(
      /^blocked-transport-test blocks\.length must be an integer in \[1, 64\]/
    );
    expect(() => new GPUSplatBlockedTransportMorph({...base, blocks: [undefined!]})).toThrow(
      /^blocked-transport-test blocks\[0\] must give sourceCount and destinationCount/
    );
    expect(
      () => new GPUSplatBlockedTransportMorph({...base, blocks: [{...smallest, sourceCount: 129}]})
    ).toThrow(/^blocked-transport-test blocks\[0\]\.sourceCount must be an integer in \[0, 128\]/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({...base, blocks: [{...smallest, destinationCount: 0.5}]})
    ).toThrow(
      /^blocked-transport-test blocks\[0\]\.destinationCount must be an integer in \[0, 128\]/
    );
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          blocks: [{sourceCount: 0, destinationCount: 0}]
        })
    ).toThrow(/^blocked-transport-test blocks\[0\] must contain at least one scene row/);
    expect(() => new GPUSplatBlockedTransportMorph({...base, source: fixture.scene(11)})).toThrow(
      /^blocked-transport-test source\.positions .*must have 12 rows/
    );
    expect(
      () => new GPUSplatBlockedTransportMorph({...base, destination: fixture.scene(16)})
    ).toThrow(/^blocked-transport-test destination\.positions .*must have 15 rows/);
    expect(() => new GPUSplatBlockedTransportMorph({...base, maximumIterations: 257})).toThrow(
      /^blocked-transport-test maximumIterations must be an integer in \[0, 256\]/
    );
    expect(
      () => new GPUSplatBlockedTransportMorph({...fixture.props(many), maximumIterations: 256})
    ).toThrow(/^blocked-transport-test estimated command node count must be at most 32768/);
  } finally {
    fixture.device.destroy();
  }
});

it('copies the validated block descriptors before any count getter can edit the array', () => {
  const fixture = makeFixture();
  try {
    const sourceOnly = {sourceCount: 1, destinationCount: 0};
    const destinationOnly = {sourceCount: 0, destinationCount: 1};
    const base = fixture.props([sourceOnly, destinationOnly]);
    const blocks: GPUSplatTransportBlock[] = [
      {
        get sourceCount() {
          blocks[1] = sourceOnly;
          blocks.push(...Array.from({length: 255}, () => sourceOnly));
          return 1;
        },
        destinationCount: 0
      },
      destinationOnly
    ];
    const morph = new GPUSplatBlockedTransportMorph({...base, blocks});
    expect(blocks).toHaveLength(257);
    const nodes = morph.getCommandNodes(fixture.graph);
    expect(nodes).toHaveLength(morph.estimatedCommandNodeCount);
    expect(
      getParsedKernelSources(nodes).constantsById.get(`${ID}-count-global-populations`)
    ).toMatchObject({BLOCK_COUNT: 2});
  } finally {
    fixture.device.destroy();
  }
});

it('accepts an unused empty color view at the end of its buffer and checks its graph membership', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props([
      {sourceCount: 1, destinationCount: 0},
      {sourceCount: 0, destinationCount: 1}
    ]);
    const emptyColors = (owner: ReturnType<typeof makeFixture>) => {
      const backing = owner.view('uint32', 64).buffer;
      expect(backing.byteLength).toBe(256);
      return owner.graph.createDataView(backing, {format: 'float32x4', length: 0, byteOffset: 256});
    };
    const colors = emptyColors(fixture);
    const morph = new GPUSplatBlockedTransportMorph({...base, output: {...base.output, colors}});
    const nodes = morph.getCommandNodes(fixture.graph);
    expect(nodes).toHaveLength(morph.estimatedCommandNodeCount);
    expect(
      nodes.some(node =>
        node.resources?.some(
          resource =>
            'buffer' in resource &&
            (resource.buffer === colors || resource.buffer === colors.buffer)
        )
      )
    ).toBe(false);

    const foreign = new GPUSplatBlockedTransportMorph({
      ...base,
      output: {...base.output, colors: emptyColors(other)}
    });
    expect(() => foreign.getCommandNodes(fixture.graph)).toThrow(
      /^blocked-transport-test views must belong to the target graph/
    );
  } finally {
    fixture.device.destroy();
    other.device.destroy();
  }
});

it('validates caller-owned views, diagnostics writers, coordinate context and aliases', () => {
  const fixture = makeFixture();
  try {
    const base = fixture.props();
    const {output, source} = base;
    expect(() => new GPUSplatBlockedTransportMorph({...base, source: undefined!})).toThrow(
      /^blocked-transport-test source must be given/
    );
    expect(() => new GPUSplatBlockedTransportMorph({...base, destination: undefined!})).toThrow(
      /^blocked-transport-test destination must be given/
    );
    expect(
      () => new GPUSplatBlockedTransportMorph({...base, source: {...source, colors: undefined}})
    ).toThrow(/^blocked-transport-test source scene\.colors must be given/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^blocked-transport-test does not support longitude-latitude coordinates/);
    expect(
      () => new GPUSplatBlockedTransportMorph({...base, parameters: fixture.view('float32', 2)})
    ).toThrow(/^blocked-transport-test parameters must have 3 rows/);
    expect(() => new GPUSplatBlockedTransportMorph({...base, output: undefined!})).toThrow(
      /^blocked-transport-test output must be given/
    );
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, blockDiagnostics: undefined!}
        })
    ).toThrow(/^blocked-transport-test output\.blockDiagnostics must be given as an object/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, validity: fixture.view('uint32', 95)}
        })
    ).toThrow(/^blocked-transport-test output\.validity must have 96 rows/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {
            ...output,
            blockDiagnostics: {...output.blockDiagnostics, converged: fixture.view('uint32', 3)}
          }
        })
    ).toThrow(/^blocked-transport-test output\.blockDiagnostics\.converged must have 4 rows/);
    const wrongFormat = fixture.view(
      'float32',
      4
    ) as unknown as typeof output.blockDiagnostics.converged;
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {
            ...output,
            blockDiagnostics: {...output.blockDiagnostics, converged: wrongFormat}
          }
        })
    ).toThrow(
      /^blocked-transport-test output\.blockDiagnostics\.converged must be packed, uint32-aligned uint32/
    );
    const unsupported = {...output.blockDiagnostics, overflow: fixture.view('uint32', 4)};
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, blockDiagnostics: unsupported}
        })
    ).toThrow(/^blocked-transport-test output\.blockDiagnostics\.overflow has no writer/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, barycentricPositions: source.positions}
        })
    ).toThrow(/^blocked-transport-test outputs must not share buffers with inputs/);
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, scales: output.positions}
        })
    ).toThrow(/^blocked-transport-test .*logical byte ranges must not overlap/);
    const packed = fixture.view('float32', 256);
    const transportMass = fixture.graph.createDataView(packed.buffer, {
      format: 'float32',
      length: 96
    });
    const opacities = fixture.graph.createDataView(packed.buffer, {
      format: 'float32',
      length: 96,
      byteOffset: 512
    });
    expect(
      () =>
        new GPUSplatBlockedTransportMorph({
          ...base,
          output: {...output, transportMass, opacities}
        })
    ).toThrow(
      /^blocked-transport-test output\.opacities must not share a buffer with read-only output\.transportMass/
    );
  } finally {
    fixture.device.destroy();
  }
});

it('preflights graph membership and the packed block-state binding', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props([
      {sourceCount: 1, destinationCount: 1},
      {sourceCount: 1, destinationCount: 1}
    ]);
    expect(() =>
      new GPUSplatBlockedTransportMorph({
        ...base,
        parameters: other.view('float32', 3)
      }).getCommandNodes(fixture.graph)
    ).toThrow(/^blocked-transport-test views must belong to the target graph/);
    const originalLimits = fixture.device.limits;
    Object.defineProperty(fixture.device, 'limits', {
      value: {...originalLimits, maxStorageBufferBindingSize: 511},
      configurable: true
    });
    const morph = new GPUSplatBlockedTransportMorph(base);
    expect(() => morph.getCommandNodes(fixture.graph)).toThrow(
      /^blocked-transport-test block state table needs 512 bytes in one binding \(limit 511\)/
    );
    Object.defineProperty(fixture.device, 'limits', {value: originalLimits});
    expect(morph.getCommandNodes(fixture.graph)).toHaveLength(morph.estimatedCommandNodeCount);
  } finally {
    fixture.device.destroy();
    other.device.destroy();
  }
});

it('snapshots blocks and diagnostic destinations, tiles only pair preparation and gates each solve', () => {
  const fixture = makeFixture();
  try {
    const {blocks} = tiledTransportScenes();
    const props = fixture.props(blocks);
    const originalConverged = props.output.blockDiagnostics.converged;
    const morph = new GPUSplatBlockedTransportMorph(props);
    blocks[0].sourceCount = 1;
    blocks.splice(1);
    props.maximumIterations = 0;
    props.output.blockDiagnostics.converged = fixture.view('uint32', 2);
    const nodes = morph.getCommandNodes(fixture.graph);
    expect(morph.output.blockDiagnostics.converged).toBe(originalConverged);
    expect(nodes).toHaveLength(morph.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    const tiled = kernels.configurations.find(({id}) => id === `${ID}-block-0-prepare-pairs`);
    expect(tiled?.constants).toMatchObject({
      SOURCE_COUNT: 9,
      DESTINATION_COUNT: 10,
      TILE_COLUMNS: 2,
      INVOCATION_COUNT: 256
    });
    expect(tiled?.source).toContain('@workgroup_size(64)');
    expect(tiled?.source).toContain(
      'sourceIndex >= SOURCE_COUNT || destinationIndex >= DESTINATION_COUNT'
    );
    expect(tiled?.source).toContain('sourceIndex * DESTINATION_COUNT + destinationIndex');
    expect(kernels.has(`${ID}-block-2-prepare-pairs`)).toBe(false);
    expect(kernels.has(`${ID}-block-3-prepare-pairs`)).toBe(false);
    for (const name of [
      'count-global-populations',
      'block-2-count-one-sided',
      'block-3-count-one-sided'
    ]) {
      const source = kernels.get(`${ID}-${name}`);
      expect(source, name).toContain('workgroupBarrier()');
      expect(source, name).not.toMatch(/if\s*\(\s*index\s*>=\s*INVOCATION_COUNT/);
      const count = name === 'count-global-populations' ? 'BLOCK_COUNT' : 'ROW_COUNT';
      expect(source, name).toContain(`if (index < ${count})`);
    }
    const gated = nodes.filter(({condition}) => condition?.source === 'gpu');
    expect(gated).toHaveLength(16);
    expect(gated.filter(({id}) => id.startsWith(`${ID}-block-0-`))).toHaveLength(8);
    expect(gated.filter(({id}) => id.startsWith(`${ID}-block-1-`))).toHaveLength(8);
    for (const {id, source, constants} of kernels.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }

    const single = new GPUSplatBlockedTransportMorph({
      ...fixture.props([{sourceCount: 2, destinationCount: 3}]),
      id: `${ID}-single`
    });
    const singleNodes = single.getCommandNodes(fixture.graph);
    expect(singleNodes).toHaveLength(single.estimatedCommandNodeCount);
    const singleKernels = getParsedKernelSources(singleNodes);
    expect(singleKernels.get(`${ID}-single-block-0-prepare-pairs`)).toContain(
      'index % DESTINATION_COUNT'
    );
    expect(singleKernels.has(`${ID}-single-block-0-weight-block-mass`)).toBe(false);
  } finally {
    fixture.device.destroy();
  }
});

it('anchors scene-wide marginals and surplus against an unequal partition with a source-only block', () => {
  const row = splat([0, 0, 0]);
  const source = [row, row, row, row];
  const destination = [row, row, row];
  const reference = referenceBlockedMarginals(source, destination, [
    {sourceCount: 2, destinationCount: 1},
    {sourceCount: 1, destinationCount: 2},
    {sourceCount: 1, destinationCount: 0}
  ]);
  expect(reference.map(block => block.matchedMass)).toEqual([1 / 3, 1 / 4, 0]);
  expect(reference[0].sourceMarginal).toEqual([1 / 6, 1 / 6]);
  expect(reference[1].destinationMarginal).toEqual([1 / 8, 1 / 8]);
  expect(reference[2].sourceMarginal).toEqual([0]);
  expect(reference[0].sourceUnmatchedMass).toBeCloseTo(1 / 6, 14);
  expect(reference[1].destinationUnmatchedMass).toBeCloseTo(5 / 12, 14);
  expect(reference[2].sourceUnmatchedMass).toEqual(1 / 4);
  for (const side of ['sourceUnmatchedMass', 'destinationUnmatchedMass'] as const) {
    expect(sumMass(reference.map(block => block.matchedMass + block[side]))).toBeCloseTo(1, 14);
  }
});
