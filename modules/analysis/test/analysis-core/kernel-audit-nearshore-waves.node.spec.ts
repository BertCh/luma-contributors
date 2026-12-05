// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUNearshoreWaves,
  GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH,
  type GPUNearshoreWavesProps
} from '../../src/raster-analysis/index';
import {getGPUCommandNodeKernelSources} from '../../src/testing/gpu-contributor-test-utils';
import {createKernelAuditContext} from './kernel-audit/kernel-audit-context';
import {
  createNearshoreAuditProps,
  NEARSHORE_WAVES_AUDIT_CASES
} from './kernel-audit/cases-nearshore-waves';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('nearshore-waves', NEARSHORE_WAVES_AUDIT_CASES);

it('compiles the step order and indirect conditions with scalar-packed incident components', () => {
  const context = createKernelAuditContext('nearshore-graph-order');
  const contributor = new GPUNearshoreWaves(createNearshoreAuditProps(context, false));
  try {
    const nodes = contributor.getCommandNodes(context.graph);
    for (const node of nodes) {
      // The scheduler sees real resources and dependencies. The backend compute pipeline is
      // exercised separately by the shader audit and by the WebGPU tests.
      if (node.type !== 'compute') throw new Error('Expected a compute node');
      context.graph.add({...node, compile: () => ({encode: () => undefined})});
    }
    const compiled = context.graph.compile();
    try {
      const scheduled = compiled.preflight.nodes;
      const scheduledIds = scheduled.map(node => node.id);
      expect(new Set(scheduledIds)).toEqual(new Set(nodes.map(node => node.id)));
      const position = (stage: string) => scheduledIds.indexOf(`${contributor.id}-${stage}`);
      for (const [first, second] of [
        ['begin', 'reset'],
        ['reset', 'prepare'],
        ['prepare', 'arm'],
        ['components', 'arm'],
        ['arm', 'stage-1-faces'],
        ['stage-1-faces', 'stage-1-drain'],
        ['stage-1-drain', 'stage-1-rates'],
        ['stage-1-rates', 'stage-1-source'],
        ['stage-1-source', 'stage-1-lines-0'],
        ['stage-1-lines-0', 'stage-1-line-reduction-0-0'],
        ['stage-1-blend', 'stage-2-faces'],
        ['stage-2-blend', 'stage-3-faces'],
        ['stage-3-blend', 'trial-faces'],
        ['trial-rates', 'accept'],
        ['accept', 'complete'],
        ['complete', 'commit'],
        ['commit', 'publish'],
        ['publish', 'statistics-accumulate'],
        ['statistics-accumulate', 'statistics-publish'],
        ['publish', 'gauges'],
        ['complete', 'status']
      ]) {
        expect(position(first), `${first} must run before ${second}`).toBeLessThan(
          position(second)
        );
      }
      expect(scheduled.filter(node => node.condition?.source === 'gpu')).toHaveLength(
        contributor.estimatedCommandNodeCount - 7
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    contributor.destroy();
    context.device.destroy();
  }
});

it('names invalid construction fields before capturing and converting props', () => {
  const context = createKernelAuditContext('nearshore-prop-errors');
  const props = createNearshoreAuditProps(context, false);
  try {
    const invalid = [
      [{output: undefined}, 'output must be a record'],
      [
        {elevation: {...props.elevation, storage: undefined}},
        'elevation.storage must provide a buffer band'
      ],
      [{solidSides: 'west'}, 'solidSides must be an array'],
      [{maximumDepth: '2'}, 'maximumDepth must be a finite number']
    ] as const;
    for (const [replacement, message] of invalid) {
      expect(
        // Invalid on purpose: each replacement breaks the declared prop type.
        () => new GPUNearshoreWaves({...props, ...replacement} as unknown as GPUNearshoreWavesProps)
      ).toThrow(`nearshore-waves ${message}`);
    }
  } finally {
    context.device.destroy();
  }
});

it('requires the extended view only for graphs reading per-frame Manning roughness', () => {
  const context = createKernelAuditContext('nearshore-manning-parameter');
  const props = createNearshoreAuditProps(context, false);
  try {
    expect(() => new GPUNearshoreWaves({...props, useManningParameter: true})).toThrow(
      'parameters must have at least 12 rows'
    );
    const parameters = context.view('float32', GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH);
    const ordinary = context.construct(GPUNearshoreWaves, {...props, parameters});
    const extended = context.construct(GPUNearshoreWaves, {
      ...props,
      id: 'nearshore-manning-extended',
      parameters,
      useManningParameter: true
    });
    const blend = (contributor: GPUNearshoreWaves) =>
      getGPUCommandNodeKernelSources(contributor.getCommandNodes(context.graph)).find(
        kernel => kernel.id === `${contributor.id}-stage-1-blend`
      )?.source ?? '';
    try {
      const ordinaryBlend = blend(ordinary);
      expect(ordinaryBlend).toContain('fn manningRoughness()');
      expect(ordinaryBlend).not.toContain('settings[settingsOffset + 11u]');
      expect(blend(extended)).toContain('settings[settingsOffset + 11u]');
    } finally {
      extended.destroy();
      ordinary.destroy();
    }
  } finally {
    context.device.destroy();
  }
});
