// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUParticleFootprint,
  type GPUParticleFootprintProps
} from '../../../src/raster-analysis/particle-footprint/gpu-particle-footprint';
import type {GPUParticleFootprintCompositionOutput} from '../../../src/raster-analysis/particle-footprint/particle-footprint-composition';
import {
  getGPUParticleFootprintCompositionParameterValues,
  getGPUParticleFootprintParameterValues,
  GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
} from '../../../src/raster-analysis/particle-footprint/particle-footprint-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  affineCompositionReference,
  getColumnChordDwell,
  NONLINEAR_COMPOSED_COLUMNS,
  NONLINEAR_DIRECT_COLUMNS,
  NONLINEAR_PEAK_ERROR,
  nonlinearCompositionScene
} from './particle-footprint-composition-reference';
import {
  computeFootprintReference,
  footprintSettings,
  IDENTITY_AFFINE
} from './particle-footprint-reference';

function createCompositionProps(graph: GPUCommandGraph, width = 8, maximumSteps = 3) {
  const cellView = (name: string) => createTransientView(graph, name, 'float32', width);
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const composition: GPUParticleFootprintCompositionOutput = {
    positions: createTransientView(graph, 'positions', 'float32x2', 1),
    jacobian: createTransientView(graph, 'jacobian', 'float32x4', 1),
    errorEstimate: createTransientView(graph, 'error-estimate', 'float32', 1),
    validity: scalar('validity'),
    status: {uncertainCount: scalar('uncertain')}
  };
  const props: GPUParticleFootprintProps = {
    id: 'composed',
    grid: {width, height: 1, affine: IDENTITY_AFFINE, pixelInterpretation: 'area'},
    temporalContext: {
      unit: 'second',
      epoch: 0n,
      encoding: 'float32-relative',
      axis: {kind: 'regular', step: 1}
    },
    release: {kind: 'cells', receptorCells: scalar('receptor')},
    velocitySlices: [
      {
        horizontal: {
          id: 'horizontal',
          format: 'float32',
          storage: {kind: 'buffer', values: cellView('horizontal')}
        },
        vertical: {
          id: 'vertical',
          format: 'float32',
          storage: {kind: 'buffer', values: cellView('vertical')}
        }
      }
    ],
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH
    ),
    maximumSteps,
    output: {
      dwellTime: cellView('dwell'),
      sensitivity: cellView('sensitivity'),
      visitDensity: cellView('visits'),
      status: {
        particleCount: scalar('particles'),
        invalidCount: scalar('invalid'),
        escapedCount: scalar('escaped'),
        stepCount: scalar('steps'),
        unresolvedCount: scalar('unresolved'),
        complete: scalar('complete'),
        approximation: scalar('approximation')
      },
      composition
    }
  };
  return {props, composition};
}

it('packs the seventh-index error budget without changing the seven direct words or the tail', () => {
  const settings = footprintSettings(nonlinearCompositionScene());
  const destination = new Float32Array(10).fill(52);
  expect(
    getGPUParticleFootprintCompositionParameterValues(
      {...settings, maximumError: 0.125},
      destination
    )
  ).toBe(destination);
  expect(destination.slice(0, 7)).toEqual(getGPUParticleFootprintParameterValues(settings));
  expect(Array.from(destination.slice(7))).toEqual([0.125, 52, 52]);
  expect(() =>
    getGPUParticleFootprintCompositionParameterValues(
      {...settings, maximumError: 0},
      new Float32Array(7)
    )
  ).toThrow(
    /^GPUParticleFootprint composition parameters destination must hold at least 8 float32 rows/
  );
  for (const maximumError of [-1, 2 ** -127, NaN, Infinity, 2 ** 21]) {
    expect(() =>
      getGPUParticleFootprintCompositionParameterValues({...settings, maximumError})
    ).toThrow(/^GPUParticleFootprint maximumError must be zero or in \[/);
  }
});

it('validates and packs the same error budget from a getter', () => {
  const settings = footprintSettings(nonlinearCompositionScene());
  let readCount = 0;
  const destination = new Float32Array(GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH);
  expect(() =>
    getGPUParticleFootprintCompositionParameterValues(
      {
        ...settings,
        get maximumError() {
          return readCount++ === 0 ? -1 : 0;
        }
      },
      destination
    )
  ).toThrow(/^GPUParticleFootprint maximumError must be zero or in \[/);
  expect(readCount).toBe(1);
  expect(destination[GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH]).toBe(0);

  readCount = 0;
  getGPUParticleFootprintCompositionParameterValues(
    {
      ...settings,
      get maximumError() {
        return readCount++ === 0 ? 0.125 : -1;
      }
    },
    destination
  );
  expect(readCount).toBe(1);
  expect(destination[GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH]).toBe(0.125);
});

it('checks the composition layout, budget and writable port ownership at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {props, composition} = createCompositionProps(graph);
    const shortParameters = createTransientView(graph, 'short-parameters', 'float32', 7);
    const construct = (override: Partial<GPUParticleFootprintCompositionOutput>) =>
      new GPUParticleFootprint({
        ...props,
        output: {...props.output, composition: {...composition, ...override}}
      });
    expect(() => new GPUParticleFootprint({...props, parameters: shortParameters})).toThrow(
      /^composed parameters must hold at least 8 float32 rows with output.composition/
    );
    expect(
      () =>
        new GPUParticleFootprint(
          createCompositionProps(new GPUCommandGraph(device), 2048, 8192).props
        )
    ).toThrow(
      /^composed grid cell count \* maximumSteps \+ 4 \* release particle count with output.composition must be at most 16777216/
    );
    expect(
      () =>
        new GPUParticleFootprint({
          ...props,
          output: {
            ...props.output,
            composition: null as unknown as GPUParticleFootprintCompositionOutput
          }
        })
    ).toThrow(/^composed output\.composition must contain caller-owned per-release destinations/);
    for (const [name, format] of [
      ['positions', 'float32x2'],
      ['jacobian', 'float32x4'],
      ['errorEstimate', 'float32'],
      ['validity', 'uint32']
    ] as const) {
      const long = createTransientView(graph, `long-${name}`, format, 2);
      const wrong = createTransientView(graph, `wrong-${name}`, 'sint32', 1);
      expect(() => construct({[name]: long})).toThrow(
        `composed output.composition.${name} must have 1 rows`
      );
      expect(() => construct({[name]: wrong})).toThrow(
        `composed output.composition.${name} must be packed, uint32-aligned ${format}`
      );
    }
    expect(() => construct({status: undefined})).toThrow(
      /^composed output\.composition\.status must contain/
    );
    const unexpected = {...composition.status, complete: props.output.status.complete};
    expect(() => construct({status: unexpected})).toThrow(
      /^composed output\.composition\.status\.complete/
    );
    const statusWithLateDestination = {
      get uncertainCount() {
        Object.defineProperty(this, 'complete', {value: props.output.status.complete});
        return composition.status.uncertainCount;
      }
    };
    expect(() => construct({status: statusWithLateDestination})).toThrow(
      /^composed output\.composition\.status\.complete/
    );
    expect(() =>
      construct({
        status: {
          uncertainCount: createTransientView(graph, 'long-count', 'uint32', 2)
        }
      })
    ).toThrow(/^composed output\.composition\.status\.uncertainCount must have 1 rows/);
    expect(() =>
      construct({
        status: {
          uncertainCount:
            composition.errorEstimate as unknown as typeof composition.status.uncertainCount
        }
      })
    ).toThrow(/^composed output\.composition\.status\.uncertainCount must be packed/);
    expect(() => construct({validity: props.output.status.complete})).toThrow(
      /^composed .*output\.status\.complete.*output\.composition\.validity/
    );
    const release = props.release;
    if (release.kind === 'cells') {
      expect(() => construct({validity: release.receptorCells})).toThrow(
        /^composed outputs must not share buffers with inputs: output\.composition\.validity/
      );
    }
  } finally {
    device.destroy();
  }
});

it('captures composition ports and declares bounded, disjoint scratch rows only on opt-in', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const {props, composition} = createCompositionProps(graph);
    const maximumSteps = props.maximumSteps;
    const positions = composition.positions;
    const uncertainCount = composition.status.uncertainCount;
    const contributor = new GPUParticleFootprint(props);
    composition.positions = createTransientView(graph, 'replacement-positions', 'float32x2', 1);
    composition.status.uncertainCount = createTransientView(
      graph,
      'replacement-count',
      'uint32',
      1
    );
    props.maximumSteps = 0;
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
    const map = getWGSLKernelNodeRecord(graph, 'composed-build-short-maps')!;
    const integrate = getWGSLKernelNodeRecord(graph, 'composed-integrate')!;
    const publish = getWGSLKernelNodeRecord(graph, 'composed-publish-composition')!;
    expect(map.invocationCount).toBe(24);
    expect(map.constants['SHORT_MAP_WORD_OFFSET']).toBe(8);
    expect(map.bindings.find(binding => binding.name === 'compositionState')?.view.length).toBe(28);
    expect(map.source).not.toContain('atomicAdd(&accumulators');
    expect(integrate.constants['SHORT_MAP_WORD_OFFSET']).toBe(8);
    expect(integrate.source).toContain('shortMap.jacobian * result.jacobian');
    expect(integrate.source).toContain('stepTime, spacing, false');
    expect(publish.bindings).toContainEqual(
      expect.objectContaining({name: 'positions', view: positions})
    );
    expect(publish.bindings).toContainEqual(
      expect.objectContaining({name: 'uncertainCount', view: uncertainCount})
    );

    const direct = new GPUParticleFootprint({
      ...props,
      id: 'direct',
      maximumSteps,
      parameters: createTransientView(
        graph,
        'direct-parameters',
        'float32',
        GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
      ),
      output: {...props.output, composition: undefined}
    });
    expect(direct.getCommandNodes(graph)).toHaveLength(direct.estimatedCommandNodeCount);
    const directIntegration = getWGSLKernelNodeRecord(graph, 'direct-integrate')!;
    expect(directIntegration.constants['MAXIMUM_STEPS']).toBe(3);
    expect(directIntegration.bindings.some(binding => binding.name === 'compositionState')).toBe(
      false
    );
    expect(getWGSLKernelNodeRecord(graph, 'direct-build-short-maps')).toBeUndefined();
  } finally {
    device.destroy();
  }
});

it('counts both directions of face crossing and stationary chords in the dwell oracle', () => {
  expect(getColumnChordDwell([0.5, 1.5], 2)).toEqual([0.5, 0.5]);
  expect(getColumnChordDwell([1.5, 0.5], 2)).toEqual([0.5, 0.5]);
  expect(getColumnChordDwell([1, 1], 2)).toEqual([0, 1]);
});

it('distinguishes shear order, the discrete rotation, and the nonlinear two-route residence', () => {
  expect(affineCompositionReference('translation')).toEqual({
    position: [4.25, 5.5],
    jacobian: [1, 0, 0, 1]
  });
  expect(affineCompositionReference('shear')).toEqual({
    position: [5.75, 5.5],
    jacobian: [1, 0, -0.75, 1]
  });
  expect(affineCompositionReference('ordered-shears')).toEqual({
    position: [6.25, 5.0625],
    jacobian: [1, -0.25, -0.25, 1.0625]
  });
  const rotation = affineCompositionReference('rotation');
  expect(rotation.jacobian[1]).toBeLessThan(0);
  expect(Math.hypot(rotation.jacobian[0], rotation.jacobian[1])).toBeCloseTo(1.0000915541313305, 9);
  const direct = getColumnChordDwell(NONLINEAR_DIRECT_COLUMNS, 8);
  const composed = getColumnChordDwell(NONLINEAR_COMPOSED_COLUMNS, 8);
  expect(direct).toEqual(
    Array.from(computeFootprintReference(nonlinearCompositionScene()).dwellTime)
  );
  expect(direct[1]).toBe(0.125);
  expect(composed[1]).toBe(0.25);
  expect(
    Math.max(
      ...NONLINEAR_COMPOSED_COLUMNS.map((column, index) =>
        Math.abs(column - NONLINEAR_DIRECT_COLUMNS[index])
      )
    )
  ).toBe(NONLINEAR_PEAK_ERROR);
});
