// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUFootprintRegularizationParameterValues,
  GPUFootprintRegularization,
  type GPUFootprintRegularizationProps
} from '../../../src/gpu-spatial-analysis/footprint-regularization/index';
import {addGPUPredictionReconciliationPolygonInput} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  ALREADY_ORTHOGONAL,
  CROSSING_HOLES,
  CROSSED,
  HOLE,
  NONORTHOGONAL,
  NOISY_HOLE,
  NOISY_SHELL,
  OUTSIDE_AFTER_SNAP,
  RECTANGLE,
  SETTINGS,
  TIGHT_AREA,
  UNEQUAL_SIDES,
  footprintChanged,
  maximumBearingChange,
  rotate,
  signedArea,
  squareQuadrilateralsOnCPU,
  tiltedTrapezoid,
  type Footprint
} from './footprint-reference';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextId = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextId++}`, format, length);
  const scalar = () => view('uint32', 1);
  const live = () => ({count: scalar(), ringCount: scalar(), vertexCount: scalar()});
  const props: GPUFootprintRegularizationProps = {
    id: 'square-construction',
    input: {
      positions: view('float32x2', 64),
      ringOffsets: view('uint32', 9),
      polygonOffsets: view('uint32', 5),
      polygonClassValue: view('uint32', 4),
      sourceFeatureRows: view('uint32', 4),
      sourceFeatureIds: view('uint32', 4),
      sourcePolygonArea: view('float32', 4),
      status: {
        ...live(),
        complete: scalar(),
        overflow: scalar(),
        candidateOverflow: scalar(),
        inputIncomplete: scalar(),
        invalidCount: scalar(),
        unresolvedCount: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar()
      }
    },
    parameters: view('float32', 3),
    output: {
      positions: view('float32x2', 64),
      regularized: view('uint32', 4),
      status: {
        ...live(),
        complete: scalar(),
        overflow: scalar(),
        inputIncomplete: scalar(),
        approximation: scalar()
      }
    }
  };
  return {graph, props, view, scalar};
}

it('validates the live layout, parameter format, coordinate space and writable views at construction', () => {
  const {props, view, scalar} = createFixture();
  const {input, output} = props;
  for (const [invalid, message] of [
    [{...props, input: undefined}, 'input must be a live polygon port'],
    [{...props, output: undefined}, 'output must be a caller-owned port'],
    [
      {...props, input: {...input, status: undefined}},
      'input.status must provide live polygon status'
    ],
    [
      {...props, output: {...output, status: undefined}},
      'output.status must provide regularization status'
    ],
    [
      {...props, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      'spatialContext does not support longitude-latitude'
    ],
    [
      {...props, input: {...input, positions: view('float32', 64)}},
      'input.positions must be packed'
    ],
    [
      {...props, input: {...input, positions: view('float32x2', 1310721)}},
      'input.positions length must be an integer'
    ],
    [
      {...props, input: {...input, ringOffsets: view('uint32', 0)}},
      'input.ringOffsets length must be an integer'
    ],
    [
      {...props, input: {...input, polygonOffsets: view('uint32', 262146)}},
      'input.polygonOffsets length must be an integer'
    ],
    [
      {...props, input: {...input, polygonClassValue: view('uint32', 3)}},
      'input.polygonClassValue must have at least 4 rows'
    ],
    [
      {...props, input: {...input, sourceFeatureRows: undefined}},
      'input.sourceFeatureRows must be one packed view'
    ],
    [
      {...props, input: {...input, sourceFeatureIds: view('float32', 4)}},
      'input.sourceFeatureIds must be packed'
    ],
    [
      {...props, input: {...input, sourcePolygonArea: view('float32', 3)}},
      'input.sourcePolygonArea must have at least 4 rows'
    ],
    [
      {...props, input: {...input, status: {...input.status, count: undefined}}},
      'input.status.count must be one packed view'
    ],
    [
      {
        ...props,
        input: {...input, status: {...input.status, candidateOverflow: view('uint32', 2)}}
      },
      'input.status.candidateOverflow must have 1 rows'
    ],
    [{...props, parameters: view('uint32', 3)}, 'parameters must be packed'],
    [{...props, parameters: view('float32', 2)}, 'parameters must have 3 rows'],
    [
      {...props, output: {...output, positions: view('float32x2', 63)}},
      'output.positions must have 64 rows'
    ],
    [
      {...props, output: {...output, regularized: view('uint32', 3)}},
      'output.regularized must have 4 rows'
    ],
    [
      {...props, output: {...output, status: {...output.status, approximation: undefined}}},
      'output.status.approximation must be one packed view'
    ],
    [
      {...props, output: {...output, status: {...output.status, uncertainCount: scalar()}}},
      'output.status.uncertainCount has no writer'
    ],
    [
      {...props, output: {...output, positions: input.positions}},
      'outputs must not share buffers with inputs'
    ],
    [
      {...props, output: {...output, status: {...output.status, overflow: output.status.complete}}},
      'overlap'
    ]
  ] as const) {
    expect(
      () => new GPUFootprintRegularization(invalid as GPUFootprintRegularizationProps)
    ).toThrow(new RegExp(`^square-construction .*${message.replaceAll('.', '\\.')}`));
  }
});

it('packs one float32 per setting and refuses out-of-range values with named diagnostics', () => {
  expect([...getGPUFootprintRegularizationParameterValues(SETTINGS)]).toEqual([
    ...Float32Array.of(0.18, 0.35, 0.001)
  ]);
  expect(
    getGPUFootprintRegularizationParameterValues({...SETTINGS, angleTolerance: Math.PI / 4})[0]
  ).toBe(Math.fround(Math.PI / 4));
  for (const [invalid, message] of [
    [{...SETTINGS, angleTolerance: Math.PI / 3}, 'angleTolerance'],
    [{...SETTINGS, maximumDisplacement: -1}, 'maximumDisplacement'],
    [{...SETTINGS, maximumDisplacement: Infinity}, 'maximumDisplacement'],
    [{...SETTINGS, areaTolerance: 1.01}, 'areaTolerance']
  ] as const) {
    expect(() => getGPUFootprintRegularizationParameterValues(invalid)).toThrow(
      new RegExp(`^footprint-regularization ${message}`)
    );
  }
});

it('refuses conflicting aligned output bindings and a foreign graph', () => {
  const {graph, props, view} = createFixture();
  const backing = view('uint32', 132);
  expect(
    () =>
      new GPUFootprintRegularization({
        ...props,
        input: {...props.input, positions: view('float32x2', 63)},
        output: {
          ...props.output,
          positions: graph.createDataView(backing.buffer, {format: 'float32x2', length: 63}),
          regularized: graph.createDataView(backing.buffer, {
            format: 'uint32',
            length: 4,
            byteOffset: 63 * 8
          })
        }
      })
  ).toThrow(/square-construction .*aligned binding byte ranges must not overlap/);

  const producer = new GPUFootprintRegularization(props);
  expect(() => producer.getCommandNodes(createFixture().graph)).toThrow(/^square-construction /);
});

it('protects all supplied simplifier status words from a downstream writable alias', () => {
  const {props, scalar} = createFixture();
  for (const field of [
    'requiredCount',
    'requiredRingCount',
    'requiredVertexCount',
    'approximation'
  ] as const) {
    const upstreamWord = scalar();
    expect(
      () =>
        new GPUFootprintRegularization({
          ...props,
          input: {...props.input, status: {...props.input.status, [field]: upstreamWord}},
          output: {...props.output, status: {...props.output.status, approximation: upstreamWord}}
        })
    ).toThrow(
      new RegExp(
        `^square-construction .*output\\.status\\.approximation.*input\\.status\\.${field}`
      )
    );
  }
});

it('sizes the live reconciliation handoff by capacity even before the first submission', () => {
  const {graph, props, view} = createFixture();
  function footprintPort(capacity: number) {
    return new GPUFootprintRegularization({
      ...props,
      input: {
        ...props.input,
        polygonOffsets: view('uint32', capacity + 1),
        polygonClassValue: view('uint32', capacity),
        sourceFeatureRows: view('uint32', capacity),
        sourceFeatureIds: undefined,
        sourcePolygonArea: undefined
      },
      output: {...props.output, regularized: view('uint32', capacity)}
    }).polygons;
  }
  const supported = footprintPort(16384);
  const handoff = addGPUPredictionReconciliationPolygonInput(
    graph,
    'capacity-limit',
    supported.status.count,
    supported
  );
  expect(handoff.predictionCount).toBe(supported.status.count);
  const oversized = footprintPort(16385);
  expect(() =>
    addGPUPredictionReconciliationPolygonInput(
      graph,
      'over-limit',
      oversized.status.count,
      oversized
    )
  ).toThrow(/polygons\.polygonOffsets feature capacity must be an integer in \[0, 16384\]/);
});

it('captures the live port and declares separate layout, fallback, commit and status kernels', () => {
  const {graph, props, view, scalar} = createFixture();
  const originalIds = props.input.sourceFeatureIds;
  const originalCount = props.output.status.count;
  const producer = new GPUFootprintRegularization(props);
  props.input.positions = view('float32x2', 8);
  props.input.sourceFeatureIds = undefined;
  props.output.status.count = scalar();
  expect(producer.polygons.sourceFeatureIds).toBe(originalIds);
  expect(producer.polygons.status.requiredCount).toBe(originalCount);

  const nodes = producer.getCommandNodes(graph);
  const pipelines = recordComputePipelines(nodes);
  const pipeline = (name: string) =>
    pipelines.find(candidate => candidate.id === `square-construction-${name}`);
  expect(nodes.length).toBe(producer.estimatedCommandNodeCount);
  const readLiveCounts = pipeline('read-live-counts')?.source ?? '';
  expect(readLiveCounts).toContain('sourceComplete[sourceCompleteOffset] != 1u');
  expect(readLiveCounts).toContain('sourceOverflow[sourceOverflowOffset] != 0u');
  expect(readLiveCounts).toContain('sourceIncomplete[sourceIncompleteOffset] != 0u');
  expect(pipelines.map(candidate => candidate.source).join('\n')).not.toMatch(
    /candidateOverflow|converged|iterationLimitReached/
  );
  expect(pipeline('copy-live-position-words')?.constants['INVOCATION_COUNT']).toBe(64);
  expect(pipeline('copy-live-position-words')?.source).toContain(
    'index >= state[stateOffset + VERTEX_COUNT]'
  );
  expect(pipeline('check-ring-offsets')?.source).toContain('following <= current');
  const fit = pipeline('square-live-footprints')?.source ?? '';
  expect(fit).toContain('MAXIMUM_STORED_VERTICES: u32 = 64u');
  expect(fit).toContain('storedCount > MAXIMUM_STORED_VERTICES');
  expect(fit).toContain('orientExactDeterminant(');
  expect(fit).toContain('validTopology(&original');
  expect(fit).toContain('validTopology(&proposed');
  expect(fit).toContain('result[word]');
  expect(fit.indexOf('validTopology(&proposed')).toBeLessThan(fit.indexOf('result[word]'));
  expect(fit).toContain('conservativeSine(settings.x)');
  expect(pipeline('publish-complete')?.source).toContain('state[stateOffset + INPUT_LOSS] == 0u');
});

it('recovers a rotated rectangle and courtyard with independently known corners and signed areas', () => {
  const rotated: Footprint = [NOISY_SHELL.map(rotate), NOISY_HOLE.map(rotate)];
  const result = squareQuadrilateralsOnCPU(rotated);
  expect(result).not.toBe(rotated);
  for (const [index, ideal] of [RECTANGLE, HOLE].entries()) {
    const idealRing = ideal.map(rotate);
    expect(signedArea(result[index])).toBeCloseTo(index === 0 ? 48 : -8, 10);
    for (const [corner, position] of result[index].entries()) {
      expect(position[0]).toBeCloseTo(idealRing[corner][0], 10);
      expect(position[1]).toBeCloseTo(idealRing[corner][1], 10);
    }
  }

  const unequal = squareQuadrilateralsOnCPU(UNEQUAL_SIDES);
  expect(unequal).not.toBe(UNEQUAL_SIDES);
  expect(signedArea(unequal[0])).toBeCloseTo(signedArea(UNEQUAL_SIDES[0]), 10);
});

it('keeps the exact original object for oblique, crossing, displaced and escaped-courtyard fixtures', () => {
  for (const footprint of [NONORTHOGONAL, CROSSED, OUTSIDE_AFTER_SNAP]) {
    expect(squareQuadrilateralsOnCPU(footprint)).toBe(footprint);
  }
  const footprint: Footprint = [NOISY_SHELL.map(rotate)];
  expect(squareQuadrilateralsOnCPU(footprint, {...SETTINGS, maximumDisplacement: 0.1})).toBe(
    footprint
  );
});

it('separates angles on either side of the packed tolerance with binary64 edge angles', () => {
  const inside = tiltedTrapezoid(0.1798);
  const outside = tiltedTrapezoid(0.1802);
  const settings = {...SETTINGS, angleTolerance: Math.fround(0.18), maximumDisplacement: 0.75};
  const fitted = squareQuadrilateralsOnCPU(inside, settings);
  expect(footprintChanged(inside, fitted)).toBe(true);
  expect(maximumBearingChange(inside[0], fitted[0])).toBeLessThan(settings.angleTolerance);
  const looseFit = squareQuadrilateralsOnCPU(outside, {...settings, angleTolerance: 0.19});
  expect(maximumBearingChange(outside[0], looseFit[0])).toBeGreaterThan(settings.angleTolerance);
  expect(squareQuadrilateralsOnCPU(outside, settings)).toEqual(outside);
});

it('keeps an exactly orthogonal footprint in place and fits equal areas at a tight tolerance', () => {
  const exact = squareQuadrilateralsOnCPU(ALREADY_ORTHOGONAL);
  expect(footprintChanged(ALREADY_ORTHOGONAL, exact)).toBe(false);
  const fitted = squareQuadrilateralsOnCPU(TIGHT_AREA, {...SETTINGS, areaTolerance: 1e-5});
  expect(footprintChanged(TIGHT_AREA, fitted)).toBe(true);
  expect(signedArea(TIGHT_AREA[0])).toBe(48);
  expect(signedArea(fitted[0])).toBeCloseTo(48, 12);
  expect(squareQuadrilateralsOnCPU(TIGHT_AREA, {...SETTINGS, areaTolerance: 0})).toEqual(
    TIGHT_AREA
  );
});

it('rejects crossed source holes whose fitted walls would be disjoint', () => {
  const [shell, leftHole, rightHole] = CROSSING_HOLES;
  const [, fittedLeft] = squareQuadrilateralsOnCPU([shell, leftHole]);
  const [, fittedRight] = squareQuadrilateralsOnCPU([shell, rightHole]);
  expect(Math.max(...fittedLeft.map(point => point[0]))).toBeCloseTo(4, 12);
  expect(Math.min(...fittedRight.map(point => point[0]))).toBeCloseTo(4.25, 12);
  expect(squareQuadrilateralsOnCPU(CROSSING_HOLES)).toEqual(CROSSING_HOLES);
});
