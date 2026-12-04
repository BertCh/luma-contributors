// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatFromTriplet,
  type GPUSplatFromTripletProps
} from '../../../src/splat-analysis/operations/splat-triplet/gpu-splat-from-triplet';
import {
  auditSplatTransformNodeSources,
  makeSplatTransformNodeFixture
} from '../gpu-splat-transform-test-utils';
import {TRIPLET_MOTION_CASES} from './splat-triplet-motion-fixtures';
import {measureTripletMotionOnCPU} from './splat-triplet-motion-reference';

function makeProps(fixture: ReturnType<typeof makeSplatTransformNodeFixture>, rowCount = 2) {
  const {view} = fixture;
  return {
    id: 'triplet-motion',
    triplets: {
      positions: view('float32x3', 3 * rowCount),
      sourceIds: view('uint32', rowCount),
      materialIds: view('uint32', rowCount),
      mask: view('uint32', rowCount)
    },
    referenceTriplets: {
      positions: view('float32x3', 3 * rowCount),
      sourceIds: view('uint32', rowCount),
      mask: view('uint32', rowCount)
    },
    output: {
      positions: view('float32x3', rowCount),
      covariance: view('float32x3', 2 * rowCount),
      normals: view('float32x3', rowCount),
      validity: view('uint32', rowCount),
      degenerate: view('uint32', rowCount),
      materialIds: view('uint32', rowCount),
      sourceIds: view('uint32', rowCount),
      motion: {vectors: view('float32x3', 3 * rowCount), rowStatus: view('uint32', rowCount)},
      status: {invalidCount: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  } satisfies GPUSplatFromTripletProps;
}

it.each(TRIPLET_MOTION_CASES)('matches the closed-form oracle for $name', fixture => {
  const measured = measureTripletMotionOnCPU(
    {points: fixture.deformed, sourceId: 0x80000001, mask: fixture.deformedMask ?? 1},
    {
      points: fixture.reference,
      sourceId: fixture.differentSource ? 1 : 0x80000001,
      mask: fixture.referenceMask ?? 1
    }
  );
  expect(measured).toEqual({vectors: fixture.vectors, rowStatus: fixture.rowStatus});
});

it('requires paired ports and validates their packed formats and exact row counts', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeProps(fixture);
    const {referenceTriplets, output} = props;
    const {motion} = output;
    for (const invalid of [
      {...props, referenceTriplets: undefined},
      {...props, output: {...output, motion: undefined}}
    ]) {
      expect(() => new GPUSplatFromTriplet(invalid)).toThrow(
        /^triplet-motion referenceTriplets and output\.motion must be supplied together/
      );
    }
    expect(() => new GPUSplatFromTriplet({...props, referenceTriplets: null as never})).toThrow(
      /^triplet-motion referenceTriplets must be a port object/
    );
    expect(
      () => new GPUSplatFromTriplet({...props, output: {...output, motion: null as never}})
    ).toThrow(/^triplet-motion output\.motion must be a port object/);

    const {view} = fixture;
    for (const [field, format, rowCount, wrongFormat] of [
      ['positions', 'float32x3', 6, 'uint32'],
      ['sourceIds', 'uint32', 2, 'float32'],
      ['mask', 'uint32', 2, 'float32']
    ] as const) {
      expect(
        () =>
          new GPUSplatFromTriplet({
            ...props,
            referenceTriplets: {...referenceTriplets, [field]: view(format, rowCount - 1)}
          })
      ).toThrow(
        new RegExp(`^triplet-motion referenceTriplets\\.${field} must have ${rowCount} rows`)
      );
      expect(
        () =>
          new GPUSplatFromTriplet({
            ...props,
            referenceTriplets: {...referenceTriplets, [field]: view(wrongFormat, rowCount)}
          })
      ).toThrow(
        new RegExp(`^triplet-motion referenceTriplets\\.${field} must be packed.*${format}`)
      );
    }
    for (const [field, format, rowCount, wrongFormat] of [
      ['vectors', 'float32x3', 6, 'float32'],
      ['rowStatus', 'uint32', 2, 'float32']
    ] as const) {
      expect(
        () =>
          new GPUSplatFromTriplet({
            ...props,
            output: {...output, motion: {...motion, [field]: view(format, rowCount - 1)}}
          })
      ).toThrow(
        new RegExp(`^triplet-motion output\\.motion\\.${field} must have ${rowCount} rows`)
      );
      expect(
        () =>
          new GPUSplatFromTriplet({
            ...props,
            output: {...output, motion: {...motion, [field]: view(wrongFormat, rowCount)}}
          })
      ).toThrow(new RegExp(`^triplet-motion output\\.motion\\.${field} must be packed.*${format}`));
    }
    expect(
      () =>
        new GPUSplatFromTriplet({
          ...props,
          output: {...output, motion: {...motion, vectors: undefined as never}}
        })
    ).toThrow(/^triplet-motion output\.motion\.vectors must be one packed view/);
  } finally {
    fixture.destroy();
  }
});

it('refuses motion output aliases and preflights ownership even for empty reference views', () => {
  const fixture = makeSplatTransformNodeFixture();
  const foreign = makeSplatTransformNodeFixture();
  try {
    const props = makeProps(fixture);
    const {output, referenceTriplets} = props;
    expect(
      () =>
        new GPUSplatFromTriplet({
          ...props,
          output: {...output, motion: {...output.motion, vectors: referenceTriplets.positions}}
        })
    ).toThrow(
      /^triplet-motion .*output\.motion\.vectors conflicts with referenceTriplets\.positions/
    );
    expect(
      () =>
        new GPUSplatFromTriplet({
          ...props,
          output: {...output, motion: {...output.motion, rowStatus: output.validity}}
        })
    ).toThrow(/^triplet-motion .*output\.motion\.rowStatus conflicts with output\.validity/);

    const empty = makeProps(fixture, 0);
    empty.referenceTriplets.positions = foreign.view('float32x3', 0);
    const decoder = new GPUSplatFromTriplet(empty);
    expect(() => decoder.getCommandNodes(fixture.graph)).toThrow(
      /^triplet-motion views must belong to the target graph/
    );
  } finally {
    fixture.destroy();
    foreign.destroy();
  }
});

it.each([
  [true, true],
  [true, false],
  [false, true],
  [false, false]
])('audits the optional node with deformed mask %s and reference mask %s', (deformed, reference) => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeProps(fixture);
    const legacy = new GPUSplatFromTriplet({
      ...props,
      id: 'ordinary-decode',
      triplets: {...props.triplets, mask: deformed ? props.triplets.mask : undefined},
      referenceTriplets: undefined,
      output: {...props.output, motion: undefined}
    });
    const decoder = new GPUSplatFromTriplet({
      ...props,
      triplets: {...props.triplets, mask: deformed ? props.triplets.mask : undefined},
      referenceTriplets: {
        ...props.referenceTriplets,
        mask: reference ? props.referenceTriplets.mask : undefined
      }
    });
    const {vectors, rowStatus} = props.output.motion;
    props.output.motion.vectors = fixture.view('float32x3', 1);
    props.output.motion.rowStatus = fixture.view('uint32', 1);
    expect(decoder.props.output.motion).toEqual({vectors, rowStatus});
    const nodes = decoder.getCommandNodes(fixture.graph);
    expect(decoder.estimatedCommandNodeCount).toBe(legacy.estimatedCommandNodeCount + 1);
    expect(nodes.length).toBeLessThanOrEqual(decoder.estimatedCommandNodeCount);
    const sources = auditSplatTransformNodeSources(nodes);
    const motion = sources.get('triplet-motion-measure-motion');
    expect(motion).toContain('referencePositionsOffset + 9u * index');
    expect(motion).toContain('motionVectorsOffset + 9u * index');
    expect(motion).toContain('deformedValidity[deformedValidityOffset + index]');
    expect(motion).toContain('deformedDegenerate[deformedDegenerateOffset + index]');
    expect(motion).toContain('motionRowStatus[motionStatusIndex] != 0u');
    expect(motion).toMatch(
      /wouldSplatTripletDifferenceOverflow\(deformedCentre, originalCentre\)\) \{\s+return invalidMotion;\s+\}\s+let displacement = deformedCentre - originalCentre;/
    );
    expect(motion?.includes('tripletMask[')).toBe(deformed);
    expect(motion?.includes('referenceMask[')).toBe(reference);
    expect(motion?.match(/var<storage,/g)).toHaveLength(6 + Number(deformed) + Number(reference));
    const copyIdentities = sources.get('triplet-motion-copy-identities');
    expect(copyIdentities).toContain('== referenceSourceIds[referenceSourceIdsOffset + index]');
    expect(copyIdentities?.match(/var<storage,/g)).toHaveLength(6);
    const legacyNodes = legacy.getCommandNodes(fixture.graph);
    const legacySources = auditSplatTransformNodeSources(legacyNodes);
    const motionReconstruct = sources.get('triplet-motion-reconstruct');
    const legacyReconstruct = legacySources.get('ordinary-decode-reconstruct');
    expect(motionReconstruct).toBeDefined();
    expect(legacyReconstruct).toBeDefined();
    expect(motionReconstruct).toBe(legacyReconstruct);
  } finally {
    fixture.destroy();
  }
});

it('retries occupied decoder scratch under the contributor ID', () => {
  const fixture = makeSplatTransformNodeFixture();
  const {graph} = fixture;
  try {
    const props = makeProps(fixture);
    props.triplets.sourceIds = createTransientView(
      graph,
      'triplet-motion-invalid-rows',
      'uint32',
      2
    );
    expect(() => new GPUSplatFromTriplet(props).getCommandNodes(graph)).not.toThrow();

    const colliding = {...makeProps(fixture), id: 'decode'};
    createTransientView(graph, 'decode-internal-invalid-rows', 'uint32', 2);
    new GPUSplatFromTriplet(colliding).getCommandNodes(graph);
    expect(() => createTransientView(graph, 'decode-internal-invalid-rows-1', 'uint32', 2)).toThrow(
      'already in use'
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps captured reference views and only clears scalar status for empty batches', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeProps(fixture, 0);
    const {positions, sourceIds, mask} = props.referenceTriplets;
    const decoder = new GPUSplatFromTriplet(props);
    props.referenceTriplets.positions = fixture.view('float32x3', 3);
    props.referenceTriplets.sourceIds = fixture.view('uint32', 1);
    props.referenceTriplets.mask = fixture.view('uint32', 1);
    expect(decoder.props.referenceTriplets).toEqual({positions, sourceIds, mask});
    expect(decoder.estimatedCommandNodeCount).toBe(2);
    expect(decoder.getCommandNodes(fixture.graph).map(node => node.id)).toEqual([
      'triplet-motion-clear-invalidCount',
      'triplet-motion-clear-unresolvedCount'
    ]);
  } finally {
    fixture.destroy();
  }
});
