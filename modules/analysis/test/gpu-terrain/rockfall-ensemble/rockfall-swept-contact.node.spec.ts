// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {GPUTerrainRockfallEnsemble} from '../../../src/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble';
import {
  getRockfallSampleBody,
  getRockfallSampleDeclarations,
  getRockfallStateWordCount,
  getRockfallStatusBody
} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-kernels';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {makeRockfallFixture} from './rockfall-ensemble-fixture';
import {
  CLEAR_ENDPOINT,
  EDGE_CONTACT,
  ENDPOINT_CONTACT,
  GRAZING_CONTACT,
  makeContactOutput,
  OUTWARD_CONTACT,
  PLANAR_CONTACT,
  RIDGE_AFTER_GAP,
  UNIT_CONTACT_GRID
} from './rockfall-swept-contact-fixture';
import {findRockfallContact} from './rockfall-swept-contact-oracle';

type Fixture = ReturnType<typeof makeRockfallFixture>;
type ContactOutput = ReturnType<typeof makeContactOutput>['output'];
type Refusal = [string, (fixture: Fixture, output: ContactOutput) => void];

describe('rockfall swept contact construction', () => {
  const refusals: readonly Refusal[] = [
    [
      'sweptContact must be an options object with maximumIterations in [1, 256]',
      ({props}) => {
        props.sweptContact = null as unknown as NonNullable<typeof props.sweptContact>;
      }
    ],
    ...[0, 257, 2.5, NaN].map<Refusal>(value => [
      'sweptContact.maximumIterations must be an integer in [1, 256]',
      ({props}: Fixture) => {
        props.sweptContact = {maximumIterations: value};
      }
    ]),
    [
      'output.contact requires sweptContact',
      ({props}) => {
        delete props.sweptContact;
      }
    ],
    [
      'output.contact must supply positionAndTime and kineticEnergy for sweptContact',
      ({props}) => {
        delete props.output.contact;
      }
    ],
    [
      'output.contact.positionAndTime must have 2 rows',
      ({graph}, output) => {
        output.positionAndTime = createTransientView(
          graph,
          'short-contact-position',
          'float32x4',
          1
        );
      }
    ],
    [
      'output.contact.positionAndTime.*float32x4',
      ({graph}, output) => {
        output.positionAndTime = createTransientView(
          graph,
          'scalar-position',
          'float32',
          2
        ) as unknown as ContactOutput['positionAndTime'];
      }
    ],
    [
      'output.contact.kineticEnergy must be a view',
      (_fixture, output) => {
        output.kineticEnergy = undefined as unknown as ContactOutput['kineticEnergy'];
      }
    ],
    [
      'output.contact.kineticEnergy.*float32',
      ({graph}, output) => {
        output.kineticEnergy = createTransientView(
          graph,
          'integer-energy',
          'uint32',
          2
        ) as unknown as ContactOutput['kineticEnergy'];
      }
    ],
    [
      'output.contact.kineticEnergy must use a distinct buffer',
      ({graph}, output) => {
        output.kineticEnergy = graph.createDataView(output.positionAndTime.buffer, {
          format: 'float32',
          length: 2
        });
      }
    ]
  ];

  it.each(refusals)('refuses %s before preparing the solver', async (reason, alter) => {
    const fixture = makeRockfallFixture(createNullWebGPUDevice());
    const contact = makeContactOutput(fixture.graph, 2);
    fixture.props.sweptContact = {};
    fixture.props.output.contact = contact.output;
    try {
      alter(fixture, contact.output);
      const expected = reason.includes('.*')
        ? new RegExp(
            `^GPUTerrainRockfallEnsemble ${reason.replaceAll('.', '\\.').replace('\\.*', '.*')}`
          )
        : `GPUTerrainRockfallEnsemble ${reason}`;
      await expect(GPUTerrainRockfallEnsemble.create(fixture.graph, fixture.props)).rejects.toThrow(
        expected
      );
    } finally {
      contact.destroy();
      fixture.destroy();
    }
  });

  it('keeps the legacy state layout and uses the caller bound in the swept walker', () => {
    expect(getRockfallStateWordCount(2, false)).toBe(20);
    expect(getRockfallStateWordCount(2, true)).toBe(33);
    expect(getRockfallSampleDeclarations(false)).not.toContain('MAXIMUM_SWEEP_ITERATIONS');
    expect(getRockfallSampleBody(false)).toContain(
      'walkSegment(segment, index, previousCell, true)'
    );
    expect(getRockfallSampleDeclarations(true)).toContain('interval < MAXIMUM_SWEEP_ITERATIONS');
    expect(getRockfallSampleBody(true)).toContain(
      'walkSegment(segment, index, previousCell, true, contactTime)'
    );
    expect(getRockfallSampleBody(true)).toContain(
      'walkSegment(segment, index, previousCell, true, swept.verifiedTime)'
    );
    expect(getRockfallStatusBody(true)).toContain('activeCount != 0u || state[');
  });
});

describe('rockfall swept contact oracle', () => {
  it('finds the metric-normal offset on a flipped, sheared plane', () => {
    const contact = findRockfallContact(PLANAR_CONTACT);
    expect(contact?.fraction).toBeCloseTo((1 - Math.SQRT2 / 4) / 1.5, 8);
    const witness = 4.125 - Math.SQRT1_2 / 4;
    expect(contact?.point[0]).toBeCloseTo(witness, 8);
    expect(contact?.point[1]).toBeCloseTo(1.25 + 2 * (1 - Math.SQRT2 / 4), 8);
    expect(contact?.point[2]).toBeCloseTo(witness, 8);
  });

  it('distinguishes a tangent vertex from a nearby miss with both endpoints above the summit', () => {
    const contact = findRockfallContact(GRAZING_CONTACT);
    // At t = 1/2, the center offset from the vertex is (1, 2, 2) / 16.
    // It is perpendicular to the segment and its length is exactly 3/16.
    expect(contact?.fraction).toBeCloseTo(0.5, 7);
    expect(contact?.point).toEqual([2, 2, 8]);
    expect(
      findRockfallContact({
        ...GRAZING_CONTACT,
        first: [1.5625, 2.375, 8.15625],
        last: [2.5625, 1.875, 8.15625]
      })
    ).toBeUndefined();
  });

  it('finds a ridge edge contact in the interior of the edge and honors missing triangles', () => {
    const contact = findRockfallContact(EDGE_CONTACT);
    const centerX = 2 - Math.sqrt(0.25 ** 2 - 0.1875 ** 2);
    expect(contact?.fraction).toBeCloseTo((centerX - 1.25) / 1.5, 8);
    expect(contact?.point[0]).toBeCloseTo(2, 8);
    expect(contact?.point[1]).toBeCloseTo(1.25, 8);
    expect(contact?.point[2]).toBeCloseTo(2, 8);
    expect(
      findRockfallContact({
        ...EDGE_CONTACT,
        mask: Array.from({length: 28}, (_, cell) => Number(cell % 7 !== 2))
      })
    ).toBeUndefined();
  });

  it('finds a later flat-ground collision beyond the first half-grid interval', () => {
    const contact = findRockfallContact({
      grid: UNIT_CONTACT_GRID,
      heights: new Array<number>(28).fill(0),
      radius: 0.25,
      first: [1.25, 1.25, 1],
      last: [4.25, 1.25, -0.25]
    });
    expect(contact?.fraction).toBeCloseTo(0.6, 8);
    expect(contact?.fraction).toBeGreaterThan((1.5 - 1.25) / 3);
    expect(contact?.point[0]).toBeCloseTo(3.05, 8);
    expect(contact?.point[1]).toBeCloseTo(1.25, 8);
    expect(contact?.point[2]).toBeCloseTo(0, 8);
  });

  it('includes a start touch at an outward exit and distinguishes exact and clear endpoints', () => {
    expect(findRockfallContact(OUTWARD_CONTACT, 0)).toEqual({fraction: 0, point: [0, 1, 0]});
    const touching = findRockfallContact(ENDPOINT_CONTACT);
    expect(touching?.fraction).toBe(1);
    expect(touching?.point).toEqual([1.25, 1.125, 0]);
    expect(findRockfallContact({...ENDPOINT_CONTACT, last: CLEAR_ENDPOINT})).toBeUndefined();
    // These different endpoints round to the same float32 displacement from 128 m.
    expect(Math.fround(CLEAR_ENDPOINT[2] - 128)).toBe(Math.fround(0.125 - 128));
  });

  it('excludes a surviving ridge beyond a separately computed gap boundary', () => {
    const masked = {
      ...RIDGE_AFTER_GAP,
      mask: Array.from({length: 28}, (_, cell) => Number(cell % 7 !== 2))
    };
    const ridge = findRockfallContact(masked);
    expect(ridge?.point[0]).toBeCloseTo(4, 8);
    expect(ridge?.fraction).toBeGreaterThan(1 / 18);
    expect(findRockfallContact(masked, 1 / 18)).toBeUndefined();
  });
});
