// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {captureConstructionFields} from '../../src/analysis-core/kernels/construction-snapshot';

it('rejects a widened key list at the type level', () => {
  const props = {selected: 1, omitted: 2};
  const widenedFields: readonly (keyof typeof props)[] = ['selected'];

  // @ts-expect-error A widened array cannot identify the captured keys.
  expect(captureConstructionFields(props, widenedFields)).toEqual({selected: 1});
});

it('captures only the selected construction fields and preserves their presence', () => {
  let reads = 0;
  const inheritedView = {id: 'live'};
  const prototype = {
    get inherited() {
      reads++;
      return inheritedView;
    }
  };
  const props: typeof prototype & {
    hidden: string;
    uncaptured: never;
    present: undefined;
    absent?: string;
  } = Object.create(prototype, {
    hidden: {
      get() {
        reads++;
        return 'fixed';
      }
    },
    uncaptured: {
      get() {
        throw new Error('uncaptured getter was read');
      }
    },
    present: {value: undefined}
  });
  const snapshot = captureConstructionFields(props, ['hidden', 'inherited', 'present', 'absent']);

  expect(reads).toBe(2);
  expect(snapshot.hidden).toBe('fixed');
  expect(snapshot.inherited).toBe(inheritedView);
  expect(Object.hasOwn(snapshot, 'present')).toBe(true);
  expect(Object.hasOwn(snapshot, 'absent')).toBe(false);
  expect(Object.isFrozen(snapshot)).toBe(true);
  // @ts-expect-error The key is outside the selection.
  expect(snapshot.uncaptured).toBeUndefined();
});
