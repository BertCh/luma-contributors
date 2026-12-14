// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  captureContributorProps,
  captureConstructionFieldSubset,
  captureConstructionFields
} from '../../src/analysis-core/kernels/construction-snapshot';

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

it('types a run-time key list as optional fields and keeps the shared capture semantics', () => {
  const props: {required: number; present: undefined; absent?: string; omitted: number} =
    Object.create(null, {
      required: {value: 1},
      present: {value: undefined},
      omitted: {
        get() {
          throw new Error('omitted getter was read');
        }
      }
    });
  const fields = (['required', 'present', 'absent'] as const).filter(field => field !== 'absent');
  const snapshot = captureConstructionFieldSubset(props, fields);

  expect(snapshot).toEqual({required: 1, present: undefined});
  expect(Object.hasOwn(snapshot, 'present')).toBe(true);
  expect(Object.hasOwn(snapshot, 'absent')).toBe(false);
  expect(Object.isFrozen(snapshot)).toBe(true);
  // A run-time list may omit any field, so even a required prop reads as possibly undefined.
  const required: number | undefined = snapshot.required;
  expect(required).toBe(1);
  // @ts-expect-error A possibly omitted field is not a number.
  const assumed: number = snapshot.required;
  expect(assumed).toBe(1);
  // @ts-expect-error The key is outside the selection.
  expect(snapshot.omitted).toBeUndefined();
});

it('reads declared contributor fields once and keeps optional port presence and live resources', () => {
  const resource = {contents: 1};
  let reads = 0;
  const output = Object.create(
    {
      get values() {
        reads++;
        return resource;
      }
    },
    {
      count: {value: undefined},
      metadata: {
        enumerable: true,
        get() {
          throw new Error('unrelated getter');
        }
      }
    }
  );
  const input: {
    id?: string;
    output: {values: typeof resource; count?: number; mask?: number};
    options?: {limit: number};
  } = Object.create(null, {
    id: {
      get() {
        reads++;
        return 'read-once';
      }
    },
    output: {
      get() {
        reads++;
        return output;
      }
    },
    metadata: {
      enumerable: true,
      get() {
        throw new Error('unrelated getter');
      }
    }
  });
  const result = captureContributorProps(input, 'default', {
    output: {values: true, count: true, mask: true},
    options: {limit: true}
  });
  expect(result.id).toBe('read-once');
  expect(result.props.id).toBe(result.id);
  expect(reads).toBe(3);
  expect(Object.isFrozen(result.props)).toBe(true);
  expect(Object.isFrozen(result.props.output)).toBe(true);
  expect(Object.hasOwn(result.props.output, 'count')).toBe(true);
  expect(Object.hasOwn(result.props.output, 'mask')).toBe(false);
  expect(Object.hasOwn(result.props, 'options')).toBe(false);
  resource.contents++;
  expect(result.props.output.values).toBe(resource);
  expect(result.props.output.values.contents).toBe(2);
});

it('requires every declared field including optional fields and alternative layouts', () => {
  type Input = {id?: string; output: {values: number; status?: number}} & (
    | {kind: 'lines'; lines: number}
    | {kind: 'points'; points: number}
  );
  function capture(input: Input) {
    // @ts-expect-error The points alternative also needs a capture rule.
    captureContributorProps(input, 'union', {kind: true, lines: true, output: true});
    captureContributorProps(input, 'union', {
      kind: true,
      points: true,
      lines: true,
      // @ts-expect-error Optional status must be preserved when present.
      output: {values: true}
    });
    return captureContributorProps(input, 'union', {
      kind: true,
      lines: true,
      points: true,
      output: {values: true, status: true}
    });
  }
  const {id, props} = capture({kind: 'points', points: 2, output: {values: 2}});
  expect(id).toBe('union');
  expect(Object.hasOwn(props, 'id')).toBe(false);
  expect(Object.hasOwn(props, 'lines')).toBe(false);
  expect(props.output.values).toBe(2);
});
