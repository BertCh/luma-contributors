// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  parseWorkflowDocument,
  serializeWorkflowDocument
} from '../../src/workflows/workflow-document';
import {parseWorkflowClipboard} from '../../src/workflows/workflow-edit';
import {makeFixtureDocument} from './workflow-fixtures';

test('an iframe can pass workflow and clipboard objects directly to the host parser', () => {
  const frame = document.createElement('iframe');
  document.body.append(frame);
  try {
    const realm = frame.contentWindow as (Window & typeof globalThis) | null;
    if (!realm) throw new Error('Same-origin fixture iframe has no window');
    const workflow = makeFixtureDocument();
    const foreignDocument = realm.JSON.parse(JSON.stringify(workflow));
    expect(Object.getPrototypeOf(foreignDocument)).toBe(realm.Object.prototype);
    expect(Object.getPrototypeOf(foreignDocument)).not.toBe(Object.prototype);
    expect(JSON.stringify(serializeWorkflowDocument(parseWorkflowDocument(foreignDocument)))).toBe(
      JSON.stringify(serializeWorkflowDocument(workflow))
    );

    const clipboard = {schemaVersion: 1, steps: workflow.steps, inputs: workflow.inputs};
    const foreignClipboard = realm.Object.assign(
      realm.Object.create(null),
      realm.JSON.parse(JSON.stringify(clipboard))
    );
    expect(parseWorkflowClipboard(foreignClipboard)).toEqual(parseWorkflowClipboard(clipboard));
  } finally {
    frame.remove();
  }
});
