// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, useEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test} from 'vitest';
import {getToolInput} from '../src/workspace/processing/history';
import type {MapRuns} from '../src/workspace/processing/map-runs';
import {useAnalysisTools} from '../src/workspace/processing/webmcp';
import {createLayer} from '../src/workspace/session';

test('the assistant schema discovers and pages fields absent from the first report row', async () => {
  const layer = createLayer(
    {
      name: 'Sparse report',
      features: [{type: 'Feature', geometry: {type: 'Point', coordinates: [1, 2]}, properties: {}}],
      table: [{}, {area: 'North'}, {area: 'South', score: 8}]
    },
    'report'
  );
  const input = getToolInput(layer, [layer]);
  const runner: MapRuns = {
    async run() {
      throw new Error('Schema reads do not run tools.');
    },
    show() {},
    status: '',
    progress: '',
    busy: false,
    cancel() {}
  };
  let execute: ReturnType<typeof useAnalysisTools>['execute'] | undefined;
  function SchemaProbe() {
    const tools = useAnalysisTools(input, input, undefined, runner, [], true);
    useEffect(() => {
      execute = tools.execute;
    }, [tools.execute]);
    return null;
  }

  const host = document.body.appendChild(document.createElement('div'));
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  flushSync(() => root.render(createElement(SchemaProbe)));
  const signal = new AbortController().signal;
  expect(await execute!('read_analysis_schema', {}, signal)).toMatchObject({
    tableFields: ['area', 'score']
  });
  expect(await execute!('read_analysis_schema', {offset: 1}, signal)).toMatchObject({
    tableFields: ['score']
  });
  expect(
    await execute!('read_analysis_rows', {table: true, fields: ['score'], offset: 2}, signal)
  ).toHaveProperty('rows', [{score: 8}]);
});
