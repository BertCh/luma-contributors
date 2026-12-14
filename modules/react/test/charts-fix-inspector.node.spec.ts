// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {LinkedInspector} from '../src/inspection';
import * as inspection from '../src/inspection/use-inspection';
import {summarizeBoxPlot} from '../src/statistics/descriptive';

test('inspector distinguishes CPU reference quartiles from CPU selected statistics', () => {
  const referenceValues = [1, 2, 3];
  const summary = summarizeBoxPlot([2]);
  const referenceSummary = summarizeBoxPlot(referenceValues);
  const diagnostic = new Error('Profile read failed.');
  const read = vi.spyOn(inspection, 'useInspection');
  const render = () =>
    renderToStaticMarkup(
      createElement(LinkedInspector, {
        columns: [{key: 'Value', values: referenceValues}],
        rows: [1],
        rowsWithoutRange: [0, 1, 2],
        field: 'Value',
        colors: [],
        breaks: [],
        labels: [],
        range: [2, 2],
        selected: null,
        onRangeChange: () => {},
        onSelect: () => {},
        onHover: () => {}
      })
    );
  try {
    read.mockReturnValue({summary, referenceSummary, gpu: true, diagnostic});
    const referenceFallback = render();
    expect(referenceFallback).toContain('WebGPU · float32 moments');
    expect(referenceFallback).toContain('Showing CPU reference quartiles. Profile read failed.');
    expect(referenceFallback).not.toContain('Showing CPU statistics.');

    read.mockReturnValue({summary, referenceSummary, gpu: false, diagnostic});
    const selectedFallback = render();
    expect(selectedFallback).not.toContain('WebGPU · float32 moments');
    expect(selectedFallback).toContain('Showing CPU statistics. Profile read failed.');
  } finally {
    read.mockRestore();
  }
});
