// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {parameters as walkingCostParameters} from '../../../website/src/gpu/runs/entries/raster-bands-indices/walking-cost.parameters';
import {
  ContributorWorkbench,
  parseContributorNotebook,
  serializeContributorNotebook,
  type ContributorFrame,
  type ContributorPresentation
} from '../src/workbench';
import {captureBookmark, matchesScene} from '../src/workbench/notebook';
import {RunNotebook} from '../src/workbench/run-notebook';

const operator = {
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUKernelDensity'
} as const;
const presentation: ContributorPresentation = {
  title: 'Density',
  scene: {id: 'density', seed: 23},
  parameters: [
    {id: 'radius', label: 'Radius', default: 0.2505, min: 0, max: 12, step: 0.001, unit: 'km'},
    {id: 'mode', label: 'Mode', default: 0, min: 0, max: 1, step: 1, options: ['Sum', 'Mean']}
  ],
  renderLive: vi.fn(() => null)
};
const entry = {operator, presentation};
const frame: ContributorFrame = {
  ready: true,
  picture: createElement('span', null, 'private preview'),
  values: {radius: 1.234, mode: 1, other: 99},
  readout: 'Peak 2.3',
  onChange: vi.fn()
};

test('notebook keeps only declared controls, identity, seed, notes and displayed text', () => {
  const values = {...frame.values};
  const saved = captureBookmark(entry, {...frame, values}, 'Benchmark');
  saved.notes = 'Check the northern outlier';
  values['radius'] = 12;
  expect(saved.values).toEqual({radius: 1.234, mode: 1});
  expect(saved.readout).toBe('Peak 2.3');
  expect(saved.scene).toEqual({id: 'density', seed: 23});
  const text = serializeContributorNotebook([saved]);
  expect(text).not.toMatch(/private preview|onChange|other/);
  expect(parseContributorNotebook(text, [entry])).toEqual([saved]);
  expect(presentation.renderLive).not.toHaveBeenCalled();
  expect(frame.onChange).not.toHaveBeenCalled();
  expect(() => captureBookmark(entry, {...frame, ready: false}, 'Loading')).toThrow(/live example/);
});

test('notebook import rejects mismatches as a unit and never chooses code from the file', () => {
  const saved = captureBookmark(entry, frame, 'Original');
  for (const patch of [
    {operator: {...operator, package: 'external-package'}},
    {scene: {id: 'density', seed: 24}},
    {parameters: [{...saved.parameters[0], unit: 'm'}, saved.parameters[1]]},
    {parameters: [saved.parameters[0], {...saved.parameters[1], options: ['Mean', 'Sum']}]},
    {values: {radius: 1, mode: 1, extra: 0}},
    {values: {radius: 1}},
    {values: {radius: '1', mode: 0}},
    {values: {radius: 13, mode: 1}},
    {values: {radius: 1, mode: 0.5}},
    {notes: {}},
    {savedAt: 'never'}
  ]) {
    const text = JSON.stringify({
      type: 'luma-contributor-notebook',
      version: 1,
      bookmarks: [saved, {...saved, ...patch}]
    });
    expect(() => parseContributorNotebook(text, [entry])).toThrow(/run 2/i);
  }
  expect(() => parseContributorNotebook('{"type":"luma-map","version":1}', [entry])).toThrow(
    /notebook/
  );
  const extra = {...saved, title: 'Foreign label', url: 'unused'};
  const file = serializeContributorNotebook([extra]);
  expect(parseContributorNotebook(file, [entry])).toEqual([saved]);
  expect(presentation.renderLive).not.toHaveBeenCalled();
});

test('the notebook preserves off-step defaults and scenes with no adjustable controls', () => {
  const defaults = captureBookmark(entry, {...frame, values: {}}, 'Default');
  const readoutOnly = {...entry, presentation: {...presentation, parameters: undefined}};
  const observation = captureBookmark(readoutOnly, frame, 'Peak');
  expect(defaults.values).toEqual({radius: 0.2505, mode: 0});
  expect(observation.values).toEqual({});
  const text = serializeContributorNotebook([defaults, observation]);
  expect(parseContributorNotebook(text, [entry, readoutOnly])).toEqual([defaults, observation]);
});

test('scene-generated continuous settings round-trip exactly and invalid settings cannot be saved', () => {
  const radius = 23 / 77;
  const saved = captureBookmark(entry, {...frame, values: {radius, mode: 1}}, 'Pointer position');
  expect(saved.values.radius).toBe(radius);
  expect(parseContributorNotebook(serializeContributorNotebook([saved]), [entry])).toEqual([saved]);
  for (const values of [
    {radius: 13, mode: 1},
    {radius, mode: 0.5}
  ]) {
    expect(() => captureBookmark(entry, {...frame, values}, 'Invalid')).toThrow(/Cannot save run/);
  }
});

test('Walking Cost preserves the exact source position and rejects fractional iterations', () => {
  const walkingOperator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPURasterWalkingCost'
  } as const;
  const walkingEntry = {
    operator: walkingOperator,
    presentation: {...presentation, parameters: walkingCostParameters}
  };
  const values = {sourceX: 23 / 77, maximumIterations: 220};
  const saved = captureBookmark(walkingEntry, {...frame, values}, 'Walking Cost');
  expect(saved.values).toMatchObject(values);
  expect(
    saved.parameters.find(parameter => parameter.id === 'maximumIterations')?.valueDomain
  ).toBe('integer');
  const migratedEntry = {
    ...walkingEntry,
    presentation: {
      ...walkingEntry.presentation,
      parameters: walkingCostParameters.map(parameter =>
        parameter.id === 'maximumIterations'
          ? {...parameter, valueDomain: 'integer' as const}
          : parameter
      )
    }
  };
  for (const currentEntry of [walkingEntry, migratedEntry]) {
    const legacy = {
      ...saved,
      parameters: saved.parameters.map(({valueDomain: _valueDomain, ...parameter}) => parameter)
    };
    expect(
      parseContributorNotebook(serializeContributorNotebook([legacy]), [currentEntry])
    ).toEqual([saved]);
    const fractional = {...saved, values: {...saved.values, maximumIterations: 220.5}};
    expect(matchesScene(fractional, currentEntry)).toBe(false);
    expect(() =>
      parseContributorNotebook(serializeContributorNotebook([fractional]), [currentEntry])
    ).toThrow(/run 1/i);
    expect(() =>
      captureBookmark(currentEntry, {...frame, values: fractional.values}, 'Invalid')
    ).toThrow(/maximumIterations/);
  }
  const tampered = {
    ...saved,
    parameters: saved.parameters.map(parameter =>
      parameter.id === 'maximumIterations'
        ? {...parameter, valueDomain: 'continuous' as const}
        : parameter
    )
  };
  expect(matchesScene(tampered, walkingEntry)).toBe(false);
});

test('version 1 runs acquire identities and repeated imports get distinct identities', () => {
  const saved = captureBookmark(entry, frame, 'With identity');
  const legacy = {...saved, id: undefined, name: 'Legacy run'};
  const text = serializeContributorNotebook([saved, legacy, legacy]);
  const first = parseContributorNotebook(text, [entry]);
  const second = parseContributorNotebook(text, [entry], first);
  expect(first[0].id).toBe(saved.id);
  expect(first.map(run => run.name)).toEqual(['With identity', 'Legacy run', 'Legacy run']);
  expect([...first, ...second].every(run => Boolean(run.id))).toBe(true);
  expect(new Set([...first, ...second].map(run => run.id)).size).toBe(6);
});

function notebookFile(bookmarks: readonly unknown[]) {
  return JSON.stringify({type: 'luma-contributor-notebook', version: 1, bookmarks});
}

test('notebook rejects oversized UTF-8 before parsing and accepts the exact byte limit', () => {
  const saved = captureBookmark(entry, frame, 'Morning');
  const text = notebookFile([saved]);
  const maxBytes = 8 * 1024 * 1024;
  const exact = ' '.repeat(maxBytes - text.length) + text;
  expect(parseContributorNotebook(exact, [entry])).toEqual([saved]);
  expect(() => parseContributorNotebook('!'.repeat(maxBytes + 1), [entry])).toThrow(/8 MiB/);
  const multibyte = notebookFile([{...saved, notes: 'é'.repeat(maxBytes / 2)}]);
  expect(multibyte.length).toBeLessThan(maxBytes);
  expect(() => parseContributorNotebook(multibyte, [entry])).toThrow(/8 MiB/);
});

test('notebook import and export bound the number of runs and their aggregate text', () => {
  const saved = captureBookmark(entry, frame, 'Morning');
  const limit = Array(256).fill(saved);
  expect(parseContributorNotebook(notebookFile(limit), [entry])).toHaveLength(256);
  const tooMany = [...limit, saved];
  expect(() => parseContributorNotebook(notebookFile(tooMany), [entry])).toThrow(/256 runs/);
  expect(() => serializeContributorNotebook(tooMany)).toThrow(/256 runs/);
  const first = {...saved, notes: 'a'.repeat(262000)};
  const second = {...saved, id: undefined, notes: 'b'.repeat(262000)};
  expect(parseContributorNotebook(notebookFile([first, second]), [entry])).toHaveLength(2);
  const tooLong = [first, {...second, notes: second.notes + 'c'.repeat(400)}];
  expect(() => parseContributorNotebook(notebookFile(tooLong), [entry])).toThrow(/524288 text/);
  expect(() => serializeContributorNotebook(tooLong)).toThrow(/524288 text/);
});

test('notebook indexes qualified operators once and checks the scenes for a matching identity', () => {
  const saved = captureBookmark(entry, frame, 'Morning');
  const readUnrelatedName = vi.fn(() => 'GPUOther');
  const unrelated = {
    ...entry,
    operator: {
      ...operator,
      get exportName() {
        return readUnrelatedName();
      }
    }
  };
  const wrongPackage = {
    ...entry,
    operator: {...operator, package: '@luma-contributors/analysis/gpu-network' as const}
  };
  const wrongSeed = {...entry, presentation: {...presentation, scene: {id: 'density', seed: 42}}};
  const records = parseContributorNotebook(notebookFile([saved, saved, saved]), [
    unrelated,
    wrongPackage,
    wrongSeed,
    entry
  ]);
  expect(readUnrelatedName).toHaveBeenCalledTimes(1);
  expect(records.map(record => record.scene?.seed)).toEqual([23, 23, 23]);
});

test('the catalog exposes notebooks without automatically starting a saved run', () => {
  const saved = captureBookmark(entry, frame, 'Morning');
  const states: boolean[] = [];
  const markup = renderToStaticMarkup(
    createElement(ContributorWorkbench, {
      initialSelection: operator,
      getPresentation: item =>
        item.exportName === operator.exportName
          ? {
              ...presentation,
              renderLive: (render, enabled) => {
                states.push(enabled);
                return render(frame);
              }
            }
          : undefined,
      bookmarks: [saved],
      onBookmarksChange: vi.fn()
    })
  );
  expect(states).toEqual([false]);
  expect(markup).toContain('Run notebook');
  expect(markup).toContain('Notebook (1)');
  expect(markup).not.toContain('Save run');
  const details = renderToStaticMarkup(
    createElement(RunNotebook, {
      bookmarks: [saved, captureBookmark(entry, frame, 'Evening')],
      entries: [entry],
      onChange: vi.fn(),
      onRecall: vi.fn(),
      onClose: vi.fn()
    })
  );
  expect(details).toMatch(/Peak 2.3.*Compare with.*Evening.*1.234 km.*Mean.*Recall settings/);
});

test('a controlled notebook without an update handler exposes read-only details', () => {
  const saved = captureBookmark(entry, frame, 'Morning');
  const details = renderToStaticMarkup(
    createElement(RunNotebook, {
      bookmarks: [saved],
      entries: [entry],
      onRecall: vi.fn(),
      onClose: vi.fn()
    })
  );
  expect(details).toMatch(/<button type="button" disabled="">Import notebook/);
  expect(details).toMatch(/Run name<input disabled=""/);
  expect(details).toMatch(/Notes<textarea disabled=""/);
  expect(details).toMatch(/<button type="button" disabled="">Remove/);
  expect(details).toMatch(/<button type="button">Export notebook/);
  expect(details).toMatch(/class="notebook-recall" type="button">Recall settings/);
});
