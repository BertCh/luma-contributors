// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {createElement, type ReactNode, useEffect, useState} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {
  type ContributorFrame,
  type ContributorContract,
  type ContributorParameter,
  type ContributorPresentation,
  ContributorInputs,
  ContributorTools,
  ContributorWorkbench
} from '../src/workbench';
import {
  captureBookmark,
  type ContributorBookmark,
  serializeContributorNotebook
} from '../src/workbench/notebook';
import {RunNotebook} from '../src/workbench/run-notebook';

const operator = {
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUKernelDensity'
} as const;
const scene = {id: 'density', seed: 23};
const radius = {id: 'radius', label: 'Radius', min: 0, max: 1, step: 0.02, default: 0};
const exactRadius = 23 / 77;

function mountWorkbenchFixture() {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  return {host, show: (element: ReactNode) => flushSync(() => root.render(element))};
}

function makeLiveFixture(
  parameters: readonly ContributorParameter[],
  initializeFromRecall = false
) {
  const patchSettings = vi.fn();
  let activeScenes = 0;

  function LiveAdapter({
    enabled,
    initialValues,
    render
  }: {
    enabled: boolean;
    initialValues?: Readonly<Record<string, number>>;
    render: (frame: ContributorFrame) => ReactNode;
  }) {
    const [origin, setOrigin] = useState('Initial origin');
    const [values, setValues] = useState(() => ({radius: radius.default, ...initialValues}));
    const [manual, setManual] = useState(Boolean(initialValues));
    useEffect(() => {
      if (!enabled) return;
      activeScenes++;
      return () => {
        activeScenes--;
      };
    }, [enabled]);
    return render({
      picture: createElement(
        'div',
        null,
        createElement('p', null, origin),
        createElement('p', null, manual ? 'Manual controls' : 'Automatic controls'),
        createElement(
          'button',
          {
            type: 'button',
            onClick: () => {
              setOrigin('Saved experiment origin');
              setValues({radius: exactRadius});
            }
          },
          'Set experiment position'
        ),
        createElement(
          'button',
          {
            type: 'button',
            onClick: () => {
              setOrigin('Moved origin');
              setValues({radius: 0.6});
            }
          },
          'Move origin'
        )
      ),
      values,
      onChange: patch => {
        patchSettings(patch);
        setManual(true);
        setValues(previous => ({...previous, ...patch}));
      },
      ready: enabled,
      initialValuesApplied: Boolean(initialValues)
    });
  }

  const presentation: ContributorPresentation = {
    title: 'Density fixture',
    scene,
    parameters,
    renderLive: (render, enabled, initialValues) =>
      createElement(LiveAdapter, {
        enabled,
        render,
        initialValues: initializeFromRecall ? initialValues : undefined
      })
  };
  return {presentation, patchSettings, countActiveScenes: () => activeScenes};
}

function showDensityWorkbench(
  presentation: ContributorPresentation,
  bookmarks?: ContributorBookmark[]
) {
  const {show} = mountWorkbenchFixture();
  show(
    createElement(ContributorWorkbench, {
      initialSelection: operator,
      getPresentation: candidate =>
        candidate.exportName === operator.exportName ? presentation : undefined,
      bookmarks
    })
  );
}

test.each([
  false,
  true
])('recall starts at the initial gesture with exact values (initial settings supported: %s)', async initializeFromRecall => {
  const {presentation, patchSettings, countActiveScenes} = makeLiveFixture(
    [radius],
    initializeFromRecall
  );
  showDensityWorkbench(presentation);
  await page.getByRole('button', {name: 'Run example'}).click();
  await page.getByRole('button', {name: 'Set experiment position'}).click();
  await page.getByRole('button', {name: 'Save A'}).click();
  await page.getByRole('button', {name: 'Save run'}).click();
  await page.getByRole('button', {name: 'Close notebook'}).click();
  await page.getByRole('button', {name: 'Move origin'}).click();
  await page.getByRole('button', {name: 'Notebook (1)'}).click();
  await page.getByRole('button', {name: 'Recall settings'}).click();
  await expect.element(page.getByText('Initial origin')).toBeVisible();
  await expect
    .element(page.getByRole('spinbutton', {name: 'Radius value'}))
    .toHaveValue(exactRadius);
  await expect.element(page.getByRole('button', {name: 'Restore A'})).toBeEnabled();
  await expect.poll(countActiveScenes).toBe(1);
  if (initializeFromRecall) expect(patchSettings).not.toHaveBeenCalled();
  else expect(patchSettings).toHaveBeenCalledExactlyOnceWith({radius: exactRadius});
});

test('legacy recall applies default-valued controls and preserves draft and manual chart edits', async () => {
  const {presentation, patchSettings} = makeLiveFixture([radius]);
  showDensityWorkbench({
    ...presentation,
    inputs: createElement(ContributorInputs, {
      operator,
      contracts: [{props: [{name: 'threshold', type: 'number', optional: false}], outputs: []}]
    })
  });
  await page.getByRole('button', {name: 'Run example'}).click();
  await page.getByRole('button', {name: 'Set experiment position'}).click();
  await page.getByRole('button', {name: 'Reset parameters'}).click();
  const draft = page.getByRole('spinbutton', {name: /threshold/});
  await draft.fill('3');
  await page.getByText(/^Plot a column/).click();
  const chart = page.getByRole('textbox', {name: 'Result values'});
  await chart.fill('11\n12');
  await page.getByRole('button', {name: 'Save run'}).click();
  await page.getByRole('button', {name: 'Close notebook'}).click();
  await page.getByRole('button', {name: 'Move origin'}).click();
  patchSettings.mockClear();
  await page.getByRole('button', {name: 'Notebook (1)'}).click();
  await page.getByRole('button', {name: 'Recall settings'}).click();
  await expect.element(page.getByText('Initial origin')).toBeVisible();
  await expect.element(page.getByText('Manual controls')).toBeVisible();
  expect(patchSettings).toHaveBeenCalledExactlyOnceWith({radius: radius.default});
  await expect.element(draft).toHaveValue(3);
  await expect.element(chart).toHaveValue('11\n12');
});

test('a read-only notebook recalls a fresh parameterless example on every recall', async () => {
  const {presentation, patchSettings} = makeLiveFixture([]);
  const bookmark = captureBookmark(
    {operator, presentation},
    {
      picture: null,
      ready: true,
      values: {},
      onChange: vi.fn()
    },
    'Parameterless run'
  );
  showDensityWorkbench(presentation, [bookmark]);
  await page.getByRole('button', {name: 'Run example'}).click();
  await expect.element(page.getByRole('button', {name: 'Save run'})).toBeDisabled();
  for (let recallCount = 0; recallCount < 2; recallCount++) {
    await page.getByRole('button', {name: 'Move origin'}).click();
    await expect.element(page.getByText('Moved origin')).toBeVisible();
    await page.getByRole('button', {name: 'Notebook (1)'}).click();
    await page.getByRole('button', {name: 'Recall settings'}).click();
    await expect.element(page.getByText('Initial origin')).toBeVisible();
  }
  expect(patchSettings).not.toHaveBeenCalled();
});

function makeNotebookFixture() {
  const {show} = mountWorkbenchFixture();
  const {presentation} = makeLiveFixture([radius]);
  const entry = {operator, presentation};
  const onChange = vi.fn();
  function bookmark(name: string) {
    return captureBookmark(
      entry,
      {picture: null, ready: true, values: {}, onChange: vi.fn()},
      name
    );
  }
  return {
    entry,
    bookmark,
    onChange,
    showRuns: (bookmarks: ContributorBookmark[], entries = [entry], change = onChange) =>
      show(
        createElement(RunNotebook, {
          bookmarks,
          entries,
          onChange: change,
          onRecall: vi.fn(),
          onClose: vi.fn()
        })
      )
  };
}

function startDeferredImport(bookmark: ContributorBookmark) {
  let resolveImport: (contents: string) => void = () => {};
  const pending = new Promise<string>(resolve => {
    resolveImport = resolve;
  });
  const file = new File([], 'runs.json');
  vi.spyOn(file, 'text').mockReturnValue(pending);
  const input = document.querySelector<HTMLInputElement>('dialog input[type="file"]')!;
  Object.defineProperty(input, 'files', {configurable: true, value: [file]});
  flushSync(() => input.dispatchEvent(new Event('change', {bubbles: true})));
  return () => resolveImport(serializeContributorNotebook([bookmark]));
}

test('a pending import uses the latest committed notebook, entries and callback', async () => {
  const {entry, bookmark, onChange, showRuns} = makeNotebookFixture();
  const first = bookmark('First');
  const added = bookmark('Added while reading');
  const imported = bookmark('Imported');
  showRuns([first]);
  const finish = startDeferredImport(imported);
  const latestChange = vi.fn();
  showRuns([added, first], [entry], latestChange);
  finish();
  await expect.poll(() => latestChange.mock.calls).toEqual([[[imported, added, first]]]);
  expect(onChange).not.toHaveBeenCalled();
  await expect.element(page.getByRole('textbox', {name: 'Run name'})).toHaveValue('First');
  showRuns([imported, added, first], [entry], latestChange);
  await expect.element(page.getByRole('textbox', {name: 'Run name'})).toHaveValue('Imported');
  await expect.element(page.getByRole('button', {name: 'Import notebook'})).toBeEnabled();
  const finishIncompatible = startDeferredImport(imported);
  showRuns([added, first], [], latestChange);
  finishIncompatible();
  await expect
    .element(page.getByRole('alert').filter({hasText: 'Run 1 has unknown'}))
    .toBeVisible();
  expect(latestChange).toHaveBeenCalledTimes(1);
});

test('selection, comparison and removal follow the selected run across a controlled prepend', async () => {
  const {bookmark, onChange, showRuns} = makeNotebookFixture();
  // A controlled host can still supply records created before run identities were added.
  const first = {...bookmark('First run'), id: undefined};
  const second = bookmark('Second run');
  const added = bookmark('New run');
  showRuns([first, second]);
  await page.getByRole('button', {name: /^Second run/}).click();
  const compare = page.getByRole('combobox', {name: 'Compare with'});
  const firstOption = page
    .getByRole('option', {name: /^B · First run/})
    .element() as HTMLOptionElement;
  await compare.selectOptions(firstOption.value);
  await page.getByRole('button', {name: 'Remove', exact: true}).click();
  showRuns([added, first, second]);
  await expect.element(page.getByRole('textbox', {name: 'Run name'})).toHaveValue('Second run');
  await expect.element(compare).toHaveValue(firstOption.value);
  await page.getByRole('button', {name: 'Confirm removal'}).click();
  expect(onChange).toHaveBeenLastCalledWith([added, first]);

  await page.getByRole('button', {name: /^Second run/}).click();
  await page.getByRole('button', {name: 'Remove', exact: true}).click();
  showRuns([added, first, {...second, notes: 'Edited independently'}]);
  await expect.element(page.getByRole('button', {name: 'Confirm removal'})).not.toBeInTheDocument();
  await expect
    .element(page.getByRole('textbox', {name: 'Notes'}))
    .toHaveValue('Edited independently');
  showRuns([added]);
  await expect.element(page.getByRole('textbox', {name: 'Run name'})).toHaveValue('New run');
});

test('the fallback run retains selection and comparison after a disappearance and prepend', async () => {
  const {bookmark, showRuns} = makeNotebookFixture();
  const first = bookmark('First run');
  const second = bookmark('Second run');
  const third = bookmark('Third run');
  const added = bookmark('New run');
  showRuns([first, second, third]);
  await page.getByRole('button', {name: /^Second run/}).click();
  await page.getByRole('button', {name: 'Remove', exact: true}).click();
  showRuns([first, third]);
  const compare = page.getByRole('combobox', {name: 'Compare with'});
  const thirdOption = page
    .getByRole('option', {name: /^B · Third run/})
    .element() as HTMLOptionElement;
  await compare.selectOptions(thirdOption.value);
  showRuns([added, first, third]);
  await expect.element(page.getByRole('textbox', {name: 'Run name'})).toHaveValue('First run');
  await expect.element(compare).toHaveValue(thirdOption.value);
  await expect.element(page.getByRole('button', {name: 'Confirm removal'})).not.toBeInTheDocument();
});

test('notebook pages the run list and retains the chosen run while browsing', async () => {
  const {host, show} = mountWorkbenchFixture();
  const {presentation} = makeLiveFixture([radius]);
  const entry = {operator, presentation};
  const bookmarks = Array.from({length: 21}, (_, index) =>
    captureBookmark(
      entry,
      {
        ready: true,
        picture: null,
        values: {},
        onChange: vi.fn()
      },
      `Experiment ${index + 1}`
    )
  );
  show(
    createElement(RunNotebook, {bookmarks, entries: [entry], onRecall: vi.fn(), onClose: vi.fn()})
  );
  const name = page.getByRole('textbox', {name: 'Run name'});
  expect(host.querySelectorAll('.notebook-list button[aria-pressed]').length).toBe(20);
  await expect.element(name).toHaveValue('Experiment 1');
  await page.getByRole('button', {name: 'Next runs'}).click();
  expect(host.querySelectorAll('.notebook-list button[aria-pressed]').length).toBe(1);
  await expect.element(name).toHaveValue('Experiment 1');
  await page
    .getByRole('group', {name: 'Saved runs'})
    .getByText('Experiment 21', {exact: true})
    .click();
  await expect.element(name).toHaveValue('Experiment 21');
  await page.getByRole('button', {name: 'Previous runs'}).click();
  await expect.element(name).toHaveValue('Experiment 21');
});

test.each([
  2, 3
])('an uncontrolled draft survives when the contract count shrinks from %s', async contractCount => {
  const {show} = mountWorkbenchFixture();
  const onChange = vi.fn();
  const contracts: ContributorContract[] = Array.from({length: contractCount}, (_, index) => ({
    props: [{name: `threshold${index}`, type: 'number', optional: false}],
    outputs: []
  }));
  const display = (contracts: ContributorContract[]) =>
    show(createElement(ContributorInputs, {operator, contracts, onChange}));
  display(contracts);
  await page.getByRole('combobox', {name: 'Signature'}).selectOptions(String(contractCount - 1));
  const threshold = page.getByRole('spinbutton', {
    name: new RegExp(`threshold${contractCount - 1}`)
  });
  await threshold.fill('12');
  expect(onChange).toHaveBeenLastCalledWith(
    expect.objectContaining({values: {[`threshold${contractCount - 1}`]: 12}})
  );
  onChange.mockClear();
  display(contracts.slice(0, -1));
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent(`Signature ${contractCount} is unavailable.`);
  await expect.element(page.getByText(/"threshold\d": 12/)).toBeVisible();
  expect(onChange).not.toHaveBeenCalled();
  display(contracts);
  await expect.element(threshold).toHaveValue(12);
  display(contracts.slice(0, -1));
  await page.getByRole('button', {name: 'Replace with a blank draft'}).click();
  expect(onChange).toHaveBeenCalledExactlyOnceWith(
    expect.objectContaining({overload: 0, values: {}, missing: ['threshold0']})
  );
});

test('the catalog editor switches between a typed literal and a resource with the same text', async () => {
  const {show} = mountWorkbenchFixture();
  const onChange = vi.fn();
  show(
    createElement(ContributorInputs, {
      operator,
      onChange,
      contracts: [
        {
          props: [
            {name: 'power', type: '2 | GPUGraphDataView<"float32"> | false', optional: false}
          ],
          outputs: []
        }
      ]
    })
  );
  const power = page.getByRole('combobox', {name: /power/});
  await power.selectOptions('2');
  expect(onChange).toHaveBeenLastCalledWith(
    expect.objectContaining({values: {power: 2}, bindings: {}})
  );
  await power.selectOptions('false');
  expect(onChange).toHaveBeenLastCalledWith(
    expect.objectContaining({values: {power: false}, bindings: {}})
  );
  await power.selectOptions('binding');
  await page.getByRole('textbox', {name: 'power Resource binding'}).fill('2');
  expect(onChange).toHaveBeenLastCalledWith(
    expect.objectContaining({values: {}, bindings: {power: '2'}})
  );
});

test('snapshots are available only for a compatible scene and control contract', async () => {
  const {show} = mountWorkbenchFixture();
  const mode = {
    id: 'mode',
    label: 'Mode',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['Sum', 'Mean']
  };
  const frame = {picture: null, ready: true, values: {mode: 0}, onChange: vi.fn()};
  function showTools(options: string[], seed = scene.seed) {
    show(
      createElement(ContributorTools, {
        operator,
        scene: {...scene, seed},
        parameters: [{...mode, options}],
        frame
      })
    );
  }
  showTools(mode.options);
  await page.getByRole('button', {name: 'Save A'}).click();
  showTools([...mode.options]);
  await page.getByRole('button', {name: 'Restore A'}).click();
  expect(frame.onChange).toHaveBeenCalledExactlyOnceWith({mode: 0});

  showTools(['Mean', 'Sum']);
  await expect.element(page.getByRole('button', {name: 'Restore A'})).not.toBeInTheDocument();
  await page.getByRole('button', {name: 'Save A'}).click();
  showTools(['Mean', 'Sum'], scene.seed + 1);
  await expect.element(page.getByRole('button', {name: 'Restore A'})).not.toBeInTheDocument();
});

test('mobile Back releases live work, preserves snapshots and restores result focus', async () => {
  const {innerWidth, innerHeight} = window;
  onTestFinished(() => page.viewport(innerWidth, innerHeight));
  await page.viewport(620, 820);
  const {presentation, countActiveScenes} = makeLiveFixture([radius]);
  showDensityWorkbench(presentation);
  await page.getByRole('button', {name: 'Run example'}).click();
  await page.getByRole('button', {name: 'Save A'}).click();
  await expect.poll(countActiveScenes).toBe(1);
  (page.getByRole('button', {name: /Back to results/}).element() as HTMLElement).focus();
  await userEvent.keyboard('{Enter}');
  await expect.poll(countActiveScenes).toBe(0);
  expect(document.activeElement?.getAttribute('data-operator')).toBe(operator.exportName);
  await userEvent.keyboard('{Enter}');
  await expect.poll(countActiveScenes).toBe(1);
  await expect.element(page.getByRole('button', {name: 'Restore A'})).toBeEnabled();
  expect(document.activeElement).toBe(
    page.getByRole('heading', {name: 'Density fixture'}).element()
  );
  await page.getByRole('button', {name: 'Focus picture'}).click();
  await userEvent.keyboard('{Escape}');
  await expect.element(page.getByRole('button', {name: 'Focus picture'})).toBeVisible();
  await page.getByRole('button', {name: /Back to results/}).click();
  await expect.poll(countActiveScenes).toBe(0);
  await page.viewport(1100, 820);
  await expect.poll(countActiveScenes).toBe(1);
});

test('desktop flow navigation moves keyboard focus to the updated inspector', async () => {
  const {innerWidth, innerHeight} = window;
  onTestFinished(() => page.viewport(innerWidth, innerHeight));
  await page.viewport(1100, 820);
  const {host, show} = mountWorkbenchFixture();
  const depth = getGPUAnalysisOperator('GPUSplatDepth');
  if (!depth) throw new Error('Missing splat depth catalog fixture');
  show(createElement(ContributorWorkbench, {initialSelection: depth}));
  await page.getByText('port.expected → GPUSplatTSDFFusion.depthRaster').click();
  (page.getByRole('button', {name: /GPUSplatTSDFFusion/}).element() as HTMLElement).focus();
  await userEvent.keyboard('{Enter}');
  const inspector = host.querySelector('.catalog-detail');
  const heading = page.getByRole('heading', {name: 'GPUSplatTSDFFusion'});
  await expect.element(heading).toBeVisible();
  const element = heading.element();
  expect(document.activeElement).toBe(element);
  expect(element.matches(':focus-visible')).toBe(true);
  expect(getComputedStyle(element).outlineStyle).toBe('solid');
  expect(getComputedStyle(element).outlineWidth).toBe('2px');
  await userEvent.tab();
  expect(inspector?.contains(document.activeElement)).toBe(true);
});
