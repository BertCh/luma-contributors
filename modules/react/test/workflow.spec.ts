// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, Fragment, StrictMode, useRef, useState, type ComponentProps} from 'react';
import {createRoot} from 'react-dom/client';
import {flushSync} from 'react-dom';
import {expect, test, onTestFinished, vi} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {parseMapFeatures} from '../src/map/features';
import {useMapWorkspace, type MapWorkspace} from '../src/workspace/controller';
import {WorkflowBuilder} from '../src/workspace/processing/workflow';
import {emptyWorkflow, getWorkflowLayerBindings} from '../src/workspace/processing/workflow-model';
import {saveMapProject} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS} from '../src/workspace/session';

test('the workflow canvas runs a branch, publishes the two selected outputs together and undoes once', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'display:flex;width:1100px;height:660px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const sites = {
    name: 'Readings',
    features: parseMapFeatures('lon,lat,name,value\n0,0,Delta,1\n1,1,Bay,2\n2,2,Lake,3')
  };
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(WorkflowBuilder, {
      workspace,
      saved: workspace.processing.workflow,
      onSave: workflow => workspace.setProcessing(state => ({...state, workflow})),
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  flushSync(() => root.render(createElement(StrictMode, null, createElement(Host))));
  flushSync(() => workspace.updateFilters({spatial: new Set([0, 2])}));
  const button = (label: string) =>
    Array.from(host.querySelectorAll('button')).find(
      item => item.textContent === label || item.getAttribute('aria-label') === label
    )!;
  const click = (label: string) => flushSync(() => button(label).click());
  const preset = host.querySelector<HTMLSelectElement>('[aria-label="Workflow preset"]')!;
  preset.value = Array.from(preset.options).find(
    option => option.text === 'Rank and standardize'
  )!.value;
  flushSync(() => preset.dispatchEvent(new Event('change', {bubbles: true})));
  expect(workspace!.processing.workflow?.steps).toHaveLength(3);
  expect(host.querySelectorAll('.flow-node')).toHaveLength(4);
  click('Duplicate');
  expect(workspace!.processing.workflow?.steps).toHaveLength(4);
  click('Undo workflow edit');
  expect(workspace!.processing.workflow?.steps).toHaveLength(3);
  expect(button('Publish outputs')).toBeUndefined();
  click('Run workflow');
  await vi.waitFor(() => expect(workspace!.layers).toHaveLength(3), {timeout: 10000});
  expect(workspace!.layers.map(item => item.count)).toEqual([2, 2, 3]);
  expect(workspace!.current?.name).toBe('Standardized value');
  expect(button('Run workflow').disabled).toBe(false);
  flushSync(() => workspace.undo());
  expect(workspace!.layers).toHaveLength(1);
  expect(workspace!.rows).toEqual([0, 2]);
  host.style.width = '340px';
  click('Tools');
  expect(host.querySelector<HTMLElement>('.flow-palette')!.offsetWidth).toBeGreaterThan(0);
  expect(host.querySelector<HTMLElement>('.flow-board')!.offsetWidth).toBe(0);
  expect(host.scrollWidth).toBe(host.clientWidth);
  click('Canvas');
  expect(host.querySelector<HTMLElement>('.flow-board')!.offsetWidth).toBeGreaterThan(0);
  expect(host.scrollWidth).toBe(host.clientWidth);
}, 20000);

test('project undo and redo replace the workflow and reset its local edit history', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const sites = {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,reading\n0,0,1\n1,1,2\n2,2,3')
  };
  const first = emptyWorkflow('Project A model');
  const second = emptyWorkflow('Project B model');
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites]);
    return createElement(WorkflowBuilder, {
      workspace,
      saved: workspace.processing.workflow ?? first,
      onSave: workflow => workspace.setProcessing(state => ({...state, workflow})),
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  flushSync(() => root.render(createElement(StrictMode, null, createElement(Host))));
  flushSync(() => workspace.setProcessing(state => ({...state, workflow: first})));
  const name = page.getByRole('textbox', {name: 'Workflow name'});
  expect((name.element() as HTMLInputElement).value).toBe(first.name);
  const project = saveMapProject(
    {
      layers: [createLayer({...sites, name: 'Project B sites'}, 'second')],
      active: 'second',
      filters: DEFAULT_FILTERS,
      selected: null,
      processing: {...workspace!.processing, workflow: second}
    },
    {
      camera: {longitude: 0, latitude: 0, zoom: 2},
      basemap: 'Paper',
      showLabels: false,
      showGrid: false,
      comparison: '',
      split: 0.5
    }
  );
  flushSync(() => workspace.restoreProject(project));
  expect((name.element() as HTMLInputElement).value).toBe(second.name);
  await name.fill('Edited project B model');
  flushSync(() => workspace.updateFilters({spatial: new Set([0, 2])}));
  expect((name.element() as HTMLInputElement).value).toBe('Edited project B model');
  const undoEdit = page.getByRole('button', {name: 'Undo workflow edit'});
  await expect.element(undoEdit).toBeEnabled();
  // Undo the project replacement while the builder stays mounted.
  flushSync(() => workspace.undo());
  expect((name.element() as HTMLInputElement).value).toBe(first.name);
  await expect.element(undoEdit).toBeDisabled();
  await expect.element(page.getByRole('button', {name: 'Redo workflow edit'})).toBeDisabled();
  await name.fill('Edited project A model');
  expect(workspace!.processing.workflow?.name).toBe('Edited project A model');
  flushSync(() => workspace.redo());
  expect((name.element() as HTMLInputElement).value).toBe('Edited project B model');
  expect(workspace!.processing.workflow?.name).toBe('Edited project B model');
  await expect.element(undoEdit).toBeDisabled();
});

test('compact keyboard navigation focuses the active pane and exposes self with duplicate names', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'display:flex;width:360px;height:660px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const sites = {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,reading\n0,0,1\n1,1,2\n2,2,3')
  };
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites, sites]);
    return createElement(WorkflowBuilder, {
      workspace,
      saved: workspace.processing.workflow,
      onSave: workflow => workspace.setProcessing(state => ({...state, workflow})),
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  flushSync(() => root.render(createElement(StrictMode, null, createElement(Host))));
  const canvas = page.getByRole('button', {name: 'Canvas', exact: true});
  const tools = page.getByRole('button', {name: 'Tools', exact: true});
  const search = page.getByRole('searchbox', {name: 'Search workflow tools'});
  await activateByKeyboard(tools.element());
  expect(document.activeElement).toBe(search.element());
  await userEvent.type(search.element(), 'Nearest feature');
  await activateByKeyboard(
    page.getByRole('button', {name: 'Nearest feature', exact: true}).element()
  );
  const inspector = page.getByRole('group', {name: 'Step settings'});
  expect(document.activeElement).toBe(inspector.element());
  const self = page.getByRole('combobox', {name: 'Search layer'});
  expect((self.element() as HTMLSelectElement).selectedOptions[0].text).toBe(
    'This input · matching rows'
  );
  expect(workspace!.processing.workflow?.steps[0].values['target']).toBe('self');
  const engine = page.getByRole('combobox', {name: 'Engine', exact: true});
  expect((engine.element() as HTMLSelectElement).value).toBe('');
  await engine.selectOptions('CPU');
  expect(workspace!.processing.workflow?.steps[0].engine).toBe('CPU');
  (page.getByRole('textbox', {name: 'Output name'}).element() as HTMLInputElement).focus();
  await userEvent.keyboard('{End} revised');
  expect(workspace!.processing.workflow?.steps[0].name).toBe('Nearest feature revised');
  await activateByKeyboard(canvas.element());
  const node = host.querySelector('.flow-node[aria-pressed="true"]')!;
  expect(document.activeElement).toBe(node);
  await userEvent.keyboard('{Enter}');
  expect(document.activeElement).toBe(inspector.element());
  await activateByKeyboard(canvas.element());
  expect(document.activeElement).toBe(node);
});

test('compact Canvas returns focus to the active input after the last named consumer is removed', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'display:flex;width:360px;height:660px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const features = parseMapFeatures('lon,lat,reading\n0,0,1\n1,1,2');
  const layers = [
    {name: 'Active sites', features},
    {name: 'Reference sites', features}
  ];
  const saved = {
    ...emptyWorkflow('Named input'),
    steps: [
      {
        id: 'step-1',
        toolId: 'extract',
        name: 'Named extraction',
        source: 'layer:Reference sites',
        values: {},
        keep: true
      }
    ]
  };
  function Host() {
    const workspace = useMapWorkspace(layers);
    return createElement(WorkflowBuilder, {workspace, saved, onPublish: workspace.addLayers});
  }
  flushSync(() => root.render(createElement(Host)));
  const selected = host.querySelector('.flow-node[aria-pressed="true"]')!;
  await activateByKeyboard(selected);
  await activateByKeyboard(page.getByRole('button', {name: 'Remove step'}).element());
  expect(document.activeElement).toBe(page.getByRole('group', {name: 'Input settings'}).element());
  await activateByKeyboard(page.getByRole('button', {name: 'Canvas', exact: true}).element());
  const active = host.querySelector('.flow-node[data-input="true"]')!;
  expect(host.querySelectorAll('.flow-node')).toHaveLength(1);
  expect(active.getAttribute('aria-pressed')).toBe('true');
  expect(document.activeElement).toBe(active);
});

test.each([
  'nearest',
  'merge-layers'
])('the editor publishes %s against the explicitly selected same-name layer', async toolId => {
  const host = document.createElement('div');
  host.style.cssText = 'display:flex;width:1100px;height:660px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const layers = [
    {name: 'Sites', features: parseMapFeatures('lon,lat,reading\n0,0,1\n1,1,2\n2,2,3')},
    {name: 'Sites', features: parseMapFeatures('lon,lat,reading\n40,10,7\n41,11,8')}
  ];
  let workspace: MapWorkspace;
  let sourceId: string;
  let targetId: string;
  function Host() {
    workspace = useMapWorkspace(layers);
    const initial = useRef<ComponentProps<typeof WorkflowBuilder>['initial']>(undefined);
    if (!initial.current) {
      sourceId = workspace.current!.id;
      targetId = workspace.layers.find(layer => layer.id !== sourceId)!.id;
      initial.current = {toolId, engine: 'CPU', values: {target: targetId}};
    }
    return createElement(WorkflowBuilder, {
      workspace,
      initial: initial.current,
      saved: workspace.processing.workflow,
      onSave: workflow => workspace.setProcessing(state => ({...state, workflow})),
      onPublish: workspace.addLayers
    });
  }
  flushSync(() => root.render(createElement(Host)));
  await page.getByRole('button', {name: 'Run workflow', exact: true}).click();
  await vi.waitFor(() => expect(workspace!.processing.history).toHaveLength(1), {timeout: 10000});
  expect(workspace!.processing.history[0]).toMatchObject({
    layerId: sourceId!,
    values: {target: targetId!}
  });
  const result = workspace!.current!;
  if (toolId === 'nearest')
    expect(result.features[0].properties['nearestMeters']).toBeGreaterThan(1_000_000);
  else
    expect(result.features.map(feature => feature.properties['reading'])).toEqual([
      '1',
      '2',
      '3',
      '7',
      '8'
    ]);
}, 15000);

test('Add to model leaves reopened duplicate-name bindings unresolved', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'display:flex;width:1100px;height:660px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const layers = [
    {name: 'Sites', features: parseMapFeatures('lon,lat,reading\n0,0,1\n1,1,2')},
    {name: 'Sites', features: parseMapFeatures('lon,lat,reading\n40,10,7\n41,11,8')}
  ];
  const original = {
    ...emptyWorkflow('Reopened model'),
    steps: [
      {
        id: 'step-1',
        toolId: 'merge-layers',
        name: 'Saved merge',
        keep: true,
        source: 'session-layer:1:Sites',
        values: {target: 'session-layer:2:Sites'}
      }
    ]
  };
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace(layers);
    const [initial, setInitial] = useState<ComponentProps<typeof WorkflowBuilder>['initial']>();
    return createElement(
      Fragment,
      null,
      createElement(
        'button',
        {
          type: 'button',
          onClick: () =>
            setInitial({
              toolId: 'merge-layers',
              engine: 'CPU',
              values: {
                target: workspace.layers.find(layer => layer.id !== workspace.current?.id)!.id
              }
            })
        },
        'Add to model'
      ),
      createElement(WorkflowBuilder, {
        workspace,
        initial,
        saved: workspace.processing.workflow,
        onSave: workflow => workspace.setProcessing(state => ({...state, workflow})),
        onPublish: workspace.addLayers
      })
    );
  }
  flushSync(() => root.render(createElement(Host)));
  const file = host.querySelector<HTMLInputElement>('input[aria-label="Open workflow file"]')!;
  const upload = new DataTransfer();
  upload.items.add(
    new File([JSON.stringify(original)], 'saved.workflow.json', {type: 'application/json'})
  );
  file.files = upload.files;
  flushSync(() => file.dispatchEvent(new Event('change', {bubbles: true})));
  await vi.waitFor(() => expect(workspace!.processing.workflow?.name).toBe(original.name));

  await page.getByRole('button', {name: 'Add to model', exact: true}).click();
  const model = workspace!.processing.workflow!;
  expect(model.steps).toHaveLength(2);
  expect(model.steps[0]).toEqual(original.steps[0]);
  const bindings = getWorkflowLayerBindings(model)!;
  expect(bindings.has(original.steps[0].source)).toBe(false);
  expect(bindings.has(original.steps[0].values.target)).toBe(false);
  expect(bindings.has(String(model.steps[1].values['target']))).toBe(true);

  await page.getByRole('button', {name: 'Run workflow', exact: true}).click();
  await vi.waitFor(() =>
    expect(page.getByRole('alert').element().textContent).toMatch(
      /Choose a unique replacement for Sites/
    )
  );
  expect(workspace!.layers).toHaveLength(2);
});

async function activateByKeyboard(element: Element) {
  (element as HTMLElement).focus();
  await userEvent.keyboard('{Enter}');
}
