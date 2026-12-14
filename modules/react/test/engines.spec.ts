// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {useMapWorkspace, type MapWorkspace} from '../src/workspace/controller';
import {useAnalysisChat} from '../src/workspace/processing/assistant';
import {ToolEngineField} from '../src/workspace/processing/fields';
import {acquireSharedDevice} from '../src/workspace/processing/gpu/device';
import {ProcessingLab, type LabSettings} from '../src/workspace/processing/lab';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {getWorkflowLayerBindings} from '../src/workspace/processing/workflow-model';
import {createLayer, type MapDataset} from '../src/workspace/session';

const sites: MapDataset = {
  name: 'Sites',
  features: [0, 1, 2].map(value => ({
    type: 'Feature',
    properties: {name: 'Site ' + value},
    geometry: {type: 'Point', coordinates: [value, 0]}
  }))
};

function mount() {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  return {host, root};
}

test('the Toolbox preserves inputs on unrelated visibility changes and applies repeated launch requests', () => {
  const {host, root} = mount();
  let workspace: MapWorkspace;
  function Host({initial}: {initial: LabSettings}) {
    workspace = useMapWorkspace([sites, {...sites, name: 'Other layer'}]);
    const chat = useAnalysisChat();
    return createElement(ProcessingLab, {
      workspace,
      chat,
      initial,
      onDock() {},
      onClose() {},
      onImport() {},
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  function render(initial: LabSettings) {
    flushSync(() => root.render(createElement(Host, {initial})));
  }
  const distance = () => host.querySelector<HTMLInputElement>('[aria-label="Distance (m)"]');
  render({toolId: 'buffer', values: {meters: 250}});
  expect(distance()?.value).toBe('250');
  flushSync(() => workspace.toggleLayer(workspace.layers[1].id));
  expect(distance()?.value).toBe('250');
  const history = [...host.querySelectorAll('button')].find(
    button => button.textContent === 'History'
  );
  expect(history).toBeDefined();
  flushSync(() => history?.click());
  expect(history?.getAttribute('aria-pressed')).toBe('true');
  render({toolId: 'buffer', values: {meters: 500}});
  expect(history?.getAttribute('aria-pressed')).toBe('false');
  expect(distance()?.value).toBe('500');
});

test('the engine selector exposes the selected implementation difference', () => {
  const {host, root} = mount();
  const change = vi.fn();
  const native = processingTools.find(tool => tool.id === 'extract')!;
  const existing = native.engines?.CPU ?? {run: native.run};
  const tool = {
    ...native,
    engines: {CPU: existing, WebGPU: {...existing, difference: 'Positions use float32.'}}
  };
  flushSync(() =>
    root.render(createElement(ToolEngineField, {tool, engine: 'WebGPU', onChange: change}))
  );
  const selector = host.querySelector('select')!;
  expect(host.textContent).toContain('Positions use float32.');
  expect(selector.value).toBe('WebGPU');
  selector.value = 'CPU';
  flushSync(() => selector.dispatchEvent(new Event('change', {bubbles: true})));
  expect(change).toHaveBeenCalledWith('CPU');
});

test('Add to model retains the selected layer ID when primary names are duplicated', async () => {
  const {host, root} = mount();
  const initial: LabSettings = {toolId: 'extract', browserLayerId: '2'};
  let workspace: MapWorkspace;
  function Host() {
    workspace = useMapWorkspace([sites, sites]);
    const chat = useAnalysisChat(workspace.projectGeneration);
    return createElement(ProcessingLab, {
      workspace,
      chat,
      initial,
      onDock() {},
      onClose() {},
      onImport() {},
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  flushSync(() => root.render(createElement(Host)));
  const add = [...host.querySelectorAll('button')].find(
    button => button.textContent?.trim() === 'Add to model'
  );
  expect(add?.disabled).toBe(false);
  flushSync(() => add?.click());
  await vi.waitFor(() => {
    const model = workspace.processing.workflow;
    expect(model?.steps).toHaveLength(1);
    expect(getWorkflowLayerBindings(model!)?.get(model!.steps[0].source)).toBe('2');
  });
});

test('the processing worker keeps original row indices in CPU results', async () => {
  const post = vi.spyOn(Worker.prototype, 'postMessage');
  const terminate = vi.spyOn(Worker.prototype, 'terminate');
  onTestFinished(() => {
    post.mockRestore();
    terminate.mockRestore();
  });
  const layer = createLayer(sites, 'sites');
  const tool = processingTools.find(item => item.id === 'nearest')!;
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [2, 0],
    values: {target: layer.id},
    engine: 'CPU' as const
  };
  const result = await runTool(tool, {...input, signal: new AbortController().signal});
  expect(post).toHaveBeenCalledWith({
    id: 'nearest',
    input: expect.objectContaining({
      rows: [2, 0],
      projected: true,
      layer: expect.objectContaining({features: [layer.features[2], layer.features[0]]})
    })
  });
  expect(terminate.mock.contexts).toContain(post.mock.contexts[0]);
  expect(result.features.map(feature => feature.properties['nearestIndex'])).toEqual([0, 2]);
  expect(result.features.map(feature => feature.properties['nearestLabel'])).toEqual([
    'Site 0',
    'Site 2'
  ]);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  const controller = new AbortController();
  const pending = runTool(tool, {...input, signal: controller.signal});
  expect(post).toHaveBeenCalledTimes(2);
  controller.abort();
  await expect(pending).rejects.toMatchObject({name: 'AbortError'});
  expect(terminate.mock.contexts).toContain(post.mock.contexts[1]);
});

test('the Toolbox registers WebMCP on opt-in and can save a confirmed workflow', async () => {
  const {host, root} = mount();
  const descriptor = Object.getOwnPropertyDescriptor(document, 'modelContext');
  type BrowserTool = {name: string; execute: (args: object) => Promise<unknown>};
  const registered = new Map<string, BrowserTool>();
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  Object.defineProperty(document, 'modelContext', {
    configurable: true,
    value: {
      registerTool(tool: BrowserTool, {signal}: {signal: AbortSignal}) {
        registered.set(tool.name, tool);
        signal.addEventListener('abort', () => registered.delete(tool.name), {once: true});
      }
    }
  });
  onTestFinished(() => {
    confirm.mockRestore();
    if (descriptor) Object.defineProperty(document, 'modelContext', descriptor);
    else Reflect.deleteProperty(document, 'modelContext');
  });
  const initial: LabSettings = {toolId: 'extract'};
  let workspace: MapWorkspace;
  function Host({enabled}: {enabled: boolean}) {
    workspace = useMapWorkspace([sites]);
    const chat = useAnalysisChat(workspace.projectGeneration);
    return createElement(ProcessingLab, {
      workspace,
      initial,
      chat: {...chat, webMcpEnabled: enabled},
      onDock() {},
      onClose() {},
      onImport() {},
      onPublish: datasets => workspace.addLayers(datasets)
    });
  }
  flushSync(() => root.render(createElement(Host, {enabled: false})));
  expect(host.querySelector('.gis-lab')).toBeTruthy();
  expect(registered.size).toBe(0);
  flushSync(() => root.render(createElement(Host, {enabled: true})));
  await vi.waitFor(() => expect(registered.has('run_analysis_pipeline')).toBe(true));
  const run = registered.get('run_analysis_pipeline')!;
  await expect(
    run.execute({
      steps: [{toolId: 'extract', engine: 'CPU'}],
      name: 'Confirmed Toolbox workflow',
      save: true
    })
  ).resolves.toMatchObject({workflowSaved: true, steps: [{toolId: 'extract', engine: 'CPU'}]});
  await vi.waitFor(() =>
    expect(workspace.processing.workflow?.name).toBe('Confirmed Toolbox workflow')
  );
  expect(confirm).toHaveBeenCalledTimes(2);
  flushSync(() => root.render(createElement(Host, {enabled: false})));
  await vi.waitFor(() => expect(registered.size).toBe(0));
});

test('WebGPU distance counting includes the 998-meter pair, self matches and multipart unions', async () => {
  const lease = await acquireSharedDevice();
  try {
    const tool = processingTools.find(item => item.id === 'count-within-distance')!;
    const points = createLayer(
      {
        name: 'Boundary points',
        features: [
          [0, 0],
          [0.00893199910583217, 0.0008797251267183468],
          [0.03, 0]
        ].map(coordinates => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates},
          properties: {}
        }))
      },
      'boundary'
    );
    const origins = createLayer(
      {
        name: 'Multipart origins',
        features: [
          {
            type: 'Feature',
            geometry: {
              type: 'MultiPoint',
              coordinates: [
                [179.999, 0],
                [179.9999, 0]
              ]
            },
            properties: {}
          }
        ]
      },
      'origins'
    );
    const targets = createLayer(
      {
        name: 'Antimeridian targets',
        features: [
          [-179.999, 0],
          [179.9995, 0],
          [179.9995, 0],
          [0, 0]
        ].map(coordinates => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates},
          properties: {}
        }))
      },
      'targets'
    );
    const jobs: (Pick<ToolRun, 'layer' | 'layers' | 'rows' | 'values'> & {expected: number[]})[] = [
      {layer: points, rows: [1, 0], layers: [points], values: {meters: 1000}, expected: [2, 2]},
      {
        layer: origins,
        rows: [0],
        layers: [origins, targets],
        values: {meters: 300, target: targets.id},
        expected: [3]
      }
    ];
    for (const {expected, ...job} of jobs) {
      const input = {...job, kind: job.layer.kind, signal: new AbortController().signal};
      const cpu = await runTool(tool, {...input, engine: 'CPU'});
      const gpu = await runTool(tool, {...input, engine: 'WebGPU', device: lease.device});
      expect(cpu.features.map(feature => feature.properties['count'])).toEqual(expected);
      expect(gpu.features).toEqual(cpu.features);
      expect(gpu.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
    }
  } finally {
    lease.release();
  }
}, 20_000);

test('owned WebGPU leases share initialization, recover after loss and expire once idle', async () => {
  const [first, second] = await Promise.all([acquireSharedDevice(), acquireSharedDevice()]);
  expect(first.device).toBe(second.device);
  first.release();
  first.release();
  expect(second.device.isLost).toBe(false);
  second.device.destroy();
  await second.device.lost;
  second.release();

  const replacement = await acquireSharedDevice();
  expect(replacement.device).not.toBe(second.device);
  expect(replacement.device.isLost).toBe(false);
  replacement.release();
  await vi.waitFor(() => expect(replacement.device.isLost).toBe(true), {timeout: 4000});
}, 12000);
