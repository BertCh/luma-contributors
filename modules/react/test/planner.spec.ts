// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAnalysisOperator,
  type GPUAnalysisOperatorIdentity
} from '@luma-contributors/analysis/catalog';
import {createElement, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, it, onTestFinished, vi} from 'vitest';
import {page, userEvent} from 'vitest/browser';
import {PipelinePlanner, type PipelinePlan} from '../src/planner';
import {MAX_PLAN_BYTES} from '../src/planner/plan';
import {ContributorInputs, ContributorInspector} from '../src/workbench';
import {makeContributorDraft, type ContributorContract} from '../src/workbench/draft';

const operator = {
  package: '@luma-contributors/analysis/gpu-network',
  exportName: 'GPUKShortestPaths'
} as const;
const initial: PipelinePlan = {
  version: 1,
  stages: [
    {
      operator,
      draft: {
        operator,
        overload: 0,
        values: {routeCount: 3},
        bindings: {topology: 'streets'},
        missing: []
      }
    }
  ]
};

function mount(width: number, dialog?: HTMLDialogElement) {
  const container = document.createElement('div');
  container.style.width = width + 'px';
  (dialog ?? document.body).append(container);
  if (dialog) {
    document.body.append(dialog);
    dialog.showModal();
  }
  const root = createRoot(container);
  onTestFinished(() => {
    root.unmount();
    container.remove();
    dialog?.remove();
  });
  return {root, container};
}

it('edits a controlled draft on a narrow screen and keeps duplicate stages independent', async () => {
  const {root, container} = mount(350);
  const changes: PipelinePlan[] = [];
  const loadContracts = vi.fn(async () => [
    {
      props: [
        {name: 'topology', type: 'GPUNetworkTopology', optional: false},
        {name: 'routeCount', type: 'number', optional: false}
      ],
      outputs: []
    }
  ]);
  function Host() {
    const [plan, setPlan] = useState(initial);
    return createElement(PipelinePlanner, {
      plan,
      loadContracts,
      bindingNames: ['streets', 'transit'],
      onPlanChange(next) {
        changes.push(next);
        setPlan(next);
      }
    });
  }
  root.render(createElement(Host));
  await page.getByRole('button', {name: 'Stage', exact: true}).click();
  const binding = page.getByLabelText(/topology/);
  await expect.element(binding).toHaveValue('streets');
  expect(changes).toHaveLength(0);
  await binding.fill('transit');
  await page.getByRole('button', {name: 'Duplicate'}).click();
  await page.getByRole('button', {name: 'Stage', exact: true}).click();
  await page.getByRole('spinbutton', {name: /routeCount/}).fill('5');
  const latest = changes.at(-1)!;
  expect(latest.stages.map(stage => stage.draft?.values['routeCount'])).toEqual([3, 5]);
  expect(latest.stages[1].draft?.bindings).toEqual({topology: 'transit'});
  expect(latest.stages[1].via).toBeUndefined();
  expect(initial.stages[0].draft?.bindings).toEqual({topology: 'streets'});
  expect(container.scrollWidth).toBe(container.clientWidth);
  await page.getByRole('button', {name: /Move up/}).click();
  expect(changes.at(-1)?.stages.map(stage => stage.draft?.values['routeCount'])).toEqual([5, 3]);
  expect(loadContracts).toHaveBeenCalledTimes(1);
});

it('offers an explicit qualified workbench action independently of inspection', async () => {
  const {root} = mount(670);
  const onNavigate = vi.fn();
  const onAddStage = vi.fn();
  root.render(
    createElement(ContributorInspector, {
      operator: getGPUAnalysisOperator(operator)!,
      onNavigate,
      onAddStage
    })
  );
  await page.getByRole('button', {name: /Add to pipeline/}).click();
  expect(onAddStage).toHaveBeenCalledExactlyOnceWith(operator);
  expect(onNavigate).not.toHaveBeenCalled();
});

it.each([
  2, 3
])('preserves an uncontrolled draft when %i signatures shrink on the same operator', async count => {
  const {root} = mount(350);
  const contracts = Array.from({length: count}, (_, index) => ({
    props: [{name: `input${index}`, type: 'string', optional: false}],
    outputs: []
  }));
  function Host() {
    const [available, setAvailable] = useState(contracts);
    return createElement(
      'div',
      null,
      createElement(
        'button',
        {onClick: () => setAvailable(available.slice(0, -1))},
        'Refresh signatures'
      ),
      createElement(ContributorInputs, {operator, contracts: available})
    );
  }
  root.render(createElement(Host));
  await page.getByRole('combobox', {name: 'Signature'}).selectOptions(String(count - 1));
  await page
    .getByRole('textbox', {name: new RegExp(`input${count - 1}`)})
    .fill('preserve this value');
  await page.getByRole('button', {name: 'Refresh signatures'}).click();
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent(`Signature ${count} is unavailable.`);
  await expect.element(page.getByText(/preserve this value/)).toBeVisible();
  await page.getByRole('button', {name: 'Replace with a blank draft'}).click();
  await expect.element(page.getByRole('textbox', {name: /input0/})).toHaveValue('');
  await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
});

it('keeps an imported draft intact when a signature lookup fails and is retried', async () => {
  const {root} = mount(350);
  const onPlanChange = vi.fn();
  const loadContracts = vi
    .fn()
    .mockRejectedValueOnce(new Error('Offline'))
    .mockResolvedValue([
      {
        props: [
          {name: 'topology', type: 'GPUNetworkTopology', optional: false},
          {name: 'routeCount', type: 'number', optional: false}
        ],
        outputs: []
      }
    ]);
  root.render(createElement(PipelinePlanner, {initialPlan: initial, loadContracts, onPlanChange}));
  await page.getByRole('button', {name: 'Stage', exact: true}).click();
  await page.getByRole('button', {name: 'Retry'}).click();
  await expect.element(page.getByLabelText(/topology/)).toHaveValue('streets');
  expect(onPlanChange).not.toHaveBeenCalled();
  await page.getByLabelText(/topology/).fill('roads');
  expect(onPlanChange.mock.calls.at(-1)?.[0].stages[0].draft).toMatchObject({
    values: {routeCount: 3},
    bindings: {topology: 'roads'}
  });
});

it.each([350, 1100])('moves keyboard focus within an open modal at %ipx', async width => {
  const dialog = document.createElement('dialog');
  const {root, container} = mount(width, dialog);
  root.render(createElement(PipelinePlanner));
  await page.getByRole('searchbox', {name: 'Search contributors'}).fill('GPUKShortestPaths');
  const choice = page
    .getByRole('region', {name: 'Contributor catalog'})
    .getByRole('button', {name: /GPUKShortestPaths/});
  await expect.element(choice).toBeVisible();
  (choice.element() as HTMLElement).focus();
  await userEvent.keyboard('{Enter}');

  const pipeline = page.getByRole('region', {name: 'Pipeline sequence'});
  const stage = pipeline.getByRole('button', {name: /GPUKShortestPaths/});
  await expect.element(stage).toBeVisible();
  expect(document.activeElement).toBe(stage.element());

  await userEvent.keyboard('{Enter}');
  const details = page.getByRole('region', {name: 'Stage details'});
  await expect.element(details.getByRole('heading', {name: 'GPUKShortestPaths'})).toBeVisible();
  expect(document.activeElement).toBe(details.element());
  await userEvent.tab();
  expect(document.activeElement).toBe(details.getByRole('button', {name: 'Duplicate'}).element());
  await userEvent.keyboard('{Escape}');
  await expect.element(stage).toBeVisible();
  expect(document.activeElement).toBe(stage.element());
  expect(dialog.open).toBe(true);

  await userEvent.tab();
  expect(document.activeElement).toBe(
    pipeline.getByRole('button', {name: 'Remove stage 1'}).element()
  );
  await userEvent.keyboard('{Enter}');
  const search = page.getByRole('searchbox', {name: 'Search contributors'});
  await expect.element(search).toBeVisible();
  expect(document.activeElement).toBe(search.element());
  expect(container.querySelector('.pp-node')).toBeNull();
});

it('rejects an oversized file before reading it or changing the current pipeline', async () => {
  const {root, container} = mount(350);
  const onPlanChange = vi.fn();
  const readText = vi.spyOn(Blob.prototype, 'text');
  onTestFinished(() => readText.mockRestore());
  root.render(createElement(PipelinePlanner, {initialPlan: initial, onPlanChange}));
  await expect.element(page.getByRole('button', {name: 'Import JSON'})).toBeVisible();
  const input = container.querySelector<HTMLInputElement>('input[type=file]')!;
  const selection = new DataTransfer();
  selection.items.add(new File([new Uint8Array(MAX_PLAN_BYTES + 1)], 'large.json'));
  input.files = selection.files;
  input.dispatchEvent(new Event('change', {bubbles: true}));
  const alert = page.getByRole('alert');
  await expect.element(alert).toBeVisible();
  expect(alert.element().textContent).toMatch(/^Pipeline plan exceeds 2 MiB\./);
  expect(readText).not.toHaveBeenCalled();
  expect(onPlanChange).not.toHaveBeenCalled();
  await expect.element(page.getByRole('button', {name: /GPUKShortestPaths/})).toBeVisible();
});

it('renders review pages on demand and serializes the current plan only on export', async () => {
  const {root, container} = mount(350);
  const initialPlan = {...initial, stages: Array.from({length: 13}, () => initial.stages[0])};
  const createUrl = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:planner-test');
  const download = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  onTestFinished(() => {
    createUrl.mockRestore();
    download.mockRestore();
  });
  root.render(createElement(PipelinePlanner, {initialPlan}));
  const summary = page.getByText(/Review plan ·/);
  await expect.element(summary).toBeVisible();
  expect(container.querySelector('.pp-review button')).toBeNull();
  expect(createUrl).not.toHaveBeenCalled();
  await summary.click();
  const next = page.getByRole('button', {name: 'Next review page'});
  await expect.element(next).toBeEnabled();
  await next.click();
  await expect.element(page.getByText('Page 2 of 2')).toBeVisible();
  expect(container.querySelector('.pp-review')?.textContent).toContain('13 · topology ← streets');
  expect(container.querySelector('.pp-review')?.textContent).not.toContain(
    '1 · topology ← streets'
  );
  await summary.click();
  await expect.poll(() => container.querySelector('.pp-review button')).toBeNull();
  await page.getByRole('button', {name: 'Export JSON'}).click();
  expect(download).toHaveBeenCalledOnce();
  expect(createUrl).toHaveBeenCalledOnce();
  const blob = createUrl.mock.calls[0][0];
  expect(blob).toBeInstanceOf(Blob);
  expect(JSON.parse(await (blob as Blob).text())).toEqual(initialPlan);
});

it('repairs catalog literal bindings in place and exports typed values', async () => {
  const {root} = mount(350);
  const onPlanChange = vi.fn();
  const operator = {
    package: '@luma-contributors/analysis/raster-analysis',
    exportName: 'GPURasterOccupancyFrontiers'
  } as const;
  const contracts = [
    {
      props: [
        {name: 'connectivity', type: '4 | 8', optional: false},
        {name: 'enabled', type: 'true', optional: false},
        {name: 'grid', type: 'GPURasterMetadata', optional: false},
        {name: 'input', type: 'GPURasterBufferBand<"uint32" | "sint32">', optional: false},
        {name: 'power', type: '2 | GPUGraphDataView<"float32" | "uint32">', optional: true}
      ],
      outputs: []
    }
  ];
  const catalogDraft = makeContributorDraft(operator, contracts[0], 0, {
    connectivity: '4',
    grid: 'survey',
    input: 'map'
  });
  // Model a saved draft from before the shared constructor recognized typed choices.
  const legacyDraft = {
    ...catalogDraft,
    values: {},
    bindings: {...catalogDraft.bindings, connectivity: '4'}
  };
  root.render(
    createElement(PipelinePlanner, {
      initialPlan: {...initial, stages: [{operator, draft: legacyDraft}]},
      onPlanChange,
      loadContracts: () => contracts
    })
  );
  await page.getByRole('button', {name: 'Stage', exact: true}).click();
  await expect.element(page.getByText('Saved binding “4” needs a new selection.')).toBeVisible();
  expect(onPlanChange).not.toHaveBeenCalled();
  const connectivity = page.getByRole('combobox', {name: /connectivity/});
  await expect.element(connectivity.getByRole('option', {name: '7'})).not.toBeInTheDocument();
  await connectivity.selectOptions(connectivity.getByRole('option', {name: '8', exact: true}));
  const enabled = page.getByRole('combobox', {name: /enabled/});
  await enabled.selectOptions(enabled.getByRole('option', {name: 'true', exact: true}));
  expect(onPlanChange.mock.calls.at(-1)?.[0].stages[0].draft).toMatchObject({
    values: {connectivity: 8, enabled: true},
    bindings: {grid: 'survey', input: 'map'},
    missing: []
  });
  await page.getByText('Optional inputs · 1').click();
  const power = page.getByRole('combobox', {name: 'power'});
  await power.selectOptions(power.getByRole('option', {name: 'Resource binding'}));
  await page.getByRole('textbox', {name: 'power Resource binding'}).fill('raster');
  expect(onPlanChange.mock.calls.at(-1)?.[0].stages[0].draft.bindings['power']).toBe('raster');
  await power.selectOptions(power.getByRole('option', {name: '2', exact: true}));
  expect(onPlanChange.mock.calls.at(-1)?.[0].stages[0].draft).toMatchObject({
    values: {connectivity: 8, enabled: true, power: 2},
    bindings: {grid: 'survey', input: 'map'}
  });
  await page.getByText('View draft JSON').click();
  await expect.element(page.getByText(/"connectivity": 8/)).toBeVisible();
});

it('removes only the old route inputs after switching a generated merged signature in either direction', async () => {
  const {root} = mount(350);
  const {default: inventory} = await import(
    '../../../website/src/catalog/generated/inventory.json?raw'
  );
  const operator = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'addBuildingTessellationRecipe'
  } as const;
  const {
    symbols
  }: {symbols: {importPath: string; symbol: string; overloads?: ContributorContract[]}[]} =
    JSON.parse(inventory);
  const contracts = symbols.find(
    entry => entry.importPath === operator.package && entry.symbol === operator.exportName
  )?.overloads;
  if (!contracts) throw new Error('Missing building tessellation overloads.');
  const overload = contracts.findIndex(contract => contract.mode?.values.length === 2);
  if (overload < 0) throw new Error('Missing the merged building tessellation signature.');
  const values = {buildingCount: 2, sampleSpacing: 1, sampleCapacity: 10, vertexTolerance: 0.1};
  const bindings = {segments: 'segments', segmentBuildingIds: 'ids', enclosure: 'outline'};
  const onPlanChange = vi.fn<(plan: PipelinePlan) => void>();
  root.render(
    createElement(PipelinePlanner, {
      initialPlan: {
        version: 1,
        stages: [
          {
            operator,
            draft: {
              operator,
              overload,
              values: {...values, mode: 'reference'},
              bindings: {...bindings, capacity: 'reference-capacity'},
              missing: []
            }
          }
        ]
      },
      loadContracts: () => contracts,
      onPlanChange
    })
  );
  await page.getByRole('button', {name: 'Stage', exact: true}).click();
  const mode = page.getByRole('combobox', {name: /^mode(?: \*)?$/});
  await mode.selectOptions(mode.getByRole('option', {name: '"local"', exact: true}));
  const unused = page.getByRole('region', {name: 'Inputs from another signature'});
  await expect.element(unused.getByText('"reference-capacity"')).toBeVisible();
  expect(onPlanChange.mock.lastCall?.[0].stages[0].draft?.bindings['capacity']).toBe(
    'reference-capacity'
  );
  await unused.getByRole('button', {name: 'Remove capacity', exact: true}).click();
  expect(onPlanChange.mock.lastCall?.[0].stages[0].draft).toEqual({
    operator,
    overload,
    values: {...values, mode: 'local'},
    bindings,
    missing: ['candidateRadius']
  });
  await page.getByRole('spinbutton', {name: /candidateRadius/}).fill('5');
  await page.getByText(/Optional inputs ·/).click();
  await page.getByRole('textbox', {name: /^parameters$/}).fill('local-parameters');
  await page.getByRole('spinbutton', {name: /^maximumGridVisits$/}).fill('16');
  await mode.selectOptions(mode.getByRole('option', {name: '"reference"', exact: true}));
  await expect.element(unused.getByText('"local-parameters"')).toBeVisible();
  await expect.element(unused.getByText('16', {exact: true})).toBeVisible();
  await unused.getByRole('button', {name: 'Remove parameters', exact: true}).click();
  await unused.getByRole('button', {name: 'Remove maximumGridVisits', exact: true}).click();
  await expect.element(unused).not.toBeInTheDocument();
  expect(onPlanChange.mock.lastCall?.[0].stages[0].draft).toEqual({
    operator,
    overload,
    values: {...values, mode: 'reference', candidateRadius: 5},
    bindings,
    missing: ['capacity']
  });
});

it('keeps a controlled plan without a change handler inspectable and read-only', async () => {
  const {root} = mount(350);
  const depth = {
    package: '@luma-contributors/analysis/splat-analysis',
    exportName: 'GPUSplatDepth'
  } as const;
  const fusion = {...depth, exportName: 'GPUSplatTSDFFusion'};
  const plan: PipelinePlan = {
    version: 1,
    stages: [
      {
        operator: depth,
        draft: {
          operator: depth,
          overload: 0,
          values: {minimumAlpha: 0.5},
          bindings: {},
          missing: []
        }
      },
      {
        operator: fusion,
        via: {output: 'port.expected', input: 'depthRaster'},
        draft: {
          operator: fusion,
          overload: 0,
          values: {depthKind: 'camera-z'},
          bindings: {depthRaster: 'survey'},
          missing: []
        }
      }
    ]
  };
  const onInspect = vi.fn();
  const loadContracts = (operator: GPUAnalysisOperatorIdentity): ContributorContract[] =>
    operator.exportName === depth.exportName
      ? [{props: [{name: 'minimumAlpha', type: 'number', optional: false}], outputs: []}]
      : [
          {
            props: [
              {name: 'depthKind', type: '"camera-z" | "ray-distance"', optional: false},
              {name: 'depthRaster', type: 'GPURasterMetadata', optional: false},
              {name: 'maximumIterations', type: '4 | 8', optional: true}
            ],
            outputs: []
          }
        ];
  root.render(createElement(PipelinePlanner, {plan, onInspect, loadContracts}));
  await expect.element(page.getByRole('button', {name: 'Import JSON'})).toBeDisabled();
  await expect.element(page.getByRole('button', {name: 'Export JSON'})).toBeEnabled();
  const sequence = page.getByRole('region', {name: 'Pipeline sequence'});
  await expect.element(sequence.getByRole('button', {name: 'Remove stage 1'})).toBeDisabled();
  await sequence.getByRole('button', {name: /GPUSplatDepth/}).click();
  await expect.element(page.getByRole('button', {name: /Move down$/})).toBeDisabled();
  const minimumAlpha = page.getByRole('spinbutton', {name: /minimumAlpha/});
  await expect.element(minimumAlpha).toHaveAttribute('readonly');
  await expect.element(minimumAlpha).toHaveValue(0.5);
  await page.getByRole('button', {name: 'Pipeline (2)'}).click();
  await sequence.getByRole('button', {name: /GPUSplatTSDFFusion/}).click();
  await expect.element(page.getByRole('button', {name: /Move up$/})).toBeDisabled();
  await expect.element(page.getByRole('button', {name: 'Duplicate'})).toBeDisabled();
  await expect.element(page.getByRole('combobox', {name: 'Incoming connection'})).toBeDisabled();
  await expect.element(page.getByRole('combobox', {name: /depthKind/})).toBeDisabled();
  await expect
    .element(page.getByRole('textbox', {name: /depthRaster/}))
    .toHaveAttribute('readonly');
  await page.getByRole('button', {name: /Inspect/}).click();
  expect(onInspect).toHaveBeenCalledExactlyOnceWith(fusion);
  await page.getByRole('button', {name: 'Catalog', exact: true}).click();
  const search = page.getByRole('searchbox', {name: 'Search contributors'});
  await expect.element(search).toBeEnabled();
  await page.getByRole('button', {name: 'All', exact: true}).click();
  await search.fill('GPUSplatDepth');
  await expect
    .element(
      page
        .getByRole('region', {name: 'Contributor catalog'})
        .getByRole('button', {name: /^splat-analysis GPUSplatDepth(?:\s|$)/})
    )
    .toBeDisabled();
});

it.each([
  {
    count: 128,
    stage: {operator},
    limit: '128 stages',
    error: 'Pipeline plan can contain up to 128 stages.'
  },
  {
    count: 1,
    stage: {operator, draft: {...initial.stages[0].draft!, bindings: {topology: 'x'.repeat(4097)}}},
    limit: '4096 characters',
    error: 'Draft names and text can contain up to 4096 characters.'
  }
])('keeps the controlled plan usable after an external append exceeds $limit', async ({
  count,
  stage,
  error
}) => {
  const {root} = mount(350);
  function Host() {
    const [plan, setPlan] = useState<PipelinePlan>({
      ...initial,
      stages: Array.from({length: count}, () => initial.stages[0])
    });
    return createElement(
      'div',
      null,
      createElement(
        'button',
        {onClick: () => setPlan(previous => ({...previous, stages: [...previous.stages, stage]}))},
        'Append from catalog'
      ),
      createElement(PipelinePlanner, {plan, onPlanChange: setPlan})
    );
  }
  root.render(createElement(Host));
  await page.getByRole('button', {name: 'Append from catalog'}).click();
  await expect
    .element(page.getByRole('alert'))
    .toHaveTextContent(`${error} Showing the last valid plan.`);
  await expect.element(page.getByRole('button', {name: 'Export JSON'})).toBeEnabled();
  await expect.element(page.getByRole('button', {name: `Pipeline (${count})`})).toBeVisible();
  await page.getByRole('button', {name: `Remove stage ${count}`, exact: true}).click();
  await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
  await expect.element(page.getByRole('button', {name: `Pipeline (${count - 1})`})).toBeVisible();
});
