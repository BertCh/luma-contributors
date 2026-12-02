// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, test} from 'vitest';
import {getBindAction} from '../../../src/computation-views/hosts/mount-lens';
import {
  FORMULA_CARD_VIEW,
  buildFormulaCardModel,
  renderFormulaCard
} from '../../../src/computation-views/views/formula-card';
import {findViewNodes, viewNodeToHtml} from '../../../src/computation-views/view-node';
import {makeContext, makeCapture} from '../fixtures/v4-record';

describe('FormulaCard', () => {
  test('prioritizes the bound node and fades intermediate steps before parameters', () => {
    const context = makeContext({
      bindings: {node: 'compiled:finish', entity: 1},
      options: {formula: 'other', fadeStep: 3}
    });
    const formula = context.record.refs.formulas[0];
    context.record.refs.formulas = [
      {
        ...formula,
        tex: `${formula.tex}+\\term{middle}{m}`,
        symbols: [...formula.symbols, {id: 'middle', role: 'intermediate'}]
      },
      {...formula, id: 'other'}
    ];
    context.record.captures!.replays = [
      makeCapture({id: 'middle', name: 'middle', resource: undefined, provenance: 'gpu-replay'})
    ];
    const model = buildFormulaCardModel(context);
    expect(model.formulaId).toBe('double');
    expect(model.fadedSymbolIds).toEqual(['output', 'middle', 'factor']);
    const complete = buildFormulaCardModel({...context, options: {fadeStep: 0}});
    expect(FORMULA_CARD_VIEW.describe(complete, context).provenance).toBe('replay');
    expect(
      buildFormulaCardModel({...context, bindings: {}, options: {formula: 'other'}}).formulaId
    ).toBe('other');
  });
  test('selects a formula and explains a missing closed form', () => {
    const context = makeContext();
    expect(FORMULA_CARD_VIEW.satisfies(context)).toEqual({ok: true});
    expect(buildFormulaCardModel(context)).toMatchObject({
      formulaId: 'double',
      entity: 1,
      workedTex:
        '\\term{output}{4}=\\term{factor}{\\left(2\\right)}\\term{input}{\\left(2\\right)}',
      nodes: [{id: 'compiled:finish', label: 'Double'}]
    });
    expect(FORMULA_CARD_VIEW.satisfies({...context, options: {formula: 'none'}})).toMatchObject({
      ok: false,
      reason: expect.stringContaining('no formula ref')
    });
    context.record.refs.formulas = [];
    expect(FORMULA_CARD_VIEW.satisfies(context)).toMatchObject({ok: false});
  });
  test('fades output, intermediate, parameter, then input; describes substituted outputs', () => {
    const context = makeContext();
    const model = buildFormulaCardModel(context);
    expect(FORMULA_CARD_VIEW.describe(model, context).keyNumber).toEqual({label: 'y', value: 4});
    expect(FORMULA_CARD_VIEW.describe(model, context).provenance).toBe('readback');
    const faded = buildFormulaCardModel({...context, options: {fadeStep: 2}});
    expect(faded.fadedSymbolIds).toEqual(['output', 'factor']);
    expect(faded.workedTex).toContain('\\htmlClass{lens-formula-placeholder}{y\\;?}');
    expect(faded.workedTex).toContain('\\term{input}{\\left(2\\right)}');
    expect(FORMULA_CARD_VIEW.describe(faded, context).keyNumber).toEqual({
      label: 'bound symbols',
      value: '3/5'
    });
    const unpinned = buildFormulaCardModel({...context, bindings: {}});
    expect(unpinned.workedTex).toBeUndefined();
    expect(FORMULA_CARD_VIEW.describe(unpinned, context).provenance).toBe('metadata');
    expect(buildFormulaCardModel({...context, options: {fadeStep: -1}}).fadeStep).toBe(0);
  });
  test('renders deterministic provenance, navigation and host TeX; exposes twin payloads', () => {
    const context = makeContext();
    const model = buildFormulaCardModel(context);
    const html = viewNodeToHtml(renderFormulaCard(model, context));
    expect(html).toContain('lens-view lens-formula-card');
    expect(html).toContain('curated formula');
    expect(html).toContain('data-provenance="derived"');
    expect(html).toContain('data-action="bind" data-axis="node" data-key="compiled:finish"');
    expect(html).toContain('lens-symbol-chip--unknown');
    expect(html).toContain('lens-symbol-chip--unbound');
    expect(html).not.toContain('<td></td>');
    expect(html).toBe(viewNodeToHtml(renderFormulaCard(model, context)));
    expect(FORMULA_CARD_VIEW.formula!(model, context)).toMatchObject({
      ascii: 'y = a x',
      derivation: 'curated'
    });
    expect(FORMULA_CARD_VIEW.receipt!(model, context)?.rows[2]).toEqual([
      'y',
      'output',
      'output',
      '4',
      'readback'
    ]);
    expect(
      viewNodeToHtml(
        renderFormulaCard(model, {...context, renderTeX: () => '<math>host math</math>'})
      )
    ).toContain('<math>host math</math>');
  });
});

function makeValidCountContext() {
  const context = makeContext({bindings: {entity: 0}});
  const {record} = context;
  const [graph] = record.graphs;
  const [, writer] = graph.nodes;
  record.graphs = [
    {
      ...graph,
      nodes: [{...writer, id: 'sum', reads: [], writes: ['counts'], bindings: undefined}],
      edges: [],
      resources: [{id: 'counts', kind: 'buffer', bytes: 4, ownership: 'imported'}]
    }
  ];
  record.refs.formulas = [
    {
      ...record.refs.formulas[0],
      tex: '\\term{n}{n}',
      ascii: 'n',
      symbols: [{id: 'n', role: 'output', binding: 'capture:validCount'}]
    }
  ];
  record.captures!.snapshots = [
    makeCapture({
      id: 'valid-count',
      name: 'validCount',
      role: 'output',
      resource: 'counts',
      afterNode: 'sum',
      iteration: undefined,
      values: [7]
    })
  ];
  return context;
}

function getSymbolChipActions(tree: ReturnType<typeof renderFormulaCard>) {
  return findViewNodes(
    tree,
    node =>
      node.attributes['class'] === 'lens-symbol-chip lens-symbol-chip--bound' &&
      node.attributes['data-action'] === 'bind'
  ).map(node =>
    getBindAction({
      getAttribute: name => (node.attributes[name] == null ? null : String(node.attributes[name]))
    })
  );
}

describe('FormulaCard output capture bindings', () => {
  test('scopes the linked writer and value to the bound graph and frame', () => {
    const context = makeValidCountContext();
    const {record} = context;
    record.graphs = [...record.graphs, {...record.graphs[0], id: 'other'}];
    const [capture] = record.captures!.snapshots;
    record.captures!.snapshots = [
      capture,
      {...capture, id: 'other-static', graph: 'other', values: [15]},
      {...capture, id: 'other-later', graph: 'other', iteration: 2, values: [21]}
    ];
    record.captures!.replays = [
      {
        ...capture,
        id: 'other-replay',
        graph: 'other',
        iteration: 1,
        provenance: 'gpu-replay',
        values: [9]
      }
    ];

    const unbound = buildFormulaCardModel(context);
    expect(unbound.symbols[0].binding).toMatchObject({status: 'unknown'});
    expect(unbound.symbols[0].value).toBeUndefined();

    const bound = {...context, bindings: {node: 'other:sum', entity: 0, iteration: 1}};
    const model = buildFormulaCardModel(bound);
    expect(model.symbols[0]).toMatchObject({
      value: 9,
      provenance: 'replay',
      binding: {status: 'bound', target: 'counts', nodeIds: ['other:sum']}
    });
    expect(model.workedTex).toBe('\\term{n}{9}');
    expect(getSymbolChipActions(renderFormulaCard(model, bound))).toEqual([
      {type: 'bind', axis: 'node', value: 'other:sum'}
    ]);
  });

  test('uses the explicitly named output even when an input matches the symbol ID', () => {
    const context = makeValidCountContext();
    const [capture] = context.record.captures!.snapshots;
    context.record.captures!.snapshots = [
      {...capture, id: 'input-symbol', name: 'n', role: 'input', values: [91]},
      {...capture, id: 'input-capture', role: 'input', values: [92]},
      capture
    ];
    const model = buildFormulaCardModel(context);
    expect(model.symbols[0]).toMatchObject({
      value: 7,
      provenance: 'readback',
      binding: {status: 'bound', target: 'counts', nodeIds: ['compiled:sum']}
    });
    expect(model.workedTex).toBe('\\term{n}{7}');
  });

  test('links the observed writer when multiple nodes write the captured resource', () => {
    const context = makeValidCountContext();
    const [graph] = context.record.graphs;
    const [sum] = graph.nodes;
    graph.nodes = [{...sum, id: 'clear', formula: undefined}, sum];
    const model = buildFormulaCardModel(context);
    expect(model.symbols[0]).toMatchObject({
      value: 7,
      binding: {status: 'bound', target: 'counts', nodeIds: ['compiled:sum']}
    });
    expect(getSymbolChipActions(renderFormulaCard(model, context))).toEqual([
      {type: 'bind', axis: 'node', value: 'compiled:sum'}
    ]);
  });

  test('keeps the value and observed node for a capture without a resource', () => {
    const context = makeValidCountContext();
    const [capture] = context.record.captures!.snapshots;
    context.record.captures!.snapshots = [];
    context.record.captures!.replays = [
      {...capture, resource: undefined, iteration: 2, provenance: 'gpu-replay'}
    ];
    const model = buildFormulaCardModel(context);
    expect(model.symbols[0]).toMatchObject({
      value: 7,
      provenance: 'replay',
      binding: {status: 'bound', nodeIds: ['compiled:sum']}
    });
    expect(model.workedTex).toBe('\\term{n}{7}');
    expect(getSymbolChipActions(renderFormulaCard(model, context))).toEqual([
      {type: 'bind', axis: 'node', value: 'compiled:sum'}
    ]);
  });
});

describe('FormulaCard pack formulas', () => {
  test('an operator declared formula: none disables the rung with the pack reason', () => {
    const context = makeContext({
      bindings: {},
      options: {op: 'GPUIterativeThing'},
      packs: [
        {
          id: 'test-pack',
          formulas: {GPUIterativeThing: {formula: 'none', reason: 'iterative solver'}}
        }
      ]
    });
    expect(FORMULA_CARD_VIEW.satisfies(context)).toEqual({
      ok: false,
      reason: 'no closed-form formula: iterative solver (see the iterations rung)'
    });
  });
});
