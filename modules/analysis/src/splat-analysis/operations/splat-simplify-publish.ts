// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatSimplifyOutput} from './gpu-splat-simplify';
import type {GPUSplatScene} from './splat-scene';
import {SPLAT_SIMPLIFY_LAYOUT_WGSL} from './splat-simplify-fit';
import {SPLAT_SIMPLIFY_OPERATION} from './splat-simplify-keys';

const ROUTE_WORDS = 3;

/** Writes the deterministic compact prefix and rewrites the full optional source map. @internal */
export function getSplatSimplifyPublishNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    scene: GPUSplatScene;
    output: GPUSplatSimplifyOutput;
    maximumOutputRows: number;
    sortedRows: GraphDataView<'uint32'>;
    sortedHighKeys: GraphDataView<'uint32'>;
    starts: GraphDataView<'uint32'>;
    ranks: GraphDataView<'uint32'>;
    fit: GraphDataView<'uint32'>;
    offsets: GraphDataView<'uint32'>;
    maskedKey: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    scene,
    output,
    maximumOutputRows,
    sortedRows,
    sortedHighKeys,
    starts,
    ranks,
    fit,
    offsets,
    maskedKey
  } = props;
  const {outputRows} = output;
  if (maximumOutputRows === 0) {
    return outputRows
      ? [
          createFillNode(graph, {
            id: `${id}-clear-source-map`,
            operation: SPLAT_SIMPLIFY_OPERATION,
            view: outputRows,
            type: 'u32',
            value: '0xffffffffu'
          })
        ]
      : [];
  }
  const routes = createTransientView(
    graph,
    `${id}-publication-routes`,
    'uint32',
    maximumOutputRows * ROUTE_WORDS
  );
  const declarations =
    SPLAT_SIMPLIFY_LAYOUT_WGSL +
    `
    const ROUTE_WORDS: u32 = ${ROUTE_WORDS}u;
    const MISSING: u32 = 0xffffffffu;`;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-route-output`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('sortedHighKeys', sortedHighKeys),
        getWGSLKernelBinding('starts', starts),
        getWGSLKernelBinding('ranks', ranks),
        getWGSLKernelBinding('fit', fit),
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('routes', routes, 'read_write'),
        ...(outputRows ? [getWGSLKernelBinding('outputRows', outputRows, 'read_write')] : [])
      ],
      invocationCount: sortedRows.length,
      constants: {MASKED_KEY: maskedKey, OUTPUT_CAPACITY: maximumOutputRows},
      declarations: declarations + 'override MASKED_KEY: u32; override OUTPUT_CAPACITY: u32;',
      body: /* wgsl */ `
        let sourceRow = sortedRows[sortedRowsOffset + index];
        var outputRow = MISSING;
        if (sortedHighKeys[sortedHighKeysOffset + index] < MASKED_KEY) {
          let group = ranks[ranksOffset + index] - 1u;
          let segment = startsOffset + 1u + 2u * group;
          let first = starts[segment];
          let merged = fit[fitOffset + group * FIT_WORDS + FIT_DECISION] == ACCEPT_MERGE;
          let destination = offsets[offsetsOffset + select(index, first, merged)];
          if (destination < OUTPUT_CAPACITY) {
            outputRow = destination;
            if (!merged || index == first) {
              let route = routesOffset + ROUTE_WORDS * destination;
              routes[route] = sourceRow;
              routes[route + 1u] = select(MISSING, group, merged);
              routes[route + 2u] = select(1u, starts[segment + 2u] - first, merged);
            }
          }
        }
        ${outputRows ? 'outputRows[outputRowsOffset + sourceRow] = outputRow;' : ''}`
    })
  ];
  const baseBindings = [
    getWGSLKernelBinding('routes', routes),
    getWGSLKernelBinding('fit', fit),
    getWGSLKernelBinding('count', output.status.count)
  ];
  const readRoute = /* wgsl */ `
    if (index >= count[countOffset]) { return; }
    let route = routesOffset + index * ROUTE_WORDS;
    let sourceRow = routes[route];
    let group = routes[route + 1u];
    let merged = group != MISSING;`;

  const publish = (
    variant: string,
    columns: readonly {
      name: string;
      source: GraphDataView;
      target: GraphDataView;
      words: number;
      fitField: string;
    }[],
    metadata = false
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-publish-${variant}`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        ...baseBindings,
        ...columns.flatMap(({name, source, target}): WGSLKernelBinding[] => [
          {name: `input${name}`, view: source, type: 'u32', access: 'read'},
          {name: `output${name}`, view: target, type: 'u32', access: 'read_write'}
        ]),
        ...(metadata
          ? [
              getWGSLKernelBinding('sourceCounts', output.sourceCounts, 'read_write'),
              getWGSLKernelBinding('rowStatus', output.rowStatus, 'read_write')
            ]
          : [])
      ],
      invocationCount: maximumOutputRows,
      declarations,
      body: /* wgsl */ `
      ${readRoute}
      ${metadata ? 'sourceCounts[sourceCountsOffset + index] = routes[route + 2u];' : ''}
      if (merged) {
        let fitRow = fitOffset + group * FIT_WORDS;
        ${metadata ? 'rowStatus[rowStatusOffset + index] = fit[fitRow + FIT_FLAGS];' : ''}
        ${columns
          .map(({name, words, fitField}) =>
            Array.from({length: words}, (_, word) => {
              const value =
                name === 'Semantic'
                  ? 'inputSemantic[inputSemanticOffset + fit[fitRow + FIT_HEAVIEST]]'
                  : `fit[fitRow + ${fitField} + ${word}u]`;
              return `output${name}[output${name}Offset + ${words}u * index + ${word}u] = ${value};`;
            }).join('\n')
          )
          .join('\n')}
      } else {
        ${metadata ? 'rowStatus[rowStatusOffset + index] = 0u;' : ''}
        ${columns
          .map(({name, words}) =>
            Array.from(
              {length: words},
              (_, word) =>
                `output${name}[output${name}Offset + ${words}u * index + ${word}u] = input${name}[input${name}Offset + ${words}u * sourceRow + ${word}u];`
            ).join('\n')
          )
          .join('\n')}
      }`
    });

  nodes.push(
    publish('position-scale', [
      {
        name: 'Position',
        source: scene.positions,
        target: output.positions,
        words: 3,
        fitField: '0u'
      },
      {name: 'Scale', source: scene.scales, target: output.scales, words: 3, fitField: '3u'}
    ]),
    publish('rotation-opacity', [
      {
        name: 'Rotation',
        source: scene.rotations,
        target: output.rotations,
        words: 4,
        fitField: '6u'
      },
      {
        name: 'Opacity',
        source: scene.opacities,
        target: output.opacities,
        words: 1,
        fitField: '10u'
      }
    ]),
    publish(
      'metadata',
      scene.semanticIds && output.semanticIds
        ? [
            {
              name: 'Semantic',
              source: scene.semanticIds,
              target: output.semanticIds,
              words: 1,
              fitField: 'FIT_HEAVIEST'
            }
          ]
        : [],
      true
    )
  );
  if (scene.colors && output.colors) {
    nodes.push(
      publish('color', [
        {
          name: 'Color',
          source: scene.colors,
          target: output.colors,
          words: scene.colors.format === 'unorm8x4' ? 1 : 4,
          fitField: 'FIT_COLOR'
        }
      ])
    );
  }
  return nodes;
}
