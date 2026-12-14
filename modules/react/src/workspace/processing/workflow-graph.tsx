// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {MapIcon} from '../../map/toolbar';
import {getResultEngine} from './registry';
import type {ProcessingTool, ToolInput} from './types';
import {
  getStepInputs,
  getStepTool,
  getWorkflowLayerName,
  isWorkflowLayerReference,
  type WorkflowDocument,
  type WorkflowResults
} from './workflow-model';

type Node = {
  id: string;
  title: string;
  caption: string;
  detail: string;
  parents: string[];
  number: number;
  keep?: boolean;
};
type PlacedNode = Node & {x: number; y: number};
const WIDTH = 178;
const HEIGHT = 92;
const GAP = 42;
const COLUMN = WIDTH + 26;
const ROW = HEIGHT + GAP;

function layout(nodes: Node[]) {
  const levels = new Map<string, number>();
  const rows: Node[][] = [];
  for (const node of nodes) {
    const level = Math.max(-1, ...node.parents.map(parent => levels.get(parent) ?? -1)) + 1;
    levels.set(node.id, level);
    rows[level] ??= [];
    rows[level].push(node);
  }
  const columns = Math.max(...rows.map(row => row.length));
  const width = columns * COLUMN + 24;
  const positions = new Map<string, PlacedNode>();
  for (const [level, row] of rows.entries()) {
    for (const [column, node] of row.entries()) {
      positions.set(node.id, {
        ...node,
        x: (width - row.length * COLUMN) / 2 + column * COLUMN + 13,
        y: level * ROW
      });
    }
  }
  return {positions, width, height: ROW * rows.length - GAP};
}

function connection(from: PlacedNode, to: PlacedNode, index: number) {
  const start = from.x + WIDTH / 2;
  const end = to.x + (WIDTH * (index + 1)) / (to.parents.length + 1);
  const top = from.y + HEIGHT;
  const bottom = to.y;
  const margin = GAP / 2;
  if (bottom - top <= GAP) {
    return `M${start},${top} C${start},${top + margin + 7} ${end},${bottom - margin - 7} ${end},${bottom}`;
  }
  // Route skip links outside intermediate nodes rather than through their buttons.
  const rail = 6 + (index % 3) * 5;
  return `M${start} ${top} v8 q0 8 -8 8 H${rail + 8} q-8 0 -8 8 V${bottom - 32} q0 8 8 8 H${end - 8} q8 0 8 8 V${bottom}`;
}

export function WorkflowGraph({
  model,
  project,
  tools,
  selected,
  running,
  results,
  choose
}: {
  model: WorkflowDocument;
  project: ToolInput;
  tools: readonly ProcessingTool[];
  selected: string;
  running?: string;
  results: WorkflowResults;
  choose: (id: string) => void;
}) {
  const [zoom, setZoom] = React.useState(1);
  const active = React.useRef<HTMLButtonElement>(null);
  const nodes: Node[] = model.steps.map((step, index) => {
    const tool = getStepTool(step, tools);
    const output = results.get(step.id);
    const engine = getResultEngine(output?.layer);
    return {
      id: step.id,
      parents: getStepInputs(step, tool),
      title: step.name.trim() || tool.name,
      caption: tool.name,
      detail: output
        ? [
            engine,
            output.layer.count.toLocaleString() + ' rows',
            output.milliseconds.toFixed(0) + ' ms'
          ]
            .filter(Boolean)
            .join(' · ')
        : running === step.id
          ? 'Running…'
          : (step.engine ?? (tool.engines?.CPU && tool.engines.WebGPU ? 'Automatic' : tool.engine)),
      number: index + 1,
      keep: step.keep
    };
  });
  const sources = new Set([
    'active',
    ...nodes.flatMap(node => node.parents.filter(isWorkflowLayerReference))
  ]);
  const inputs: Node[] = [...sources].map(id => {
    const layer = id === 'active' ? project.layer : project.layers.find(item => item.id === id);
    const count = id === 'active' ? project.rows.length : layer?.count;
    return {
      id,
      parents: [],
      number: 0,
      title: layer?.name ?? getWorkflowLayerName(id),
      caption: id === 'active' ? 'Active selection' : 'Full layer',
      detail:
        count === undefined
          ? 'Missing layer'
          : count.toLocaleString() + ' rows · ' + (id === 'active' ? project.kind : layer?.kind)
    };
  });
  const {positions, width, height} = layout([...inputs, ...nodes]);
  React.useLayoutEffect(() => {
    active.current?.scrollIntoView({block: 'nearest', inline: 'nearest'});
  }, [selected, zoom]);
  return (
    <div className="flow-board">
      <div className="flow-scale">
        <button
          type="button"
          aria-label="Zoom out workflow"
          disabled={zoom <= 0.5}
          onClick={() => setZoom(zoom - 0.125)}
        >
          <MapIcon name="minus" size={14} />
        </button>
        <button type="button" aria-label="Reset workflow zoom" onClick={() => setZoom(1)}>
          {Math.round(zoom * 100)}%
        </button>
        <button
          type="button"
          aria-label="Zoom in workflow"
          disabled={zoom >= 1.5}
          onClick={() => setZoom(zoom + 0.125)}
        >
          <MapIcon name="plus" size={14} />
        </button>
      </div>
      <div className="flow-scroll">
        <div className="flow-extent" style={{width: width * zoom, height: height * zoom}}>
          <div className="flow-canvas" style={{width, height, transform: 'scale(' + zoom + ')'}}>
            <svg width={width} height={height} aria-hidden="true">
              {[...positions.values()].map(to =>
                to.parents.map((parent, index) => {
                  const from = positions.get(parent)!;
                  const focused = to.id === selected || from.id === selected;
                  return (
                    <g key={to.id + '-' + parent} data-active={focused}>
                      <path d={connection(from, to, index)} />
                      <circle r={3} cx={from.x + WIDTH / 2} cy={from.y + HEIGHT} />
                      <circle
                        r={3}
                        cx={to.x + (WIDTH * (index + 1)) / (to.parents.length + 1)}
                        cy={to.y}
                      />
                    </g>
                  );
                })
              )}
            </svg>
            {[...positions.values()].map(node => (
              <button
                type="button"
                key={node.id}
                ref={selected === node.id ? active : undefined}
                className="flow-node"
                aria-pressed={selected === node.id}
                data-input={!node.number}
                data-ready={results.has(node.id)}
                data-running={running === node.id}
                style={{left: node.x, top: node.y, width: WIDTH, height: HEIGHT}}
                title={[node.caption, node.title, node.detail].join(' · ')}
                onClick={() => choose(node.id)}
              >
                <span>
                  <b>{node.number || <MapIcon name="layers" size={13} />}</b>
                  <small>{node.caption}</small>
                </span>
                <strong>{node.title}</strong>
                <span>
                  <small>{node.detail}</small>
                  {node.keep && <em>Keep</em>}
                </span>
              </button>
            ))}
          </div>
        </div>
        {!nodes.length && (
          <div className="flow-empty">Choose a tool to connect the first step.</div>
        )}
      </div>
    </div>
  );
}
