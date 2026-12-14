// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {getToolEngines, searchTools} from './tool-search';
import {MapIcon} from '../../map/toolbar';
import {processingTools, getToolIssue} from './registry';
import type {ToolEngine, ToolInput, ProcessingTool} from './types';

const GROUPS = [...new Set(processingTools.map(item => item.group))].sort();
const MARKS: Record<string, React.ComponentProps<typeof MapIcon>['name']> = {
  Geometry: 'polygon',
  Overlay: 'layers',
  'Spatial statistics': 'chart',
  'Fields and scores': 'filter',
  'Proximity and summaries': 'distance',
  Temporal: 'time',
  Movement: 'line',
  Network: 'line',
  'Point clouds': 'point',
  Raster: 'grid',
  Terrain: 'area',
  Hydrology: 'lasso',
  'Remote sensing': 'globe'
};
export function groupMark(group: string) {
  return MARKS[group] ?? 'point';
}

export function suggestedTools(input: ToolInput) {
  const {kind, layer} = input;
  const names = layer.keys;
  const preferred = names.includes('Elevation (m)')
    ? ['terrain-derivatives', 'drainage-network', 'band-math']
    : names.includes('Track')
      ? ['track-quality', 'track-paths', 'fleet-dwell']
      : names.includes('Classification')
        ? ['cloud-surfaces', 'cloud-heights', 'grid']
        : kind === 'point'
          ? ['density-surface', 'idw-surface', 'dbscan', 'hot-spot-map', 'join-areas', 'grid']
          : kind === 'line'
            ? ['network-disruption', 'network-route', 'network-junctions', 'measure', 'buffer']
            : kind === 'polygon'
              ? ['local-moran', 'getis-ord', 'suitability', 'measure', 'centers']
              : ['buffer', 'centers', 'extract'];
  return preferred
    .flatMap(id => processingTools.filter(tool => tool.id === id && !getToolIssue(tool, input)))
    .slice(0, 3);
}

export function ToolBrowser({
  input,
  pinned,
  selected,
  onSelect,
  onDiscover
}: {
  input?: ToolInput;
  pinned: string[];
  selected?: string;
  onSelect: (tool: ProcessingTool) => void;
  onDiscover: (query: string) => void;
}) {
  const [search, setSearch] = React.useState('');
  const [group, setGroup] = React.useState('All tools');
  const [ready, setReady] = React.useState(false);
  const [engine, setEngine] = React.useState<ToolEngine | ''>('');
  const list = React.useRef<HTMLDivElement>(null);
  const issues = React.useMemo(
    () =>
      new Map(
        processingTools.map(tool => [
          tool.id,
          input ? getToolIssue(tool, input) : 'Add a layer to begin.'
        ])
      ),
    [input]
  );
  const suggested = React.useMemo(() => (input ? suggestedTools(input) : []), [input]);
  const matches = React.useMemo(
    () =>
      searchTools(
        processingTools
          .filter(tool => !engine || getToolEngines(tool).includes(engine))
          .sort(
            (first, second) =>
              Number(pinned.includes(second.id)) - Number(pinned.includes(first.id)) ||
              Number(suggested.includes(second)) - Number(suggested.includes(first)) ||
              first.name.localeCompare(second.name)
          ),
        search
      ),
    [engine, search, pinned, suggested]
  );
  const compatible = matches.filter(tool => !issues.get(tool.id));
  const visible = ready
    ? compatible
    : [...compatible, ...matches.filter(tool => issues.get(tool.id))];
  const count = (name: string) => visible.filter(item => item.group === name).length;
  const inGroup = (tool: ProcessingTool) =>
    group === 'All tools' || (group === 'Pinned' ? pinned.includes(tool.id) : tool.group === group);
  const tools = visible.filter(inGroup);
  const compatibleCount = compatible.filter(inGroup).length;
  React.useEffect(() => {
    list.current?.scrollTo(0, 0);
  }, [group, search, engine, ready, input]);
  return (
    <div className="lab-directory">
      <nav aria-label="Tool categories">
        <span className="lab-caption">Collection</span>
        {['All tools', 'Pinned', ...GROUPS].map(name => (
          <button
            key={name}
            type="button"
            aria-pressed={group === name}
            onClick={() => setGroup(name)}
          >
            <MapIcon
              name={
                name === 'All tools' ? 'grid' : name === 'Pinned' ? 'bookmark' : groupMark(name)
              }
              size={16}
            />
            <span>{name}</span>
            <small>
              {name === 'All tools'
                ? visible.length
                : name === 'Pinned'
                  ? visible.filter(item => pinned.includes(item.id)).length
                  : count(name)}
            </small>
          </button>
        ))}
      </nav>
      <section className="lab-index">
        <div className="lab-search">
          <label>
            <MapIcon name="search" />
            <input
              value={search}
              type="search"
              aria-label="Search processing tools"
              placeholder="Find a tool or ask a question"
              onChange={event => {
                setSearch(event.target.value);
                setGroup('All tools');
              }}
              onKeyDown={event => {
                if (event.key === 'Enter' && tools[0]) onSelect(tools[0]);
              }}
            />
          </label>
          <div className="lab-row">
            <select
              aria-label="Tool category"
              className="lab-category"
              value={group}
              onChange={event => setGroup(event.target.value)}
            >
              {['All tools', 'Pinned', ...GROUPS].map(name => (
                <option key={name}>{name}</option>
              ))}
            </select>
            <select
              aria-label="Execution engine"
              value={engine}
              onChange={event => setEngine(event.currentTarget.value as ToolEngine | '')}
            >
              <option value="">All engines</option>
              <option>CPU</option>
              <option>WebGPU</option>
            </select>
            <label>
              <input
                type="checkbox"
                checked={ready}
                onChange={event => setReady(event.target.checked)}
              />{' '}
              Compatible ({compatibleCount})
            </label>
          </div>
          {ready && (
            <small className="lab-help">
              These tools fit your input. Some need additional settings.
            </small>
          )}
        </div>
        <div className="lab-items" ref={list}>
          <div className="lab-row lab-caption" role="status">
            {group} · {tools.length}
          </div>
          {tools.map(tool => (
            <button
              type="button"
              key={tool.id}
              data-tool={tool.id}
              aria-pressed={selected === tool.id}
              onClick={() => onSelect(tool)}
            >
              <span className="lab-row">
                <strong>{tool.name}</strong>
                {pinned.includes(tool.id) && <MapIcon name="bookmark" size={14} />}
              </span>
              <span>{tool.question}</span>
              <small data-available={!issues.get(tool.id)}>
                {tool.group} · {getToolEngines(tool).join(' / ')}
              </small>
              {issues.get(tool.id) && <small>{issues.get(tool.id)}</small>}
            </button>
          ))}
          {!tools.length && (
            <div className="lab-empty">
              {group === 'Pinned' && !pinned.length
                ? 'Pin a tool using its bookmark button.'
                : 'No tools match these filters.'}
              {ready && matches.some(inGroup) && (
                <button type="button" className="lab-button" onClick={() => setReady(false)}>
                  Show unavailable tools
                </button>
              )}
              <button
                className="lab-button"
                type="button"
                onClick={() => {
                  setReady(false);
                  setSearch('');
                  setGroup('All tools');
                  setEngine('');
                }}
              >
                Show all tools
              </button>
            </div>
          )}
        </div>
        <button type="button" className="lab-more" onClick={() => onDiscover(search)}>
          Explore the full catalog <MapIcon name="forward" />
        </button>
      </section>
    </div>
  );
}
