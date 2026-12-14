// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
'use client';

import * as React from 'react';
import {MapIcon} from '../map/toolbar';
import type {MapLayer} from './session';

export function Studio({
  title,
  width,
  children,
  onClose
}: {
  title: string;
  width: number;
  children: React.ReactNode;
  onClose: () => void;
}) {
  const ref = React.useRef<HTMLDialogElement>(null);
  React.useLayoutEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return (
    <dialog
      ref={ref}
      className="gis-studio"
      style={{width}}
      aria-label={title}
      onCancel={onClose}
      onKeyDown={event => event.stopPropagation()}
    >
      {children}
    </dialog>
  );
}

export type MapCommand = {
  label: string;
  group: string;
  action: () => void;
  keywords?: string;
  reason?: string;
};

export function QuickFind({
  commands,
  layer,
  rows,
  onLocate,
  onClose
}: {
  commands: readonly MapCommand[];
  layer?: MapLayer;
  rows: readonly number[];
  onLocate: (index: number) => void;
  onClose: () => void;
}) {
  const [search, setSearch] = React.useState('');
  const [index, setIndex] = React.useState(0);
  const list = React.useId();
  const query = search.trim().toLowerCase();
  const matches = commands.filter(item =>
    [item.label, item.group, item.keywords].some(value => value?.toLowerCase().includes(query))
  );
  const results = matches.filter(item => !item.reason);
  const unavailable = query && matches.find(item => item.reason);
  if (layer && query) {
    let featureCount = 0;
    for (const row of rows) {
      if (!layer.labels[row].toLowerCase().includes(query)) continue;
      results.push({
        group: 'Feature · ' + (row + 1),
        label: layer.labels[row],
        action: () => onLocate(row)
      });
      if (++featureCount === 20) break;
    }
  }
  const active = Math.min(index, results.length - 1);
  React.useLayoutEffect(() => {
    document.getElementById(list + active)?.scrollIntoView({block: 'nearest'});
  }, [list, active, query]);
  function run(command: MapCommand) {
    onClose();
    command.action();
  }
  return (
    <div className="gis-find">
      <div className="gis-line">
        <MapIcon name="search" size={20} />
        <input
          placeholder="Find tools, layers, fields or matching features"
          aria-label="Search the map workspace"
          role="combobox"
          aria-expanded="true"
          aria-controls={list}
          aria-activedescendant={active < 0 ? undefined : list + active}
          value={search}
          onChange={event => {
            setSearch(event.target.value);
            setIndex(0);
          }}
          onKeyDown={event => {
            if (!results.length || event.nativeEvent.isComposing) return;
            if (event.key === 'Enter') {
              event.preventDefault();
              run(results[active]);
            }
            if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
              event.preventDefault();
              setIndex(
                (active + (event.key === 'ArrowUp' ? -1 : 1) + results.length) % results.length
              );
            }
          }}
        />
        <button type="button" className="gis-action" aria-label="Close search" onClick={onClose}>
          <MapIcon name="close" />
        </button>
      </div>
      <div role="listbox" id={list} aria-label="Map actions and matches">
        {results.map((item, position) => (
          <div
            role="option"
            id={list + position}
            key={position}
            aria-selected={position === active}
            onClick={() => run(item)}
          >
            <span>{item.label}</span>
            <small>{item.group}</small>
          </div>
        ))}
      </div>
      {!results.length && (
        <p role="status">
          {unavailable ? (
            <>
              <strong>{unavailable.label}</strong> · {unavailable.reason}
            </>
          ) : (
            'No matches. Feature search follows the active filters.'
          )}
        </p>
      )}
      <footer>↑ ↓ to navigate · Enter to choose · Esc to close</footer>
    </div>
  );
}
