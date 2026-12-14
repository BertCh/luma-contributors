// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import './attribute-table.css';

export type AttributeTableProps = {
  columns: readonly {
    key: string;
    label: string;
    values: ArrayLike<number>;
    format?: (value: number) => string;
  }[];
  rows: readonly number[];
  selected: number | null;
  onSelect: (row: number | null) => void;
  rowLabel?: (row: number) => string;
  rowHeader?: string;
};

type Sort = {key: string; direction: 'ascending' | 'descending'};

const PAGE_SIZE = 25;
const PAGE_ICONS = {
  First: 'M5 3v10 M12 3l-5 5 5 5',
  Previous: 'M10 3L5 8l5 5',
  Next: 'M6 3l5 5-5 5',
  Last: 'M11 3v10 M4 3l5 5-5 5'
};

function defaultLabel(row: number) {
  return String(row + 1);
}

function compareValues(left: number, right: number, direction: Sort['direction']) {
  if (!Number.isFinite(left)) return Number.isFinite(right) ? 1 : 0;
  if (!Number.isFinite(right)) return -1;
  return direction === 'ascending' ? left - right : right - left;
}

function PageButton({
  action,
  disabled,
  onClick
}: {
  action: keyof typeof PAGE_ICONS;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-label={`${action} page`}
      title={`${action} page`}
      disabled={disabled}
      onClick={onClick}
    >
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path d={PAGE_ICONS[action]} />
      </svg>
    </button>
  );
}

export function AttributeTable({
  columns,
  rows,
  selected,
  onSelect,
  rowLabel = defaultLabel,
  rowHeader = 'Row'
}: AttributeTableProps) {
  const [search, setSearch] = React.useState('');
  const [sort, setSort] = React.useState<Sort | null>(null);
  const [pageIndex, setPageIndex] = React.useState(0);
  const [focusedRow, setFocusedRow] = React.useState<number | null>(null);
  const viewport = React.useRef<HTMLDivElement>(null);
  const body = React.useRef<HTMLTableSectionElement>(null);
  const pendingFocus = React.useRef<number | null>(null);
  const query = search.trim().toLowerCase();
  const sortValues = columns.find(column => column.key === sort?.key)?.values;

  const matches = React.useMemo(() => {
    if (!query) return rows;
    if (/^#\d+$/.test(query)) return rows.filter(row => defaultLabel(row) === query.slice(1));
    return rows.filter(
      row => rowLabel(row).toLowerCase().includes(query) || defaultLabel(row).includes(query)
    );
  }, [query, rows, rowLabel]);

  const ordered = React.useMemo(() => {
    if (!sort || !sortValues) return matches;
    return [...matches].sort((left, right) =>
      compareValues(sortValues[left], sortValues[right], sort.direction)
    );
  }, [matches, sort, sortValues]);

  const {selectedIndex, outsideFilter} = React.useMemo(() => {
    const index = selected === null ? -1 : ordered.indexOf(selected);
    return {
      selectedIndex: index,
      outsideFilter:
        selected !== null && index < 0 && (matches === rows || !rows.includes(selected))
    };
  }, [ordered, selected, matches, rows]);
  const lastPage = Math.max(0, Math.ceil(ordered.length / PAGE_SIZE) - 1);
  const page = Math.min(pageIndex, lastPage);
  const start = page * PAGE_SIZE;
  const visible = ordered.slice(start, start + PAGE_SIZE);
  const selectedPage = Math.floor(selectedIndex / PAGE_SIZE);
  const tabStop =
    focusedRow !== null && visible.includes(focusedRow)
      ? focusedRow
      : selectedPage === page
        ? selected
        : visible[0];

  function revealRow(row: HTMLTableRowElement | null | undefined) {
    const container = viewport.current;
    if (!container || !row) return;
    const headerHeight = body.current?.offsetTop ?? 0;
    const top = row.offsetTop - headerHeight;
    const bottom = row.offsetTop + row.offsetHeight - container.clientHeight;
    if (top < container.scrollTop) container.scrollTop = top;
    else if (bottom > container.scrollTop) container.scrollTop = bottom;
  }

  function focusRow(offset: number) {
    const row = body.current?.rows[offset];
    row?.querySelector('button')?.focus({preventScroll: true});
    revealRow(row);
  }

  React.useLayoutEffect(() => {
    const container = viewport.current;
    if (!container || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      const tableBody = body.current;
      revealRow(
        tableBody?.querySelector('tr:focus-within') ??
          tableBody?.querySelector('tr[data-selected=true]')
      );
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, []);

  React.useLayoutEffect(() => {
    setPageIndex(current => Math.min(current, lastPage));
  }, [lastPage]);

  React.useLayoutEffect(() => {
    if (selectedPage >= 0) setPageIndex(selectedPage);
  }, [selected, selectedIndex, selectedPage, query, sort]);

  React.useLayoutEffect(() => {
    if (viewport.current) viewport.current.scrollTop = 0;
  }, [page, query, sort]);

  React.useLayoutEffect(() => {
    if (pendingFocus.current !== null) {
      focusRow(pendingFocus.current);
      pendingFocus.current = null;
    } else if (selectedPage === page) {
      revealRow(body.current?.rows[selectedIndex % PAGE_SIZE]);
    }
  }, [page, selected, selectedIndex, selectedPage, query, sort]);

  function showSelection() {
    if (selectedIndex < 0) setSearch('');
    else if (selectedPage === page) revealRow(body.current?.rows[selectedIndex - start]);
    else setPageIndex(selectedPage);
  }

  function changeSort(key: string) {
    setPageIndex(0);
    if (sort?.key !== key) setSort({key, direction: 'ascending'});
    else if (sort.direction === 'ascending') setSort({key, direction: 'descending'});
    else setSort(null);
  }

  function moveFocus(event: React.KeyboardEvent<HTMLButtonElement>, index: number) {
    const targets: Record<string, number> = {
      ArrowUp: index - 1,
      ArrowDown: index + 1,
      PageUp: index - PAGE_SIZE,
      PageDown: index + PAGE_SIZE,
      Home: 0,
      End: ordered.length - 1
    };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    event.stopPropagation();
    const target = Math.max(0, Math.min(ordered.length - 1, targets[event.key]));
    const offset = target % PAGE_SIZE;
    if (Math.floor(target / PAGE_SIZE) !== page) {
      pendingFocus.current = offset;
      setPageIndex(Math.floor(target / PAGE_SIZE));
    } else {
      focusRow(offset);
    }
  }

  return (
    <div className="luma-attribute-table">
      <div className="lat-tools">
        <label className="lat-search">
          <svg viewBox="0 0 16 16" aria-hidden="true">
            <circle cx="6.75" cy="6.75" r="4.75" />
            <path d="M10.5 10.5L14 14" />
          </svg>
          <input
            type="search"
            placeholder="Search rows"
            aria-label="Search by row label or ID"
            title="Search by label or row number. Use # for an exact row number."
            value={search}
            onChange={event => {
              setSearch(event.target.value);
              setPageIndex(0);
            }}
          />
        </label>
        {selected !== null && (
          <div className="lat-selection" aria-live="polite">
            <button
              type="button"
              disabled={outsideFilter}
              onClick={showSelection}
              title={
                outsideFilter
                  ? 'Selected row is outside the map filter'
                  : `${selectedIndex < 0 ? 'Clear search and show' : 'Show'} row ${selected + 1}`
              }
            >
              {outsideFilter
                ? `Filtered out: #${selected + 1}`
                : `${selectedPage === page ? 'Selected:' : 'Show'} ${rowLabel(selected)}`}
            </button>
            <button type="button" aria-label="Clear selection" onClick={() => onSelect(null)}>
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M4 4l8 8m0-8-8 8" />
              </svg>
            </button>
          </div>
        )}
        <div className="lat-pages">
          <span role="status">
            {ordered.length
              ? `${start + 1}–${start + visible.length} of ${ordered.length}`
              : '0 rows'}
          </span>
          <PageButton action="First" disabled={!page} onClick={() => setPageIndex(0)} />
          <PageButton action="Previous" disabled={!page} onClick={() => setPageIndex(page - 1)} />
          <PageButton
            action="Next"
            disabled={page === lastPage}
            onClick={() => setPageIndex(page + 1)}
          />
          <PageButton
            action="Last"
            disabled={page === lastPage}
            onClick={() => setPageIndex(lastPage)}
          />
        </div>
      </div>
      <div className="lat-viewport" ref={viewport} role="region" aria-label="Row data" tabIndex={0}>
        <table aria-label="Attributes">
          <thead>
            <tr>
              <th scope="col">{rowHeader}</th>
              {columns.map(column => {
                const direction = sort?.key === column.key ? sort.direction : undefined;
                return (
                  <th scope="col" key={column.key} aria-sort={direction}>
                    <button type="button" onClick={() => changeSort(column.key)}>
                      {column.label}
                      <svg viewBox="0 0 16 16" aria-hidden="true">
                        {direction !== 'descending' && <path d="M5 6l3-3 3 3" />}
                        {direction !== 'ascending' && <path d="M5 10l3 3 3-3" />}
                      </svg>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody ref={body}>
            {visible.map((row, offset) => {
              const label = rowLabel(row);
              const active = selected === row;
              return (
                <tr key={row} data-selected={active} onClick={() => onSelect(active ? null : row)}>
                  <th scope="row">
                    <button
                      type="button"
                      title={`${label} · #${row + 1}`}
                      aria-description="Use up and down arrows to move, Enter or Space to toggle selection."
                      aria-pressed={active}
                      tabIndex={row === tabStop ? 0 : -1}
                      onFocus={() => setFocusedRow(row)}
                      onBlur={() => setFocusedRow(null)}
                      onKeyDown={event => moveFocus(event, start + offset)}
                    >
                      {label}
                    </button>
                  </th>
                  {columns.map(column => {
                    const value = column.values[row];
                    return (
                      <td key={column.key}>
                        {Number.isFinite(value) ? (column.format?.(value) ?? value) : '—'}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
        {!visible.length && (
          <div className="lat-empty">
            {rows.length ? 'No matching rows' : 'No rows in the current map filter'}
            {rows.length > 0 && (
              <button type="button" onClick={() => setSearch('')}>
                Clear search
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
