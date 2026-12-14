// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {
  checkNotebookByteLength,
  checkNotebookLimits,
  findNotebookEntry,
  getBookmarkId,
  getBookmarkInstanceId,
  indexNotebookEntries,
  matchesScene,
  parseContributorNotebook,
  serializeContributorNotebook,
  type ContributorBookmark,
  type NotebookEntry
} from './notebook';
import {downloadSettings, SettingsComparison} from './workbench-tools';
import type {ContributorFrame} from './workbench';
import './run-notebook.css';

type Props = {
  bookmarks: readonly ContributorBookmark[];
  entries: readonly NotebookEntry[];
  onChange?: (next: readonly ContributorBookmark[]) => void;
  onRecall: (bookmark: ContributorBookmark) => void;
  onClose: () => void;
};

const RUNS_PER_PAGE = 20;

function runName(bookmark: ContributorBookmark) {
  return bookmark.name.trim() || bookmark.title;
}

function runKey(id: string) {
  return `run:${id}`;
}

function getRunRows(bookmarks: readonly ContributorBookmark[]) {
  const counts = new Map<string, number>();
  const occurrences = new Map<string, number>();
  for (const bookmark of bookmarks) {
    const id = getBookmarkId(bookmark);
    counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  return bookmarks.map(bookmark => {
    const id = getBookmarkId(bookmark);
    if (counts.get(id) === 1) return {bookmark, key: runKey(id), id};
    const instanceId = getBookmarkInstanceId(bookmark);
    const occurrence = occurrences.get(instanceId) ?? 0;
    occurrences.set(instanceId, occurrence + 1);
    return {bookmark, key: `instance:${instanceId}:${occurrence}`, id: instanceId};
  });
}

export function RunNotebook({bookmarks, entries, onChange, onRecall, onClose}: Props) {
  const dialog = React.useRef<HTMLDialogElement>(null);
  const input = React.useRef<HTMLInputElement>(null);
  const [selection, setSelection] = React.useState<string>();
  const [requestedSelection, setRequestedSelection] = React.useState<string>();
  const [comparison, setComparison] = React.useState<{first: string; second: string}>();
  const [page, setPage] = React.useState(0);
  const [error, setError] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [pendingRemoval, setPendingRemoval] =
    React.useState<ReturnType<typeof getRunRows>[number]>();
  const latest = React.useRef({bookmarks, entries, onChange});
  const opening = React.useRef(false);
  const rows = React.useMemo(() => getRunRows(bookmarks), [bookmarks]);
  const requestedRow = rows.find(row => row.key === requestedSelection);
  const selectedRow = requestedRow ?? rows.find(row => row.key === selection) ?? rows[0];
  const selected = selectedRow?.bookmark;
  const pageCount = Math.max(1, Math.ceil(rows.length / RUNS_PER_PAGE));
  const visiblePage = Math.min(page, pageCount - 1);
  const selectedPage = selectedRow ? Math.floor(rows.indexOf(selectedRow) / RUNS_PER_PAGE) : 0;
  const visibleRuns = rows.slice(visiblePage * RUNS_PER_PAGE, (visiblePage + 1) * RUNS_PER_PAGE);
  const entryIndex = React.useMemo(() => indexNotebookEntries(entries), [entries]);
  const scene = selected && findNotebookEntry(selected, entryIndex);
  const alternatives = scene
    ? rows.filter(row => row !== selectedRow && matchesScene(row.bookmark, scene))
    : [];
  const other =
    comparison && comparison.first === selectedRow?.key
      ? alternatives.find(row => row.key === comparison.second)
      : undefined;
  const removing =
    pendingRemoval &&
    pendingRemoval.key === selectedRow?.key &&
    pendingRemoval.bookmark === selected;

  React.useLayoutEffect(() => {
    latest.current = {bookmarks, entries, onChange};
    if (requestedRow) setRequestedSelection(undefined);
    if (selection !== selectedRow?.key) {
      setSelection(selectedRow?.key);
      setComparison(undefined);
      setPendingRemoval(undefined);
    } else if (pendingRemoval && !removing) {
      setPendingRemoval(undefined);
    }
  }, [
    bookmarks,
    entries,
    onChange,
    pendingRemoval,
    removing,
    requestedRow,
    selection,
    selectedRow
  ]);

  const selectedKey = selectedRow?.key;
  React.useLayoutEffect(() => {
    if (selectedKey) setPage(selectedPage);
  }, [selectedKey, selectedPage]);

  React.useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  function select(key: string | undefined) {
    setRequestedSelection(undefined);
    setSelection(key);
    setComparison(undefined);
    setPendingRemoval(undefined);
  }
  function update(change: Partial<Pick<ContributorBookmark, 'name' | 'notes'>>) {
    if (!onChange || !selectedRow) return;
    const next = rows.map(row =>
      row === selectedRow ? {...row.bookmark, ...change, id: row.id} : row.bookmark
    );
    try {
      checkNotebookLimits(next);
      const key = runKey(selectedRow.id);
      if (key !== selectedRow.key) setRequestedSelection(key);
      onChange(next);
      setError('');
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Could not update this run.');
    }
  }
  async function load(file: File) {
    if (!latest.current.onChange || opening.current) return;
    opening.current = true;
    setLoading(true);
    setError('');
    try {
      checkNotebookByteLength(file.size);
      const text = await file.text();
      if (!dialog.current?.open) return;
      const {entries, bookmarks, onChange} = latest.current;
      if (!onChange) return;
      const records = parseContributorNotebook(text, entries, bookmarks);
      const next = [...records, ...bookmarks];
      checkNotebookLimits(next);
      onChange(next);
      setRequestedSelection(runKey(getBookmarkId(records[0])));
    } catch (problem) {
      if (dialog.current?.open) {
        setError(problem instanceof Error ? problem.message : 'Could not read this notebook.');
      }
    } finally {
      opening.current = false;
      if (dialog.current?.open) setLoading(false);
    }
  }

  function exportRuns() {
    try {
      downloadSettings('contributor-runs.json', serializeContributorNotebook(bookmarks));
      setError('');
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Could not export this notebook.');
    }
  }

  return (
    <dialog
      className="catalog-notebook"
      aria-label="Run notebook"
      ref={dialog}
      onClose={event => event.stopPropagation()}
      onCancel={event => {
        event.preventDefault();
        event.stopPropagation();
        onClose();
      }}
    >
      <header>
        <h2>Run notebook</h2>
        <button type="button" aria-label="Close notebook" onClick={onClose}>
          Close
        </button>
      </header>
      <div className="notebook-actions">
        <input
          type="file"
          accept=".json"
          hidden
          disabled={!onChange || loading}
          aria-label="Open contributor notebook"
          ref={input}
          onChange={event => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = '';
            if (file) void load(file);
          }}
        />
        <button
          type="button"
          disabled={!onChange || loading}
          onClick={() => input.current?.click()}
        >
          {loading ? 'Opening…' : 'Import notebook'}
        </button>
        <button type="button" disabled={!bookmarks.length} onClick={exportRuns}>
          Export notebook
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {selected ? (
        <div className="notebook-body">
          <div className="notebook-list" role="group" aria-label="Saved runs">
            {pageCount > 1 && (
              <nav aria-label="Notebook pages">
                <button
                  type="button"
                  disabled={visiblePage === 0}
                  onClick={() => setPage(visiblePage - 1)}
                >
                  Previous runs
                </button>
                <span aria-live="polite">
                  {visiblePage + 1} of {pageCount}
                </span>
                <button
                  type="button"
                  disabled={visiblePage === pageCount - 1}
                  onClick={() => setPage(visiblePage + 1)}
                >
                  Next runs
                </button>
              </nav>
            )}
            {visibleRuns.map(({bookmark, key}) => (
              <button
                key={key}
                type="button"
                aria-pressed={key === selectedRow.key}
                onClick={() => select(key)}
              >
                <strong>{runName(bookmark)}</strong>
                <small>{bookmark.title}</small>
                <small>{new Date(bookmark.savedAt).toLocaleString()}</small>
              </button>
            ))}
          </div>
          <section className="notebook-details" key={selectedRow.key}>
            <h3>{selected.title}</h3>
            <small>
              {selected.operator.exportName}
              {selected.scene && <> · Seed {selected.scene.seed}</>}
            </small>
            <label>
              Run name
              <input
                disabled={!onChange || loading}
                value={selected.name}
                placeholder={selected.title}
                onChange={event => update({name: event.currentTarget.value})}
              />
            </label>
            <label>
              Notes
              <textarea
                disabled={!onChange || loading}
                rows={2}
                value={selected.notes}
                placeholder="What changed? What would you try next?"
                onChange={event => update({notes: event.currentTarget.value})}
              />
            </label>
            {selected.readout && (
              <p className="notebook-readout">
                <b>A · Saved readout</b>
                {selected.readout}
              </p>
            )}
            {alternatives.length > 0 && (
              <label>
                Compare with
                <select
                  value={other?.key ?? ''}
                  onChange={event =>
                    setComparison({first: selectedRow.key, second: event.currentTarget.value})
                  }
                >
                  <option value="">Choose another run of this example</option>
                  {alternatives.map(({bookmark, key}) => (
                    <option key={key} value={key}>
                      B · {runName(bookmark)} · {new Date(bookmark.savedAt).toLocaleString()}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {other?.bookmark.readout && (
              <p className="notebook-readout">
                <b>B · Saved readout</b>
                {other.bookmark.readout}
              </p>
            )}
            {selected.parameters.length > 0 && (
              <div className="luma-contributor-tools">
                <SettingsComparison
                  parameters={selected.parameters}
                  snapshots={{A: selected.values, B: other?.bookmark.values}}
                />
              </div>
            )}
            {!scene && <p role="alert">These settings are unavailable for the current example.</p>}
            <small>
              Recall starts the example with A’s controls. A saved readout is the text shown at
              capture. Gestures, animation time and GPU buffers are omitted.
            </small>
            <div className="notebook-actions">
              <button
                className="notebook-recall"
                type="button"
                disabled={!scene || loading}
                onClick={() => onRecall(selected)}
              >
                Recall settings
              </button>
              {removing ? (
                <>
                  <button
                    type="button"
                    disabled={!onChange || loading}
                    onClick={() => {
                      if (!onChange || !removing) return;
                      const position = rows.indexOf(selectedRow);
                      const nextSelection = rows[position - 1] ?? rows[position + 1];
                      onChange(rows.filter(row => row !== selectedRow).map(row => row.bookmark));
                      select(nextSelection?.key);
                    }}
                  >
                    Confirm removal
                  </button>
                  <button type="button" onClick={() => setPendingRemoval(undefined)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  disabled={!onChange || loading}
                  onClick={() => setPendingRemoval(selectedRow)}
                >
                  Remove
                </button>
              )}
            </div>
          </section>
        </div>
      ) : (
        <div className="notebook-empty">
          <h3>Compare experiments</h3>
          <p>
            Run a live example and choose <b>Save run</b> to keep its settings and displayed
            readout. Save a second run of the same example to compare changes.
          </p>
        </div>
      )}
      <footer>
        Saved in this session. Export to keep your runs and notes. Import adds runs without starting
        them.
      </footer>
    </dialog>
  );
}

/** Runs inside the render callback so the frame is live before applying the patch. */
export function RecallSettings({
  bookmark,
  frame,
  onApply
}: {
  bookmark: ContributorBookmark;
  frame: ContributorFrame;
  onApply: () => void;
}) {
  const applied = React.useRef<ContributorBookmark | null>(null);
  React.useEffect(() => {
    if (!frame.ready || applied.current === bookmark) return;
    applied.current = bookmark;
    if (bookmark.parameters.length && !frame.initialValuesApplied) {
      frame.onChange({...bookmark.values});
    }
    onApply();
  }, [bookmark, frame, onApply]);
  return null;
}
