// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import {
  ParameterControls,
  getParameterValueDomain,
  readParameterValue,
  type ContributorParameter
} from './parameter-controls';
import type {ContributorFrame, ContributorPresentation} from './workbench';
import './workbench.css';

export type ContributorGesture = {
  kind: string;
  hint: string;
  isPinned: boolean;
  /** Move keyboard focus to the scene's own arrow-key controls. */
  focus?: () => void;
  reset?: () => void;
};

export type ContributorToolsProps = {
  operator: GPUAnalysisOperatorIdentity;
  scene?: ContributorPresentation['scene'];
  parameters: readonly ContributorParameter[];
  frame?: ContributorFrame;
};

type Settings = Readonly<Record<string, number>>;
type Snapshots = Partial<Record<'A' | 'B', Settings>>;

export function useParameterSnapshots({operator, scene, parameters}: ContributorToolsProps) {
  const contract = JSON.stringify([
    operator.package,
    operator.exportName,
    scene?.id,
    scene?.seed,
    parameters.map(parameter => {
      const {id, label, min, max, step, default: initial, unit, options} = parameter;
      return [
        id,
        label,
        min,
        max,
        step,
        initial,
        unit,
        options,
        options?.length ? undefined : getParameterValueDomain(parameter)
      ];
    })
  ]);
  const [saved, setSaved] = React.useState<{contract: string; snapshots: Snapshots}>();
  const snapshots = saved?.contract === contract ? saved.snapshots : {};
  return {
    snapshots,
    save: (slot: keyof Snapshots, current: Settings) =>
      setSaved(previous => ({
        contract,
        snapshots: {...(previous?.contract === contract ? previous.snapshots : {}), [slot]: current}
      }))
  };
}

/** Keep the exact values of declared controls. */
export function captureSettings(parameters: readonly ContributorParameter[], values: Settings) {
  return Object.fromEntries(
    parameters.map(parameter => [parameter.id, readParameterValue(parameter, values)])
  );
}

function displayValue(parameter: ContributorParameter, value: number) {
  const unit = parameter.unit?.trim();
  return parameter.options?.[value] ?? (unit ? `${value} ${unit}` : String(value));
}

export function serializeSettings(
  {package: packageName, exportName}: GPUAnalysisOperatorIdentity,
  parameters: readonly ContributorParameter[],
  snapshots: Snapshots,
  current?: Settings
) {
  return JSON.stringify(
    {
      operator: {package: packageName, exportName},
      parameters: parameters.map(({id, label, unit, options}) => ({id, label, unit, options})),
      snapshots,
      current
    },
    null,
    2
  );
}

export function downloadSettings(filename: string, contents: string) {
  const link = document.createElement('a');
  const url = URL.createObjectURL(new Blob([contents], {type: 'application/json'}));
  link.download = filename;
  link.href = url;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const GESTURE_PATHS = new Map([
  ['place', 'M10 18S4 12 4 8a6 6 0 1 1 12 0c0 4-6 10-6 10ZM8 8a2 2 0 1 0 4 0a2 2 0 1 0-4 0'],
  ['aim', 'M3 17 16 4M7 4h9v9M2 13v5h5'],
  ['reach', 'M2 10a8 8 0 1 0 16 0a8 8 0 1 0-16 0M10 10l6-5M8 10h4M10 8v4'],
  ['level', 'M2 10h16M6 6l4-4 4 4M6 14l4 4 4-4'],
  ['window', 'M2 2h16v16H2zM6 6h8v8H6z'],
  ['swipe', 'M10 2v16M2 10h5M5 7l-3 3 3 3M18 10h-5M15 7l3 3-3 3'],
  ['probe', 'M3 10a7 7 0 1 0 14 0a7 7 0 1 0-14 0M1 10h5m8 0h5M10 1v5m0 8v5'],
  ['drag', 'M2 10h16M10 2v16M5 7l-3 3 3 3M15 7l3 3-3 3M7 5l3-3 3 3M7 15l3 3 3-3'],
  ['time', 'M2 10a8 8 0 1 0 16 0a8 8 0 1 0-16 0M10 5v5l4 2'],
  ['pad', 'M2 2h16v16H2zM7 2v16M2 12h16M5 12a2 2 0 1 0 4 0a2 2 0 1 0-4 0']
]);

function GestureControls({gesture, readout}: Pick<ContributorFrame, 'gesture' | 'readout'>) {
  if (!gesture && !readout) return null;
  const symbol = gesture && GESTURE_PATHS.get(gesture.kind);
  return (
    <section className="catalog-gesture" aria-label="Picture interaction">
      <div className="catalog-tools-heading">
        {symbol && (
          <svg
            width="18"
            height="18"
            viewBox="0 0 20 20"
            aria-hidden="true"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d={symbol} />
          </svg>
        )}
        <h3>{gesture ? `${gesture.kind} gesture` : 'Scene readout'}</h3>
        {gesture && (
          <span data-pinned={gesture.isPinned}>{gesture.isPinned ? 'Pinned' : 'Free'}</span>
        )}
      </div>
      {gesture && <p>{gesture.hint}</p>}
      {readout && <div className="catalog-readout">{readout}</div>}
      {gesture && (
        <>
          <small className="catalog-mouse-hint">
            Click the picture to {gesture.isPinned ? 'release' : 'pin'} the pointer.
          </small>
          {!gesture.isPinned && (
            <small className="catalog-touch-hint">Tap or drag on the picture.</small>
          )}
          <div className="catalog-tool-buttons">
            {gesture.focus && (
              <button type="button" onClick={gesture.focus}>
                Use arrow keys
              </button>
            )}
            {gesture.reset && (
              <button type="button" onClick={gesture.reset}>
                Reset gesture
              </button>
            )}
          </div>
        </>
      )}
    </section>
  );
}

export function SettingsComparison({
  parameters,
  snapshots,
  current
}: {
  parameters: readonly ContributorParameter[];
  snapshots: Snapshots;
  current?: Settings;
}) {
  const first = snapshots.A ?? current;
  const second = snapshots.B ?? current;
  if (!snapshots.A && !snapshots.B) return null;
  const differences =
    first && second ? parameters.filter(({id}) => first[id] !== second[id]).length : undefined;
  return (
    <>
      {differences !== undefined && (
        <small>
          {differences === 0
            ? 'Settings match'
            : differences === 1
              ? '1 setting differs'
              : `${differences} of ${parameters.length} settings differ`}
        </small>
      )}
      <table aria-label="Parameter comparison">
        <thead>
          <tr>
            <th scope="col">Parameter</th>
            {first && <th scope="col">{snapshots.A ? 'A' : 'Live'}</th>}
            {second && <th scope="col">{snapshots.B ? 'B' : 'Live'}</th>}
          </tr>
        </thead>
        <tbody>
          {parameters.map(parameter => {
            const {id} = parameter;
            return (
              <tr key={id} data-changed={first && second && first[id] !== second[id]}>
                <th scope="row">{parameter.label}</th>
                {first && <td>{displayValue(parameter, first[id])}</td>}
                {second && <td>{displayValue(parameter, second[id])}</td>}
              </tr>
            );
          })}
        </tbody>
      </table>
    </>
  );
}

type SnapshotControls = ReturnType<typeof useParameterSnapshots>;

function ParameterSnapshots({
  operator,
  parameters,
  frame,
  snapshotControls: {snapshots, save}
}: ContributorToolsProps & {snapshotControls: SnapshotControls}) {
  const current = frame?.ready ? captureSettings(parameters, frame.values) : undefined;
  if (!current && !snapshots.A && !snapshots.B) return null;
  return (
    <section className="catalog-snapshots" aria-label="Parameter snapshots">
      <div className="catalog-tools-heading">
        <h3>Compare settings</h3>
        <button
          type="button"
          onClick={() =>
            downloadSettings(
              operator.exportName + '-settings.json',
              serializeSettings(operator, parameters, snapshots, current)
            )
          }
        >
          Export JSON
        </button>
      </div>
      <div className="catalog-slots">
        {(['A', 'B'] as const).map(slot => {
          const saved = snapshots[slot];
          return (
            <div key={slot}>
              <button
                type="button"
                disabled={!current}
                onClick={() => current && save(slot, current)}
              >
                {saved ? 'Replace' : 'Save'} {slot}
              </button>
              {saved && (
                <button
                  type="button"
                  disabled={!current}
                  onClick={() => frame?.onChange({...saved})}
                >
                  Restore {slot}
                </button>
              )}
            </div>
          );
        })}
      </div>
      {!snapshots.A && !snapshots.B && <small>Save a setting to compare it with live edits.</small>}
      <SettingsComparison parameters={parameters} snapshots={snapshots} current={current} />
    </section>
  );
}

/** Keep snapshots across stop/start and canvas replacement for a compatible scene. */
export function ContributorTools(props: ContributorToolsProps) {
  const snapshotControls = useParameterSnapshots(props);
  return <ContributorToolsView {...props} snapshotControls={snapshotControls} />;
}

export function ContributorToolsView({
  operator,
  parameters,
  frame,
  snapshotControls
}: ContributorToolsProps & {snapshotControls: SnapshotControls}) {
  return (
    <div className="luma-contributor-tools">
      {frame?.ready && <GestureControls gesture={frame.gesture} readout={frame.readout} />}
      {parameters.length > 0 && (
        <div className="catalog-settings">
          <ParameterControls
            parameters={parameters}
            disabled={!frame?.ready}
            values={frame?.values ?? {}}
            onChange={patch => frame?.onChange(patch)}
          />
          {!frame && <small>Run the example to adjust these controls.</small>}
          <ParameterSnapshots
            operator={operator}
            parameters={parameters}
            frame={frame}
            snapshotControls={snapshotControls}
          />
        </div>
      )}
    </div>
  );
}
