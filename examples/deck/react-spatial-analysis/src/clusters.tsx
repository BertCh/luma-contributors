// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {WebMercatorViewport, type Deck} from '@deck.gl/core';
import {
  AnalysisDeckGL,
  CLUSTER_COLORS,
  CLUSTER_LABELS,
  ClusterMap,
  MoranScatterplot,
  NeighborLinks,
  useLocalMoran,
  HotSpotMap,
  useHotSpots,
  useGlobalSpatialStatistics,
  useGlobalSpatialSummary,
  useResidentColumn,
  useAnalysisRow,
  type MoranBrush,
  type HotSpotResult,
  type HotSpotRow,
  type MoranResult,
  type MoranRow,
  type Criterion,
  type MoranViewProps
} from '@luma-contributors/react';
import {chicago} from './chicago';
import {fields, getTract, type ChicagoView, type Field} from './explorer-data';

function fitChicago({width, height}: {width: number; height: number}) {
  const compact = width < 740;
  const {longitude, latitude, zoom} = new WebMercatorViewport({
    width: Math.max(width, 260),
    height: Math.max(height, 360)
  }).fitBounds(
    [
      [-87.941, 41.644],
      [-87.524, 42.024]
    ],
    {
      padding: {
        top: compact ? 118 : 44,
        bottom: compact ? 84 : 76,
        left: compact ? 16 : 180,
        right: compact ? 16 : 54
      }
    }
  );
  return {longitude, latitude, zoom};
}
const CONTROLLER = {dragRotate: false, touchRotate: false};

const HOT_SPOT_LABELS = ['Not significant or untested', 'Hot spot', '', 'Cold spot'];

function Legend({
  raw,
  upper,
  hot,
  variable
}: {
  raw: boolean;
  upper: number;
  hot: boolean;
  variable: Field;
}) {
  if (raw)
    return (
      <div className="legend">
        <strong>Indicator value</strong>
        <div className="gradient" />
        <div className="split">
          <span>{variable.format(0)}</span>
          <span>{variable.format(upper)}</span>
        </div>
        <div>
          <i style={{background: '#c7ccd1'}} />
          Missing
        </div>
      </div>
    );
  return (
    <div className="legend">
      <strong>{hot ? 'Local Gi*' : 'Local clusters'}</strong>
      {(hot ? [1, 3, 0] : [1, 3, 4, 2, 0]).map(code => (
        <div key={code}>
          <i style={{backgroundColor: `rgb(${CLUSTER_COLORS[code]})`}} />
          {(hot ? HOT_SPOT_LABELS : CLUSTER_LABELS)[code]}
        </div>
      ))}
    </div>
  );
}

function Inspector({
  result,
  selected,
  onSelect,
  correction,
  significance = 0.05,
  column
}: Omit<MoranViewProps, 'result'> & {column: string; result: MoranResult | HotSpotResult}) {
  const snapshot = useAnalysisRow<MoranRow | HotSpotRow>(result, selected ?? null);
  const hot = 'zScores' in result;
  if (selected == null)
    return (
      <p className="hint">
        Select {hot ? 'a tract' : 'a tract or point'} to inspect its neighbors.
      </p>
    );
  const row = snapshot?.row;
  const value = chicago.columns[column][selected];
  const probability = correction === 'none' ? row?.pValue : row?.adjustedPValue;
  const statistic = row && ('localI' in row ? row.localI : row.zScore);
  const significant =
    probability !== undefined && probability >= 0 && probability <= Math.fround(significance);
  const code =
    row && significant
      ? 'quadrant' in row
        ? row.quadrant
        : !Number.isFinite(row.zScore) || row.zScore === 0
          ? 0
          : row.zScore > 0
            ? 1
            : 3
      : 0;
  return (
    <section className="inspector" aria-live="polite">
      <div className="split">
        <strong>Tract {getTract(selected)}</strong>
        <button aria-label="Clear selection" onClick={() => onSelect?.(null)}>
          ×
        </button>
      </div>
      {row ? (
        <>
          <div>
            <i style={{backgroundColor: `rgb(${CLUSTER_COLORS[code]})`}} />
            {(hot ? HOT_SPOT_LABELS : CLUSTER_LABELS)[code]}
          </div>
          <dl>
            {[
              ['Value', fields.find(field => field.key === column)!.format(value)],
              ['Neighbors', row.neighborCount],
              [
                hot ? 'Gi* z' : 'Local I',
                statistic !== undefined && Number.isFinite(statistic) ? statistic.toFixed(3) : '—'
              ],
              [
                correction === 'none' ? 'p' : 'Adjusted p',
                probability !== undefined && Number.isFinite(probability)
                  ? probability.toPrecision(3)
                  : '—'
              ]
            ].map(([label, number]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{number}</dd>
              </div>
            ))}
          </dl>
        </>
      ) : (
        (snapshot?.error?.message ?? 'Inspecting…')
      )}
    </section>
  );
}

function GlobalStatistics({column, criterion}: {column: string; criterion: Criterion}) {
  const [open, setOpen] = React.useState(false);
  const analysis = useGlobalSpatialStatistics({data: chicago, column, criterion, enabled: open});
  const snapshot = useGlobalSpatialSummary(analysis.result);
  const summary = snapshot?.summary;
  const error = analysis.error ?? snapshot?.error;
  return (
    <section className="global">
      <button aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Hide global statistics' : 'Show global statistics'}
      </button>
      {open &&
        (error ? (
          <p role="alert">{error.message}</p>
        ) : !summary ? (
          <p role="status">Calculating…</p>
        ) : (
          <>
            <table>
              <thead>
                <tr>
                  <th>Citywide</th>
                  <th>Statistic</th>
                  <th>Expected</th>
                  <th>p</th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ['Moran’s I', summary.moran],
                    ['Geary’s C', summary.geary]
                  ] as const
                ).map(([label, measure]) => (
                  <tr key={label}>
                    <th>{label}</th>
                    {[measure.statistic, measure.expected, measure.pRandomization].map(
                      (value, index) => (
                        <td key={index}>
                          {!Number.isFinite(value)
                            ? '—'
                            : index === 2 && value < 0.001
                              ? '<0.001'
                              : value.toFixed(3)}
                        </td>
                      )
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            <small>
              {summary.count} tracts · Two-sided analytic p using randomization variance
            </small>
          </>
        ))}
    </section>
  );
}

export default function Clusters({
  column,
  setColumn,
  selected,
  setSelected,
  onRetry
}: ChicagoView & {onRetry: () => void}) {
  const deck = React.useRef<Deck | null>(null);
  const [initialView, setInitialView] = React.useState(() => fitChicago({width: 960, height: 760}));
  const resize = React.useCallback(
    (size: {width: number; height: number}) => setInitialView(fitChicago(size)),
    []
  );
  const [raw, setRaw] = React.useState(false);
  const [criterion, setCriterion] = React.useState<Criterion>('queen');
  const [permutations, setPermutations] = React.useState(0);
  const [significance, setSignificance] = React.useState(0.05);
  const [adjusted, setAdjusted] = React.useState(true);
  const [failure, setFailure] = React.useState<Error>();
  const [hot, setHot] = React.useState(false);
  const [brush, setBrush] = React.useState<MoranBrush | null>(null);
  // Pin one immutable column across changes of statistic, inference and neighborhood.
  const resident = useResidentColumn(chicago.columns[column], chicago.count);
  const settings = {data: chicago, column, criterion, permutations};
  const moran = useLocalMoran({...settings, enabled: !hot});
  const spots = useHotSpots({...settings, enabled: hot});
  const {result, status, error, run} = hot ? spots : moran;
  const variable = fields.find(item => item.key === column)!;
  const upper = React.useMemo(
    () => Math.max(...variable.values.filter(Number.isFinite)),
    [variable]
  );
  const view: Omit<MoranViewProps, 'result'> = {
    selected,
    onSelect: setSelected,
    significance,
    correction: adjusted ? 'benjamini-hochberg' : 'none'
  };
  const valueDomain = raw ? ([0, upper] as const) : undefined;
  const issue = failure ?? resident.error ?? error;
  return (
    <>
      <main>
        <section className="map" aria-label="Chicago cluster map">
          <span className="cluster-status" data-status={issue ? 'error' : status}>
            {issue ? 'Analysis unavailable' : result ? 'WebGPU' : 'Preparing analysis…'}
          </span>
          <AnalysisDeckGL
            retainAnalysis={result?.retain}
            initialViewState={initialView}
            onResize={resize}
            controller={CONTROLLER}
            onError={setFailure}
            onDeckChange={instance => {
              deck.current = instance;
            }}
          >
            {moran.result && (
              <ClusterMap
                data={chicago}
                result={moran.result}
                brush={brush}
                valueDomain={valueDomain}
                {...view}
              />
            )}
            {spots.result && (
              <HotSpotMap
                data={chicago}
                result={spots.result}
                valueDomain={valueDomain}
                {...view}
              />
            )}
            {result && <NeighborLinks data={chicago} result={result} selected={selected} />}
          </AnalysisDeckGL>
          <Legend hot={hot} raw={raw} upper={upper} variable={variable} />
          <div className="tools">
            <button aria-pressed={raw} onClick={() => setRaw(!raw)}>
              {raw ? 'Show clusters' : 'Show values'}
            </button>
            <button
              onClick={() => {
                // Deck compares initial states by value. Clear the old one before restoring the fit.
                deck.current?.setProps({initialViewState: null});
                deck.current?.setProps({initialViewState: initialView});
              }}
            >
              Reset view
            </button>
          </div>
          {issue ? (
            <div className="message" role="alert">
              <strong>Unable to run analysis</strong>
              <p>{issue.message}</p>
              <button
                onClick={() => (failure ? onRetry() : resident.error ? resident.run() : run())}
              >
                Retry
              </button>
            </div>
          ) : result ? (
            <Inspector result={result} {...view} column={column} />
          ) : (
            <div className="message" role="status">
              Preparing WebGPU analysis…
            </div>
          )}
        </section>
        <aside>
          <section>
            <h2>Chicago · {chicago.count} census tracts</h2>
            <div className="methods" role="group" aria-label="Local statistic">
              <button aria-pressed={!hot} onClick={() => setHot(false)}>
                Local Moran’s I
              </button>
              <button
                aria-pressed={hot}
                onClick={() => {
                  setHot(true);
                  setBrush(null);
                }}
              >
                Getis-Ord Gi*
              </button>
            </div>
            <label>
              Indicator
              <select
                value={column}
                onChange={event => {
                  setColumn(event.target.value);
                  setBrush(null);
                }}
              >
                {fields.map(({key, label}) => (
                  <option key={key} value={key}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <div className="split">
              <label htmlFor="boundary">Neighbors</label>
              <select
                id="boundary"
                value={criterion}
                onChange={event => setCriterion(event.target.value as Criterion)}
              >
                <option value="queen">Queen · edge or corner</option>
                <option value="rook">Rook · shared edge</option>
              </select>
            </div>
            <div className="split">
              <label htmlFor="inference">Inference</label>
              <select
                id="inference"
                value={permutations}
                onChange={event => setPermutations(Number(event.target.value))}
              >
                <option value="0">Analytic</option>
                <option value="999">999 permutations</option>
              </select>
            </div>
            <div className="split">
              <label htmlFor="threshold">Significance</label>
              <div className="slider">
                <input
                  id="threshold"
                  type="range"
                  min="1"
                  max="10"
                  step="1"
                  value={Math.round(significance * 100)}
                  onChange={event => setSignificance(Number(event.target.value) / 100)}
                />
                <output htmlFor="threshold">{significance.toFixed(2)}</output>
              </div>
            </div>
            <label className="check">
              <input
                type="checkbox"
                checked={adjusted}
                onChange={event => setAdjusted(event.target.checked)}
              />
              Benjamini–Hochberg correction
            </label>
          </section>
          {!hot && (
            <section>
              <h2>Moran scatterplot</h2>
              {moran.result ? (
                <MoranScatterplot
                  result={moran.result}
                  brush={brush}
                  onBrush={setBrush}
                  {...view}
                />
              ) : (
                <div className="placeholder" />
              )}
              <small>Drag to highlight tracts on the map. Click a point to inspect it.</small>
            </section>
          )}
          <GlobalStatistics column={column} criterion={criterion} />
          <section className="notes">
            <h2>Reading the map</h2>
            <p>
              {hot
                ? 'Hot spots group unusually high values. Cold spots group unusually low values. Each tract has the same weight as its neighbors combined.'
                : 'The first value describes a tract, the second its neighbors. High–low and low–high mark spatial outliers.'}
            </p>
            <p>
              Row-standardized weights · Two-sided test ·{' '}
              {permutations
                ? 'Conditional randomization with seed 1 · Up to 64 valid neighbors'
                : 'At least four valid neighbors'}{' '}
              · Islands excluded
            </p>
            <small>
              US Census Bureau · 2022 boundaries
              <br />
              {variable.source}
            </small>
          </section>
        </aside>
      </main>
    </>
  );
}
