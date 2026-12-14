// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {OrthographicView} from '@deck.gl/core';
import {AnalysisDeckGL} from '@luma-contributors/react/core';
import {Choropleth} from '@luma-contributors/react/cartography';
import {usePointInPolygon} from '@luma-contributors/react/geometry';
import {useAnalysisRow, type PolygonDataset} from '@luma-contributors/react/statistics';

const VIEW = new OrthographicView({flipY: false});
const WIDTH = 20;
const HEIGHT = 14;
const POINT_COUNT = 24000;
const BANDS = {count: 'Sample count', mean: 'Mean', minimum: 'Minimum', maximum: 'Maximum'};

function createSurvey() {
  const count = WIDTH * HEIGHT;
  const vertices = new Float32Array(count * 8);
  const offsets = Uint32Array.from({length: count + 1}, (_, index) => index);
  function corner(column: number, row: number) {
    const edge = column === 0 || row === 0 || column === WIDTH || row === HEIGHT;
    return edge
      ? [column, row]
      : [column + 0.24 * Math.cos(row + column * 3), row + 0.27 * Math.sin(column + row * 4)];
  }
  for (let row = 0; row < HEIGHT; row++) {
    for (let column = 0; column < WIDTH; column++) {
      vertices.set(
        [
          ...corner(column, row),
          ...corner(column + 1, row),
          ...corner(column + 1, row + 1),
          ...corner(column, row + 1)
        ],
        8 * (row * WIDTH + column)
      );
    }
  }
  const data: PolygonDataset = {
    count,
    vertices,
    ringOffsets: offsets.map(index => index * 4),
    polygonOffsets: offsets,
    featureOffsets: offsets,
    columns: {}
  };
  let seed = 3759;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  }
  const positions = new Float32Array(POINT_COUNT * 2);
  const temperature = new Float32Array(POINT_COUNT);
  const moisture = new Float32Array(POINT_COUNT);
  for (let index = 0; index < POINT_COUNT; index++) {
    const east = random() * WIDTH;
    const north =
      index % 3 === 0
        ? HEIGHT * random()
        : 7 + 3 * Math.sin(east * 0.43) + (random() + random() - 1) * 4;
    positions.set([east, north], 2 * index);
    const valley = Math.exp(-Math.pow((north - 7 - 3 * Math.sin(east * 0.43)) / 2.8, 2));
    temperature[index] =
      20 + (9 * east) / WIDTH + 2 * Math.sin(north * 0.61) - 4 * valley + random() * 2;
    moisture[index] = 18 + 50 * valley + 7 * Math.cos(east * 0.7) + random() * 9;
  }
  return {data, positions, temperature, moisture};
}
const survey = createSurvey();
function fit({width, height}: {width: number; height: number}) {
  return {
    target: [WIDTH / 2, HEIGHT / 2, 0] as [number, number, number],
    zoom: Math.log2(Math.max(1, Math.min((width - 44) / WIDTH, (height - 195) / HEIGHT)))
  };
}
export default function Joins({onRetry}: {onRetry: () => void}) {
  const [camera, setCamera] = React.useState(() => fit({width: 900, height: 760}));
  const resize = React.useCallback(
    (size: {width: number; height: number}) => setCamera(fit(size)),
    []
  );
  const [layer, setLayer] = React.useState<keyof typeof BANDS>('count');
  const [moisture, setMoisture] = React.useState(false);
  const [selected, setSelected] = React.useState<number | null>(null);
  const [failure, setFailure] = React.useState<Error>();
  const {result, error, status, run} = usePointInPolygon({
    data: survey.data,
    positions: survey.positions,
    pointCount: POINT_COUNT,
    verify: true,
    values: moisture ? survey.moisture : survey.temperature
  });
  const inspection = useAnalysisRow(result, selected);
  const unit = moisture ? '%' : '°C';
  const domain: [number, number] = layer === 'count' ? [0, 230] : moisture ? [10, 85] : [14, 34];
  const issue = failure ?? error;
  const row = inspection?.row;
  const values = layer === 'count' ? result?.counts : result?.statistics?.[layer];
  return (
    <main>
      <section className="map" aria-label="Sample survey zones">
        <AnalysisDeckGL<OrthographicView>
          retainAnalysis={result?.retain}
          views={VIEW}
          initialViewState={camera}
          controller
          onResize={resize}
          onError={setFailure}
        >
          {result && values && (
            <Choropleth
              data={survey.data}
              values={values}
              domain={domain}
              valueFormat={layer === 'count' ? 'uint32' : 'float32'}
              retainAnalysis={result.retain}
              selected={selected}
              onSelect={setSelected}
            />
          )}
        </AnalysisDeckGL>
        <div className="legend">
          <strong>
            {BANDS[layer]} {layer === 'count' ? '' : unit}
          </strong>
          <div className="gradient" />
          <div className="split">
            <span>{domain[0]}</span>
            <span>{domain[1]}+</span>
          </div>
        </div>
        {issue ? (
          <div role="alert" className="message">
            <p>{issue.message}</p>
            <button type="button" onClick={failure ? onRetry : run}>
              Retry
            </button>
          </div>
        ) : selected === null ? (
          <p className="hint">Select a survey zone to inspect its samples.</p>
        ) : (
          <section className="inspector" aria-live="polite">
            <div className="split">
              <strong>Zone {selected + 1}</strong>
              <button aria-label="Clear selection" onClick={() => setSelected(null)}>
                ×
              </button>
            </div>
            {row?.statistics ? (
              <dl>
                <div>
                  <dt>Samples</dt>
                  <dd>{row.count}</dd>
                </div>
                {(['mean', 'minimum', 'maximum'] as const).map(key => (
                  <div key={key}>
                    <dt>{BANDS[key]}</dt>
                    <dd>
                      {row.statistics?.[key].toFixed(1)}
                      {unit}
                    </dd>
                  </div>
                ))}
              </dl>
            ) : (
              (inspection?.error?.message ?? 'Inspecting…')
            )}
          </section>
        )}
      </section>
      <aside>
        <section>
          <div className="split">
            <h2>Field survey</h2>
            <span data-status={issue ? 'error' : status}>
              {issue ? 'Analysis unavailable' : result ? 'WebGPU' : 'Preparing…'}
            </span>
          </div>
          <div className="methods">
            <button aria-pressed={!moisture} onClick={() => setMoisture(false)}>
              Temperature
            </button>
            <button aria-pressed={moisture} onClick={() => setMoisture(true)}>
              Soil moisture
            </button>
          </div>
          <label>
            Zone statistic
            <select
              value={layer}
              onChange={event => setLayer(event.target.value as keyof typeof BANDS)}
            >
              {Object.entries(BANDS).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
          </label>
        </section>
        <section className="notes">
          <h2>Point-in-polygon join</h2>
          <p>
            24,000 synthetic observations fall across 280 survey zones. Sampling is denser along a
            winding valley.
          </p>
          <p>
            The GPU assigns points to polygons once. Changing the measurement reuses those
            assignments. Switching statistics draws a different column from the same result.
          </p>
          <small>Simulated field data · Local grid coordinates</small>
        </section>
      </aside>
    </main>
  );
}
