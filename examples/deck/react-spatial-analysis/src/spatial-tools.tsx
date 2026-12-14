// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {packMapPolygons} from '@luma-contributors/react/map';
import type {MapLayer, MapDataset, MapWorkspace} from '@luma-contributors/react/workspace';
import type {Criterion} from '@luma-contributors/react/statistics';
import {
  getInlinePrecisionSummary,
  getStatisticOutputIssue,
  runInlineAnalysis
} from './inline-analysis';
import {useGPUField, WebGPUNotice} from './gpu-fields';

function getStatisticFields(layer: MapLayer, rows: readonly number[]) {
  return layer.columns.map(({key, values}) => {
    let count = 0;
    let first = 0;
    let varies = false;
    for (const row of rows) {
      const value = Math.fround(values[row]);
      if (!Number.isFinite(value)) continue;
      if (!count) first = value;
      if (value !== first) varies = true;
      count++;
    }
    const issue =
      count < 5
        ? `${count} finite ${count === 1 ? 'value' : 'values'}. Include at least five polygons with data.`
        : !varies
          ? 'All values are equal at GPU precision. Include areas with different values.'
          : '';
    return {key, count, issue, values};
  });
}

export function publishInlineStatistics(
  layer: MapLayer,
  features: MapDataset['features'],
  metric: string,
  field: string,
  criterion: Criterion
): MapDataset {
  return {
    name: metric + ' · ' + field,
    summary: getInlinePrecisionSummary([metric, 'p-value', 'BH adjusted p'], layer),
    source:
      layer.name +
      ' · ' +
      criterion +
      ' adjacency, row-standardized. Two-sided analytic test. Search Pattern for significant clusters at 5% BH.',
    features,
    style: {field: metric, palette: 'Diverging', method: 'symmetric'}
  };
}

async function analyze(
  layer: MapLayer,
  rows: readonly number[],
  column: MapLayer['columns'][number],
  method: string,
  criterion: Criterion,
  signal: AbortSignal,
  publish: (result: MapDataset) => void
): Promise<void> {
  const field = column.key;
  const metric = method === 'moran' ? 'Local Moran’s I' : 'Gi* z-score';
  const issue = getStatisticOutputIssue(layer, metric);
  if (issue) throw new Error(issue);
  const features = rows.map(index => layer.features[index]);
  const values = Float32Array.from(rows, index => column.values[index]);
  const [
    {
      createMoranSession,
      createHotSpotSession,
      classifyHotSpot,
      classifySignificance,
      CLUSTER_LABELS
    },
    {acquireSharedDevice}
  ] = await Promise.all([
    import('@luma-contributors/react/statistics'),
    import('@luma-contributors/react/workspace')
  ]);
  signal.throwIfAborted();
  const data = packMapPolygons(features);
  await runInlineAnalysis(
    signal,
    acquireSharedDevice,
    async (device, active, own): Promise<MapDataset> => {
      const create = method === 'moran' ? createMoranSession : createHotSpotSession;
      const session = await create(device, data, criterion);
      own(session);
      active.throwIfAborted();
      const result = await session.run(values);
      active.throwIfAborted();
      const noTestableAreas =
        'No testable areas. Check shared boundaries and the four-neighbor minimum.';
      if (result.testedRowCount === 0) throw new Error(noTestableAreas);
      const moran = 'localI' in result;
      const output = moran ? result.localI : result.zScores;
      const [statistics, probabilities, adjusted, counts, quadrants] = await Promise.all(
        [
          output,
          result.pValues,
          result.adjustedPValues,
          result.neighborCounts,
          ...('quadrants' in result ? [result.quadrants] : [])
        ].map(async buffer => {
          const bytes = await buffer.readAsync(0, features.length * 4);
          return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        })
      );
      active.throwIfAborted();
      const value = (buffer: DataView, index: number) => {
        const number = buffer.getFloat32(index * 4, true);
        return Number.isFinite(number) ? number : null;
      };
      let tested = 0;
      const computed = features.map((feature, index) => {
        const neighbors = counts.getUint32(index * 4, true);
        const observed = Number.isFinite(values[index]);
        const eligible = observed && neighbors >= 4;
        const score = observed && (moran || eligible) ? value(statistics, index) : null;
        const probability = eligible ? value(probabilities, index) : null;
        const testedRow =
          score !== null && probability !== null && probability >= 0 && probability <= 1;
        if (testedRow) tested++;
        const corrected = testedRow ? value(adjusted, index) : null;
        const significance = classifySignificance(corrected, 0.05);
        const quadrant = quadrants?.getUint32(index * 4, true);
        const pattern = moran
          ? significance === 'Significant'
            ? quadrant
              ? (CLUSTER_LABELS[quadrant] ?? 'Untested')
              : 'Not significant'
            : significance
          : classifyHotSpot(score, corrected, 0.05);
        return {
          ...feature,
          properties: {
            ...feature.properties,
            [metric]: score,
            'Pattern (BH 5%)': pattern,
            'p-value': probability,
            'BH adjusted p': corrected,
            Neighbors: neighbors
          }
        };
      });
      if (!tested) throw new Error(noTestableAreas);
      return publishInlineStatistics(layer, computed, metric, field, criterion);
    },
    publish
  );
}

export function SpatialStatistics({
  layer,
  rows,
  add
}: {
  layer: MapLayer;
  rows: readonly number[];
  add: (data: MapDataset) => void;
}) {
  const [method, setMethod] = React.useState('moran');
  const [criterion, setCriterion] = React.useState<Criterion>('queen');
  const [pending, setPending] = React.useState(false);
  const [error, setError] = React.useState('');
  const request = React.useRef<AbortController | null>(null);
  const fields = React.useMemo(
    () => (globalThis.navigator?.gpu ? getStatisticFields(layer, rows) : []),
    [layer, rows]
  );
  const {picker, selected} = useGPUField(fields, layer.style.field, 'Variable', pending);
  React.useLayoutEffect(() => {
    setError('');
    setPending(false);
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [selected, method, criterion]);
  if (!globalThis.navigator?.gpu) return <WebGPUNotice title="Spatial statistics · WebGPU" />;
  async function run() {
    if (!selected || request.current) return;
    setError('');
    setPending(true);
    const controller = new AbortController();
    request.current = controller;
    try {
      await analyze(layer, rows, selected, method, criterion, controller.signal, add);
    } catch (problem) {
      if (!controller.signal.aborted)
        setError(problem instanceof Error ? problem.message : String(problem));
    } finally {
      if (!controller.signal.aborted) {
        request.current = null;
        setPending(false);
      }
    }
  }
  return (
    <div className="gis-form gis-statistics">
      <strong>Spatial statistics · WebGPU</strong>
      <label>
        Statistic
        <select value={method} disabled={pending} onChange={event => setMethod(event.target.value)}>
          <option value="moran">Local Moran’s I</option>
          <option value="hot">Getis-Ord Gi*</option>
        </select>
      </label>
      {picker}
      {selected && (
        <small role="status">
          {selected.count.toLocaleString()} of {rows.length.toLocaleString()} polygons have finite
          values. Missing values are excluded from testing.
        </small>
      )}
      <label>
        Neighbors
        <select
          value={criterion}
          disabled={pending}
          onChange={event => setCriterion(event.target.value as Criterion)}
        >
          <option value="queen">Queen · edges or corners</option>
          <option value="rook">Rook · edges only</option>
        </select>
      </label>
      <small>
        Uses shared vertices among filtered polygons. At least four valid neighbors per test. Reads
        scores, probabilities and neighbor counts into a new layer.
      </small>
      <button className="gis-primary" type="button" disabled={pending || !selected} onClick={run}>
        {pending ? 'Running…' : 'Calculate statistic'}
      </button>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}

/** Use the stored test classifications. Exploring results never resubmits the graph. */
export function PatternSummary({workspace}: {workspace: MapWorkspace}) {
  const {current, rows, updateFilters} = workspace;
  const patterns = React.useMemo(() => {
    if (!current?.keys.includes('Pattern (BH 5%)') || !current.keys.includes('BH adjusted p'))
      return null;
    const groups = new Map<string, number[]>();
    for (const row of rows) {
      const value = current.features[row].properties['Pattern (BH 5%)'];
      if (typeof value !== 'string' || !value) continue;
      const group = groups.get(value) ?? [];
      group.push(row);
      groups.set(value, group);
    }
    if (groups.size < 2 || groups.size > 8) return null;
    return [...groups].sort((first, second) => second[1].length - first[1].length);
  }, [current, rows]);
  if (!patterns) return null;
  return (
    <section className="gis-block gis-patterns">
      <h3>Patterns · BH 5%</h3>
      {patterns.map(([label, indices]) => (
        <button
          key={label}
          type="button"
          aria-label={'Filter pattern ' + label}
          onClick={() => updateFilters({focus: {label, indices: new Set(indices)}})}
        >
          <span>{label}</span>
          <span aria-hidden="true">
            <i style={{width: (100 * indices.length) / rows.length + '%'}} />
          </span>
          <b>{indices.length.toLocaleString()}</b>
        </button>
      ))}
      <small>
        Choose a group to inspect its rows. Significance stays fixed to the original test.
      </small>
    </section>
  );
}
