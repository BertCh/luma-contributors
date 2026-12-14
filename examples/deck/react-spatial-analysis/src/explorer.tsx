// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {ClassLegend} from '@luma-contributors/react/cartography';
import {
  DistributionChart,
  getClassBreaks,
  RelationshipPlot,
  summarizeDistribution
} from '@luma-contributors/react/charts';
import {AttributeTable} from '@luma-contributors/react/dataframe';
import {
  type ChicagoView,
  downloadRows,
  fields,
  getCommunity,
  getTract,
  PALETTES,
  rows
} from './explorer-data';
import {TractMap} from './tract-map';
import {formatChicagoBoundary} from './explorer-boundaries';
import {Icon} from './icons';
import './explorer.css';

type Palette = keyof typeof PALETTES;
type Method = Parameters<typeof getClassBreaks>[2];
type Range = readonly [number, number];
const METHODS = {quantile: 'Quantile', equal: 'Equal interval', natural: 'Natural breaks'};
const NO_DATA = '#acb5c3';

function getColors(palette: Palette, reversed: boolean, count: number) {
  const stops = PALETTES[palette];
  const colors = Array.from(
    {length: count},
    (_, index) => stops[Math.round((index * (stops.length - 1)) / Math.max(1, count - 1))]
  );
  return reversed ? colors.reverse() : colors;
}

function Ramp({colors}: {colors: readonly string[]}) {
  return (
    <span className="ramp">
      {colors.map(color => (
        <span key={color} style={{background: color}} />
      ))}
    </span>
  );
}

function ColorPicker({
  palette,
  reversed,
  count,
  onChange,
  onReverse
}: {
  palette: Palette;
  reversed: boolean;
  count: number;
  onChange: (name: Palette) => void;
  onReverse: () => void;
}) {
  const menu = React.useRef<HTMLDetailsElement>(null);
  return (
    <div>
      <div className="field-label">Color palette</div>
      <div className="color-control">
        <details
          ref={menu}
          onBlur={event => {
            if (!event.currentTarget.contains(event.relatedTarget))
              event.currentTarget.open = false;
          }}
          onKeyDown={event => {
            if (event.key === 'Escape') event.currentTarget.open = false;
          }}
        >
          <summary aria-label={`Color palette: ${palette}`}>
            <Ramp colors={getColors(palette, reversed, count)} />
            {palette}
            <Icon name="down" size={15} />
          </summary>
          <div className="map-popover palette-menu">
            {(Object.keys(PALETTES) as Palette[]).map(name => (
              <button
                key={name}
                aria-pressed={palette === name}
                onClick={() => {
                  onChange(name);
                  menu.current!.open = false;
                }}
              >
                <Ramp colors={getColors(name, reversed, count)} />
                {name}
              </button>
            ))}
          </div>
        </details>
        <button
          title="Reverse colors"
          aria-label="Reverse colors"
          aria-pressed={reversed}
          onClick={onReverse}
        >
          <Icon name="reverse" />
        </button>
      </div>
    </div>
  );
}

export default function Explorer({
  column,
  setColumn,
  selected,
  setSelected,
  onExploreNeighbors
}: ChicagoView & {onExploreNeighbors: () => void}) {
  const field = fields.find(item => item.key === column)!;
  const [second, setSecond] = React.useState(field === fields[1] ? fields[0] : fields[1]);
  const [comparison, setComparison] = React.useState(false);
  const [method, setMethod] = React.useState<Method>('quantile');
  const [count, setCount] = React.useState(7);
  const [palette, setPalette] = React.useState<Palette>('Viridis');
  const [reversed, setReversed] = React.useState(false);
  const [range, setRange] = React.useState<Range | null>(null);
  const [category, setCategory] = React.useState<number | null>(null);
  const [preview, setPreview] = React.useState<number | null>(null);
  const [highlighted, setHighlighted] = React.useState<number | null>(null);
  const [table, setTable] = React.useState(false);
  const [legend, setLegend] = React.useState(false);
  const mapArea = React.useRef<HTMLDivElement>(null);
  React.useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setLegend(entry.contentRect.width > 740 && entry.contentRect.height > 560);
      setPreview(null);
    });
    observer.observe(mapArea.current!);
    return () => observer.disconnect();
  }, []);
  const {values, format} = field;
  const formatBoundary = React.useCallback(
    (value: number) => formatChicagoBoundary(field.key, value),
    [field.key]
  );
  const relationshipDataset = React.useMemo(() => [values, second.values], [values, second.values]);
  const breaks = React.useMemo(
    () => getClassBreaks(values, count, method),
    [values, count, method]
  );
  const colors = React.useMemo(
    () => getColors(palette, reversed, breaks.length + 1),
    [palette, reversed, breaks]
  );
  const {categories, classes} = React.useMemo(() => {
    const summary = summarizeDistribution(values);
    const boundaries = [summary.min, ...breaks, summary.max];
    const classes = colors.map((color, index) => ({
      color,
      label: `${formatChicagoBoundary(field.key, boundaries[index])} – ${formatChicagoBoundary(field.key, boundaries[index + 1])}`,
      count: 0
    }));
    if (summary.count < rows.length) classes.push({color: NO_DATA, label: 'No data', count: 0});
    const categories = rows.map(row => {
      const value = values[row];
      const upper = breaks.findIndex(threshold => value < threshold);
      const index = !Number.isFinite(value) ? colors.length : upper === -1 ? breaks.length : upper;
      classes[index].count++;
      return index;
    });
    return {categories, classes};
  }, [values, field.key, breaks, colors]);
  const fills = React.useMemo(
    () => categories.map(index => classes[index].color),
    [categories, classes]
  );
  const active = React.useMemo(
    () =>
      rows.filter(row =>
        category !== null
          ? categories[row] === category
          : !range || (values[row] >= range[0] && values[row] <= range[1])
      ),
    [categories, category, values, range]
  );
  const included = React.useMemo(() => new Set(active), [active]);
  const visible = React.useMemo(
    () => (preview === null ? included : new Set(rows.filter(row => categories[row] === preview))),
    [included, preview, categories]
  );
  const summary = React.useMemo(
    () => summarizeDistribution(active.map(row => values[row])),
    [active, values]
  );
  const filtered = range !== null || category !== null;
  const comparisonValues = React.useMemo(
    () => (filtered ? values.map((value, row) => (included.has(row) ? value : NaN)) : values),
    [values, included, filtered]
  );
  const interval = React.useMemo<Range | null>(() => {
    if (category === null) return range;
    return summary.count ? [summary.min, summary.max] : null;
  }, [category, range, summary]);

  function clearFilter() {
    setRange(null);
    setCategory(null);
    setPreview(null);
  }

  return (
    <main className="explorer">
      <aside className="explorer-panel" aria-label="Map settings and analysis">
        <div className="explorer-heading">
          <div className="split">
            <h2>Chicago, IL</h2>
            <button
              className="text-button"
              onClick={() => downloadRows(active)}
              title={`Download ${active.length} tracts as CSV`}
            >
              <Icon name="export" size={16} />
              CSV
            </button>
          </div>
          <p>
            <Icon name="layers" size={15} />
            {rows.length} census tracts <span>·</span> Cook County
          </p>
        </div>
        <section className="map-settings">
          <label>
            Map variable
            <select
              value={field.key}
              onChange={event => {
                const next = fields.find(item => item.key === event.target.value)!;
                if (next === second) setSecond(field);
                setColumn(next.key);
                clearFilter();
              }}
            >
              {fields.map(item => (
                <option key={item.key} value={item.key}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <div className="class-options">
            <label>
              Classification
              <select
                value={method}
                onChange={event => {
                  setMethod(event.target.value as Method);
                  clearFilter();
                }}
              >
                {Object.entries(METHODS).map(([key, name]) => (
                  <option key={key} value={key}>
                    {name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Classes
              <select
                value={count}
                onChange={event => {
                  setCount(Number(event.target.value));
                  clearFilter();
                }}
              >
                {[3, 4, 5, 6, 7, 8, 9].map(number => (
                  <option key={number}>{number}</option>
                ))}
              </select>
            </label>
          </div>
          <ColorPicker
            palette={palette}
            reversed={reversed}
            count={colors.length}
            onChange={setPalette}
            onReverse={() => setReversed(!reversed)}
          />
        </section>
        <section className="explorer-analysis">
          <div className="plot-switch">
            <button
              aria-pressed={!comparison}
              onClick={() => {
                setComparison(false);
                setHighlighted(null);
              }}
            >
              <Icon name="distribution" />
              Distribution
            </button>
            <button aria-pressed={comparison} onClick={() => setComparison(true)}>
              <Icon name="clusters" />
              Relationship
            </button>
          </div>
          {filtered && (
            <div className="filter-line">
              {active.length} of {rows.length} tracts{' '}
              <button className="text-button" onClick={clearFilter}>
                Clear filter <Icon name="close" size={14} />
              </button>
            </div>
          )}
          {comparison ? (
            <>
              <label>
                Compare with
                <select
                  value={second.key}
                  onChange={event =>
                    setSecond(fields.find(item => item.key === event.target.value)!)
                  }
                >
                  {fields
                    .filter(item => field !== item)
                    .map(item => (
                      <option key={item.key} value={item.key}>
                        {item.label}
                      </option>
                    ))}
                </select>
              </label>
              <RelationshipPlot
                xValues={comparisonValues}
                yValues={second.values}
                datasetKey={relationshipDataset}
                colors={fills}
                xLabel={field.label}
                yLabel={second.label}
                selected={selected}
                onHover={setHighlighted}
                onSelect={setSelected}
              />
            </>
          ) : (
            <>
              <DistributionChart
                values={values}
                range={interval}
                onRangeChange={next => {
                  setCategory(null);
                  setRange(next);
                }}
                label={field.label}
                formatTick={formatBoundary}
                colors={colors}
                breaks={breaks}
              />
              <small>Drag across bars to filter the map and table.</small>
              <dl className="summary-grid">
                {Object.entries({
                  Mean: summary.mean,
                  Median: summary.median,
                  'Std. deviation': summary.standardDeviation,
                  'Valid tracts': summary.count
                }).map(([label, value]) => (
                  <div key={label}>
                    <dt>{label}</dt>
                    <dd>{label === 'Valid tracts' ? value : format(value)}</dd>
                  </div>
                ))}
              </dl>
            </>
          )}
        </section>
        <div className="data-source">
          <Icon name="info" size={15} />
          {field.source}
        </div>
      </aside>
      <div className="explorer-stage">
        <div className="map-area" ref={mapArea}>
          <TractMap
            field={field}
            colors={fills}
            visible={visible}
            selected={selected}
            highlighted={highlighted}
            onSelect={setSelected}
          />
          <button
            className="map-popover table-trigger"
            aria-expanded={table}
            onClick={() => setTable(!table)}
          >
            <Icon name="table" />
            {table ? 'Hide table' : 'Data table'}
          </button>
          <div className="map-popover map-key" data-open={legend}>
            <button
              className="legend-toggle"
              aria-expanded={legend}
              onClick={() => {
                setLegend(!legend);
                setPreview(null);
              }}
            >
              {legend ? field.label : 'Legend'}
              <Icon name="down" size={15} />
            </button>
            {legend && (
              <ClassLegend
                label="Filter by map class"
                classes={classes}
                selected={category}
                onSelect={index => {
                  setRange(null);
                  setCategory(index);
                }}
                onPreview={setPreview}
              />
            )}
          </div>
          {selected !== null && (
            <div className="map-popover tract-detail">
              <div className="split">
                <strong>{getCommunity(selected)}</strong>
                <button aria-label="Close tract" onClick={() => setSelected(null)}>
                  <Icon name="close" />
                </button>
              </div>
              <small>
                Tract {getTract(selected)}
                {!included.has(selected) && ' · Outside filter'}
              </small>
              {[field, second].map(item => (
                <div key={item.key}>
                  {item.label}
                  <b>{item.format(item.values[selected])}</b>
                </div>
              ))}
              <button type="button" className="explore-neighbors" onClick={onExploreNeighbors}>
                Explore neighbors <Icon name="arrow" size={15} />
              </button>
            </div>
          )}
        </div>
        {table && (
          <div className="explorer-table">
            <AttributeTable
              rows={active}
              columns={fields}
              selected={selected}
              onSelect={setSelected}
              rowLabel={getTract}
              rowHeader="Tract"
            />
          </div>
        )}
      </div>
    </main>
  );
}
