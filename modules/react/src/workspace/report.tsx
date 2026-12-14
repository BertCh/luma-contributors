// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {MapIcon} from '../map/toolbar';
import {describeReport, type ReportSnapshot} from './report-data';
import {drawReport} from './report-sheet';
import './report.css';

type MapReportProps = ReportSnapshot & {
  image: string;
  onClose: () => void;
};

export function MapReport({
  layer,
  layers,
  rows,
  comparison,
  credit,
  image,
  onClose
}: MapReportProps) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const [map, setMap] = React.useState<HTMLImageElement>();
  const [title, setTitle] = React.useState(layer.name.slice(0, 100));
  const [notes, setNotes] = React.useState('');
  const [scale, setScale] = React.useState(2);
  const [enlarged, setEnlarged] = React.useState(false);
  const [saving, setSaving] = React.useState(false);
  const [error, setError] = React.useState('');
  const [size, setSize] = React.useState('');
  const report = React.useMemo(
    () => describeReport({layer, layers, rows, comparison, credit}),
    [layer, layers, rows, comparison, credit]
  );

  React.useEffect(() => {
    setMap(undefined);
    setError('');
    if (!image.startsWith('data:image/png;base64,')) {
      setError('Map unavailable. Close the report and try capturing the map again.');
      return;
    }
    const snapshot = new Image();
    snapshot.onload = () => setMap(snapshot);
    snapshot.onerror = () => setError('Could not load this map image.');
    snapshot.src = image;
    return () => {
      snapshot.onload = null;
      snapshot.onerror = null;
    };
  }, [image]);

  React.useLayoutEffect(() => {
    const sheet = canvas.current;
    setSize('');
    if (!map || !sheet) return;
    try {
      drawReport(sheet, map, report, title.trim() || 'Map report', notes, scale);
      setError('');
      setSize(sheet.width + ' × ' + sheet.height + ' px');
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    }
  }, [map, report, title, notes, scale]);

  function download() {
    const sheet = canvas.current;
    if (!sheet || !size || saving) return;
    setSaving(true);
    setError('');
    sheet.toBlob(blob => {
      setSaving(false);
      if (!blob) {
        setError('The browser could not encode this image. Try a smaller size.');
        return;
      }
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = (title.trim() || 'Map') + ' - report.png';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }, 'image/png');
  }

  return (
    <div className="gis-report">
      <div className="gis-line">
        <h2>Map report</h2>
        <button
          type="button"
          className="gis-action"
          aria-label="Close map report"
          onClick={onClose}
        >
          <MapIcon name="close" />
        </button>
      </div>
      <div className="gis-report-body">
        <div className="gis-report-options">
          <label>
            Report title
            <input value={title} maxLength={100} onChange={event => setTitle(event.target.value)} />
          </label>
          <label>
            Notes
            <textarea
              value={notes}
              maxLength={600}
              rows={4}
              placeholder="Describe a finding or explain the filters you applied."
              onChange={event => setNotes(event.target.value)}
            />
          </label>
          <label>
            Output width
            <select value={scale} onChange={event => setScale(Number(event.target.value))}>
              <option value={1}>960 px · Screen</option>
              <option value={2}>1,920 px · Presentation</option>
              <option value={3}>2,880 px · Print</option>
            </select>
          </label>
          <small>
            Map detail is limited to the captured view. Counts include all matching features, even
            outside the frame.
          </small>
          {!report.mapped && (
            <strong role="status">
              The active layer is hidden. Its statistics appear below or beside the map.
            </strong>
          )}
          <small>
            Review the map and source names before sharing. Faded features and local filenames can
            appear in the image.
          </small>
          <details>
            <summary>Review counts and sources</summary>
            <p>{report.caption}</p>
            {report.fields.map(field => (
              <table key={field.side}>
                <caption>{[field.side, field.label].filter(Boolean).join(' / ')}</caption>
                <tbody>
                  {field.classes.map((item, index) => (
                    <tr key={index}>
                      <th scope="row">{item.label}</th>
                      <td>{item.count.toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}
            {report.credits.map((source, index) => (
              <p key={index}>{source}</p>
            ))}
          </details>
          {error && <span role="alert">{error}</span>}
          <button
            type="button"
            className="gis-primary"
            disabled={!size || saving}
            onClick={download}
          >
            <MapIcon name="export" />
            {saving ? 'Preparing PNG…' : 'Download report PNG'}
          </button>
        </div>
        <div className="gis-report-preview">
          <div className="gis-line">
            <small>{size || (error ? 'Preview unavailable' : 'Preparing preview…')}</small>
            <button
              type="button"
              className="gis-action"
              disabled={!size}
              aria-pressed={enlarged}
              onClick={() => setEnlarged(!enlarged)}
            >
              <MapIcon name="expand" size={14} />
              {enlarged ? 'Fit page' : 'Enlarge'}
            </button>
          </div>
          <div className="gis-report-frame" data-enlarged={enlarged}>
            <canvas
              className="gis-report-sheet"
              ref={canvas}
              hidden={!size}
              role="img"
              aria-label={[
                title || 'Map report',
                report.caption,
                ...report.fields.map(field => field.label),
                notes,
                ...report.credits
              ]
                .filter(Boolean)
                .join('. ')}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
