// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import React from 'react';
import type {CatalogConversionMatrix} from './conversion-matrix';
import './conversion-matrix.css';

/** Expand a populated cell to browse its entries. Empty cells have no disclosure control. */
export function CatalogConversionMatrixView({matrix}: {matrix: CatalogConversionMatrix}) {
  const headingId = React.useId();
  const basePath = import.meta.env.BASE_URL;
  const labels = new Map(matrix.dataTypes.map(({id, label}) => [id, label]));

  return (
    <section className="catalog-conversion-matrix" aria-labelledby={headingId}>
      <h2 id={headingId}>Data-type conversion matrix</h2>
      <div
        className="catalog-conversion-matrix-scroll"
        role="region"
        aria-labelledby={headingId}
        tabIndex={0}
      >
        <table>
          <caption>
            Rows are inputs and columns are outputs. Blank cells have no matching catalog evidence.
          </caption>
          <thead>
            <tr>
              <th scope="col">Input ↓ / Output →</th>
              {matrix.dataTypes.map(({id, label}) => (
                <th key={id} scope="col">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.rows.map(({from, cells}) => (
              <tr key={from}>
                <th scope="row">{labels.get(from)}</th>
                {cells.map(({to, witnesses}) => {
                  const count = witnesses.length;
                  return (
                    <td key={to}>
                      {count > 0 ? (
                        <details>
                          <summary
                            aria-label={`${labels.get(from)} to ${labels.get(to)}, ${count} ${count === 1 ? 'operation' : 'operations'}`}
                          >
                            {count}
                          </summary>
                          <ul>
                            {witnesses.map(({id, title, symbol, importPath}) => (
                              <li key={id}>
                                <a
                                  href={`${basePath}fn/${encodeURIComponent(id)}`}
                                  title={`${importPath} · ${symbol}`}
                                >
                                  {title}
                                </a>
                              </li>
                            ))}
                          </ul>
                        </details>
                      ) : null}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
