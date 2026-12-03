// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Fragment, type CSSProperties} from 'react';
import {getPublicUrl} from '../../../public-url';
import {getRunPosterFilename} from './display';

// Vite expands a key-only glob to filenames without importing the public assets as modules.
const shippedPosters = new Set(
  Object.keys(import.meta.glob('./*.webp', {base: '../../../../public/runs'}))
);

function getShippedPosterUrl(filename: string): string | null {
  return shippedPosters.has(`./${filename}`) ? getPublicUrl(`runs/${filename}`) : null;
}

/** Both themes are in the HTML. The catalog styles select a size-specific capture when available. */
export function RunSnapshot({entryId, hero}: {entryId: string; hero: boolean}) {
  const variantSize = hero ? 'hero' : 'compact';
  const posters = (['dark', 'light'] as const).map(theme => ({
    theme,
    cardUrl: getShippedPosterUrl(getRunPosterFilename(entryId, theme, 'card')),
    variantUrl: getShippedPosterUrl(getRunPosterFilename(entryId, theme, variantSize))
  }));
  const sized = posters.some(({variantUrl}) => variantUrl !== null);
  return (
    <div className="run-snapshot" data-sized={sized || undefined} data-hero={hero || undefined}>
      {posters.map(({theme, cardUrl, variantUrl}) => (
        <Fragment key={theme}>
          {cardUrl ? (
            <img
              className={`run-snapshot-${theme}`}
              src={cardUrl}
              width={640}
              height={360}
              alt=""
              loading="lazy"
              decoding="async"
            />
          ) : null}
          {variantUrl ? (
            <span
              className={`run-snapshot-variant run-snapshot-${theme}`}
              style={{'--run-poster-variant': `url("${variantUrl}")`} as CSSProperties}
              aria-hidden="true"
            />
          ) : null}
        </Fragment>
      ))}
    </div>
  );
}
