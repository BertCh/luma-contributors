// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const RAW_TEXT_TAGS = new Set([
  'iframe',
  'noembed',
  'noframes',
  'noscript',
  'script',
  'style',
  'textarea',
  'title',
  'xmp'
]);
const JAVASCRIPT_TYPES = new Set([
  'application/ecmascript',
  'application/javascript',
  'application/x-ecmascript',
  'application/x-javascript',
  'text/ecmascript',
  'text/javascript',
  'text/javascript1.0',
  'text/javascript1.1',
  'text/javascript1.2',
  'text/javascript1.3',
  'text/javascript1.4',
  'text/javascript1.5',
  'text/jscript',
  'text/livescript',
  'text/x-ecmascript',
  'text/x-javascript'
]);

function getInlineScriptKind(attributes) {
  const attributePattern = /([^\t\n\f\r "'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
  let type;
  let language;
  let noModule = false;
  for (const [, name, doubleQuoted, singleQuoted, unquoted] of attributes.matchAll(
    attributePattern
  )) {
    const attribute = name.toLowerCase();
    if (attribute === 'src') return undefined;
    const value = (doubleQuoted ?? singleQuoted ?? unquoted ?? '').toLowerCase();
    if (attribute === 'type') type ??= value.trim();
    if (attribute === 'language') language ??= value;
    if (attribute === 'nomodule') noModule = true;
  }
  if (type === 'module') return 'module';
  const scriptType = type ?? (language ? `text/${language}` : '');
  // In browsers that support module imports, a classic script with nomodule is skipped.
  if (!noModule && (!scriptType || JAVASCRIPT_TYPES.has(scriptType))) return 'classic';
  return undefined;
}

// Keep HTML context when extracting scripts. A <script> spelling in a comment, quoted attribute,
// template or raw-text element has no executable body there.
export function* getInlineJavaScriptScripts(html) {
  const tags =
    /<!--[\s\S]*?(?:--!?>|$)|<[!?](?:"[^"]*"|'[^']*'|[^'">])*?>|<(\/?)([a-z][^\s/<>]*)(?=[\s/>])((?:"[^"]*"|'[^']*'|[^'">])*)>/gi;
  let templateDepth = 0;
  for (let tag = tags.exec(html); tag; tag = tags.exec(html)) {
    const [, closing, tagName, attributes] = tag;
    if (!tagName) continue;
    const name = tagName.toLowerCase();
    if (name === 'template') {
      templateDepth = Math.max(0, templateDepth + (closing ? -1 : 1));
    }
    if (closing || !RAW_TEXT_TAGS.has(name)) continue;

    const bodyStart = tags.lastIndex;
    const closeTag = new RegExp(`</${name}(?=[\\s/>])[^>]*>`, 'gi');
    closeTag.lastIndex = bodyStart;
    const end = closeTag.exec(html);
    // With no closing script tag the HTML parser does not execute the unfinished element.
    if (!end) return;
    tags.lastIndex = closeTag.lastIndex;

    const kind = name === 'script' && templateDepth === 0 && getInlineScriptKind(attributes);
    if (kind) {
      const lineOffset = (html.slice(0, bodyStart).match(/\r\n|[\n\r\u2028\u2029]/g) ?? []).length;
      yield {sourceText: html.slice(bodyStart, end.index), lineOffset, kind};
    }
  }
}
