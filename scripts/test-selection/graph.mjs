// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash, randomUUID} from 'node:crypto';
import {
  mkdirSync,
  readFileSync,
  realpathSync,
  readdirSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync
} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname, isAbsolute, join, posix, relative, resolve, sep} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

/** @typedef {'static'|'side-effect'|'dynamic'|'type'|'type-reference'|'require'|'url'|'reference'} ImportKind */
/** @typedef {{specifier: string, names: '*' | string[], kind: ImportKind, requiredNames?: string[]}} ImportRecord */
/** @typedef {'static'|'type'} ExportKind */
/** @typedef {{name: string, kind: ExportKind}} LocalExport */
/** @typedef {{specifier: string, name: string, imported: string, kind: ExportKind}} NamedExport */
/** @typedef {{specifier: string, kind: ExportKind}} StarExport */
/**
 * @typedef {object} FileRecord
 * @property {string} path
 * @property {number} size
 * @property {number} mtimeMs
 * @property {string} hash
 * @property {ImportRecord[]} imports
 * @property {NamedExport[]} namedReexports
 * @property {StarExport[]} starReexports
 * @property {LocalExport[]} localExports
 * @property {boolean} ownCode
 * @property {string[][]} globs Each call has its own include and exclude patterns.
 * @property {(string|null)[]} [globBases] Optional Vite base per glob call.
 * @property {boolean[]} globModuleLoads Whether each glob loads modules rather than bytes or URLs.
 * @property {string[]} literals Repository-relative literal paths.
 * @property {string[]} [directoryLiterals] Paths used by a directory-reading API.
 * @property {boolean} [commonJs]
 * @property {boolean} usesFileSystem
 * @property {{specifier: string, kind: ImportKind, prefix?: string}[]} [dynamicImports]
 * @property {boolean} containsWgsl
 * @property {number} parseDiagnostics
 */
/** @typedef {'all'|'specific'|'structure'} WatchKind */
/** @typedef {{kind?: WatchKind}} WatchOptions */
/** @typedef {{file: string, specifier: string, candidates: string[]}} UnresolvedImport */
/** @typedef {{files: number, parsed: number, reused: number, edges: number, unresolved: number, buildMilliseconds: number, cacheHit: boolean}} GraphStats */
/** @typedef {{chain: string[], kind: 'import'|'forward'|'broken'|'type-reference'}} StructuralVisit */
/** @typedef {{status: 'M'|'A'|'D', previousExportNames?: string[]}} ExportHistory */
/**
 * @typedef {object} DependencyGraph
 * @property {Map<string, FileRecord>} files
 * @property {(path: string, options?: {symbols?: string[], includeGlobs?: boolean, includeStructureWatches?: boolean, includeTransitiveWholeImports?: boolean, includeBarrelConsumers?: boolean, includeByteReaders?: boolean, includeTypeReferences?: boolean}) => Set<string>} importersOf
 * @property {(path: string, options?: WatchOptions) => Set<string>} watchersOf Defaults to both structure and specific watches.
 * @property {UnresolvedImport[]} unresolved
 * @property {{file: string, specifier: string, kind: ImportKind, prefix?: string, reason: 'unresolved-dynamic'}[]} [dynamicImports]
 * @property {{path: string, realPath: string|null, reason: string}[]} [outsideRepository]
 * @property {(path: string) => Set<string>} [syntacticImportersOf] Direct import and re-export sites before origin tracing.
 * @property {(path: string) => Set<string>} [reexportersOf] Direct forwarding sites, including missing candidates.
 * @property {(path: string, previousNames: string[] | undefined, options?: {includeTypeReferences?: boolean, history?: Map<string, ExportHistory>}) => Map<string, StructuralVisit>} [structuralConsumersOf] Reached import and forwarding sites.
 * @property {(path: string, options?: {direct?: boolean}) => Set<string>} [typeReferenceImportersOf]
 * @property {(path: string, importer: string) => 'structure'|'specific'|undefined} [globWatchKindOf]
 * @property {(path: string) => Set<string>} [deletedImportersOf] Includes candidates that were outranked by existing fallbacks.
 * @property {(path: string) => string} [canonicalPath] Maps an existing target to its repository spelling.
 * @property {GraphStats} [stats]
 * @property {(path: string) => boolean} [hasFile]
 * @property {(path: string, options?: WatchOptions) => Map<string, string[]>} [watchEntries]
 * @property {(path: string) => boolean | undefined} [exportsChanged] Compares a reparse with its previous cached record when available.
 * @property {(path: string) => string[] | undefined} [previousExportNames] Previous cached export names for explicitly changed or reparsed files.
 * @property {(path: string, importer: string) => string | undefined} [barrelThrough]
 */

const SCHEMA_VERSION = 8;
const GRAPH_ROOTS = [
  'modules',
  'test',
  'examples/deck',
  'examples/perception',
  'website',
  'scripts'
];
const STRUCTURE_ROOTS = new Set([
  '.',
  'modules',
  'docs',
  'docs/api',
  'dev-docs',
  'website',
  'website/src',
  'scripts',
  'examples'
]);
const STRUCTURE_FILE_COUNT = 100;
const SKIP_DIRECTORIES = new Set(['node_modules', 'dist', '.git', '.typecheck']);
const CODE_FILE = /\.(?:[cm]?[jt]s|[jt]sx)$/;
const TYPE_EXTENSIONS = [
  '.ts',
  '.tsx',
  '.d.ts',
  '.mts',
  '.cts',
  '.js',
  '.jsx',
  '.mjs',
  '.cjs',
  '.json'
];
const VITE_EXTENSIONS = ['.mjs', '.js', '.mts', '.ts', '.jsx', '.tsx', '.json', '.cjs', '.cts'];
const SOURCE_EXTENSIONS = {
  '.js': ['.ts', '.tsx', '.d.ts'],
  '.jsx': ['.tsx', '.ts', '.d.ts'],
  '.mjs': ['.mts', '.d.mts'],
  '.cjs': ['.cts', '.d.cts']
};
const ROOT_LITERAL =
  /^(?:(?:modules|docs|dev-docs|website|scripts|examples|test|\.github)\/|(?:README\.md|AGENTS\.md|CHANGELOG\.md|THIRD-PARTY-DATA\.md|package\.json|tsconfig[^/]*\.json|vitest\.config\.ts|biome\.jsonc?|yarn\.lock)$)/;
const RELATIVE_LITERAL = /^\.\.?\//;
// Include the tags and fragment syntax accepted by check-wgsl-identifiers, as well
// as common shader-builder tokens that can occur without an entry point.
const WGSL_MARKER =
  /\/\*\s*wgsl\s*\*\/|\bwgsl\s*`|@(?:compute|vertex|fragment|workgroup_size)\b|@(?:group|binding|builtin|location|align|size|interpolate)\s*\(|\b(?:var|array|vec[234]|mat[234]x[234])\s*<|\b(?:fn|struct)\s+[\w\p{L}]+|:\s*(?:f32|u32|i32|f16|vec[234]|mat[234])\b|\b(?:textureLoad|workgroupBarrier|storageBarrier|createWGSLKernelNode)\b/u;
const FILE_SYSTEM_USE =
  /['"](?:node:)?fs(?:\/promises)?['"]|\b(?:readFileSync|readdirSync|readdir|opendir)\b/;
const DIRECTORY_FUNCTIONS = new Set(['readdirSync', 'readdir', 'opendir', 'opendirSync']);
const PATH_FUNCTIONS = new Set([
  'resolve',
  'join',
  'readFileSync',
  'readFile',
  'existsSync',
  ...DIRECTORY_FUNCTIONS
]);
const BYTE_QUERY = /[?&](?:raw|url)(?:[=&]|$)/;
const VITEST_IMPORTS = new Set(['importActual', 'importMock', 'mock']);
const NESTED_IMPORT_TOKENS =
  /\bimport\s*[.(\/]|\brequire\s*[(\/]|\bnew\s*(?:URL\b|\/)|\bvi\s*[?.\/]/;

const localRequire = createRequire(import.meta.url);
const hashContent = contents => createHash('sha1').update(contents).digest('hex');
const isTestFile = path => /(?:^|\/)test\//.test(path) || /\.spec\.[^/]+$/.test(path);

/** @param {string} path @returns {boolean} */
export function isCodeFile(path) {
  return CODE_FILE.test(path) && !/\.d\.[cm]?ts$/.test(path);
}

/** @param {string} path @returns {string} */
export function normalizePath(path) {
  if (!/\\|\/\/|(?:^|\/)\.\.?(?:\/|$)|\/$/.test(path)) return path;
  return posix.normalize(path.replaceAll('\\', '/')).replace(/\/$/, '');
}

function isRepoPath(path) {
  return path && path !== '..' && !path.startsWith('../') && !posix.isAbsolute(path);
}

function repoPath(root, file) {
  return relative(root, file).split(sep).join('/');
}

/** @param {string} pattern @returns {string[]} */
export function braceAlternatives(pattern) {
  const group = /\{([^{}]*,[^{}]*)\}/.exec(pattern);
  if (!group) return [pattern];
  const suffix = pattern.slice(group.index + group[0].length);
  return group[1]
    .split(',')
    .flatMap(choice => braceAlternatives(pattern.slice(0, group.index) + choice + suffix));
}

function globExpression(pattern) {
  return pattern
    .split('/')
    .map((segment, index, segments) => {
      if (segment === '**') return index === segments.length - 1 ? '.*' : '(?:[^/]+/)*';
      const expression = segment.replace(/\[([^\]]+)\]|[.*+?^$${}()|[\]\\]/g, (token, contents) => {
        if (contents) {
          const negated = contents.startsWith('!') || contents.startsWith('^');
          const members = (negated ? contents.slice(1) : contents).replace(/[\[\\]/g, '\\$&');
          if (members) {
            const range = `[${negated ? '^' : ''}${members}]`;
            try {
              new RegExp(range);
              return range;
            } catch {
              // Invalid classes are literal text.
            }
          }
        }
        if (token === '*') return '[^/]*';
        if (token === '?') return '[^/]';
        return token.replace(/[.*+?^$${}()|[\]\\]/g, '\\$&');
      });
      return index < segments.length - 1 ? expression + '/' : expression;
    })
    .join('');
}

/** Compile a repository-relative glob. A leading bang inverts the match.
 * @param {string} pattern
 * @returns {(path: string) => boolean}
 */
export function compileGlob(pattern) {
  const exclude = pattern.startsWith('!');
  const body = normalizePath(exclude ? pattern.slice(1) : pattern);
  const expression = new RegExp(`^(?:${braceAlternatives(body).map(globExpression).join('|')})$`);
  return path => expression.test(path) !== exclude;
}

/** @param {string} path @param {string} pattern @returns {boolean} */
export function matchesGlob(path, pattern) {
  return compileGlob(pattern)(path);
}

function loadTypeScript(root) {
  try {
    return createRequire(join(root, 'package.json'))('typescript');
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error;
    return localRequire('typescript');
  }
}

function readResolutionConfig(root, typescript, fileSystem) {
  const testConfig = join(root, 'tsconfig.test.json');
  const configPath =
    fileSystem.lookup('tsconfig.test.json')?.directory === false
      ? testConfig
      : join(root, 'tsconfig.json');
  const contents = new Map();
  function lookup(absolute) {
    const path = repoPath(root, absolute) || '.';
    return isRepoPath(path) ? fileSystem.lookup(path) : undefined;
  }
  const readFile = path => {
    const entry = lookup(path);
    if (!entry || entry.directory) return undefined;
    const text = readFileSync(fileSystem.absolute(entry.path), 'utf8');
    contents.set(path, text);
    return text;
  };
  const {config} = typescript.readConfigFile(configPath, readFile);
  // An empty directory reader keeps TypeScript from discovering a project. Only its
  // config parser and extends resolution are needed here.
  const {options} = typescript.parseJsonConfigFileContent(
    config ?? {},
    {
      useCaseSensitiveFileNames: typescript.sys.useCaseSensitiveFileNames,
      fileExists: path => lookup(path)?.directory === false,
      readFile,
      readDirectory: () => []
    },
    root,
    {},
    configPath
  );
  const baseUrl = options.baseUrl ?? options.pathsBasePath ?? root;
  const aliases = Object.entries(options.paths ?? {})
    .map(([pattern, targets]) => {
      const star = pattern.indexOf('*');
      return {
        pattern,
        star,
        prefix: pattern.slice(0, star),
        suffix: pattern.slice(star + 1),
        targets
      };
    })
    .sort(
      (left, right) =>
        Number(left.star >= 0) - Number(right.star >= 0) || right.prefix.length - left.prefix.length
    );
  const key = `${typescript.version}:${hashContent(JSON.stringify([...contents].sort()))}`;
  return {aliases, baseUrl, key, options};
}

function createFileSystem(root) {
  const physicalRoot = realpathSync.native(root);
  const prefix = physicalRoot + '/';
  const rootEntry = {path: '.', directory: true};
  const lookups = new Map([['.', rootEntry]]);
  const directories = new Map();
  const foldedNames = new Map();
  const directoryIdentities = new Map([['.', '.']]);
  const stats = new Map();
  const outside = new Map();
  const missing = error => error.code === 'ENOENT' || error.code === 'ENOTDIR';
  const absolute = path => (path === '.' ? physicalRoot : prefix + path);

  function flag(path, realPath, reason) {
    outside.set(path, {path, realPath, reason});
  }

  function entries(directory) {
    if (!directories.has(directory)) {
      let children = [];
      try {
        children = readdirSync(absolute(directory), {withFileTypes: true});
      } catch (error) {
        if (!missing(error))
          flag(directory, absolute(directory), error.code ?? 'Cannot read directory');
      }
      directories.set(directory, new Map(children.map(child => [child.name, child])));
    }
    return directories.get(directory);
  }

  function lookup(path) {
    if (lookups.has(path)) return lookups.get(path);
    const slash = path.lastIndexOf('/');
    const parent = lookup(slash < 0 ? '.' : path.slice(0, slash));
    const name = path.slice(slash + 1);
    let result;
    if (parent?.directory) {
      const siblings = entries(parent.path);
      let child = siblings.get(name);
      if (!child) {
        // Directory entries provide the tracked spelling. A case-folded match
        // is usable only if the filesystem accepts the requested spelling.
        if (!foldedNames.has(parent.path)) {
          foldedNames.set(
            parent.path,
            new Map(
              [...siblings].map(([name, entry]) => [name.normalize('NFC').toLowerCase(), entry])
            )
          );
        }
        const folded = foldedNames.get(parent.path).get(name.normalize('NFC').toLowerCase());
        if (folded) {
          try {
            if (statSync(absolute(posix.join(parent.path, name)), {throwIfNoEntry: false}))
              child = folded;
          } catch (error) {
            if (!missing(error)) flag(path, null, error.code ?? 'Cannot resolve case alias');
          }
        }
      }
      if (child) {
        const physical = parent.path === '.' ? child.name : `${parent.path}/${child.name}`;
        if (child.isSymbolicLink()) {
          try {
            const target = realpathSync.native(absolute(physical));
            if (target === physicalRoot) result = rootEntry;
            else if (target.startsWith(prefix)) result = lookup(target.slice(prefix.length));
            else flag(path, target, 'Real path is outside the repository');
          } catch (error) {
            if (!missing(error)) flag(path, null, error.code ?? 'Cannot resolve symbolic link');
          }
        } else if (child.isDirectory() || child.isFile()) {
          result = {path: physical, directory: child.isDirectory()};
        }
      }
    }
    lookups.set(path, result);
    return result;
  }

  function canonical(path) {
    return lookup(path)?.path;
  }

  function directoryIdentity(path) {
    if (directoryIdentities.has(path)) return directoryIdentities.get(path);
    const entry = lookup(path);
    const identity = entry?.directory
      ? entry.path
      : outside.has(path)
        ? path
        : missingIdentity(path);
    directoryIdentities.set(path, identity);
    return identity;
  }

  function missingIdentity(path) {
    const slash = path.lastIndexOf('/');
    if (slash < 0) return path;
    const parent = path.slice(0, slash);
    const identity = directoryIdentity(parent);
    if (identity === parent) return path;
    const name = path.slice(slash + 1);
    return identity === '.' ? name : `${identity}/${name}`;
  }

  function stat(path) {
    const target = canonical(path);
    if (target === undefined) return undefined;
    if (!stats.has(target)) stats.set(target, statSync(absolute(target), {throwIfNoEntry: false}));
    return stats.get(target);
  }

  function* walk(path, skipWebsitePublic = false) {
    const current = lookup(path);
    if (!current?.directory) return;
    for (const entry of entries(current.path).values()) {
      const child = path === '.' ? entry.name : `${path}/${entry.name}`;
      if (entry.isDirectory()) {
        if (!SKIP_DIRECTORIES.has(entry.name) && !(skipWebsitePublic && child === 'website/public'))
          yield* walk(child, skipWebsitePublic);
      } else if (entry.isFile()) {
        // This Dirent is already rooted in a contained canonical directory.
        lookups.set(child, {
          path: current.path === '.' ? entry.name : `${current.path}/${entry.name}`,
          directory: false
        });
        yield child;
      } else if (entry.isSymbolicLink()) {
        const target = lookup(child);
        if (target && !target.directory) yield child;
      }
    }
  }

  return {lookup, stat, walk, canonical, missingIdentity, outside, absolute};
}

function matchingAlias(aliases, specifier) {
  return aliases.find(
    ({pattern, star, prefix, suffix}) =>
      pattern === specifier ||
      (star >= 0 &&
        specifier.length >= prefix.length + suffix.length &&
        specifier.startsWith(prefix) &&
        specifier.endsWith(suffix))
  );
}

function workspaceTargets(fileSystem) {
  const packages = new Map();
  return specifier => {
    const match = /^(@luma-contributors\/[^/]+)(?:\/(.*))?$/.exec(specifier);
    if (!match) return [];
    const [, name, subpath] = match;
    if (!packages.has(name)) {
      const directory =
        fileSystem.canonical(`node_modules/${name}`) ??
        `modules/${name.slice(name.indexOf('/') + 1)}`;
      let metadata;
      if (fileSystem.stat(`${directory}/package.json`)?.isFile()) {
        try {
          const manifest = fileSystem.canonical(`${directory}/package.json`);
          metadata = manifest && JSON.parse(readFileSync(fileSystem.absolute(manifest), 'utf8'));
        } catch (error) {
          if (!(error instanceof SyntaxError)) throw error;
        }
      }
      packages.set(name, metadata?.name === name ? {directory, metadata} : null);
    }
    const workspace = packages.get(name);
    if (!workspace) return [];
    const {directory, metadata} = workspace;
    const exportName = subpath ? `./${subpath}` : '.';
    const exports = metadata.exports;
    const entries =
      exports &&
      typeof exports === 'object' &&
      Object.keys(exports).some(key => key.startsWith('.'))
        ? exports
        : {'.': exports};
    const wildcard = Object.keys(entries)
      .filter(key => key.includes('*'))
      .map(pattern => {
        const [prefix, suffix] = pattern.split('*');
        return {pattern, prefix, suffix, star: prefix.length};
      })
      .sort((left, right) => right.prefix.length - left.prefix.length);
    const alias = matchingAlias(wildcard, exportName);
    const matched =
      alias && exportName.slice(alias.prefix.length, exportName.length - alias.suffix.length);
    const entry = entries[exportName] ?? (alias ? entries[alias.pattern] : undefined);
    function* targets(value) {
      if (typeof value === 'string') yield value.replace('*', () => matched ?? '');
      else if (value && typeof value === 'object') {
        for (const child of Object.values(value)) yield* targets(child);
      }
    }
    const declared = [
      ...new Set(targets(entry ?? (!subpath && (metadata.module ?? metadata.main))))
    ];
    if (!declared.length) return [[join(directory, subpath ?? 'src/index')]];
    return declared.map(path => {
      // Prefer the working source to a prebuilt output for each export condition.
      const source = path
        .replace(/^(?:\.\/)?dist\//, 'src/')
        .replace(/\.d\.[cm]?ts$|\.[cm]?js$/, '');
      const choices = /^(?:\.\/)?dist\//.test(path) ? [source, path] : [path];
      return choices.map(choice => normalizePath(posix.join(directory, choice)));
    });
  };
}

function createResolver(root, {aliases, baseUrl, options}, typescript, fileSystem) {
  const resolved = new Map();
  const resolveWorkspace = workspaceTargets(fileSystem);

  const compilerCache = typescript.createModuleResolutionCache(root, path => path, options);
  const rootPrefix = root.endsWith('/') ? root : root + '/';
  const physicalPrefix = fileSystem.absolute('.') + '/';
  function inRepository(absolute) {
    if (absolute === root || absolute === fileSystem.absolute('.')) return '.';
    if (absolute.startsWith(rootPrefix)) return absolute.slice(rootPrefix.length);
    if (absolute.startsWith(physicalPrefix)) return absolute.slice(physicalPrefix.length);
    return undefined;
  }
  const compilerHost = {
    fileExists(absolute) {
      const path = inRepository(absolute);
      const entry = path && fileSystem.lookup(path);
      return Boolean(entry && !entry.directory);
    },
    directoryExists(absolute) {
      const path = inRepository(absolute);
      return Boolean(path && fileSystem.lookup(path)?.directory);
    },
    readFile(absolute) {
      const path = inRepository(absolute);
      const entry = path && fileSystem.lookup(path);
      if (entry && !entry.directory) return readFileSync(fileSystem.absolute(entry.path), 'utf8');
      return undefined;
    }
  };

  function* viteCandidates(base, exact) {
    yield base;
    if (exact) return;
    const extension = posix.extname(base);
    for (const suffix of SOURCE_EXTENSIONS[extension] ?? []) {
      if (!suffix.startsWith('.d.')) yield base.slice(0, -extension.length) + suffix;
    }
    if (TYPE_EXTENSIONS.includes(extension) || /\.d\.[cm]?ts$/.test(base)) return;
    for (const suffix of VITE_EXTENSIONS) yield base + suffix;
  }

  function viteTarget(bases, kind, candidates, packages = new Set()) {
    const exact = kind === 'url' || kind === 'reference';
    for (const base of bases) {
      if (!isRepoPath(base)) continue;
      for (const candidate of viteCandidates(base, exact)) {
        const entry = fileSystem.lookup(candidate);
        if (entry && (!entry.directory || kind === 'url')) return entry.path;
        if (!entry) candidates.add(candidate);
      }
      if (exact || TYPE_EXTENSIONS.includes(posix.extname(base))) continue;
      const manifest = `${base}/package.json`;
      const entry = fileSystem.lookup(manifest);
      if (entry && !entry.directory && !packages.has(entry.path)) {
        packages.add(entry.path);
        try {
          const metadata = JSON.parse(readFileSync(fileSystem.absolute(entry.path), 'utf8'));
          let target = metadata.exports?.['.'] ?? metadata.exports;
          while (target && typeof target === 'object') {
            target =
              target.browser ?? target.import ?? target.module ?? target.default ?? target.require;
          }
          target = typeof target === 'string' ? target : (metadata.module ?? metadata.main);
          if (typeof target === 'string') {
            const selected = viteTarget(
              [normalizePath(posix.join(base, target))],
              kind,
              candidates,
              packages
            );
            if (selected) return selected;
          }
        } catch (error) {
          if (!(error instanceof SyntaxError)) throw error;
        }
      }
      for (const suffix of VITE_EXTENSIONS) {
        const candidate = `${base}/index${suffix}`;
        const entry = fileSystem.lookup(candidate);
        if (!entry) candidates.add(candidate);
        else if (!entry.directory) return entry.path;
      }
    }
    return undefined;
  }

  function compilerTarget(kind, importer, specifier, candidates) {
    const {resolvedModule, failedLookupLocations} = typescript.resolveModuleName(
      specifier,
      rootPrefix + importer,
      options,
      compilerHost,
      compilerCache,
      undefined,
      kind === 'require' ? typescript.ModuleKind.CommonJS : undefined
    );
    const resolvedPath = resolvedModule && inRepository(resolvedModule.resolvedFileName);
    for (const absolute of failedLookupLocations ?? []) {
      const candidate = inRepository(absolute);
      if (candidate && !candidate.includes('/node_modules/')) candidates.add(candidate);
    }
    return resolvedPath && fileSystem.canonical(resolvedPath);
  }

  function resolveFiles(bases, kind, bytes, importer, specifier) {
    const candidates = new Set();
    const vite = viteTarget(bases, kind, candidates);
    const compiler =
      kind !== 'url' && kind !== 'reference' && !bytes && specifier
        ? compilerTarget(kind, importer, specifier, candidates)
        : undefined;
    const targets = vite ? [vite] : [];
    if (compiler && compiler !== vite) targets.push(compiler);
    return {targets, candidates: [...candidates]};
  }

  return (path, specifier, kind) => {
    const bytes = BYTE_QUERY.test(specifier);
    if (kind === 'url') {
      let base;
      try {
        const url = new URL(specifier, pathToFileURL(join(root, path)));
        if (url.protocol !== 'file:') return null;
        base = repoPath(root, fileURLToPath(url)) || '.';
      } catch {
        return null;
      }
      const key = `url\0${base}`;
      if (!resolved.has(key)) resolved.set(key, resolveFiles([base], kind, bytes));
      return resolved.get(key);
    }
    const spec = specifier.split('?')[0];
    const mode =
      kind === 'reference' ? 'reference' : bytes ? 'bytes' : kind === 'require' ? 'require' : '';
    if (
      spec.startsWith('/') ||
      RELATIVE_LITERAL.test(spec) ||
      spec === '.' ||
      spec === '..' ||
      kind === 'reference'
    ) {
      const base = normalizePath(
        spec.startsWith('/') ? spec.slice(1) : posix.join(posix.dirname(path), spec)
      );
      const project =
        spec.startsWith('/src/') && /^(website|examples\/deck\/[^/]+)\//.exec(path)?.[1];
      const bases = project ? [base, posix.join(project, base)] : [base];
      const key = `${mode}\0relative\0${bases.join('\0')}`;
      if (!resolved.has(key)) {
        const compilerSpecifier = spec.startsWith('/') ? rootPrefix + bases.at(-1) : spec;
        resolved.set(key, resolveFiles(bases, kind, bytes, path, compilerSpecifier));
      }
      return resolved.get(key);
    }
    const key = `${mode}\0${spec}`;
    if (resolved.has(key)) return resolved.get(key);
    const alias = matchingAlias(aliases, spec);
    const wildcard =
      alias?.star >= 0 ? spec.slice(alias.prefix.length, spec.length - alias.suffix.length) : '';
    const aliasTargets =
      alias?.targets.map(target =>
        repoPath(
          root,
          resolve(
            baseUrl,
            target.replace('*', () => wildcard)
          )
        )
      ) ?? [];
    let result = alias ? resolveFiles(aliasTargets, kind, bytes, path, spec) : null;
    if (!result?.targets.length) {
      const workspace = resolveWorkspace(spec);
      if (workspace.length) {
        const variants = workspace.map((bases, index) =>
          resolveFiles(bases, kind, bytes, path, index === 0 && !alias ? spec : undefined)
        );
        result = {
          targets: [...new Set(variants.flatMap(variant => variant.targets))],
          candidates: [
            ...new Set([
              ...(result?.candidates ?? []),
              ...variants.flatMap(variant => variant.candidates)
            ])
          ]
        };
      }
    }
    resolved.set(key, result);
    return result;
  };
}

function literalText(typescript, node) {
  return node &&
    (typescript.isStringLiteral(node) || typescript.isNoSubstitutionTemplateLiteral(node))
    ? node.text
    : undefined;
}

function isImportMeta(typescript, node) {
  return (
    typescript.isMetaProperty(node) &&
    node.keywordToken === typescript.SyntaxKind.ImportKeyword &&
    node.name.text === 'meta'
  );
}

function isImportMetaProperty(typescript, node, property) {
  return (
    node &&
    typescript.isPropertyAccessExpression(node) &&
    node.name.text === property &&
    isImportMeta(typescript, node.expression)
  );
}

/** @param {Map<string, ExportKind>} kinds @param {string} name @param {ExportKind} kind */
function addExportKind(kinds, name, kind) {
  if (!kinds.has(name) || kind === 'static') kinds.set(name, kind);
}

function recordImport(typescript, record, clause, specifier, bindingsByName) {
  if (!clause) {
    record.imports.push({specifier, names: '*', kind: 'side-effect'});
    return;
  }
  const bindings = clause.namedBindings;
  const namespace = bindings && typescript.isNamespaceImport(bindings);
  const kind = clause.isTypeOnly ? 'type' : 'static';
  if (clause.name) addExportKind(bindingsByName, clause.name.text, kind);
  if (namespace) {
    addExportKind(bindingsByName, bindings.name.text, kind);
  } else {
    for (const binding of bindings?.elements ?? []) {
      addExportKind(bindingsByName, binding.name.text, binding.isTypeOnly ? 'type' : kind);
    }
  }
  if (clause.name || namespace) {
    if (clause.name && kind === 'static') {
      // Keep the existing whole-module route while recording the names ESM must resolve.
      const requiredNames = ['default'];
      if (bindings && typescript.isNamedImports(bindings)) {
        for (const binding of bindings.elements) {
          if (!binding.isTypeOnly) requiredNames.push((binding.propertyName ?? binding.name).text);
        }
      }
      record.imports.push({specifier, names: '*', kind, requiredNames});
    } else {
      record.imports.push({specifier, names: '*', kind});
    }
    return;
  }
  const values = [];
  const types = [];
  for (const binding of bindings?.elements ?? []) {
    (clause.isTypeOnly || binding.isTypeOnly ? types : values).push(
      (binding.propertyName ?? binding.name).text
    );
  }
  if (values.length || !types.length) {
    record.imports.push({specifier, names: values, kind: clause.isTypeOnly ? 'type' : 'static'});
  }
  if (types.length) record.imports.push({specifier, names: types, kind: 'type'});
}

function recordExports(typescript, record, statement, localAliases) {
  const clause = statement.exportClause;
  const specifier = literalText(typescript, statement.moduleSpecifier);
  const kind = statement.isTypeOnly ? 'type' : 'static';
  if (specifier === undefined) {
    if (clause && typescript.isNamedExports(clause)) {
      for (const binding of clause.elements) {
        localAliases.push({
          name: binding.name.text,
          localName: (binding.propertyName ?? binding.name).text,
          kind: binding.isTypeOnly ? 'type' : kind
        });
      }
    }
    return;
  }
  if (!clause) {
    record.starReexports.push({specifier, kind});
    if (kind === 'type') record.imports.push({specifier, names: '*', kind});
  } else if (typescript.isNamespaceExport(clause)) {
    record.namedReexports.push({specifier, name: clause.name.text, imported: '*', kind});
    if (kind === 'type') record.imports.push({specifier, names: '*', kind});
  } else {
    if (!clause.elements.length) {
      record.imports.push({specifier, names: '*', kind: kind === 'type' ? 'type' : 'side-effect'});
    }
    for (const binding of clause.elements) {
      const imported = (binding.propertyName ?? binding.name).text;
      const bindingKind = binding.isTypeOnly ? 'type' : kind;
      record.namedReexports.push({specifier, name: binding.name.text, imported, kind: bindingKind});
      if (bindingKind === 'type')
        record.imports.push({specifier, names: [imported], kind: bindingKind});
    }
  }
}

function parseStatements(typescript, sourceFile, record) {
  const bindingsByName = new Map();
  const locals = new Map();
  const localAliases = [];
  function addVariableBinding(binding, exported) {
    if (typescript.isIdentifier(binding)) {
      addExportKind(bindingsByName, binding.text, 'static');
      if (exported) addExportKind(locals, binding.text, 'static');
    } else {
      for (const element of binding.elements) {
        if (element.name) addVariableBinding(element.name, exported);
      }
    }
  }
  for (const statement of sourceFile.statements) {
    const imports = typescript.isImportDeclaration(statement);
    const exports = typescript.isExportDeclaration(statement);
    if (
      !(exports && statement.moduleSpecifier) &&
      !(imports && statement.importClause) &&
      !typescript.isTypeAliasDeclaration(statement) &&
      !typescript.isInterfaceDeclaration(statement)
    ) {
      record.ownCode = true;
    }
    if (imports) {
      const specifier = literalText(typescript, statement.moduleSpecifier);
      if (specifier !== undefined)
        recordImport(typescript, record, statement.importClause, specifier, bindingsByName);
    } else if (typescript.isImportEqualsDeclaration(statement)) {
      if (typescript.isExternalModuleReference(statement.moduleReference)) {
        const specifier = literalText(typescript, statement.moduleReference.expression);
        if (specifier !== undefined) {
          record.imports.push({
            specifier,
            names: '*',
            kind: statement.isTypeOnly ? 'type' : 'require'
          });
        }
      }
    } else if (exports) {
      recordExports(typescript, record, statement, localAliases);
    } else if (typescript.isExportAssignment(statement)) {
      const name = statement.isExportEquals ? 'export=' : 'default';
      if (typescript.isIdentifier(statement.expression)) {
        localAliases.push({name, localName: statement.expression.text, kind: 'static'});
      } else {
        addExportKind(locals, name, 'static');
      }
    }
    const exported = statement.modifiers?.some(
      ({kind}) => kind === typescript.SyntaxKind.ExportKeyword
    );
    const kind =
      typescript.isTypeAliasDeclaration(statement) ||
      typescript.isInterfaceDeclaration(statement) ||
      (typescript.isImportEqualsDeclaration(statement) && statement.isTypeOnly)
        ? 'type'
        : 'static';
    const localName =
      statement.name && typescript.isIdentifier(statement.name) ? statement.name.text : undefined;
    if (localName !== undefined) addExportKind(bindingsByName, localName, kind);
    if (typescript.isVariableStatement(statement)) {
      for (const declaration of statement.declarationList.declarations) {
        addVariableBinding(declaration.name, exported);
      }
    } else if (exported) {
      const name = statement.modifiers.some(
        ({kind}) => kind === typescript.SyntaxKind.DefaultKeyword
      )
        ? 'default'
        : localName;
      if (name !== undefined) addExportKind(locals, name, kind);
    }
  }
  for (const {name, localName, kind} of localAliases) {
    addExportKind(locals, name, kind === 'type' ? kind : (bindingsByName.get(localName) ?? kind));
  }
  record.localExports = [...locals].map(([name, kind]) => ({name, kind}));
}

function parseExpressions(typescript, sourceFile, record, harvest, scanImports, scanBindings) {
  const {SyntaxKind} = typescript;
  const scanJsDoc = scanImports && /\.(?:[cm]?js|jsx)$/.test(record.path);
  const literals = new Set();
  const directories = new Set();
  const scopeNodes = [];
  const bindings = new WeakMap();
  function unwrap(node) {
    while (
      node &&
      (typescript.isParenthesizedExpression(node) ||
        typescript.isAsExpression(node) ||
        typescript.isSatisfiesExpression(node) ||
        typescript.isNonNullExpression(node))
    ) {
      node = node.expression;
    }
    return node;
  }
  function stringValue(node, scopeIndex = scopeNodes.length - 1, seen) {
    node = unwrap(node);
    if (!node || !typescript.isIdentifier(node)) return literalText(typescript, node);
    for (let index = scopeIndex; index >= 0; index--) {
      const scopeNode = scopeNodes[index];
      if (!bindings.has(scopeNode)) bindings.set(scopeNode, withBindings(scopeNode));
      const scope = bindings.get(scopeNode);
      if (!scope.has(node.text)) continue;
      const initializer = scope.get(node.text);
      if (!initializer || seen?.has(initializer)) return undefined;
      const visited = seen ?? new Set();
      visited.add(initializer);
      return stringValue(initializer, index, visited);
    }
    return undefined;
  }

  function withBindings(node) {
    const scope = new Map();
    function bind(name, value) {
      if (typescript.isIdentifier(name)) scope.set(name.text, value);
      else for (const element of name.elements) if (element.name) bind(element.name, undefined);
    }
    function bindDeclarations(list) {
      for (const declaration of list.declarations) {
        bind(
          declaration.name,
          list.flags & typescript.NodeFlags.Const ? declaration.initializer : undefined
        );
      }
    }
    if (node.parameters) {
      for (const parameter of node.parameters) bind(parameter.name, undefined);
      if (typescript.isFunctionExpression(node) && node.name) bind(node.name, undefined);
    }
    if (node.initializer && typescript.isVariableDeclarationList(node.initializer)) {
      bindDeclarations(node.initializer);
    }
    if (typescript.isCatchClause(node) && node.variableDeclaration) {
      bind(node.variableDeclaration.name, undefined);
    }
    const statements =
      node.statements ?? node.clauses?.flatMap(clause => Array.from(clause.statements)) ?? [];
    for (const statement of statements) {
      if (typescript.isVariableStatement(statement)) bindDeclarations(statement.declarationList);
      else if (typescript.isFunctionDeclaration(statement) && statement.name)
        bind(statement.name, undefined);
      else if (typescript.isClassDeclaration(statement) && statement.name)
        bind(statement.name, undefined);
      else if (typescript.isImportDeclaration(statement)) {
        const clause = statement.importClause;
        if (clause?.name) bind(clause.name, undefined);
        const imports = clause?.namedBindings;
        if (imports && typescript.isNamespaceImport(imports)) bind(imports.name, undefined);
        else for (const element of imports?.elements ?? []) bind(element.name, undefined);
      }
    }
    if (node.parameters || typescript.isSourceFile(node)) {
      // A var declared in a nested block still shadows outer names in this function.
      function visitVars(child) {
        if (typescript.isFunctionLike(child) || typescript.isClassLike(child)) return;
        if (
          typescript.isVariableDeclarationList(child) &&
          !(child.flags & typescript.NodeFlags.BlockScoped)
        ) {
          for (const declaration of child.declarations) {
            if (!typescript.isIdentifier(declaration.name) || !scope.has(declaration.name.text)) {
              bind(declaration.name, undefined);
            }
          }
        }
        typescript.forEachChild(child, visitVars);
      }
      if (node.parameters && node.body) visitVars(node.body);
      else if (!node.parameters) typescript.forEachChild(node, visitVars);
    }
    return scope;
  }

  function generatedBinding(node) {
    if (node.properties.length < 4) return false;
    let name;
    let fields = 0;
    for (const property of node.properties) {
      if (
        !typescript.isPropertyAssignment(property) &&
        !typescript.isShorthandPropertyAssignment(property)
      )
        continue;
      if (!typescript.isIdentifier(property.name) && !typescript.isStringLiteral(property.name))
        continue;
      switch (property.name.text) {
        case 'name':
          name = literalText(typescript, property.initializer);
          break;
        case 'view':
          fields |= 1;
          break;
        case 'type':
          fields |= 2;
          break;
        case 'access':
          fields |= 4;
          break;
      }
    }
    return name !== undefined && fields === 7;
  }

  function recordDynamic(node, kind) {
    const specifier = stringValue(node);
    if (specifier !== undefined) record.imports.push({specifier, names: '*', kind});
    else {
      const expression = unwrap(node);
      const head =
        expression && typescript.isTemplateExpression(expression) && expression.head.text;
      let prefix;
      if (head && (head.startsWith('/') || RELATIVE_LITERAL.test(head))) {
        const base = normalizePath(
          head.startsWith('/') ? head.slice(1) : `${posix.dirname(record.path)}/${head}`
        );
        if (isRepoPath(base)) prefix = head.endsWith('/') && base !== '.' ? base + '/' : base;
      }
      record.dynamicImports.push({specifier: node?.getText(sourceFile) ?? '', kind, prefix});
    }
    return specifier;
  }
  function recordTypeReference(node) {
    if (!typescript.isLiteralTypeNode(node.argument)) return;
    const specifier = literalText(typescript, node.argument.literal);
    if (specifier === undefined) return;
    let qualifier = node.qualifier;
    while (qualifier && typescript.isQualifiedName(qualifier)) qualifier = qualifier.left;
    record.imports.push({
      specifier,
      names: qualifier ? [qualifier.text] : '*',
      kind: 'type-reference'
    });
  }
  function addLiteral(text, {directory = false} = {}) {
    if (!text) return;
    let path;
    if (ROOT_LITERAL.test(text) || (directory && STRUCTURE_ROOTS.has(text))) {
      path = normalizePath(text);
    } else if (RELATIVE_LITERAL.test(text)) {
      path = normalizePath(posix.join(posix.dirname(record.path), text));
    }
    if (!isRepoPath(path)) return;
    literals.add(path);
    if (directory) directories.add(path);
  }
  function visit(node) {
    const kind = node.kind;
    const hasScope =
      (harvest || scanImports) &&
      (kind === SyntaxKind.SourceFile ||
        kind === SyntaxKind.Block ||
        kind === SyntaxKind.ModuleBlock ||
        kind === SyntaxKind.CaseBlock ||
        kind === SyntaxKind.CatchClause ||
        kind === SyntaxKind.ForStatement ||
        kind === SyntaxKind.ForInStatement ||
        kind === SyntaxKind.ForOfStatement ||
        Boolean(node.parameters));
    if (hasScope) scopeNodes.push(node);
    if (
      scanBindings &&
      kind === SyntaxKind.ObjectLiteralExpression &&
      !record.containsWgsl &&
      generatedBinding(node)
    ) {
      record.containsWgsl = true;
    }
    if (
      harvest &&
      (kind === SyntaxKind.StringLiteral || kind === SyntaxKind.NoSubstitutionTemplateLiteral)
    ) {
      if (ROOT_LITERAL.test(node.text)) {
        const path = normalizePath(node.text);
        if (isRepoPath(path)) literals.add(path);
      }
    }
    if ((scanImports || harvest) && kind === SyntaxKind.CallExpression) {
      const call = node.expression;
      const [first, options] = node.arguments;
      const name = typescript.isIdentifier(call) ? call.text : call.name?.text;
      const dynamic = call.kind === typescript.SyntaxKind.ImportKeyword;
      const require = name === 'require' && typescript.isIdentifier(call);
      const vitest =
        VITEST_IMPORTS.has(name) &&
        typescript.isPropertyAccessExpression(call) &&
        typescript.isIdentifier(call.expression) &&
        call.expression.text === 'vi';
      if (scanImports && (dynamic || require || vitest)) {
        recordDynamic(first, require ? 'require' : 'dynamic');
      } else if (scanImports && isImportMetaProperty(typescript, call, 'glob')) {
        const arguments_ =
          first && typescript.isArrayLiteralExpression(first) ? first.elements : [first];
        const patterns = arguments_.map(argument => stringValue(argument)).filter(Boolean);
        if (patterns.length) {
          const properties =
            options && typescript.isObjectLiteralExpression(options) ? options.properties : [];
          const optionValue = name =>
            properties.find(
              property => typescript.isPropertyAssignment(property) && property.name.text === name
            )?.initializer;
          const query = optionValue('query');
          const queryText = stringValue(query) ?? '';
          const assetQuery =
            query && typescript.isObjectLiteralExpression(query)
              ? query.properties.some(property => ['raw', 'url'].includes(property.name?.text))
              : BYTE_QUERY.test(queryText.startsWith('?') ? queryText : `?${queryText}`);
          record.globs.push(patterns);
          record.globBases.push(stringValue(optionValue('base')) ?? null);
          record.globModuleLoads.push(
            !assetQuery && !['raw', 'url'].includes(stringValue(optionValue('as')))
          );
        }
      } else if (harvest && PATH_FUNCTIONS.has(name)) {
        if (DIRECTORY_FUNCTIONS.has(name)) addLiteral(stringValue(first), {directory: true});
        else for (const argument of node.arguments) addLiteral(stringValue(argument));
      }
    } else if (scanImports && kind === SyntaxKind.ImportType) {
      recordTypeReference(node);
    } else if (
      scanImports &&
      kind === SyntaxKind.NewExpression &&
      typescript.isIdentifier(node.expression) &&
      node.expression.text === 'URL' &&
      node.arguments &&
      isImportMetaProperty(typescript, node.arguments[1], 'url')
    ) {
      const specifier = recordDynamic(node.arguments[0], 'url');
      if (harvest) addLiteral(specifier);
    }
    // JSDoc nodes are not part of forEachChild's ordinary syntax walk.
    if (scanJsDoc && node.jsDoc) {
      function visitDoc(child) {
        if (child.kind === SyntaxKind.ImportType) recordTypeReference(child);
        else typescript.forEachChild(child, visitDoc);
      }
      for (const doc of node.jsDoc) visitDoc(doc);
    }
    typescript.forEachChild(node, visit);
    if (hasScope) scopeNodes.pop();
  }
  visit(sourceFile);
  record.literals = [...literals].sort();
  record.directoryLiterals = [...directories].sort();
}

function createSourceFile(typescript, path, text) {
  const extension = posix.extname(path);
  const kind =
    {'.tsx': typescript.ScriptKind.TSX, '.jsx': typescript.ScriptKind.JSX}[extension] ??
    (/^\.[cm]?js$/.test(extension) ? typescript.ScriptKind.JS : typescript.ScriptKind.TS);
  return typescript.createSourceFile(path, text, typescript.ScriptTarget.Latest, false, kind);
}

/**
 * Record whether each export name has a path that can carry a value. An ordinary
 * re-export can carry a value depending on its target, so keep its syntactic kind.
 * @param {Pick<FileRecord, 'localExports'|'namedReexports'|'starReexports'>} record
 */
function getExportSignature(record) {
  const signature = new Map();
  for (const {name, kind} of record.localExports) addExportKind(signature, name, kind);
  for (const {name, kind} of record.namedReexports) addExportKind(signature, name, kind);
  for (const {specifier, kind} of record.starReexports) {
    addExportKind(signature, `*:${specifier}`, kind);
  }
  return signature;
}

/** Return the sorted syntactic export names in a graph record, including star markers. */
export function exportNames(record) {
  return [...getExportSignature(record).keys()].sort();
}

/**
 * Read the syntactic export signature using the same parser as the graph.
 * @param {string} sourceText
 * @param {string} path
 */
export function listExportSignature(sourceText, path) {
  const typescript = localRequire('typescript');
  const record = {
    imports: [],
    localExports: [],
    namedReexports: [],
    starReexports: [],
    ownCode: false
  };
  parseStatements(typescript, createSourceFile(typescript, path, sourceText), record);
  return getExportSignature(record);
}

/** List the sorted names without their export kinds for structural forwarding. */
export function listExportNames(sourceText, path) {
  return [...listExportSignature(sourceText, path).keys()].sort();
}

/** @param {Map<string, ExportKind>} before @param {Map<string, ExportKind>} after */
export function equalExportSignatures(before, after) {
  if (before.size !== after.size) return false;
  for (const [name, kind] of before) {
    if (after.get(name) !== kind) return false;
  }
  return true;
}

function parseFile(typescript, metadata, text, importsOnly = false) {
  const {path} = metadata;
  const sourceFile = createSourceFile(typescript, path, text);
  /** @type {FileRecord} */
  const record = {
    ...metadata,
    imports: sourceFile.referencedFiles.map(({fileName}) => ({
      specifier: fileName,
      names: '*',
      kind: 'reference'
    })),
    namedReexports: [],
    starReexports: [],
    localExports: [],
    ownCode: false,
    globs: [],
    globBases: [],
    globModuleLoads: [],
    literals: [],
    directoryLiterals: [],
    dynamicImports: [],
    commonJs: false,
    usesFileSystem: !importsOnly && FILE_SYSTEM_USE.test(text),
    containsWgsl: !importsOnly && WGSL_MARKER.test(text),
    parseDiagnostics: sourceFile.parseDiagnostics.length
  };
  const harvest = !importsOnly && (isTestFile(path) || path.startsWith('scripts/'));
  const scanImports = NESTED_IMPORT_TOKENS.test(text);
  parseStatements(typescript, sourceFile, record);
  record.commonJs =
    /\.c?js$/.test(path) &&
    !record.localExports.length &&
    !record.namedReexports.length &&
    !record.starReexports.length;
  const scanBindings =
    !importsOnly &&
    !record.containsWgsl &&
    text.includes('name') &&
    text.includes('view') &&
    text.includes('type') &&
    text.includes('access');
  if (harvest || scanImports || scanBindings) {
    parseExpressions(typescript, sourceFile, record, harvest, scanImports, scanBindings);
  }
  return record;
}

/**
 * Find roots whose resolved import closure reaches a matching file. Parse each
 * reachable file once, then walk the imports in reverse so cycles share the
 * same result regardless of the order in which their roots were visited.
 * Only parsed imports are reused. Resolve every edge against the live filesystem.
 * @param {{root: string, files: string[], matches: (path: string) => boolean, cacheFile: string}} options
 * @returns {{files: string[], saveCache: () => void}}
 */
export function findImportRoots({root, files, matches, cacheFile}) {
  const typescript = loadTypeScript(root);
  const fileSystem = createFileSystem(root);
  const configuration = readResolutionConfig(root, typescript, fileSystem);
  const resolveSpecifier = createResolver(root, configuration, typescript, fileSystem);
  const cache = readCache(cacheFile, configuration.key);
  const records = new Map();
  let cacheChanged = !cache;
  const roots = new Map(files.map(file => [file, fileSystem.canonical(file)]));
  const pending = new Set([...roots.values()].filter(Boolean));
  const reached = new Set();
  const importers = new Map();
  for (const path of pending) {
    if (matches(path)) {
      reached.add(path);
      continue;
    }
    if (!CODE_FILE.test(path)) continue;
    const source = readFileSync(fileSystem.absolute(path));
    const hash = hashContent(source);
    const previous = cache?.get(path);
    const record =
      previous?.hash === hash
        ? previous
        : parseFile(
            typescript,
            {path, hash, size: source.length, mtimeMs: fileSystem.stat(path).mtimeMs},
            source.toString('utf8'),
            true
          );
    records.set(path, record);
    cacheChanged ||= record !== previous;
    for (const {specifier, kind} of [
      ...record.imports,
      ...record.namedReexports,
      ...record.starReexports
    ]) {
      if (kind === 'url' || BYTE_QUERY.test(specifier)) continue;
      for (const target of resolveSpecifier(path, specifier, kind)?.targets ?? []) {
        pending.add(target);
        if (!importers.has(target)) importers.set(target, new Set());
        importers.get(target).add(path);
      }
    }
  }
  for (const target of reached) {
    for (const importer of importers.get(target) ?? []) reached.add(importer);
  }
  return {
    files: files.filter(file => reached.has(roots.get(file))).sort(),
    saveCache() {
      if (cacheChanged || cache.size !== records.size)
        writeCache(cacheFile, configuration.key, records);
    }
  };
}

function validStringArray(value) {
  return Array.isArray(value) && value.every(item => typeof item === 'string');
}

function validRecord(file) {
  const validKind = entry => entry && (entry.kind === 'static' || entry.kind === 'type');
  const validReexport = entry => validKind(entry) && typeof entry.specifier === 'string';
  return (
    file &&
    typeof file.path === 'string' &&
    typeof file.hash === 'string' &&
    Number.isFinite(file.size) &&
    Number.isFinite(file.mtimeMs) &&
    typeof file.ownCode === 'boolean' &&
    typeof file.usesFileSystem === 'boolean' &&
    typeof file.containsWgsl === 'boolean' &&
    Number.isInteger(file.parseDiagnostics) &&
    Array.isArray(file.localExports) &&
    file.localExports.every(entry => validKind(entry) && typeof entry.name === 'string') &&
    validStringArray(file.literals) &&
    validStringArray(file.directoryLiterals) &&
    Array.isArray(file.dynamicImports) &&
    typeof file.commonJs === 'boolean' &&
    Array.isArray(file.globs) &&
    file.globs.every(validStringArray) &&
    Array.isArray(file.globBases) &&
    file.globBases.length === file.globs.length &&
    file.globBases.every(base => base === null || typeof base === 'string') &&
    Array.isArray(file.globModuleLoads) &&
    file.globModuleLoads.length === file.globs.length &&
    file.globModuleLoads.every(loadsModule => typeof loadsModule === 'boolean') &&
    Array.isArray(file.imports) &&
    file.imports.every(
      entry =>
        entry &&
        typeof entry.specifier === 'string' &&
        typeof entry.kind === 'string' &&
        (entry.names === '*' || validStringArray(entry.names)) &&
        (entry.requiredNames === undefined || validStringArray(entry.requiredNames))
    ) &&
    Array.isArray(file.namedReexports) &&
    file.namedReexports.every(
      entry =>
        validReexport(entry) && typeof entry.name === 'string' && typeof entry.imported === 'string'
    ) &&
    Array.isArray(file.starReexports) &&
    file.starReexports.every(validReexport)
  );
}

function readCache(path, key) {
  if (!path) return null;
  try {
    const cache = JSON.parse(readFileSync(path, 'utf8'));
    if (cache.schemaVersion !== SCHEMA_VERSION || cache.key !== key || !Array.isArray(cache.files))
      return null;
    if (!cache.files.every(validRecord)) return null;
    const records = new Map(cache.files.map(file => [file.path, file]));
    return records.size === cache.files.length ? records : null;
  } catch {
    return null;
  }
}

function writeCache(path, key, records) {
  const temporaryPath = `${path}.${randomUUID()}.tmp`;
  try {
    mkdirSync(dirname(path), {recursive: true});
    writeFileSync(
      temporaryPath,
      JSON.stringify({
        schemaVersion: SCHEMA_VERSION,
        key,
        files: [...records.values()]
      })
    );
    renameSync(temporaryPath, path);
  } finally {
    rmSync(temporaryPath, {force: true});
  }
}

function resolveModules(records, resolveSpecifier, fileSystem, globWatches) {
  const modules = new Map();
  const deletionCandidates = new Map();
  const syntacticImporters = new Map();
  const runtimeImporters = new Map();
  const unresolvedRuntimeImporters = new Map();
  const reexporters = new Map();
  /** @type {UnresolvedImport[]} */
  const unresolved = [];
  function add(index, target, importer) {
    if (!index.has(target)) index.set(target, new Set());
    index.get(target).add(importer);
  }
  function addReexport(target, importer, binding) {
    if (!reexporters.has(target)) reexporters.set(target, new Map());
    const sites = reexporters.get(target);
    if (!sites.has(importer)) sites.set(importer, []);
    sites.get(importer).push(binding);
  }
  for (const [path, record] of records) {
    const missing = new Map();
    const resolveImport = (specifier, kind, reexport) => {
      const result = resolveSpecifier(path, specifier, kind);
      if (!result) return [];
      const missingTarget = !result.targets.length;
      if (missingTarget) missing.set(specifier, result.candidates);
      const bytes = BYTE_QUERY.test(specifier);
      const runtime =
        kind === 'static' || kind === 'side-effect' || kind === 'dynamic' || kind === 'require';
      if (!bytes || kind === 'type-reference') {
        for (const target of result.targets) {
          add(syntacticImporters, target, path);
          if (runtime) add(runtimeImporters, target, path);
          if (reexport) addReexport(target, path, reexport);
        }
      }
      for (const candidate of result.candidates) {
        const canonical = fileSystem.missingIdentity(candidate);
        add(deletionCandidates, candidate, path);
        if (canonical !== candidate) add(deletionCandidates, canonical, path);
        if (runtime && missingTarget) {
          add(unresolvedRuntimeImporters, candidate, path);
          if (canonical !== candidate) add(unresolvedRuntimeImporters, canonical, path);
        }
        if (reexport && !bytes) {
          addReexport(candidate, path, reexport);
          if (canonical !== candidate) addReexport(canonical, path, reexport);
        }
      }
      return result.targets;
    };
    const imports = record.imports.flatMap(entry =>
      resolveImport(entry.specifier, entry.kind).map(target => ({...entry, target}))
    );
    const named = new Map();
    for (const entry of record.namedReexports) {
      const targets = named.get(entry.name) ?? [];
      const resolved = resolveImport(entry.specifier, entry.kind, entry);
      const bytes = BYTE_QUERY.test(entry.specifier);
      for (const target of resolved.length ? resolved : [undefined]) {
        targets.push({
          target,
          imported: entry.imported,
          bytes,
          unresolved: missing.has(entry.specifier)
        });
      }
      named.set(entry.name, targets);
    }
    const stars = record.starReexports.flatMap(entry => {
      const {specifier, kind} = entry;
      const targets = resolveImport(specifier, kind, entry);
      const bytes = BYTE_QUERY.test(specifier);
      return (targets.length ? targets : [undefined]).map(target => ({
        target,
        bytes,
        unresolved: missing.has(specifier)
      }));
    });
    for (const [specifier, candidates] of missing)
      unresolved.push({file: path, specifier, candidates});
    for (const {targets, loadsModule} of globWatches.get(path) ?? []) {
      if (loadsModule) for (const target of targets) add(runtimeImporters, target, path);
    }
    modules.set(path, {
      imports,
      named,
      stars,
      locals: new Set(record.localExports.map(({name}) => name)),
      ownCode: record.ownCode,
      commonJs: record.commonJs
    });
  }
  // Explicit fixture roots may index only an alias. Give origin tracing a
  // canonical entry as well, without losing the lexical importer record.
  for (const [path, module] of modules) {
    const canonical = fileSystem.canonical(path);
    if (canonical && !modules.has(canonical)) modules.set(canonical, module);
  }
  function* deletedImportSites(path) {
    for (const importer of deletionCandidates.get(path) ?? []) {
      for (const edge of records.get(importer)?.imports ?? []) {
        const resolution = resolveSpecifier(importer, edge.specifier, edge.kind);
        if (
          resolution?.candidates.some(
            candidate => candidate === path || fileSystem.missingIdentity(candidate) === path
          )
        ) {
          yield {importer, edge, targets: resolution.targets};
        }
      }
    }
  }
  return {
    modules,
    unresolved,
    deletionCandidates,
    syntacticImporters,
    runtimeImporters,
    unresolvedRuntimeImporters,
    reexporters,
    deletedImportSites
  };
}

function createStructuralTracer(
  {
    modules,
    syntacticImporters,
    runtimeImporters,
    unresolvedRuntimeImporters,
    reexporters,
    deletedImportSites
  },
  resolveSpecifier,
  records,
  previousRecords
) {
  const exportCache = new Map();
  const bindingCache = new Map();
  const isStarName = name => name !== 'default' && name !== 'export=';
  function exportNamesOf(path) {
    if (!exportCache.has(path)) {
      const names = new Set();
      const targets = new Set([path]);
      for (const target of targets) {
        const module = modules.get(target);
        if (!module) continue;
        for (const name of [...module.locals, ...module.named.keys()]) {
          if (target === path || isStarName(name)) names.add(name);
        }
        for (const edge of module.stars) if (edge.target && !edge.bytes) targets.add(edge.target);
      }
      exportCache.set(path, names);
    }
    return exportCache.get(path);
  }
  function hasCurrentBinding(path, name) {
    const key = `${path}\0${name}`;
    if (bindingCache.has(key)) return bindingCache.get(key);
    const visited = new Set();
    function resolves(target, binding) {
      const module = modules.get(target);
      if (!module || module.commonJs || module.locals.has(binding)) return true;
      const identity = `${target}\0${binding}`;
      if (visited.has(identity)) return false;
      visited.add(identity);
      const named = module.named.get(binding);
      if (named) {
        return named.some(edge =>
          edge.target
            ? edge.bytes || edge.imported === '*' || resolves(edge.target, edge.imported)
            : !edge.unresolved
        );
      }
      return (
        isStarName(binding) &&
        module.stars.some(edge =>
          edge.target ? !edge.bytes && resolves(edge.target, binding) : !edge.unresolved
        )
      );
    }
    const found = resolves(path, name);
    bindingCache.set(key, found);
    return found;
  }
  function addPreviousNames(path, previousNames, names, history) {
    const ancestors = new Set();
    function expand(owner, surface, throughStar) {
      if (ancestors.has(owner)) return true;
      if (!surface) return false;
      ancestors.add(owner);
      let complete = true;
      for (const name of surface) {
        if (!name.startsWith('*:')) {
          if (!throughStar || isStarName(name)) names.add(name);
          continue;
        }
        const resolution = resolveSpecifier(owner, name.slice(2), 'static');
        const targets = new Set(resolution?.targets);
        // An old higher-priority target can have disappeared while a fallback
        // still resolves the specifier on disk.
        for (const candidate of resolution?.candidates ?? []) {
          if (previousRecords?.has(candidate) || history?.get(candidate)?.status === 'D')
            targets.add(candidate);
        }
        if (!targets.size) complete = false;
        for (const target of targets) {
          const changed = history?.get(target);
          const current = records.get(target);
          const cached = previousRecords?.get(target);
          const previous = changed
            ? cached && cached.hash !== current?.hash && cached
            : (cached ?? current);
          const oldNames = changed?.previousExportNames ?? (previous && exportNames(previous));
          if (!expand(target, oldNames, true)) complete = false;
        }
      }
      ancestors.delete(owner);
      return complete;
    }
    return expand(path, previousNames, false);
  }
  return (path, previousNames, {includeTypeReferences = true, history} = {}) => {
    const names = new Set(exportNamesOf(path));
    const unknown = !addPreviousNames(path, previousNames, names, history);
    const consumers = new Map();
    const brokenSites = [];
    const precedence = {'type-reference': 0, forward: 1, import: 2, broken: 3};
    function reach(chain, importer, kind) {
      const existing = consumers.get(importer);
      if (
        !existing ||
        precedence[kind] > precedence[existing.kind] ||
        (kind === existing.kind && chain.length + 1 < existing.chain.length)
      ) {
        const nextChain = [...chain, importer];
        consumers.set(importer, {chain: nextChain, kind});
        if (kind === 'broken') brokenSites.push({importer, chain: nextChain});
      }
    }
    if (!modules.has(path)) {
      for (const importer of unresolvedRuntimeImporters.get(path) ?? []) {
        reach([path], importer, 'broken');
      }
      for (const {importer, edge, targets} of deletedImportSites(path)) {
        const namedBindings = edge.requiredNames ?? (edge.names === '*' ? [] : edge.names);
        if (!namedBindings.length || BYTE_QUERY.test(edge.specifier)) continue;
        if (!includeTypeReferences && edge.kind === 'type-reference') continue;
        if (unknown) for (const name of namedBindings) names.add(name);
        if (
          edge.kind === 'static' &&
          targets.length &&
          !targets.some(target => namedBindings.every(name => hasCurrentBinding(target, name)))
        )
          reach([path], importer, 'broken');
      }
    }
    const visited = new Map();
    const queue = [{target: path, names, unknown, chain: [path]}];
    for (const {target, names, unknown, chain} of queue) {
      const state = visited.get(target) ?? {names: new Set(), unknown: false};
      const fresh = [...names].filter(name => !state.names.has(name));
      if (visited.has(target) && !fresh.length && (!unknown || state.unknown)) continue;
      for (const name of fresh) state.names.add(name);
      state.unknown ||= unknown;
      visited.set(target, state);
      const direct = target === path;
      const current = exportNamesOf(target);
      for (const importer of syntacticImporters.get(target) ?? []) {
        if (importer === path) continue;
        for (const edge of modules.get(importer)?.imports ?? []) {
          if (
            edge.target !== target ||
            (BYTE_QUERY.test(edge.specifier) && edge.kind !== 'type-reference') ||
            (!includeTypeReferences && edge.kind === 'type-reference')
          )
            continue;
          const namedBindings = edge.requiredNames ?? (edge.names === '*' ? [] : edge.names);
          if (direct && unknown) {
            for (const name of namedBindings) state.names.add(name);
          }
          if (
            direct ||
            (edge.names === '*'
              ? state.names.size > 0 || unknown
              : edge.names.some(
                  name =>
                    state.names.has(name) || (unknown && isStarName(name) && !current.has(name))
                ))
          ) {
            const broken =
              edge.kind === 'static' &&
              namedBindings.some(name => !hasCurrentBinding(target, name));
            reach(
              chain,
              importer,
              broken ? 'broken' : edge.kind === 'type-reference' ? 'type-reference' : 'import'
            );
          }
        }
      }
      for (const [barrel, bindings] of reexporters.get(target) ?? []) {
        if (barrel === path) continue;
        const forwarded = new Set();
        const module = modules.get(barrel);
        let unresolvedNames = false;
        for (const {name, imported, kind, specifier} of bindings) {
          if (name) {
            if (
              (imported === '*' && (state.names.size || unknown || direct)) ||
              state.names.has(imported) ||
              (unknown && (direct || isStarName(imported)) && !current.has(imported))
            ) {
              forwarded.add(name);
              if (kind === 'static' && imported !== '*') {
                const targets = resolveSpecifier(barrel, specifier, kind)?.targets ?? [];
                if (!targets.some(target => hasCurrentBinding(target, imported))) {
                  reach(chain, barrel, 'broken');
                }
              }
            }
          } else {
            for (const symbol of state.names) {
              if (isStarName(symbol) && !module?.locals.has(symbol) && !module?.named.has(symbol))
                forwarded.add(symbol);
            }
            unresolvedNames ||= unknown;
          }
        }
        if (forwarded.size || unresolvedNames) {
          reach(chain, barrel, 'forward');
          queue.push({
            target: barrel,
            names: forwarded,
            unknown: unresolvedNames,
            chain: [...chain, barrel]
          });
        }
      }
    }
    // Loading a broken module fails through ordinary imports and module globs,
    // even for consumers that use a different name.
    for (const {importer, chain} of brokenSites) {
      if (consumers.get(importer)?.chain !== chain) continue;
      for (const dependent of runtimeImporters.get(importer) ?? []) {
        reach(chain, dependent, 'broken');
      }
    }
    consumers.delete(path);
    return consumers;
  };
}

function createOriginTracer(modules) {
  const memo = new Map();
  const active = new Set();
  let cycles = 0;

  // Forwarding entries identify the path and the name as it appeared at each
  // barrel. They are separate from symbol origins so transit never fans out.
  function trace(path, name) {
    const key = `${path}\0${name}`;
    const cached = memo.get(key);
    if (cached) return cached;
    const module = modules.get(path);
    if (
      !module ||
      (name === '*'
        ? !module.named.size && !module.stars.length
        : module.locals.has(name) || module.commonJs)
    ) {
      const direct = [[path, module?.commonJs ? '*' : name, false]];
      memo.set(key, direct);
      return direct;
    }
    if (active.has(key)) {
      cycles++;
      return [];
    }
    const cycleCount = cycles;
    active.add(key);
    const entries = [];
    const named = module.named.get(name);
    function follow({target, bytes}, imported, whole = false, fallback = false) {
      const definitions = bytes ? [[target, '*', false, true]] : trace(target, imported);
      if (!definitions.length && fallback) entries.push([target, imported, false]);
      for (const entry of definitions) {
        if (whole && entry[1] !== '*') entries.push([entry[0], '*', entry[2], entry[3]]);
        else entries.push(entry);
      }
    }
    if (name === '*') {
      entries.push([path, '*', false]);
      for (const targets of module.named.values()) {
        for (const edge of targets) if (edge.target) follow(edge, edge.imported, true);
      }
      for (const edge of module.stars) if (edge.target) follow(edge, '*');
    } else {
      if (named) {
        for (const edge of named) {
          if (edge.target) follow(edge, edge.imported, false, true);
          else entries.push([path, name, false]);
        }
      } else if (name !== 'default' && name !== 'export=') {
        for (const edge of module.stars) {
          if (edge.target) follow(edge, name);
          else entries.push([path, name, false]);
        }
      }
      if (entries.length) entries.push([path, name, !module.ownCode]);
    }
    active.delete(key);
    const distinct =
      entries.length < 2
        ? entries
        : [...new Map(entries.map(entry => [entry.join('\0'), entry])).values()];
    if (cycles === cycleCount) memo.set(key, distinct);
    return distinct;
  }

  return (path, name) => {
    const entries = trace(path, name);
    return entries.length ? entries : [[path, name, false]];
  };
}

function findTestHelpers(records, modules, globWatches) {
  const queue = [...records.keys()].filter(isTestFile);
  const seen = new Set(queue);
  for (const path of queue) {
    const {imports, named, stars} = modules.get(path);
    const dependencies = [
      ...imports.map(({target}) => target),
      ...stars.map(({target}) => target),
      ...[...named.values()].flatMap(entries => entries.map(({target}) => target)),
      ...(globWatches.get(path) ?? []).flatMap(({targets}) => targets)
    ];
    for (const target of dependencies) {
      if (modules.has(target) && !seen.has(target)) {
        seen.add(target);
        queue.push(target);
      }
    }
  }
  return seen;
}

function expandGlobs(records, fileSystem) {
  const directories = new Map();
  const watches = new Map();
  for (const [path, {globs, globBases, globModuleLoads}] of records) {
    if (!globs.length) continue;
    const entries = [];
    for (const [index, patterns] of globs.entries()) {
      const base = globBases?.[index];
      const directory = base?.startsWith('/')
        ? base.slice(1)
        : posix.join(posix.dirname(path), base ?? '.');
      const includes = [];
      const excludes = [];
      for (const pattern of patterns) {
        const negative = pattern.startsWith('!');
        const body = negative ? pattern.slice(1) : pattern;
        const normalized = normalizePath(
          body.startsWith('/') ? body.slice(1) : posix.join(directory, body)
        );
        if (!isRepoPath(normalized)) continue;
        (negative ? excludes : includes).push({
          pattern: normalized,
          matches: compileGlob(normalized)
        });
      }
      for (const {pattern, matches} of includes) {
        const match = target =>
          matches(target) && !excludes.some(exclude => exclude.matches(target));
        const wildcard = pattern.search(/[*?{\[]/);
        let targets = [];
        let structure = false;
        if (wildcard < 0) {
          if (match(pattern) && fileSystem.stat(pattern)?.isFile()) targets.push(pattern);
        } else {
          const slash = pattern.lastIndexOf('/', wildcard);
          const base = slash < 0 ? '.' : pattern.slice(0, slash);
          if (!directories.has(base)) directories.set(base, [...fileSystem.walk(base)]);
          targets = directories.get(base).filter(match);
          structure = isStructureBase(base) || targets.length >= STRUCTURE_FILE_COUNT;
        }
        entries.push({
          pattern,
          match,
          structure,
          loadsModule: globModuleLoads[index],
          targets: targets.map(fileSystem.canonical).filter(Boolean)
        });
      }
    }
    watches.set(path, entries);
  }
  return watches;
}

function isStructureBase(base) {
  return STRUCTURE_ROOTS.has(base) || /^modules\/[^/]+(?:\/(?:src|docs|test))?$/.test(base);
}

function createReverseGraph(records, modules, fileSystem, globWatches) {
  const reverse = new Map();
  const barrelConsumers = new Map();
  const byteReaders = new Map();
  const typeReferences = new Map();
  const exactWatches = new Map();
  const prefixWatches = new Map();
  const structurePrefixes = new Map();
  const origins = createOriginTracer(modules);
  let edges = 0;

  function addEdge(index, path, importer, symbol, barrel, watchKind) {
    if (path === importer) return;
    if (!index.has(path)) index.set(path, new Map());
    const importers = index.get(path);
    if (!importers.has(importer)) {
      importers.set(importer, {
        symbols: symbol === '*' && !watchKind ? null : new Set(),
        barrel,
        structure: false,
        specific: false,
        directOrNamed: false
      });
      edges++;
    }
    const edge = importers.get(importer);
    if (watchKind) {
      edge[watchKind] = true;
    } else {
      if (!barrel) edge.barrel = undefined;
      if (!barrel || symbol !== '*' || index === barrelConsumers) edge.directOrNamed = true;
      if (symbol === '*') edge.symbols = null;
      else edge.symbols?.add(symbol);
    }
  }

  function isStructurePrefix(directory) {
    if (isStructureBase(directory)) return true;
    if (!structurePrefixes.has(directory)) {
      let count = 0;
      for (const _path of fileSystem.walk(directory)) {
        if (++count >= STRUCTURE_FILE_COUNT) break;
      }
      structurePrefixes.set(directory, count >= STRUCTURE_FILE_COUNT);
    }
    return structurePrefixes.get(directory);
  }

  for (const [path, record] of records) {
    for (const {target, names, specifier, kind} of modules.get(path).imports) {
      // The generated module exports the target's bytes or URL, not its exports.
      if (BYTE_QUERY.test(specifier)) {
        addEdge(kind === 'type-reference' ? typeReferences : byteReaders, target, path, '*');
        continue;
      }
      if (kind === 'url' || kind === 'reference') {
        addEdge(reverse, target, path, '*');
        continue;
      }
      for (const name of names === '*' || !names.length ? ['*'] : names) {
        for (const [origin, symbol, forwarding, bytes] of origins(target, name)) {
          addEdge(
            kind === 'type-reference'
              ? typeReferences
              : bytes
                ? byteReaders
                : forwarding
                  ? barrelConsumers
                  : reverse,
            origin,
            path,
            symbol,
            origin === target ? undefined : target
          );
        }
      }
    }
    for (const {targets, structure} of globWatches.get(path) ?? []) {
      for (const target of targets) {
        addEdge(reverse, target, path, '*', undefined, structure ? 'structure' : 'specific');
      }
    }
    for (const literal of record.literals) {
      const stat = fileSystem.stat(literal);
      const key = stat ? (fileSystem.canonical(literal) ?? literal) : literal;
      const index =
        stat?.isDirectory() || (!stat && record.directoryLiterals?.includes(literal))
          ? prefixWatches
          : exactWatches;
      if (!index.has(key)) index.set(key, new Set());
      index.get(key).add(path);
      if (index === prefixWatches) isStructurePrefix(key);
    }
  }

  // A file can match both kinds through different watches on the same watcher.
  function watchEntries(path, {kind = 'all'} = {}) {
    const entries = new Map();
    if (!isRepoPath(path)) return entries;
    const add = (watcher, reason, structure) => {
      if (kind !== 'all' && (kind === 'structure') !== structure) return;
      if (!entries.has(watcher)) entries.set(watcher, []);
      entries.get(watcher).push(reason);
    };
    for (const watcher of exactWatches.get(path) ?? [])
      add(watcher, `watch: literal ${path}`, false);
    for (let directory = path; ; directory = posix.dirname(directory)) {
      for (const watcher of prefixWatches.get(directory) ?? []) {
        add(watcher, `watch: literal ${directory}`, isStructurePrefix(directory));
      }
      if (directory === '.') break;
    }
    for (const [watcher, watches] of globWatches) {
      for (const {pattern, match, structure} of watches) {
        if (match(path)) add(watcher, `watch: glob ${pattern}`, structure);
      }
    }
    return entries;
  }

  return {
    edges,
    importersOf(
      path,
      {
        symbols,
        includeGlobs = true,
        includeStructureWatches = true,
        includeTransitiveWholeImports = true,
        includeBarrelConsumers = false,
        includeByteReaders = true,
        includeTypeReferences = true
      } = {}
    ) {
      const importers = reverse.get(path);
      const consumers = includeBarrelConsumers ? barrelConsumers.get(path) : undefined;
      const readers = includeByteReaders ? byteReaders.get(path) : undefined;
      const references = includeTypeReferences ? typeReferences.get(path) : undefined;
      if (
        !symbols &&
        includeGlobs &&
        includeStructureWatches &&
        includeTransitiveWholeImports &&
        !consumers &&
        !readers &&
        !references
      ) {
        return new Set(importers?.keys());
      }
      const matches = new Set();
      for (const entries of [importers, consumers, readers, references]) {
        for (const [importer, edge] of entries ?? []) {
          const importMatches =
            (includeTransitiveWholeImports || edge.directOrNamed) &&
            (edge.symbols === null ||
              (symbols ? symbols.some(symbol => edge.symbols.has(symbol)) : edge.symbols.size > 0));
          if (
            importMatches ||
            (includeGlobs && (edge.specific || (includeStructureWatches && edge.structure)))
          ) {
            matches.add(importer);
          }
        }
      }
      return matches;
    },
    typeReferenceImportersOf(path, {direct = false} = {}) {
      const references = typeReferences.get(path);
      if (!direct) return new Set(references?.keys());
      const importers = new Set();
      for (const [importer, edge] of references ?? []) if (!edge.barrel) importers.add(importer);
      return importers;
    },
    globWatchKindOf(path, importer) {
      const edge = reverse.get(path)?.get(importer);
      return edge?.specific ? 'specific' : edge?.structure ? 'structure' : undefined;
    },
    watchersOf: (path, options) => new Set(watchEntries(path, options).keys()),
    watchEntries,
    barrelThrough: (path, importer) =>
      (
        reverse.get(path)?.get(importer) ??
        barrelConsumers.get(path)?.get(importer) ??
        byteReaders.get(path)?.get(importer) ??
        typeReferences.get(path)?.get(importer)
      )?.barrel
  };
}

/**
 * Build the repository-relative import and watch graph. Cache entries contain only
 * parse results, so filesystem changes also take effect when all parses are reused.
 * Pass the current diff's repository-relative paths as changedPaths before calling
 * selectTests. These paths are content-hashed even when size and mtime are unchanged.
 * @param {{root: string, cacheFile?: string | null | false, files?: string[], changedPaths?: string[]}} options
 * @returns {Promise<DependencyGraph & {stats: GraphStats}>}
 */
export async function loadDependencyGraph({
  root,
  cacheFile = join(root, '.typecheck/selection/graph-v1.json'),
  files,
  changedPaths = []
}) {
  if (!isAbsolute(root)) throw new Error('Dependency graph root must be absolute');
  const start = performance.now();
  const typescript = loadTypeScript(root);
  const fileSystem = createFileSystem(root);
  const config = readResolutionConfig(root, typescript, fileSystem);
  const cache = readCache(cacheFile, config.key);
  const forceHash = new Set(
    changedPaths
      .map(normalizePath)
      .filter(isRepoPath)
      .map(path => fileSystem.canonical(path) ?? path)
  );
  const paths = files ?? [
    ...GRAPH_ROOTS.flatMap(path => [...fileSystem.walk(path, true)].filter(isCodeFile)),
    ...forceHash
  ];
  const parsedRecords = new Map();
  const exportChanges = new Map();
  const previousExports = new Map();
  let cacheChanged = !cache;
  let parsed = 0;
  for (const path of [...new Set(paths.map(normalizePath))].sort()) {
    if (!isRepoPath(path) || !isCodeFile(path)) continue;
    const identity = fileSystem.canonical(path);
    if (identity === undefined) continue;
    const stat = fileSystem.stat(identity);
    if (!stat?.isFile()) continue;
    const {size, mtimeMs} = stat;
    const previous = cache?.get(path);
    if (previous?.size === size && previous.mtimeMs === mtimeMs && !forceHash.has(identity)) {
      parsedRecords.set(path, previous);
      continue;
    }
    const text = readFileSync(fileSystem.absolute(identity));
    const hash = hashContent(text);
    if (previous?.hash === hash) {
      cacheChanged ||= previous.size !== size || previous.mtimeMs !== mtimeMs;
      parsedRecords.set(path, {...previous, size, mtimeMs});
    } else {
      cacheChanged = true;
      const record = parseFile(typescript, {path, size, mtimeMs, hash}, text.toString('utf8'));
      parsedRecords.set(path, record);
      parsed++;
      if (previous) {
        const before = getExportSignature(previous);
        previousExports.set(path, [...before.keys()].sort());
        exportChanges.set(path, !equalExportSignatures(before, getExportSignature(record)));
      }
    }
  }
  if (cacheFile && (cacheChanged || cache?.size !== parsedRecords.size)) {
    writeCache(cacheFile, config.key, parsedRecords);
  }
  const resolveSpecifier = createResolver(root, config, typescript, fileSystem);
  const globWatches = expandGlobs(parsedRecords, fileSystem);
  const resolved = resolveModules(parsedRecords, resolveSpecifier, fileSystem, globWatches);
  const {modules, unresolved, deletionCandidates, syntacticImporters, reexporters} = resolved;
  const testHelpers = findTestHelpers(parsedRecords, modules, globWatches);
  const records = new Map(parsedRecords);
  for (const [path, record] of records) {
    if (record.literals.length && !testHelpers.has(path))
      records.set(path, {...record, literals: [], directoryLiterals: []});
  }
  const {edges, ...queries} = createReverseGraph(records, modules, fileSystem, globWatches);
  return {
    ...queries,
    files: records,
    unresolved,
    dynamicImports: [...records.values()].flatMap(record =>
      record.dynamicImports.map(entry => ({
        file: record.path,
        ...entry,
        reason: 'unresolved-dynamic'
      }))
    ),
    outsideRepository: [...fileSystem.outside.values()],
    deletedImportersOf: path => new Set(deletionCandidates.get(path)),
    syntacticImportersOf: path => new Set(syntacticImporters.get(path)),
    reexportersOf: path => new Set(reexporters.get(path)?.keys()),
    structuralConsumersOf: createStructuralTracer(resolved, resolveSpecifier, parsedRecords, cache),
    canonicalPath: path => (isRepoPath(path) && fileSystem.canonical(path)) || path,
    exportsChanged: path => exportChanges.get(path),
    previousExportNames: path => {
      const previous = !parsedRecords.has(path) && cache?.get(path);
      return previousExports.get(path) ?? (previous ? exportNames(previous) : undefined);
    },
    hasFile: path => Boolean(isRepoPath(path) && fileSystem.lookup(path)?.directory === false),
    stats: {
      files: records.size,
      parsed,
      reused: records.size - parsed,
      edges,
      unresolved: unresolved.length,
      buildMilliseconds: Math.round(performance.now() - start),
      cacheHit: Boolean(cache)
    }
  };
}
