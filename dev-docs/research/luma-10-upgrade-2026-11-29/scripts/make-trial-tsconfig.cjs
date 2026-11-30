// Writes a tsconfig that typechecks this repo's sources against an isolated luma.gl install through `paths`.
const fs = require('fs');
const path = require('path');
const [repo, candidateModules, outFile, ...include] = process.argv.slice(2);
const ts = require(path.join(repo, 'node_modules/typescript'));
const base = ts.readConfigFile(path.join(repo, 'tsconfig.json'), ts.sys.readFile).config;
const paths = {};
for (const [key, targets] of Object.entries(base.compilerOptions.paths || {})) paths[key] = targets.map(target => path.resolve(repo, target));
const pick = value => (value == null ? null : typeof value === 'string' ? value : value.types || pick(value.import) || pick(value.default) || pick(value.require));
for (const packageName of fs.readdirSync(path.join(candidateModules, '@luma.gl'))) {
  const packageDirectory = path.join(candidateModules, '@luma.gl', packageName);
  const manifest = JSON.parse(fs.readFileSync(path.join(packageDirectory, 'package.json'), 'utf8'));
  for (const [subpath, value] of Object.entries(manifest.exports)) {
    if (subpath.includes('*')) continue;
    let target = pick(value); if (!target) continue;
    if (/\.js$/.test(target)) target = target.replace(/\.js$/, '.d.ts');
    paths[`@luma.gl/${packageName}${subpath.slice(1)}`] = [path.join(packageDirectory, target)];
  }
}
// one copy of Arrow for every file, so class identity does not split between the two installs
paths['apache-arrow'] = [path.join(repo, 'node_modules/apache-arrow')];
paths['apache-arrow/*'] = [path.join(repo, 'node_modules/apache-arrow/*')];
if (process.env.TRIAL_TESTS) base.compilerOptions.types = [...base.compilerOptions.types, 'vite/client'];
const config = {
  extends: path.join(repo, 'tsconfig.json'),
  compilerOptions: {types: base.compilerOptions.types, paths, noEmit: true, incremental: false, composite: false, rootDir: '/', typeRoots: [path.join(repo, 'node_modules/@types'), path.join(repo, 'node_modules')]},
  include: include.map(entry => path.resolve(repo, entry))
};
fs.writeFileSync(outFile, JSON.stringify(config, null, 1));
console.log('paths', Object.keys(paths).length, 'include', config.include.join(' '));
