const fs=require('fs'),path=require('path');
const root=process.cwd();
// Collect @internal-tagged exported names from the published declarations of the public entries.
const tagged=new Map();
function walk(dir,fn){for(const e of fs.readdirSync(dir,{withFileTypes:true})){const p=path.join(dir,e.name);if(e.isDirectory()){if(e.name==='node_modules'||e.name==='dist'&&!dir.includes('@luma.gl')||e.name==='_internal')continue;walk(p,fn);}else fn(p);}}
for(const pkg of ['core','graph','shaders','engine']){
  walk(path.join(root,'node_modules/@luma.gl',pkg,'dist'),file=>{
    if(!file.endsWith('.d.ts'))return;
    const text=fs.readFileSync(file,'utf8');
    const re=/\/\*\*((?:(?!\*\/)[\s\S])*?)\*\/\s*export (?:declare )?(?:function|class|const|type|interface|abstract class) (\w+)/g;
    let m;while((m=re.exec(text))){if(/@internal/.test(m[1]))tagged.set(m[2],(tagged.get(m[2])||new Set()).add(pkg));}
  });
}
const uses=new Map();
for(const base of ['modules/analysis/src','modules/lenses/src','modules/kepler/src','examples/deck','examples/splat']){
  walk(path.join(root,base),file=>{
    if(!/\.(ts|tsx)$/.test(file))return;
    const text=fs.readFileSync(file,'utf8');
    const re=/import\s+(?:type\s+)?\{([^}]*)\}\s+from\s+'(@luma\.gl\/[^']+)'/g;let m;
    while((m=re.exec(text))){for(const raw of m[1].split(',')){const name=raw.replace(/\btype\b/,'').trim().split(/\s+as\s+/)[0];if(tagged.has(name)&&tagged.get(name).has(m[2].split('/')[1])){const key=name+'  <- '+m[2];uses.set(key,(uses.get(key)||[]).concat(path.relative(root,file)));}}}
  });
}
console.log('tagged exported names:',tagged.size);
for(const [key,files] of [...uses].sort((a,b)=>b[1].length-a[1].length)){const src=files.filter(f=>f.startsWith('modules/')).length;console.log(String(files.length).padStart(4),`(src ${src})`,key);}
