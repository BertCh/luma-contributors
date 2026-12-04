import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as r,O as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as a}from"./pairwise-sum-wgsl-iErcC5Or.js";var o=4096,s=2**24,c=4096,l=c**2;function u(e,t){return e>4096?Math.ceil(e/c)*t:0}function d(o,s,d,f=n){if(i(s.id,`tileCount`,d.tileCount,l),d.tileCount<=4096&&d.partials.every(e=>(e.tileCount??d.tileCount)<=4096))return[f(o,s)];let p=[],m=new Map,h=new Map;for(let f of d.partials){let g=f.tileCount??d.tileCount;if(i(s.id,`tileCount`,g,l),g<=4096)continue;let _=Math.ceil(g/c);h.set(f.countConstant??`TILE_COUNT`,_);let v=s.bindings.find(e=>e.name===f.name),y=u(g,f.termCount);r(o.device,s.id,`${f.name} merge groups`,y*4,`increase tileRowCount`),e(s.id,y*4<=o.device.limits.maxBufferSize,`${f.name} merge groups must fit maxBufferSize (${o.device.limits.maxBufferSize})`);let b=t(o,`${s.id}-${f.name}-groups`,`float32`,y);m.set(f.name,b);let x=f.blockWidth??f.termCount,S=f.blockStride??g*x,C=Object.entries(f.maxima??{}).map(([e,t])=>`if (term == ${e}u) {
    var largest = ${t===0?`0.0`:String(t)};
    for (var tile = firstTile; tile < lastTile; tile++) {
      largest = max(largest, source[sourceOffset + channelBlock * ${S}u + tile * ${x}u + channel]);
    }
    groups[groupsOffset + destination] = largest;
    return;
  }`).join(`
`);p.push(n(o,{id:`${s.id}-${f.name}-groups`,operation:s.operation,variant:`${s.variant??`merge`}-groups`,invocationCount:_*f.termCount,workgroupSize:64,bindings:[{...v,name:`source`,access:`read`},{name:`groups`,view:b,type:`f32`,access:`read_write`}],body:`let group = index / ${f.termCount}u;
  let term = index % ${f.termCount}u;
  let channelBlock = term / ${x}u;
  let channel = term % ${x}u;
  let firstTile = group * ${c}u;
  let lastTile = min(firstTile + ${c}u, ${g}u);
  let destination = channelBlock * ${_*x}u + group * ${x}u + channel;
  ${C}
  ${a({count:`lastTile - firstTile`,term:f.bitcastSource?`bitcast<f32>(source[sourceOffset + channelBlock * ${S}u + (firstTile + sumItem) * ${x}u + channel])`:`source[sourceOffset + channelBlock * ${S}u + (firstTile + sumItem) * ${x}u + channel]`})}
  groups[groupsOffset + destination] = sum;`}))}let g=s.declarations??``;for(let e of d.strideConstants??[])h.set(e,Math.ceil(d.tileCount/c));for(let[e,t]of h)g=g.replace(RegExp(`const ${e}: u32 = [0-9]+u;`,`g`),`const ${e}: u32 = ${t}u;`);return p.push(f(o,{...s,declarations:g,...s.constants?{constants:Object.fromEntries(Object.entries(s.constants).map(([e,t])=>[e,h.get(e)??t]))}:{},bindings:s.bindings.map(e=>({...e,view:m.get(e.name)??e.view}))})),p}function f(e,t){let n=t??Math.max(64,Math.ceil(e/o));return{tileRowCount:n,tileCount:Math.max(1,Math.ceil(e/n))}}function p(e,t){return[[e.tileCount,64],[t]]}function m(e,t){let{layout:r,sumCount:i}=t,o=i+(t.maximumCount??0),s=`const TERM_COUNT: u32 = ${o}u;
const SUM_COUNT: u32 = ${i}u;`;return[n(e,{id:`${t.id}-tiles`,operation:t.operation,variant:`${t.variant}-tiles`,workgroupSize:64,invocationCount:r.tileCount,constants:{ROW_COUNT:t.rowCount,TILE_ROWS:r.tileRowCount},...t.tileGate??{},bindings:[...t.bindings,{name:`tilePartial`,view:t.partial,type:`f32`,access:`read_write`}],declarations:`override ROW_COUNT: u32;
override TILE_ROWS: u32;
${s}
${t.declarations}`,body:`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var terms: array<f32, ${o}>;
  for (var row = firstRow; row < lastRow; row++) {
    accumulateRow(row, &terms);
  }
  for (var term = 0u; term < TERM_COUNT; term++) {
    tilePartial[tilePartialOffset + index * TERM_COUNT + term] = terms[term];
  }`}),...d(e,{id:`${t.id}-merge`,operation:t.operation,variant:`${t.variant}-merge`,invocationCount:o,constants:{TILE_COUNT:r.tileCount},...t.mergeGate??{},bindings:[{name:`tilePartial`,view:t.partial,type:`f32`,access:`read`},{name:`tileTotal`,view:t.output,type:`f32`,access:`read_write`}],declarations:`override TILE_COUNT: u32;
${s}
const OUTPUT_SLOT: u32 = ${t.outputSlot??0}u;`,body:`if (index < SUM_COUNT) {
    ${a({count:`TILE_COUNT`,term:`tilePartial[tilePartialOffset + sumItem * TERM_COUNT + index]`})}
    tileTotal[tileTotalOffset + OUTPUT_SLOT + index] = sum;
    return;
  }
  var largest = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    largest = max(largest, tilePartial[tilePartialOffset + tile * TERM_COUNT + index]);
  }
  tileTotal[tileTotalOffset + OUTPUT_SLOT + index] = largest;`},{tileCount:r.tileCount,partials:[{name:`tilePartial`,termCount:o,maxima:Object.fromEntries(Array.from({length:t.maximumCount??0},(e,t)=>[i+t,0]))}]})]}export{d as a,m as c,f as i,l as n,u as o,c as r,p as s,s as t};