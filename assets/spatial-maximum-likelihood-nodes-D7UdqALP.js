import{t as e}from"./common-BvC4CAOY.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{n as i,t as a}from"./chunked-weights-kernels-ClytEkIa.js";import{n as o,t as s}from"./philox-random-CF1QEW4n.js";import{t as c}from"./pairwise-sum-wgsl-iErcC5Or.js";import{a as l}from"./regression-row-tiles-DVPh92kO.js";var u=16384,d=8388608,f=s.spatialWeightsTracesProbeCounter.id,p=s.spatialWeightsTracesProbeKey.id,m=3e-6;function h(e,t,n,r,i,a,o){if(!Number.isInteger(t)||t<1||t>256)throw Error(`${e} maximumPower must be an integer in [1, 256]`);if(!/^[A-Za-z_][A-Za-z0-9_]*$/.test(n))throw Error(`${e} bindingName must be a WGSL identifier`);return`
fn ${e}(rho: f32) -> f32 {
  // The stored powers are those of W / s, so the series runs in t = rho * s.
  let t = rho * (${o});
  var accumulator = 0.0;
  for (var step = 0u; step < ${t}u; step++) {
    let q = ${t}u - step;
    accumulator = accumulator * t + ${`${n}[${n}Offset + q - 1u]${r?` / f32(q)`:``}`};
  }
  return ${a}t * accumulator${i};
}
`}function g(e,t,n=`1.0`,r=!1){let i=h(r?`getSpatialLogDeterminantTruncated`:`getSpatialLogDeterminant`,e,t,!0,``,`-`,n);return r?`${i}
fn getSpatialLogDeterminant(rho: f32) -> f32 {
  return getSpatialLogDeterminantTruncated(rho) + getSeriesTailLogDeterminant(rho * (${n}));
}
`:i}function _(e,t,n,r=`1.0`){return h(`getSpatialMultiplierTrace`,e,t,!1,` + f32(${n}u)`,``,r)}function v(e,t,n,r=`1.0`){return h(`getSpatialMultiplierTotal`,e,t,!1,` + f32(${n}u)`,``,r)}function y(e){return e?`${o}
fn getProbeValue(seed: u32, probe: u32, row: u32) -> f32 {
  let randomBlock = philox4x32(
    vec4<u32>(probe, row >> 2u, 0u, ${f}u),
    vec2<u32>(seed, ${p}u)
  );
  let word = randomBlock[row & 3u];
  return select(1.0, -1.0, (word & 1u) == 1u);
}`:`fn getProbeValue(seed: u32, probe: u32, row: u32) -> f32 {
  _ = seed;
  return select(0.0, 1.0, row == probe);
}`}var b=(e,t,n)=>({name:e,view:t,type:`f32`,access:n}),x=(e,t,n)=>({name:e,view:t,type:`u32`,access:n});function S(e,t,r){return(i,a,o,s,c,l={})=>n(e,{id:`${t}-${i}`,operation:r,variant:i.replace(/-\d+(-\d+)?$/,``),bindings:a,invocationCount:o,declarations:s,body:c,...l.constants?{constants:l.constants}:{},...l.workgroupSize?{workgroupSize:l.workgroupSize}:{}})}function C(e){return Math.ceil(e/64)*64}function w(e,t,n,i){return r(`spatial-maximum-likelihood-aligned-view`,n%64==0,`elementOffset must be a multiple of 64`),e.createDataView(t.buffer,{format:t.format,length:i,byteOffset:t.byteOffset+n*t.rowByteLength})}function T(e,n,r,i,a,o){let s=Math.ceil(i/a),l=C(a),u=t(e,`${n}-batch-information`,`uint32`,s*64);return{node:S(e,n,r)(`batch-information`,[x(`batchInformation`,u,`read_write`),...o?[x(`seedParameters`,o,`read`)]:[]],s,`const BATCH_PROBES: u32 = ${a}u;
const PROBE_TOTAL: u32 = ${i}u;
const SLOT_WORDS: u32 = 64u;`,`let start = index * BATCH_PROBES;
  batchInformation[batchInformationOffset + index * SLOT_WORDS] = start;
  batchInformation[batchInformationOffset + index * SLOT_WORDS + 1u] = min(BATCH_PROBES, PROBE_TOTAL - start);
  batchInformation[batchInformationOffset + index * SLOT_WORDS + 2u] = ${o?`seedParameters[seedParametersOffset]`:`0u`};`),batchProbeCount:a,batchCount:s,blockStride:l,getBatchInformation:t=>w(e,u,t*64,3),getBlock:(t,n)=>w(e,t,n*l,a),getSumWGSL:(e,t=`sum`,n=`0u`)=>c({count:`${i}u`,name:t,term:`${e}[${e}Offset + ${n} + (${t}Item / ${a}u) * ${l}u + ${t}Item % ${a}u]`}),getCenteredSquareSumWGSL:(e,t,n=`squareSum`,r=`0u`)=>c({count:`${i}u`,name:n,setup:`let ${n}Deviation = ${e}[${e}Offset + ${r} + (${n}Item / ${a}u) * ${l}u + ${n}Item % ${a}u] - (${t});`,term:`${n}Deviation * ${n}Deviation`})}}function E(n,r){let{id:o,rowCount:s,maximumPower:u,weights:f,tileRowCount:p,workspace:m}=r,h=a(f,p),g=h.tileCount,_=r.mode===`stochastic`,v=_?r.probeCount:s,C=e(Math.floor(d/s),1,v),w=S(n,o,r.operation),E=(e,r)=>t(n,`${o}-${e}`,`float32`,r),D=[E(`probe-a`,C*s),E(`probe-b`,C*s)],O=E(`probe-partial`,C*g),k=T(n,o,r.operation,v,C,r.seedParameters),A=E(`probe-dots`,k.batchCount*k.blockStride),j=`const ROWS: u32 = ${s}u;
const TILE_ROWS: u32 = ${p}u;
const TILE_COUNT: u32 = ${g}u;
const PARAMETER_SLOT: u32 = ${r.parameterSlot}u;`,M=e=>[x(`offsets`,e.offsets,`read`),x(`neighbors`,e.neighbors,`read`),b(`weights`,e.weights,`read`)],N=[k.node];for(let e=0;e<k.batchCount;e++){let t=x(`batchInformation`,k.getBatchInformation(e),`read`);for(let n=1;n<=u;n++){let r=n===u,a=n===1,s=D[n%2],c=D[(n-1)%2],l=e=>[...M(e),...a?[]:[b(`vectorIn`,s,`read`)],r?b(`partial`,O,`read_write`):b(`vectorOut`,c,`read_write`),b(`workspace`,m,`read`),t],d=a?`getProbeValue(probeSeed, globalProbe, neighbor)`:`vectorIn[vectorInOffset + base + neighbor]`;N.push(...h.dispatches.map(t=>w(`probe-${r?`final`:a?`first`:`step`}-${e}-${n}${t.idSuffix}`,l(t.weights),C*t.chunkTileCount,`${j}${t.tileConstantsWGSL?`\n${t.tileConstantsWGSL}`:``}
${y(_)}`,i(o,t,({getRowOffset:e,probe:t,tile:n,firstRow:i,lastRow:a,partialTile:o})=>`let probe = ${t};
  if (probe >= batchInformation[batchInformationOffset + 1u]) {
    return;
  }
  let rho = workspace[workspaceOffset + PARAMETER_SLOT];
  let tile = ${n};
  let globalProbe = batchInformation[batchInformationOffset] + probe;
  let probeSeed = batchInformation[batchInformationOffset + 2u];
  let base = probe * ROWS;
  let firstRow = ${i};
  let lastRow = ${a};
  var squares = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      sum += weights[weightsOffset + slot] * ${d};
    }
${r?`    squares += sum * sum;`:`    vectorOut[vectorOutOffset + base + row] = getProbeValue(probeSeed, globalProbe, row) + rho * sum;`}
  }
${r?`  partial[partialOffset + probe * TILE_COUNT + ${o}] = squares;`:`  _ = squares;`}`),{workgroupSize:64})))}N.push(...l(n,{id:`${o}-probe-merge-${e}`,operation:r.operation,variant:`probe-merge`,bindings:[b(`partial`,O,`read`),b(`dots`,k.getBlock(A,e),`read_write`),t],invocationCount:C,declarations:j,body:`if (index >= batchInformation[batchInformationOffset + 1u]) {
    return;
  }
  ${c({count:`TILE_COUNT`,term:`partial[partialOffset + index * TILE_COUNT + sumItem]`})}
  dots[dotsOffset + index] = sum;`},{tileCount:g,partials:[{name:`partial`,termCount:C,blockWidth:1}]}))}return{nodes:N,dots:A,dotsSumWGSL:k.getSumWGSL(`dots`),probeTotal:v}}export{b as a,u as c,g as d,v as f,w as i,d as l,y as m,T as n,x as o,_ as p,E as r,C as s,S as t,m as u};