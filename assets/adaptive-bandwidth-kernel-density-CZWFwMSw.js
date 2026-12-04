import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-grid-Czdi1kaA.js";import{t as n}from"./kernel-shape-name-CzYojROk.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{t as a}from"./gpu-grid-coordinate-DwQPYH7E.js";import{D as o,E as s,O as c,_ as l,g as u,j as d,s as f,u as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _}from"./raster-grid-metadata-DO6MhI3g.js";import{s as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b,s as x}from"./spatial-context-DmS4L1rK.js";import{t as S}from"./grid-cell-row-order-DEK5hPiD.js";import{n as C}from"./point-neighbor-grid-index-VRPoS6gn.js";import{a as w,c as T,i as E,l as D,r as O,s as k,t as ee,u as te}from"./gpu-kernel-density-CBhlZnww.js";import{C as A,S as j,b as ne,g as M,h as re,r as N,v as ie,x as ae,y as oe}from"./density-scratch-Bu1OVb2w.js";import{t as P}from"./grid-neighbor-scan-DEOcrzJA.js";import{n as F}from"./point-observations-CeqP-hIo.js";import{n as I}from"./define-run-CmSjKmXo.js";import{M as L,N as R}from"./pointer-overlay-BrluZLp7.js";import{o as z}from"./events-DmGgYvpl.js";import{yi as B}from"./entry-preview-BpX85BBF.js";var V=2**-63,H=2**64,se=`
fn validAdaptiveParameters(bandwidth: f32, sensitivity: f32) -> bool {
  return isFiniteValue(bandwidth) && bandwidth > 0.0 && isFiniteValue(sensitivity) &&
    sensitivity >= 0.0 && sensitivity <= 1.0;
}`,ce=`
fn validChunkedAdaptiveParameters(bandwidth: f32, sensitivity: f32) -> bool {
  let minimumLocalBandwidth = bandwidth * (1.0 / FACTOR_LIMIT);
  let maximumLocalRadius = SUPPORT_FACTOR * (bandwidth * FACTOR_LIMIT);
  return validAdaptiveParameters(bandwidth, sensitivity) &&
    minimumLocalBandwidth >= ${y(V)} &&
    maximumLocalRadius < ${y(H)};
}`,U=`params[paramsOffset + 9u]`;function le(e,t){return`let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let weight = ${e?`inputWeights[inputWeightsOffset + index]`:`1.0`};
  let included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(position >= DOMAIN_MIN) && all(position <= DOMAIN_MAX) &&
    isFiniteValue(weight) && weight >= 0.0${t?` && rowMask[rowMaskOffset + index] != 0u`:``};
  pointWeights[pointWeightsOffset + index] = select(0.0, weight, included);`}function ue(e){return`let pointWeight = pointWeights[pointWeightsOffset + ${e}];
        if (!(pointWeight > 0.0)) {
          continue;
        }
        let delta = vec2f(positions[positionsOffset + 2u * ${e}], positions[positionsOffset + 2u * ${e} + 1u]) - center;
        let distanceSquared = dot(delta, delta);
        if (!(distanceSquared < supportSquared)) {
          continue;
        }
        total += pointWeight * getKernelValue(distanceSquared, bandwidth);`}var de=`let own = pointWeights[pointWeightsOffset + index];
  let pilotValue = pilot[pilotOffset + index];
  let bandwidth = params[paramsOffset + 4u];
  let sensitivity = ${U};
  if (!(own > 0.0) || !(pilotValue > 0.0)) {
    bandwidths[bandwidthsOffset + index] = 0.0;
    return;
  }
  let logMean = logSum[logSumOffset] / weightSum[weightSumOffset];
  // (pilot / g)^(-alpha) = exp(-alpha (ln pilot - ln g)) keeps the ratio out of f32 overflow.
  let factor = clamp(exp(-sensitivity * (log(pilotValue) - logMean)), 1.0 / FACTOR_LIMIT, FACTOR_LIMIT);
  bandwidths[bandwidthsOffset + index] = bandwidth * factor;`;function W(e){return`let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let globalBandwidth = params[paramsOffset + 4u];
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let radius = ${e?`SUPPORT_FACTOR * (globalBandwidth * FACTOR_LIMIT)`:`SUPPORT_FACTOR * globalBandwidth * FACTOR_LIMIT`};
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) &&
    ${e?`validChunkedAdaptiveParameters`:`validAdaptiveParameters`}(globalBandwidth, ${U}) &&
    all(gridEnd != gridStart);`}function fe(){let e=pe(`sourceRow`,!0);return`let expandedRadius = roundDensityEndpointOut(radius, true);
    let queryMin = getDensityQueryEdge(gridStart, cellOffset - vec2f(expandedRadius), false);
    let queryMax = getDensityQueryEdge(gridStart, cellOffset + vec2f(expandedRadius), true);
    if (all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX)) {
      ${D()}
      ${P(e).replace(/\bsample\b/g,`sourceRow`)}
    }`}function pe(e,t=!1){let n=`vec2f(positions[positionsOffset + 2u * ${e}], positions[positionsOffset + 2u * ${e} + 1u])`;return`let pointWeight = pointWeights[pointWeightsOffset + ${e}];
        if (!(pointWeight > 0.0)) {
          continue;
        }
        let pointBandwidth = bandwidths[bandwidthsOffset + ${e}];
        let pointRadius = SUPPORT_FACTOR * pointBandwidth;
        ${t?`// Keep the grid-relative subtraction ahead of the cell offset on fast-math backends.
        let localBits = bitcast<vec2u>(${n} - gridStart);
        let magnitude = bitcast<vec2f>(localBits & vec2u(0x7fffffffu));
        let delta = select(magnitude - cellOffset, -magnitude - cellOffset,
          (localBits & vec2u(0x80000000u)) != vec2u(0u));`:`let delta = (${n} - gridStart) - cellOffset;`}
        let distanceSquared = dot(delta, delta);
        if (!(distanceSquared < pointRadius * pointRadius)) {
          continue;
        }
        total += pointWeight * getKernelValue(distanceSquared, pointBandwidth);`}function me(e){return`var result = select(getNaN(), total, valid);
  ${e?`if (valid) {
    let totalWeight = weightSum[weightSumOffset];
    result = select(getNaN(), result / totalWeight, totalWeight > 0.0);
  }`:``}
  valuesOut[valuesOutOffset + index] = result;`}var G=`GPUAdaptiveBandwidthKernelDensity`,K=8;function he(e){return e**2+e*270+8}function ge(e,t,n,r){return v(e,{id:t,operation:G,variant:`publish-chunk`,invocationCount:n.length,bindings:[{name:`sourceWords`,view:n,type:`u32`,access:`read`},{name:`outputWords`,view:r,type:`u32`,access:`read_write`}],body:`outputWords[outputWordsOffset + index] = sourceWords[sourceWordsOffset + index];`})}function _e(t,n){let{id:o,chunks:s,parameters:l,output:u,width:d,height:m,indexGridSize:h,indexBounds:g,kernel:_,normalization:b,bandwidthFactorLimit:x}=n,E=`${o}-internal`,D=d*m,O=h[0]*h[1],A=b===`probability`,j=s.flatMap(({chunkIndex:e,positions:t,weights:n,mask:r})=>[[`positions[${e}]`,t],[`weights[${e}]`,n],[`mask[${e}]`,r]]);e(o,t.device.limits.maxStorageBuffersPerShaderStage>=K,`chunked pilot requires maxStorageBuffersPerShaderStage >= ${K}`);let M=s.map(({firstRow:e,positions:n})=>{let r=r=>r&&t.createDataView(r.buffer,{format:`float32`,length:n.length,byteOffset:r.byteOffset+e*Float32Array.BYTES_PER_ELEMENT});return{pilot:r(u.pilotDensities),bandwidths:r(u.pointBandwidths)}});ae(t,o,[...j,[`parameters`,l],[`output.values`,u.values],[`output.weightSum`,u.weightSum],...M.flatMap(({pilot:e,bandwidths:t},n)=>[[`output.pilotDensities[${s[n].chunkIndex}]`,e],[`output.pointBandwidths[${s[n].chunkIndex}]`,t]])],{dispatchMetadata:!1}),c(o,`indexGridSize cells`,O,f(t.device));let re=s.reduce((e,t)=>Math.max(e,t.positions.length),0);oe(t,o,re,O),ne(t,o,[[`raster accumulator`,D*Float32Array.BYTES_PER_ELEMENT],[`chunk reduction partials`,s.length*Float32Array.BYTES_PER_ELEMENT]]);let ie=T(g),P=y(_===`gaussian`?5:1),F=`const INDEX_WIDTH: u32 = ${h[0]}u;
const INDEX_HEIGHT: u32 = ${h[1]}u;
const SUPPORT_FACTOR: f32 = ${P};
${ie}
${k}${a}${se}
${ce}
${w(_)}`,I=`const FACTOR_LIMIT: f32 = ${y(x)};`,L=`const WIDTH: u32 = ${d}u;
const HEIGHT: u32 = ${m}u;
${I}`,R={name:`params`,view:l,type:`f32`,access:`read`},z=[],B=s.map(({positions:e})=>e),V=B.reduce((e,t)=>e+t.length,0),H=`${E}-live-positions`,{format:pe,rowByteLength:he,byteStride:_e}=B[0],q={id:H,name:H,format:pe,length:V,valueLength:V*2,stride:2,byteStride:_e,rowByteLength:he,data:B,chunks:s.map(({positions:e,firstRow:t})=>({data:e,offset:t,length:e.length}))},J=N(t,`${E}-point-weights`,q,`float32`),Y=N(t,`${E}-log-terms`,q,`float32`),ve=p(J),ye=p(Y),X=s.map((e,n)=>{let{chunkIndex:i,positions:a,weights:o,mask:s}=e,c=`${E}-chunk-${i}`,l=a.length,u=ve[n],d=r(t,`${c}-pilot`,`float32`,l),f=r(t,`${c}-bandwidths`,`float32`,l);return z.push(v(t,{id:`${c}-point-weights`,operation:G,variant:`chunk-point-weights`,invocationCount:l,bindings:[{name:`positions`,view:a,type:`f32`,access:`read`},...o?[{name:`inputWeights`,view:o,type:`f32`,access:`read`}]:[],...s?[{name:`rowMask`,view:s,type:`u32`,access:`read`}]:[],{name:`pointWeights`,view:u,type:`f32`,access:`read_write`}],declarations:`${ie}\n${k}`,body:le(!!o,!!s)})),{chunkId:c,positions:a,pointWeights:u,pilot:d,bandwidths:f,rowCount:l,logTerms:ye[n]}}),be=te(ue(`sourceRow`)).replace(/\bsample\b/g,`sourceRow`),Z=fe(),Q,xe=(e,n)=>{let r=`${e.chunkId}-${n}-index`,{nodes:i,cellOffsets:a,sortedRows:o,gridCount:s}=C(t,{id:r,positions:e.positions,gridSize:h,bounds:g,rowCount:e.rowCount}),c=S(t,{id:`${r}-row-order`,operation:G,cellOffsets:a,objectIds:o,indexCount:s,rowCount:e.rowCount}),l=Q;for(let e of[...i,...c.nodes])z.push(l?{...e,dependsOn:[...e.dependsOn??[],l]}:e);return[{name:`cellOffsets`,view:a,type:`u32`,access:`read`},{name:`sortedIds`,view:c.sortedRows,type:`u32`,access:`read`}]};for(let[e,n]of X.entries()){let r=xe(n,`pilot`);for(let i of X){let a=v(t,{id:`${n.chunkId}-pilot-for-${i.chunkId}`,operation:G,variant:`chunk-pilot-${_}`,invocationCount:i.rowCount,workgroupSize:64,bindings:[{name:`queryPositions`,view:i.positions,type:`f32`,access:`read`},{name:`queryWeights`,view:i.pointWeights,type:`f32`,access:`read`},{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`pointWeights`,view:n.pointWeights,type:`f32`,access:`read`},R,...r,{name:`pilot`,view:i.pilot,type:`f32`,access:`read_write`}],declarations:`${I}\n${F}`,body:`let own = queryWeights[queryWeightsOffset + index];
  let bandwidth = params[paramsOffset + 4u];
  var total = 0.0;
  if (own > 0.0 && validChunkedAdaptiveParameters(bandwidth, ${U})) {
    let center = vec2f(queryPositions[queryPositionsOffset + 2u * index], queryPositions[queryPositionsOffset + 2u * index + 1u]);
    let radius = SUPPORT_FACTOR * bandwidth;
    let supportSquared = radius * radius;
    ${be}
  }
  pilot[pilotOffset + index] = ${e===0?`total`:`pilot[pilotOffset + index] + total`};`});z.push(Q?{...a,dependsOn:[Q]}:a),Q=a.id}}let $=r(t,`${E}-weight-sum`,`float32`,1),Se=r(t,`${E}-log-sum`,`float32`,1);for(let{chunkId:e,pointWeights:n,pilot:r,rowCount:i,logTerms:a}of X)z.push(v(t,{id:`${e}-log-terms`,operation:G,variant:`chunk-log-terms`,invocationCount:i,bindings:[{name:`pointWeights`,view:n,type:`f32`,access:`read`},{name:`pilot`,view:r,type:`f32`,access:`read`},{name:`logTerms`,view:a,type:`f32`,access:`read_write`}],body:`let pilotValue = pilot[pilotOffset + index];
  var term = 0.0;
  if (pilotValue > 0.0) {
    term = pointWeights[pointWeightsOffset + index] * log(pilotValue);
  }
  logTerms[logTermsOffset + index] = term;`}));z.push(...new i({id:`${E}-weight-sum`,input:J,output:$,operation:`sum`}).getCommandNodes(t),...new i({id:`${E}-log-sum`,input:Y,output:Se,operation:`sum`}).getCommandNodes(t));let Ce=r(t,`${E}-raster`,`float32`,D);for(let[e,n]of X.entries()){let{chunkId:r,positions:i,pointWeights:a,pilot:o,bandwidths:s,rowCount:c}=n;z.push(v(t,{id:`${r}-point-bandwidths`,operation:G,variant:`chunk-point-bandwidths`,invocationCount:c,workgroupSize:64,bindings:[{name:`pointWeights`,view:a,type:`f32`,access:`read`},{name:`pilot`,view:o,type:`f32`,access:`read`},{name:`logSum`,view:Se,type:`f32`,access:`read`},{name:`weightSum`,view:$,type:`f32`,access:`read`},R,{name:`bandwidths`,view:s,type:`f32`,access:`read_write`}],declarations:I,body:de}));let l=M[e];l.pilot&&z.push(ge(t,`${r}-publish-pilot`,o,l.pilot)),l.bandwidths&&z.push(ge(t,`${r}-publish-bandwidths`,s,l.bandwidths));let u=xe(n,`raster`),d=v(t,{id:`${r}-gather`,operation:G,variant:`chunk-gather-${_}`,invocationCount:D,workgroupSize:64,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`pointWeights`,view:a,type:`f32`,access:`read`},{name:`bandwidths`,view:s,type:`f32`,access:`read`},R,...u,{name:`raster`,view:Ce,type:`f32`,access:`read_write`}],declarations:`${L}\n${F}\n${ee}`,body:`${W(!0)}
  var total = 0.0;
  if (valid) {
    ${Z}
  }
  raster[rasterOffset + index] = ${e===0?`total`:`raster[rasterOffset + index] + total`};`});z.push(d),Q=d.id}return z.push(v(t,{id:`${E}-finish-raster`,operation:G,variant:`chunk-finish-${b}`,invocationCount:D,bindings:[R,{name:`raster`,view:Ce,type:`f32`,access:`read`},...A?[{name:`weightSum`,view:$,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:u.values,type:`f32`,access:`read_write`}],declarations:`${L}
const SUPPORT_FACTOR: f32 = ${P};
${k}${se}${ce}`,body:`${W(!0)}
  let total = raster[rasterOffset + index];
  ${me(A)}`})),u.weightSum&&z.push(ge(t,`${E}-publish-weight-sum`,$,u.weightSum)),z}var q=`GPUAdaptiveBandwidthKernelDensity`,J=10;function Y(e,t,n=new Float32Array(J)){if(n.length<J)throw Error(`Adaptive kernel density parameter target must hold ${J} elements`);let r=e.sensitivity??.5;if(!(r>=0&&r<=1))throw Error(`Adaptive kernel density sensitivity must be in [0, 1]`);return E({bandwidth:e.bandwidth},t,n),n[9]=r,n}var ve=[`bandwidthFactorLimit`,`grid`,`id`,`indexBounds`,`indexGridSize`,`kernel`,`mask`,`normalization`,`output`,`parameters`,`positions`,`spatialContext`,`weights`],ye=[`values`,`weightSum`,`pointBandwidths`,`pilotDensities`],X=class{id;props;spatialContext;kernel;normalization;bandwidthFactorLimit;cellCount;estimatedCommandNodeCount;chunks;constructor(t){let r=A(t,ve,ye,[]),i=r.id??`adaptive-kernel-density`;this.id=i,this.props=r,this.cellCount=_(i,r.grid),this.spatialContext=b(i,r.spatialContext,{...x,measure:`area`}),this.kernel=n(i,r.kernel??`gaussian`,[`gaussian`,`quartic`,`epanechnikov`]),this.normalization=r.normalization??`intensity`,this.bandwidthFactorLimit=r.bandwidthFactorLimit??4,e(i,[`gaussian`,`quartic`,`epanechnikov`].includes(this.kernel),`kernel must be gaussian, quartic (alias bisquare) or epanechnikov`),e(i,[`intensity`,`probability`].includes(this.normalization),`normalization must be intensity or probability`),g(i,`bandwidthFactorLimit`,this.bandwidthFactorLimit),e(i,this.bandwidthFactorLimit>=1&&this.bandwidthFactorLimit<=16,`bandwidthFactorLimit must be in [1, 16]`),e(i,r.indexGridSize.length===2,`indexGridSize must contain exactly two dimensions`);for(let[e,t]of[[`indexGridSize[0]`,r.indexGridSize[0]],[`indexGridSize[1]`,r.indexGridSize[1]]])l(i,e,t,1,re);for(let[e,t]of r.indexBounds.entries())g(i,`indexBounds[${e}]`,t);let[a,o,c,f]=r.indexBounds;e(i,r.indexBounds.length===4&&r.indexBounds.every(Number.isFinite)&&a<=c&&o<=f,`indexBounds must be finite and ordered`);let v=u(r.positions),y=p(r.positions),S=r.weights&&p(r.weights),C=r.mask&&p(r.mask),w={id:i,contributor:q};for(let[e,t]of y.entries())d(t,[`float32x2`],w,v?`positions[${e}]`:`positions`),v&&l(i,`positions[${e}].length`,t.length,0,M);l(i,`positions length`,r.positions.length,1,v?O:M);let T=r.positions.length;r.weights&&(e(i,r.weights.length===T,`weights length must equal positions length`),s(i,`weights`,r.positions,r.weights)),s(i,`mask`,r.positions,r.mask);for(let[e,t]of(S??[]).entries())d(t,[`float32`],w,v?`weights[${e}]`:`weights`);for(let[e,t]of(C??[]).entries())d(t,[`uint32`],w,v?`mask[${e}]`:`mask`);let E=[],D=0;for(let[e,t]of y.entries())t.length>0&&E.push({chunkIndex:e,firstRow:D,positions:t,weights:S?.[e],mask:C?.[e]}),D+=t.length;e(i,D===T,`positions length must equal the sum of its ordered chunk lengths`),this.chunks=E;let k=E.length>1;this.estimatedCommandNodeCount=k?he(E.length):void 0,this.estimatedCommandNodeCount!==void 0&&m(i,this.estimatedCommandNodeCount),d(r.parameters,[`float32`],`${i} parameters`),e(i,r.parameters.length>=J,`parameters must hold ${J} float32 values`),d(r.output.values,[`float32`],`${i} output.values`),e(i,r.output.values.length>=this.cellCount,`output.values must hold grid.width * grid.height rows`),r.output.weightSum&&(d(r.output.weightSum,[`float32`],`${i} output.weightSum`),e(i,r.output.weightSum.length===1,`output.weightSum must contain exactly one float32 row`));for(let t of[`pointBandwidths`,`pilotDensities`]){let n=r.output[t];n&&(d(n,[`float32`],`${i} output.${t}`),e(i,n.length>=T,`output.${t} must hold one row per point`))}j(i,{values:r.output.values,weightSum:r.output.weightSum,pointBandwidths:r.output.pointBandwidths,pilotDensities:r.output.pilotDensities}),h(i,[r.output.values,r.output.weightSum,r.output.pointBandwidths,r.output.pilotDensities],{positions:r.positions,weights:r.weights,mask:r.mask,parameters:r.parameters})}getCommandNodes(e){let{id:t,props:n,kernel:s,normalization:l,bandwidthFactorLimit:u,cellCount:d}=this,{output:p,grid:m,indexGridSize:h,indexBounds:g}=n,{width:_,height:b}=m;if(o(t,e,[n.positions,n.weights,n.mask,n.parameters,p.values,p.weightSum,p.pointBandwidths,p.pilotDensities]),this.chunks.length>1)return _e(e,{id:t,chunks:this.chunks,parameters:n.parameters,output:p,width:_,height:b,indexGridSize:h,indexBounds:g,kernel:s,normalization:l,bandwidthFactorLimit:u});let{positions:x,weights:E,mask:D}=this.chunks[0],O=p;c(t,`indexGridSize cells`,h[0]*h[1],f(e.device)),ae(e,t,[[`positions`,x],[`weights`,E],[`mask`,D],[`parameters`,n.parameters],[`output.values`,O.values],[`output.weightSum`,O.weightSum],[`output.pointBandwidths`,O.pointBandwidths],[`output.pilotDensities`,O.pilotDensities]],{dispatchMetadata:!1}),oe(e,t,x.length,h[0]*h[1]);let ee=ie(e,t,q,p,{values:d,pointBandwidths:x.length,pilotDensities:x.length});O=ee.views;let A=x.length,j=C(e,{id:t,indexId:`${t}-index`,positions:x,gridSize:h,bounds:g,rowCount:A}),{cellOffsets:ne,sortedRows:M,gridCount:re}=j,N=[...j.nodes],P=S(e,{id:`${t}-cell-row-order`,operation:q,cellOffsets:ne,objectIds:M,indexCount:re,rowCount:A});N.push(...P.nodes);let F=P.sortedRows,I=r(e,`${t}-point-weights`,`float32`,A),L=O.pilotDensities??r(e,`${t}-pilot`,`float32`,A),R=r(e,`${t}-log-terms`,`float32`,A),z=O.pointBandwidths??r(e,`${t}-bandwidths`,`float32`,A),B=O.weightSum??r(e,`${t}-weight-sum`,`float32`,1),V=r(e,`${t}-log-sum`,`float32`,1),H=T(g),ce=y(s===`gaussian`?5:1),fe=[{name:`cellOffsets`,view:ne,type:`u32`,access:`read`},{name:`sortedIds`,view:F,type:`u32`,access:`read`}],G=`const INDEX_WIDTH: u32 = ${h[0]}u;
const INDEX_HEIGHT: u32 = ${h[1]}u;
const SUPPORT_FACTOR: f32 = ${ce};
${H}
${k}${a}${se}
${w(s)}`,K=te;return N.push(v(e,{id:`${t}-point-weights`,operation:q,variant:`point-weights`,bindings:[{name:`positions`,view:x,type:`f32`,access:`read`},...E?[{name:`inputWeights`,view:E,type:`f32`,access:`read`}]:[],...D?[{name:`rowMask`,view:D,type:`u32`,access:`read`}]:[],{name:`pointWeights`,view:I,type:`f32`,access:`read_write`}],invocationCount:A,declarations:`${H}
${k}${a}`,body:le(!!E,!!D)}),...new i({id:`${t}-weight-sum`,input:I,output:B,operation:`sum`}).getCommandNodes(e),v(e,{id:`${t}-pilot`,operation:q,variant:`pilot-${s}`,bindings:[{name:`positions`,view:x,type:`f32`,access:`read`},{name:`pointWeights`,view:I,type:`f32`,access:`read`},{name:`params`,view:n.parameters,type:`f32`,access:`read`},...fe,{name:`pilot`,view:L,type:`f32`,access:`read_write`},{name:`logTerms`,view:R,type:`f32`,access:`read_write`}],invocationCount:A,workgroupSize:64,declarations:G,body:`let own = pointWeights[pointWeightsOffset + index];
  pilot[pilotOffset + index] = 0.0;
  logTerms[logTermsOffset + index] = 0.0;
  let bandwidth = params[paramsOffset + 4u];
  if (!(own > 0.0) || !validAdaptiveParameters(bandwidth, ${U})) {
    return;
  }
  let center = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let radius = SUPPORT_FACTOR * bandwidth;
  let supportSquared = radius * radius;
  var total = 0.0;
  ${K(ue(`sample`))}
  pilot[pilotOffset + index] = total;
  logTerms[logTermsOffset + index] = select(0.0, own * log(total), total > 0.0);`}),...new i({id:`${t}-log-sum`,input:R,output:V,operation:`sum`}).getCommandNodes(e),v(e,{id:`${t}-point-bandwidths`,operation:q,variant:`point-bandwidths`,bindings:[{name:`pointWeights`,view:I,type:`f32`,access:`read`},{name:`pilot`,view:L,type:`f32`,access:`read`},{name:`logSum`,view:V,type:`f32`,access:`read`},{name:`weightSum`,view:B,type:`f32`,access:`read`},{name:`params`,view:n.parameters,type:`f32`,access:`read`},{name:`bandwidths`,view:z,type:`f32`,access:`read_write`}],invocationCount:A,workgroupSize:64,declarations:`const FACTOR_LIMIT: f32 = ${y(u)};`,body:de}),v(e,{id:`${t}-gather`,operation:q,variant:`gather-${s}-${l}`,bindings:[{name:`positions`,view:x,type:`f32`,access:`read`},{name:`pointWeights`,view:I,type:`f32`,access:`read`},{name:`bandwidths`,view:z,type:`f32`,access:`read`},{name:`params`,view:n.parameters,type:`f32`,access:`read`},...fe,...l===`probability`?[{name:`weightSum`,view:B,type:`f32`,access:`read`}]:[],{name:`valuesOut`,view:O.values,type:`f32`,access:`read_write`}],invocationCount:d,workgroupSize:64,declarations:`const WIDTH: u32 = ${_}u;
const HEIGHT: u32 = ${b}u;
const FACTOR_LIMIT: f32 = ${y(u)};
${G}`,body:`${W(!1)}
  var total = 0.0;
  if (valid) {
    ${K(pe(`sample`))}
  }
  ${me(l===`probability`)}`})),[...N,...ee.publishNodes]}},be=1400,Z=60;function Q({random:e,world:n}){let r=F(e,n,be,.35),i=Math.round(Z*n.width);return{...r,width:n.width,columns:i,index:R(r.positions),focus:{row:-1},grid:t({width:i,height:Z,cellSize:[n.width/i,1/Z],origin:[0,1]})}}var xe=I({parameters:B,caption:`USGS ComCat M4+ earthquakes around Japan, 2020–2024: adaptive kernel density; each event’s bandwidth narrows where events are dense. 35% of the sample is drawn from sparse cells, which adds to the contrast.`,createInputs:Q,build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),i=e.allocate(`parameters`,`float32`,J),a=e.allocate(`density`,`float32`,t.columns*Z),o=e.allocate(`point-bandwidths`,`float32`,t.count);return e.graph.add(new X({positions:r.view,parameters:i.view,grid:t.grid,indexGridSize:[40,24],indexBounds:[0,0,t.width,1],bandwidthFactorLimit:n.bandwidthFactorLimit,output:{values:a.view,pointBandwidths:o.view}})),{outputs:{positions:r,density:a,pointBandwidths:o},update:e=>i.write(Y({bandwidth:e.bandwidth,sensitivity:e.sensitivity},t.grid))}},rebuildOn:[`bandwidthFactorLimit`],buildCache:5,interaction:{kind:`probe`,hint:`hover an event`,rest:[.3,.4],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=L(t.index,e.x,e.y,t.focus.row);if(t.focus.row=a,a<0)return{};let o=[t.positions[a*2],t.positions[a*2+1]],s=i(n.pointBandwidths)?.[a];return{focus:a,glyphs:[{shape:`crosshair`,at:o,size:10},{shape:`ring`,at:o,radius:r.bandwidth,dashed:!0},...s&&Number.isFinite(s)?[{shape:`ring`,at:o,radius:s}]:[]],readout:`bandwidth ${z(s,3)} = h × ${z(s===void 0?void 0:s/r.bandwidth)} · M${t.magnitude[a].toFixed(1)}`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.density,columns:e.columns,rows:Z,range:[6,15],logarithmic:!0,smoothing:!0},{layer:`dots`,context:!0,positions:t.positions,radius:1.6,alpha:.6}]});export{xe as default};