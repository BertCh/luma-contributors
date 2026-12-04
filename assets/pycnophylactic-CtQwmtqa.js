import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./interpolation-view-validation-C5WhSIZb.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-gather-B0Pk5qPs.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{t as c}from"./gpu-sort-DJW-ayr2.js";import{o as l,s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,_ as p,j as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as g,n as _,r as v}from"./sorted-segment-sums-CXGMYNg_.js";import{a as y,b,d as x}from"./spatial-context-DmS4L1rK.js";import{i as S,n as C}from"./spherical-cell-area-C8ntpq_d.js";import{a as w,n as T}from"./raster-grid-metadata-DO6MhI3g.js";import{t as E}from"./zone-anchor-nodes-Bb7yGwQJ.js";import{n as D}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as O}from"./define-run-CmSjKmXo.js";import{j as k}from"./pointer-overlay-BrluZLp7.js";import{u as A}from"./inputs-whB07slW.js";import{Zp as j}from"./entry-preview-BpX85BBF.js";import{t as M}from"./grid-B-XGTu83.js";import{n as N,r as P,t as F}from"./zones-DteY9HLc.js";var I=`GPUPycnophylacticInterpolation`,L=[`converged`,`iterationCount`,`invalidCount`],R=Object.freeze({...y,measure:`area`}),z=class{id;props;spatialContext;constructor(r){let a=i(r,[`id`,`grid`,`zones`,`zoneCount`,`totals`,`maximumIterations`,`tolerance`,`spatialContext`,`parameters`,`zoneAnchorCells`,`kernel`,`output`]),o=i(a.output,[`mass`,`density`,`status`]),s=a.id??`pycnophylactic`,{status:c}=o;if(c){e(s,typeof c==`object`,`output.status must be a status map`);for(let t of D(c))L.some(e=>e===t)||e(s,c[t]===void 0,`output.status.${String(t)} is unsupported; use converged, iterationCount or invalidCount`)}r={...a,grid:T(a.grid),output:Object.freeze({...o,status:c&&i(c,L)})},this.id=s,this.spatialContext=b(s,r.spatialContext,R),this.props=Object.freeze({...r,spatialContext:r.spatialContext&&this.spatialContext});let l=w(s,r.grid);if(p(s,`zoneCount`,r.zoneCount),p(s,`maximumIterations`,r.maximumIterations,0,512),r.kernel!==void 0&&r.kernel!==`rook`&&r.kernel!==`box`)throw Error(`${s} kernel must be 'rook' or 'box'`);let{output:u}=r;if(m(r.zones,[`uint32`],`${s} zones`),m(r.totals,[`float32`],`${s} totals`),m(u.mass,[`float32`],`${s} output.mass`),r.zones.length!==l)throw Error(`${s} zones must contain one row per grid cell`);if(u.mass.length!==l)throw Error(`${s} output.mass must contain one row per grid cell`);if(r.totals.length!==r.zoneCount)throw Error(`${s} totals must contain zoneCount rows`);if(this.spatialContext.coordinateSpace===`longitude-latitude`)S(s,r.parameters);else if(r.parameters)throw Error(`${s} parameters need a longitude-latitude spatialContext`);if(u.density&&(m(u.density,[`float32`],`${s} output.density`),u.density.length!==l))throw Error(`${s} output.density must contain one row per grid cell`);if(r.zoneAnchorCells&&(m(r.zoneAnchorCells,[`uint32`],`${s} zoneAnchorCells`),r.zoneAnchorCells.length!==r.zoneCount))throw Error(`${s} zoneAnchorCells must have zoneCount rows`);if(r.tolerance&&(m(r.tolerance,[`float32`],`${s} tolerance`),r.tolerance.length<1))throw Error(`${s} tolerance must hold one float32`);for(let[e,t]of[[`output.status.converged`,u.status?.converged],[`output.status.iterationCount`,u.status?.iterationCount],[`output.status.invalidCount`,u.status?.invalidCount]])if(t&&(m(t,[`uint32`],`${s} ${e}`),t.length<1))throw Error(`${s} ${e} must hold one uint32`);if((u.status?.converged||u.status?.iterationCount)&&!r.tolerance)throw Error(`${s} output.status.converged and output.status.iterationCount need a tolerance`);n(s,this.getOutputBindings(),[{write:{mass:u.mass,density:u.density}},{write:{invalidCount:u.status?.invalidCount}},{write:{converged:u.status?.converged,iterationCount:u.status?.iterationCount}}]),t(s,this.getOutputViews(),this.getInputViews())}getInputViews(){let{props:e}=this;return[e.zones,e.totals,e.parameters,e.zoneAnchorCells,e.tolerance]}getOutputViews(){return Object.values(this.getOutputBindings())}getOutputBindings(){let{output:e}=this.props;return{"output.mass":e.mass,"output.density":e.density,"output.status.converged":e.status?.converged,"output.status.iterationCount":e.status?.iterationCount,"output.status.invalidCount":e.status?.invalidCount}}getCommandNodes(e){let{id:t,props:n}=this,{width:i,height:p}=n.grid,{totals:m,zoneCount:y,maximumIterations:b,output:S}=n;h(e,t,{zones:n.zones,totals:n.totals,parameters:n.parameters,zoneAnchorCells:n.zoneAnchorCells,tolerance:n.tolerance,...this.getOutputBindings()});let w=i*p;for(let[r,i]of Object.entries({cellScratch:w,zoneScratch:y,segmentOffsets:y+1,convergenceFlags:n.tolerance?2:0,iterationDispatch:n.tolerance?6:0}))f(e.device,t,r,i*Uint32Array.BYTES_PER_ELEMENT,`reduce the grid size or zoneCount`);let T=n.kernel??`rook`,D=this.spatialContext.coordinateSpace===`longitude-latitude`,{tolerance:O}=n,k=[],A=n.zones;if(n.zoneAnchorCells){let r=E(e,{id:t,operation:I,zones:A,zoneCount:y,anchorCells:n.zoneAnchorCells});A=r.zones,k.push(...r.nodes)}let j=r(e,`${t}-zone-counts`,`uint32`,y),M=r(e,`${t}-sort-keys`,`uint32`,w),N=r(e,`${t}-sort-indices`,`uint32`,w),P=r(e,`${t}-sorted-keys`,`uint32`,w),F=r(e,`${t}-sorted-indices`,`uint32`,w),L=r(e,`${t}-segment-offsets`,`uint32`,y+1);k.push(d(e,{id:`${t}-counts-clear`,operation:I,view:j,type:`u32`,value:`0u`}),u(e,{id:`${t}-counts`,operation:I,variant:`counts`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`counts`,view:j,type:`atomic<u32>`,access:`read_write`},{name:`sortKeys`,view:M,type:`u32`,access:`read_write`},{name:`sortIndices`,view:N,type:`u32`,access:`read_write`}],invocationCount:w,declarations:`const ZONE_COUNT: u32 = ${y}u;`,body:`let zone = zones[zonesOffset + index];
  if (zone < ZONE_COUNT) {
    atomicAdd(&counts[countsOffset + zone], 1u);
  }
  sortKeys[sortKeysOffset + index] = min(zone, ZONE_COUNT);
  sortIndices[sortIndicesOffset + index] = index;`}),...new c({id:`${t}-sort`,keys:M,values:N,outputKeys:P,outputValues:F,keyBits:g(y)}).getCommandNodes(e),...new s({id:`${t}-segment-scan`,input:j,output:L,mode:`exclusive`}).getCommandNodes(e),u(e,{id:`${t}-segment-total`,operation:I,variant:`segment-total`,bindings:[{name:`counts`,view:j,type:`u32`,access:`read`},{name:`segmentOffsets`,view:L,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LAST_ZONE: u32 = ${y-1}u;`,body:`segmentOffsets[segmentOffsetsOffset + LAST_ZONE + 1u] =
    segmentOffsets[segmentOffsetsOffset + LAST_ZONE] + counts[countsOffset + LAST_ZONE];`}));let R=r(e,`${t}-scratch`,`float32`,w),z=r(e,`${t}-sorted-values`,`float32`,w),B=r(e,`${t}-zone-sums`,`float32`,y),V=r(e,`${t}-zone-areas`,`float32`,y),H=`const ZONE_COUNT: u32 = ${y}u;
const WIDTH: u32 = ${i}u;
const HEIGHT: u32 = ${p}u;
fn getTotal(zone: u32) -> f32 {
  let total = totals[totalsOffset + zone];
  // Negative, NaN and infinite totals count as 0.
  let isFinite = (bitcast<u32>(total) & 0x7f800000u) != 0x7f800000u;
  return select(0.0, total, isFinite && total > 0.0);
}`,U=(n,r,i,o=!1)=>[...new a({id:`${t}-${n}-gather`,source:r,indices:F,output:z}).getCommandNodes(e),_(e,{id:`${t}-${n}-sum`,operation:I,segmentCount:y,input:z,segmentOffsets:L,output:i,...o?ee:{}})],W=D?r(e,`${t}-cell-areas`,`float32`,w):void 0;W?k.push(u(e,{id:`${t}-cell-areas`,operation:I,variant:`cell-areas`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`extent`,view:n.parameters,type:`f32`,access:`read`},{name:`cellAreas`,view:W,type:`f32`,access:`read_write`}],invocationCount:w,declarations:`const ZONE_COUNT: u32 = ${y}u;
const WIDTH: u32 = ${i}u;
const HEIGHT: u32 = ${p}u;
${C(x(this.spatialContext))}`,body:`var area = getPlacedCellArea(index / WIDTH);
  // Cells outside the zones and cells without a positive finite area carry no area.
  if (zones[zonesOffset + index] >= ZONE_COUNT || (bitcast<u32>(area) & 0x7f800000u) == 0x7f800000u || !(area > 0.0)) {
    area = 0.0;
  }
  cellAreas[cellAreasOffset + index] = area;`}),...U(`zone-areas`,W,V)):k.push(u(e,{id:`${t}-zone-areas`,operation:I,variant:`zone-areas-from-counts`,bindings:[{name:`counts`,view:j,type:`u32`,access:`read`},{name:`zoneAreas`,view:V,type:`f32`,access:`read_write`}],invocationCount:y,body:`zoneAreas[zoneAreasOffset + index] = f32(counts[countsOffset + index]);`}));let G=(n,i)=>{if(!W)return U(n,i,B,!0);let a=r(e,`${t}-${n}-mass`,`float32`,w);return[u(e,{id:`${t}-${n}-mass`,operation:I,variant:`mass`,...Q,bindings:[{name:`values`,view:i,type:`f32`,access:`read`},{name:`cellAreas`,view:W,type:`f32`,access:`read`},{name:`mass`,view:a,type:`f32`,access:`read_write`}],invocationCount:w,body:`mass[massOffset + index] = values[valuesOffset + index] * cellAreas[cellAreasOffset + index];`}),...U(n,a,B,!0)]};S.status?.invalidCount&&k.push(d(e,{id:`${t}-invalid-count-clear`,operation:I,view:S.status?.invalidCount,type:`u32`,value:`0u`,componentCount:1}),u(e,{id:`${t}-invalid-count`,operation:I,variant:`invalid-count`,bindings:[{name:`zoneAreas`,view:V,type:`f32`,access:`read`},{name:`invalidCount`,view:S.status?.invalidCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:y,body:`if (!(zoneAreas[zoneAreasOffset + index] > 0.0)) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
  }`}));let K=D||!!S.density,q=K?r(e,`${t}-surface`,`float32`,w):S.mass,J=e=>(b-1-e)%2==0?q:R,Y=b===0?q:J(0)===q?R:q;k.push(u(e,{id:`${t}-initialize`,operation:I,variant:`initialize`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`totals`,view:m,type:`f32`,access:`read`},{name:`zoneAreas`,view:V,type:`f32`,access:`read`},{name:`destination`,view:Y,type:`f32`,access:`read_write`}],invocationCount:w,declarations:H,body:`let zone = zones[zonesOffset + index];
  var value = 0.0;
  if (zone < ZONE_COUNT) {
    let area = zoneAreas[zoneAreasOffset + zone];
    value = select(0.0, getTotal(zone) / area, area > 0.0);
  }
  destination[destinationOffset + index] = value;`}));let X=O?r(e,`${t}-converged-flag`,`uint32`,2):void 0,Z=X?l(e,{id:`${t}-iteration-dispatch`,operation:I,shapes:[[w],v(y)]}):void 0,Q=Z?Z.getGate(0):{},ee=Z?Z.getGate(1):{};X&&Z&&k.push(u(e,{id:`${t}-converged-flag-clear`,operation:I,variant:`converged-flag-clear`,bindings:[{name:`flag`,view:X,type:`u32`,access:`read_write`},Z.binding],invocationCount:1,body:`flag[flagOffset] = 0u;
  flag[flagOffset + 1u] = 0u;
  ${Z.armWGSL}`}));let $=Y;for(let n=0;n<b;n++){let i=J(n),a=`iteration-${n}`;if(k.push(u(e,{id:`${t}-${a}-smooth`,operation:I,variant:`smooth-${T}`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`totals`,view:m,type:`f32`,access:`read`},{name:`source`,view:$,type:`f32`,access:`read`},{name:`destination`,view:i,type:`f32`,access:`read_write`}],invocationCount:w,...Q,declarations:H,body:`let zone = zones[zonesOffset + index];
  var result = 0.0;
  if (zone < ZONE_COUNT) {
    let column = i32(index % WIDTH);
    let row = i32(index / WIDTH);
    var sum = 0.0;
    var count = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let isCenter = dx == 0 && dy == 0;
        let isDiagonal = dx != 0 && dy != 0;
        if ((isCenter && ${T===`rook`?`true`:`false`}) || (isDiagonal && ${T===`rook`?`true`:`false`})) {
          continue;
        }
        let x = column + dx;
        let y = row + dy;
        if (x < 0 || y < 0 || x >= i32(WIDTH) || y >= i32(HEIGHT)) {
          continue;
        }
        let neighbor = u32(y) * WIDTH + u32(x);
        if (zones[zonesOffset + neighbor] < ZONE_COUNT) {
          sum += source[sourceOffset + neighbor];
          count += 1.0;
        }
      }
    }
    result = select(source[sourceOffset + index], sum / count, count > 0.0);
  }
  destination[destinationOffset + index] = result;`}),...G(`${a}-restore`,i),u(e,{id:`${t}-${a}-restore-apply`,operation:I,variant:`restore-and-clamp`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`totals`,view:m,type:`f32`,access:`read`},{name:`zoneAreas`,view:V,type:`f32`,access:`read`},{name:`zoneSums`,view:B,type:`f32`,access:`read`},{name:`destination`,view:i,type:`f32`,access:`read_write`}],invocationCount:w,...Q,declarations:H,body:`let zone = zones[zonesOffset + index];
  if (zone < ZONE_COUNT) {
    let area = zoneAreas[zoneAreasOffset + zone];
    // The shift is a density, so it restores the mass of the zone: sum(a * shift) = T - M.
    let shift = select(0.0, (getTotal(zone) - zoneSums[zoneSumsOffset + zone]) / area, area > 0.0);
    destination[destinationOffset + index] = max(destination[destinationOffset + index] + shift, 0.0);
  }`}),...G(`${a}-scale`,i),u(e,{id:`${t}-${a}-scale-apply`,operation:I,variant:`rescale`,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`totals`,view:m,type:`f32`,access:`read`},{name:`zoneAreas`,view:V,type:`f32`,access:`read`},{name:`zoneSums`,view:B,type:`f32`,access:`read`},{name:`destination`,view:i,type:`f32`,access:`read_write`}],invocationCount:w,...Q,declarations:H,body:`let zone = zones[zonesOffset + index];
  if (zone < ZONE_COUNT) {
    let total = getTotal(zone);
    let sum = zoneSums[zoneSumsOffset + zone];
    let area = zoneAreas[zoneAreasOffset + zone];
    // A zone whose clamped mass vanished is filled uniformly.
    destination[destinationOffset + index] = select(
      select(0.0, total / area, area > 0.0),
      destination[destinationOffset + index] * (total / sum),
      sum > 0.0
    );
  }`})),X&&O&&Z){let n=r(e,`${t}-${a}-change`,`float32`,w),s=r(e,`${t}-${a}-maximum`,`float32`,1);k.push(u(e,{id:`${t}-${a}-change`,operation:I,variant:`change`,...Q,bindings:[{name:`zones`,view:A,type:`u32`,access:`read`},{name:`totals`,view:m,type:`f32`,access:`read`},{name:`zoneAreas`,view:V,type:`f32`,access:`read`},{name:`source`,view:$,type:`f32`,access:`read`},{name:`destination`,view:i,type:`f32`,access:`read`},{name:`change`,view:n,type:`f32`,access:`read_write`}],invocationCount:w,declarations:H,body:`let zone = zones[zonesOffset + index];
  var value = 0.0;
  if (zone < ZONE_COUNT) {
    let area = zoneAreas[zoneAreasOffset + zone];
    // Change relative to the mean density of the zone; empty zones cannot change.
    let reference = select(0.0, getTotal(zone) / area, area > 0.0);
    if (reference > 0.0) {
      value = abs(destination[destinationOffset + index] - source[sourceOffset + index]) / reference;
    }
  }
  change[changeOffset + index] = value;`}),...new o({id:`${t}-${a}-maximum`,input:n,output:s,operation:`max`}).getCommandNodes(e),u(e,{id:`${t}-${a}-converged`,operation:I,variant:`converged-flag`,bindings:[{name:`maximumChange`,view:s,type:`f32`,access:`read`},{name:`tolerance`,view:O,type:`f32`,access:`read`},{name:`flag`,view:X,type:`u32`,access:`read_write`},Z.binding],invocationCount:1,body:`if (flag[flagOffset] != 0u) {
    return;
  }
  flag[flagOffset + 1u] = flag[flagOffset + 1u] + 1u;
  if (maximumChange[maximumChangeOffset] <= tolerance[toleranceOffset]) {
    flag[flagOffset] = 1u;
    ${Z.disarmWGSL}
  }`}))}$=i}return X&&b>0&&k.push(u(e,{id:`${t}-settle`,operation:I,variant:`settle`,bindings:[{name:`flag`,view:X,type:`u32`,access:`read`},{name:`scratch`,view:R,type:`f32`,access:`read`},{name:`surface`,view:q,type:`f32`,access:`read_write`}],invocationCount:w,declarations:`const ITERATIONS: u32 = ${b}u;`,body:`if ((ITERATIONS - flag[flagOffset + 1u]) % 2u == 1u) {
    surface[surfaceOffset + index] = scratch[scratchOffset + index];
  }`})),K&&k.push(u(e,{id:`${t}-convert`,operation:I,variant:`convert${W?`-area`:``}${S.density?`-density`:``}`,bindings:[{name:`surface`,view:q,type:`f32`,access:`read`},...W?[{name:`cellAreas`,view:W,type:`f32`,access:`read`}]:[],{name:`output`,view:S.mass,type:`f32`,access:`read_write`},...S.density?[{name:`density`,view:S.density,type:`f32`,access:`read_write`}]:[]],invocationCount:w,body:`let value = surface[surfaceOffset + index];
  output[outputOffset + index] = value${W?` * cellAreas[cellAreasOffset + index]`:``};
  ${S.density?`density[densityOffset + index] = value;`:``}`})),(S.status?.converged||S.status?.iterationCount)&&k.push(u(e,{id:`${t}-status`,operation:I,variant:`status`,bindings:[{name:`flag`,view:X,type:`u32`,access:`read`},...S.status?.converged?[{name:`converged`,view:S.status?.converged,type:`u32`,access:`read_write`}]:[],...S.status?.iterationCount?[{name:`iterationCount`,view:S.status?.iterationCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,body:`${S.status?.converged?`converged[convergedOffset] = flag[flagOffset];`:``}
  ${S.status?.iterationCount?`iterationCount[iterationCountOffset] = flag[flagOffset + 1u];`:``}`})),k}},B=O({parameters:j,caption:`Chicago tract populations redistributed to cells while preserving each tract total.`,createInputs:({world:e})=>({grid:M(e,40),world:e}),build(e,{grid:t,world:n},r){let i=A(k(11),n,Math.sqrt(r.zoneCount)),a=F(e,t,i),o=e.upload(`totals`,`float32`,i.population),s=P(t,i),c=0;i.population.forEach((e,t)=>{c=Math.max(c,e/Math.max(1,s[t]))});let l=e.allocate(`surface`,`float32`,t.columns*t.rows);return e.graph.add(new z({grid:t.grid,zones:a.view,zoneCount:i.count,totals:o.view,maximumIterations:r.maximumIterations,kernel:r.kernel===0?`rook`:`box`,output:{mass:l.view}})),{outputs:{surface:l,rangeMaximum:c,totals:N(e,a,o,`tract-totals`,e.upload(`tract-cells`,`float32`,s))}}},interaction:{kind:`swipe`,hint:`swipe totals and surface`,rest:[.5,.5],resolve:(e,{values:t})=>({curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:`tract totals | after ${t.maximumIterations} iterations`})},draw:({inputs:e,outputs:t,interaction:n,world:r})=>{let i=n.curtain??r.width/2,a=[0,t.rangeMaximum];return[{layer:`raster`,values:t.totals,columns:e.grid.columns,rows:e.grid.rows,range:a,clip:{side:`left`,x:i}},{layer:`raster`,values:t.surface,columns:e.grid.columns,rows:e.grid.rows,range:a,smoothing:!0,clip:{side:`right`,x:i}}]}});export{B as default};