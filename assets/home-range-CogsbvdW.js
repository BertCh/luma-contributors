import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./trajectory-binding-validation-wnXxmVgH.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{b as i,s as a}from"./spatial-context-DmS4L1rK.js";import{C as o,D as s,N as c,O as l,_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as m}from"./trajectory-common-pdQAJP1C.js";import{d as h,f as g,p as _}from"./trajectory-metrics-kernels-BoQp61qN.js";import{r as v,t as y}from"./movement-common-CynR-2Ys.js";import{t as b}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as x}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{r as S}from"./movement-_Ltf_jN0.js";var C=`${b}
${x}
fn bridgeFixOffset(position: f32, minimum: f32, maximum: f32, cell: u32, dimension: u32) -> vec2<f32> {
  let numerator = f32(cell) + 0.5;
  let fraction = numerator / f32(dimension);
  let fractionProduct = fraction * f32(dimension);
  let fractionLow = ((numerator - fractionProduct) - getMultiplicationRoundingError(fraction, f32(dimension), fractionProduct)) / f32(dimension);
  let span = maximum - minimum;
  let spanLow = getAdditionRoundingError(maximum, -minimum, span);
  let center = span * fraction;
  let centerLow = (getMultiplicationRoundingError(span, fraction, center) + spanLow * fraction) + span * fractionLow;
  let fix = position - minimum;
  let fixLow = getAdditionRoundingError(position, -minimum, fix);
  let difference = fix - center;
  let correction = (fixLow - centerLow) + getAdditionRoundingError(fix, -center, difference);
  return vec2<f32>(difference, correction);
}
fn bridgeMeanOffset(start: vec2<f32>, end: vec2<f32>, fraction: f32) -> f32 {
  let difference = end.x - start.x;
  let differenceLow = (end.y - start.y) + getAdditionRoundingError(end.x, -start.x, difference);
  let scaled = difference * fraction;
  let scaledLow = getMultiplicationRoundingError(difference, fraction, scaled) + differenceLow * fraction;
  let mean = start.x + scaled;
  let meanLow = (start.y + scaledLow) + getAdditionRoundingError(start.x, scaled, mean);
  return mean + meanLow;
}
fn bridgeAxisOutside(first: f32, second: f32, limit: f32) -> bool {
  var nearest = 0.0;
  if (first > 0.0 && second > 0.0) { nearest = min(first, second); }
  if (first < 0.0 && second < 0.0) { nearest = max(first, second); }
  return nearest * nearest > limit;
}`,w=`GPUBrownianBridgeUtilization`,T=16384;function E(t,n,r){return e(t,n===void 0||n===`full`||n===`truncate-at-seven-sigma`,`tailPolicy must be full or truncate-at-seven-sigma; received ${n}`),n??r}function D(t,n=new Float32Array(4)){if(n.length<4)throw Error(`${w} parameter target must hold 4 elements`);let r=[t.extent[0],t.extent[1],t.extent[2],t.extent[3]],i=Float32Array.from(r),[a,o,s,c]=i;return e(w,r.every(e=>typeof e==`number`)&&i.every(Number.isFinite)&&s>a&&c>o,`extent must have finite float32 endpoints with max > min on each axis; received [${t.extent.join(`, `)}], encoded [${i.join(`, `)}]; subtract the same local origin from positions and extent`),n.set(i),n}var O=class{id;rowCount;subStepCount;props;constructor(t){let r=t.id??`brownian-bridge-utilization`;E(r,t.tailPolicy,`truncate-at-seven-sigma`),i(r,t.spatialContext,a);let{positions:o,timestamps:s,trackOffsets:p,gridSize:h,output:g}=t;d(o,[`float32x2`],`${r} positions`),d(s,[`float32`,`uint32x2`],`${r} timestamps`),d(p,[`uint32`],`${r} trackOffsets`),this.rowCount=o.length,u(r,`fix count`,this.rowCount,0),l(r,`fix count`,this.rowCount,T),c(r,`timestamps`,s,this.rowCount),m(r,s,t.temporalContext),e(r,p.length>=1,`trackOffsets must contain at least one terminal row`),d(t.motionVariances,[`float32`],`${r} motionVariances`),c(r,`motionVariances`,t.motionVariances,this.rowCount),d(t.locationErrors,[`float32`],`${r} locationErrors`),c(r,`locationErrors`,t.locationErrors,this.rowCount),u(r,`gridSize columns`,h[0]),u(r,`gridSize rows`,h[1]),d(t.parameters,[`float32`],`${r} parameters`),e(r,t.parameters.length>=4,`parameters must contain 4 float32 rows`),this.subStepCount=t.subStepCount??15,u(r,`subStepCount`,this.subStepCount,1,256),d(g.density,[`float32`],`${r} output.density`),c(r,`output.density`,g.density,h[0]*h[1]),n(r,t.output),f(r,[g.density],[o,s,p,t.motionVariances,t.locationErrors,t.parameters]),this.id=r,this.props={...t,gridSize:[...t.gridSize],output:{...t.output}}}getCommandNodes(e){t(e,this.id,this.props);let{id:n,props:i,rowCount:a,subStepCount:c}=this,{positions:l,timestamps:u,trackOffsets:d,gridSize:f,output:m}=i;if(s(n,e,[l,u,d,i.motionVariances,i.locationErrors,i.parameters,m.density]),o(e.device,n,`output.density`,f[0]*f[1]*4,`use a smaller grid`),a<2)return[p(e,{id:`${n}-empty-density`,operation:w,variant:`empty-density`,invocationCount:f[0]*f[1],bindings:[{name:`density`,view:m.density,type:`f32`,access:`read_write`}],body:`density[densityOffset + index] = 0.0;`})];let b=r(e,`${n}-row-starts`,`uint32`,a),x=r(e,`${n}-row-ends`,`uint32`,a),S=r(e,`${n}-row-tracks`,`uint32`,a),T=g(i);return[...v(e,{id:`${n}-row-bounds`,operation:w,trackOffsets:d,rowCount:a,rowStarts:b,rowEnds:x,rowTracks:S}),p(e,{id:`${n}-density`,operation:w,variant:T,invocationCount:f[0]*f[1],bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},...h(i),{name:`rowEnds`,view:x,type:`u32`,access:`read`},{name:`motionVariances`,view:i.motionVariances,type:`f32`,access:`read`},{name:`locationErrors`,view:i.locationErrors,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`density`,view:m.density,type:`f32`,access:`read_write`}],declarations:`${_(T)}
${C}
const COLUMNS: u32 = ${f[0]}u;
const ROWS: u32 = ${f[1]}u;
const FIX_COUNT: u32 = ${a}u;
const SUB_STEPS: u32 = ${c}u;
const CUTOFF: f32 = 7.0;
const TRUNCATE_TAILS: bool = ${E(n,i.tailPolicy,`truncate-at-seven-sigma`)===`truncate-at-seven-sigma`};
const TWO_PI: f32 = 6.283185307179586;
fn fixPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,body:`
  let minimum = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let maximum = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  var weightedDensity = 0.0;
  var totalDuration = 0.0;
  for (var row = 0u; row + 1u < FIX_COUNT; row = row + 1u) {
    let trackEnd = rowEnds[rowEndsOffset + row];
    if (trackEnd == ${y} || row + 1u >= trackEnd) {
      continue;
    }
    let duration = timeDifferenceRows(row + 1u, row);
    if (!(duration > 0.0)) {
      continue;
    }
    totalDuration = totalDuration + duration;
    let start = fixPosition(row);
    let end = fixPosition(row + 1u);
    // Centre each segment at this cell, preserving the low part of distant-origin subtraction.
    let startX = bridgeFixOffset(start.x, minimum.x, maximum.x, index % COLUMNS, COLUMNS);
    let startY = bridgeFixOffset(start.y, minimum.y, maximum.y, index / COLUMNS, ROWS);
    let endX = bridgeFixOffset(end.x, minimum.x, maximum.x, index % COLUMNS, COLUMNS);
    let endY = bridgeFixOffset(end.y, minimum.y, maximum.y, index / COLUMNS, ROWS);
    let pathStart = vec2<f32>(startX.x + startX.y, startY.x + startY.y);
    let pathEnd = vec2<f32>(endX.x + endX.y, endY.x + endY.y);
    let motion = max(motionVariances[motionVariancesOffset + row], 0.0);
    let errorFrom = locationErrors[locationErrorsOffset + row];
    let errorTo = locationErrors[locationErrorsOffset + row + 1u];
    let largestError = max(abs(errorFrom), abs(errorTo));
    let cutoffVariance = 0.25 * duration * motion + largestError * largestError;
    let cutoffSquared = CUTOFF * CUTOFF * cutoffVariance;
    if (TRUNCATE_TAILS && (bridgeAxisOutside(pathStart.x, pathEnd.x, cutoffSquared) || bridgeAxisOutside(pathStart.y, pathEnd.y, cutoffSquared))) {
      continue;
    }
    var segmentDensity = 0.0;
    for (var step = 0u; step < SUB_STEPS; step = step + 1u) {
      let fraction = (f32(step) + 0.5) / f32(SUB_STEPS);
      let mean = vec2<f32>(bridgeMeanOffset(startX, endX, fraction), bridgeMeanOffset(startY, endY, fraction));
      let variance = duration * fraction * (1.0 - fraction) * motion +
        (1.0 - fraction) * (1.0 - fraction) * errorFrom * errorFrom +
        fraction * fraction * errorTo * errorTo;
      if (variance > 0.0) {
        let offset = -mean;
        segmentDensity = segmentDensity + exp(-dot(offset, offset) / (2.0 * variance)) / (TWO_PI * variance);
      }
    }
    weightedDensity = weightedDensity + duration * segmentDensity / f32(SUB_STEPS);
  }
  density[densityOffset + index] = select(0.0, weightedDensity / totalDuration, totalDuration > 0.0);`})]}};function k(e){let t=S(e,8),n=0,r=-1;for(let e=0;e<t.trackCount;e++){let i=0;for(let n=t.trackOffsets[e];n<t.trackOffsets[e+1]-1;n++)i+=Math.hypot(t.positions[n*2+2]-t.positions[n*2],t.positions[n*2+3]-t.positions[n*2+1]);i>r&&(n=e,r=i)}let i=t.trackOffsets[n],a=t.trackOffsets[n+1],o=t.positions.slice(i*2,a*2),s={...t,trackCount:1,rowCount:a-i,positions:o,timestamps:t.timestamps.slice(i,a),trackOffsets:Uint32Array.of(0,a-i),segments:t.segments.slice((i-n)*4,(a-n-1)*4),segmentCount:a-i-1},c=Float32Array.from(o,(e,t)=>t%2==1?1-e:e);return{...s,world:e,columns:Math.round(64*e.width),rows:64,mirrored:c}}function A(e,t){let n=e.allocate(`motion-variances`,`float32`,t.rowCount),r=e.allocate(`location-errors`,`float32`,t.rowCount),i=e.allocate(`bridge-parameters`,`float32`,4),a=e.allocate(`density`,`float32`,t.columns*t.rows);return e.graph.add(new O({positions:e.upload(`positions`,`float32x2`,t.mirrored).view,timestamps:e.upload(`timestamps`,`float32`,t.timestamps).view,trackOffsets:e.upload(`offsets`,`uint32`,t.trackOffsets).view,motionVariances:n.view,locationErrors:r.view,gridSize:[t.columns,t.rows],parameters:i.view,subStepCount:15,output:{density:a.view}})),{density:a,segments:e.upload(`segments`,`float32x4`,t.segments),write(e,a){i.write(D({extent:[0,0,t.world.width,t.world.height]})),n.write(new Float32Array(t.rowCount).fill(e)),r.write(new Float32Array(t.rowCount).fill(a))}}}function j(e,t,n){let{columns:r,rows:i,positions:a,timestamps:o,trackOffsets:s,world:c}=e,l=new Float64Array(r*i),u=0,d=n*n;for(let e=0;e<s.length-1;e++)for(let n=s[e];n<s[e+1]-1;n++){let e=o[n+1]-o[n];if(!(e<=0)){u+=e;for(let o=0;o<15;o++){let s=(o+.5)/15,u=e*s*(1-s)*t+((1-s)**2+s**2)*d;if(u<=0)continue;let f=a[n*2]+s*(a[n*2+2]-a[n*2]),p=a[n*2+1]+s*(a[n*2+3]-a[n*2+1]);for(let t=0;t<i;t++){let n=1-(t+.5)/i;for(let i=0;i<r;i++){let a=((i+.5)/r*c.width-f)**2+(n-p)**2;a>49*u||(l[t*r+i]+=e/15*Math.exp(-a/(2*u))/(2*Math.PI*u))}}}}}return Float32Array.from(l,e=>e/u)}export{k as n,j as r,A as t};