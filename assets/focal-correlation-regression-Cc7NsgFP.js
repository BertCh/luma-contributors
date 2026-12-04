import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{c as i,d as a,f as o,g as s,i as c,r as l,u}from"./raster-band-utils-CSuUYOxG.js";import{D as d,_ as f,j as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as h}from"./wgsl-common-BKrfDSni.js";import{a as g,n as _}from"./raster-grid-metadata-DO6MhI3g.js";import{t as v}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as y}from"./define-run-CmSjKmXo.js";import{i as b,l as x,p as S}from"./inputs-whB07slW.js";import{c as C}from"./pointer-overlay-BrluZLp7.js";import{Xl as w}from"./entry-preview-BpX85BBF.js";import{i as T,r as E}from"./gestures-1xRYRQUE.js";import{i as D,n as O,t as k}from"./bands-B1XJ904f.js";function A(e){return`
${h}
${v}
const WIDTH: i32 = ${e.grid.width};
const HEIGHT: i32 = ${e.grid.height};
const RADIUS: i32 = ${e.radius};
fn reflectCoordinate(value: i32, length: i32) -> i32 {
  if (length <= 1) { return 0; }
  let period = (length - 1) * 2;
  let reflected = ((value % period) + period) % period;
  return select(reflected, period - reflected, reflected >= length);
}
fn getSampleIndex(column: i32, row: i32) -> i32 {
  ${e.borderMode===`clamp`?`return clamp(row, 0, HEIGHT - 1) * WIDTH + clamp(column, 0, WIDTH - 1);`:e.borderMode===`reflect`?`return reflectCoordinate(row, HEIGHT) * WIDTH + reflectCoordinate(column, WIDTH);`:`if (column < 0 || column >= WIDTH || row < 0 || row >= HEIGHT) { return -1; }
  return row * WIDTH + column;`}
}
fn getPair(sampleIndex: i32) -> vec2<f32> {
  if (sampleIndex < 0) { return vec2<f32>(bitcast<f32>(0x7fc00000u | (u32(sampleIndex) & 0u))); }
  return vec2<f32>(predictor[predictorOffset + u32(sampleIndex)], response[responseOffset + u32(sampleIndex)]);
}
fn isPairValid(pair: vec2<f32>) -> bool {
  return isFiniteValue(pair.x) && isFiniteValue(pair.y);
}`}function j(e){return`
let column = i32(index % u32(WIDTH));
let row = i32(index / u32(WIDTH));
let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
var count = 0u;
var missingPair = ${e.propagateCenterNoData?`!isPairValid(getPair(i32(index)))`:`false`};
var anchor = vec2<f32>(0.0);
var totalDifference = vec2<f32>(0.0);
for (var rowOffset = -RADIUS; rowOffset <= RADIUS; rowOffset++) {
  for (var columnOffset = -RADIUS; columnOffset <= RADIUS; columnOffset++) {
    let pair = getPair(getSampleIndex(column + columnOffset, row + rowOffset));
    if (!isPairValid(pair)) { ${e.noDataPolicy===`propagate`?`missingPair = true;`:``} continue; }
    if (count == 0u) { anchor = pair; }
    totalDifference += pair - anchor;
    count++;
  }
}
pairedCount[pairedCountOffset + index] = count;
var code = select(0u, 1u, count < ${e.minimumCount??2}u) | select(0u, 2u, missingPair);
var covariance = invalid;
var correlation = invalid;
var slope = invalid;
var intercept = invalid;
var rSquared = invalid;
var residualSumSquares = invalid;
if (code == 0u) {
  let meanDifference = totalDifference / f32(count);
  var predictorSquares = 0.0;
  var responseSquares = 0.0;
  var crossProducts = 0.0;
  var centeredTotals = vec2<f32>(0.0);
  for (var rowOffset = -RADIUS; rowOffset <= RADIUS; rowOffset++) {
    for (var columnOffset = -RADIUS; columnOffset <= RADIUS; columnOffset++) {
      let pair = getPair(getSampleIndex(column + columnOffset, row + rowOffset));
      if (!isPairValid(pair)) { continue; }
      let centered = (pair - anchor) - meanDifference;
      centeredTotals += centered;
      predictorSquares += centered.x * centered.x;
      responseSquares += centered.y * centered.y;
      crossProducts += centered.x * centered.y;
    }
  }
  // A backend may reassociate (pair - anchor) - meanDifference into pair minus a
  // rounded large centroid. Correct its nonzero residual mean using only small values.
  let correctedPredictorSquares = predictorSquares - centeredTotals.x * (centeredTotals.x / f32(count));
  let correctedResponseSquares = responseSquares - centeredTotals.y * (centeredTotals.y / f32(count));
  let correctedCrossProducts = crossProducts - centeredTotals.x * (centeredTotals.y / f32(count));
  if (!isFiniteValue(predictorSquares) || !isFiniteValue(responseSquares) || !isFiniteValue(crossProducts) ||
      !isPairValid(centeredTotals) || !isFiniteValue(correctedPredictorSquares) ||
      !isFiniteValue(correctedResponseSquares) || !isFiniteValue(correctedCrossProducts)) {
    code |= 16u;
  } else {
    predictorSquares = max(0.0, correctedPredictorSquares);
    responseSquares = max(0.0, correctedResponseSquares);
    crossProducts = correctedCrossProducts;
    covariance = crossProducts / f32(count${e.covarianceNormalization===`population`?``:` - 1u`});
    if (predictorSquares == 0.0) { code |= 4u; }
    if (responseSquares == 0.0) { code |= 8u; }
    if (predictorSquares > 0.0) {
      slope = getScaledQuotient(crossProducts, predictorSquares, 1.0, 0);
      intercept = (anchor.y - slope * anchor.x) + (meanDifference.y - slope * meanDifference.x);
      residualSumSquares = 0.0;
      var residualTotal = 0.0;
      for (var rowOffset = -RADIUS; rowOffset <= RADIUS; rowOffset++) {
        for (var columnOffset = -RADIUS; columnOffset <= RADIUS; columnOffset++) {
          let pair = getPair(getSampleIndex(column + columnOffset, row + rowOffset));
          if (!isPairValid(pair)) { continue; }
          let centered = (pair - anchor) - meanDifference;
          let residual = centered.y - slope * centered.x;
          residualTotal += residual;
          residualSumSquares += residual * residual;
        }
      }
      // The same centroid rounding adds a constant to every fitted residual.
      // Remove its squared mean without rebuilding any large original-coordinate mean.
      let correctedResidualSquares = residualSumSquares - residualTotal * (residualTotal / f32(count));
      if (!isFiniteValue(residualSumSquares) || !isFiniteValue(correctedResidualSquares)) {
        code |= 16u;
      } else {
        residualSumSquares = max(0.0, correctedResidualSquares);
      }
      if (responseSquares > 0.0) {
        // Divide successively to avoid overflowing the product of the two squared sums.
        correlation = clamp(getScaledQuotient(crossProducts, sqrt(predictorSquares), sqrt(responseSquares), 0), -1.0, 1.0);
        rSquared = clamp(1.0 - getScaledQuotient(residualSumSquares, responseSquares, 1.0, 0), 0.0, 1.0);
      }
      if (!isFiniteValue(slope) || !isFiniteValue(intercept) || !isFiniteValue(residualSumSquares) ||
          (responseSquares > 0.0 && (!isFiniteValue(correlation) || !isFiniteValue(rSquared)))) {
        code |= 16u;
      }
    }
  }
}
if ((code & 16u) != 0u) {
  covariance = invalid; correlation = invalid; slope = invalid;
  intercept = invalid; rSquared = invalid; residualSumSquares = invalid;
}
let destination = metricsOffset + index * 6u;
metrics[destination] = covariance;
metrics[destination + 1u] = correlation;
metrics[destination + 2u] = slope;
metrics[destination + 3u] = intercept;
metrics[destination + 4u] = rSquared;
metrics[destination + 5u] = residualSumSquares;
status[statusOffset + index] = code;`}var M=6,N=[`covariance`,`correlation`,`slope`,`intercept`,`rSquared`,`residualSumSquares`],P=class{id;props;requiredHalo;constructor(t){let n=r(t,[`id`,`grid`,`predictor`,`response`,`radius`,`borderMode`,`noDataPolicy`,`propagateCenterNoData`,`minimumCount`,`covarianceNormalization`,`output`]),a=Object.freeze({...n,grid:_(n.grid),predictor:Object.freeze(i(n.predictor)),response:Object.freeze(i(n.response)),output:r(n.output,[`pairedCount`,`status`,...N])});this.id=a.id??`raster-focal-pairs`,s(this.id,`noDataPolicy`,a.noDataPolicy??`ignore`,[`ignore`,`propagate`]),this.props=a,this.requiredHalo=a.radius;let c=g(this.id,a.grid);u(a.predictor,a.grid,`${this.id} predictor`),u(a.response,a.grid,`${this.id} response`),f(this.id,`radius`,a.radius,0,8),f(this.id,`minimumCount`,a.minimumCount??2,2,289),e(this.id,[`nodata`,`clamp`,`reflect`].includes(a.borderMode??`nodata`),`borderMode must be 'nodata', 'clamp' or 'reflect' (got ${a.borderMode})`),e(this.id,[`sample`,`population`].includes(a.covarianceNormalization??`sample`),`covarianceNormalization must be 'sample' or 'population'`),e(this.id,a.propagateCenterNoData===void 0||typeof a.propagateCenterNoData==`boolean`,`propagateCenterNoData must be a boolean`),e(this.id,N.some(e=>a.output[e]),`output must request at least one float metric`),f(this.id,`grid cell count`,c,1,Math.floor(4294967295/M));for(let[t,n]of Object.entries(a.output))n&&(p(n,[t===`pairedCount`||t===`status`?`uint32`:`float32`],this.id),e(this.id,n.length>=c,`output.${t} must hold at least one entry per cell`));o(this.id,Object.values(a.output),[...l(a.predictor),...l(a.response)])}getCommandNodes(e){let r=this.props,i=r.grid.width*r.grid.height;t(e,this.id,[...l(r.predictor),...l(r.response),...Object.values(r.output)],{"canonical band planes":i*4,"focal metrics":i*N.length*4});let{id:o,props:s}=this;a(o,e,s.predictor,[]),a(o,e,s.response,[]),d(o,e,Object.values(s.output));let u=c(e,`${o}-predictor`,s.predictor,s.grid,!0),f=c(e,`${o}-response`,s.response,s.grid,!0),p=s.grid.width*s.grid.height,h=n(e,`${o}-metrics`,`float32`,p*N.length),g=m(e,{id:`${o}-moments`,operation:`GPURasterFocalPairs`,invocationCount:p,bindings:[{name:`predictor`,view:u.band.storage.values,type:`f32`,access:`read`},{name:`response`,view:f.band.storage.values,type:`f32`,access:`read`},{name:`metrics`,view:h,type:`f32`,access:`read_write`},{name:`pairedCount`,view:s.output.pairedCount,type:`u32`,access:`read_write`},{name:`status`,view:s.output.status,type:`u32`,access:`read_write`}],declarations:A(s),body:j(s)}),_=N.flatMap((e,t)=>s.output[e]?[{name:e,slot:t,view:s.output[e]}]:[]),v=m(e,{id:`${o}-outputs`,operation:`GPURasterFocalPairs`,invocationCount:p,bindings:[{name:`metrics`,view:h,type:`f32`,access:`read`},..._.map(({name:e,view:t})=>({name:e,view:t,type:`f32`,access:`read_write`}))],body:_.map(({name:e,slot:t})=>`${e}[${e}Offset + index] = metrics[metricsOffset + index * 6u + ${t}u];`).join(`
`)});return[...u.nodes,...f.nodes,g,v]}},F=[`slope`,`correlation`,`rSquared`,`intercept`],I=[.03,.05,.3,.36],L=289,R=y({parameters:w,rebuildOn:[`radius`,`minimumCount`],caption:`Predictor and response bands in; the local regression of one on the other out.`,createInputs:async e=>{let{random:t,world:n}=e,r=await b(n,S(e,65536,180)),i=x(t,2,2),a=Float32Array.from(r.values,()=>t()-.5),o=Float32Array.from(r.values,(e,t)=>{let n=Math.floor(t/r.columns),a=t%r.columns;return 2*i((a+.5)/r.columns,(n+.5)/r.rows)-1});return{...r,noise:a,slope:o,scatterX:[0,1],scatterY:[-1,1]}},build(e,t,n){let r=t.values.length,i=D(e,t,`predictor`,t.values),a=D(e,t,`response`,t.values),o={pairedCount:e.allocate(`paired-count`,`uint32`,r),status:e.allocate(`status`,`uint32`,r),correlation:e.allocate(`correlation`,`float32`,r),slope:e.allocate(`slope`,`float32`,r),intercept:e.allocate(`intercept`,`float32`,r),rSquared:e.allocate(`r-squared`,`float32`,r)};return e.graph.add(new P({grid:O(t),predictor:i.band,response:a.band,radius:n.radius,minimumCount:n.minimumCount,output:{pairedCount:o.pairedCount.view,status:o.status.view,correlation:o.correlation.view,slope:o.slope.view,intercept:o.intercept.view,rSquared:o.rSquared.view}})),{outputs:{...o,predictor:i.buffer,windowPredictor:e.allocate(`window-predictor`,`float32`,L),windowResponse:e.allocate(`window-response`,`float32`,L)},update:e=>a.buffer.write(Float32Array.from(t.values,(n,r)=>n*t.slope[r]+t.noise[r]*e.noise))}},interaction:{kind:`window`,hint:`move the regression window`,rest:[.5,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{column:o,row:s,index:c}=E(t,i,e),l=new Float32Array(L).fill(NaN),u=new Float32Array(L).fill(NaN),d=0;for(let e=Math.max(0,s-r.radius);e<=Math.min(t.rows-1,s+r.radius);e++)for(let n=Math.max(0,o-r.radius);n<=Math.min(t.columns-1,o+r.radius);n++){let i=e*t.columns+n;l[d]=t.values[i],u[d]=t.values[i]*t.slope[i]+t.noise[i]*r.noise,d++}let f=e=>e.filter(Number.isFinite),p=e=>{let t=f(e),n=Math.min(...t),r=Math.max(...t),i=Math.max((r-n)*.15,.001);return[n-i,r+i]};t.scatterX=p(l),t.scatterY=p(u),n.windowPredictor.write(l),n.windowResponse.write(u);let m=a(n.slope),h=a(n.intercept),g=a(n.correlation),[_,v]=t.scatterX,[y,b]=t.scatterY,x=(e,t)=>[i.width*(I[0]+(e-_)/(v-_)*(I[2]-I[0])),i.height*(I[1]+(t-y)/(b-y)*(I[3]-I[1]))],S=e=>h&&m?h[c]+m[c]*e:0;return{glyphs:[T(t,i,o,s,r.radius),{shape:`box`,minimum:x(_,y),maximum:x(v,b)},...m&&h?[{shape:`line`,from:x(_,S(_)),to:x(v,S(v))}]:[]],readout:`slope ${m?C(m[c]):`-`} | r ${g?C(g[c]):`-`} | ${d} pairs`}}},draw:({inputs:e,outputs:t,values:n})=>{let r=F[Math.round(n.metric)];return[k(e,t.predictor,{context:!0}),k(e,t[r],{ramp:r===`slope`||r===`correlation`?`diverging`:`sequential`,range:r===`slope`?[-1.5,1.5]:r===`correlation`?[-1,1]:`auto`,smoothing:!0}),{layer:`chart`,kind:`scatter`,values:t.windowResponse,xValues:t.windowPredictor,xRange:e.scatterX,range:e.scatterY,color:[1,1,1,.9],radius:3,rectangle:I}]}});export{R as default};