import{n as e,r as t}from"./construction-snapshot-DoJVhTks.js";import{b as n,d as r,s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as a,D as o,_ as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{a as p,c as m,d as h,f as g,h as _,i as v,l as y,m as b,n as x,o as S,p as C,r as w,s as T,t as E,u as D}from"./column-moment-nodes-BZNHHzdO.js";import{t as O}from"./dense-solve-wgsl-TACaV1qx.js";import{r as k}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as A}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{t as j}from"./finite-mean-wgsl-BLGvSKXq.js";import{n as M}from"./define-run-CmSjKmXo.js";import{B as N,V as P}from"./pointer-overlay-BrluZLp7.js";import{i as F,o as I}from"./text-fVlFSh6m.js";import{rg as L}from"./entry-preview-BpX85BBF.js";var R=[`validity`,`converged`,`iterationLimitReached`,`iterationCount`,`validCount`],z=3;function B(e,t){return R.length+e*(z+t)}function V(e,t){return`
const COMPONENT_COUNT: u32 = ${t}u;
const FRAME_WORDS: u32 = ${z}u;
const FRAME_START = modelOffset + ${R.length}u;
const LOADING_START = FRAME_START + ${e}u * FRAME_WORDS;
`}function H(e,t){let n=e**2;return{declarations:v+S+y(e)+V(e,t)+p+D(`extents`)+T+m(e,!0)+h(`moments`)+g(`moments`)+k+j+O+A(e)+U(e),body:`
let observationCount = readColumnMoment(0u).count;
var covarianceValid = observationCount >= 2.0;
var matrix: array<f32, ${n}>;
var magnitude = 0.0;
for (var pairIndex = 0u; pairIndex < PAIR_COUNT; pairIndex++) {
  let columns = getColumnPair(pairIndex);
  let extent = readColumnExtent(pairIndex);
  let moment = readColumnMoment(pairIndex);
  let firstFrame = getColumnFrame(extent.x, extent.z);
  let secondFrame = getColumnFrame(extent.y, extent.w);
  if (columns.x == columns.y) {
    let frameOffset = FRAME_START + columns.x * FRAME_WORDS;
    model[frameOffset] = firstFrame.origin;
    model[frameOffset + 1u] = f32(firstFrame.power);
    var shiftedMean = 0.0;
    var columnMean = getNaN();
    if (observationCount > 0.0) {
      shiftedMean = getFiniteFixedPointMean(readColumnSum(0u, columns.x),
        ${C}i, u32(observationCount));
      // A mean within the scaled extrema cannot round beyond the representable input range.
      let scaledMean = clamp(firstFrame.origin + shiftedMean,
        normalizeColumnValue(extent.x, firstFrame.power), normalizeColumnValue(extent.z, firstFrame.power));
      columnMean = restoreColumnScale(scaledMean, firstFrame.power);
    }
    model[frameOffset + 2u] = shiftedMean;
    mean[meanOffset + columns.x] = columnMean;
  }
  if (observationCount >= 2.0) {
    let entry = restoreColumnScale(moment.scatter.z / (observationCount - 1.0),
      firstFrame.power + secondFrame.power);
    if (isFiniteValue(entry)) {
      matrix[columns.x * COLUMN_COUNT + columns.y] = entry;
      matrix[columns.y * COLUMN_COUNT + columns.x] = entry;
      magnitude = max(magnitude, abs(entry));
    } else {
      covarianceValid = false;
    }
  }
}

// Preserve the covariance output before the shared eigensolver destroys its local matrix.
// Downscale only near overflow. The Frobenius norm and trace have at most 16 times the
// largest entry's magnitude. 2^120 leaves headroom for rotations and the trace.
let power = max(0i, getColumnPower(magnitude) - 120i);
var originalMatrix = matrix;
var trace = 0.0;
for (var entryIndex = 0u; entryIndex < ${n}u; entryIndex++) {
  let entry = matrix[entryIndex];
  covariance[covarianceOffset + entryIndex] = select(getNaN(), entry, covarianceValid);
  matrix[entryIndex] = ldexp(entry, -power);
  if (entryIndex % (COLUMN_COUNT + 1u) == 0u) { trace += matrix[entryIndex]; }
}

var vectors: array<f32, ${n}>;
var eigen: SymmetricEigen_${e};
var fitValid = covarianceValid;
var certified = false;
if (covarianceValid) {
  // A positive global tolerance can skip a whole low-variance block. Use the budget unless
  // the shared sweep sees a zero off-diagonal norm, then check the eigenpairs in original units.
  eigen = getSymmetricEigen_${e}(&matrix, &vectors, COLUMN_COUNT,
    MAXIMUM_ITERATIONS, 0.0);
  fitValid = eigen.status == DENSE_SOLVE_OK || eigen.status == DENSE_SOLVE_NOT_CONVERGED;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    let source = COLUMN_COUNT - 1u - component;
    let eigenvalue = eigen.values[source];
    fitValid = fitValid && isFiniteValue(eigenvalue) &&
      isFiniteValue(restoreColumnScale(max(eigenvalue, 0.0), power));
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      fitValid = fitValid && isFiniteValue(vectors[column * COLUMN_COUNT + source]);
    }
  }
  if (fitValid) {
    certified = true;
    // Check the full spectrum: a neglected eigenpair could outrank a requested component.
    for (var source = 0u; source < COLUMN_COUNT; source++) {
      let eigenvalue = eigen.values[source];
      if (!isFiniteValue(eigenvalue)) {
        certified = false;
        break;
      }
      let variance = restoreColumnScale(max(eigenvalue, 0.0), power);
      if (!columnEigenpairResidualIsSmall(&originalMatrix, &vectors, source, variance)) {
        certified = false;
        break;
      }
    }
  }
}
let converged = fitValid && certified;
let limited = fitValid && !converged && eigen.sweeps == MAXIMUM_ITERATIONS;
model[modelOffset] = select(0.0, 1.0, fitValid);
model[modelOffset + 1u] = select(0.0, 1.0, converged);
model[modelOffset + 2u] = select(0.0, 1.0, limited);
model[modelOffset + 3u] = f32(eigen.sweeps);
model[modelOffset + 4u] = observationCount;

for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let source = COLUMN_COUNT - 1u - component;
  var eigenvalue = getNaN();
  var ratio = getNaN();
  var signMultiplier = 1.0;
  if (fitValid) {
    // The covariance is PSD in exact arithmetic. Small negative roots of the float32
    // matrix or rotation arithmetic are reported as zero component variances.
    let nonnegative = max(0.0, eigen.values[source]);
    eigenvalue = restoreColumnScale(nonnegative, power);
    ratio = 0.0;
    if (trace > 0.0) { ratio = clamp(nonnegative / trace, 0.0, 1.0); }
    var strongest = vectors[source];
    for (var column = 1u; column < COLUMN_COUNT; column++) {
      let loading = vectors[column * COLUMN_COUNT + source];
      if (abs(loading) > abs(strongest)) { strongest = loading; }
    }
    signMultiplier = select(1.0, -1.0, strongest < 0.0);
  }
  eigenvalues[eigenvaluesOffset + component] = eigenvalue;
  explainedVarianceRatio[explainedVarianceRatioOffset + component] = ratio;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let loadingIndex = component * COLUMN_COUNT + column;
    let loading = select(getNaN(), signMultiplier * vectors[column * COLUMN_COUNT + source], fitValid);
    loadings[loadingsOffset + loadingIndex] = loading;
    model[LOADING_START + loadingIndex] = loading;
  }
}`}}function U(e){let t=e**2;return`
override MAXIMUM_ITERATIONS: u32;

fn columnEigenpairResidualIsSmall(
  matrix: ptr<function, array<f32, ${t}>>,
  vectors: ptr<function, array<f32, ${t}>>,
  source: u32,
  variance: f32
) -> bool {
  if (!isFiniteValue(variance)) { return false; }
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    var terms: array<f32, ${e}>;
    // Scale the residual with this eigenvalue and the products in this row.
    // A covariance entry multiplied by zero does not raise the error allowance.
    var magnitude = abs(variance);
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let term = (*matrix)[row * COLUMN_COUNT + column] * (*vectors)[column * COLUMN_COUNT + source];
      if (!isFiniteValue(term)) { return false; }
      terms[column] = term;
      magnitude = max(magnitude, abs(term));
    }
    if (magnitude == 0.0) { continue; }
    let power = getColumnPower(magnitude);
    let scaledVariance = normalizeColumnValue(variance, power);
    var residual = -scaledVariance * (*vectors)[row * COLUMN_COUNT + source];
    var scale = abs(scaledVariance);
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let scaledTerm = normalizeColumnValue(terms[column], power);
      residual += scaledTerm;
      scale += abs(scaledTerm);
    }
    if (abs(residual) > ${b} * scale) { return false; }
  }
  return true;
}
`}function W(e,t){return{declarations:S+y(e)+V(e,t),body:`
sourceRows[sourceRowsOffset + index] = index;
let rowValid = completeRows[completeRowsOffset + index] != 0u && model[modelOffset] != 0.0;
validity[validityOffset + index] = select(0u, 1u, rowValid);
var centered: array<f32, ${e}>;
if (rowValid) {
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let frameOffset = FRAME_START + column * FRAME_WORDS;
    let frame = ColumnFrame(model[frameOffset], i32(model[frameOffset + 1u]));
    let value = values[valuesOffset + index * COLUMN_COUNT + column];
    // Keep the subtraction from the anchor ahead of subtracting the small mean offset.
    // Reassociating them can round the mean back to the original column's spacing.
    let shiftedBits = bitcast<u32>(shiftColumnValue(value, frame));
    let magnitude = bitcast<f32>(shiftedBits & 0x7fffffffu);
    let meanOffset = model[frameOffset + 2u];
    var difference = magnitude - meanOffset;
    if ((shiftedBits & 0x80000000u) != 0u) { difference = -magnitude - meanOffset; }
    centered[column] = restoreColumnScale(difference, frame.power);
  }
}
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  var score = getNaN();
  if (rowValid) {
    score = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      score += centered[column] * model[LOADING_START + component * COLUMN_COUNT + column];
    }
  }
  scores[scoresOffset + index * COMPONENT_COUNT + component] = score;
}`}}var G=[`validity`,`complete`,`converged`,`iterationLimitReached`,`iterationCount`],K=class{id;rowCount;estimatedCommandNodeCount;maximumIterations;props;tileCounts;constructor(n){let r=e(n,[`id`,`values`,`columnCount`,`componentCount`,`mask`,`maximumIterations`,`output`]),i=r.id??`column-pca`,a=r.output&&e(r.output,[`covariance`,`mean`,`eigenvalues`,`loadings`,`explainedVarianceRatio`,`scores`,`validity`,`sourceRows`,`validCount`,`status`]),o=a?.status&&t(i,a.status,G),u=Object.freeze({...a,status:o});this.id=i,this.props=Object.freeze({...r,output:u}),this.rowCount=w(i,this.props);let{columnCount:f,componentCount:p}=r;s(i,`componentCount`,p,1,f),this.maximumIterations=r.maximumIterations??24,s(i,`maximumIterations`,this.maximumIterations,0,32);let m={covariance:f**2,mean:f,eigenvalues:p,loadings:p*f,explainedVarianceRatio:p};for(let e of Object.keys(m))x(i,`output.${e}`,u[e],[`float32`],m[e]);let h=[`float32x2`,`float32x3`,`float32x4`][p-2],g=h?[`float32`,h]:[`float32`],v=h&&u.scores?.format===h?this.rowCount:this.rowCount*p;x(i,`output.scores`,u.scores,g,v),x(i,`output.validity`,u.validity,[`uint32`],this.rowCount),x(i,`output.sourceRows`,u.sourceRows,[`uint32`],this.rowCount),x(i,`output.validCount`,u.validCount,[`uint32`],1);for(let e of G)x(i,`output.status.${e}`,o?.[e],[`uint32`],1);let y=this.getWritableOutputViews();d(i,y),l(i,y,{values:r.values,mask:r.mask}),this.tileCounts=this.rowCount===0?[]:_(this.rowCount),this.estimatedCommandNodeCount=this.rowCount===0?2:2*this.tileCounts.length+4,c(i,this.estimatedCommandNodeCount)}getWritableOutputViews(){let{status:e,scores:t,validity:n,sourceRows:r,...i}=this.props.output;return{...i,...this.rowCount>0?{scores:t,validity:n,sourceRows:r}:{},"output.status.validity":e.validity,"output.status.complete":e.complete,"output.status.converged":e.converged,"output.status.iterationLimitReached":e.iterationLimitReached,"output.status.iterationCount":e.iterationCount}}getCommandNodes(e){let{id:t,props:s,rowCount:c,tileCounts:l,maximumIterations:d}=this,{values:p,mask:m,columnCount:h,componentCount:g,output:_}=s;c===0?(o(t,e,[p,m,_.scores,_.validity,_.sourceRows]),u(e,t,this.getWritableOutputViews())):u(e,t,{values:p,mask:m,...this.getWritableOutputViews()});let v=`GPUColumnPCA`,y=Object.entries({covariance:_.covariance,mean:_.mean,eigenvalues:_.eigenvalues,loadings:_.loadings,explainedVarianceRatio:_.explainedVarianceRatio}),{status:b,validCount:x}=_,S=Object.entries({validity:b.validity,converged:b.converged,iterationLimitReached:b.iterationLimitReached,iterationCount:b.iterationCount,validCount:x,complete:b.complete}),C=y.map(([e,t])=>r(e,t,`read_write`)),w=S.map(([e,t])=>r(e,t,`read_write`));if(c===0)return[i(e,{id:`${t}-fit`,operation:v,invocationCount:_.covariance.length,bindings:C,declarations:f,body:`let missing = getNaN();
${y.map(([e,t])=>`if (index < ${t.length}u) { ${e}[${e}Offset + index] = missing; }`).join(`
`)}`}),i(e,{id:`${t}-status`,operation:v,invocationCount:1,bindings:w,body:S.map(([e])=>`${e}[${e}Offset] = 0u;`).join(`
`)})];let T=B(h,g);a(e.device,t,`column PCA model scratch`,T*Float32Array.BYTES_PER_ELEMENT,`reduce columnCount or componentCount`);let{nodes:D,extents:O,moments:k,completeRows:A}=E(e,t,v,s,c,l,!0),j=n(e,`${t}-internal-model`,`float32`,T);return D.push(i(e,{id:`${t}-fit`,operation:v,invocationCount:1,bindings:[r(`extents`,O),r(`moments`,k),r(`model`,j,`read_write`),...C],...H(h,g),constants:{MAXIMUM_ITERATIONS:d}})),D.push(i(e,{id:`${t}-status`,operation:v,invocationCount:1,bindings:[r(`model`,j),...w],body:`${R.map((e,t)=>`${e}[${e}Offset] = u32(model[modelOffset + ${t}u]);`).join(`
`)}
complete[completeOffset] = converged[convergedOffset];`})),A&&D.push(i(e,{id:`${t}-scores`,operation:v,invocationCount:c,bindings:[r(`values`,p),r(`completeRows`,A),r(`model`,j),r(`scores`,_.scores,`read_write`),r(`validity`,_.validity,`read_write`),r(`sourceRows`,_.sourceRows,`read_write`)],...W(h,g)})),D}},q=4,J=[.25,.22,.92,.81],Y=M({parameters:L,caption:`Synthetic observations. Blank rows were excluded from the complete-case fit.`,createInputs:()=>({values:Float32Array.of(1,5,2,7,200,100,2,7,3,0,1,7,4,1,5,7,-2,2,1,7,1,1/0,3,7,1,1,-2,7)}),rebuildOn:[`componentCount`,`maximumIterations`],build(e,t,{componentCount:n,maximumIterations:r}){let i=t.values.length/q,a=e.upload(`values`,`float32`,t.values),o=new Uint32Array(t.values.length).fill(1);o[6]=0;let s=e.upload(`mask`,`uint32`,o),c=e.allocate(`scores`,`float32`,i*n),l=e.allocate(`source-rows`,`uint32`,i),u=e.allocate(`complete`,`uint32`,1);return e.graph.add(new K({values:a.view,columnCount:q,componentCount:n,mask:s.view,maximumIterations:r,output:{covariance:e.allocate(`covariance`,`float32`,q**2).view,mean:e.allocate(`mean`,`float32`,q).view,eigenvalues:e.allocate(`eigenvalues`,`float32`,n).view,loadings:e.allocate(`loadings`,`float32`,n*q).view,explainedVarianceRatio:e.allocate(`ratios`,`float32`,n).view,scores:c.view,validity:e.allocate(`row-validity`,`uint32`,i).view,sourceRows:l.view,validCount:e.allocate(`valid-count`,`uint32`,1).view,status:{validity:e.allocate(`fit-validity`,`uint32`,1).view,complete:u.view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view}}})),{outputs:{scores:c,sourceRows:l,complete:u,rowCount:i,componentCount:n}}},interaction:{kind:`probe`,hint:`inspect a row score`,rest:[.42,.4],resolve(e,{outputs:t,world:n,peek:r}){let{rowCount:i,componentCount:a,sourceRows:o,scores:s,complete:c}=t,l=I(n,J),{row:u,column:d,index:f}=N(a,i,l,e.x,e.y),[p,m]=P(a,i,l,d,u),h=r(o)?.[u]??u,g=r(s)?.[f],_=r(c)?.[0]===0?` · uncertified`:``,v=`…`;return g!==void 0&&(v=Number.isFinite(g)?g.toFixed(2):`excluded`),{glyphs:[{shape:`crosshair`,at:[p,m]}],spotlight:null,readout:`Row ${h} · PC${d+1} ${v}${_}`}}},draw:({outputs:e,world:t})=>[{layer:`raster`,values:e.scores,columns:e.componentCount,rows:e.rowCount,ramp:`diverging`,range:[-5,5],panel:J},{layer:`text`,...F({rectangle:I(t,J),rows:Array.from({length:e.rowCount},(e,t)=>String(t)),columns:Array.from({length:e.componentCount},(e,t)=>`PC${t+1}`),rowTitle:`Source row`})}]});export{Y as default};