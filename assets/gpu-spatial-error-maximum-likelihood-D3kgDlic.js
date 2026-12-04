import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./regression-certificate-snapshot-CTxcFVl_.js";import{n as r,o as i}from"./regression-weights-completeness-IaNDD53t.js";import{n as a,r as o,t as s}from"./spatial-error-scalar-profile-BqWc9FEc.js";import{u as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,c as g,i as _,n as v}from"./regression-row-tiles-DVPh92kO.js";import{i as ee,n as te,t as y}from"./gpu-spatial-weights-traces-BNGh1HIm.js";import{n as ne,p as re,r as ie}from"./wgsl-common-BKrfDSni.js";import{a as b,c as ae}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as oe,r as se,t as x}from"./chunked-weights-kernels-ClytEkIa.js";import{r as ce}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{a as S,d as le,o as C,r as ue,t as de}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{r as fe,t as pe}from"./spatial-maximum-likelihood-parameters-DDHmBJzI.js";import{i as me,n as w,r as he,t as ge}from"./spatial-maximum-likelihood-wgsl-sSiFsSEX.js";import{a as T,i as _e,n as E,t as ve}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as ye}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as be,r as D}from"./spatial-exact-log-determinant-DrkXVybU.js";import{i as xe,t as Se}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as Ce}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as O}from"./regression-output-dispatches-BS2cuspK.js";var k=new WeakMap;function we(e,t,n){return k.set(e,{repetitions:t,profileResiduals:n}),e}function Te(e){return k.get(e)}var A=`GPUSpatialErrorMaximumLikelihood`,Ee=64,j=Math.log(2*Math.PI),M=6,N=class{id;props;rowCount;maximumPower;tailExtrapolation;exactLogDeterminant;traceMode;tileRowCount;tileCount;estimatedCommandNodeCount;exactSpectrumRepetitionCount;panelProfileResiduals;traceTileRowCount;traceTileCount;constructor(t){e(t.id??`spatial-error-maximum-likelihood`,!(`exactSpectrumRepetitionCount`in t),`exactSpectrumRepetitionCount is not a public prop; use the panel-error contributor with an entity spectrum`);let i=Te(t);this.exactSpectrumRepetitionCount=i?.repetitions??1,this.panelProfileResiduals=i?.profileResiduals,t=n(t,[`id`,`weights`,`predictors`,`response`,`predictorCount`,`maximumPower`,`traceMode`,`tailExtrapolation`,`logDeterminant`,`eigenvalues`,`traceProbeCount`,`traceParameters`,`tileRowCount`,`output`],[`table`,`summary`,`residuals`,`status`,`powerTraceStandardErrors`],`spatial-error-maximum-likelihood`);let o=t.id??`spatial-error-maximum-likelihood`;this.id=o,this.props=t;let{predictorCount:s,output:c}=t;d(o,`predictorCount`,s,1,15);let l=t.maximumPower??128;d(o,`maximumPower`,l,2,256),this.maximumPower=l,this.tailExtrapolation=t.tailExtrapolation??!1,this.tailExtrapolation&&d(o,`maximumPower`,l,3,256);let h=ae(o,t.weights),g=this.exactSpectrumRepetitionCount;if(d(o,`exactSpectrumRepetitionCount`,g),e(o,h%g===0,`row count ${h} must be divisible by exactSpectrumRepetitionCount ${g}`),this.exactLogDeterminant=D(o,t,h/g),f(t.predictors,[`float32`],`${o} predictors`),f(t.response,[`float32`],`${o} response`),t.response.length!==h)throw Error(`${o} response length must equal the weights row count`);if(t.predictors.length!==h*s)throw Error(`${o} predictors length must equal the weights row count * predictorCount`);if(t.traceMode!==void 0&&t.traceMode!==`exact`&&t.traceMode!==`stochastic`)throw Error(`${o} traceMode must be 'exact' or 'stochastic'`);if(this.traceMode=t.traceMode??(h<=4096?`exact`:`stochastic`),this.traceMode===`exact`&&h>16384)throw Error(`${o} exact traces support at most 16384 rows; use traceMode 'stochastic'`);if(t.traceProbeCount!==void 0&&d(o,`traceProbeCount`,t.traceProbeCount),te(o,`traceParameters`,t.traceParameters),f(c.table,[`float32`],`${o} output.table`),c.table.length<(s+2)*4)throw Error(`${o} output.table must hold (predictorCount + 2) * 4 float32 values`);if(f(c.summary,[`float32`],`${o} output.summary`),c.summary.length<22)throw Error(`${o} output.summary must hold 22 float32 values`);if(f(c.status.code,[`uint32`],`${o} output.status.code`),c.status.code.length<1)throw Error(`${o} output.status.code must hold one uint32 row`);if(c.status.converged&&(f(c.status.converged,[`uint32`],`${o} output.status.converged`),c.status.converged.length<1))throw Error(`${o} output.status.converged must hold one uint32 row`);if(c.residuals&&(f(c.residuals,[`float32`],`${o} output.residuals`),c.residuals.length<h))throw Error(`${o} output.residuals must hold one row per input row`);c.powerTraceStandardErrors&&(f(c.powerTraceStandardErrors,[`float32`],`${o} output.powerTraceStandardErrors`),d(o,`output.powerTraceStandardErrors length`,c.powerTraceStandardErrors.length,l)),t.tileRowCount!==void 0&&d(o,`tileRowCount`,t.tileRowCount),this.rowCount=h,this.tileRowCount=_(h,t.tileRowCount).tileRowCount,this.tileCount=x(t.weights,this.tileRowCount).tileCount,u(o,`tileCount`,this.tileCount,v);let y=a(o,t.weights,h);this.traceTileRowCount=y.tileRowCount,this.traceTileCount=y.tileCount,this.estimatedCommandNodeCount=ee({weights:t.weights,rowCount:h,tileCount:this.tileCount,traceTileCount:y.tileCount,maximumPower:l,probeTotal:this.traceMode===`exact`?h:t.traceProbeCount??64,stochastic:this.traceMode===`stochastic`,kind:`error`})+(this.exactLogDeterminant?x(t.weights,this.tileRowCount).dispatches.length:0),this.estimatedCommandNodeCount+=this.exactLogDeterminant?2:0,this.estimatedCommandNodeCount+=Number(!!this.panelProfileResiduals),p(o,this.estimatedCommandNodeCount),O(o,{table:c.table,summary:c.summary,code:c.status.code,converged:c.status.converged,residuals:c.residuals,powerTraceStandardErrors:c.powerTraceStandardErrors},[[`table`,`summary`,`code`,`converged`]]),m(o,[c.table,c.summary,c.status.code,c.status.converged,c.residuals,c.powerTraceStandardErrors],[t.predictors,t.response,t.eigenvalues,t.traceParameters,...b(P(t.weights)),...r(t.weights)])}getCommandNodes(e){let{id:n,props:a,rowCount:u,tileRowCount:d,tileCount:f,maximumPower:p,tailExtrapolation:m}=this,v=this.panelProfileResiduals;Ce(e,n,{predictors:a.predictors,response:a.response,eigenvalues:a.eigenvalues,traceParameters:a.traceParameters,...Object.fromEntries(r(a.weights).map((e,t)=>[`weights completeness ${t}`,e])),...Object.fromEntries(b(P(a.weights)).map((e,t)=>[`weights ${t}`,e])),table:a.output.table,summary:a.output.summary,residuals:a.output.residuals,profileResiduals:v,code:a.output.status.code,converged:a.output.status.converged,powerTraceStandardErrors:a.output.powerTraceStandardErrors});let ee=this.traceTileCount,te=x(a.weights,d),ae=Math.max(...te.dispatches.map(e=>e.weights.weights.length),0);xe(e.device,n,Se({...a,rowCount:u,edgeCount:ae,tileCount:f,traceTileCount:ee}));let ce=m?o(p,`powerTraces`):``,D=this.exactLogDeterminant,O=be(`eigenvalues`,u/this.exactSpectrumRepetitionCount,this.exactSpectrumRepetitionCount),k=D?O:`${le(p,`powerTraces`,`infinityNorm[infinityNormOffset]`,m)}${ce}`,we=D?``:me(p,`powerTraces`,`infinityNorm[infinityNormOffset]`,m),Te=D?O:`${me(p,`powerTraces`,`infinityNorm[infinityNormOffset]`,m)}${ce}`,{output:j,predictorCount:N}=a,F=P(a.weights);l(n,e,[a.predictors,a.response,a.eigenvalues,...b(F),...r(F),j.table,j.summary,j.status.code,j.status.converged,j.residuals,v,j.powerTraceStandardErrors]);let I=N+1,L=N+2,R=L*(L+1)/2,Ae=this.traceMode===`stochastic`,z=0,je={},B=(e,t=1)=>{je[e]=z,z+=t};B(`NORM`),B(`BOUND`),B(`PARAMETER`),B(`VALID`),B(`CANDIDATES`),B(`AT_BOUNDARY`),B(`SERIES_LIMITED`),B(`STATUS`),B(`MEANS`,N),B(`YBAR`),B(`OLS`,N),B(`RUNTIME_ZERO`),B(`BETA`,I),B(`SIGMA2`),B(`CONDITIONING`,4),B(`TRACES`,3),B(`STANDARD_ERRORS`,I+1),B(`VARIANCE_DEFINED`),D&&B(`SCALAR_WEIGHT`);let Me=v?`\nconst W_PROFILE_CORRECTION: u32 = ${z}u;`:``;v&&(z+=I);let Ne=Object.entries(je).map(([e,t])=>`const W_${e}: u32 = ${t}u;`).join(`
`),V=(r,i)=>t(e,`${n}-${r}`,`float32`,i),H=de(e,n,A),U=(t,r,i,a,o)=>h(e,{id:`${n}-${t}`,operation:A,variant:t,bindings:r,invocationCount:i,declarations:a,body:o},{tileCount:f,partials:[{name:t===`lambda-search`?`partialNorm`:`partial`,termCount:r[0].view.length/f,...t===`gram-merge`?{blockWidth:R}:{},...t===`lambda-search`?{maxima:{0:0}}:{}}]}),W=V(`workspace`,z),G=`const ROWS: u32 = ${u}u;
const K: u32 = ${N}u;
const P: u32 = ${I}u;
const M: u32 = ${L}u;
const PACK: u32 = ${R}u;
const TILE_ROWS: u32 = ${d}u;
const TILE_COUNT: u32 = ${f}u;
${Ne}`,K=`${ie}
${re}`,q=S,Pe=e=>[C(`offsets`,e.offsets,`read`),C(`neighbors`,e.neighbors,`read`),q(`weights`,e.weights,`read`)],Fe=x(F,d),J=(e,t,r,i)=>Fe.dispatches.map(a=>H(`${e}${a.idSuffix}`,t(a.weights),a.chunkTileCount,`${r}${a.tileConstantsWGSL?`\n${a.tileConstantsWGSL}`:``}`,oe(n,a,i),{workgroupSize:Ee})),Y=V(`power-traces`,p),Ie=V(`power-sums`,p),X=V(`traces-infinity-norm`,1),Le=V(`partial-weights-norm`,f),Re=V(`partial-means`,f*(N+1)),ze=N*(N+1)/2,Z=ze+N,Be=V(`partial-ols`,f*Z),Ve=V(`ols-sums`,Z),He=V(`partial-gram`,3*f*R),Ue=V(`gram`,3*R),We=j.residuals??V(`residuals`,u),Ge=V(`partial-residuals`,f*M),Ke=V(`residual-sums`,M),qe=D?V(`scalar-difference-total`,1):void 0,Je=D?V(`scalar-difference-partials`,_(u).tileCount):void 0,Q=D?V(`scalar-differences`,u):void 0,Ye=`
${ye}
fn getRow(row: u32, z: ptr<function, array<f32, ${L}>>) {
  // Each value minus its mean is fixed before it meets the small terms: the compiler of the test
  // GPU otherwise regroups the residual as y - (mean + fit), in float32 steps of the response.
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  (*z)[0] = 1.0;
  for (var column = 0u; column < K; column++) {
    (*z)[1u + column] = getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + W_MEANS + column], runtimeZero);
  }
  // The response column is its first-stage OLS residual (see the class documentation).
  var residual = getRoundedDifference(response[responseOffset + row], workspace[workspaceOffset + W_YBAR], runtimeZero);
  for (var column = 0u; column < K; column++) {
    residual -= (*z)[1u + column] * workspace[workspaceOffset + W_OLS + column];
  }
  (*z)[K + 1u] = residual;
}`,Xe=e=>J(`gram-tiles-${e}`,e=>[...Pe(e),q(`design`,a.predictors,`read`),q(`response`,a.response,`read`),q(`workspace`,W,`read`),q(`partial`,He,`read_write`)],`${G}
${Ye}`,({getRowOffset:t,firstRow:n,lastRow:r,partialTile:i})=>`let firstRow = ${n};
  let lastRow = ${r};
  var sums: array<f32, ${R}>;
  for (var row = firstRow; row < lastRow; row++) {
    var z: array<f32, ${L}>;
    getRow(row, &z);
${e===0?`    for (var first = 0u; first < M; first++) {
      for (var second = 0u; second <= first; second++) {
        sums[first * (first + 1u) / 2u + second] += z[first] * z[second];
      }
    }`:`    var wz: array<f32, ${L}>;
    for (var slot = ${t(`row`)}; slot < ${t(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      var zn: array<f32, ${L}>;
      getRow(neighbor, &zn);
      for (var column = 0u; column < M; column++) {
        wz[column] += weight * zn[column];
      }
    }
    for (var first = 0u; first < M; first++) {
      for (var second = 0u; second <= first; second++) {
        sums[first * (first + 1u) / 2u + second] += ${e===1?`z[first] * wz[second] + z[second] * wz[first]`:`wz[first] * wz[second]`};
      }
    }`}
  }
  for (var slot = 0u; slot < PACK; slot++) {
    partial[partialOffset + (${e}u * TILE_COUNT + ${i}) * PACK + slot] = sums[slot];
  }`),Ze=[...Q?Fe.dispatches.map(e=>H(`scalar-profile-certificate${e.idSuffix}`,[...Pe(e.weights),q(`eigenvalues`,a.eigenvalues,`read`),q(`scalarDifferences`,Q,`read_write`)],e.rowCount,`${G}${e.constantsWGSL?`\n${e.constantsWGSL}`:``}\n${re}`,se(n,e,e=>s(e,`index % ${a.eigenvalues.length}u`)))):[],...Q?g(e,{id:`${n}-scalar-certificate-sum`,operation:A,variant:`scalar-certificate-sum`,rowCount:u,layout:_(u),sumCount:1,partial:Je,output:qe,bindings:[q(`differences`,Q,`read`)],declarations:`fn accumulateRow(row:u32,terms:ptr<function,array<f32,TERM_COUNT>>){(*terms)[0]+=differences[differencesOffset+row];}`}):[],...J(`weights-norm-tiles`,e=>[...Pe(e),q(`partial`,Le,`read_write`)],G,({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  var largest = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var rowSum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      if (neighbors[neighborsOffset + slot] < ROWS) {
        rowSum += abs(weights[weightsOffset + slot]);
      }
    }
    largest = max(largest, rowSum);
  }
  partial[partialOffset + ${r}] = largest;`),...J(`means-tiles`,()=>[q(`design`,a.predictors,`read`),q(`response`,a.response,`read`),q(`partial`,Re,`read_write`)],G,({firstRow:e,lastRow:t,partialTile:n})=>`let firstRow = ${e};
  let lastRow = ${t};
  var sums: array<f32, ${N+1}>;
  for (var row = firstRow; row < lastRow; row++) {
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
    }
    sums[K] = sums[K] + response[responseOffset + row];
  }
  for (var slot = 0u; slot < ${N+1}u; slot++) {
    partial[partialOffset + ${n} * ${N+1}u + slot] = sums[slot];
  }`),...U(`means-merge`,[q(`partial`,Re,`read`),q(`workspace`,W,`read_write`)],N+1,G,`${w(`partial`,`index`,`${N+1}u`,`TILE_COUNT`)}
  workspace[workspaceOffset + W_MEANS + index] = sum / f32(ROWS);`),...J(`ols-tiles`,()=>[q(`design`,a.predictors,`read`),q(`response`,a.response,`read`),q(`workspace`,W,`read`),q(`partial`,Be,`read_write`)],G,({firstRow:e,lastRow:t,partialTile:n})=>`let firstRow = ${e};
  let lastRow = ${t};
  var sums: array<f32, ${Z}>;
  for (var row = firstRow; row < lastRow; row++) {
    var centered: array<f32, ${N}>;
    for (var column = 0u; column < K; column++) {
      centered[column] = design[designOffset + row * K + column] - workspace[workspaceOffset + W_MEANS + column];
    }
    let centeredResponse = response[responseOffset + row] - workspace[workspaceOffset + W_YBAR];
    for (var first = 0u; first < K; first++) {
      for (var second = 0u; second <= first; second++) {
        sums[first * (first + 1u) / 2u + second] += centered[first] * centered[second];
      }
      sums[${ze}u + first] += centered[first] * centeredResponse;
    }
  }
  for (var slot = 0u; slot < ${Z}u; slot++) {
    partial[partialOffset + ${n} * ${Z}u + slot] = sums[slot];
  }`),...U(`ols-merge`,[q(`partial`,Be,`read`),q(`olsSums`,Ve,`read_write`)],Z,G,`${w(`partial`,`index`,`${Z}u`,`TILE_COUNT`)}
  olsSums[olsSumsOffset + index] = sum;`),H(`ols-solve`,[q(`olsSums`,Ve,`read`),q(`workspace`,W,`read_write`)],1,`${G}
${K}
${E(N)}`,`workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;
  var a: array<f32, ${N*N}>;
  var rhs: array<f32, ${N}>;
  var scale: array<f32, ${N}>;
  var valid = true;
  for (var column = 0u; column < K; column++) {
    let diagonal = olsSums[olsSumsOffset + column * (column + 1u) / 2u + column];
    valid = valid && diagonal > 0.0 && isFiniteValue(diagonal);
    scale[column] = sqrt(max(diagonal, 1.0e-30));
  }
  for (var row = 0u; row < K; row++) {
    for (var column = 0u; column <= row; column++) {
      let value = olsSums[olsSumsOffset + row * (row + 1u) / 2u + column] / (scale[row] * scale[column]);
      a[row * K + column] = value;
      a[column * K + row] = value;
    }
    rhs[row] = olsSums[olsSumsOffset + ${ze}u + row] / scale[row];
  }
  valid = valid && choleskyFactor_${N}(&a);
  for (var column = 0u; column < K; column++) {
    valid = valid && a[column * K + column] >= ${c(T)};
  }
  if (valid) {
    choleskySolve_${N}(&a, &rhs);
  }
  for (var column = 0u; column < K; column++) {
    let slope = rhs[column] / scale[column];
    workspace[workspaceOffset + W_OLS + column] = select(0.0, slope, valid && isFiniteValue(slope));
  }`),...new y({id:`${n}-traces`,tileRowCount:this.traceTileRowCount,weights:F,maximumPower:p,mode:this.traceMode,probeCount:a.traceProbeCount,parameters:a.traceParameters,output:{powerTraces:Y,powerSums:Ie,infinityNorm:X,powerTraceStandardErrors:j.powerTraceStandardErrors}}).getCommandNodes(e),...Xe(0),...Xe(1),...Xe(2),...U(`gram-merge`,[q(`partial`,He,`read`),q(`gram`,Ue,`read_write`)],3*R,G,`let mode = index / PACK;
  let entry = index % PACK;
  ${w(`partial`,`mode * TILE_COUNT * PACK + entry`,`PACK`,`TILE_COUNT`)}
  gram[gramOffset + index] = sum;`),...U(`lambda-search`,[q(`partialNorm`,Le,`read`),q(`gram`,Ue,`read`),D?S(`eigenvalues`,a.eigenvalues,`read`):q(`powerTraces`,Y,`read`),q(`infinityNorm`,X,`read`),...qe?[q(`scalarDifferenceTotal`,qe,`read`)]:[],q(`workspace`,W,`read_write`)],1,`${G}
${K}
const ROWS_F: f32 = ${u}.0;
${k}
${we}
${E(I)}
${De()}

// (ee, dee/dlambda) of the filtered regression at lambda; NaN when its system is not positive definite.
fn evaluate(lambda: f32) -> vec2<f32> {
  let nan = getNaN();
  var a: array<f32, ${I*I}>;
  var rhs: array<f32, ${I}>;
  var scale: array<f32, ${I}>;
  for (var column = 0u; column < P; column++) {
    let diagonal = getGramValue(column, column, lambda);
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      return vec2<f32>(nan, nan);
    }
    scale[column] = sqrt(diagonal);
  }
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      a[row * P + column] = getGramValue(row, column, lambda) / (scale[row] * scale[column]);
    }
    rhs[row] = getGramValue(row, K + 1u, lambda) / scale[row];
  }
  if (!choleskyFactor_${I}(&a)) {
    return vec2<f32>(nan, nan);
  }
  choleskySolve_${I}(&a, &rhs);
  var errorSumOfSquares = getGramValue(K + 1u, K + 1u, lambda);
  var derivative = getGramDerivative(K + 1u, K + 1u, lambda);
  for (var row = 0u; row < P; row++) {
    let beta = rhs[row] / scale[row];
    errorSumOfSquares -= 2.0 * beta * getGramValue(row, K + 1u, lambda);
    derivative -= 2.0 * beta * getGramDerivative(row, K + 1u, lambda);
    for (var column = 0u; column < P; column++) {
      let other = rhs[column] / scale[column];
      errorSumOfSquares += beta * other * getGramValue(row, column, lambda);
      derivative += beta * other * getGramDerivative(row, column, lambda);
    }
  }
  return vec2<f32>(errorSumOfSquares, derivative);
}

fn getObjective(lambda: f32) -> f32 {
  return -0.5 * ROWS_F * log(evaluate(lambda).x / ROWS_F) + getSpatialLogDeterminant(lambda);
}

fn getDerivative(lambda: f32) -> f32 {
  let value = evaluate(lambda);
  return -0.5 * ROWS_F * value.y / value.x + getLogDeterminantDerivative(lambda);
}
${ge()}`,`var largest = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    largest = max(largest, partialNorm[partialNormOffset + tile]);
  }
  let validNorm = largest > 0.0 && isFiniteValue(largest);
  let seriesLimit = ${c(m||D?pe:fe(p))};
  let stationarity = ${c(pe)};
  let bound = select(getNaN(), min(stationarity, seriesLimit) / largest, validNorm);
  workspace[workspaceOffset + W_NORM] = select(getNaN(), largest, validNorm);
  workspace[workspaceOffset + W_BOUND] = bound;
  workspace[workspaceOffset + W_SERIES_LIMITED] = select(0.0, 1.0, seriesLimit < stationarity);
  workspace[workspaceOffset + W_PARAMETER] = getNaN();
  workspace[workspaceOffset + W_VALID] = 0.0;
  workspace[workspaceOffset + W_CANDIDATES] = 0.0;
  workspace[workspaceOffset + W_AT_BOUNDARY] = 0.0;
  ${D?`let scalarDifferenceSum=scalarDifferenceTotal[scalarDifferenceTotalOffset];
  workspace[workspaceOffset + W_SCALAR_WEIGHT] = select(0.0, eigenvalues[eigenvaluesOffset], scalarDifferenceSum == 0.0);`:``}
  let count = gram[gramOffset];
  let responseSquares = gram[gramOffset + packedIndex(K + 1u, K + 1u)];
  if (validNorm && isFiniteValue(count) && isFiniteValue(responseSquares) && count > 0.0 && responseSquares > 0.0) {
    ${D?`var result: SearchResult;
    if (workspace[workspaceOffset + W_SCALAR_WEIGHT] != 0.0) {
      result = SearchResult(-bound, 1u, true);
    } else {
      result = searchParameter(bound);
    }`:`let result = searchParameter(bound);`}
    workspace[workspaceOffset + W_PARAMETER] = result.parameter;
    workspace[workspaceOffset + W_VALID] = select(0.0, 1.0, isFiniteValue(result.parameter));
    workspace[workspaceOffset + W_CANDIDATES] = f32(result.localMaximumCount);
    workspace[workspaceOffset + W_AT_BOUNDARY] = select(0.0, 1.0, result.atBoundary);
  }`),H(`filtered-solve`,[q(`gram`,Ue,`read`),q(`workspace`,W,`read_write`)],1,`${G}${Me}
${K}
${E(I)}
${_e(I)}
${ve(N)}
${De()}`,Oe(N,I,D,!!v)),...v?[H(`panel-profile-residuals`,[q(`design`,a.predictors,`read`),q(`response`,a.response,`read`),q(`workspace`,W,`read`),q(`profileResiduals`,v,`read_write`)],u,`${G}${Me}\n${ie}\n${Ye}`,`if (workspace[workspaceOffset + W_STATUS] != 0.0) {
    profileResiduals[profileResidualsOffset + index] = getNaN();
    return;
  }
  var rowValues: array<f32, ${L}>;
  getRow(index, &rowValues);
  var correction = workspace[workspaceOffset + W_PROFILE_CORRECTION];
  for (var column = 1u; column < P; column++) {
    correction += rowValues[column] * workspace[workspaceOffset + W_PROFILE_CORRECTION + column];
  }
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  // Keep the two fits separate even when the compiler reassociates floating-point sums.
  let firstStageResidual = getRoundedDifference(rowValues[K + 1u], 0.0, runtimeZero);
  profileResiduals[profileResidualsOffset + index] =
    getRoundedDifference(firstStageResidual, correction, runtimeZero);`)]:[],...J(`residuals-tiles`,()=>[q(`design`,a.predictors,`read`),q(`response`,a.response,`read`),q(`workspace`,W,`read`),q(`residualOut`,We,`read_write`),q(`partial`,Ge,`read_write`)],`${G}\n${ye}`,({firstRow:e,lastRow:t,partialTile:n})=>`let firstRow = ${e};
  let lastRow = ${t};
  let ybar = workspace[workspaceOffset + W_YBAR];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var sums: array<f32, ${M}>;
  for (var row = firstRow; row < lastRow; row++) {
    var fitted = workspace[workspaceOffset + W_BETA];
    var fittedCentered = 0.0;
    for (var column = 0u; column < K; column++) {
      fitted += design[designOffset + row * K + column] * workspace[workspaceOffset + W_BETA + 1u + column];
      fittedCentered += getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + W_MEANS + column], runtimeZero) * workspace[workspaceOffset + W_BETA + 1u + column];
    }
    let u = response[responseOffset + row] - fitted;
    let y = getRoundedDifference(response[responseOffset + row], ybar, runtimeZero);
    residualOut[residualOutOffset + row] = u;
    sums[0] += u * u;
    sums[1] += fittedCentered * fittedCentered;
    sums[2] += y * fittedCentered;
    sums[3] += y * y;
    sums[4] += fittedCentered;
    sums[5] += y;
  }
  for (var slot = 0u; slot < ${M}u; slot++) {
    partial[partialOffset + ${n} * ${M}u + slot] = sums[slot];
  }`),...U(`residuals-merge`,[q(`partial`,Ge,`read`),q(`residualSums`,Ke,`read_write`)],M,G,`${w(`partial`,`index`,`${M}u`,`TILE_COUNT`)}
  residualSums[residualSumsOffset + index] = sum;`)],$=ue(e,{id:`${n}-tr3`,operation:A,weights:F,rowCount:u,maximumPower:p,mode:this.traceMode,probeCount:a.traceProbeCount??64,seedParameters:a.traceParameters,tileRowCount:d,tileCount:f,workspace:W,parameterSlot:je.PARAMETER});Ze.push(...$.nodes);let Qe=Ae?`1.0 / f32(${$.probeTotal}u)`:`1.0`;return Ze.push(H(`variance`,[q(`dots`,$.dots,`read`),D?S(`eigenvalues`,a.eigenvalues,`read`):q(`powerTraces`,Y,`read`),q(`infinityNorm`,X,`read`),q(`workspace`,W,`read_write`)],1,`${G}
${K}
${Te}`,`let n = f32(ROWS);
  let lambda = workspace[workspaceOffset + W_PARAMETER];
  let traceOne = getTraceOne(lambda);
  let traceTwo = getTraceTwo(lambda);
  ${$.dotsSumWGSL}
  let traceThree = sum * ${Qe};
  workspace[workspaceOffset + W_TRACES] = traceOne;
  workspace[workspaceOffset + W_TRACES + 1u] = traceTwo;
  workspace[workspaceOffset + W_TRACES + 2u] = traceThree;
  let information = traceTwo + traceThree - 2.0 * traceOne * traceOne / n;
  if (information > 0.0 && isFiniteValue(information)${D?` && workspace[workspaceOffset + W_SCALAR_WEIGHT] == 0.0`:``}) {
    workspace[workspaceOffset + W_STANDARD_ERRORS + P] = sqrt(1.0 / information);
  } else {
    workspace[workspaceOffset + W_STANDARD_ERRORS + P] = getNaN();
    workspace[workspaceOffset + W_VARIANCE_DEFINED] = 0.0;
  }`),H(`finish`,[q(`residualSums`,Ke,`read`),D?S(`eigenvalues`,a.eigenvalues,`read`):q(`powerTraces`,Y,`read`),q(`infinityNorm`,X,`read`),q(`workspace`,W,`read`),q(`tableOut`,j.table,`read_write`),q(`summaryOut`,j.summary,`read_write`),C(`statusOut`,j.status.code,`read_write`),...j.status.converged?[C(`convergedOut`,j.status.converged,`read_write`)]:[]],1,`${G}
${K}
${ne}
${k}
${he()}
${ke(N,p,Ae,j.status.converged!==void 0,D,m)}`,`finish();`)),[...Ze,...i(e,n,a.weights,a.output,void 0,{table:(N+2)*4,summary:22,residuals:u,powerTraceStandardErrors:p})]}};function De(){return`
fn packedIndex(first: u32, second: u32) -> u32 {
  let high = max(first, second);
  let low = min(first, second);
  return high * (high + 1u) / 2u + low;
}

// Gram of Z - lambda W Z: G0 - lambda (G1 + G1') + lambda^2 G2, G0 G1 G2 stored back to back.
fn getGramValue(first: u32, second: u32, lambda: f32) -> f32 {
  let entry = packedIndex(first, second);
  return gram[gramOffset + entry] - lambda * gram[gramOffset + PACK + entry]
    + lambda * lambda * gram[gramOffset + 2u * PACK + entry];
}

fn getGramDerivative(first: u32, second: u32, lambda: f32) -> f32 {
  let entry = packedIndex(first, second);
  return -gram[gramOffset + PACK + entry] + 2.0 * lambda * gram[gramOffset + 2u * PACK + entry];
}
`}function Oe(e,t,n,r){let i=n?`solveParameter`:`lambda`,a=n?`regressionSigma2`:`sigma2`;return`let n = f32(ROWS);
  let lambda = workspace[workspaceOffset + W_PARAMETER];
  ${n?`let scalarWeight = workspace[workspaceOffset + W_SCALAR_WEIGHT];
  // W=cI scales every column alike. Solve the raw Gram, retaining coefficient inference
  // without cancellation when 1-c*lambda is small; rescale only the published variance.
  let solveParameter = select(lambda, 0.0, scalarWeight != 0.0);`:``}
  let nan = getNaN();
  for (var slot = 0u; slot < P + 1u; slot++) {
    workspace[workspaceOffset + W_STANDARD_ERRORS + slot] = nan;
    if (slot < P) {
      workspace[workspaceOffset + W_BETA + slot] = nan;
    }
  }
  workspace[workspaceOffset + W_VARIANCE_DEFINED] = 0.0;
  workspace[workspaceOffset + W_SIGMA2] = nan;
  for (var slot = 0u; slot < 4u; slot++) {
    workspace[workspaceOffset + W_CONDITIONING + slot] = nan;
  }
  if (!(n > f32(K + 2u))) {
    workspace[workspaceOffset + W_STATUS] = 2.0;
    return;
  }
  var a: array<f32, ${t*t}>;
  var unit: array<f32, ${t*t}>;
  var rhs: array<f32, ${t}>;
  var scale: array<f32, ${t}>;
  if (workspace[workspaceOffset + W_VALID] != 1.0 || !isFiniteValue(lambda)) {
    // A rank-deficient design makes every filtered system indefinite, so the search finds no
    // maximum: classify that as singular (the unfiltered system at lambda = 0), else non-finite.
    var nonFinite = false;
    var singular = false;
    for (var column = 0u; column < P; column++) {
      let diagonal = getGramValue(column, column, 0.0);
      nonFinite = nonFinite || !isFiniteValue(diagonal);
      singular = singular || !(diagonal > 0.0);
      scale[column] = sqrt(max(diagonal, 1.0e-30));
    }
    for (var row = 0u; row < P; row++) {
      for (var column = 0u; column < P; column++) {
        let value = getGramValue(row, column, 0.0) / (scale[row] * scale[column]);
        nonFinite = nonFinite || !isFiniteValue(value);
        a[row * P + column] = value;
      }
    }
    singular = singular || !choleskyFactor_${t}(&a);
    for (var column = 0u; column < P; column++) {
      singular = singular || !(a[column * P + column] >= ${c(T)});
    }
    workspace[workspaceOffset + W_STATUS] = select(3.0, 1.0, singular && !nonFinite);
    return;
  }
  for (var column = 0u; column < P; column++) {
    let diagonal = getGramValue(column, column, ${i});
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      workspace[workspaceOffset + W_STATUS] = 1.0;
      return;
    }
    scale[column] = sqrt(diagonal);
  }
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      let value = getGramValue(row, column, ${i}) / (scale[row] * scale[column]);
      a[row * P + column] = value;
      unit[row * P + column] = value;
    }
    rhs[row] = getGramValue(row, K + 1u, ${i}) / scale[row];
  }
  if (!choleskyFactor_${t}(&a)) {
    workspace[workspaceOffset + W_STATUS] = 1.0;
    return;
  }
  // The pivot limit of GPUOrdinaryLeastSquares on the unit-diagonal filtered system: a filtered
  // column within 1 - 1e-6 (squared cosine) of the span of the earlier ones is singular, not a fit.
  for (var column = 0u; column < P; column++) {
    if (!(a[column * P + column] >= ${c(T)})) {
      workspace[workspaceOffset + W_STATUS] = 1.0;
      return;
    }
  }
  choleskySolve_${t}(&a, &rhs);
  var filtered: array<f32, ${t}>;
  var errorSumOfSquares = getGramValue(K + 1u, K + 1u, ${i});
  for (var row = 0u; row < P; row++) {
    filtered[row] = rhs[row] / scale[row];${r?`
    workspace[workspaceOffset + W_PROFILE_CORRECTION + row] = filtered[row];`:``}
    errorSumOfSquares -= 2.0 * filtered[row] * getGramValue(row, K + 1u, ${i});
    for (var column = 0u; column < P; column++) {
      errorSumOfSquares += filtered[row] * (rhs[column] / scale[column]) * getGramValue(row, column, ${i});
    }
  }
  let ${a} = errorSumOfSquares / n;
  ${n?`var sigma2 = regressionSigma2;
  if (scalarWeight != 0.0) {
    let filteringScale = 1.0 - lambda * scalarWeight;
    sigma2 = regressionSigma2 * filteringScale * filteringScale;
  }`:``}
  if (!(sigma2 > 0.0) || !isFiniteValue(sigma2)) {
    workspace[workspaceOffset + W_STATUS] = 3.0;
    return;
  }
  workspace[workspaceOffset + W_STATUS] = 0.0;
  workspace[workspaceOffset + W_SIGMA2] = sigma2;
  // Raw coefficients: b = first-stage slopes + filtered slopes, intercept = a0 + ybar - m'b.
  var intercept = filtered[0] + workspace[workspaceOffset + W_YBAR];
  for (var column = 0u; column < K; column++) {
    let slope = workspace[workspaceOffset + W_OLS + column] + filtered[1u + column];
    intercept -= workspace[workspaceOffset + W_MEANS + column] * slope;
    workspace[workspaceOffset + W_BETA + 1u + column] = slope;
  }
  workspace[workspaceOffset + W_BETA] = intercept;
  // Covariance on the solved design. For a certified scalar profile, the common filter
  // scale cancels between variance and Gram, so use the raw variance and raw Gram directly.
  var covariance: array<f32, ${t*t}>;
  var vifs = 0.0;
  for (var column = 0u; column < P; column++) {
    var unitVector: array<f32, ${t}>;
    unitVector[column] = 1.0;
    choleskySolve_${t}(&a, &unitVector);
    for (var row = 0u; row < P; row++) {
      covariance[row * P + column] = ${a} * unitVector[row] / (scale[row] * scale[column]);
    }
    if (column > 0u) {
      vifs = max(vifs, unitVector[column]);
    }
  }
  var interceptVariance = covariance[0];
  for (var first = 0u; first < K; first++) {
    let meanFirst = workspace[workspaceOffset + W_MEANS + first];
    interceptVariance -= 2.0 * meanFirst * covariance[1u + first];
    for (var second = 0u; second < K; second++) {
      interceptVariance += meanFirst * workspace[workspaceOffset + W_MEANS + second] * covariance[(1u + first) * P + 1u + second];
    }
  }
  workspace[workspaceOffset + W_STANDARD_ERRORS] = sqrt(interceptVariance);
  for (var column = 1u; column < P; column++) {
    workspace[workspaceOffset + W_STANDARD_ERRORS + column] = sqrt(covariance[column * P + column]);
  }
  workspace[workspaceOffset + W_VARIANCE_DEFINED] = 1.0;
  // Conditioning: Belsley condition number of the raw filtered design [c, Xc_s + m c] (c is the
  // filtered constant, not orthogonal to the centered columns) without forming its Gram matrix.
  // With L the Cholesky factor of the unit-diagonal filtered Gram (held in a), the raw column j is
  // inPlane_j u0 + g_j sum_i L[j][i] e_i, so the helper's alpha_j = inPlane_j / N_j, beta_j =
  // g_j / N_j and factor = L without its first row and column.
  var belsleyFactor: array<f32, ${e*e}>;
  var belsleyAlpha: array<f32, ${e}>;
  var belsleyBeta: array<f32, ${e}>;
  for (var j = 0u; j < K; j++) {
    let column = scale[1u + j];
    let inPlane = workspace[workspaceOffset + W_MEANS + j] * scale[0] + column * a[(1u + j) * P];
    var tail = 0.0;
    for (var i = 0u; i <= j; i++) {
      belsleyFactor[j * K + i] = a[(1u + j) * P + 1u + i];
      tail = tail + a[(1u + j) * P + 1u + i] * a[(1u + j) * P + 1u + i];
    }
    let rawNorm = sqrt(inPlane * inPlane + column * column * tail);
    belsleyAlpha[j] = inPlane / rawNorm;
    belsleyBeta[j] = column / rawNorm;
  }
  let unitRange = getSymmetricEigenvalueRange_${t}(&unit);
  workspace[workspaceOffset + W_CONDITIONING] = getBelsleyConditionNumber_${e}(&belsleyFactor, &belsleyAlpha, &belsleyBeta);
  workspace[workspaceOffset + W_CONDITIONING + 1u] = unitRange.y / unitRange.x;
  workspace[workspaceOffset + W_CONDITIONING + 2u] = vifs;`}function ke(e,t,n,r,i,a){let o=e+2,s=e=>`summaryOut[summaryOutOffset + ${e}u]`;return`
fn fail(status: u32) {
  let nan = getNaN();
  for (var slot = 0u; slot < ${o*4}u; slot++) {
    tableOut[tableOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < 22u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  ${s(0)} = f32(ROWS);
  statusOut[statusOutOffset] = status;
${r?`  convergedOut[convergedOutOffset] = 0u;`:``}
}

fn finish() {
  let code = u32(workspace[workspaceOffset + W_STATUS]);
  if (code != 0u) {
    fail(code);
    return;
  }
  let n = f32(ROWS);
  let lambda = workspace[workspaceOffset + W_PARAMETER];
  let sigma2 = workspace[workspaceOffset + W_SIGMA2];
  let residualSquares = residualSums[residualSumsOffset];
  let predictionTotal = residualSums[residualSumsOffset + 4u];
  let responseTotal = residualSums[residualSumsOffset + 5u];
  let predictionVariance = residualSums[residualSumsOffset + 1u] - (predictionTotal / n) * predictionTotal;
  let predictionCovariance = residualSums[residualSumsOffset + 2u] - (predictionTotal / n) * responseTotal;
  let responseSquares = residualSums[residualSumsOffset + 3u] - (responseTotal / n) * responseTotal;
  if (!isFiniteValue(residualSquares) || !isFiniteValue(responseSquares) || !isFiniteValue(predictionCovariance)) {
    fail(3u);
    return;
  }
  for (var row = 0u; row < P; row++) {
    writeTableRow(row, workspace[workspaceOffset + W_BETA + row], workspace[workspaceOffset + W_STANDARD_ERRORS + row]);
  }
  writeTableRow(P, lambda, workspace[workspaceOffset + W_STANDARD_ERRORS + P]);
  let logDeterminant = getSpatialLogDeterminant(lambda);
  let logLikelihood = -0.5 * n * log(sigma2) + logDeterminant - 0.5 * n * (${c(j)} + 1.0);
  // spreg ML_Error counts the intercept and the predictors only.
  let parameterCount = f32(P);
  let correlationCondition = workspace[workspaceOffset + W_CONDITIONING + 1u];
  let bound = workspace[workspaceOffset + W_BOUND];
  let norm = workspace[workspaceOffset + W_NORM];
  let scaled = abs(lambda) * norm;
  let atBoundary = workspace[workspaceOffset + W_AT_BOUNDARY] == 1.0;
  ${s(0)} = n;
  ${s(1)} = lambda;
  ${s(2)} = sigma2;
  ${s(3)} = logLikelihood;
  ${s(4)} = 2.0 * parameterCount - 2.0 * logLikelihood;
  ${s(5)} = parameterCount * log(n) - 2.0 * logLikelihood;
  // Ratios first preserve correlation when products of finite sums overflow or underflow.
  ${s(6)} = (predictionCovariance / responseSquares) * (predictionCovariance / predictionVariance);
  ${s(7)} = getNaN();
  ${s(8)} = residualSquares;
  ${s(9)} = workspace[workspaceOffset + W_CONDITIONING];
  ${s(10)} = correlationCondition;
  ${s(11)} = workspace[workspaceOffset + W_CONDITIONING + 2u];
  ${s(12)} = select(0.0, 1.0, correlationCondition > ${c(ce)});
  ${s(13)} = bound;
  ${s(14)} = ${n?`1.0`:`0.0`};
  ${s(15)} = select(0.0, 1.0, !atBoundary);
  ${s(16)} = select(0.0, 1.0, atBoundary);
  ${s(17)} = workspace[workspaceOffset + W_SERIES_LIMITED];
  ${s(18)} = select(
    1.0e38,
    n * pow(scaled, ${t+1}.0) / (${t+1}.0 * (1.0 - scaled)),
    scaled < 1.0
  );
  ${i?`${s(18)} = 0.0;`:``}
  ${!i&&a?`${s(18)} += abs(getSeriesTailLogDeterminant(lambda * workspace[workspaceOffset + W_NORM]));`:``}
  ${s(19)} = workspace[workspaceOffset + W_VARIANCE_DEFINED];
  ${s(20)} = workspace[workspaceOffset + W_CANDIDATES];
  ${s(21)} = logDeterminant;
  statusOut[statusOutOffset] = 0u;
${r?`  convergedOut[convergedOutOffset] = select(0u, 1u, !atBoundary);`:``}
}
`}function P(e){return`chunks`in e?{...e,chunks:e.chunks.map(e=>({...e,weights:{...e.weights,distances:void 0}}))}:{...e,distances:void 0}}export{we as n,N as t};