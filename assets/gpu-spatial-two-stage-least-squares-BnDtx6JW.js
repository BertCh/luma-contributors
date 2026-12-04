import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./regression-output-dispatches-BS2cuspK.js";import{r as n}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as r}from"./regression-certificate-snapshot-CTxcFVl_.js";import{i,n as a,o,r as s}from"./regression-weights-completeness-IaNDD53t.js";import{i as c,n as l,r as u,t as d}from"./gpu-instrumental-variables-covariance-DqzpJZUL.js";import{i as f}from"./regression-binding-plans-CCiOaW1L.js";import{i as p}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as h}from"./construction-snapshot-DoJVhTks.js";import{s as ee,u as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as te,O as _,_ as v,j as y,v as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as S}from"./spatial-weights-PUAK1p6Y.js";import{t as ne}from"./gpu-spatial-weights-transpose-BTBTqXLs.js";import{i as C,n as w,t as T}from"./spatial-regression-solve-BI7Ti-Za.js";import{r as E}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{n as D,p as O,r as k}from"./wgsl-common-BKrfDSni.js";import{t as re}from"./pairwise-sum-wgsl-iErcC5Or.js";import{a as ie,i as A,n as j}from"./regression-row-tiles-DVPh92kO.js";import{t as M}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as N}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as P}from"./multiplication-rounding-error-wgsl-P721A62W.js";function F(e){return Math.floor(16/(e+1))}var ae=`GPUSpatialTwoStageLeastSquares`,I=512,L=64,R=4,z=5,B=1e-5;function V(e){return r(e,[`id`,`weights`,`predictors`,`response`,`predictorCount`,`tileRowCount`,`instrumentOrder`,`robust`,`output`],[`table`,`summary`,`residuals`,`status`],`spatial-two-stage-least-squares`,[`code`])}var H=class{id;props;rowCount;tileRowCount;tileCount;instrumentOrder;estimatedCommandNodeCount;constructor(n){let r=V(n),o=r.id??`spatial-two-stage-least-squares`;this.id=o,this.props=r;let{predictorCount:l,output:d}=r,f=r.instrumentOrder??1;if(f!==1&&f!==2)throw Error(`${o} instrumentOrder must be 1 or 2`);let p=F(f);if(!Number.isInteger(l)||l<1||l>p)throw Error(`${o} predictorCount must be an integer in [1, ${p}] with instrumentOrder ${f}`);let m=S(o,r.weights);if(y(r.predictors,[`float32`],`${o} predictors`),y(r.response,[`float32`],`${o} response`),r.response.length!==m)throw Error(`${o} response length must equal the weights row count`);if(r.predictors.length!==m*l)throw Error(`${o} predictors length must equal the weights row count * predictorCount`);if(y(d.table,[`float32`],`${o} output.table`),d.table.length<(l+2)*4)throw Error(`${o} output.table must hold (predictorCount + 2) * 4 float32 values`);if(y(d.summary,[`float32`],`${o} output.summary`),d.summary.length<16)throw Error(`${o} output.summary must hold 16 float32 values`);if(y(d.status.code,[`uint32`],`${o} output.status.code`),d.status.code.length<1)throw Error(`${o} output.status.code must hold one uint32 row`);if(d.residuals&&(y(d.residuals,[`float32`],`${o} output.residuals`),d.residuals.length<m))throw Error(`${o} output.residuals must hold one row per input row`);if(r.robust){let t=r.robust;c(o,m,t),t.kernel&&e(o,S(o,t.kernel)===m,`robust.kernel row count must equal response.length`),e(o,!!t.output.status?.code,`robust.output.status.code is required`);let n=t.output.status.code;for(let n of t.kernel?a(t.kernel):[])y(n,[`uint32`],`${o} robust.kernel.status`),e(o,n.length>=1,`robust.kernel.status must hold at least one uint32`);for(let[r,i,a,s]of[[`robust.output.covariance`,t.output.covariance,`float32`,(l+2)**2],[`robust.output.status.code`,n,`uint32`,1],...t.clusters?[[`robust.clusters`,t.clusters,`uint32`,m]]:[]])y(i,[a],`${o} ${r}`),e(o,i.length===s,`${r} length must equal ${s}`)}this.instrumentOrder=f,r.tileRowCount!==void 0&&v(o,`tileRowCount`,r.tileRowCount),this.estimatedCommandNodeCount=I+(r.robust?2+u(l+1,!!r.robust.clusters):0)+(r.robust?.kernel&&s(r.robust.kernel).length?i(r.robust.kernel)+1:0),b(o,this.estimatedCommandNodeCount),this.rowCount=m,this.tileRowCount=A(m,r.tileRowCount).tileRowCount,this.tileCount=Math.ceil(m/this.tileRowCount),_(o,`tileCount`,this.tileCount,j),t(this.id,{...d,status:void 0,code:d.status.code,covariance:r.robust?.output.covariance,covarianceStatus:r.robust?r.robust.output.status.code:void 0},[[`table`,`summary`,`code`],[`covariance`,`covarianceStatus`],{read:[`covariance`,`covarianceStatus`],write:[`table`]}]),x(o,[d.table,d.summary,d.status.code,d.residuals,r.robust?.output.covariance,r.robust?r.robust.output.status.code:void 0],[r.predictors,r.response,r.weights.offsets,r.weights.neighbors,r.weights.weights,...a(r.weights),r.robust?.kernel?.offsets,r.robust?.kernel?.neighbors,r.robust?.kernel?.weights,r.robust?.kernel?.status?.overflow,r.robust?.kernel?.status?.candidateOverflow,...r.robust?.kernel?a(r.robust.kernel):[],r.robust?.clusters])}getCommandNodes(e){let{id:t,props:r,rowCount:i,tileRowCount:s,tileCount:c,instrumentOrder:u}=this,{weights:g,output:_,predictorCount:v}=r;m(e,t,{predictors:r.predictors,response:r.response,offsets:g.offsets,neighbors:g.neighbors,weights:g.weights,...Object.fromEntries(a(g).map((e,t)=>[`weights loss ${t}`,e])),table:_.table,summary:_.summary,code:_.status.code,residuals:_.residuals,robustCovariance:r.robust?.output.covariance,robustStatus:r.robust?r.robust.output.status.code:void 0,robustClusters:r.robust?.clusters,robustKernelOffsets:r.robust?.kernel?.offsets,robustKernelNeighbors:r.robust?.kernel?.neighbors,robustKernelWeights:r.robust?.kernel?.weights,robustKernelOverflow:r.robust?.kernel?.status?.overflow,robustKernelCandidateOverflow:r.robust?.kernel?.status?.candidateOverflow,...Object.fromEntries((r.robust?.kernel?a(r.robust.kernel):[]).map((e,t)=>[`kernel completeness ${t}`,e]))}),p(e.device,t,f(i,v,g.neighbors.length,u,s)),r.robust&&p(e.device,t,{"robust design":i*(v+1),"robust instruments":i*(u+1)*v,...l(i,v+1,(u+1)*v,r.robust)}),te(t,e,[r.predictors,r.response,g.offsets,g.neighbors,g.weights,...a(g),...r.robust?.kernel?a(r.robust.kernel):[],_.table,_.summary,_.status.code,_.residuals]);let y=(u+1)*v,b=v+1,x=y*y+y*b+y+b,S=x+b+1+(y-v),C=(u+1)*v+2,w=C+2*b+6,T=(n,r)=>h(e,`${t}-${n}`,`float32`,r),E=T(`partial-means`,c*C),O=T(`partial-moments`,c*S),A=T(`moments`,S),j=T(`workspace`,w),M=T(`partial-residuals`,c*R),N=T(`residual-sums`,R),P=T(`partial-refinement`,c*(y+1)),F=T(`refinement-sums`,y+1),I=z+b,B=T(`partial-weights-norm`,c*3),V=T(`partial-anselin-kelejian`,c*I),H=T(`anselin-kelejian-sums`,I),W=_.residuals??T(`residuals`,i),G={offsets:h(e,`${t}-transpose-offsets`,`uint32`,i+1),neighbors:h(e,`${t}-transpose-neighbors`,`uint32`,g.neighbors.length),weights:T(`transpose-weights`,g.neighbors.length)},ue=T(`transposed-lag-residual`,i),K=`const ROWS: u32 = ${i}u;
const K: u32 = ${v}u;
const ORDER: u32 = ${u}u;
const M: u32 = ${y}u;
const Q: u32 = ${b}u;
const TILE_ROWS: u32 = ${s}u;
const TILE_COUNT: u32 = ${c}u;
const MEAN_COUNT: u32 = ${C}u;
const MOMENTS: u32 = ${x}u;
const MOMENT_STRIDE: u32 = ${S}u;
const W_DELTA: u32 = ${C}u;
const W_NORM: u32 = ${C+b}u;
const W_RESIDUAL_OFFSET: u32 = ${C+b+1}u;
const W_RUNTIME_ZERO: u32 = ${C+b+2}u;
const W_LAG_CENTER: u32 = ${C+b+3}u;
const W_ROW_SUM: u32 = ${C+b+4}u;
const W_CORRECTION: u32 = ${C+b+5}u;
const W_CORRECTION_OFFSET: u32 = ${C+2*b+5}u;`,q=e=>re({count:`TILE_COUNT`,term:`partial[partialOffset + sumItem * ${e}u + index]`}),J=(e,t,n)=>({name:e,view:t,type:`f32`,access:n}),Y=[{name:`offsets`,view:g.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:g.neighbors,type:`u32`,access:`read`},J(`weights`,g.weights,`read`),J(`design`,r.predictors,`read`),J(`response`,r.response,`read`)],X=(n,r,i,a,o,s)=>ee(e,{id:`${t}-${n}`,operation:ae,variant:n,bindings:r,invocationCount:i,declarations:a,body:o,...s?{workgroupSize:s}:{}}),Z=`${K}
${oe()}`,Q=(n,r,i,a,o)=>ie(e,{id:`${t}-${n}`,operation:ae,variant:n,bindings:r,invocationCount:i,declarations:a,body:o},{tileCount:c,partials:[{name:`partial`,termCount:r[0].view.length/c,...n===`weights-norm-merge`?{maxima:{0:0,1:-3e38}}:{}}]}),de=`${Z}
${se()}`,fe=`${de}
${ce()}`,pe=new ne({id:`${t}-transpose`,weights:g,output:G}).getCommandNodes(e),$=[X(`weights-norm-tiles`,[Y[0],Y[1],Y[2],Y[4],J(`partial`,B,`read_write`)],c,K,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var largest = 0.0;
  var largestRowSum = -3.0e38;
  var responseSum = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var absoluteSum = 0.0;
    var rowSum = 0.0;
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      if (neighbors[neighborsOffset + slot] < ROWS) {
        absoluteSum += abs(weights[weightsOffset + slot]);
        rowSum += weights[weightsOffset + slot];
      }
    }
    largest = max(largest, absoluteSum);
    largestRowSum = max(largestRowSum, rowSum);
    responseSum += response[responseOffset + row];
  }
  partial[partialOffset + 3u * index] = largest;
  partial[partialOffset + 3u * index + 1u] = largestRowSum;
  partial[partialOffset + 3u * index + 2u] = responseSum;`,L),...Q(`weights-norm-merge`,[J(`partial`,B,`read`),J(`workspace`,j,`read_write`)],1,K,`var largest = 0.0;
  var largestRowSum = -3.0e38;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    largest = max(largest, partial[partialOffset + 3u * tile]);
    largestRowSum = max(largestRowSum, partial[partialOffset + 3u * tile + 1u]);
  }
  ${re({count:`TILE_COUNT`,term:`partial[partialOffset + 3u * sumItem + 2u]`})}
  workspace[workspaceOffset + W_NORM] = largest;
  workspace[workspaceOffset + W_ROW_SUM] = largestRowSum;
  workspace[workspaceOffset + W_LAG_CENTER] = sum / f32(ROWS);
  // A zero the compiler cannot see: the runtime zero of getRoundedDifference.
  workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;`),X(`means-tiles`,[...Y,J(`workspace`,j,`read`),J(`partial`,E,`read_write`)],c,Z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${C}>;
  for (var row = firstRow; row < lastRow; row++) {
    var lagged: array<f32, ${v}>;
    var twiceLagged: array<f32, ${v}>;
    let lagResponse = getLags(row, &lagged, &twiceLagged, ORDER == 2u);
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
      sums[K + column] = sums[K + column] + lagged[column];
      if (ORDER == 2u) {
        sums[2u * K + 2u + column] = sums[2u * K + 2u + column] + twiceLagged[column];
      }
    }
    sums[2u * K] = sums[2u * K] + lagResponse;
    sums[2u * K + 1u] = sums[2u * K + 1u] + response[responseOffset + row];
  }
  for (var slot = 0u; slot < MEAN_COUNT; slot++) {
    partial[partialOffset + index * MEAN_COUNT + slot] = sums[slot];
  }`,L),...Q(`means-merge`,[J(`partial`,E,`read`),J(`workspace`,j,`read_write`)],C,K,`${q(C)}
  workspace[workspaceOffset + index] = sum / f32(ROWS);
  if (index == 0u) {
    // A zero the compiler cannot see: the runtime zero of getRoundedDifference.
    workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;
  }`),X(`moments-tiles`,[...Y,J(`workspace`,j,`read`),J(`partial`,O,`read_write`)],c,de,`let base = partialOffset + index * MOMENT_STRIDE;
  for (var slot = 0u; slot < MOMENT_STRIDE; slot++) {
    partial[base + slot] = 0.0;
  }
  let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  for (var row = firstRow; row < lastRow; row++) {
    var h: array<f32, ${y}>;
    var z: array<f32, ${b}>;
    var centeredResponse = 0.0;
    getCenteredRow(row, &h, &z, &centeredResponse, true);
    for (var a = 0u; a < M; a++) {
      for (var b = 0u; b < M; b++) {
        partial[base + a * M + b] += h[a] * h[b];
      }
      for (var b = 0u; b < Q; b++) {
        partial[base + M * M + a * Q + b] += h[a] * z[b];
      }
      partial[base + M * M + M * Q + a] += h[a] * centeredResponse;
    }
    for (var b = 0u; b < Q; b++) {
      partial[base + M * M + M * Q + M + b] += z[b] * z[b];
      partial[base + MOMENTS + b] += z[b];
    }
    partial[base + MOMENTS + Q] += centeredResponse;
    // The lagged instruments; the first K instruments are the first K regressors.
    for (var a = K; a < M; a++) {
      partial[base + MOMENTS + Q + 1u + (a - K)] += h[a];
    }
  }`,L),...Q(`moments-merge`,[J(`partial`,O,`read`),J(`moments`,A,`read_write`)],S,K,`${q(S)}
  moments[momentsOffset + index] = sum;`),X(`solve`,[J(`moments`,A,`read`),J(`workspace`,j,`read_write`)],1,`${K}
${U(y,b)}`,`var delta: array<f32, ${b}>;
  var inverseDiagonal: array<f32, ${b}>;
  var meanQuadratic = 0.0;
  var unusedVector: array<f32, ${b}>;
  var unusedQuadratic = 0.0;
  var unusedDiagnostics: array<f32, 6>;
  let ok = solveSystem(&delta, &inverseDiagonal, &meanQuadratic, &unusedVector, &unusedQuadratic, &unusedDiagnostics, false);
  // The stored means are float32, so the centered columns do not sum to zero. The residuals of a
  // model with an intercept do: this is the mean they would otherwise carry.
  var residualOffset = moments[momentsOffset + MOMENTS + Q];
  for (var column = 0u; column < Q; column++) {
    workspace[workspaceOffset + W_DELTA + column] = select(getNaN(), delta[column], ok);
    residualOffset -= moments[momentsOffset + MOMENTS + column] * delta[column];
  }
  workspace[workspaceOffset + W_RESIDUAL_OFFSET] = select(getNaN(), residualOffset / f32(ROWS), ok);`),X(`refinement-tiles`,[...Y,J(`workspace`,j,`read`),J(`partial`,P,`read_write`)],c,fe,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${y+1}>;
  for (var row = firstRow; row < lastRow; row++) {
    var h: array<f32, ${y}>;
    var z: array<f32, ${b}>;
    var centeredResponse = 0.0;
    getCenteredRow(row, &h, &z, &centeredResponse, true);
    let value = getStructuralResidual(&z, centeredResponse);
    let residual = value.x + value.y;
    for (var a = 0u; a < M; a++) {
      sums[a] += h[a] * residual;
    }
    sums[M] += residual;
  }
  for (var slot = 0u; slot < ${y+1}u; slot++) {
    partial[partialOffset + index * ${y+1}u + slot] = sums[slot];
  }`,L),...Q(`refinement-merge`,[J(`partial`,P,`read`),J(`refinement`,F,`read_write`)],y+1,K,`${q(y+1)}
  refinement[refinementOffset + index] = sum;`),X(`refine`,[J(`moments`,A,`read`),J(`refinement`,F,`read`),J(`workspace`,j,`read_write`)],1,`${K}
${U(y,b,`refinement`)}`,`var correction: array<f32, ${b}>;
  var inverseDiagonal: array<f32, ${b}>;
  var meanQuadratic = 0.0;
  var unusedVector: array<f32, ${b}>;
  var unusedQuadratic = 0.0;
  var unusedDiagnostics: array<f32, 6>;
  let ok = solveSystem(&correction, &inverseDiagonal, &meanQuadratic, &unusedVector, &unusedQuadratic, &unusedDiagnostics, false);
  // The corrected residuals sum to zero: the mean of u less the mean of (Z - mean) correction.
  var offsetCorrection = refinement[refinementOffset + M];
  for (var column = 0u; column < Q; column++) {
    workspace[workspaceOffset + W_CORRECTION + column] = select(getNaN(), correction[column], ok);
    offsetCorrection -= moments[momentsOffset + MOMENTS + column] * correction[column];
  }
  workspace[workspaceOffset + W_CORRECTION_OFFSET] = select(getNaN(), offsetCorrection / f32(ROWS), ok);`),X(`residuals-tiles`,[...Y,J(`workspace`,j,`read`),J(`residualsOut`,W,`read_write`),J(`partial`,M,`read_write`)],c,fe,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${R}>;
  for (var row = firstRow; row < lastRow; row++) {
    var h: array<f32, ${y}>;
    var z: array<f32, ${b}>;
    var centeredResponse = 0.0;
    getCenteredRow(row, &h, &z, &centeredResponse, false);
    // The residual at delta (a float32 value and its correction), then the refinement.
    let value = getStructuralResidual(&z, centeredResponse);
    var lowPart = value.y - workspace[workspaceOffset + W_CORRECTION_OFFSET];
    for (var b = 0u; b < Q; b++) {
      lowPart = lowPart - z[b] * workspace[workspaceOffset + W_CORRECTION + b];
    }
    let residual = value.x + lowPart;
    residualsOut[residualsOutOffset + row] = residual;
    sums[0] += residual * residual;
    sums[1] += residual;
    sums[2] += centeredResponse * residual;
    sums[3] += centeredResponse * centeredResponse;
  }
  for (var slot = 0u; slot < ${R}u; slot++) {
    partial[partialOffset + index * ${R}u + slot] = sums[slot];
  }`,L),...Q(`residuals-merge`,[J(`partial`,M,`read`),J(`residualSums`,N,`read_write`)],R,K,`${q(R)}
  residualSums[residualSumsOffset + index] = sum;`),...pe,X(`anselin-kelejian-tiles`,[...Y,J(`workspace`,j,`read`),J(`residuals`,W,`read`),J(`partial`,V,`read_write`)],c,Z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${I}>;
  for (var row = firstRow; row < lastRow; row++) {
    let residual = residuals[residualsOffset + row];
    var rowSum = 0.0;
    var lagResidual = 0.0;
    var squareSum = 0.0;
    var crossSum = 0.0;
    for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      // Reverse weight w_ji by binary search of this row in the neighbor's sorted row.
      var reverse = 0.0;
      var low = offsets[offsetsOffset + neighbor];
      var high = offsets[offsetsOffset + neighbor + 1u];
      while (low < high) {
        let middle = (low + high) / 2u;
        let candidate = neighbors[neighborsOffset + middle];
        if (candidate == row) {
          reverse = weights[weightsOffset + middle];
          break;
        }
        if (candidate < row) {
          low = middle + 1u;
        } else {
          high = middle;
        }
      }
      let neighborResidual = residuals[residualsOffset + neighbor];
      rowSum += weight;
      lagResidual += weight * neighborResidual;
      squareSum += weight * weight;
      crossSum += weight * reverse;
    }
    sums[0] += residual * lagResidual;
    sums[1] += residual * rowSum;
    sums[2] += rowSum;
    sums[3] += squareSum;
    sums[4] += crossSum;
  }
  // The u'W z products (slots after the fixed ones) come from the next kernel.
  for (var slot = 0u; slot < ${z}u; slot++) {
    partial[partialOffset + index * ${I}u + slot] = sums[slot];
  }`,L),X(`transposed-lag-residual`,[{name:`offsets`,view:G.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:G.neighbors,type:`u32`,access:`read`},J(`weights`,G.weights,`read`),J(`residuals`,W,`read`),J(`lagOut`,ue,`read_write`)],i,K,`var sum = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    sum += weights[weightsOffset + slot] * residuals[residualsOffset + neighbors[neighborsOffset + slot]];
  }
  lagOut[lagOutOffset + index] = sum;`),X(`anselin-kelejian-products`,[...Y,J(`workspace`,j,`read`),J(`transposedLagResidual`,ue,`read`),J(`partial`,V,`read_write`)],c,Z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${b}>;
  for (var row = firstRow; row < lastRow; row++) {
    var lagged: array<f32, ${v}>;
    var twiceLagged: array<f32, ${v}>;
    let lagResponse = getLags(row, &lagged, &twiceLagged, false);
    let product = transposedLagResidual[transposedLagResidualOffset + row];
    // Differences from the means, rounded as written so the tile sums are not regrouped.
    let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
    for (var column = 0u; column < K; column++) {
      let centered = getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + column], runtimeZero);
      sums[column] += product * centered;
    }
    sums[K] += product * getRoundedDifference(lagResponse, workspace[workspaceOffset + 2u * K], runtimeZero);
  }
  for (var column = 0u; column < Q; column++) {
    partial[partialOffset + index * ${I}u + ${z}u + column] = sums[column];
  }`,L),...Q(`anselin-kelejian-merge`,[J(`partial`,V,`read`),J(`akSums`,H,`read_write`)],I,K,`${q(I)}
  akSums[akSumsOffset + index] = sum;`),X(`finish`,[J(`moments`,A,`read`),J(`workspace`,j,`read`),J(`residualSums`,N,`read`),J(`akSums`,H,`read`),J(`tableOut`,_.table,`read_write`),J(`summaryOut`,_.summary,`read_write`),{name:`statusOut`,view:_.status.code,type:`u32`,access:`read_write`}],1,`${K}
${U(y,b)}
${le(v)}`,`finish();`)];if(r.robust){let a=T(`robust-design`,i*b),o=T(`robust-instruments`,i*y);$.push(X(`robust-inputs`,[...Y,J(`workspace`,j,`read`),J(`robustDesign`,a,`read_write`),J(`robustInstruments`,o,`read_write`)],i,Z,`var lagged: array<f32, ${v}>; var twiceLagged: array<f32, ${v}>;
let lagResponse = getLags(index, &lagged, &twiceLagged, ORDER == 2u);
for (var column = 0u; column < K; column++) {
 let value = design[designOffset + index * K + column];
 robustDesign[robustDesignOffset + index * Q + column] = value;
 robustInstruments[robustInstrumentsOffset + index * M + column] = value;
 robustInstruments[robustInstrumentsOffset + index * M + K + column] = lagged[column];
 if (ORDER == 2u) { robustInstruments[robustInstrumentsOffset + index * M + 2u * K + column] = twiceLagged[column]; }
}
// The raw lag W y: the lag column plus the constant it was formed about.
robustDesign[robustDesignOffset + index * Q + K] = lagResponse + workspace[workspaceOffset + W_LAG_CENTER] * workspace[workspaceOffset + W_ROW_SUM];`)),$.push(...new d({id:`${t}-robust`,design:a,coefficientCount:b,instruments:o,instrumentCount:y,residuals:n(e,W,0,i),...r.robust}).getCommandNodes(e)),$.push(X(`robust-table`,[J(`covariance`,r.robust.output.covariance,`read`),{name:`robustStatus`,view:r.robust.output.status.code,type:`u32`,access:`read`},J(`table`,_.table,`read_write`)],b+1,`${k}\n${D}`,`let variance = covariance[covarianceOffset + index * ${b+2}u];
var standardError = getNaN();
if (robustStatus[robustStatusOffset] == 0u && variance >= 0.0) { standardError = sqrt(variance); }
let statistic = table[tableOffset + index * 4u] / standardError;
table[tableOffset + index * 4u + 1u] = standardError;
table[tableOffset + index * 4u + 2u] = statistic;
table[tableOffset + index * 4u + 3u] = erfcValue(abs(statistic) * 0.70710678);`))}return[...$,...o(e,t,r.weights,r.output,r.robust?.output,{table:(v+2)*4,summary:16,residuals:i})]}};function oe(){return`
${M}
${N}
// The parts of the lag column of the last getLags call: W (y - c), and s_i - s as a rounded
// difference and what the row sum dropped. getStructuralResidual reads them, because their sum
// times c is rounded to a float32 step of the response mean when the row sums differ.
var<private> lagCenteredPart: f32;
var<private> lagRowSumDeviationHigh: f32;
var<private> lagRowSumDeviationLow: f32;

fn getLags(
  row: u32,
  lagged: ptr<function, array<f32, K>>,
  twiceLagged: ptr<function, array<f32, K>>,
  needSecond: bool
) -> f32 {
  let lagCenter = workspace[workspaceOffset + W_LAG_CENTER];
  let lagRuntimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var lagResponse = 0.0;
  var rowSum = 0.0;
  var rowSumError = 0.0;
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) {
      continue;
    }
    let weight = weights[weightsOffset + slot];
    lagResponse += weight * getRoundedDifference(response[responseOffset + neighbor], lagCenter, lagRuntimeZero);
    let nextRowSum = rowSum + weight;
    rowSumError += getAdditionRoundingError(rowSum, weight, nextRowSum);
    rowSum = nextRowSum;
    for (var column = 0u; column < K; column++) {
      (*lagged)[column] += weight * design[designOffset + neighbor * K + column];
    }
    if (needSecond) {
      var inner: array<f32, K>;
      for (var second = offsets[offsetsOffset + neighbor]; second < offsets[offsetsOffset + neighbor + 1u]; second++) {
        let farther = neighbors[neighborsOffset + second];
        if (farther >= ROWS) {
          continue;
        }
        let farWeight = weights[weightsOffset + second];
        for (var column = 0u; column < K; column++) {
          inner[column] += farWeight * design[designOffset + farther * K + column];
        }
      }
      for (var column = 0u; column < K; column++) {
        (*twiceLagged)[column] += weight * inner[column];
      }
    }
  }
  lagCenteredPart = lagResponse;
  lagRowSumDeviationHigh = getRoundedDifference(rowSum, workspace[workspaceOffset + W_ROW_SUM], lagRuntimeZero);
  lagRowSumDeviationLow = rowSumError;
  return lagResponse + lagCenter * (lagRowSumDeviationHigh + lagRowSumDeviationLow);
}
`}function se(){return`
// h = [x - mean(x), W x - mean(W x)], z = [x - mean(x), v - mean(v)] with v the lag column of
// getLags (W y less a constant, so its deviations are those of W y). Every difference of a
// value and its mean goes through getRoundedDifference: the shader compiler of the test GPU
// otherwise regroups (y - mean) - z delta - offset around the mean, where the small terms are
// lost below the float32 step of the response.
fn getCenteredRow(
  row: u32,
  h: ptr<function, array<f32, M>>,
  z: ptr<function, array<f32, Q>>,
  centeredResponse: ptr<function, f32>,
  needSecond: bool
) {
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var lagged: array<f32, K>;
  var twiceLagged: array<f32, K>;
  let lagResponse = getLags(row, &lagged, &twiceLagged, needSecond);
  for (var column = 0u; column < K; column++) {
    let centered = getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + column], runtimeZero);
    (*h)[column] = centered;
    (*z)[column] = centered;
    (*h)[K + column] = getRoundedDifference(lagged[column], workspace[workspaceOffset + K + column], runtimeZero);
    if (ORDER == 2u && needSecond) {
      (*h)[2u * K + column] = getRoundedDifference(twiceLagged[column], workspace[workspaceOffset + 2u * K + 2u + column], runtimeZero);
    }
  }
  (*z)[K] = getRoundedDifference(lagResponse, workspace[workspaceOffset + 2u * K], runtimeZero);
  *centeredResponse = getRoundedDifference(response[responseOffset + row], workspace[workspaceOffset + 2u * K + 1u], runtimeZero);
}
`}function ce(){return`
${P}
// value - first * second, where value.x + value.y is the running value.
fn subtractProduct(value: vec2<f32>, first: f32, second: f32, runtimeZero: u32) -> vec2<f32> {
  let product = bitcast<f32>(bitcast<u32>(first * second) ^ runtimeZero);
  let next = value.x - product;
  return vec2<f32>(
    next,
    value.y + getAdditionRoundingError(value.x, -product, next) - getMultiplicationRoundingError(first, second, product)
  );
}

fn getStructuralResidual(z: ptr<function, array<f32, Q>>, centeredResponse: f32) -> vec2<f32> {
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var value = vec2<f32>(centeredResponse, 0.0);
  for (var b = 0u; b < K; b++) {
    value = subtractProduct(value, (*z)[b], workspace[workspaceOffset + W_DELTA + b], runtimeZero);
  }
  let lagCoefficient = workspace[workspaceOffset + W_DELTA + K];
  let lagCenter = workspace[workspaceOffset + W_LAG_CENTER];
  // The lag column times rho in its parts: W (y - c), then c (s_i - s) as c times the product of
  // the row sum deviation and rho, then the mean of the lag column, which the centered regressor
  // subtracts.
  value = subtractProduct(value, lagCenteredPart, lagCoefficient, runtimeZero);
  let scaledDeviation = bitcast<f32>(bitcast<u32>(lagRowSumDeviationHigh * lagCoefficient) ^ runtimeZero);
  let scaledDeviationError = getMultiplicationRoundingError(lagRowSumDeviationHigh, lagCoefficient, scaledDeviation);
  value = subtractProduct(value, lagCenter, scaledDeviation, runtimeZero);
  value = subtractProduct(value, -workspace[workspaceOffset + 2u * K], lagCoefficient, runtimeZero);
  let lowPart = value.y
    - lagCenter * (scaledDeviationError + lagRowSumDeviationLow * lagCoefficient)
    - workspace[workspaceOffset + W_RESIDUAL_OFFSET];
  return vec2<f32>(value.x, lowPart);
}
`}function U(e,t,n=`moments`){return`
${k}

${O}

// Mean of regressor column: a predictor, or W y, which is the lag column plus the constant it
// was formed about (see getLags).
fn regressorMean(column: u32) -> f32 {
  if (column == K) {
    return workspace[workspaceOffset + 2u * K] + workspace[workspaceOffset + W_LAG_CENTER] * workspace[workspaceOffset + W_ROW_SUM];
  }
  return workspace[workspaceOffset + column];
}

// The moment pass sums products of deviations from the stored float32 means, which miss the true
// means by up to a float32 step. Each accessor subtracts n times the product of the two mean
// remainders (the deviation sums over n), which gives the moment about the true means, as
// GPUOrdinaryLeastSquares does. Without it a constant predictor whose float32 mean is not the
// constant kept a sum of squares above zero and was fitted with status 0.
fn getInstrumentDeviationSum(a: u32) -> f32 {
  if (a < K) {
    return moments[momentsOffset + MOMENTS + a];
  }
  return moments[momentsOffset + MOMENTS + Q + 1u + (a - K)];
}

fn getInstrumentMoment(a: u32, c: u32) -> f32 {
  return moments[momentsOffset + a * M + c] - getInstrumentDeviationSum(a) * (getInstrumentDeviationSum(c) / f32(ROWS));
}

fn getCrossMoment(a: u32, b: u32) -> f32 {
  return moments[momentsOffset + M * M + a * Q + b] - getInstrumentDeviationSum(a) * (moments[momentsOffset + MOMENTS + b] / f32(ROWS));
}

fn getResponseMoment(a: u32) -> f32 {
  ${n===`refinement`?`return refinement[refinementOffset + a] - getInstrumentDeviationSum(a) * (refinement[refinementOffset + M] / f32(ROWS));`:`return moments[momentsOffset + M * M + M * Q + a] - getInstrumentDeviationSum(a) * (moments[momentsOffset + MOMENTS + Q] / f32(ROWS));`}
}

fn getRegressorSquares(b: u32) -> f32 {
  let deviationSum = moments[momentsOffset + MOMENTS + b];
  return moments[momentsOffset + M * M + M * Q + M + b] - deviationSum * (deviationSum / f32(ROWS));
}

// Whether a corrected sum of squares is above the rounding of the two sums it is the difference
// of: below, the column is constant at float32 resolution.
fn isColumnVarying(corrected: f32, uncorrected: f32) -> bool {
  return corrected > ${g(B)} * uncorrected && isFiniteValue(corrected);
}

${w(e)}
${t===e?``:w(t)}
${[...new Set([e,t])].map(e=>C(e)).join(`
`)}
${T(t)}

// With wantDiagnostics, diagnostics = [Belsley condition number of [1, PZ], correlation condition
// number of Z'PZ, largest variance inflation factor of Z'PZ, correlation condition number of the
// instruments, first-stage F of the excluded instruments, their partial R squared].
fn solveSystem(
  delta: ptr<function, array<f32, ${t}>>,
  inverseDiagonal: ptr<function, array<f32, ${t}>>,
  meanQuadratic: ptr<function, f32>,
  second: ptr<function, array<f32, ${t}>>,
  secondQuadratic: ptr<function, f32>,
  diagnostics: ptr<function, array<f32, 6>>,
  wantDiagnostics: bool
) -> bool {
  var instrumentScale: array<f32, ${e}>;
  var regressorScale: array<f32, ${t}>;
  for (var a = 0u; a < M; a++) {
    let diagonal = getInstrumentMoment(a, a);
    if (!isColumnVarying(diagonal, moments[momentsOffset + a * M + a])) {
      return false;
    }
    instrumentScale[a] = 1.0 / sqrt(diagonal);
  }
  for (var b = 0u; b < Q; b++) {
    let diagonal = getRegressorSquares(b);
    if (!isColumnVarying(diagonal, moments[momentsOffset + M * M + M * Q + M + b])) {
      return false;
    }
    regressorScale[b] = 1.0 / sqrt(diagonal);
  }
  var factor: array<f32, ${e*e}>;
  for (var a = 0u; a < M; a++) {
    for (var c = 0u; c < M; c++) {
      factor[a * M + c] = getInstrumentMoment(a, c) * instrumentScale[a] * instrumentScale[c];
    }
  }
  if (wantDiagnostics) {
    var instrumentCorrelation = factor;
    let instrumentRange = getSymmetricEigenvalueRange_${e}(&instrumentCorrelation);
    (*diagnostics)[3] = instrumentRange.y / max(instrumentRange.x, 1.0e-30);
  }
  if (!choleskyFactor_${e}(&factor)) {
    return false;
  }
  if (wantDiagnostics) {
    // First stage of W y on the instruments: explained sums of squares from the forward
    // substitution y = L^-1 (scaled H'z); the first K instruments are the included X.
    var reduced: array<f32, ${e}>;
    for (var a = 0u; a < M; a++) {
      reduced[a] = getCrossMoment(a, K) * instrumentScale[a];
    }
    var explainedFull = 0.0;
    var explainedRestricted = 0.0;
    for (var row = 0u; row < M; row++) {
      var value = reduced[row];
      for (var j = 0u; j < row; j++) {
        value = value - factor[row * M + j] * reduced[j];
      }
      value = value / factor[row * M + row];
      reduced[row] = value;
      explainedFull += value * value;
      if (row < K) {
        explainedRestricted += value * value;
      }
    }
    let total = getRegressorSquares(K);
    let excluded = explainedFull - explainedRestricted;
    (*diagnostics)[4] = getNaN();
    if (ROWS > M + 1u) {
      (*diagnostics)[4] = (excluded / f32(M - K)) / ((total - explainedFull) / (f32(ROWS) - f32(M) - 1.0));
    }
    (*diagnostics)[5] = excluded / (total - explainedRestricted);
  }
  // x1 = (H'H)^-1 H'Z column by column, x2 = (H'H)^-1 H'y (scaled instrument space).
  var projectedInstruments: array<f32, ${e*t}>;
  for (var b = 0u; b < Q; b++) {
    var rhs: array<f32, ${e}>;
    for (var a = 0u; a < M; a++) {
      rhs[a] = getCrossMoment(a, b) * instrumentScale[a] * regressorScale[b];
    }
    choleskySolve_${e}(&factor, &rhs);
    for (var a = 0u; a < M; a++) {
      projectedInstruments[a * Q + b] = rhs[a];
    }
  }
  var projectedResponse: array<f32, ${e}>;
  for (var a = 0u; a < M; a++) {
    projectedResponse[a] = getResponseMoment(a) * instrumentScale[a];
  }
  choleskySolve_${e}(&factor, &projectedResponse);
  var normal: array<f32, ${t*t}>;
  var rhs: array<f32, ${t}>;
  for (var b = 0u; b < Q; b++) {
    var rhsValue = 0.0;
    for (var a = 0u; a < M; a++) {
      rhsValue += getCrossMoment(a, b) * instrumentScale[a] * regressorScale[b] * projectedResponse[a];
    }
    rhs[b] = rhsValue;
    for (var c = 0u; c < Q; c++) {
      var sum = 0.0;
      for (var a = 0u; a < M; a++) {
        sum += getCrossMoment(a, b) * instrumentScale[a] * regressorScale[b] * projectedInstruments[a * Q + c];
      }
      normal[b * Q + c] = sum;
    }
  }
  var normalDiagonal: array<f32, ${t}>;
  if (wantDiagnostics) {
    for (var b = 0u; b < Q; b++) {
      normalDiagonal[b] = normal[b * Q + b];
    }
    // Correlation condition number of Z'PZ (unit diagonal) and Belsley's of the raw [1, PZ]
    // design with unit columns, from the Cholesky factor of the correlation matrix and the column
    // means (never the raw Gram matrix; see getBelsleyConditionNumberWGSL).
    var secondCorrelation: array<f32, ${t*t}>;
    var alpha: array<f32, ${t}>;
    var beta: array<f32, ${t}>;
    let sampleSize = f32(ROWS);
    for (var b = 0u; b < Q; b++) {
      let meanB = regressorMean(b);
      let centered = normal[b * Q + b] / (regressorScale[b] * regressorScale[b]);
      let rawNorm = sqrt(sampleSize * meanB * meanB + centered);
      alpha[b] = sqrt(sampleSize) * meanB / rawNorm;
      beta[b] = sqrt(centered) / rawNorm;
      for (var c = 0u; c < Q; c++) {
        secondCorrelation[b * Q + c] = select(normal[b * Q + c] / sqrt(normal[b * Q + b] * normal[c * Q + c]), 1.0, b == c);
      }
    }
    var correlationEigen = secondCorrelation;
    let correlationRange = getSymmetricEigenvalueRange_${t}(&correlationEigen);
    (*diagnostics)[1] = correlationRange.y / max(correlationRange.x, 1.0e-30);
    var belsley = 3.0e38;
    if (choleskyFactor_${t}(&secondCorrelation)) {
      belsley = getBelsleyConditionNumber_${t}(&secondCorrelation, &alpha, &beta);
    }
    (*diagnostics)[0] = belsley;
  }
  if (!choleskyFactor_${t}(&normal)) {
    return false;
  }
  if (wantDiagnostics) {
    var inflation = 0.0;
    for (var b = 0u; b < Q; b++) {
      inflation = max(inflation, choleskyInverseDiagonal_${t}(&normal, b) * normalDiagonal[b]);
    }
    (*diagnostics)[2] = inflation;
  }
  choleskySolve_${t}(&normal, &rhs);
  for (var b = 0u; b < Q; b++) {
    (*delta)[b] = rhs[b] * regressorScale[b];
    (*inverseDiagonal)[b] = choleskyInverseDiagonal_${t}(&normal, b) * regressorScale[b] * regressorScale[b];
  }
  // Quadratic form of the regressor means, in the scaled space.
  var meansScaled: array<f32, ${t}>;
  for (var b = 0u; b < Q; b++) {
    meansScaled[b] = regressorMean(b) * regressorScale[b];
  }
  var solved = meansScaled;
  choleskySolve_${t}(&normal, &solved);
  var quadratic = 0.0;
  for (var b = 0u; b < Q; b++) {
    quadratic += meansScaled[b] * solved[b];
  }
  *meanQuadratic = quadratic;
  var secondScaled: array<f32, ${t}>;
  for (var b = 0u; b < Q; b++) {
    secondScaled[b] = (*second)[b] * regressorScale[b];
  }
  var secondSolved = secondScaled;
  choleskySolve_${t}(&normal, &secondSolved);
  var secondSum = 0.0;
  for (var b = 0u; b < Q; b++) {
    secondSum += secondScaled[b] * secondSolved[b];
  }
  *secondQuadratic = secondSum;
  return true;
}
`}function le(e){return`
${D}

fn fail(status: u32) {
  let nan = getNaN();
  for (var slot = 0u; slot < ${(e+2)*4}u; slot++) {
    tableOut[tableOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < 16u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  summaryOut[summaryOutOffset] = f32(ROWS);
  statusOut[statusOutOffset] = status;
}

fn finish() {
  let n = f32(ROWS);
  let degrees = n - f32(Q + 1u);
  if (!(degrees > 0.0)) {
    fail(2u);
    return;
  }
  let residualSquares = residualSums[residualSumsOffset];
  let residualTotal = residualSums[residualSumsOffset + 1u];
  let responseResidual = residualSums[residualSumsOffset + 2u];
  let responseSquares = residualSums[residualSumsOffset + 3u];
  if (!isFiniteValue(residualSquares) || !isFiniteValue(responseResidual) || !isFiniteValue(responseSquares)) {
    fail(select(3u, 1u, !isFiniteValue(workspace[workspaceOffset + W_DELTA])));
    return;
  }
  var delta: array<f32, ${e+1}>;
  var inverseDiagonal: array<f32, ${e+1}>;
  var meanQuadratic = 0.0;
  var productVector: array<f32, ${e+1}>;
  for (var b = 0u; b < Q; b++) {
    productVector[b] = akSums[akSumsOffset + ${z}u + b];
  }
  var productQuadratic = 0.0;
  var diagnostics: array<f32, 6>;
  if (!solveSystem(&delta, &inverseDiagonal, &meanQuadratic, &productVector, &productQuadratic, &diagnostics, true)) {
    fail(1u);
    return;
  }
  let sigmaSquared = residualSquares / n;
  // The published coefficients: the float32 nearest to the solve's delta plus its refinement
  // (the residuals, sigma2 and the statistics are those of the unrounded sum).
  for (var b = 0u; b < Q; b++) {
    delta[b] = workspace[workspaceOffset + W_DELTA + b] + workspace[workspaceOffset + W_CORRECTION + b];
  }
  // Intercept: ybar - mean(Z) delta. Its variance is sigma2 / n plus the delta part.
  var intercept = workspace[workspaceOffset + 2u * K + 1u];
  for (var b = 0u; b < Q; b++) {
    intercept -= regressorMean(b) * delta[b];
  }
  intercept += workspace[workspaceOffset + W_RESIDUAL_OFFSET] + workspace[workspaceOffset + W_CORRECTION_OFFSET];
  let interceptVariance = sigmaSquared * (1.0 / n + meanQuadratic);
  for (var row = 0u; row < Q + 1u; row++) {
    // Rows 0 is the intercept; rows 1..K are the predictors; row K + 1 is rho (delta index K).
    let index = max(row, 1u) - 1u;
    let coefficient = select(delta[index], intercept, row == 0u);
    let variance = select(sigmaSquared * inverseDiagonal[index], interceptVariance, row == 0u);
    let standardError = sqrt(variance);
    let z = coefficient / standardError;
    tableOut[tableOutOffset + row * 4u] = coefficient;
    tableOut[tableOutOffset + row * 4u + 1u] = standardError;
    tableOut[tableOutOffset + row * 4u + 2u] = z;
    tableOut[tableOutOffset + row * 4u + 3u] = erfcValue(abs(z) * 0.70710678);
  }
  // Squared correlation of y and y - u: the response is centered, so Syy = responseSquares.
  let predictedVariance = responseSquares - 2.0 * responseResidual + residualSquares - residualTotal * residualTotal / n;
  let covariance = responseSquares - responseResidual;
  summaryOut[summaryOutOffset] = n;
  summaryOut[summaryOutOffset + 1u] = sigmaSquared;
  summaryOut[summaryOutOffset + 2u] = residualSquares;
  summaryOut[summaryOutOffset + 3u] = covariance * covariance / (responseSquares * predictedVariance);
  // Anselin-Kelejian (1997) as in spreg akTest: Moran's I of u, corrected by the estimation variance.
  let residualLagProduct = akSums[akSumsOffset];
  let rowSumProduct = akSums[akSumsOffset + 1u];
  let weightsSum = akSums[akSumsOffset + 2u];
  let traceT = akSums[akSumsOffset + 3u] + akSums[akSumsOffset + 4u];
  // Moran's I divides by the total weight S0 and is undefined (NaN) when signed weights sum
  // to zero. The statistic n I^2 / phi^2, with phi^2 = (T + 4 a / sigma2) / ((S0 / n)^2 n),
  // does not depend on S0: it is (u'Wu / sigma2)^2 / (T + 4 a / sigma2), formed that way so
  // that a zero total does not turn it into infinity over infinity.
  let moranI = select((n * residualLagProduct) / (weightsSum * residualSquares), getNaN(), weightsSum == 0.0);
  let estimationTerm = rowSumProduct * rowSumProduct / n + productQuadratic;
  let residualLagRatio = residualLagProduct / sigmaSquared;
  let anselinKelejian = residualLagRatio * residualLagRatio / (traceT + 4.0 * estimationTerm / sigmaSquared);
  summaryOut[summaryOutOffset + 4u] = moranI;
  summaryOut[summaryOutOffset + 5u] = anselinKelejian;
  summaryOut[summaryOutOffset + 6u] = erfcValue(sqrt(max(anselinKelejian, 0.0) * 0.5));
  // Conditioning of the second-stage and instrument systems; a warning never changes the status.
  summaryOut[summaryOutOffset + 7u] = diagnostics[0];
  summaryOut[summaryOutOffset + 8u] = diagnostics[1];
  summaryOut[summaryOutOffset + 9u] = diagnostics[2];
  summaryOut[summaryOutOffset + 11u] = diagnostics[3];
  summaryOut[summaryOutOffset + 10u] =
    select(0.0, 1.0, diagnostics[1] > ${g(E)} || diagnostics[3] > ${g(E)});
  summaryOut[summaryOutOffset + 14u] = diagnostics[4];
  summaryOut[summaryOutOffset + 15u] = diagnostics[5];
  // rho is the last delta; admissible when |rho| ||W||_inf < 1 (NaN compares false: flagged).
  let weightsNorm = workspace[workspaceOffset + W_NORM];
  summaryOut[summaryOutOffset + 13u] = weightsNorm;
  summaryOut[summaryOutOffset + 12u] =
    select(1.0, 0.0, abs(delta[K]) * weightsNorm < 1.0);
  statusOut[statusOutOffset] = 0u;
}
`}export{F as n,H as t};