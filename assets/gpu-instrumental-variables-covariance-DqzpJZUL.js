import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./regression-output-dispatches-BS2cuspK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./regression-weights-snapshot-BvDmLWMU.js";import{a,i as o,n as s}from"./regression-weights-completeness-IaNDD53t.js";import{t as c}from"./rounded-difference-wgsl-DgXXQtNj.js";import{D as l,_ as u,f as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as h}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as v,r as y,u as b}from"./wgsl-common-BKrfDSni.js";import{o as x}from"./sorted-segment-sums-CXGMYNg_.js";import{n as S}from"./spatial-regression-solve-BI7Ti-Za.js";import{c as C,i as w,t as T}from"./regression-row-tiles-DVPh92kO.js";import{c as E}from"./spatial-weights-PUAK1p6Y.js";var D=1e-6,O=1e-5;function k(t,n,r){let i=r.method??`HC0`;e(t,[`HC0`,`HC1`,`HC2`,`HC3`,`HAC`,`CLUSTER`].includes(i),`method must be HC0, HC1, HC2, HC3, HAC or CLUSTER`),e(t,i===`HAC`==!!r.kernel,`kernel must be present exactly for method HAC`),e(t,i===`CLUSTER`==!!r.clusters,`clusters must be present exactly for method CLUSTER`),e(t,i===`CLUSTER`==(r.clusterCount!==void 0),`clusterCount must be present exactly for method CLUSTER`),r.clusterCount!==void 0&&u(t,`clusterCount`,r.clusterCount,1,n)}var A=256,j=16;function M(e,t){return t?A+4*(e+2):j}function N(e,t,n,r={}){let i=t+1,a=Math.ceil(e/Math.max(64,Math.ceil(e/4096))),o=r.clusterCount??e,s=Math.ceil(o/Math.max(64,Math.ceil(o/4096))),c=n*(n+1)/2+n*t+t+t+n,l=i**2;return{"covariance workspace":t+n+1+c+l+3,"covariance projection":2*t*n,"covariance score rows":e*i,"covariance row status/contributions/sort scratch":e,"covariance sum partials":a*(t+n+1),"covariance moment partials":a*c,"covariance leverage partials":a,"covariance meat partials":s*(l+ +!!r.kernel),...r.clusterCount?{"cluster scores":o*i,"cluster totals":o,"cluster segment offsets":o+1,"cluster occupied partials":s}:{}}}var P=class{props;id;estimatedCommandNodeCount;constructor(n){this.props=n;let a=r(n,[`id`,`design`,`coefficientCount`,`instruments`,`instrumentCount`,`residuals`,`method`,`clusters`,`clusterCount`,`kernel`,`output`]),c=r(a.output,[`covariance`,`status`]);this.id=a.id??`instrumental-variables-covariance`;let l=c.status&&r(c.status,[`code`]);e(this.id,!!l?.code,`output.status.code is required`),n=Object.freeze({...a,...a.kernel?{kernel:i(a.kernel)}:{},output:Object.freeze({...c,status:l})}),this.props=n;let d=n.output.status.code,h=n.residuals.length;u(this.id,`rows`,h,1,T),u(this.id,`coefficientCount`,n.coefficientCount,1,15),u(this.id,`instrumentCount`,n.instrumentCount,n.coefficientCount,16),k(this.id,h,n),n.kernel&&e(this.id,E(this.id,n.kernel)===h,`kernel row count must equal residuals.length`);for(let t of n.kernel?s(n.kernel):[])f(t,[`uint32`],`${this.id} kernel.status`),e(this.id,t.length>=1,`kernel.status loss flag must hold at least one uint32`);this.estimatedCommandNodeCount=M(n.coefficientCount,!!n.clusters)+(n.kernel&&o(n.kernel)?o(n.kernel)+1:0),p(this.id,this.estimatedCommandNodeCount);for(let[t,r,i,a]of[[`design`,n.design,`float32`,h*n.coefficientCount],[`instruments`,n.instruments,`float32`,h*n.instrumentCount],[`residuals`,n.residuals,`float32`,h],[`output.covariance`,n.output.covariance,`float32`,(n.coefficientCount+1)**2],[`output.status.code`,d,`uint32`,1],...n.clusters?[[`clusters`,n.clusters,`uint32`,h]]:[]])f(r,[i],this.id),e(this.id,r.length===a,`${t} length must equal ${a}`);t(this.id,{covariance:n.output.covariance,status:d},[[`covariance`,`status`]]),m(this.id,[n.output.covariance,d],[n.design,n.instruments,n.residuals,n.clusters,n.kernel?.offsets,n.kernel?.neighbors,n.kernel?.weights,...n.kernel?s(n.kernel):[]])}getCommandNodes(e){let{id:t,props:r}=this,i=r.output.status.code,o=r.residuals.length,f=r.coefficientCount,p=r.instrumentCount,m=f+1;g(e,t,{design:r.design,instruments:r.instruments,residuals:r.residuals,clusters:r.clusters,kernelOffsets:r.kernel?.offsets,kernelNeighbors:r.kernel?.neighbors,kernelWeights:r.kernel?.weights,kernelOverflow:r.kernel?.status?.overflow,kernelCandidateOverflow:r.kernel?.status?.candidateOverflow,...Object.fromEntries((r.kernel?s(r.kernel):[]).map((e,t)=>[`kernel completeness ${t}`,e])),covariance:r.output.covariance,status:i}),h(e.device,t,N(o,f,p,r)),u(t,`rows`,o,1,Math.min(T,d(e.device,4*Math.max(p,m))));let E=w(o),k=p*(p+1)/2+p*f+f,A=k+f+p,j=m**2,M=f+p,P=M+1,F=P+A,I=n(e,`${t}-workspace`,`float32`,F+j+3),L=n(e,`${t}-projection`,`float32`,2*f*p),R=n(e,`${t}-scores`,`float32`,o*m),z=n(e,`${t}-row-status`,`float32`,o),B=r.method===`HC2`||r.method===`HC3`,V=n(e,`${t}-kernel-status`,`uint32`,o),H=r.kernel?n(e,`${t}-smoothed-scores`,`float32`,o*m):void 0,U=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),W=(n,r,i,a,o=``)=>_(e,{id:`${t}-${n}`,operation:`GPUInstrumentalVariablesCovariance`,variant:n,invocationCount:r,bindings:i,declarations:`${y}\n${b}\n${o}`,body:a});l(t,e,[r.design,r.instruments,r.residuals,r.clusters,r.kernel?.offsets,r.kernel?.neighbors,r.kernel?.weights,r.kernel?.status?.overflow,r.kernel?.status?.candidateOverflow,...r.kernel?s(r.kernel):[],r.output.covariance,i]);let G=`${y}\n${b}
fn getColumn(row: u32, column: u32) -> f32 {
  if (column < ${f}u) { return design[designOffset + row * ${f}u + column]; }
  return instruments[instrumentsOffset + row * ${p}u + column - ${f}u];
}`,K=[W(`centering-zero`,1,[U(`workspace`,I,`read_write`)],`workspace[workspaceOffset + ${M}u] = 0.0;`),...C(e,{id:`${t}-sums`,operation:`GPUInstrumentalVariablesCovariance`,variant:`sums`,rowCount:o,layout:E,sumCount:f+p,maximumCount:1,bindings:[U(`design`,r.design),U(`instruments`,r.instruments),U(`centeringZero`,I)],declarations:`${G}
${c}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  for (var column = 0u; column < SUM_COUNT; column++) {
    let value = getColumn(row, column);
    (*terms)[column] += getRoundedDifference(value, getColumn(0u, column), bitcast<u32>(centeringZero[centeringZeroOffset + ${M}u]));
    if (!isFiniteBits(value)) { (*terms)[SUM_COUNT] = 1.0; }
  }
}`,partial:n(e,`${t}-sum-partials`,`float32`,E.tileCount*(M+1)),output:I}),W(`means`,f+p,[U(`design`,r.design),U(`instruments`,r.instruments),U(`workspace`,I,`read_write`)],`var origin = 0.0;
if (index < ${f}u) { origin = design[designOffset + index]; }
else { origin = instruments[instrumentsOffset + index - ${f}u]; }
workspace[workspaceOffset + index] = origin + workspace[workspaceOffset + index] / ${o}.0;`),...C(e,{id:`${t}-moments`,operation:`GPUInstrumentalVariablesCovariance`,variant:`moments`,rowCount:o,layout:E,sumCount:A,bindings:[U(`design`,r.design),U(`instruments`,r.instruments),U(`workspace`,I)],declarations:`${G}
${c}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  var centered: array<f32, ${f+p}>;
  for (var column = 0u; column < ${f+p}u; column++) {
    centered[column] = getRoundedDifference(getColumn(row, column), workspace[workspaceOffset + column], bitcast<u32>(workspace[workspaceOffset + ${M}u]));
  }
  var slot = 0u;
  for (var first = 0u; first < ${p}u; first++) {
    for (var second = first; second < ${p}u; second++) {
      (*terms)[slot] += centered[${f}u + first] * centered[${f}u + second];
      slot++;
    }
  }
  for (var first = 0u; first < ${p}u; first++) {
    for (var column = 0u; column < ${f}u; column++) {
      (*terms)[slot] += centered[${f}u + first] * centered[column];
      slot++;
    }
  }
  for (var column = 0u; column < ${f}u; column++) {
    (*terms)[slot] += centered[column] * centered[column];
    slot++;
  }
  for (var column = 0u; column < ${f+p}u; column++) {
    (*terms)[slot + column] += centered[column];
  }
}`,partial:n(e,`${t}-moment-partials`,`float32`,E.tileCount*A),output:I,outputSlot:P}),W(`projection`,1,[U(`workspace`,I),U(`projection`,L,`read_write`),U(`status`,i,`read_write`,`u32`)],`status[statusOffset] = 0u;
for (var slot = 0u; slot < ${f*p}u; slot++) { projection[projectionOffset + slot] = getNaN(); }
if (${o}u <= ${m}u) { status[statusOffset] = 2u; return; }
var nonfinite = workspace[workspaceOffset + ${M}u] != 0.0;
for (var column = 0u; column < ${f+p}u; column++) { nonfinite = nonfinite || !isFiniteBits(workspace[workspaceOffset + column]); }
if (nonfinite) { status[statusOffset] = 3u; return; }
var instrumentGram: array<f32, ${p*p}>;
var crossGram: array<f32, ${p*f}>;
var designScale: array<f32, ${f}>;
var slot = ${P}u;
var deviation: array<f32, ${f+p}>;
for (var column = 0u; column < ${f+p}u; column++) {
 deviation[column] = workspace[workspaceOffset + ${P+k}u + column];
}
for (var first = 0u; first < ${p}u; first++) { for (var second = first; second < ${p}u; second++) {
 let value = workspace[workspaceOffset + slot]; slot++;
 let corrected = value - deviation[${f}u + first] * (deviation[${f}u + second] / ${o}.0);
 if (first == second && !(corrected > 0.0)) { status[statusOffset] = 1u; return; }
 instrumentGram[first * ${p}u + second] = corrected; instrumentGram[second * ${p}u + first] = corrected;
} }
for (var first = 0u; first < ${p}u; first++) { for (var column = 0u; column < ${f}u; column++) {
 crossGram[first * ${f}u + column] = workspace[workspaceOffset + slot] - deviation[${f}u + first] * (deviation[column] / ${o}.0); slot++;
} }
for (var column = 0u; column < ${f}u; column++) {
 let value = workspace[workspaceOffset + slot]; slot++;
 designScale[column] = value - deviation[column] * (deviation[column] / ${o}.0);
 if (!(designScale[column] > 0.0)) { status[statusOffset] = 1u; return; }
}
var instrumentScale: array<f32, ${p}>;
for (var instrument = 0u; instrument < ${p}u; instrument++) { let diagonal = instrumentGram[instrument * ${p+1}u]; if (!(diagonal > 0.0)) { status[statusOffset] = 1u; return; } instrumentScale[instrument] = inverseSqrt(diagonal); }
for (var column = 0u; column < ${f}u; column++) { if (!(designScale[column] > 0.0)) { status[statusOffset] = 1u; return; } designScale[column] = inverseSqrt(designScale[column]); }
for (var first = 0u; first < ${p}u; first++) { for (var second = 0u; second < ${p}u; second++) { instrumentGram[first * ${p}u + second] *= instrumentScale[first] * instrumentScale[second]; } }
if (!choleskyFactor_${p}(&instrumentGram)) { status[statusOffset] = 1u; return; }
var projected: array<f32, ${p*f}>;
for (var column = 0u; column < ${f}u; column++) {
 var right: array<f32, ${p}>;
 for (var instrument = 0u; instrument < ${p}u; instrument++) { right[instrument] = crossGram[instrument * ${f}u + column] * instrumentScale[instrument] * designScale[column]; }
 choleskySolve_${p}(&instrumentGram, &right);
 for (var instrument = 0u; instrument < ${p}u; instrument++) { projected[instrument * ${f}u + column] = right[instrument];
 projection[projectionOffset + ${f*p}u + column * ${p}u + instrument] = right[instrument] * instrumentScale[instrument] / designScale[column]; }
}
var normal: array<f32, ${f*f}>;
for (var first = 0u; first < ${f}u; first++) { for (var second = 0u; second < ${f}u; second++) {
 var sum = 0.0; for (var instrument = 0u; instrument < ${p}u; instrument++) { sum += crossGram[instrument * ${f}u + first] * instrumentScale[instrument] * designScale[first] * projected[instrument * ${f}u + second]; }
 normal[first * ${f}u + second] = sum;
} }
if (!choleskyFactor_${f}(&normal)) { status[statusOffset] = 1u; return; }
for (var instrument = 0u; instrument < ${p}u; instrument++) { var right: array<f32, ${f}>;
 for (var column = 0u; column < ${f}u; column++) { right[column] = projected[instrument * ${f}u + column]; }
 choleskySolve_${f}(&normal, &right);
 for (var column = 0u; column < ${f}u; column++) { projection[projectionOffset + column * ${p}u + instrument] = right[column] * designScale[column] * instrumentScale[instrument]; }
}`,`${v}\n${S(p)}\n${f===p?``:S(f)}`),W(`scores`,o,[U(`instruments`,r.instruments),U(`workspace`,I),U(`projection`,L),U(`residuals`,r.residuals),U(`scores`,R,`read_write`),U(`rowStatus`,z,`read_write`),...r.clusters?[U(`clusters`,r.clusters,`read`,`u32`)]:[]],`var residual = residuals[residualsOffset + index]; var intercept = 1.0 / ${o}.0;
var influences: array<f32, ${f}>;
var leverage = 1.0 / ${o}.0;
for (var column = 0u; column < ${f}u; column++) { var influence = 0.0;
 var fitted = 0.0;
 for (var instrument = 0u; instrument < ${p}u; instrument++) {
  let centered = (instruments[instrumentsOffset + index * ${p}u + instrument] - workspace[workspaceOffset + ${f}u + instrument]) - workspace[workspaceOffset + ${P+k+f}u + instrument] / ${o}.0;
  influence += projection[projectionOffset + column * ${p}u + instrument] * centered;
  ${B?`fitted += projection[projectionOffset + ${f*p}u + column * ${p}u + instrument] * centered;`:``}
 }
 influences[column] = influence;
 leverage += fitted * influence;
 intercept -= workspace[workspaceOffset + column] * influence;
 intercept -= (workspace[workspaceOffset + ${P+k}u + column] / ${o}.0) * influence;
}
var code = 0.0;
${B?`let denominator = 1.0 - leverage;
if (!isFiniteBits(leverage) || leverage < -${D} || denominator <= ${D}) { code = 5.0; }
residual /= ${r.method===`HC2`?`sqrt(denominator)`:`denominator`};`:``}
${r.clusters?`if (clusters[clustersOffset + index] >= ${r.clusterCount}u) { code = 6.0; }`:``}
rowStatus[rowStatusOffset + index] = code;
for (var column = 0u; column < ${f}u; column++) { scores[scoresOffset + index * ${m}u + column + 1u] = residual * influences[column]; }
scores[scoresOffset + index * ${m}u] = residual * intercept;`)];K.push(...C(e,{id:`${t}-row-status`,operation:`GPUInstrumentalVariablesCovariance`,variant:`row-status`,rowCount:o,layout:E,sumCount:0,maximumCount:1,bindings:[U(`rowStatus`,z)],declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
        (*terms)[0] = max((*terms)[0], rowStatus[rowStatusOffset + row]);
      }`,partial:n(e,`${t}-row-status-partials`,`float32`,E.tileCount),output:I,outputSlot:F+j+1}));let q=R,J=o;if(r.clusters){J=r.clusterCount,q=n(e,`${t}-cluster-scores`,`float32`,J*m);let i=Array.from({length:m+1},(r,i)=>n(e,`${t}-contribution-${i}`,`float32`,o)),a=i.map((r,i)=>n(e,`${t}-cluster-total-${i}`,`float32`,J));for(let e=0;e<=m;e++)K.push(W(`cluster-contribution-${e}`,o,[U(`scores`,R),U(`contribution`,i[e],`read_write`)],`contribution[contributionOffset + index] = ${e===m?`1.0`:`scores[scoresOffset + index * ${m}u + ${e}u]`};`));K.push(...x(e,{id:`${t}-clusters`,operation:`GPUInstrumentalVariablesCovariance`,segmentCount:J,segmentKeys:r.clusters,reductions:i.map((e,t)=>({name:`score-${t}`,contributions:e,output:a[t]}))}));for(let e=0;e<m;e++)K.push(W(`cluster-pack-${e}`,J,[U(`total`,a[e]),U(`scores`,q,`read_write`)],`scores[scoresOffset + index * ${m}u + ${e}u] = total[totalOffset + index];`));let s=w(J);K.push(...C(e,{id:`${t}-occupied-clusters`,operation:`GPUInstrumentalVariablesCovariance`,variant:`occupied-clusters`,rowCount:J,layout:s,sumCount:1,bindings:[U(`counts`,a[m])],declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
          (*terms)[0] += select(0.0, 1.0, counts[countsOffset + row] > 0.0);
        }`,partial:n(e,`${t}-occupied-partials`,`float32`,s.tileCount),output:I,outputSlot:F+j+2}))}if(r.kernel&&H){let n=r.kernel,i=a(e,`${t}-hac`,n);K.push(...i.nodes,W(`validate-kernel`,o,[U(`offsets`,n.offsets,`read`,`u32`),U(`neighbors`,n.neighbors,`read`,`u32`),U(`weights`,n.weights),U(`kernelStatus`,V,`read_write`,`u32`),...i.loss?[U(`incomplete`,i.loss,`read`,`u32`)]:[],...n.status?.overflow?[U(`overflow`,n.status.overflow,`read`,`u32`)]:[],...n.status?.candidateOverflow?[U(`candidateOverflow`,n.status.candidateOverflow,`read`,`u32`)]:[]],`let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u]; var invalid = offsets[offsetsOffset] != 0u || begin > end || end > ${n.neighbors.length}u ${i.loss?`|| incomplete[incompleteOffset] != 0u`:``} ${n.status?.overflow?`|| overflow[overflowOffset] != 0u`:``} ${n.status?.candidateOverflow?`|| candidateOverflow[candidateOverflowOffset] != 0u`:``}; var diagonal = 0.0;
if (!invalid) { for (var slot = begin; slot < end; slot++) {
 let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
 if (neighbor >= ${o}u || !isFiniteBits(weight) || weight < 0.0) { invalid = true; continue; }
 if (neighbor == index) { diagonal += weight; }
 let reverseBegin = offsets[offsetsOffset + neighbor]; let reverseEnd = offsets[offsetsOffset + neighbor + 1u];
 if (reverseBegin > reverseEnd || reverseEnd > ${n.neighbors.length}u) { invalid = true; continue; }
 var reverse = 0.0; var forward = 0.0;
 for (var other = reverseBegin; other < reverseEnd; other++) { if (neighbors[neighborsOffset + other] == index) { reverse += weights[weightsOffset + other]; } }
 for (var other = begin; other < end; other++) { if (neighbors[neighborsOffset + other] == neighbor) { forward += weights[weightsOffset + other]; } }
 invalid = invalid || abs(reverse - forward) > 1e-5 * max(1.0, abs(forward));
} }
invalid = invalid || abs(diagonal - 1.0) > 1e-5;
kernelStatus[kernelStatusOffset + index] = select(0u, 4u, invalid);`),W(`smooth-scores`,o,[U(`scores`,R),U(`offsets`,n.offsets,`read`,`u32`),U(`neighbors`,n.neighbors,`read`,`u32`),U(`weights`,n.weights),U(`smoothed`,H,`read_write`)],`var right: array<f32, ${m}>;
let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
if (begin <= end && end <= ${n.neighbors.length}u) { for (var slot = begin; slot < end; slot++) { let neighbor = neighbors[neighborsOffset + slot]; if (neighbor < ${o}u) {
 let weight = weights[weightsOffset + slot];
 for (var second = 0u; second < ${m}u; second++) { right[second] += weight * scores[scoresOffset + neighbor * ${m}u + second]; } } } }
for (var second = 0u; second < ${m}u; second++) { smoothed[smoothedOffset + index * ${m}u + second] = right[second]; }`))}return K.push(...C(e,{id:`${t}-meat`,operation:`GPUInstrumentalVariablesCovariance`,variant:`meat`,rowCount:J,layout:w(J),sumCount:j,maximumCount:+!!r.kernel,bindings:[U(`scores`,q),...H?[U(`smoothed`,H),U(`kernelStatus`,V,`read`,`u32`)]:[]],declarations:`${b}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  for (var first = 0u; first < ${m}u; first++) {
    let left = scores[scoresOffset + row * ${m}u + first];
    for (var second = 0u; second < ${m}u; second++) {
      (*terms)[first * ${m}u + second] += left * ${H?`smoothed[smoothedOffset`:`scores[scoresOffset`} + row * ${m}u + second];
    }
  }
  ${H?`if (kernelStatus[kernelStatusOffset + row] != 0u) { (*terms)[SUM_COUNT] = 1.0; }`:``}
}`,partial:n(e,`${t}-meat-partials`,`float32`,w(J).tileCount*(j+ +!!r.kernel)),output:I,outputSlot:F}),W(`finish`,1,[U(`workspace`,I),U(`covariance`,r.output.covariance,`read_write`),U(`status`,i,`read_write`,`u32`)],`var code = status[statusOffset];
${r.kernel?`if (workspace[workspaceOffset + ${F+j}u] != 0.0) { code = 4u; }`:``}
if (code == 0u) { code = u32(workspace[workspaceOffset + ${F+j+1}u]); }
${r.clusters?`let groups = workspace[workspaceOffset + ${F+j+2}u];
if (code == 0u && groups < 2.0) { code = 6u; }`:``}
let scale = ${r.method===`HC1`?`${o}.0 / ${Math.max(o-m,1)}.0`:r.clusters?`(groups / max(groups - 1.0, 1.0)) * ${o-1}.0 / ${Math.max(o-m,1)}.0`:`1.0`};
var matrix: array<f32, ${j}>;
var magnitude = 0.0;
for (var first = 0u; first < ${m}u; first++) { for (var second = 0u; second < ${m}u; second++) {
 let value = (0.5 * workspace[workspaceOffset + ${F}u + first * ${m}u + second] + 0.5 * workspace[workspaceOffset + ${F}u + second * ${m}u + first]) * scale;
 matrix[first * ${m}u + second] = value;
 if (code == 0u && !isFiniteBits(value)) { code = 3u; }
 magnitude = max(magnitude, abs(value));
} }
if (code == 0u && magnitude > 0.0) {
 var shifted = matrix;
 for (var first = 0u; first < ${m}u; first++) { for (var second = 0u; second < ${m}u; second++) {
   shifted[first * ${m}u + second] /= magnitude;
 } shifted[first * ${m+1}u] += ${O}; }
 if (!choleskyFactor_${m}(&shifted)) { code = 7u; }
}
for (var slot = 0u; slot < ${j}u; slot++) { covariance[covarianceOffset + slot] = select(getNaN(), matrix[slot], code == 0u); }
status[statusOffset] = code;`,`${v}\n${S(m)}`)),K}};export{k as i,N as n,M as r,P as t};