import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{s as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as a,j as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u,n as d,s as f,t as p}from"./spatial-regression-solve-BI7Ti-Za.js";import{n as m}from"./ordinary-least-squares-statistics-CwGRlKQI.js";import{p as h,r as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./pairwise-sum-wgsl-iErcC5Or.js";import{a as v,i as y,o as b,r as x}from"./regression-row-tiles-DVPh92kO.js";import{t as S}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as ee}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{n as te,t as C}from"./centered-regression-prediction-pXjnms-4.js";import{a as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as T}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{t as E}from"./regression-output-dispatches-BS2cuspK.js";import{t as D}from"./gpu-gather-B0Pk5qPs.js";import{t as O}from"./gpu-transpose-dANiRTAd.js";import{t as k}from"./gpu-reduction-3lRYdrui.js";var A=1e4;function j(n,i,s,c=`ordinary-least-squares-joined-table`){let l=i.matched,u=i.status.complete,d=i.status.candidateOverflow;o(l,[`uint32`],`${c} joinedTable.matched`),a(c,`joinedTable.matched.length`,l.length),o(u,[`uint32`],`${c} joinedTable.status.complete`);for(let[t,n]of[[`complete`,u],[`candidateOverflow`,d]])n&&(t===`candidateOverflow`&&o(n,[`uint32`],`${c} joinedTable.status.${t}`),e(c,n.length===1,`joinedTable.status.${t} length must equal 1; received ${n.length}`));s&&(o(s,[`uint32`],`${c} mask`),e(c,s.length===l.length,`mask length must equal joinedTable.matched.length (${l.length}); received ${s.length}`));for(let t of[l,u,d,s])t&&e(c,t.buffer.graph===n,`joinedTable and mask views must belong to the supplied graph`);let f=t(n,`${c}-training-mask`,`uint32`,l.length);return n.add(r(n,{id:`${c}-training-mask`,operation:`OrdinaryLeastSquaresJoinedTableMask`,variant:`left-order`,invocationCount:l.length,bindings:[{name:`matched`,view:l,type:`u32`,access:`read`},{name:`complete`,view:u,type:`u32`,access:`read`},...d?[{name:`candidateOverflow`,view:d,type:`u32`,access:`read`}]:[],...s?[{name:`mask`,view:s,type:`u32`,access:`read`}]:[],{name:`trainingMask`,view:f,type:`u32`,access:`read_write`}],body:`let usable = complete[completeOffset] != 0u && matched[matchedOffset + index] != 0u${d?` && candidateOverflow[candidateOverflowOffset] == 0u`:``}${s?` && mask[maskOffset + index] != 0u`:``};
  trainingMask[trainingMaskOffset + index] = select(0u, 1u, usable);`})),{mask:f,status:Object.freeze({complete:u,...d?{candidateOverflow:d}:{}})}}function M(n,i,s=`ordinary-least-squares-design`){let c=[...i];a(s,`columns.length`,c.length,1,15);let l=c[0].length;a(s,`columns[0].length`,l),a(s,`rowCount * columns.length`,l*c.length);for(let[t,r]of c.entries())o(r,[`float32`],`${s} columns[${t}]`),e(s,r.length===l,`columns[${t}].length must equal ${l}; received ${r.length}`),e(s,r.buffer.graph===n,`columns[${t}] must belong to the supplied graph`);if(c.length===1)return c[0];let u=t(n,`${s}-columns`,`float32`,l*c.length),d=t(n,`${s}-rows`,`float32`,l*c.length),f=t(n,`${s}-row-indices`,`uint32`,l);n.add(r(n,{id:`${s}-row-indices`,operation:`OrdinaryLeastSquaresDesign`,variant:`observation-rows`,invocationCount:l,bindings:[{name:`rows`,view:f,type:`u32`,access:`read_write`}],body:`rows[rowsOffset + index] = index;`}));for(let[e,t]of c.entries())n.add(new D({id:`${s}-column-${e}`,source:t,indices:f,output:n.createDataView(u.buffer,{format:`float32`,length:l,byteOffset:e*l*4})}));return n.add(new O({id:`${s}-transpose`,input:u,output:d,rows:c.length,columns:l})),d}var N=`
fn getOLSResponseExponent(magnitude: u32) -> i32 {
  if (magnitude == 0u) { return 0; }
  var exponent = i32(magnitude >> 23u) - 127;
  if ((magnitude >> 23u) == 0u) { exponent = -126 - i32(countLeadingZeros(magnitude) - 8u); }
  // Keep ordinary response units unchanged; normalize extreme units before any differences.
  return select(exponent, 0, exponent >= -32 && exponent <= 32);
}
fn scaleOLSResponse(value: f32, power: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  let sign = bits & 0x80000000u;
  if (magnitude == 0u || magnitude >= 0x7f800000u || power == 0) { return bitcast<f32>(bits); }
  var exponent = i32(magnitude >> 23u);
  var significand = (magnitude & 0x007fffffu) | 0x00800000u;
  if (exponent == 0) {
    let shift = countLeadingZeros(magnitude) - 8u;
    significand = magnitude << shift;
    exponent = 1 - i32(shift);
  }
  exponent += power;
  if (exponent >= 255) { return bitcast<f32>(sign | 0x7f800000u); }
  if (exponent > 0) { return bitcast<f32>(sign | (u32(exponent) << 23u) | (significand & 0x007fffffu)); }
  let shift = u32(1 - exponent);
  if (shift > 24u) { return bitcast<f32>(sign); }
  var rounded = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let halfway = 1u << (shift - 1u);
  if (remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)) { rounded += 1u; }
  return bitcast<f32>(sign | rounded);
}
`;function ne(e,n){let i=n.id??`ordinary-least-squares`,a=t(e,`${i}-response-magnitudes`,`uint32`,n.response.length),o=t(e,`${i}-response-maximum`,`uint32`,1),s=t(e,`${i}-response-normalized`,`float32`,n.response.length);return{response:s,maximum:o,nodes:[r(e,{id:`${i}-response-magnitudes`,operation:`GPUOrdinaryLeastSquares`,variant:`response-magnitudes`,invocationCount:n.response.length,bindings:[{name:`response`,view:n.response,type:`f32`,access:`read`},{name:`design`,view:n.predictors,type:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],{name:`magnitudes`,view:a,type:`u32`,access:`read_write`}],body:`magnitudes[magnitudesOffset + index] = 0u;
  ${n.mask?`if (mask[maskOffset + index] == 0u) { return; }`:``}
  for (var column = 0u; column < ${n.predictorCount}u; column++) {
    if ((bitcast<u32>(design[designOffset + index * ${n.predictorCount}u + column]) & 0x7fffffffu) >= 0x7f800000u) { return; }
  }
  let magnitude = bitcast<u32>(response[responseOffset + index]) & 0x7fffffffu;
  if (magnitude < 0x7f800000u) { magnitudes[magnitudesOffset + index] = magnitude; }`}),...new k({id:`${i}-response-maximum`,input:a,output:o,operation:`max`}).getCommandNodes(e),r(e,{id:`${i}-response-normalize`,operation:`GPUOrdinaryLeastSquares`,variant:`response-normalize`,invocationCount:n.response.length,bindings:[{name:`source`,view:n.response,type:`f32`,access:`read`},{name:`maximum`,view:o,type:`u32`,access:`read`},{name:`response`,view:s,type:`f32`,access:`read_write`}],declarations:N,body:`response[responseOffset + index] = scaleOLSResponse(source[sourceOffset + index], -getOLSResponseExponent(maximum[maximumOffset]));`})]}}function re(e,t,n){let i=t.id??`ordinary-least-squares`,a=t.output,o=[a.residuals,a.fitted,a.predictions].filter(e=>!!e),s=[];return o.length&&s.push(r(e,{id:`${i}-response-restore-rows`,operation:`GPUOrdinaryLeastSquares`,variant:`response-restore-rows`,invocationCount:t.response.length,bindings:[{name:`maximum`,view:n,type:`u32`,access:`read`},...o.map((e,t)=>({name:`values${t}`,view:e,type:`f32`,access:`read_write`}))],declarations:N,body:`let exponent = getOLSResponseExponent(maximum[maximumOffset]);
  ${o.map((e,t)=>`values${t}[values${t}Offset + index] = scaleOLSResponse(values${t}[values${t}Offset + index], exponent);`).join(`
  `)}`})),s.push(r(e,{id:`${i}-response-restore-report`,operation:`GPUOrdinaryLeastSquares`,variant:`response-restore-report`,invocationCount:Math.max(3,t.predictorCount+1),bindings:[{name:`maximum`,view:n,type:`u32`,access:`read`},{name:`coefficients`,view:a.coefficients,type:`f32`,access:`read_write`},{name:`errors`,view:a.standardErrors,type:`f32`,access:`read_write`},{name:`summary`,view:a.summary,type:`f32`,access:`read_write`}],declarations:N,body:`let exponent = getOLSResponseExponent(maximum[maximumOffset]);
  if (index < ${t.predictorCount+1}u) {
    coefficients[coefficientsOffset + index] = scaleOLSResponse(coefficients[coefficientsOffset + index], exponent);
    errors[errorsOffset + index] = scaleOLSResponse(errors[errorsOffset + index], exponent);
  }
  if (index < 3u) {
    let slots = array<u32, 3>(3u, 11u, 12u);
    let slot = summaryOffset + slots[index];
    summary[slot] = scaleOLSResponse(summary[slot], 2 * exponent);
  }`})),s}var P=`GPUOrdinaryLeastSquares`,F=64,ie=class r{id;props;rowCount;tileRowCount;tileCount;estimatedCommandNodeCount;static createDesign=M;static addJoinedTableFit(t,i,o){let s=new r(i).props,c={matched:o.matched,status:n(o.status,[`complete`,`candidateOverflow`])};a(s.id??`ordinary-least-squares`,`joinedTable.matched.length`,c.matched.length,s.response.length,s.response.length);for(let n of[s.predictors,s.response,s.mask,s.parameters,s.output.coefficients,s.output.standardErrors,s.output.tStatistics,s.output.summary,s.output.status.code,s.output.residuals,s.output.fitted,s.output.predictions,c.matched,c.status.complete,c.status.candidateOverflow])n&&e(s.id??`ordinary-least-squares`,n.buffer.graph===t,`joined fit input and output views must belong to the supplied graph`);w(t,s.id??`ordinary-least-squares`,{predictors:s.predictors,response:s.response,mask:s.mask,parameters:s.parameters,coefficients:s.output.coefficients,standardErrors:s.output.standardErrors,tStatistics:s.output.tStatistics,summary:s.output.summary,code:s.output.status.code,residuals:s.output.residuals,fitted:s.output.fitted,predictions:s.output.predictions,joinedMatched:c.matched,joinedComplete:c.status.complete,joinedCandidateOverflow:c.status.candidateOverflow}),T(t.device,s.id??`ordinary-least-squares`,L(s.response.length,s.predictorCount,s.tileRowCount));let l=j(t,c,s.mask,`${s.id??`ordinary-least-squares`}-join`),u=new r({...s,mask:l.mask});return t.add(u),{fit:u,mask:l.mask,status:l.status}}constructor(e){let t=n(e,[`id`,`predictors`,`response`,`mask`,`parameters`,`predictorCount`,`tileRowCount`,`output`]),r=n(t.output,[`status`,`coefficients`,`standardErrors`,`tStatistics`,`summary`,`residuals`,`fitted`,`predictions`]);e=Object.freeze({...t,output:Object.freeze({...r,status:n(r.status,[`code`])})}),this.id=e.id??`ordinary-least-squares`;let i=this.id,{output:l}=e,u=f(i,e.predictors.length,e.response.length,e.predictorCount,15);this.props=Object.freeze({...e,predictorCount:u}),o(e.predictors,[`float32`],`${i} predictors`),o(e.response,[`float32`],`${i} response`);let d=e.response.length;if(d<1)throw Error(`${i} needs at least one row`);if(e.predictors.length!==d*u)throw Error(`${i} predictors length must equal response length * predictorCount`);if(e.mask&&(o(e.mask,[`uint32`],`${i} mask`),e.mask.length!==d))throw Error(`${i} mask length must equal response length`);if(e.parameters&&(o(e.parameters,[`float32`],`${i} parameters`),e.parameters.length<1))throw Error(`${i} parameters must hold 1 float32 value`);let p=u+1;for(let e of[`coefficients`,`standardErrors`,`tStatistics`])if(o(l[e],[`float32`],`${i} output.${e}`),l[e].length<p)throw Error(`${i} output.${e} must hold predictorCount + 1 rows`);if(o(l.summary,[`float32`],`${i} output.summary`),l.summary.length<22)throw Error(`${i} output.summary must hold 22 float32 values`);if(o(l.status.code,[`uint32`],`${i} output.status.code`),l.status.code.length<1)throw Error(`${i} output.status.code must hold one uint32 row`);for(let e of[`residuals`,`fitted`,`predictions`]){let t=l[e];if(t&&(o(t,[`float32`],`${i} output.${e}`),t.length<d))throw Error(`${i} output.${e} must hold one row per input row`)}e.tileRowCount!==void 0&&a(i,`tileRowCount`,e.tileRowCount),this.rowCount=d;let m=y(d,e.tileRowCount);this.tileRowCount=m.tileRowCount,this.tileCount=m.tileCount,this.estimatedCommandNodeCount=20+(this.tileCount>4096?10:0)+Math.max(1,Math.ceil(Math.log(d)/Math.log(256)))+4+(l.residuals||l.fitted||l.predictions?1:0),s(this.id,this.estimatedCommandNodeCount),E(i,{coefficients:l.coefficients,standardErrors:l.standardErrors,tStatistics:l.tStatistics,summary:l.summary,code:l.status.code,residuals:l.residuals,fitted:l.fitted,predictions:l.predictions},[[`coefficients`,`standardErrors`,`tStatistics`,`summary`,`code`],[`residuals`,`fitted`,`predictions`]]),c(i,[l.coefficients,l.standardErrors,l.tStatistics,l.summary,l.status.code,l.residuals,l.fitted,l.predictions],[e.predictors,e.response,e.mask,e.parameters])}getCommandNodes(e,n=!1){let{props:r,id:i,rowCount:a,tileRowCount:o,tileCount:s}=this,{output:c,predictorCount:l}=r,f=n&&l===1&&!r.parameters;w(e,i,{predictors:r.predictors,response:r.response,mask:r.mask,parameters:r.parameters,coefficients:c.coefficients,standardErrors:c.standardErrors,tStatistics:c.tStatistics,summary:c.summary,code:c.status.code,residuals:c.residuals,fitted:c.fitted,predictions:c.predictions}),T(e.device,i,L(a,l,o));let m=l,h=R(m),g=(n,r)=>t(e,`${i}-${n}`,`uint32`,r),y=(n,r)=>t(e,`${i}-${n}`,`float32`,r),b=c.residuals??y(`residuals`,a),x=y(`squared-residuals`,a),S=ne(e,r),C=[...S.nodes],E={id:i,operation:P,predictors:r.predictors,mask:r.mask,rowCount:a,k:m,tileRowCount:o,tileCount:s},D=g(`workspace`,h.length);C.push(...U(e,{...E,prefix:i,response:S.response,workspace:D,partialMeans:g(`partial-means`,s*z(m)),partialMoments:g(`partial-moments`,s*(h.momentCount+m+1))})),C.push($(e,{id:`${i}-solve`,variant:`solve`,bindings:[...r.parameters?[Y(`params`,r.parameters,`f32`)]:[],Q(D)],invocationCount:1,declarations:`${V(h,!0)}
${d(m)}${f?`\n${ee}`:``}`,body:G(m,!!r.parameters,f)})),C.push($(e,{id:`${i}-residuals`,variant:`residuals`,bindings:[Y(`design`,r.predictors,`f32`),Y(`response`,S.response,`f32`),...r.mask?[Y(`rowMask`,r.mask,`u32`)]:[],Z(D),X(`residualOut`,b,`f32`),...c.fitted?[X(`fittedOut`,c.fitted,`f32`)]:[],...c.predictions?[X(`predictionOut`,c.predictions,`f32`)]:[],X(`squaredOut`,x,`f32`)],invocationCount:a,declarations:`${V(h,!1)}
${H(a,m,o,!!r.mask)}`,body:`let nan = getNaN();
  residualOut[residualOutOffset + index] = nan;
  ${c.fitted?`fittedOut[fittedOutOffset + index] = nan;`:``}
  ${c.predictions?`predictionOut[predictionOutOffset + index] = nan;`:``}
  squaredOut[squaredOutOffset + index] = nan;
  if (ws[wsOffset + W_STATUS] != 0u) {
    return;
  }
  for (var column = 0u; column < K; column++) {
    if (!isFiniteValue(design[designOffset + index * K + column])) { return; }
  }
  // Each x - xbar is rounded as written, as in the moment pass: a compiler that regrouped the sum
  // into sum(b x) - sum(b xbar) would round every fitted value to a float32 step of b x.
  ${te({predictorCount:m,predictor:`design[designOffset + index * K + column]`,mean:`wsGet(W_MEANS + column)`,slope:`wsGet(W_SLOPES + column)`,runtimeZero:`ws[wsOffset + W_RUNTIME_ZERO]`})}
  let fit = centeredContribution;
  let meanResponse = wsGet(W_MEANS + K);
  // The stored means are float32: W_RESIDUAL_OFFSET is what they miss of the true means, carried
  // through the fit, so the residuals sum to zero as least squares with an intercept requires.
  let offset = wsGet(W_RESIDUAL_OFFSET);
  ${c.predictions?`predictionOut[predictionOutOffset + index] = getCenteredRegressionPrediction(meanResponse, fit, offset, ws[wsOffset + W_RUNTIME_ZERO]);`:``}
  if (!isRowValid(index)) { return; }
  // getRoundedDifference: without it the shader compiler of the test GPU adds the offset to the
  // mean first, where it is lost below the float32 step of the mean.
  let centeredResponse = getRoundedDifference(response[responseOffset + index], meanResponse, ws[wsOffset + W_RUNTIME_ZERO]);
  let residual = (centeredResponse - fit) - offset;
  residualOut[residualOutOffset + index] = residual;
  ${c.fitted?`fittedOut[fittedOutOffset + index] = getCenteredRegressionPrediction(meanResponse, fit, offset, ws[wsOffset + W_RUNTIME_ZERO]);`:``}
  squaredOut[squaredOutOffset + index] = residual * residual;`}));let O=y(`partial-residuals`,s*I);C.push($(e,{id:`${i}-residual-tiles`,variant:`residual-tiles`,workgroupSize:F,bindings:[Y(`residualIn`,b,`f32`),X(`partial`,O,`f32`)],invocationCount:s,declarations:`const ROW_COUNT: u32 = ${a}u;
const TILE_ROWS: u32 = ${o}u;
${B}`,body:`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sumSquares = 0.0;
  var maximumResidual = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    let e = residualIn[residualInOffset + row];
    if (!isFiniteValue(e)) {
      continue;
    }
    let e2 = e * e;
    sumSquares = sumSquares + e2;
    maximumResidual = max(maximumResidual, abs(e));
  }
  let base = partialOffset + index * ${I}u;
  partial[base] = sumSquares;
  partial[base + 1u] = maximumResidual;
  partial[base + 2u] = 0.0;`})),C.push(...v(e,{id:`${i}-residual-merge`,operation:P,variant:`residual-merge`,bindings:[Y(`partial`,O,`f32`),Q(D)],invocationCount:I,declarations:`${V(h,!0)}
const TILE_COUNT: u32 = ${s}u;`,body:`if (index == 1u) {
    var largest = 0.0;
    for (var tile = 0u; tile < TILE_COUNT; tile++) {
      largest = max(largest, partial[partialOffset + tile * ${I}u + 1u]);
    }
    wsSet(W_RESIDUAL_SCALE, largest);
    return;
  }
  ${_({count:`TILE_COUNT`,term:`partial[partialOffset + sumItem * ${I}u + index]`})}
  wsSet(W_RESIDUAL_SUMS + index, sum);`},{tileCount:s,partials:[{name:`partial`,termCount:I,maxima:{1:0}}]})),C.push($(e,{id:`${i}-standardized-residual-tiles`,variant:`standardized-residual-tiles`,workgroupSize:F,invocationCount:s,bindings:[Y(`residualIn`,b,`f32`),Z(D),X(`partial`,O,`f32`),X(`squaredOut`,x,`f32`)],declarations:`${V(h,!1)}
const ROW_COUNT:u32=${a}u;
const TILE_ROWS:u32=${o}u;`,body:`let scale=wsGet(W_RESIDUAL_SCALE);
  var sumSquares=0.0;var sumCubes=0.0;var sumFourth=0.0;
  let firstRow=index*TILE_ROWS;let lastRow=min(firstRow+TILE_ROWS,ROW_COUNT);
  for(var row=firstRow;row<lastRow;row++) {
    let residual=residualIn[residualInOffset+row];
    squaredOut[squaredOutOffset+row]=getNaN();
    if(!isFiniteValue(residual)){continue;}
    var standardized=0.0;
    if(scale>0.0){standardized=residual/scale;}
    let squared=standardized*standardized;
    // Center e²/scale² at one before storing it. Direct squaring near one discards the
    // differences that the auxiliary regression needs (and can reverse the KB decision).
    var auxiliary=0.0;
    if(scale>0.0){
      let difference=getRoundedDifference(abs(residual),scale,ws[wsOffset+W_RUNTIME_ZERO]);
      auxiliary=(difference/scale)*(abs(standardized)+1.0);
    }
    squaredOut[squaredOutOffset+row]=auxiliary;
    sumSquares+=squared;sumCubes+=squared*standardized;sumFourth+=squared*squared;
  }
  let base=partialOffset+index*${I}u;
  partial[base]=sumSquares;partial[base+1u]=sumCubes;partial[base+2u]=sumFourth;`})),C.push(...v(e,{id:`${i}-standardized-residual-merge`,operation:P,variant:`standardized-residual-merge`,bindings:[Y(`partial`,O,`f32`),Q(D)],invocationCount:I,declarations:`${V(h,!0)}\nconst TILE_COUNT: u32 = ${s}u;`,body:`${_({count:`TILE_COUNT`,term:`partial[partialOffset+sumItem*${I}u+index]`})}
  wsSet(W_STANDARDIZED_SUMS+index,sum);`},{tileCount:s,partials:[{name:`partial`,termCount:I}]})),C.push($(e,{id:`${i}-finish`,variant:`finish`,bindings:[Z(D),X(`coefficientsOut`,c.coefficients,`f32`),X(`standardErrorsOut`,c.standardErrors,`f32`),X(`tStatisticsOut`,c.tStatistics,`f32`),X(`summaryOut`,c.summary,`f32`),X(`statusOut`,c.status.code,`u32`)],invocationCount:1,declarations:`${V(h,!1)}
${d(m)}
${u(m)}
${p(m)}`,body:K(m)})),C.push($(e,{id:`${i}-scaled-likelihood`,variant:`scaled-likelihood`,invocationCount:3,bindings:[Z(D),Y(`responseMaximum`,S.maximum,`u32`),X(`summaryOut`,c.summary,`f32`)],declarations:`${V(h,!1)}\n${N}`,body:`if (ws[wsOffset + W_STATUS] != 0u) { return; }
  let n = f32(ws[wsOffset + W_COUNT]);
  let scale = wsGet(W_RESIDUAL_SCALE);
  var logVariance = log(1.17549435e-38);
  if ((bitcast<u32>(scale) & 0x7fffffffu) != 0u) {
    logVariance = log(wsGet(W_STANDARDIZED_SUMS) / n) + 2.0 * log(scale) +
      1.3862943611198906 * f32(getOLSResponseExponent(responseMaximum[responseMaximumOffset]));
  }
  let likelihood = -0.5 * n * (1.8378770664093453 + logVariance + 1.0);
  var value = likelihood;
  if (index == 1u) { value = 2.0 * ${m+1}.0 - 2.0 * likelihood; }
  if (index == 2u) { value = ${m+1}.0 * log(n) - 2.0 * likelihood; }
  summaryOut[summaryOutOffset + 4u + index] = value;`}));let k=g(`bp-workspace`,h.length);return C.push(...U(e,{...E,prefix:`${i}-bp`,response:x,workspace:k,partialMeans:g(`bp-partial-means`,s*z(m)),partialMoments:g(`bp-partial-moments`,s*(h.momentCount+m+1))})),C.push($(e,{id:`${i}-bp-solve`,variant:`solve`,bindings:[Q(k)],invocationCount:1,declarations:`${V(h,!0)}
${d(m)}`,body:G(m,!1,!1)})),C.push($(e,{id:`${i}-bp-finish`,variant:`breusch-pagan`,bindings:[Z(k),Y(`mainWs`,D,`u32`),X(`summaryOut`,c.summary,`f32`)],invocationCount:1,declarations:`${V(h,!1)}
${q(m)}`,body:J(m)})),C.push(...re(e,r,S.maximum)),C}},I=3;function L(e,t,n=Math.max(64,Math.ceil(e/4096))){let r=R(t),i=Math.ceil(e/n);return{"OLS residuals/squared residuals":e,"OLS normalized response/magnitude scratch":e,"OLS workspace":r.length,"OLS mean partials":i*z(t),"OLS moment partials":i*(r.momentCount+t+1),"OLS residual partials":i*I,"OLS mean metadata groups":b(i,2),"OLS merge groups":b(i,r.momentCount+t+1)}}function R(e){let t=e+1,n=t*(t+1)/2,r=0+t,i=r+1,a=i+1,o=a+1,s=o+I,c=s+e,l=c+e,u=l+e*e,d=u+n,f=d+t,p=f+2,m=p+1;return{momentCount:n,means:0,count:r,status:i,lambda:a,residualSums:o,scale:s,slopes:c,factor:l,moments:u,deviationSums:d,residualOffset:f,residualScale:p,standardizedSums:m,runtimeZero:f+1,length:m+I}}function z(e){return 2*(e+1)+2}var B=`
${g}

${h}
`;function V(e,t){let n=e.slopes-e.scale;return`
const K: u32 = ${n}u;
const D: u32 = ${n+1}u;
const KK: u32 = ${n*n}u;
const W_MEANS: u32 = ${e.means}u;
const W_COUNT: u32 = ${e.count}u;
const W_STATUS: u32 = ${e.status}u;
const W_LAMBDA: u32 = ${e.lambda}u;
const W_RESIDUAL_SUMS: u32 = ${e.residualSums}u;
const W_RESIDUAL_SCALE: u32 = ${e.residualScale}u;
const W_STANDARDIZED_SUMS: u32 = ${e.standardizedSums}u;
const W_SCALE: u32 = ${e.scale}u;
const W_SLOPES: u32 = ${e.slopes}u;
const W_FACTOR: u32 = ${e.factor}u;
const W_MOMENTS: u32 = ${e.moments}u;
const W_DEVIATION_SUMS: u32 = ${e.deviationSums}u;
const W_RESIDUAL_OFFSET: u32 = ${e.residualOffset}u;
const W_RUNTIME_ZERO: u32 = ${e.runtimeZero}u;
${S}
${C}
${B}
fn wsGet(slot: u32) -> f32 {
  return bitcast<f32>(ws[wsOffset + slot]);
}
${t?`fn wsSet(slot: u32, value: f32) {
  ws[wsOffset + slot] = bitcast<u32>(value);
}`:``}
// The stored float32 mean of column c misses the true mean by getMeanCorrection(c), which is
// exact to the rounding of a sum of small deviations.
fn getMeanCorrection(column: u32) -> f32 {
  return getRoundedDifference(wsGet(W_DEVIATION_SUMS + column) / max(f32(ws[wsOffset + W_COUNT]), 1.0), 0.0, ws[wsOffset + W_RUNTIME_ZERO]);
}
// Cross-product about the true means: the sum about the stored means less n times the product of
// the two mean corrections.
fn momentAt(first: u32, second: u32) -> f32 {
  let lo = min(first, second);
  let hi = max(first, second);
  return wsGet(W_MOMENTS + lo * (2u * D - lo + 1u) / 2u + (hi - lo))
    - wsGet(W_DEVIATION_SUMS + first) * getMeanCorrection(second);
}
`}function H(e,t,n,r){return`
const ROW_COUNT: u32 = ${e}u;
const TILE_ROWS: u32 = ${n}u;
const ROW_K: u32 = ${t}u;

fn isRowValid(row: u32) -> bool {
  ${r?`if (rowMask[rowMaskOffset + row] == 0u) {
    return false;
  }`:``}
  if (!isFiniteValue(response[responseOffset + row])) {
    return false;
  }
  for (var j = 0u; j < ROW_K; j++) {
    if (!isFiniteValue(design[designOffset + row * ROW_K + j])) {
      return false;
    }
  }
  return true;
}
`}function U(e,t){let{prefix:n,k:r,rowCount:i,tileRowCount:a,tileCount:o,workspace:s}=t,c=r+1,l=R(r),u=l.momentCount,d=z(r),f=!!t.mask,p=[Y(`design`,t.predictors,`f32`),Y(`response`,t.response,`f32`),...t.mask?[Y(`rowMask`,t.mask,`u32`)]:[]],m=`${V(l,!1)}
${H(i,r,a,f)}`,h=`${V(l,!0)}
const TILE_COUNT: u32 = ${o}u;`,g=e=>`${_({count:`TILE_COUNT`,term:`bitcast<f32>(partial[partialOffset + sumItem * ${e} + index])`})}`,y=[$(e,{id:`${n}-means-origins`,variant:`means-origins`,workgroupSize:F,bindings:[...p,X(`partial`,t.partialMeans,`u32`)],invocationCount:o,declarations:`${B}\n${H(i,r,a,f)}`,body:`let base = partialOffset + index * ${d}u;
  for (var column = 0u; column < ${c}u; column++) { partial[base + column] = bitcast<u32>(0.0); }
  // Separate dispatch: later difference bit casts read a zero the compiler cannot know.
  partial[base + ${2*c+1}u] = 0u;
  let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  for (var row = firstRow; row < lastRow; row++) {
    if (!isRowValid(row)) { continue; }
    for (var column = 0u; column < ROW_K; column++) {
      partial[base + column] = bitcast<u32>(design[designOffset + row * ROW_K + column]);
    }
    partial[base + ROW_K] = bitcast<u32>(response[responseOffset + row]);
    break;
  }`}),$(e,{id:`${n}-means-tiles`,variant:`means-tiles`,workgroupSize:F,bindings:[...p,X(`partial`,t.partialMeans,`u32`)],invocationCount:o,declarations:`${B}\n${S}
${H(i,r,a,f)}`,body:`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  let base = partialOffset + index * ${d}u;
  let runtimeZero = partial[base + ${2*c+1}u];
  var sums: array<f32, ${c}>;
  var count = 0u;
  for (var row = firstRow; row < lastRow; row++) {
    if (!isRowValid(row)) {
      continue;
    }
    count = count + 1u;
    for (var j = 0u; j < ROW_K; j++) {
      sums[j] += getRoundedDifference(design[designOffset + row * ROW_K + j], bitcast<f32>(partial[base + j]), runtimeZero);
    }
    sums[ROW_K] += getRoundedDifference(response[responseOffset + row], bitcast<f32>(partial[base + ROW_K]), runtimeZero);
  }
  for (var column = 0u; column < ${c}u; column++) {
    partial[base + ${c}u + column] = bitcast<u32>(sums[column]);
  }
  partial[base + ${2*c}u] = count;`}),$(e,{id:`${n}-means-merge`,variant:`means-merge`,bindings:[Y(`partial`,t.partialMeans,`u32`),Q(s)],invocationCount:c,declarations:h,body:`var rows = 0u;
  var referenceTile = 0u;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    let tileRows = partial[partialOffset + tile * ${d}u + ${2*c}u];
    if (rows == 0u && tileRows > 0u) { referenceTile = tile; }
    rows += tileRows;
  }
  let origin = bitcast<f32>(partial[partialOffset + referenceTile * ${d}u + index]);
  let runtimeZero = partial[partialOffset + ${2*c+1}u];
  ${_({count:`TILE_COUNT`,setup:`let base = partialOffset + sumItem * ${d}u;
    let tileRows = partial[base + ${2*c}u];
    var contribution = 0.0;
    if (tileRows > 0u) {
      let shift = getRoundedDifference(bitcast<f32>(partial[base + index]), origin, runtimeZero);
      contribution = bitcast<f32>(partial[base + ${c}u + index]) + shift * f32(tileRows);
    }`,term:`contribution`})}
  wsSet(W_MEANS + index, select(0.0, origin + sum / max(f32(rows), 1.0), rows > 0u));
  if (index == 0u) {
    ws[wsOffset + W_COUNT] = rows;
    // A zero the compiler cannot see: the runtime zero of getRoundedDifference.
    ws[wsOffset + W_RUNTIME_ZERO] = 0u;
  }`}),$(e,{id:`${n}-moments-tiles`,variant:`moments-tiles`,workgroupSize:F,bindings:[...p,Z(s),X(`partial`,t.partialMoments,`u32`)],invocationCount:o,declarations:m,body:`var means: array<f32, ${c}>;
  for (var column = 0u; column < D; column++) {
    means[column] = wsGet(W_MEANS + column);
  }
  let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  // Each deviation is rounded as written (getRoundedDifference): the shader compiler of the test
  // GPU otherwise sums the raw values of a tile and subtracts the mean once, which loses the
  // deviation sums to the float32 step of a tile total.
  let runtimeZero = ws[wsOffset + W_RUNTIME_ZERO];
  var accumulator: array<f32, ${u+c}>;
  var centered: array<f32, ${c}>;
  for (var row = firstRow; row < lastRow; row++) {
    if (!isRowValid(row)) {
      continue;
    }
    for (var j = 0u; j < ROW_K; j++) {
      centered[j] = getRoundedDifference(design[designOffset + row * ROW_K + j], means[j], runtimeZero);
    }
    centered[ROW_K] = getRoundedDifference(response[responseOffset + row], means[ROW_K], runtimeZero);
    var slot = 0u;
    for (var first = 0u; first < D; first++) {
      for (var second = first; second < D; second++) {
        accumulator[slot] = accumulator[slot] + centered[first] * centered[second];
        slot = slot + 1u;
      }
    }
    // The deviations from the stored float32 means do not sum to zero: their sums give the part
    // of each true mean that float32 cannot hold.
    for (var column = 0u; column < D; column++) {
      accumulator[${u}u + column] = accumulator[${u}u + column] + centered[column];
    }
  }
  for (var slot = 0u; slot < ${u+c}u; slot++) {
    partial[partialOffset + index * ${u+c}u + slot] = bitcast<u32>(accumulator[slot]);
  }`}),$(e,{id:`${n}-moments-merge`,variant:`moments-merge`,bindings:[Y(`partial`,t.partialMoments,`u32`),Q(s)],invocationCount:u+c,declarations:h,body:`${g(`${u+c}u`)}
  wsSet(W_MOMENTS + index, sum);`})];return o<=4096?y:y.flatMap(r=>r.id===`${n}-means-merge`?W(e,t):r.id===`${n}-moments-merge`?v(e,{id:r.id,operation:P,variant:`moments-merge`,bindings:[Y(`partial`,t.partialMoments,`u32`),Q(s)],invocationCount:u+c,declarations:h,body:`${g(`${u+c}u`)}\nwsSet(W_MOMENTS + index, sum);`},{tileCount:o,partials:[{name:`partial`,termCount:u+c,bitcastSource:!0}]}):[r])}function W(e,n){let{prefix:r,k:i,tileCount:a,workspace:o,partialMeans:s}=n,c=i+1,l=z(i),u=Math.ceil(a/x),d=t(e,`${r}-mean-group-metadata`,`uint32`,u*2),f=t(e,`${r}-mean-group-sums`,`float32`,u*c),p=V(R(i),!0);return[$(e,{id:`${r}-means-metadata`,variant:`means-metadata`,invocationCount:u,bindings:[Y(`source`,s,`u32`),X(`metadata`,d,`u32`)],body:`let firstTile = index * 4096u;
  let lastTile = min(firstTile + 4096u, ${a}u);
  var rows = 0u; var referenceTile = firstTile;
  for (var tile = firstTile; tile < lastTile; tile++) {
    let count = source[sourceOffset + tile * ${l}u + ${2*c}u];
    if (rows == 0u && count > 0u) { referenceTile = tile; }
    rows += count;
  }
  metadata[metadataOffset + index * 2u] = rows;
  metadata[metadataOffset + index * 2u + 1u] = referenceTile;`}),$(e,{id:`${r}-means-reference`,variant:`means-reference`,invocationCount:c,bindings:[Y(`source`,s,`u32`),Y(`metadata`,d,`u32`),Q(o)],declarations:p,body:`var rows = 0u; var referenceTile = 0u;
  for (var group = 0u; group < ${u}u; group++) {
    let count = metadata[metadataOffset + group * 2u];
    if (rows == 0u && count > 0u) { referenceTile = metadata[metadataOffset + group * 2u + 1u]; }
    rows += count;
  }
  wsSet(W_MEANS + index, bitcast<f32>(source[sourceOffset + referenceTile * ${l}u + index]));
  if (index == 0u) { ws[wsOffset + W_COUNT] = rows; ws[wsOffset + W_RUNTIME_ZERO] = 0u; }`}),$(e,{id:`${r}-means-groups`,variant:`means-groups`,invocationCount:u*c,bindings:[Y(`source`,s,`u32`),Z(o),X(`partial`,f,`f32`)],declarations:V(R(i),!1),body:`let group = index / ${c}u; let column = index % ${c}u;
  let firstTile = group * 4096u; let lastTile = min(firstTile + 4096u, ${a}u);
  let origin = wsGet(W_MEANS + column);
  let runtimeZero = ws[wsOffset + W_RUNTIME_ZERO];
  ${_({count:`lastTile - firstTile`,setup:`let base = sourceOffset + (firstTile + sumItem) * ${l}u;
    let rows = source[base + ${2*c}u];
    var contribution = 0.0;
    if (rows > 0u) { contribution = bitcast<f32>(source[base + ${c}u + column]) + getRoundedDifference(bitcast<f32>(source[base + column]), origin, runtimeZero) * f32(rows); }`,term:`contribution`})}
  partial[partialOffset + index] = sum;`}),$(e,{id:`${r}-means-merge`,variant:`means-merge`,invocationCount:c,bindings:[Y(`partial`,f,`f32`),Q(o)],declarations:`${p}\nconst TILE_COUNT: u32 = ${u}u;`,body:`${_({count:`TILE_COUNT`,term:`partial[partialOffset + sumItem * ${c}u + index]`})}
  let rows = ws[wsOffset + W_COUNT];
  wsSet(W_MEANS + index, select(0.0, wsGet(W_MEANS + index) + sum / max(f32(rows), 1.0), rows > 0u));`})]}function G(e,t,n){return`let rows = ws[wsOffset + W_COUNT];
  ${t?`let requested = params[paramsOffset];
  let lambda = select(0.0, requested, requested > 0.0 && isFiniteValue(requested));`:`let lambda = 0.0;`}
  wsSet(W_LAMBDA, lambda);
  if (rows <= K + 1u) {
    ws[wsOffset + W_STATUS] = 2u;
    return;
  }
  var a: array<f32, ${e*e}>;
  var rhs: array<f32, ${e}>;
  var scale: array<f32, ${e}>;
  for (var i = 0u; i < K; i++) {
    let variance = momentAt(i, i);
    if (!(variance > 0.0) || !isFiniteValue(variance)) {
      ws[wsOffset + W_STATUS] = 1u;
      return;
    }
    scale[i] = sqrt(variance);
  }
  for (var i = 0u; i < K; i++) {
    for (var j = 0u; j <= i; j++) {
      var entry = momentAt(i, j) / (scale[i] * scale[j]);
      if (i == j) {
        entry = entry + lambda / (scale[i] * scale[i]);
      }
      a[i * K + j] = entry;
    }
    rhs[i] = momentAt(i, K) / scale[i];
  }
  if (!choleskyFactor_${e}(&a)) {
    ws[wsOffset + W_STATUS] = 1u;
    return;
  }
  for (var i = 0u; i < K; i++) {
    if (!(a[i * K + i] >= ${i(l)})) {
      ws[wsOffset + W_STATUS] = 1u;
      return;
    }
  }
  for (var i = 0u; i < KK; i++) {
    wsSet(W_FACTOR + i, a[i]);
  }
  choleskySolve_${e}(&a, &rhs);
  var residualOffset = getMeanCorrection(K);
  for (var i = 0u; i < K; i++) {
    wsSet(W_SCALE + i, scale[i]);
    ${n?`var slope = rhs[i] / scale[i];
    let variance = momentAt(i, i);
    if (variance >= 1.1754943508222875e-38 && variance <= 8.507059173023462e37) {
      let refined = divideRegressionPair(vec2f(momentAt(i, K), 0.0), vec2f(variance, 0.0)).x;
      if (isFiniteValue(refined)) { slope = refined; }
    }
    wsSet(W_SLOPES + i, slope);
    residualOffset = residualOffset - slope * getMeanCorrection(i);`:`wsSet(W_SLOPES + i, rhs[i] / scale[i]);
    residualOffset = residualOffset - (rhs[i] / scale[i]) * getMeanCorrection(i);`}
  }
  wsSet(W_RESIDUAL_OFFSET, residualOffset);
  ws[wsOffset + W_STATUS] = 0u;`}function K(e){let t=e+1;return`let rows = ws[wsOffset + W_COUNT];
  let status = ws[wsOffset + W_STATUS];
  let nan = getNaN();
  statusOut[statusOutOffset] = status;
  if (status != 0u) {
    for (var i = 0u; i < ${t}u; i++) {
      coefficientsOut[coefficientsOutOffset + i] = nan;
      standardErrorsOut[standardErrorsOutOffset + i] = nan;
      tStatisticsOut[tStatisticsOutOffset + i] = nan;
    }
    for (var slot = 0u; slot < 22u; slot++) {
      summaryOut[summaryOutOffset + slot] = nan;
    }
    summaryOut[summaryOutOffset] = f32(rows);
    return;
  }
  let n = f32(rows);
  let freedom = n - ${t}.0;
  let residualSumSquares = wsGet(W_RESIDUAL_SUMS);
  let totalSumSquares = momentAt(K, K);
  var a: array<f32, ${e*e}>;
  for (var i = 0u; i < KK; i++) {
    a[i] = wsGet(W_FACTOR + i);
  }
  let sigmaSquared = residualSumSquares / freedom;
  var intercept = wsGet(W_MEANS + K);
  var u: array<f32, ${e}>;
  for (var i = 0u; i < K; i++) {
    intercept = getRoundedDifference(intercept, wsGet(W_SLOPES + i) * wsGet(W_MEANS + i), ws[wsOffset + W_RUNTIME_ZERO]);
    u[i] = wsGet(W_MEANS + i) / wsGet(W_SCALE + i);
  }
  intercept = intercept + wsGet(W_RESIDUAL_OFFSET);
  coefficientsOut[coefficientsOutOffset] = intercept;
  for (var i = 0u; i < K; i++) {
    coefficientsOut[coefficientsOutOffset + 1u + i] = wsGet(W_SLOPES + i);
  }
  // Intercept variance: sigma2 (1 / n + u' R^-1 u) with u = xbar / scale.
  choleskySolve_${e}(&a, &u);
  var quadratic = 0.0;
  for (var i = 0u; i < K; i++) {
    quadratic = quadratic + (wsGet(W_MEANS + i) / wsGet(W_SCALE + i)) * u[i];
  }
  standardErrorsOut[standardErrorsOutOffset] = sqrt(max(sigmaSquared * (1.0 / n + quadratic), 0.0));
  var maximumInflation = 0.0;
  for (var i = 0u; i < K; i++) {
    let scale = wsGet(W_SCALE + i);
    // Diagonal of the inverse correlation matrix is the variance inflation factor of column i.
    let correlationInverse = choleskyInverseDiagonal_${e}(&a, i);
    maximumInflation = max(maximumInflation, correlationInverse);
    let inverse = correlationInverse / (scale * scale);
    standardErrorsOut[standardErrorsOutOffset + 1u + i] = sqrt(max(sigmaSquared * inverse, 0.0));
  }
  for (var i = 0u; i < ${t}u; i++) {
    let standardError = standardErrorsOut[standardErrorsOutOffset + i];
    tStatisticsOut[tStatisticsOutOffset + i] = select(
      nan,
      coefficientsOut[coefficientsOutOffset + i] / standardError,
      standardError > 0.0
    );
  }
  let rSquared = select(nan, 1.0 - residualSumSquares / totalSumSquares, totalSumSquares > 0.0);
  let meanSquare = max(residualSumSquares / n, 1.17549435e-38);
  let logLikelihood = -0.5 * n * (1.8378770664093453 + log(meanSquare) + 1.0);
  var jarqueBera = nan;
  var jarqueBeraP = nan;
  var skewness = nan;
  var kurtosis = nan;
  let m2 = wsGet(W_STANDARDIZED_SUMS) / n;
  if (m2 > 0.0) {
    let m3 = wsGet(W_STANDARDIZED_SUMS + 1u) / n;
    let m4 = wsGet(W_STANDARDIZED_SUMS + 2u) / n;
    skewness = m3 / (m2 * sqrt(m2));
    kurtosis = m4 / (m2 * m2);
    let excess = kurtosis - 3.0;
    jarqueBera = n / 6.0 * (skewness * skewness + 0.25 * excess * excess);
    jarqueBeraP = exp(-0.5 * jarqueBera);
  }
  for (var slot = 0u; slot < 22u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  summaryOut[summaryOutOffset + 0u] = n;
  summaryOut[summaryOutOffset + 1u] = rSquared;
  summaryOut[summaryOutOffset + 2u] = 1.0 - (1.0 - rSquared) * (n - 1.0) / freedom;
  summaryOut[summaryOutOffset + 3u] = sigmaSquared;
  summaryOut[summaryOutOffset + 4u] = logLikelihood;
  summaryOut[summaryOutOffset + 5u] = 2.0 * ${t}.0 - 2.0 * logLikelihood;
  summaryOut[summaryOutOffset + 6u] = ${t}.0 * log(n) - 2.0 * logLikelihood;
  summaryOut[summaryOutOffset + 7u] = jarqueBera;
  summaryOut[summaryOutOffset + 8u] = jarqueBeraP;
  summaryOut[summaryOutOffset + 11u] = residualSumSquares;
  summaryOut[summaryOutOffset + 12u] = totalSumSquares;
  summaryOut[summaryOutOffset + 13u] = skewness;
  summaryOut[summaryOutOffset + 14u] = kurtosis;
  summaryOut[summaryOutOffset + 15u] = wsGet(W_LAMBDA);

  // Conditioning. Belsley (spreg condition_index) of the raw [1, X] design, from the Cholesky
  // factor of the unpenalized predictor correlation matrix and the column means, never from the
  // raw Gram matrix (its smallest eigenvalue is below float32 resolution once the condition
  // number passes a few hundred). See getBelsleyConditionNumberWGSL.
  var unpenalized: array<f32, ${e*e}>;
  var alpha: array<f32, ${e}>;
  var beta: array<f32, ${e}>;
  for (var i = 0u; i < K; i++) {
    for (var j = 0u; j < K; j++) {
      unpenalized[i * K + j] = momentAt(i, j) / (wsGet(W_SCALE + i) * wsGet(W_SCALE + j));
    }
    let centered = momentAt(i, i);
    let meanI = wsGet(W_MEANS + i);
    let rawNorm = sqrt(n * meanI * meanI + centered);
    alpha[i] = sqrt(n) * meanI / rawNorm;
    beta[i] = sqrt(centered) / rawNorm;
  }
  var belsley = 3.0e38;
  if (choleskyFactor_${e}(&unpenalized)) {
    belsley = getBelsleyConditionNumber_${e}(&unpenalized, &alpha, &beta);
  }
  // The factored (optionally ridge-penalized) predictor correlation matrix.
  var correlation: array<f32, ${e*e}>;
  for (var i = 0u; i < K; i++) {
    for (var j = 0u; j < K; j++) {
      var entry = momentAt(i, j) / (wsGet(W_SCALE + i) * wsGet(W_SCALE + j));
      if (i == j) {
        entry = entry + wsGet(W_LAMBDA) / (wsGet(W_SCALE + i) * wsGet(W_SCALE + i));
      }
      correlation[i * K + j] = entry;
    }
  }
  let correlationRange = getSymmetricEigenvalueRange_${e}(&correlation);
  let correlationCondition = correlationRange.y / max(correlationRange.x, 1.0e-30);
  summaryOut[summaryOutOffset + 18u] =
    belsley;
  summaryOut[summaryOutOffset + 19u] =
    correlationCondition;
  summaryOut[summaryOutOffset + 20u] =
    maximumInflation;
  summaryOut[summaryOutOffset + 21u] =
    select(0.0, 1.0, correlationCondition > ${i(A)});`}function q(e){return`
const DEGREES_OF_FREEDOM: u32 = ${e}u;
const LOG_GAMMA: f32 = ${i(m(e))};

fn getChiSquareSurvival(value: f32) -> f32 {
  if (value <= 0.0) {
    return 1.0;
  }
  if (!isFiniteValue(value)) {
    return select(getNaN(), 0.0, value > 0.0);
  }
  let a = f32(DEGREES_OF_FREEDOM) * 0.5;
  let x = value * 0.5;
  let logPrefactor = -x + a * log(x) - LOG_GAMMA;
  if (x < a + 1.0) {
    var term = 1.0 / a;
    var sum = term;
    for (var iteration = 1u; iteration <= 200u; iteration++) {
      term = term * x / (a + f32(iteration));
      sum = sum + term;
      if (term < sum * 1.0e-7) {
        break;
      }
    }
    return clamp(1.0 - sum * exp(logPrefactor), 0.0, 1.0);
  }
  let tiny = 1.0e-30;
  var b = x + 1.0 - a;
  var c = 1.0 / tiny;
  var d = 1.0 / b;
  var h = d;
  for (var iteration = 1u; iteration <= 200u; iteration++) {
    let fi = f32(iteration);
    let an = -fi * (fi - a);
    b = b + 2.0;
    d = an * d + b;
    if (abs(d) < tiny) {
      d = tiny;
    }
    c = b + an / c;
    if (abs(c) < tiny) {
      c = tiny;
    }
    d = 1.0 / d;
    let delta = d * c;
    h = h * delta;
    if (abs(delta - 1.0) < 1.0e-7) {
      break;
    }
  }
  return clamp(exp(logPrefactor) * h, 0.0, 1.0);
}
`}function J(e){return`let status = ws[wsOffset + W_STATUS];
  let nan = getNaN();
  var koenker = nan;
  var koenkerP = nan;
  var breusch = nan;
  var breuschP = nan;
  let totalSumSquares = momentAt(K, K);
  if (status == 0u) {
    var explained = 0.0;
    for (var i = 0u; i < ${e}u; i++) {
      explained = explained + wsGet(W_SLOPES + i) * momentAt(i, K);
    }
    let n = f32(ws[wsOffset + W_COUNT]);
    if (totalSumSquares > 0.0) {
      koenker = n * clamp(explained / totalSumSquares, 0.0, 1.0);
      koenkerP = getChiSquareSurvival(koenker);
    }
    // Classic BP uses explained SS, even when the squared residuals have zero variance.
    let normalizedSquaredSum = bitcast<f32>(mainWs[mainWsOffset + W_STANDARDIZED_SUMS]);
    if (normalizedSquaredSum > 0.0) {
      let meanSquare = normalizedSquaredSum / n;
      breusch = max(0.5 * (explained / meanSquare) / meanSquare, 0.0);
      breuschP = getChiSquareSurvival(breusch);
    }
  }
  summaryOut[summaryOutOffset + 9u] = koenker;
  summaryOut[summaryOutOffset + 10u] = koenkerP;
  summaryOut[summaryOutOffset + 16u] = breusch;
  summaryOut[summaryOutOffset + 17u] = breuschP;`}function Y(e,t,n){return{name:e,view:t,type:n,access:`read`}}function X(e,t,n){return{name:e,view:t,type:n,access:`read_write`}}function Z(e){return Y(`ws`,e,`u32`)}function Q(e){return X(`ws`,e,`u32`)}function $(e,t){return r(e,{operation:P,...t})}export{L as n,A as r,ie as t};