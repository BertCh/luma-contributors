import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,r}from"./permutation-cause-status-BU6OcCxl.js";import{d as i,v as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{s,t as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as l,D as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as h,s as g}from"./spatial-weights-PUAK1p6Y.js";import{t as _}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as y,t as b}from"./gpu-multiple-testing-adjustment-Bdt7ypnU.js";import{a as x,c as S,d as C,i as w,l as ee,n as T,o as te,r as E,s as ne,t as D,u as O}from"./permutation-inference-kernels-BBKnb8qy.js";import{t as re}from"./permutation-random-DeOcgHca.js";import{a as k,i as A,n as j,o as M,r as ie}from"./permutation-construction-DW8I_bBM.js";import{n as ae,t as N}from"./permutation-parameters-BP900sLl.js";import{t as P}from"./philox-random-CF1QEW4n.js";import{l as F}from"./spatial-weights-loss-CW3ZOBX8.js";import{t as oe}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{a as se,n as I}from"./gpu-chunked-spatial-weights-CffV9fvY.js";var ce=`
fn isPermutationRatioSignificant(numerator: u32, denominator: u32, level: f32) -> bool {
  let bits = bitcast<u32>(level);
  if (bits > 0x3f800000u || denominator == 0u) { return false; }
  if (numerator == 0u) { return true; }
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = 150u - max(exponent, 1u);
  if (shift >= 64u) { return false; }
  // Exact significand * denominator, using 16-bit limbs. The threshold is its
  // floor after the binary exponent shift, so the comparison uses integers only.
  let firstLow = significand & 0xffffu;
  let firstHigh = significand >> 16u;
  let secondLow = denominator & 0xffffu;
  let secondHigh = denominator >> 16u;
  let lowProduct = firstLow * secondLow;
  let firstCross = firstHigh * secondLow;
  let secondCross = firstLow * secondHigh;
  let middle = (lowProduct >> 16u) + (firstCross & 0xffffu) + (secondCross & 0xffffu);
  let high = firstHigh * secondHigh + (firstCross >> 16u) + (secondCross >> 16u) + (middle >> 16u);
  let low = (lowProduct & 0xffffu) | (middle << 16u);
  var threshold = 0u;
  if (shift >= 32u) { threshold = high >> (shift - 32u); }
  else { threshold = (high << (32u - shift)) | (low >> shift); }
  return numerator <= threshold;
}
`,L=`GPULocalPermutationTest`,R=`
fn getObservationBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`,le=`
fn getPermutationGeometricMean(first: f32, second: f32) -> f32 {
  if (!(first > 0.0) || !(second > 0.0) || !isFiniteFloat(first) || !isFiniteFloat(second)) {
    return 0.0;
  }
  let firstParts = frexp(first);
  let secondParts = frexp(second);
  let exponent = firstParts.exp + secondParts.exp;
  let oddExponent = exponent & 1i;
  let halfExponent = (exponent - oddExponent) / 2i;
  let mantissaProduct = firstParts.fract * secondParts.fract * select(1.0, 2.0, oddExponent != 0i);
  return ldexp(sqrt(mantissaProduct), halfExponent);
}`,ue=256,de=P.localPermutationTest.id,z=4294967295,B={undefined:0,highHigh:1,lowLow:2,negativeAssociation:3,notSignificant:4};function V(e,t){let n={bivariate:!1,joinCount:!1,centerY:!0,centerX:!1};switch(e){case`localMoran`:return{...n,centerX:!0,drawnA:`dx`,term:`fx * lagA`};case`localGeary`:return{...n,centerX:!0,drawnA:`(fx - dx) * (fx - dx)`,term:`lagA`};case`localG`:return{...n,drawnA:`dx`,term:`lagA`};case`localGStar`:return{...n,drawnA:`dx`,term:`lagA + fx`};case`localBivariateMoran`:return{...n,centerX:!0,bivariate:!0,drawnA:`dy`,term:`fx * lagA`};case`localLeeL`:return{...n,centerX:!0,bivariate:!0,drawnA:`dx`,drawnB:`dy`,term:`lagA * lagB`};case`localJoinCount`:return{...n,joinCount:!0,drawnA:`isOne(dx)`,term:`isOne(fx) * lagA`};case`localBivariateJoinCount`:return t===`BJC`?{...n,joinCount:!0,bivariate:!0,centerY:!1,drawnA:`(1.0 - isOne(dx)) * isOne(dy)`,term:`isOne(fx) * (1.0 - isOne(fy)) * lagA`}:{...n,joinCount:!0,bivariate:!0,centerY:!1,drawnA:`isOne(dx) * isOne(dy)`,term:`isOne(fx) * isOne(fy) * lagA`};default:throw Error(`local-permutation-test statistic ${String(e)} is not supported`)}}function fe(e,t=`test`){let{constantsWGSL:n,accessWGSL:r,maximumPermutations:i,maximumNeighbors:a,stopAfter:o,alternative:s,spec:c,neighborLoopWGSL:l,slotWeightWGSL:u}=e,d=t===`replay`,f=!d&&o!==void 0,p=!d&&s===`folded`;return{declarations:`${n}
${r}
${S(i)}
${re}
${f?`const STOP_AFTER_EXCEEDANCES: u32 = ${o}u;\n`:``}const RANDOM_TAG: u32 = ${de}u;

// Value at a virtual shuffle position: a recorded swap, or the position itself.
fn readSwap(
  swapPositions: ptr<function, array<u32, ${a}>>,
  swapValues: ptr<function, array<u32, ${a}>>,
  swapCount: u32,
  position: u32
) -> u32 {
  for (var entry = 0u; entry < swapCount; entry++) {
    if ((*swapPositions)[entry] == position) {
      return (*swapValues)[entry];
    }
  }
  return position;
}`,body:`let observed = ${d?`bitcast<f32>(replayInfo[replayInfoOffset])`:`observedRaw[observedRawOffset + index]`};
  // The permutation count is never clamped: an invalid one leaves every row untested.
  // Join counts test only rows with at least one join (esda sets the other p-values to NaN).
  if (!isFiniteFloat(observed) || !isPermutationCountValid() || !isPermutationSignificanceValid()${c.joinCount?` || observed == 0.0`:``}) {
    ${d?``:`exceedances[exceedancesOffset + index] = NOT_TESTED;${f?`
    exceedances[exceedancesOffset + ROWS + index] = NOT_TESTED;`:``}`}
    return;
  }
  let position = rowPositions[rowPositionsOffset + index];
  let others = rowPositions[rowPositionsOffset + ROWS] - 1u;
  let fx = getX(position);
  let fy = getY(position);
  let permutations = readValidPermutationCount();${f?`
  var permutationsRun = permutations;`:``}
  let key = readSeedKey();
  ${d?``:`var greater = 0u;
  var lesser = 0u;
  var folded = 0u;
  var total = 0.0;
  var mean = 0.0;`}
  // The row's active neighbor weights in slot order, read once: a permutation only reassigns
  // values to slots, so the per-draw work is the random draw and one value gather, not four
  // CSR gathers (offsets, neighbor, neighbor position, weight) per slot per permutation.
  var slotWeights: array<f32, ${a}>;
  var neighborTotal = 0u;
  ${l(`if (neighborTotal < MAXIMUM_NEIGHBORS) {
      slotWeights[neighborTotal] = ${u};
      neighborTotal++;
    }`)}
  // Islands (kept) and rows that cannot draw k distinct others are not tested.
  if (neighborTotal == 0u || neighborTotal > others) {
    ${d?``:`exceedances[exceedancesOffset + index] = NOT_TESTED;${f?`
    exceedances[exceedancesOffset + ROWS + index] = NOT_TESTED;`:``}`}
    return;
  }
  ${d?``:`// 'folded' needs the simulated mean first: sweep 0 sums, sweep 1 counts (same deterministic stream).
  for (var sweep = 0u; sweep < ${p?2:1}u; sweep++) {`}
  for (var permutation = 0u; permutation < permutations; permutation++) {
    var stream = createPhiloxStream(key, index, permutation, RANDOM_TAG);
    var swapPositions: array<u32, ${a}>;
    var swapValues: array<u32, ${a}>;
    var swapCount = 0u;
    var lagA = 0.0;
    var lagB = 0.0;
    for (var drawn = 0u; drawn < neighborTotal; drawn++) {
      // Partial Fisher-Yates over the other analysis rows' virtual positions [0, others).
      let pick = drawn + nextPhiloxBelow(&stream, others - drawn);
      let chosen = readSwap(&swapPositions, &swapValues, swapCount, pick);
      if (pick != drawn) {
        let displaced = readSwap(&swapPositions, &swapValues, swapCount, drawn);
        var entry = 0u;
        loop {
          if (entry == swapCount || swapPositions[entry] == pick) {
            break;
          }
          entry++;
        }
        swapPositions[entry] = pick;
        swapValues[entry] = displaced;
        swapCount = max(swapCount, entry + 1u);
      }
      let drawnPosition = chosen + select(0u, 1u, chosen >= position);
      let dx = getX(drawnPosition);
      let dy = getY(drawnPosition);
      lagA += slotWeights[drawn] * getDrawnA(fx, fy, dx, dy);
      ${c.drawnB?`lagB += slotWeights[drawn] * getDrawnB(fx, fy, dx, dy);`:``}
    }
    let simulated = getLocalTerm(fx, fy, lagA, lagB);
    ${d?`nullDistribution[nullDistributionOffset + permutation] = simulated;`:p?`if (sweep == 0u) {
      total += simulated;
    } else {
      folded += select(0u, 1u, abs(simulated - mean) >= abs(observed - mean));
    }`:`greater += select(0u, 1u, simulated >= observed);
    lesser += select(0u, 1u, simulated <= observed);${f?`
    // Besag-Clifford: stop at the first permutation whose exceedance count reaches the target.
    if (${A(s)} >= STOP_AFTER_EXCEEDANCES) {
      permutationsRun = permutation + 1u;
      break;
    }`:``}`}
  }
  ${d?`replayInfo[replayInfoOffset + 1u] = bitcast<u32>(f32(permutations));`:`mean = total / f32(permutations);
  }
  exceedances[exceedancesOffset + index] = ${A(s)};${f?`
  exceedances[exceedancesOffset + ROWS + index] = permutationsRun;`:``}`}`}}var pe=new WeakMap;function H(e,t){d(e,`maximumPermutations`,t.maximumPermutations,1,N),d(e,`maximumNeighbors`,t.maximumNeighbors??32,1,t.extendedNeighborScratch?512:64)}var me=class{id;props;estimatedCommandNodeCount;constructor(n){n=j(n,[`id`,`weights`,`values`,`secondValues`,`mask`,`statistic`,`joinCase`,`alternative`,`islands`,`parameters`,`maximumPermutations`,`stopAfterExceedances`,`maximumNeighbors`,`extendedNeighborScratch`,`rowTileSize`,`multipleTesting`,`output`]);let r=n.id??`local-permutation-test`;this.id=r,this.props=n;let i=O({...n,analysisCount:n.output.analysisCount,islandCount:n.output.islandCount,id:r,operation:L});if(![`localMoran`,`localGeary`,`localG`,`localGStar`,`localBivariateMoran`,`localLeeL`,`localJoinCount`,`localBivariateJoinCount`].includes(n.statistic))throw Error(`${r} unknown statistic ${n.statistic}`);if(n.statistic===`localBivariateJoinCount`){if(n.joinCase!==`BJC`&&n.joinCase!==`CLC`)throw Error(`${r} localBivariateJoinCount requires joinCase 'BJC' or 'CLC'`)}else if(n.joinCase!==void 0)throw Error(`${r} joinCase applies to localBivariateJoinCount only`);let{bivariate:o,centerX:s,joinCount:c}=V(n.statistic,n.joinCase);if(o&&!n.secondValues)throw Error(`${r} ${n.statistic} requires secondValues`);if(!o&&n.secondValues)throw Error(`${r} ${n.statistic} does not take secondValues`);if(n.output.classes){if(n.statistic!==`localGeary`)throw Error(`${r} classes applies to localGeary only`);a(n.output.classes,`${r} classes`)}if(n.output.quadrants){if(n.statistic!==`localBivariateMoran`)throw Error(`${r} quadrants applies to localBivariateMoran only`);a(n.output.quadrants,`${r} quadrants`)}M(r,n.stopAfterExceedances,k(r,n.alternative),n.maximumPermutations),n.output.permutationCounts&&a(n.output.permutationCounts,`${r} permutationCounts`),g(r,n.islands),n.rowTileSize!==void 0&&d(r,`rowTileSize`,n.rowTileSize);let l=I(n.weights),u=l.reduce((e,t)=>e+Math.ceil(t.rowCount/Math.min(n.rowTileSize??t.rowCount,t.rowCount)),0),h=C(n.weights).length,_=F([n.weights],r,!0),b=(n.output.status.weightsOverflow?Math.max(1,Math.ceil(_.overflow.length/7)):0)+(n.output.status.candidateOverflow?Math.max(1,Math.ceil(_.candidateOverflow.length/7)):0)+ +!!n.output.status.invalidInput,{complete:x,ineligibleCount:S}=n.output.status,w=x||S?l.length+2+Number(!!x)+(s?2:+!c):0;this.estimatedCommandNodeCount=ue+3*l.length+u+2*h+b+(n.output.status.neighborOverflow?l.length+1:0)+w,p(r,this.estimatedCommandNodeCount),H(r,n),a(n.output.exceedances,`${r} exceedances`),f(n.output.pseudoPValues,[`float32`],`${r} pseudoPValues`),n.output.observed&&f(n.output.observed,[`float32`],`${r} observed`),n.output.significant&&a(n.output.significant,`${r} significant`),n.output.adjustedPValues&&f(n.output.adjustedPValues,[`float32`],`${r} adjustedPValues`);for(let[e,t]of[[`exceedances`,n.output.exceedances],[`permutationCounts`,n.output.permutationCounts],[`pseudoPValues`,n.output.pseudoPValues],[`observed`,n.output.observed],[`significant`,n.output.significant],[`adjustedPValues`,n.output.adjustedPValues],[`classes`,n.output.classes],[`quadrants`,n.output.quadrants]])if(t&&t.length!==i)throw Error(`${r} ${e} length must equal the weights row count`);let ee=y(r,n.multipleTesting),{significant:T,adjustedPValues:te,classes:E}=n.output;if(ee!==`none`&&!T&&!te&&!E)throw Error(`${r} multipleTesting requires significant or adjustedPValues`);e(r,!!n.output.status.overflow,`output.status.overflow is required`),t(r,n.output.status),v(r,{...n.output,status:void 0,...n.output.status}),m(r,[n.output.exceedances,n.output.analysisCount,n.output.permutationCounts,n.output.pseudoPValues,n.output.observed,n.output.significant,n.output.adjustedPValues,n.output.classes,n.output.quadrants,n.output.islandCount,...Object.values(n.output.status)],[...se(n.weights,!0),n.values,n.secondValues,n.mask,n.parameters,n.weights.status?.overflow])}getParameterValues(e){return ae(e,{maximumPermutations:this.props.maximumPermutations})}getInferenceMetadata(e){let t=this.getParameterValues(e),n=g(this.id,this.props.islands)===`keep`,r=this.props.maximumNeighbors??32;return{alternative:k(this.id,this.props.alternative),requestedPermutationCount:t[2],stoppingRule:this.props.stopAfterExceedances===void 0?{method:`fixed-count`}:{method:`besag-clifford`,stopAfterExceedances:this.props.stopAfterExceedances},pValueConstruction:k(this.id,this.props.alternative)===`two-sided`?`doubled-minimum-tail`:`upper-tail-count`,seed:t[0]+t[1]*2**32,multipleTesting:y(this.id,this.props.multipleTesting),significanceLevel:new Float32Array(t.buffer,t.byteOffset+12,1)[0],testedRowsDefinition:`included rows with finite observed statistics and 1 to ${r} positive-weight neighbors among the analysis rows, with enough distinct other rows to draw for every neighbor slot`+(V(this.props.statistic,this.props.joinCase).joinCount?`, and a positive observed join count`:`, and a finite positive normalization denominator`)+(n?` (islands are kept in n but untested)`:` (initial islands are excluded)`)}}getCommandNodes(e){let{id:t,props:a}=this,{weights:o,parameters:d,statistic:f,maximumPermutations:p}=a;u(t,e,[...se(o,!0),o.status?.overflow,a.values,a.secondValues,a.mask,d,a.output.exceedances,a.output.analysisCount,a.output.permutationCounts,a.output.pseudoPValues,a.output.observed,a.output.significant,a.output.adjustedPValues,a.output.classes,a.output.quadrants,a.output.islandCount,...Object.values(a.output.status)]),ee(e,{...a,id:t,operation:L},[a.output.exceedances,a.output.analysisCount,a.output.permutationCounts,a.output.pseudoPValues,a.output.observed,a.output.significant,a.output.adjustedPValues,a.output.classes,a.output.quadrants,a.output.islandCount,...Object.values(a.output.status)]),(V(f,a.joinCase).bivariate||a.stopAfterExceedances!==void 0)&&l(e.device,t,`two-column local inference scratch`,a.values.length*8,`reduce rows or request larger device bindings`);let m=a.values.length,v=k(t,a.alternative),x=ie(v),D=a.stopAfterExceedances,O=D!==void 0,re=g(t,a.islands)===`keep`,A=y(t,a.multipleTesting),j=a.maximumNeighbors??32,M=V(f,a.joinCase),ae=M.bivariate,N=ne(e,{...a,analysisCount:a.output.analysisCount,islandCount:a.output.islandCount,id:`${t}-inputs`,operation:L,centerX:M.centerX,centerY:M.centerY}),P=N.nodes,{rowPositions:F,compactX:I,compactY:ue,totals:de}=N,B=N.chunks,H=B.length===1&&B[0].rowCount===m,me=N.weights,U=i(e,`${t}-observed-raw`,`float32`,m),W=ae?i(e,`${t}-pairs`,`float32`,2*m):void 0,he=W?{name:`pairs`,view:W,type:`f32`,access:`read`}:{name:`compactX`,view:I,type:`f32`,access:`read`},ge=e=>`const ROWS: u32 = ${m}u;
${e===void 0?``:`const CAPACITY: u32 = ${e}u;\n`}const INVALID_POSITION: u32 = ${E}u;
const MAXIMUM_NEIGHBORS: u32 = ${j}u;
const NOT_TESTED: u32 = ${z}u;
${T}
// A binary join-count variable: exactly 1 is a join, anything else is 0.
fn isOne(value: f32) -> f32 {
  return select(0.0, 1.0, value == 1.0);
}
// The statistic up to a positive per-row constant; identical for observed and simulated terms.
fn getLocalTerm(fx: f32, fy: f32, lagA: f32, lagB: f32) -> f32 {
  return ${M.term};
}
// Per-draw terms of the weighted lags, from the focus (fx, fy) and the drawn row (dx, dy).
fn getDrawnA(fx: f32, fy: f32, dx: f32, dy: f32) -> f32 {
  return ${M.drawnA};
}
fn getDrawnB(fx: f32, fy: f32, dx: f32, dy: f32) -> f32 {
  return ${M.drawnB??`0.0`};
}`,G=ge(B[0].weights.neighbors.length),_e=ge(),ve=W?`fn getX(position: u32) -> f32 { return pairs[pairsOffset + 2u * position]; }
fn getY(position: u32) -> f32 { return pairs[pairsOffset + 2u * position + 1u]; }`:`fn getX(position: u32) -> f32 { return compactX[compactXOffset + position]; }
fn getY(position: u32) -> f32 { return 0.0 * f32(position); }`,ye=M.joinCount?`1.0`:`weight`,K=e=>t=>h(`rowPositions[rowPositionsOffset + neighbor] != INVALID_POSITION`,t,`index`,e),be={constantsWGSL:G,accessWGSL:ve,maximumPermutations:p,maximumNeighbors:j,stopAfter:D,alternative:v,spec:M,neighborLoopWGSL:K(),slotWeightWGSL:ye};H&&pe.set(this,{kernel:be,bindings:[{name:`offsets`,view:B[0].weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:B[0].weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:me,type:`f32`,access:`read`},{name:`rowPositions`,view:F,type:`u32`,access:`read`},he,{name:`parameters`,view:d,type:`u32`,access:`read`}],observedRaw:U});let xe=C(o),q=xe.length?i(e,`${t}-weights-incomplete`,`uint32`,1):void 0,Se=O?i(e,`${t}-permute-results`,`uint32`,2*m):void 0,J=O?a.output.permutationCounts??i(e,`${t}-permutation-counts`,`uint32`,m):void 0;P.push(c(e,{id:`${t}-overflow-clear`,operation:L,view:a.output.status.overflow,type:`u32`,value:`0u`,componentCount:1}));for(let[n,{view:r,incompleteWhen:i}]of xe.entries())P.push(s(e,{id:`${t}-weights-overflow${n===0?``:`-${n}`}`,operation:L,variant:`weights-overflow`,bindings:[{name:`weightsOverflow`,view:r,type:`u32`,access:`read`},{name:`overflow`,view:q,type:`atomic<u32>`,access:`read_write`}],invocationCount:1,body:n===0?`atomicStore(&overflow[overflowOffset], u32(weightsOverflow[weightsOverflowOffset] ${i} 0u));`:`if (weightsOverflow[weightsOverflowOffset] ${i} 0u) {
    atomicMax(&overflow[overflowOffset], 1u);
  }`}));W&&P.push(s(e,{id:`${t}-pairs`,operation:L,variant:`pairs`,bindings:[{name:`compactX`,view:I,type:`f32`,access:`read`},{name:`compactY`,view:ue,type:`f32`,access:`read`},{name:`pairs`,view:W,type:`f32`,access:`read_write`}],invocationCount:m,body:`pairs[pairsOffset + 2u * index] = compactX[compactXOffset + index];
  pairs[pairsOffset + 2u * index + 1u] = compactY[compactYOffset + index];`})),P.push(r(e,{id:t,operation:L,overflow:a.output.status.overflow}),...B.map((n,r)=>{let i=H?``:`-${r}`,o=_e,s=K(`WEIGHTS_ROW_START`),c=e=>e;return _(e,{rowBase:n.rowStart,id:`${t}-observed${i}`,operation:L,variant:`observed`,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.effective,type:`f32`,access:`read`},{name:`rowPositions`,view:F,type:`u32`,access:`read`},he,{name:`observedRaw`,view:U,type:`f32`,access:`read_write`},{name:`overflow`,view:a.output.status.overflow,type:`atomic<u32>`,access:`read_write`},...a.output.quadrants?[{name:`quadrants`,view:a.output.quadrants,type:`u32`,access:`read_write`}]:[]],invocationCount:H?m:n.rowCount,declarations:`${o}
${ve}`,body:c(`var raw = getQuietNaN(index);
  var quadrant = 0u;
  let position = rowPositions[rowPositionsOffset + index];
  if (position != INVALID_POSITION) {
    let fx = getX(position);
    let fy = getY(position);
    var lagA = 0.0;
    var lagB = 0.0;
    var neighborCount = 0u;
    ${s(`let neighborPosition = rowPositions[rowPositionsOffset + neighbor];
    let dx = getX(neighborPosition);
    let dy = getY(neighborPosition);
    lagA += ${ye} * getDrawnA(fx, fy, dx, dy);
    ${M.drawnB?`lagB += ${ye} * getDrawnB(fx, fy, dx, dy);`:``}
    neighborCount++;`)}
    if (neighborCount > MAXIMUM_NEIGHBORS) {
      atomicMax(&overflow[overflowOffset], 1u);
    } else if (neighborCount > 0u || ${re}) {
      // A kept island has a zero lag: the formula value, never tested.
      raw = getLocalTerm(fx, fy, lagA, lagB);
      // esda Moran_Local_BV.q (PySAL scheme): 1 HH, 2 LH, 3 LL, 4 HL in (x_i, lag of y).
      quadrant = select(select(3u, 4u, fx > 0.0), select(2u, 1u, fx > 0.0), lagA > 0.0);
    }
  }
  ${a.output.quadrants?`quadrants[quadrantsOffset + index] = quadrant;`:``}
  observedRaw[observedRawOffset + index] = raw;`)})}));let Y=M.joinCount?void 0:i(e,`${t}-normalization`,`float32`,m);if(Y){let n={localMoran:`totals[totalsOffset + ${w.sumSquares}u]`,localGeary:`totals[totalsOffset + ${w.sumSquares}u]`,localBivariateMoran:`getPermutationGeometricMean(totals[totalsOffset + ${w.sumSquares}u], totals[totalsOffset + ${w.sumSquaresY}u])`,localLeeL:`getPermutationGeometricMean(totals[totalsOffset + ${w.sumSquares}u], totals[totalsOffset + ${w.sumSquaresY}u])`,localG:`totals[totalsOffset + 1u] - compactX[compactXOffset + position]`,localGStar:`totals[totalsOffset + 1u]`,localJoinCount:`1.0`,localBivariateJoinCount:`1.0`}[f];P.push(s(e,{id:`${t}-statistic-validity`,operation:L,variant:`statistic-validity`,bindings:[{name:`totals`,view:de,type:`f32`,access:`read`},...f===`localG`?[{name:`compactX`,view:I,type:`f32`,access:`read`},{name:`rowPositions`,view:F,type:`u32`,access:`read`}]:[],{name:`observedRaw`,view:U,type:`f32`,access:`read_write`},{name:`normalization`,view:Y,type:`f32`,access:`read_write`}],invocationCount:m,declarations:`${G}
${f===`localG`?oe:``}
${f===`localBivariateMoran`||f===`localLeeL`?le:``}`,body:`${f===`localG`?`let position = min(rowPositions[rowPositionsOffset + index], ROWS - 1u);`:``}
  var denominator = ${n};
  ${f===`localG`?`let focus = compactX[compactXOffset + position];
  let total = totals[totalsOffset + 1u];
  // For nonnegative inputs only a dominant focus can lose its complement in
  // total-focus. For a finite total at most two foci trigger this direct sum.
  // Sum the other raw values directly so [2^24,1] keeps its complement of one.
  if (focus > 0.0 && (focus >= 0.5 * total || !isFiniteFloat(total))) {
    denominator = 0.0;
    var correction = 0.0;
    let analysisCount = rowPositions[rowPositionsOffset + ROWS];
    for (var other = 0u; other < analysisCount; other++) {
      if (other != position) {
        let value = compactX[compactXOffset + other];
        let next = denominator + value;
        let error = correction + getAdditionRoundingError(denominator, value, next);
        // Keep the correction small: it must not become an ordinary long sum
        // of tiny observations beside a main value whose ulp is much larger.
        let normalized = next + error;
        correction = getAdditionRoundingError(next, error, normalized);
        denominator = normalized;
      }
    }
    denominator += correction;
  }`:``}
  normalization[normalizationOffset + index] = denominator;
  if (!(denominator > 0.0) || !isFiniteFloat(denominator)) {
    observedRaw[observedRawOffset + index] = getQuietNaN(index);
  }`}))}for(let[n,r]of B.entries()){let i=fe({...be,constantsWGSL:_e,neighborLoopWGSL:K(`WEIGHTS_ROW_START`)}),o=r.rowCount,s=Math.max(1,Math.min(a.rowTileSize??o,o));for(let c=0;c<o;c+=s){let l=Math.min(s,o-c),u=r.rowStart+c,f=`${H?``:`-chunk${n}`}${s<o?`-${c}`:``}`;P.push(_(e,{rowBase:u,weightsRowStart:r.rowStart,id:`${t}-permute${f}`,operation:L,variant:`permute`,bindings:[{name:`offsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.effective,type:`f32`,access:`read`},{name:`rowPositions`,view:F,type:`u32`,access:`read`},he,{name:`parameters`,view:d,type:`u32`,access:`read`},{name:`observedRaw`,view:U,type:`f32`,access:`read`},{name:`exceedances`,view:Se??a.output.exceedances,type:`u32`,access:`read_write`}],invocationCount:l,...i}))}}Se&&J&&P.push(s(e,{id:`${t}-split-counts`,operation:L,variant:`split-counts`,bindings:[{name:`permuteResults`,view:Se,type:`u32`,access:`read`},{name:`exceedances`,view:a.output.exceedances,type:`u32`,access:`read_write`},{name:`permutationCounts`,view:J,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`const ROWS: u32 = ${m}u;`,body:`exceedances[exceedancesOffset + index] = permuteResults[permuteResultsOffset + index];
  permutationCounts[permutationCountsOffset + index] = permuteResults[permuteResultsOffset + ROWS + index];`}));let X=a.output.observed??(a.output.classes?i(e,`${t}-observed-geary`,`float32`,m):void 0);if(X){let n=`rowPositions[rowPositionsOffset + ROWS]`,r={localMoran:`multiplyBySpatialCount(raw, max(${n}, 1u) - 1u) / denominator`,localGeary:`multiplyBySpatialCount(raw, ${n}) / denominator`,localG:`raw / denominator`,localGStar:`raw / denominator`,localBivariateMoran:`multiplyBySpatialCount(raw, max(${n}, 1u) - 1u) / denominator`,localLeeL:`multiplyBySpatialCount(raw, ${n}) / denominator`,localJoinCount:`raw`,localBivariateJoinCount:`raw`}[f];P.push(s(e,{id:`${t}-observed-statistic`,operation:L,variant:`observed-statistic`,bindings:[{name:`observedRaw`,view:U,type:`f32`,access:`read`},{name:`rowPositions`,view:F,type:`u32`,access:`read`},...Y?[{name:`normalization`,view:Y,type:`f32`,access:`read`}]:[],{name:`observed`,view:X,type:`f32`,access:`read_write`}],invocationCount:m,declarations:G,body:`let raw = observedRaw[observedRawOffset + index];
  ${Y?`let denominator = normalization[normalizationOffset + index];`:``}
  let scaled = ${r};
  // Canonical +0: a zero lag times a negative deviation is -0. Tested on the bits because a
  // floating-point compare may be folded by the shader compiler, which treats -0 as 0.
  let scaledBits = bitcast<u32>(scaled);
  let canonical = bitcast<f32>(select(scaledBits, 0u, (scaledBits & 0x7fffffffu) == 0u));
  observed[observedOffset + index] = select(getQuietNaN(index), canonical, isFiniteFloat(raw));`}))}let Z;if(f===`localG`||f===`localGStar`){let n=te(e,{id:t,operation:L,rows:m,compactX:I,rowPositions:F});Z=n.negativeCount;let r=pe.get(this);r&&(r.negativeCount=n.negativeCount);let i=[{name:`negativeCount`,view:n.negativeCount,type:`u32`,access:`read`},{name:`exceedances`,view:a.output.exceedances,type:`u32`,access:`read_write`}];J&&i.push({name:`permutationCounts`,view:J,type:`u32`,access:`read_write`}),a.output.observed&&i.push({name:`observed`,view:a.output.observed,type:`f32`,access:`read_write`}),a.output.status.invalidCount&&i.push({name:`invalidCount`,view:a.output.status.invalidCount,type:`u32`,access:`read_write`}),P.push(...n.nodes,s(e,{id:`${t}-negative-values`,operation:L,variant:`negative-values`,bindings:i,invocationCount:m,declarations:`const NOT_TESTED: u32 = ${z}u;
${T}`,body:`let invalid = negativeCount[negativeCountOffset] > 0u;
  if (invalid) {
    exceedances[exceedancesOffset + index] = NOT_TESTED;
    ${J?`permutationCounts[permutationCountsOffset + index] = NOT_TESTED;`:``}
    ${a.output.observed?`observed[observedOffset + index] = getQuietNaN(index);`:``}
  }
  ${a.output.status.invalidCount?`if (index == 0u) { invalidCount[invalidCountOffset] = negativeCount[negativeCountOffset]; }`:``}`}))}else a.output.status.invalidCount&&P.push(c(e,{id:`${t}-invalid-clear`,operation:L,view:a.output.status.invalidCount,type:`u32`,value:`0u`,componentCount:1}));let Ce=A!==`none`||a.output.adjustedPValues!==void 0,we=[{name:`exceedances`,view:a.output.exceedances,type:`u32`,access:`read`},{name:`parameters`,view:d,type:`u32`,access:`read`},{name:`pseudoPValues`,view:a.output.pseudoPValues,type:`f32`,access:`read_write`}];J&&we.push({name:`permutationCounts`,view:J,type:`u32`,access:`read`});let Te=O?`select(min(${x}u * (count + 1u), readValidPermutationCount() + 1u), min(${x}u * STOP_AFTER_EXCEEDANCES, permutationCounts[permutationCountsOffset + index]), count == STOP_AFTER_EXCEEDANCES)`:`min(${x}u * (count + 1u), readValidPermutationCount() + 1u)`,Ee=O?`select(readValidPermutationCount() + 1u, permutationCounts[permutationCountsOffset + index], count == STOP_AFTER_EXCEEDANCES)`:`readValidPermutationCount() + 1u`,De=`significant[significantOffset + index] = select(0u, 1u, tested && isPermutationRatioSignificant(${Te}, ${Ee}, readSignificanceLevel()));`;a.output.significant&&A===`none`&&we.push({name:`significant`,view:a.output.significant,type:`u32`,access:`read_write`}),P.push(s(e,{id:`${t}-classify`,operation:L,variant:`classify`,bindings:we,invocationCount:m,declarations:`${S(p)}
${a.output.significant&&A===`none`?ce:``}
const NOT_TESTED: u32 = ${z}u;${O?`\nconst STOP_AFTER_EXCEEDANCES: u32 = ${D}u;`:``}`,body:`let count = exceedances[exceedancesOffset + index];
  let tested = count != NOT_TESTED;
  let pValue = f32(${Te}) / f32(${Ee});
  pseudoPValues[pseudoPValuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), pValue, tested);
  ${a.output.significant&&A===`none`?De:``}`}));let Oe;if(Ce){let n=a.output.adjustedPValues??i(e,`${t}-adjusted-p`,`float32`,m);Oe=A===`none`?void 0:n,P.push(...new b({id:`${t}-multiple-testing`,pValues:a.output.pseudoPValues,method:A,output:{adjustedPValues:n}}).getCommandNodes(e)),a.output.significant&&A!==`none`&&P.push(s(e,{id:`${t}-significant`,operation:L,variant:`significant`,bindings:[{name:`adjustedPValues`,view:n,type:`f32`,access:`read`},{name:`parameters`,view:d,type:`u32`,access:`read`},{name:`significant`,view:a.output.significant,type:`u32`,access:`read_write`}],invocationCount:m,declarations:S(p),body:`let adjusted = adjustedPValues[adjustedPValuesOffset + index];
  significant[significantOffset + index] = select(0u, 1u, adjusted <= readSignificanceLevel());`}))}a.output.classes&&X&&P.push(...this.getGearyClassificationNodes(e,X,Oe,I,F,J)),!O&&a.output.permutationCounts&&P.push(s(e,{id:`${t}-record-counts`,operation:L,invocationCount:m,bindings:[{name:`exceedances`,view:a.output.exceedances,type:`u32`,access:`read`},{name:`parameters`,view:d,type:`u32`,access:`read`},{name:`counts`,view:a.output.permutationCounts,type:`u32`,access:`read_write`}],body:`counts[countsOffset + index] = select(parameters[parametersOffset + 2u], 0xffffffffu, exceedances[exceedancesOffset + index] == 0xffffffffu);`})),P.push(...n(e,{id:t,operation:L,weights:o,parameters:d,maximumPermutations:p,status:a.output.status,rowPositions:F,maximumNeighbors:j,usesSignificanceLevel:!0}));let{complete:Q,ineligibleCount:$,overflow:ke}=a.output.status;if(Q||$){let n=i(e,`${t}-eligibility-status`,`uint32`,4);P.push(c(e,{id:`${t}-eligibility-clear`,operation:L,view:n,type:`u32`,value:`0u`}));let r=(e,t)=>({name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:`read`}),o=({name:e,type:t})=>{let n=`${e}[${e}Offset + index]`;return t===`u32`?n:`getObservationBits(${n})`},l=r(`originalX`,a.values),u=a.secondValues&&r(`originalY`,a.secondValues),h=o(l),g=u&&o(u),v={name:`rowPositions`,view:F,type:`u32`,access:`read`},y={name:`eligibility`,view:n,type:`atomic<u32>`,access:`read_write`};if(M.centerX){let n=i(e,`${t}-eligibility-witness`,`uint32`,2),r=u?[l,u]:[l];P.push(s(e,{id:`${t}-eligibility-anchor`,operation:L,invocationCount:m,bindings:[v,...r,{name:`witness`,view:n,type:`u32`,access:`read_write`}],declarations:R,body:`if (rowPositions[rowPositionsOffset + index] == 0u) {
    witness[witnessOffset] = ${h};
    ${g?`witness[witnessOffset + 1u] = ${g};`:``}
  }`}),s(e,{id:`${t}-eligibility-constant`,operation:L,invocationCount:m,bindings:[v,...r,{name:`witness`,view:n,type:`u32`,access:`read`},y],declarations:R,body:`if (rowPositions[rowPositionsOffset + index] != ${E}u) {
    if (${h} != witness[witnessOffset]) {
      atomicStore(&eligibility[eligibilityOffset + 2u], 1u);
    }
    ${g?`if (${g} != witness[witnessOffset + 1u]) {
      atomicStore(&eligibility[eligibilityOffset + 3u], 1u);
    }`:``}
  }`}))}else M.joinCount||P.push(s(e,{id:`${t}-eligibility-nonzero`,operation:L,invocationCount:m,bindings:[v,l,y],declarations:R,body:`if (rowPositions[rowPositionsOffset + index] != ${E}u &&
    ${h} != 0u) {
    atomicAdd(&eligibility[eligibilityOffset + 2u], 1u);
  }`}));let b=M.joinCount?`observedRaw[observedRawOffset + index] == 0.0`:M.centerX?`atomicLoad(&eligibility[eligibilityOffset + 2u]) == 0u${ae?` || atomicLoad(&eligibility[eligibilityOffset + 3u]) == 0u`:``}`:`negativeCount[negativeCountOffset] == 0u && atomicLoad(&eligibility[eligibilityOffset + 2u]) == ${f===`localG`?`u32(${h} != 0u)`:`0u`}`;for(let[n,r]of B.entries())P.push(_(e,{id:`${t}-eligibility-rows-${n}`,operation:L,rowBase:r.rowStart,invocationCount:r.rowCount,bindings:[{name:`offsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.effective,type:`f32`,access:`read`},v,{name:`exceedances`,view:a.output.exceedances,type:`u32`,access:`read`},...M.joinCount?[{name:`observedRaw`,view:U,type:`f32`,access:`read`}]:[],...f===`localG`?[l]:[],...Z?[{name:`negativeCount`,view:Z,type:`u32`,access:`read`}]:[],y],declarations:`const ROWS: u32 = ${m}u;
const INVALID_POSITION: u32 = ${E}u;
${f===`localG`?R:``}`,body:`if (rowPositions[rowPositionsOffset + index] == INVALID_POSITION ||
    exceedances[exceedancesOffset + index] != ${z}u) {
    return;
  }
  var neighborCount = 0u;
  ${K(`WEIGHTS_ROW_START`)(`neighborCount++;`)}
  if (neighborCount > ${j}u) {
    return; // The observed pass already set overflow.
  }
  let others = rowPositions[rowPositionsOffset + ROWS] - 1u;
  if (neighborCount == 0u || neighborCount > others || (${b})) {
    ${$?`atomicAdd(&eligibility[eligibilityOffset], 1u);`:``}
    return;
  }
  ${Q?`atomicStore(&eligibility[eligibilityOffset + 1u], 1u);`:``}`}));Q&&P.push(s(e,{id:`${t}-eligibility-completeness`,operation:L,bindings:[{name:`eligibility`,view:n,type:`u32`,access:`read_write`},v,{name:`parameters`,view:d,type:`u32`,access:`read`},{name:`overflow`,view:ke,type:`u32`,access:`read`},...q?[{name:`weightsIncomplete`,view:q,type:`u32`,access:`read`}]:[],...Z?[{name:`negativeCount`,view:Z,type:`u32`,access:`read`}]:[]],invocationCount:1,declarations:S(p),body:`eligibility[eligibilityOffset + 1u] = u32(rowPositions[rowPositionsOffset + ${m}u] > 0u &&
    overflow[overflowOffset] == 0u &&
    isPermutationCountValid() && isPermutationSignificanceValid() &&
    eligibility[eligibilityOffset + 1u] == 0u${q?` && weightsIncomplete[weightsIncompleteOffset] == 0u`:``}${Z?` && negativeCount[negativeCountOffset] == 0u`:``});`})),P.push(s(e,{id:`${t}-eligibility-publish`,operation:L,bindings:[{name:`eligibility`,view:n,type:`u32`,access:`read`},...$?[{name:`ineligibleCount`,view:$,type:`u32`,access:`read_write`}]:[],...Q?[{name:`complete`,view:Q,type:`u32`,access:`read_write`}]:[]],invocationCount:1,body:`${$?`ineligibleCount[ineligibleCountOffset] = eligibility[eligibilityOffset];`:``}
  ${Q?`complete[completeOffset] = eligibility[eligibilityOffset + 1u];`:``}`}))}return P}getGearyClassificationNodes(e,t,n,r,a,c){let{id:l,props:u}=this,d=u.values.length,f=u.output.classes,p=ie(k(l,u.alternative)),m=i(e,`${l}-geary-mean-matrix`,`float32`,d),h=i(e,`${l}-geary-finite`,`uint32`,d),g=i(e,`${l}-geary-mean-sums`,`uint32`,2),_=e.createDataView(g.buffer,{format:`float32`,length:1}),v=e.createDataView(g.buffer,{format:`uint32`,length:1,byteOffset:4}),y=u.stopAfterExceedances,b=y===void 0?`min(${p}u * (count + 1u), readValidPermutationCount() + 1u)`:`select(min(${p}u * (count + 1u), readValidPermutationCount() + 1u), min(${p}u * ${y}u, permutationCounts[permutationCountsOffset + index]), count == ${y}u)`,C=y===void 0?`readValidPermutationCount() + 1u`:`select(readValidPermutationCount() + 1u, permutationCounts[permutationCountsOffset + index], count == ${y}u)`,w=n?`adjustedPValues[adjustedPValuesOffset + index] <= readSignificanceLevel()`:`count != NOT_TESTED && isPermutationRatioSignificant(${b}, ${C}, readSignificanceLevel())`;return[s(e,{id:`${l}-geary-mean-inputs`,operation:L,variant:`geary-mean-inputs`,bindings:[{name:`observedView`,view:t,type:`f32`,access:`read`},{name:`matrix`,view:m,type:`f32`,access:`read_write`},{name:`finiteFlags`,view:h,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`const ROWS: u32 = ${d}u;
${T}`,body:`let value = observedView[observedViewOffset + index];
  let finite = isFiniteFloat(value);
  matrix[matrixOffset + index] = select(0.0, value, finite);
  finiteFlags[finiteFlagsOffset + index] = u32(finite);`}),...x(e,{id:`${l}-geary-mean`,operation:L,matrix:m,rows:d,blockCount:Math.ceil(d/D),first:0,count:1,totals:_}),...new o({id:`${l}-geary-finite-count`,input:h,output:v,operation:`sum`}).getCommandNodes(e),s(e,{id:`${l}-geary-classes`,operation:L,variant:n?`geary-classes-adjusted`:`geary-classes`,bindings:[{name:`observedView`,view:t,type:`f32`,access:`read`},{name:`compactX`,view:r,type:`f32`,access:`read`},{name:`rowPositions`,view:a,type:`u32`,access:`read`},{name:`sums`,view:g,type:`u32`,access:`read`},{name:`parameters`,view:u.parameters,type:`u32`,access:`read`},n?{name:`adjustedPValues`,view:n,type:`f32`,access:`read`}:{name:`exceedances`,view:u.output.exceedances,type:`u32`,access:`read`},...!n&&c?[{name:`permutationCounts`,view:c,type:`u32`,access:`read`}]:[],{name:`classes`,view:f,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`${S(u.maximumPermutations)}
${n?``:ce}
const INVALID_POSITION: u32 = ${E}u;
const NOT_TESTED: u32 = ${z}u;
${T}`,body:`let value = observedView[observedViewOffset + index];
  let position = rowPositions[rowPositionsOffset + index];
  let mean = divideBySpatialCount(bitcast<f32>(sums[sumsOffset]), sums[sumsOffset + 1u]);
  ${n?``:`let count = exceedances[exceedancesOffset + index];`}
  var code = 0u;
  if (isFiniteFloat(value) && position != INVALID_POSITION && ${n?`isFiniteFloat(adjustedPValues[adjustedPValuesOffset + index]) && `:`count != NOT_TESTED && `}isFiniteFloat(mean)) {
    if (!(${w})) {
      code = ${B.notSignificant}u;
    } else if (value < mean) {
      let focus = compactX[compactXOffset + position];
      code = select(select(0u, ${B.lowLow}u, focus < 0.0), ${B.highHigh}u, focus > 0.0);
    } else if (value > mean) {
      code = ${B.negativeAssociation}u;
    }
  }
  classes[classesOffset + index] = code;`})]}};export{H as n,ce as r,me as t};