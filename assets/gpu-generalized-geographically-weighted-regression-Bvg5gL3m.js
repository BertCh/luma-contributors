import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,h as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{o as a,s as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as c,r as l,u}from"./wgsl-common-BKrfDSni.js";import{C as d,D as f,F as p,N as m,O as h,_ as g,j as _,v,w as y,x as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as x,b as S,v as C}from"./spatial-context-DmS4L1rK.js";import{a as w,i as T,l as E,n as D,o as O,r as k,s as A,t as j}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as ee}from"./gwr-scalability-utils-BLP4NZ7k.js";import{n as M}from"./spatial-regression-solve-BI7Ti-Za.js";var N=4096,P=1024,F=`2.384185791015625e-7`,I=4294967294,L=16777216,R=65536,z=34028234663852886e22;function B(e){let t=Math.ceil(e/256),n=Math.ceil(t/256),r=t>256;return{tileCount:t,mergedTileCount:n,finalTileCount:r?n:t,usesParallelMerge:r}}var V=4,H=`${l}\n${u}`,te=`fn getPoissonDeviance(observed: f32, linear: f32) -> f32 {
  let mean = exp(linear);
  if (observed == 0.0) { return 2.0 * mean; }
  let relativeDifference = (mean - observed) / observed;
  if (abs(relativeDifference) < 0.125) {
    var power = relativeDifference * relativeDifference;
    var series = 0.0;
    for (var degree = 2u; degree <= 12u; degree++) {
      series += select(-power, power, degree % 2u == 0u) / f32(degree);
      power *= relativeDifference;
    }
    return 2.0 * observed * series;
  }
  return 2.0 * (observed * (log(observed) - linear) - observed + mean);
}`,U=`GPUGeneralizedGeographicallyWeightedRegression`;function W(e,t){let{id:r,props:i}=t,c=i.bandwidthSelection,l=c.method===`golden-section`,u=l||c.criterion===`aicc`,d=l?c.maximumIterations??24:1,p=l?2*d:c.bandwidths.length,m=i.response.length,h=i.predictorCount+1,g=B(m),{tileCount:_}=g,v=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read`}),y=(e,t,n=`f32`)=>({name:e,view:t,type:n,access:`read_write`});f(r,e,[...Object.values(c.output).filter(e=>e!==void 0),...Object.values(c.status??{}).filter(e=>e!==void 0),...l?[c.parameters]:[]]);let b=(t,i)=>n(e,`${r}-${t}`,`float32`,i),x=b(`selected-parameters`,3),S=l?void 0:b(`candidate-values`,p),C=b(`selection-fit-state`,Math.min(m,R)*(2*h+4)+1),w=a(e,{id:`${r}-selection-focus-dispatch`,operation:U,shapes:[[Math.min(m,R),256]]}),T=b(`selection-coefficients`,m*h),E=b(`selection-fitted`,m),D=n(e,`${r}-selection-codes`,`uint32`,m),O=n(e,`${r}-selection-iterations`,`uint32`,m),k=n(e,`${r}-selection-eligible`,`uint32`,m),A=b(`selection-tile-scores`,_*4),j=b(`selection-merged-scores`,g.mergedTileCount*4),ee=u?b(`selection-errors`,m*h):void 0,M=u?b(`selection-influence`,m):void 0,N=Y(e,`${r}-selection`,i,t.sphereRadius,i.family===`poisson`?`responseValue >= 0.0 && floor(responseValue) == responseValue`:`responseValue == 0.0 || responseValue == 1.0`),P={...i,...N.props},F=[...N.nodes];F.push(o(e,{id:`${r}-selection-eligible`,operation:U,invocationCount:m,bindings:[...Z(P),y(`eligible`,k,`u32`)],declarations:Q(P,{sphereRadius:t.sphereRadius}),body:`let observed = response[responseOffset + index];
      eligible[eligibleOffset + index] = select(0u, 1u, included(index) &&
        (${i.family===`poisson`?`observed >= 0.0 && floor(observed) == observed`:`observed == 0.0 || observed == 1.0`}));`}));let I=l?b(`search-state`,11):void 0,L=l?a(e,{id:`${r}-search-dispatch`,operation:U,shapes:[[Math.min(m,R)],[1],[_],[g.mergedTileCount]]}):void 0,z=c.output.evaluatedBandwidths?[y(`history`,c.output.evaluatedBandwidths)]:[];F.push(o(e,{id:`${r}-selection-init`,operation:U,invocationCount:p,bindings:[y(`scores`,c.output.scores),y(`parameters`,x),y(`focalDispatch`,w.view,`u32`),...S?[y(`candidateValues`,S)]:[],...z,...l?[v(`bounds`,c.parameters),y(`state`,I),L.binding]:[]],declarations:H,body:`scores[scoresOffset + index] = getNaN();
      ${l?``:`let values = array<f32, ${p}>(${c.bandwidths.map(s).join(`, `)}); candidateValues[candidateValuesOffset + index] = values[index];`}
      ${z.length?`history[historyOffset + index] = getNaN();`:``}
      if (index != 0u) { return; }
      parameters[parametersOffset + 2u] = 0.0;
      // Initialize once, unconditionally, so skipped candidates never see stale transient alias data.
      // Every completed candidate disarms this same record before the next candidate uses it.
      focalDispatch[focalDispatchOffset] = 0u;
      focalDispatch[focalDispatchOffset + 1u] = 1u;
      focalDispatch[focalDispatchOffset + 2u] = 1u;
    ${l?`
    for (var slot = 0u; slot < 11u; slot++) { state[stateOffset + slot] = 0.0; }
    let lower = bounds[boundsOffset]; let upper = bounds[boundsOffset + 1u];
    let tolerance = bounds[boundsOffset + 2u];
    var valid = isFiniteBits(lower) && isFiniteBits(upper) && lower > 0.0 && lower < upper &&
      isFiniteBits(tolerance) && tolerance > 0.0;
    ${i.bandwidthMode===`adaptive`?`valid = valid && floor(lower) == lower && floor(upper) == upper && upper <= ${i.maximumNeighborCount??128}.0;`:``}
    state[stateOffset] = lower; state[stateOffset + 1u] = upper;
    state[stateOffset + 2u] = ${i.bandwidthMode===`adaptive`?`round(`:``}lower + 0.38197 * (upper - lower)${i.bandwidthMode===`adaptive`?`)`:``};
    state[stateOffset + 3u] = ${i.bandwidthMode===`adaptive`?`round(`:``}upper - 0.38197 * (upper - lower)${i.bandwidthMode===`adaptive`?`)`:``};
    ${i.bandwidthMode===`adaptive`?`if (upper - lower <= ${V}.0) {
      state[stateOffset + 9u] = 1.0;
      state[stateOffset + 2u] = lower; state[stateOffset + 3u] = min(lower + 1.0, upper);
    }`:``}
    state[stateOffset + 4u] = getNaN(); state[stateOffset + 5u] = 3.402823e38;
    state[stateOffset + 8u] = select(0.0, 1.0, valid);
    if (valid) { ${L.armWGSL} } else { ${L.disarmWGSL} }
    `:``}`}));let W=(t,n)=>{F.push(o(e,{id:`${r}-candidate-${t}-parameters`,operation:U,invocationCount:1,...n?.getGate(1)??{},bindings:[v(`source`,i.parameters),y(`parameters`,x),...I?[v(`state`,I)]:[v(`candidateValues`,S)],...z],body:`let candidateSlot = u32(parameters[parametersOffset + 2u]);
        parameters[parametersOffset] = ${l?`state[stateOffset + 2u + candidateSlot % 2u]`:`candidateValues[candidateValuesOffset + candidateSlot]`};
        parameters[parametersOffset + 1u] = source[sourceOffset + 1u];
        ${z.length?`history[historyOffset + candidateSlot] = parameters[parametersOffset];`:``}`})),F.push(...J(e,{...P,id:`${r}-candidate-${t}`,bandwidthSelection:void 0,inference:u?{standardErrors:ee,influence:M}:void 0,leaveOneOut:!u,predictExcluded:!1,parameters:x,output:{coefficients:T,fitted:E,status:{codes:D,iterationCount:O}}},{fittedScale:`link`,gridSetup:N,gate:n,fits:C,focusGate:w})),F.push(o(e,{id:`${r}-candidate-${t}-deviance`,operation:U,invocationCount:_,...n?.getGate(2)??{},bindings:[v(`response`,i.response),v(`fitted`,E),v(`codes`,D,`u32`),v(`eligible`,k,`u32`),...M?[v(`influence`,M)]:[],y(`tiles`,A)],declarations:`${H}\n${i.family===`poisson`?te:``}`,body:`var deviance = 0.0; var trace = 0.0; var count = 0.0; var failed = 0.0;
        let endRow = min((index + 1u) * 256u, ${m}u);
        for (var row = index * 256u; row < endRow; row++) {
          if (eligible[eligibleOffset + row] == 0u) { continue; }
          count += 1.0;
          if (codes[codesOffset + row] != 0u) { failed += 1.0; continue; }
          let observed = response[responseOffset + row]; let linear = fitted[fittedOffset + row];
          ${i.family===`poisson`?`let score = getPoissonDeviance(observed, linear);`:`let opposed = select(linear, -linear, observed == 1.0);
          let score = 2.0 * (max(opposed, 0.0) + log(1.0 + exp(-abs(opposed))));`}
          if (!isFiniteBits(score)) { failed += 1.0; continue; }
          deviance += max(0.0, score);
          ${M?`let leverage = influence[influenceOffset + row];
          if (!isFiniteBits(leverage)) { failed += 1.0; } else { trace += leverage; }`:``}
        }
        let base = tilesOffset + index * 4u;
        tiles[base] = deviance; tiles[base + 1u] = trace;
        tiles[base + 2u] = count; tiles[base + 3u] = failed;`}));let a=A;g.usesParallelMerge&&(a=j,F.push(o(e,{id:`${r}-candidate-${t}-merge-scores`,operation:U,invocationCount:g.finalTileCount,...n?.getGate(3)??{},bindings:[v(`tiles`,A),y(`totals`,a)],body:`var totalsValue = vec4f(0.0);
        let endTile = min((index + 1u) * 256u, arrayLength(&tiles) / 4u);
        for (var tile = index * 256u; tile < endTile; tile++) {
          let base = tilesOffset + tile * 4u;
          totalsValue += vec4f(tiles[base], tiles[base + 1u], tiles[base + 2u], tiles[base + 3u]);
        }
        for (var component = 0u; component < 4u; component++) {
          totals[totalsOffset + index * 4u + component] = totalsValue[component];
        }`}))),F.push(o(e,{id:`${r}-candidate-${t}-score`,operation:U,invocationCount:1,...n?.getGate(1)??{},bindings:[v(`tiles`,a),y(`scores`,c.output.scores),y(`parameters`,x)],declarations:H,body:`var deviance = 0.0; var trace = 0.0; var count = 0.0; var failed = 0.0;
        // Fixed order: increasing rows within 256-row tiles, increasing adjacent tiles within
        // 256-tile groups when needed, then increasing groups. Each invocation adds at most 256
        // values, avoiding the float32 drift of a serial sum of 4,096 non-integer tile scores.
        let totalCount = (arrayLength(&tiles) - tilesOffset) / 4u;
        for (var tile = 0u; tile < 256u; tile++) {
          if (tile >= totalCount) { break; }
          let base = tilesOffset + tile * 4u;
          deviance += tiles[base]; trace += tiles[base + 1u];
          count += tiles[base + 2u]; failed += tiles[base + 3u];
        }
        var score = getNaN();
        if (failed == 0.0 && count > 0.0 ${u?`&& count > trace + 1.0`:``}) {
          score = ${u?`deviance + 2.0 * trace + 2.0 * trace * (trace + 1.0) / (count - trace - 1.0)`:`deviance / count`};
        }
        let candidateSlot = u32(parameters[parametersOffset + 2u]);
        scores[scoresOffset + candidateSlot] = score;
        parameters[parametersOffset + 2u] += 1.0;`}))};if(l)for(let t=0;t<d;t++)W(2*t,L),W(2*t+1,L),F.push(o(e,{id:`${r}-search-${t}-iterate`,operation:U,invocationCount:1,bindings:[v(`scores`,c.output.scores),v(`parameters`,x),v(`bounds`,c.parameters),y(`state`,I),L.binding],declarations:`${H}
fn getFeasibilityFraction(ordinal: u32) -> f32 {
  let levelSize = 1u << firstLeadingBit(ordinal);
  return f32(2u * (ordinal - levelSize) + 1u) / f32(2u * levelSize);
}`,body:`if (state[stateOffset + 8u] == 0.0) { return; }
          let candidateSlot = u32(parameters[parametersOffset + 2u]);
          let firstScore = scores[scoresOffset + candidateSlot - 2u];
          let secondScore = scores[scoresOffset + candidateSlot - 1u];
          let firstValid = isFiniteBits(firstScore); let secondValid = isFiniteBits(secondScore);
          let chooseFirst = firstValid && (!secondValid || firstScore <= secondScore);
          let winner = select(state[stateOffset + 3u], state[stateOffset + 2u], chooseFirst);
          let winnerScore = select(secondScore, firstScore, chooseFirst);
          if ((firstValid || secondValid) && winnerScore < state[stateOffset + 5u]) {
            state[stateOffset + 4u] = winner; state[stateOffset + 5u] = winnerScore;
          }
          state[stateOffset + 6u] += 1.0;
          var lower = state[stateOffset]; var upper = state[stateOffset + 1u];
          var first = state[stateOffset + 2u]; var second = state[stateOffset + 3u];
          var mode = state[stateOffset + 9u];
          var converged = false; var finished = false;
          if (mode == 1.0) {
            // Every integer in this bracket must be scored before claiming convergence.
            finished = second >= upper;
            converged = finished && isFiniteBits(state[stateOffset + 4u]);
            if (!finished) { first = second + 1.0; second = min(first + 1.0, upper); }
          } else if (mode == 2.0) {
            // Invalid interiors imply no ordering. Keep the bracket, probe both endpoints first,
            // then cover it by a breadth-first dyadic sequence. Report budget exhaustion, not
            // convergence, since feasibility probes do not establish a minimizing bracket.
            let ordinal = u32(state[stateOffset + 10u]) + 1u;
            first = lower + (upper - lower) * getFeasibilityFraction(ordinal);
            second = lower + (upper - lower) * getFeasibilityFraction(ordinal + 1u);
            state[stateOffset + 10u] += 2.0;
          } else if (!firstValid && !secondValid) {
            // Never discard either side of an unordered pair of invalid scores.
            ${i.bandwidthMode===`adaptive`?`mode = 1.0; first = lower; second = min(first + 1.0, upper);`:`mode = 2.0; first = lower; second = upper;`}
          } else {
            let previousFirst = first; let previousSecond = second;
            let closeScores = firstValid && secondValid && first != second &&
              abs(firstScore - secondScore) <= bounds[boundsOffset + 2u];
            if (chooseFirst) {
              upper = previousSecond;
              first = ${i.bandwidthMode===`adaptive`?`round(`:``}lower + 0.38197 * (upper - lower)${i.bandwidthMode===`adaptive`?`)`:``};
              second = previousFirst;
            } else {
              lower = previousFirst;
              first = previousSecond;
              second = ${i.bandwidthMode===`adaptive`?`round(`:``}upper - 0.38197 * (upper - lower)${i.bandwidthMode===`adaptive`?`)`:``};
            }
            ${i.bandwidthMode===`adaptive`?`if (closeScores || upper - lower <= ${V}.0 ||
                first >= second || first <= lower || second >= upper) {
              mode = 1.0; first = lower; second = min(first + 1.0, upper);
            }`:`converged = closeScores || first == second; finished = converged;`}
          }
          state[stateOffset + 9u] = mode;
          state[stateOffset] = lower; state[stateOffset + 1u] = upper;
          state[stateOffset + 2u] = first; state[stateOffset + 3u] = second;
          if (converged) { state[stateOffset + 7u] = 1.0; }
          if (finished || state[stateOffset + 6u] >= ${d}.0) {
            state[stateOffset + 8u] = 0.0; ${L.disarmWGSL}
          }`}));else c.bandwidths.forEach((e,t)=>W(t));let G=Object.entries(c.status??{}).filter(e=>e[1]!==void 0).map(([e,t])=>y(e,t,`u32`));return F.push(o(e,{id:`${r}-select-bandwidth`,operation:U,invocationCount:1,bindings:[v(`scores`,c.output.scores),y(`bandwidth`,c.output.bandwidth),y(`status`,c.output.status,`u32`),y(`parameters`,x),...I?[v(`state`,I)]:[],...G],declarations:H,body:`var chosen = getNaN(); var best = 3.402823e38;
      ${l?`chosen = state[stateOffset + 4u];`:c.bandwidths.map((e,t)=>`if (isFiniteBits(scores[scoresOffset + ${t}u]) && scores[scoresOffset + ${t}u] < best) {
          best = scores[scoresOffset + ${t}u]; chosen = ${s(e)};
        }`).join(`
`)}
      bandwidth[bandwidthOffset] = chosen; parameters[parametersOffset] = chosen;
      status[statusOffset] = select(1u, 0u, isFiniteBits(chosen));
      ${c.status?.iterationCount?`iterationCount[iterationCountOffset] = ${l?`u32(state[stateOffset + 6u])`:`1u`};`:``}
      ${c.status?.converged?`converged[convergedOffset] = ${l?`u32(state[stateOffset + 7u])`:`select(0u, 1u, isFiniteBits(chosen))`};`:``}
      ${c.status?.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = ${l?`select(0u, 1u, state[stateOffset + 6u] >= ${d}.0 && state[stateOffset + 7u] == 0.0)`:`0u`};`:``}`})),F.push(o(e,{id:`${r}-selected-tolerance`,operation:U,invocationCount:1,bindings:[v(`source`,i.parameters),y(`parameters`,x)],body:`parameters[parametersOffset + 1u] = source[sourceOffset + 1u];`})),F.push(...J(e,{...P,id:`${r}-selected-fit`,bandwidthSelection:void 0,parameters:x},{gridSetup:N,fits:C,focusGate:w})),F}var G=65536,K=1048576,q=class{id;spatialContext;estimatedCommandNodeCount;sphereRadius;props;fittedScale;constructor(t,n=`response`){this.fittedScale=n,t=ne(t);let i={...t,indexGridSize:t.indexGridSize||void 0};this.id=i.id??`generalized-geographically-weighted-regression`,this.spatialContext=S(this.id,i.spatialContext,{...x,measure:`distance`}),this.sphereRadius=this.spatialContext.metric===`great-circle`?C(this.spatialContext):null,this.sphereRadius!==null&&b(this.id,`spatialContext.sphereRadius`,this.sphereRadius,Number.MIN_VALUE,z),t.indexGridSize===void 0&&i.response.length>65536&&this.sphereRadius===null&&(i.kernel===`bisquare`||i.gaussianCutoff!==void 0)&&(i.indexGridSize=A(i.response.length)),this.props=Object.freeze(i);let a=!!i.indexGridSize&&(i.kernel===`bisquare`||i.gaussianCutoff!==void 0);X(this.id,i,this.sphereRadius!==null,a?L:K),e(this.id,!i.bandwidthMode||[`fixed`,`adaptive`].includes(i.bandwidthMode),`bandwidthMode must be fixed or adaptive`);let o=i.maximumNeighborCount??128;g(this.id,`maximumNeighborCount`,o,1,128),e(this.id,[`poisson`,`logistic`].includes(i.family),`family must be poisson or logistic`),i.offset&&(_(i.offset,[`float32`],this.id),m(this.id,`offset`,i.offset,i.response.length));let s=i.response.length,c=i.bandwidthSelection,l=0;if(c){e(this.id,!i.leaveOneOut,`leaveOneOut must be false with bandwidthSelection`),e(this.id,!c.method||[`grid`,`golden-section`].includes(c.method),`bandwidthSelection.method must be grid or golden-section`),c.method===`golden-section`?(g(this.id,`bandwidthSelection.maximumIterations`,c.maximumIterations??24,1,64),_(c.parameters,[`float32`],this.id),m(this.id,`bandwidthSelection.parameters`,c.parameters,3),e(this.id,!c.criterion||c.criterion===`aicc`,`golden-section bandwidthSelection.criterion must be aicc`),l=2*(c.maximumIterations??24)):(g(this.id,`bandwidthSelection.bandwidths.length`,c.bandwidths.length,2,32),e(this.id,!c.criterion||[`loo-deviance`,`aicc`].includes(c.criterion),`bandwidthSelection.criterion must be loo-deviance or aicc`),c.bandwidths.forEach((e,t)=>{b(this.id,`bandwidthSelection.bandwidths[${t}]`,e,Number.MIN_VALUE,z),i.bandwidthMode===`adaptive`&&g(this.id,`bandwidthSelection.bandwidths[${t}]`,e,1,o)}),l=c.bandwidths.length),a||c.method!==`golden-section`&&c.criterion!==`aicc`||g(this.id,`bandwidthSelection AICc rows`,s,1,N);for(let[e,t]of Object.entries(c.output))(e!==`evaluatedBandwidths`||t)&&(_(t,[e===`status`?`uint32`:`float32`],this.id),m(this.id,`bandwidthSelection.output.${e}`,t,e===`scores`||e===`evaluatedBandwidths`?l:1));for(let[e,t]of Object.entries(c.status??{}))t&&(_(t,[`uint32`],this.id),m(this.id,`bandwidthSelection.status.${e}`,t,1))}c&&h(this.id,`bandwidthSelection final score partials`,B(s).finalTileCount,256);let u=Math.ceil(s/R),d=i.indexGridSize?P:0;this.estimatedCommandNodeCount=d+1+3*u+(c?l*(3*u+8)+8:0),v(this.id,this.estimatedCommandNodeCount),i.inference&&(_(i.inference.standardErrors,[`float32`],this.id),_(i.inference.influence,[`float32`],this.id),m(this.id,`inference.standardErrors`,i.inference.standardErrors,s*(i.predictorCount+1)),m(this.id,`inference.influence`,i.inference.influence,s));for(let[e,t]of Object.entries($(i.output)))_(t,[e===`coefficients`||e===`fitted`?`float32`:`uint32`],this.id),m(this.id,`output.${e}`,t,s*(e===`coefficients`?i.predictorCount+1:1));let f=[...Object.entries($(i.output)).map(([e,t])=>[`output.${e}`,t]),...Object.entries(i.inference??{}).map(([e,t])=>[`inference.${e}`,t]),...Object.entries(c?.output??{}).map(([e,t])=>[`bandwidthSelection.output.${e}`,t]),...Object.entries(c?.status??{}).map(([e,t])=>[`bandwidthSelection.status.${e}`,t])].filter(e=>e[1]!==void 0),w=[[...Object.keys($(i.output)).map(e=>`output.${e}`),...Object.keys(i.inference??{}).map(e=>`inference.${e}`)],[`bandwidthSelection.output.scores`,`bandwidthSelection.output.evaluatedBandwidths`],[`bandwidthSelection.output.scores`,`bandwidthSelection.output.bandwidth`,`bandwidthSelection.output.status`,...Object.keys(c?.status??{}).map(e=>`bandwidthSelection.status.${e}`)]];for(let t=0;t<f.length;t++){let[n,i]=f[t],a=i.buffer.defaultBuffer?p(i.buffer.defaultBuffer):i.buffer;for(let[o,s]of f.slice(t+1)){let t=s.buffer.defaultBuffer?p(s.buffer.defaultBuffer):s.buffer,c=w.some(e=>e.includes(n)&&e.includes(o)),l=r(i),u=r(s),d=a===t&&(c?l.offset<u.offset+u.size&&u.offset<l.offset+l.size:i.byteOffset<s.byteOffset+s.length*4&&s.byteOffset<i.byteOffset+i.length*4);e(this.id,!d,`${n} and ${o} output ranges must not overlap`)}}y(this.id,f.map(([,e])=>e),[...Z(i).map(e=>e.view),...i.bandwidthSelection?.method===`golden-section`?[i.bandwidthSelection.parameters]:[]])}getCommandNodes(e,t={}){let{id:i,props:s}=this,l=s.response.length,u=s.predictorCount+1,p=s.maximumIterations??32,m=u+3+(s.inference?u+1:0),h=Math.min(l,R),g=Math.ceil(l/h),_=s.bandwidthSelection,v=[...Z(s).map(e=>e.view),...Object.values($(s.output)),...Object.values(s.inference??{}),...Object.values(_?.output??{}),...Object.values(_?.status??{}),..._?.method===`golden-section`?[_.parameters]:[],t.fits,t.focusGate?.view,t.gridSetup?.grid?.cellOffsets,t.gridSetup?.grid?.sortedIds].filter(e=>e!==void 0);f(i,e,v);for(let t of v)d(e.device,i,`view binding`,r(t).size,`reduce rows or predictorCount`);let y=[[`fit state`,(h*(_?2*u+4:m)+1)*4],[`focus dispatch`,12]];_&&y.push([`selection coefficients/errors`,l*u*4],[`selection fitted/codes/iterations/eligible/influence`,l*4],[`selection tile scores`,B(l).tileCount*16],[`selection merged scores`,B(l).mergedTileCount*16],[`selection parameters/search/gate`,128]),y.push(...ee(l,s.indexGridSize??null));for(let[t,n]of y)d(e.device,i,t,n,`reduce rows, predictorCount or indexGridSize`);if(_)return W(e,this);let b=t.fits??n(e,`${i}-fits`,`float32`,h*m+1),x=t.gridSetup??Y(e,i,s,this.sphereRadius,s.family===`poisson`?`responseValue >= 0.0 && floor(responseValue) == responseValue`:`responseValue == 0.0 || responseValue == 1.0`),S={...s,response:x.props.response,mask:x.props.mask},C=[...Z(S),...x.grid?[{name:`cellOffsets`,view:x.grid.cellOffsets,type:`u32`,access:`read`},{name:`sortedIds`,view:x.grid.sortedIds,type:`u32`,access:`read`}]:[]],w={sphereRadius:this.sphereRadius,grid:s.indexGridSize},T=s.bandwidthMode===`adaptive`&&!!s.indexGridSize,O=(s.maximumNeighborCount??128)+ +!!s.leaveOneOut,k=e=>`{\n${j(e,!!s.indexGridSize,`included(row) && responseValid(row)`)}\n}`,A=`${Q(S,w)}\n${w.grid?``:c}\n${M(u,25)}\n${D(u)}
${T?`const MAXIMUM_NEIGHBORS: u32 = ${O}u;\nconst SENTINEL: f32 = 3.0e38;\n${E()}`:``}
fn responseValid(row: u32) -> bool {
  let responseValue = response[responseOffset + row];
  return ${s.family===`poisson`?`responseValue >= 0.0 && floor(responseValue) == responseValue`:`responseValue == 0.0 || responseValue == 1.0`};
}
// IRLS runs in a design basis centered on the focal row and scaled by the largest in-bandwidth
// deviation, so large mean-to-spread predictors (years, dollars, projected coordinates) keep the
// information matrix well conditioned in float32. Coefficients are mapped back at the end.
var<private> centerValues: array<f32, ${u}>;
var<private> scaleValues: array<f32, ${u}>;
fn designValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return (predictor(row, column) - centerValues[column]) / scaleValues[column];
}
fn linearPredictor(row: u32, coefficients: ptr<function, array<f32, ${u}>>) -> f32 {
  var value = ${s.offset?`offsets[offsetsOffset + row]`:`0.0`};
  for (var column = 0u; column < ${u}u; column++) { value += (*coefficients)[column] * designValue(row, column); }
  return value;
}
// Symmetric diagonal equilibration of the lower-triangular information, then Cholesky (shared with GWR).
fn factorInformation(information: ptr<function, array<f32, ${u*u}>>, equilibration: ptr<function, array<f32, ${u}>>) -> bool {
  return factorEquilibrated_${u}(information, equilibration);
}
fn solveInformation(information: ptr<function, array<f32, ${u*u}>>, equilibration: ptr<function, array<f32, ${u}>>, vector: ptr<function, array<f32, ${u}>>) {
  solveEquilibrated_${u}(information, equilibration, vector);
}
fn meanResponse(linear: f32) -> f32 {
  return ${s.family===`poisson`?`exp(linear)`:`select(exp(linear) / (1.0 + exp(linear)), 1.0 / (1.0 + exp(-linear)), linear >= 0.0)`};
}
fn varianceResponse(linear: f32) -> f32 {
  ${s.family===`poisson`?`return exp(linear);`:`let tail = exp(-abs(linear)); return tail / ((1.0 + tail) * (1.0 + tail));`}
}
fn logLikelihood(focus: u32, bandwidth: f32, coefficients: ptr<function, array<f32, ${u}>>) -> f32 {
  var likelihood = 0.0;
  let origin = getPosition(focus);
  ${k(`let weight = spatialWeight(focus, row, bandwidth); if (!(weight > 0.0)) { continue; }
    let linear = linearPredictor(row, coefficients);
    if (!isFiniteBits(linear) || abs(linear) > ${s.family===`poisson`?`30.0`:`80.0`}) { return getNaN(); }
    let responseValue = response[responseOffset + row];
    likelihood += weight * (${s.family===`poisson`?`responseValue * linear - exp(linear)`:`responseValue * linear - max(linear, 0.0) - log(1.0 + exp(-abs(linear)))`});`)}
  return likelihood;
}`,N=t.gridSetup?[]:[...x.nodes],P=t.focusGate??a(e,{id:`${i}-focus-dispatch`,operation:`GPUGeneralizedGeographicallyWeightedRegression`,shapes:[[h,256]]});N.push(o(e,{id:`${i}-focus-init`,operation:`GPUGeneralizedGeographicallyWeightedRegression`,invocationCount:1,...t.gate?.getGate(1)??{},bindings:[{name:`fits`,view:b,type:`f32`,access:`read_write`},P.binding],body:`fits[fitsOffset] = 0.0; ${P.armWGSL}`}));for(let n=0;n<g;n++){let r=g>1?`-tile${n}`:``;N.push(o(e,{id:`${i}-fit${r}`,operation:`GPUGeneralizedGeographicallyWeightedRegression`,variant:s.family,invocationCount:h,workgroupSize:256,...P.getGate(0),bindings:[...C,{name:`fits`,view:b,type:`f32`,access:`read_write`}],declarations:A,body:`let focus = index + u32(fits[fitsOffset]);
if (focus >= ROW_COUNT) { return; }
let base = fitsOffset + 1u + index * ${m}u;
for (var column = 0u; column < ${m}u; column++) { fits[base + column] = getNaN(); }
fits[base + ${u+1}u] = 1.0; fits[base + ${u+2}u] = 0.0;
if (${s.predictExcluded?`!queryValid(focus)`:`!included(focus) || !responseValid(focus)`}) { return; }
var bandwidth = parameters[parametersOffset]; let tolerance = parameters[parametersOffset + 1u];
if (!(bandwidth > 0.0) || !isFiniteBits(bandwidth) || !(tolerance > 0.0) || !isFiniteBits(tolerance)) { fits[base + ${u+1}u] = 4.0; return; }
${s.bandwidthMode===`adaptive`?`
if (floor(bandwidth) != bandwidth || bandwidth > ${s.maximumNeighborCount??128}.0) { fits[base + ${u+1}u] = 4.0; return; }
let neighborCount = u32(bandwidth);
${T?`// The grid holds the eligible rows; with leave-one-out the focus is one of them (distance 0), so
// the kth neighbor excluding it is entry k of the ring list.
let ringCount = neighborCount + select(0u, 1u, ${s.leaveOneOut?`included(focus) && responseValid(focus)`:`false`});
var ringList: array<f32, ${O}>;
selectNeighborDistances(focus, ringCount, &ringList);
if (ringList[ringCount - 1u] >= SENTINEL) { fits[base + ${u+1}u] = 2.0; return; }
bandwidth = sqrt(ringList[ringCount - 1u]) * 1.00001;`:`var distances: array<f32, ${s.maximumNeighborCount??128}>;
for (var neighbor = 0u; neighbor < neighborCount; neighbor++) { distances[neighbor] = 3.402823e38; }
var eligibleCount = 0u;
for (var row = 0u; row < ${l}u; row++) {
  if (!included(row) || !responseValid(row) ${s.leaveOneOut?`|| row == focus`:``}) { continue; }
  let distance = getDistance(getPosition(focus), getPosition(row));
  if (!isFiniteBits(distance)) { fits[base + ${u+1}u] = 4.0; return; }
  eligibleCount++;
  var candidateDistance = distance;
  for (var neighbor = 0u; neighbor < neighborCount; neighbor++) {
    if (candidateDistance < distances[neighbor]) { let previous = distances[neighbor]; distances[neighbor] = candidateDistance; candidateDistance = previous; }
  }
}
if (eligibleCount < neighborCount) { fits[base + ${u+1}u] = 2.0; return; }
bandwidth = distances[neighborCount - 1u] * 1.00001;`}
// A zero kth distance has no positive distance scale; never invent a coordinate-unit floor.
if (!(bandwidth > 0.0)) { fits[base + ${u+1}u] = 2.0; return; }
if (!isFiniteBits(bandwidth)) { fits[base + ${u+1}u] = 4.0; return; }
`:``}
var positiveCount = 0u; var responseSum = 0.0; var zeroResponseCount = 0u;
${s.family===`poisson`?`var weightedResponseSum = 0.0; var weightedExposureSum = 0.0; var exposureAnchor = 0.0; var minimumOffset = 0.0; var maximumOffset = 0.0;`:``}
var minimumZeroValues: array<f32, ${u}>;
var maximumZeroValues: array<f32, ${u}>;
var minimumPositiveValues: array<f32, ${u}>;
var maximumPositiveValues: array<f32, ${u}>;
let origin = getPosition(focus);
for (var column = 1u; column < ${u}u; column++) {
  centerValues[column] = predictor(focus, column); scaleValues[column] = 0.0;
  minimumZeroValues[column] = bitcast<f32>(0x7f7fffffu);
  maximumZeroValues[column] = -bitcast<f32>(0x7f7fffffu);
  minimumPositiveValues[column] = bitcast<f32>(0x7f7fffffu);
  maximumPositiveValues[column] = -bitcast<f32>(0x7f7fffffu);
}
${k(`let localWeight = spatialWeight(focus, row, bandwidth); if (!(localWeight > 0.0)) { continue; }
  let observed = response[responseOffset + row];
  // A prediction-only focus must not set the conditioning of the training information matrix.
  if (positiveCount == 0u && !(included(focus) && responseValid(focus) && spatialWeight(focus, focus, bandwidth) > 0.0)) {
    for (var column = 1u; column < ${u}u; column++) { centerValues[column] = predictor(row, column); }
  }
  ${s.family===`poisson`?`weightedResponseSum += localWeight * observed;
  let localOffset = ${s.offset?`offsets[offsetsOffset + row]`:`0.0`};
  if (positiveCount == 0u) { exposureAnchor = localOffset; minimumOffset = localOffset; maximumOffset = localOffset; }
  minimumOffset = min(minimumOffset, localOffset);
  maximumOffset = max(maximumOffset, localOffset);
  if (localOffset > exposureAnchor) {
    weightedExposureSum *= exp(exposureAnchor - localOffset);
    exposureAnchor = localOffset;
  }
  weightedExposureSum += localWeight * exp(localOffset - exposureAnchor);`:``}
  positiveCount++; responseSum += observed;
  zeroResponseCount += select(0u, 1u, observed == 0.0);
  for (var column = 1u; column < ${u}u; column++) {
    let value = predictor(row, column);
    scaleValues[column] = max(scaleValues[column], abs(value - centerValues[column]));
    if (observed == 0.0) {
      minimumZeroValues[column] = min(minimumZeroValues[column], value);
      maximumZeroValues[column] = max(maximumZeroValues[column], value);
    } else {
      minimumPositiveValues[column] = min(minimumPositiveValues[column], value);
      maximumPositiveValues[column] = max(maximumPositiveValues[column], value);
    }
  }`)}
for (var column = 1u; column < ${u}u; column++) { if (!(scaleValues[column] > 0.0) || !isFiniteBits(scaleValues[column])) { scaleValues[column] = 1.0; } }
if (positiveCount < ${u}u) { fits[base + ${u+1}u] = 2.0; return; }
if (responseSum == 0.0 ${s.family===`logistic`?`|| responseSum == f32(positiveCount)`:``}) { fits[base + ${u+1}u] = 5.0; return; }
// Raw float32 comparisons certify a single-column threshold without rounded dot products.
// Logistic: the two class intervals touch or are disjoint, with at least one strict move.
// Poisson: every positive-count row is on the threshold; zero-count rows move to one side.
if (zeroResponseCount > 0u) {
  for (var column = 1u; column < ${u}u; column++) {
    let minimumZero = minimumZeroValues[column]; let maximumZero = maximumZeroValues[column];
    let minimumPositive = minimumPositiveValues[column]; let maximumPositive = maximumPositiveValues[column];
    let separatesColumn = ${s.family===`logistic`?`((maximumZero <= minimumPositive) && (minimumZero < minimumPositive || maximumPositive > maximumZero)) ||
      ((maximumPositive <= minimumZero) && (minimumPositive < minimumZero || maximumZero > maximumPositive))`:`(minimumPositive == maximumPositive) &&
      ((minimumZero >= minimumPositive && maximumZero > minimumPositive) ||
       (maximumZero <= minimumPositive && minimumZero < minimumPositive))`};
    if (separatesColumn) { fits[base + ${u+1}u] = 6.0; return; }
  }
}
var coefficients: array<f32, ${u}>;
${s.family===`poisson`?`// Retain the zero start for ordinary scales; a large exposure/count unit mismatch
// needs a scale-aware start before bounded step halving can reach the likelihood basin.
if (weightedResponseSum > 0.0 && weightedExposureSum > 0.0) {
  let initialIntercept = log(weightedResponseSum) - log(weightedExposureSum) - exposureAnchor;
  if (isFiniteBits(initialIntercept) && abs(initialIntercept) > 8.0) { coefficients[0] = initialIntercept; }
}
// With zero slopes, every positive-weight training link must fit the same feasible interval.
// Do not clamp subsequent links: an impossible interval retains the invalid-link diagnostic.
let boundRuntimeZero = bitcast<u32>(parameters[parametersOffset]) & 0x80000000u;
var lowerIntercept = bitcast<f32>(bitcast<u32>(-30.0 - minimumOffset) ^ boundRuntimeZero);
var upperIntercept = bitcast<f32>(bitcast<u32>(30.0 - maximumOffset) ^ boundRuntimeZero);
// Check rounded endpoint reconstruction before clamping; each integer step moves inward.
let lowerLink = bitcast<f32>(bitcast<u32>(lowerIntercept + minimumOffset) ^ boundRuntimeZero);
let upperLink = bitcast<f32>(bitcast<u32>(upperIntercept + maximumOffset) ^ boundRuntimeZero);
if (lowerLink < -30.0) {
  lowerIntercept = bitcast<f32>(select(bitcast<u32>(lowerIntercept) + 1u, bitcast<u32>(lowerIntercept) - 1u, lowerIntercept < 0.0));
}
if (upperLink > 30.0) {
  upperIntercept = bitcast<f32>(select(bitcast<u32>(upperIntercept) - 1u, bitcast<u32>(upperIntercept) + 1u, upperIntercept <= 0.0));
}
if (lowerIntercept <= upperIntercept) {
  coefficients[0] = clamp(coefficients[0], lowerIntercept, upperIntercept);
}`:``}
var state = 3u; var completed = 0u;
for (var iteration = 0u; iteration < ${p}u; iteration++) {
  var information: array<f32, ${u*u}>; var gradient: array<f32, ${u}>;
  var equilibration: array<f32, ${u}>;
  var observations = 0u; var finite = true;
  ${k(`if (!finite) { continue; }
    let spatial = spatialWeight(focus, row, bandwidth); if (!(spatial > 0.0)) { continue; }
    let linear = linearPredictor(row, &coefficients);
    if (!isFiniteBits(linear) || abs(linear) > ${s.family===`poisson`?`30.0`:`80.0`}) { finite = false; continue; }
    let mean = meanResponse(linear); let variance = varianceResponse(linear);
    observations++;
    var design: array<f32, ${u}>;
    for (var column = 0u; column < ${u}u; column++) { design[column] = designValue(row, column); }
    for (var column = 0u; column < ${u}u; column++) {
      gradient[column] += spatial * design[column] * (response[responseOffset + row] - mean);
      for (var other = 0u; other <= column; other++) { information[column * ${u}u + other] += spatial * variance * design[column] * design[other]; }
    }`)}
  if (!finite) { state = 4u; break; }
  if (observations < ${u}u || !factorInformation(&information, &equilibration)) { state = 2u; break; }
  solveInformation(&information, &equilibration, &gradient);
  // Certify only decided moves in the recession cone. A rounding bound rejects ambiguous
  // signs; it never permits an opposing move. Only structurally zero terms establish zero.
  var directionScale = 0.0; var finiteDirection = true;
  for (var column = 0u; column < ${u}u; column++) {
    finiteDirection = finiteDirection && isFiniteBits(gradient[column]);
    directionScale = max(directionScale, abs(gradient[column]));
  }
  var separates = finiteDirection && directionScale > 0.0 && isFiniteBits(directionScale);
  var strictSeparation = false;
  ${k(`if (!(spatialWeight(focus, row, bandwidth) > 0.0) || !separates) { continue; }
    var direction = 0.0; var directionMagnitude = 0.0; var standsStill = true;
    for (var column = 0u; column < ${u}u; column++) {
      let coefficient = gradient[column] / directionScale;
      let term = coefficient * designValue(row, column);
      direction += term; directionMagnitude += abs(term);
      if (coefficient != 0.0) {
        if (column == 0u) { standsStill = false; }
        else if (predictor(row, column) != centerValues[column]) { standsStill = false; }
      }
    }
    let errorBound = ${u+8}.0 * ${F} * directionMagnitude;
    let decided = isFiniteBits(direction) && isFiniteBits(directionMagnitude) && directionMagnitude > 0.0;
    let observed = response[responseOffset + row];
    ${s.family===`logistic`?`let margin = select(-direction, direction, observed == 1.0);
    let movesRight = decided && margin > errorBound;
    separates = standsStill || movesRight;
    strictSeparation = strictSeparation || movesRight;`:`let decreasesZero = decided && direction < -errorBound;
    separates = standsStill || (observed == 0.0 && decreasesZero);
    strictSeparation = strictSeparation || (observed == 0.0 && decreasesZero);`}`)}
  if (separates && strictSeparation) { state = 6u; break; }
  let previousLikelihood = logLikelihood(focus, bandwidth, &coefficients);
  var step = 1.0; var accepted = false; var candidate: array<f32, ${u}>;
  for (var attempt = 0u; attempt < 16u; attempt++) {
    for (var column = 0u; column < ${u}u; column++) { candidate[column] = coefficients[column] + step * gradient[column]; }
    let likelihood = logLikelihood(focus, bandwidth, &candidate);
    if (isFiniteBits(likelihood) && likelihood >= previousLikelihood - 1.0e-6 * max(1.0, abs(previousLikelihood))) { accepted = true; break; }
    step *= 0.5;
  }
  if (!accepted) { state = 4u; break; }
  var change = 0.0;
  for (var column = 0u; column < ${u}u; column++) { change = max(change, abs(candidate[column] - coefficients[column]) / max(1.0, abs(coefficients[column]))); coefficients[column] = candidate[column]; }
  completed += 1u;
  if (change <= tolerance) { state = 0u; break; }
}
if (state == 0u || state == 3u) {
  let focalLinear = linearPredictor(focus, &coefficients);
  // Prediction-only rows do not pass through the training likelihood's numerical checks.
  if (!isFiniteBits(focalLinear)${s.family===`poisson`?` || abs(focalLinear) > 30.0`:``}) {
    fits[base + ${u+1}u] = 4.0;
    fits[base + ${u+2}u] = f32(completed);
    return;
  }
  // Publish the current finite iterate even when the iteration budget is exhausted.
  // Map the centered, scaled coefficients back to the raw predictor basis.
  fits[base + ${u}u] = ${this.fittedScale===`link`?`focalLinear`:`meanResponse(focalLinear)`};
  var intercept = coefficients[0];
  for (var column = 1u; column < ${u}u; column++) {
    fits[base + column] = coefficients[column] / scaleValues[column];
    intercept -= fits[base + column] * centerValues[column];
  }
  fits[base] = intercept;
  ${s.inference?`
  var finalInformation: array<f32, ${u*u}>;
  var finalEquilibration: array<f32, ${u}>;
  ${k(`let spatial = spatialWeight(focus, row, bandwidth); if (!(spatial > 0.0)) { continue; }
    let variance = varianceResponse(linearPredictor(row, &coefficients));
    for (var column = 0u; column < ${u}u; column++) {
      for (var other = 0u; other <= column; other++) { finalInformation[column * ${u}u + other] += spatial * variance * designValue(row, column) * designValue(row, other); }
    }`)}
  if (factorInformation(&finalInformation, &finalEquilibration)) {
    // Raw coefficient c is row c of the affine map A from the centered basis, so its variance
    // solves with A^T e_c and projects each row on its centered design vector.
    for (var column = 0u; column < ${u}u; column++) {
      var inverseColumn: array<f32, ${u}>;
      if (column == 0u) {
        inverseColumn[0] = 1.0;
        for (var other = 1u; other < ${u}u; other++) { inverseColumn[other] = -centerValues[other] / scaleValues[other]; }
      } else {
        inverseColumn[column] = 1.0 / scaleValues[column];
      }
      solveInformation(&finalInformation, &finalEquilibration, &inverseColumn);
      var coefficientVariance = 0.0;
      ${k(`let spatial = spatialWeight(focus, row, bandwidth); if (!(spatial > 0.0)) { continue; }
        let variance = varianceResponse(linearPredictor(row, &coefficients));
        var projection = 0.0;
        for (var other = 0u; other < ${u}u; other++) { projection += inverseColumn[other] * designValue(row, other); }
        coefficientVariance += spatial * spatial * variance * projection * projection;`)}
      fits[base + ${u+3}u + column] = sqrt(max(0.0, coefficientVariance));
    }
    // The focal design vector is (1, 0, ..., 0), so the leverage is the first inverse entry.
    var focalColumn: array<f32, ${u}>;
    focalColumn[0] = 1.0;
    solveInformation(&finalInformation, &finalEquilibration, &focalColumn);
    // A prediction-only query has no response column in the smoother, so its diagonal is zero.
    var focalInfluence = 0.0;
    if (included(focus) && responseValid(focus)) {
      focalInfluence = focalColumn[0] * spatialWeight(focus, focus, bandwidth) * varianceResponse(linearPredictor(focus, &coefficients));
    }
    fits[base + ${2*u+3}u] = focalInfluence;
  }
  `:``}
}
fits[base + ${u+1}u] = f32(state); fits[base + ${u+2}u] = f32(completed);`}),o(e,{id:`${i}-publish${r}`,operation:`GPUGeneralizedGeographicallyWeightedRegression`,variant:`publish`,invocationCount:h,workgroupSize:256,...P.getGate(0),bindings:[{name:`fits`,view:b,type:`f32`,access:`read`},...Object.entries($(s.output)).map(([e,t])=>({name:e,view:t,type:e===`coefficients`||e===`fitted`?`f32`:`u32`,access:`read_write`})),...Object.entries(s.inference??{}).map(([e,t])=>({name:e,view:t,type:`f32`,access:`read_write`}))],body:`let row = index + u32(fits[fitsOffset]);
if (row >= ${l}u) { return; }
let base = fitsOffset + 1u + index * ${m}u;
for (var column = 0u; column < ${u}u; column++) { coefficients[coefficientsOffset + row * ${u}u + column] = fits[base + column]; }
fitted[fittedOffset + row] = fits[base + ${u}u]; status[statusOffset + row] = u32(fits[base + ${u+1}u]); iterations[iterationsOffset + row] = u32(fits[base + ${u+2}u]);
${s.inference?`for (var column = 0u; column < ${u}u; column++) { standardErrors[standardErrorsOffset + row * ${u}u + column] = fits[base + ${u+3}u + column]; } influence[influenceOffset + row] = fits[base + ${2*u+3}u];`:``}`})),N.push(o(e,{id:`${i}-focus-advance${r}`,operation:`GPUGeneralizedGeographicallyWeightedRegression`,invocationCount:1,...t.gate?.getGate(1)??{},bindings:[{name:`fits`,view:b,type:`f32`,access:`read_write`},P.binding],body:`fits[fitsOffset] += ${h}.0;
          let remainingRows = ${l}u - min(${l}u, u32(fits[fitsOffset]));
          dispatch[dispatchOffset] = (min(remainingRows, ${h}u) + 255u) / 256u;`}))}return N}};function J(e,t,n){let r=Reflect.construct(q,[t,n.fittedScale]);return Reflect.apply(r.getCommandNodes,r,[e,n])}function Y(e,t,r,i,a=`true`){if(!r.indexGridSize)return{props:r,grid:void 0,nodes:[]};let s=r.response.length,c=[],u=r.response;r.mask&&(u=n(e,`${t}-masked-response`,`float32`,s),c.push(o(e,{id:`${t}-masked-response`,operation:`GPULocalRegressionGrid`,variant:`masked-response`,invocationCount:s,bindings:[{name:`source`,view:r.response,type:`f32`,access:`read`},{name:`mask`,view:r.mask,type:`u32`,access:`read`},{name:`masked`,view:u,type:`f32`,access:`read_write`}],declarations:l,body:`masked[maskedOffset + index] = select(getNaN(), source[sourceOffset + index], mask[maskOffset + index] != 0u);`})));let d={...r,response:u,mask:void 0},f=n(e,`${t}-grid-positions`,`float32x2`,s);c.push(o(e,{id:`${t}-grid-positions`,operation:`GPULocalRegressionGrid`,variant:`grid-positions`,invocationCount:s,bindings:[...Z(d),{name:`gridPositions`,view:f,type:`f32`,access:`read_write`}],declarations:`${Q(d,{sphereRadius:i})}
fn isTrainingRow(row: u32) -> bool {
  let responseValue = response[responseOffset + row];
  return included(row) && (${a});
}`,body:`let keep = isTrainingRow(index);
  let invalid = getNaN();
  gridPositions[gridPositionsOffset + 2u * index] = select(invalid, positions[positionsOffset + 2u * index], keep);
  gridPositions[gridPositionsOffset + 2u * index + 1u] = select(invalid, positions[positionsOffset + 2u * index + 1u], keep);`}));let p=O(e,{id:`${t}-grid`,operation:`GPULocalRegressionGrid`,positions:f,rowCount:s,gridSize:r.indexGridSize});return c.push(...p.nodes),{props:d,grid:p,nodes:c}}function X(t,n,r=!1,i=K){let a=n.response.length,o=n.indexGridSize?i:G;if(g(t,`response rows`,a,1,o),g(t,`predictorCount`,n.predictorCount,1,24),n.indexGridSize){let[i,a]=n.indexGridSize;e(t,!r,`indexGridSize requires a planar spatialContext`),g(t,`indexGridSize columns`,i,1,I),g(t,`indexGridSize rows`,a,1,I),g(t,`indexGridSize cells`,i*a,1,I)}let s=n.maximumIterations??32;g(t,`maximumIterations`,s,1,128),e(t,!n.kernel||[`gaussian`,`bisquare`].includes(n.kernel),`kernel must be gaussian or bisquare`),n.gaussianCutoff!==void 0&&b(t,`gaussianCutoff`,n.gaussianCutoff,Number.MIN_VALUE,z),_(n.positions,[`float32x2`],t),_(n.predictors,[`float32`],t),_(n.response,[`float32`],t),_(n.parameters,[`float32`],t),m(t,`positions`,n.positions,a),m(t,`predictors`,n.predictors,a*n.predictorCount),e(t,n.parameters.length>=2,`parameters must contain at least 2 rows`),n.mask&&(_(n.mask,[`uint32`],t),m(t,`mask`,n.mask,a))}function Z(e){return[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`predictors`,view:e.predictors,type:`f32`,access:`read`},{name:`response`,view:e.response,type:`f32`,access:`read`},{name:`parameters`,view:e.parameters,type:`f32`,access:`read`},...e.offset?[{name:`offsets`,view:e.offset,type:`f32`,access:`read`}]:[],...e.mask?[{name:`mask`,view:e.mask,type:`u32`,access:`read`}]:[]]}function Q(e,t={}){let n=t.sphereRadius??null,r=e=>`isFiniteBits(positions[positionsOffset + 2u * ${e}]) && isFiniteBits(positions[positionsOffset + 2u * ${e} + 1u])${n===null?``:` && abs(positions[positionsOffset + 2u * ${e} + 1u]) <= 90.0`}`,i=`fn getPosition(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}
${k(n)}
${w(e.gaussianCutoff??null)}
${t.grid?T(t.grid,e.gaussianCutoff??null):``}
fn spatialWeight(focus: u32, row: u32, bandwidth: f32) -> f32 {
  ${e.leaveOneOut?`if (focus == row) { return 0.0; }`:``}
  return getLocalKernelWeight(getDistance(getPosition(focus), getPosition(row)), bandwidth, getIsBisquare());
}`,a=`${l}\n${u}
const ROW_COUNT: u32 = ${e.response.length}u;
fn getIsBisquare() -> bool { return ${e.kernel===`bisquare`?`true`:`false`}; }`;return t.neighborhoodOnly?`${a}\n${i}`:`${a}
fn queryValid(row: u32) -> bool {
  ${e.offset?`if (!isFiniteBits(offsets[offsetsOffset + row])) { return false; }`:``}
  if (!(${r(`row`)})) { return false; }
  for (var column = 0u; column < ${e.predictorCount}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${e.predictorCount}u + column])) { return false; } }
  return true;
}
fn included(row: u32) -> bool {
  ${e.mask?`if (mask[maskOffset + row] == 0u) { return false; }`:``}
  ${e.offset?`if (!isFiniteBits(offsets[offsetsOffset + row])) { return false; }`:``}
  if (!isFiniteBits(response[responseOffset + row]) || !(${r(`row`)})) { return false; }
  for (var column = 0u; column < ${e.predictorCount}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${e.predictorCount}u + column])) { return false; } }
  return true;
}
fn predictor(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return predictors[predictorsOffset + row * ${e.predictorCount}u + column - 1u];
}
${i}`}function ne(e){let n=i(e,[`id`,`family`,`spatialContext`,`positions`,`predictors`,`predictorCount`,`response`,`offset`,`mask`,`parameters`,`kernel`,`bandwidthMode`,`maximumNeighborCount`,`maximumIterations`,`leaveOneOut`,`indexGridSize`,`gaussianCutoff`,`predictExcluded`,`bandwidthSelection`,`inference`,`output`]),r=i(n.output,[`coefficients`,`fitted`,`status`]),a=n.bandwidthSelection,o=a?.method,s=[`criterion`,`output`,`status`],c=a&&Object.freeze(o===`golden-section`?{...i(a,s),method:o,...i(a,[`parameters`,`maximumIterations`])}:{...i(a,s),method:o,...i(a,[`bandwidths`])});return Object.freeze({...n,spatialContext:n.spatialContext&&t(n.spatialContext),indexGridSize:n.indexGridSize&&Object.freeze([...n.indexGridSize]),inference:n.inference&&i(n.inference,[`standardErrors`,`influence`]),output:Object.freeze({...r,status:i(r.status,[`codes`,`iterationCount`])}),bandwidthSelection:c&&Object.freeze({...c,...c.method!==`golden-section`&&c.bandwidths?{bandwidths:Object.freeze([...c.bandwidths])}:{},output:i(c.output,[`scores`,`bandwidth`,`status`,`evaluatedBandwidths`]),status:c.status&&i(c.status,[`iterationCount`,`converged`,`iterationLimitReached`])})})}function $(e){let{status:t,...n}=e;return{...n,status:t.codes,iterations:t.iterationCount}}export{Q as a,Z as i,G as n,X as o,Y as r,q as t};