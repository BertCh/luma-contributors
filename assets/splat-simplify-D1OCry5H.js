import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./splat-camera-BetDbJH-.js";import{b as n}from"./spatial-context-DmS4L1rK.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{_ as g,d as _,f as v,g as y,h as b,i as x,l as S,m as C,n as w,o as T,p as E,r as D,s as O,t as k,u as A}from"./splat-voxel-merge-support-CA4yE8bX.js";import{a as j}from"./splat-frame-port-TZgT9z1c.js";import{i as M,n as ee,r as te,t as ne}from"./splat-scene-BBLMb_cA.js";import{d as N,s as P,t as F}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as I}from"./gpu-scan-DYqXBYCv.js";import{t as L}from"./binary-search-wgsl-KqEjkes6.js";import{r as re}from"./wgsl-common-BKrfDSni.js";import{r as R}from"./splat-voxel-grid-BAR_1WPC.js";import{n as ie}from"./define-run-CmSjKmXo.js";import{s as ae}from"./pointer-overlay-BrluZLp7.js";import{r as z}from"./text-fVlFSh6m.js";import{a as B}from"./display-DupAEhRQ.js";import{i as oe,l as se,s as ce}from"./graph-k_NDdRny.js";import{i as le,r as V}from"./scene-B2czsKer.js";import{kn as H}from"./entry-preview-BpX85BBF.js";var U=`
const FIT_WORDS: u32 = 20u;
const FIT_FLAGS: u32 = 11u;
const FIT_HEAVIEST: u32 = 12u;
const FIT_EXPONENT: u32 = 13u;
const FIT_INVERSE_WEIGHT: u32 = 14u;
const FIT_DECISION: u32 = 15u;
const FIT_COLOR: u32 = 16u;
const COPY_SOURCE: u32 = 0u;
const ACCEPT_MERGE: u32 = 1u;
const GROUP_TOO_LARGE: u32 = 2u;
`;function ue(e,t){let{id:n,scene:r,sortedRows:a,highKeys:o,starts:s,parameters:c,passKey:l,maximumRowsPerGroup:u}=t,{positions:d,scales:f,rotations:p,opacities:m,colors:h}=r,v=d.length,x=i(e,`${n}-fits`,`uint32`,v*20),w=i(e,`${n}-mass-words`,`uint32`,v*4),T=O,D=[P(e,{id:`${n}-mass`,operation:S,bindings:[N(`scales`,f),N(`opacities`,m),N(`highKeys`,o),N(`weights`,w,`read_write`)],invocationCount:v,constants:{PASS_KEY:l},declarations:`override PASS_KEY: u32; ${C}`,body:`
        if (highKeys[highKeysOffset + index] >= PASS_KEY) { return; }
        let offset = scalesOffset + 3u * index;
        let scale = vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
        let mass = getMergeMass(scale, opacities[opacitiesOffset + index]);
        let massOffset = weightsOffset + 4u * index;
        weights[massOffset] = mass.words.x;
        weights[massOffset + 1u] = mass.words.y;
        weights[massOffset + 2u] = mass.words.z;
        weights[massOffset + 3u] = bitcast<u32>(mass.exponent);`}),P(e,{id:`${n}-fit`,operation:S,bindings:[N(`positions`,d),N(`scales`,f),N(`rotations`,p),N(`weights`,w),N(`parameters`,c),N(`starts`,s),N(`sortedRows`,a),N(`fit`,x,`read_write`)],invocationCount:v,constants:{PASS_KEY:l,MAXIMUM_ROWS_PER_GROUP:u},declarations:`
        override PASS_KEY: u32;
        override MAXIMUM_ROWS_PER_GROUP: u32;
        ${U}
        ${M}
        ${A}
        ${b}
        ${g}
        ${C}
        ${y}
        ${E}`,body:`
        if (index >= starts[startsOffset]) { return; }
        let fitOffsetRow = fitOffset + index * FIT_WORDS;
        fit[fitOffsetRow + FIT_DECISION] = COPY_SOURCE;
        fit[fitOffsetRow + FIT_FLAGS] = 0u;
        let segment = startsOffset + 1u + 2u * index;
        let start = starts[segment];
        let count = starts[segment + 2u] - start;
        if (starts[segment + 1u] >= PASS_KEY || count < 2u) { return; }
        if (count > MAXIMUM_ROWS_PER_GROUP) {
          fit[fitOffsetRow + FIT_DECISION] = GROUP_TOO_LARGE;
          return;
        }

        var heaviestRow = sortedRows[sortedRowsOffset + start];
        var heaviest = makeMergeMass(vec3u(0u), 0);
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          if (mass.words.x != 0u && isMergeMassGreater(mass, heaviest)) {
            heaviest = mass;
            heaviestRow = row;
          }
        }

        let zeroMass = heaviest.words.x == 0u;
        var rowFlags = select(0u, ${T.ZERO_MASS}u, zeroMass);
        let anchor = getMergePosition(heaviestRow);
        let anchorScale = getMergeScale(heaviestRow);
        let anchorRotation = getMergeRotation(heaviestRow);
        var extent = getMergeMaximumComponent(anchorScale);
        var identical = true;
        var weightSum = 0.0;
        var weightError = 0.0;
        var exactWeight = vec4u(0u);
        var discardedWeightCount = 0u;
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          let weight = select(getMergeWeight(mass, heaviest.exponent), 1.0, zeroMass);
          if (mass.words.x != 0u) {
            let shifted = shiftMergeMass(mass.words, heaviest.exponent - mass.exponent);
            exactWeight = addMergeMassWords(exactWeight, shifted.words);
            discardedWeightCount += u32(shifted.discarded);
          }
          if (weight <= 0.0) {
            if (mass.words.x != 0u) { rowFlags |= ${T.NUMERICAL_APPROXIMATION}u; }
            continue;
          }
          let position = getMergePosition(row);
          let relativePosition = position - anchor;
          if (!isMergeVectorFinite(relativePosition)) {
            fit[fitOffsetRow + FIT_FLAGS] = ${T.NUMERICAL_APPROXIMATION}u;
            return;
          }
          let scale = getMergeScale(row);
          let rotation = getMergeRotation(row);
          extent = max(extent, max(getMergeMaximumComponent(relativePosition), getMergeMaximumComponent(scale)));
          identical = identical && all(bitcast<vec3u>(position) == bitcast<vec3u>(anchor)) &&
            all(bitcast<vec3u>(scale) == bitcast<vec3u>(anchorScale)) &&
            all(bitcast<vec4u>(rotation) == bitcast<vec4u>(anchorRotation));
          addMergeWeight(&weightSum, &weightError, weight);
        }

        weightSum = getMergeWeightTotal(weightSum, weightError);
        let inverseWeight = 1.0 / weightSum;
        var mean = anchor;
        var mergedScale: vec3f;
        var rotation: vec4f;
        if (identical) {
          let order = getMergeScaleOrder(anchorScale);
          let axes = getSplatRotationMatrix(anchorRotation);
          mergedScale = vec3f(anchorScale[order.x], anchorScale[order.y], anchorScale[order.z]);
          rotation = getMergeQuaternion(axes[order.x], axes[order.y]);
        } else {
          let unit = frexp(max(extent, 0x1p-126)).exp;
          var weightedOffset = vec3f(0.0);
          var offsetError = vec3f(0.0);
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let term = weight * getMergeUnitVector(getMergePosition(row) - anchor, -unit);
              let next = weightedOffset + term;
              offsetError += getMergeVectorAddError(weightedOffset, term, next);
              weightedOffset = next;
            }
          }
          let meanOffset = (weightedOffset + offsetError) * inverseWeight;
          mean = anchor + getMergeUnitVector(meanOffset, unit);

          // Centre spread and source axes are rows of a square root of the covariance.
          // Reduce their rows with QR before any squaring and diagonalize the factor directly.
          var factor = mat3x3f();
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let offset = getMergeUnitVector(getMergePosition(row) - anchor, -unit) - meanOffset;
              appendMergeFactor(&factor, offset * sqrt(weight * inverseWeight));
            }
          }
          var minimumVariance = 0.0;
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let scales = getMergeUnitVector(getMergeScale(row), -unit) * sqrt(weight * inverseWeight);
              let axes = getSplatRotationMatrix(getMergeRotation(row));
              appendMergeFactor(&factor, axes[0] * scales.x);
              appendMergeFactor(&factor, axes[1] * scales.y);
              appendMergeFactor(&factor, axes[2] * scales.z);
              let minimumScale = min(scales.x, min(scales.y, scales.z));
              minimumVariance += minimumScale * minimumScale;
            }
          }
          var columns = transpose(factor);
          var basis = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
          var rotating = true;
          for (var sweep = 0u; sweep < 16u; sweep++) {
            let firstPair = rotateMergeFactor(&columns, &basis, 0u, 1u);
            let secondPair = rotateMergeFactor(&columns, &basis, 0u, 2u);
            let thirdPair = rotateMergeFactor(&columns, &basis, 1u, 2u);
            rotating = firstPair || secondPair || thirdPair;
            if (!rotating) { break; }
          }
          let lengths = vec3f(getMergeNorm(columns[0]), getMergeNorm(columns[1]), getMergeNorm(columns[2]));
          let order = getMergeScaleOrder(lengths);
          // Every source covariance dominates min(scale)^2 I. An appreciably smaller
          // recovered scale indicates thickness lost even in the factor arithmetic.
          if (rotating || !isMergeVectorFinite(lengths) || lengths[order.x] <= 0.0 ||
              lengths[order.x] < 0.995 * sqrt(minimumVariance)) {
            fit[fitOffsetRow + FIT_FLAGS] = ${T.NUMERICAL_APPROXIMATION}u;
            return;
          }
          mergedScale = getMergeUnitVector(vec3f(lengths[order.x], lengths[order.y], lengths[order.z]), unit);
          rotation = getMergeQuaternion(basis[order.x], basis[order.y]);
        }

        if (!isMergeVectorFinite(mean) || !isMergeVectorFinite(mergedScale)) {
          fit[fitOffsetRow + FIT_FLAGS] = ${T.NUMERICAL_APPROXIMATION}u;
          return;
        }
        let minimumScale = vec3f(getMergeMinimumScale());
        if (any(mergedScale < minimumScale)) { rowFlags |= ${T.SCALE_FLOORED}u; }
        mergedScale = max(mergedScale, minimumScale);
        if (mergedScale.z > getMaximumMergedScale()) { return; }

        var opacity = 0.0;
        if (!zeroMass) {
          let volume = getMergeMass(mergedScale, 1.0);
          let saturation = classifyMergeSaturation(exactWeight, discardedWeightCount, heaviest.exponent, volume);
          if (saturation == 1u) {
            rowFlags |= ${T.OPACITY_SATURATED}u;
            opacity = 1.0;
          } else {
            if (saturation == 2u) { rowFlags |= ${T.NUMERICAL_APPROXIMATION}u; }
            let fitted = getMergeFittedOpacity(weightSum, heaviest.exponent, volume);
            opacity = fitted.opacity;
            if (fitted.lostPositiveMass) { rowFlags |= ${T.NUMERICAL_APPROXIMATION}u; }
          }
        }
        ${[`mean.x`,`mean.y`,`mean.z`,`mergedScale.x`,`mergedScale.y`,`mergedScale.z`,`rotation.x`,`rotation.y`,`rotation.z`,`rotation.w`,`opacity`].map((e,t)=>`fit[fitOffsetRow + ${t}u] = bitcast<u32>(${e});`).join(`
`)}
        fit[fitOffsetRow + FIT_FLAGS] = rowFlags;
        fit[fitOffsetRow + FIT_HEAVIEST] = heaviestRow;
        fit[fitOffsetRow + FIT_EXPONENT] = bitcast<u32>(heaviest.exponent);
        fit[fitOffsetRow + FIT_INVERSE_WEIGHT] = bitcast<u32>(inverseWeight);
        fit[fitOffsetRow + FIT_DECISION] = ACCEPT_MERGE;`})];if(h){let t=h.format===`unorm8x4`;D.push(P(e,{id:`${n}-fit-colors`,operation:S,bindings:[N(`starts`,s),N(`sortedRows`,a),N(`weights`,w),{name:`colors`,view:h,type:`u32`,access:`read`},N(`fit`,x,`read_write`)],invocationCount:v,constants:{MAXIMUM_ROWS_PER_GROUP:u},declarations:`
          override MAXIMUM_ROWS_PER_GROUP: u32;
          ${U}
          ${M}
          ${C}
          ${y}
          ${_(t)}`,body:`
          if (index >= starts[startsOffset]) { return; }
          let offset = fitOffset + index * FIT_WORDS;
          if (fit[offset + FIT_DECISION] != ACCEPT_MERGE) { return; }
          let segment = startsOffset + 1u + 2u * index;
          let start = starts[segment];
          let count = min(starts[segment + 2u] - start, MAXIMUM_ROWS_PER_GROUP);
          let exponent = bitcast<i32>(fit[offset + FIT_EXPONENT]);
          let inverseWeight = bitcast<f32>(fit[offset + FIT_INVERSE_WEIGHT]);
          let zeroMass = (fit[offset + FIT_FLAGS] & ${T.ZERO_MASS}u) != 0u;
          var color = vec4f(0.0);
          for (var member = 0u; member < count; member++) {
            let sourceRow = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(sourceRow), exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let sampleColor = getSimplifyColor(sourceRow);
              let finite = isSimplifyColorFinite(sampleColor);
              if (!all(finite)) { fit[offset + FIT_FLAGS] |= ${T.COLOR_APPROXIMATION}u; }
              color += select(vec4f(0.0), sampleColor, finite) * (weight * inverseWeight);
            }
          }
          let finite = isSimplifyColorFinite(color);
          if (!all(finite)) { fit[offset + FIT_FLAGS] |= ${T.COLOR_APPROXIMATION}u; }
          color = select(vec4f(0.0), color, finite);
          ${t?`fit[offset + FIT_COLOR] = pack4x8unorm(color);`:[`x`,`y`,`z`,`w`].map((e,t)=>`fit[offset + FIT_COLOR + ${t}u] = bitcast<u32>(color.${e});`).join(`
`)}`}))}return{nodes:D,fit:x}}var W=3;function de(e,t){let{id:n,scene:r,output:a,maximumOutputRows:o,sortedRows:s,sortedHighKeys:c,starts:l,ranks:u,fit:d,offsets:f,maskedKey:p}=t,{outputRows:m}=a;if(o===0)return m?[F(e,{id:`${n}-clear-source-map`,operation:S,view:m,type:`u32`,value:`0xffffffffu`})]:[];let h=i(e,`${n}-publication-routes`,`uint32`,o*W),g=U+`
    const ROUTE_WORDS: u32 = ${W}u;
    const MISSING: u32 = 0xffffffffu;`,_=[P(e,{id:`${n}-route-output`,operation:S,bindings:[N(`sortedRows`,s),N(`sortedHighKeys`,c),N(`starts`,l),N(`ranks`,u),N(`fit`,d),N(`offsets`,f),N(`routes`,h,`read_write`),...m?[N(`outputRows`,m,`read_write`)]:[]],invocationCount:s.length,constants:{MASKED_KEY:p,OUTPUT_CAPACITY:o},declarations:g+`override MASKED_KEY: u32; override OUTPUT_CAPACITY: u32;`,body:`
        let sourceRow = sortedRows[sortedRowsOffset + index];
        var outputRow = MISSING;
        if (sortedHighKeys[sortedHighKeysOffset + index] < MASKED_KEY) {
          let group = ranks[ranksOffset + index] - 1u;
          let segment = startsOffset + 1u + 2u * group;
          let first = starts[segment];
          let merged = fit[fitOffset + group * FIT_WORDS + FIT_DECISION] == ACCEPT_MERGE;
          let destination = offsets[offsetsOffset + select(index, first, merged)];
          if (destination < OUTPUT_CAPACITY) {
            outputRow = destination;
            if (!merged || index == first) {
              let route = routesOffset + ROUTE_WORDS * destination;
              routes[route] = sourceRow;
              routes[route + 1u] = select(MISSING, group, merged);
              routes[route + 2u] = select(1u, starts[segment + 2u] - first, merged);
            }
          }
        }
        ${m?`outputRows[outputRowsOffset + sourceRow] = outputRow;`:``}`})],v=[N(`routes`,h),N(`fit`,d),N(`count`,a.status.count)],y=(t,r,i=!1)=>P(e,{id:`${n}-publish-${t}`,operation:S,bindings:[...v,...r.flatMap(({name:e,source:t,target:n})=>[{name:`input${e}`,view:t,type:`u32`,access:`read`},{name:`output${e}`,view:n,type:`u32`,access:`read_write`}]),...i?[N(`sourceCounts`,a.sourceCounts,`read_write`),N(`rowStatus`,a.rowStatus,`read_write`)]:[]],invocationCount:o,declarations:g,body:`
      
    if (index >= count[countOffset]) { return; }
    let route = routesOffset + index * ROUTE_WORDS;
    let sourceRow = routes[route];
    let group = routes[route + 1u];
    let merged = group != MISSING;
      ${i?`sourceCounts[sourceCountsOffset + index] = routes[route + 2u];`:``}
      if (merged) {
        let fitRow = fitOffset + group * FIT_WORDS;
        ${i?`rowStatus[rowStatusOffset + index] = fit[fitRow + FIT_FLAGS];`:``}
        ${r.map(({name:e,words:t,fitField:n})=>Array.from({length:t},(r,i)=>`output${e}[output${e}Offset + ${t}u * index + ${i}u] = ${e===`Semantic`?`inputSemantic[inputSemanticOffset + fit[fitRow + FIT_HEAVIEST]]`:`fit[fitRow + ${n} + ${i}u]`};`).join(`
`)).join(`
`)}
      } else {
        ${i?`rowStatus[rowStatusOffset + index] = 0u;`:``}
        ${r.map(({name:e,words:t})=>Array.from({length:t},(n,r)=>`output${e}[output${e}Offset + ${t}u * index + ${r}u] = input${e}[input${e}Offset + ${t}u * sourceRow + ${r}u];`).join(`
`)).join(`
`)}
      }`});return _.push(y(`position-scale`,[{name:`Position`,source:r.positions,target:a.positions,words:3,fitField:`0u`},{name:`Scale`,source:r.scales,target:a.scales,words:3,fitField:`3u`}]),y(`rotation-opacity`,[{name:`Rotation`,source:r.rotations,target:a.rotations,words:4,fitField:`6u`},{name:`Opacity`,source:r.opacities,target:a.opacities,words:1,fitField:`10u`}]),y(`metadata`,r.semanticIds&&a.semanticIds?[{name:`Semantic`,source:r.semanticIds,target:a.semanticIds,words:1,fitField:`FIT_HEAVIEST`}]:[],!0)),r.colors&&a.colors&&_.push(y(`color`,[{name:`Color`,source:r.colors,target:a.colors,words:r.colors.format===`unorm8x4`?1:4,fitField:`FIT_COLOR`}])),_}function fe(e,t){let{id:n,scene:r,output:a,initialValues:o,maximumOutputRows:c,groupStatus:l}=t,u=r.positions.length,{parameters:d,nodes:f}=s(e,`${n}-frame-parameters`,t.parameters??o),p=i(e,`${n}-diagnostics`,`uint32`,2),m=[...f,P(e,{id:`${n}-initialize`,operation:S,bindings:[N(`diagnostics`,p,`read_write`),...l?[N(`groupCandidateOverflow`,l.candidateOverflow),N(`groupConverged`,l.converged),N(`groupIterationLimitReached`,l.iterationLimitReached),...l.complete?[N(`groupComplete`,l.complete)]:[]]:[]],invocationCount:1,body:`
        diagnostics[diagnosticsOffset] = ${l?`u32(groupCandidateOverflow[groupCandidateOverflowOffset] != 0u ||
              groupConverged[groupConvergedOffset] != 1u ||
              groupIterationLimitReached[groupIterationLimitReachedOffset] != 0u
              ${l.complete?`|| groupComplete[groupCompleteOffset] == 0u`:``})`:`0u`};
        diagnostics[diagnosticsOffset + 1u] = 0u;`})];if(u===0)return m.push(...G(e,{id:n,output:a,parameters:d,diagnostics:p,maximumOutputRows:c,rowCount:u})),m;let h=v(e,{...t,parameters:d,diagnostics:p}),{highKeys:g,lowKeys:_,sortedHighKeys:y,sortedRows:b,passKey:x,maskedKey:C,invalidKey:w}=h,T=i(e,`${n}-heads`,`uint32`,u),E=i(e,`${n}-ranks`,`uint32`,u),D=i(e,`${n}-segment-starts`,`uint32`,2*u+2);m.push(...h.nodes,P(e,{id:`${n}-mark-runs`,operation:S,bindings:[N(`sortedHighKeys`,y),N(`sortedRows`,b),N(`lowKeys`,_),N(`heads`,T,`read_write`)],invocationCount:u,body:`
        var head = true;
        if (index > 0u) {
          let high = sortedHighKeys[sortedHighKeysOffset + index];
          let previousHigh = sortedHighKeys[sortedHighKeysOffset + index - 1u];
          let row = sortedRows[sortedRowsOffset + index];
          let previousRow = sortedRows[sortedRowsOffset + index - 1u];
          head = high != previousHigh || lowKeys[lowKeysOffset + row] != lowKeys[lowKeysOffset + previousRow];
        }
        heads[headsOffset + index] = u32(head);`}),...new I({id:`${n}-run-ranks`,input:T,output:E,mode:`inclusive`}).getCommandNodes(e),P(e,{id:`${n}-segment-starts`,operation:S,bindings:[N(`sortedHighKeys`,y),N(`heads`,T),N(`ranks`,E),N(`starts`,D,`read_write`)],invocationCount:u,constants:{ROW_COUNT:u},declarations:`override ROW_COUNT: u32;`,body:`
        let rank = ranks[ranksOffset + index];
        if (heads[headsOffset + index] != 0u) {
          let offset = startsOffset + 1u + 2u * (rank - 1u);
          starts[offset] = index;
          starts[offset + 1u] = sortedHighKeys[sortedHighKeysOffset + index];
        }
        if (index == ROW_COUNT - 1u) {
          starts[startsOffset] = rank;
          starts[startsOffset + 1u + 2u * rank] = ROW_COUNT;
        }`}));let O=ue(e,{...t,starts:D,sortedRows:b,highKeys:g,passKey:x,parameters:d}),{fit:k}=O,A=i(e,`${n}-emission`,`uint32`,u),j=i(e,`${n}-output-offsets`,`uint32`,u);return m.push(...O.nodes,P(e,{id:`${n}-mark-emission`,operation:S,bindings:[N(`sortedHighKeys`,y),N(`heads`,T),N(`ranks`,E),N(`fit`,k),N(`emission`,A,`read_write`),N(`diagnostics`,p,`atomic`)],invocationCount:u,constants:{MASKED_KEY:C},declarations:`override MASKED_KEY: u32;`+U,body:`
        let highKey = sortedHighKeys[sortedHighKeysOffset + index];
        let group = ranks[ranksOffset + index] - 1u;
        let offset = fitOffset + group * FIT_WORDS;
        let fitDecision = fit[offset + FIT_DECISION];
        let head = heads[headsOffset + index] != 0u;
        emission[emissionOffset + index] = u32(highKey < MASKED_KEY && (fitDecision != ACCEPT_MERGE || head));
        if (head) {
          if (fitDecision == GROUP_TOO_LARGE) { atomicOr(&diagnostics[diagnosticsOffset], 1u); }
          if (fit[offset + FIT_FLAGS] != 0u) { atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u); }
        }`}),...new I({id:`${n}-scan-emission`,input:A,output:j}).getCommandNodes(e),...G(e,{id:n,parameters:d,diagnostics:p,output:a,maximumOutputRows:c,rowCount:u,frame:{emission:A,offsets:j,sortedHighKeys:y,maskedKey:C,invalidKey:w}}),...de(e,{id:n,scene:r,output:a,maximumOutputRows:c,sortedRows:b,starts:D,ranks:E,fit:k,offsets:j,sortedHighKeys:y,maskedKey:C})),m}function G(e,t){let{id:n,output:r,rowCount:i,frame:a,diagnostics:o,parameters:s,maximumOutputRows:c}=t,{count:l,requiredCount:u,overflow:d,invalidCount:f,candidateOverflow:p,approximation:m,complete:h,maskedCount:g}=r.status;return[P(e,{id:`${n}-publish-cardinality`,operation:S,bindings:[N(`count`,l,`read_write`),N(`requiredCount`,u,`read_write`),N(`overflow`,d,`read_write`),N(`invalidCount`,f,`read_write`),...g?[N(`maskedCount`,g,`read_write`)]:[],...a?[N(`emission`,a.emission),N(`offsets`,a.offsets),N(`sortedHighKeys`,a.sortedHighKeys)]:[]],invocationCount:1,constants:{OUTPUT_CAPACITY:c,...a?{ROW_COUNT:i,INVALID_KEY:a.invalidKey}:{}},declarations:`
        override OUTPUT_CAPACITY: u32;
        ${a?`override ROW_COUNT: u32;
          override INVALID_KEY: u32;
          ${L(`sortedHighKeys`)}`:``}`,body:`
        ${a?`
          let last = ROW_COUNT - 1u;
          let required = offsets[offsetsOffset + last] + emission[emissionOffset + last];
          let firstInvalid = lowerBoundSortedHighKeys(0u, ROW_COUNT, INVALID_KEY);
          invalidCount[invalidCountOffset] = ROW_COUNT - firstInvalid;
          ${g?`maskedCount[maskedCountOffset] = firstInvalid - lowerBoundSortedHighKeys(0u, firstInvalid, ${a.maskedKey}u);`:``}`:`let required = 0u;
             invalidCount[invalidCountOffset] = 0u;
             ${g?`maskedCount[maskedCountOffset] = 0u;`:``}`}
        count[countOffset] = min(required, OUTPUT_CAPACITY);
        requiredCount[requiredCountOffset] = required;
        overflow[overflowOffset] = u32(required > OUTPUT_CAPACITY);`}),P(e,{id:`${n}-publish-completeness`,operation:S,bindings:[N(`diagnostics`,o),N(`parameters`,s),N(`candidateOverflow`,p,`read_write`),N(`approximation`,m,`read_write`),...h?[N(`overflow`,d),N(`complete`,h,`read_write`)]:[]],invocationCount:1,declarations:M+A,body:`
        let candidateLoss = diagnostics[diagnosticsOffset];
        let approximate = candidateLoss != 0u || diagnostics[diagnosticsOffset + 1u] != 0u ||
          !areSimplifyParametersValid();
        candidateOverflow[candidateOverflowOffset] = candidateLoss;
        approximation[approximationOffset] = u32(approximate);
        ${h?`complete[completeOffset] = u32(!approximate && overflow[overflowOffset] == 0u);`:``}`}),...r.mask.length>0?[P(e,{id:`${n}-publish-mask`,operation:S,bindings:[N(`count`,l),N(`mask`,r.mask,`read_write`),N(`positions`,r.positions,`read_write`)],invocationCount:r.mask.length,declarations:re,body:`
              let live = index < count[countOffset];
              mask[maskOffset + index] = u32(live);
              if (!live) {
                let offset = positionsOffset + 3u * index;
                let missing = getNaN();
                positions[offset] = missing;
                positions[offset + 1u] = missing;
                positions[offset + 2u] = missing;
              }`})]:[]]}var K=`gpu-splat-simplify`,q=2**-126,pe=34028234663852886e22,me=1048576,he=1048576,ge=4096,_e=1024;Object.freeze({...O});function J(e={},t){return t&&R(K,t),Y(K,e,t)}function Y(t,{minimumScale:n=T,maximumMergedScale:r=pe},i){let a=i?.cellSize??1;return h(t,`minimumScale`,n,q),h(t,`maximumMergedScale`,r,q),e(t,Math.fround(n)<=Math.fround(r),`maximumMergedScale must be at least minimumScale in float32`),new Float32Array([...i?.origin??[0,0,0],a,n,r])}var X=[`positions`,`scales`,`rotations`,`opacities`,`colors`,`semanticIds`,`mask`,`sourceCounts`,`rowStatus`,`outputRows`],ve={positions:[`float32x3`],scales:[`float32x3`],rotations:[`float32x4`],opacities:[`float32`],colors:[`float32x4`,`unorm8x4`],semanticIds:[`uint32`],mask:[`uint32`],sourceCounts:[`uint32`],rowStatus:[`uint32`],outputRows:[`uint32`]},Z=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`invalidCount`,`approximation`,`complete`,`maskedCount`],Q=[`candidateOverflow`,`converged`,`iterationLimitReached`],$=[...Q,`complete`],ye=class{id;spatialContext;estimatedCommandNodeCount;scene;key;groupIds;groupStatus;parameters;initialValues;output;maximumOutputRows;maximumRowsPerGroup;voxelBits;bindingViews;graphViews;constructor(t){let{id:i=K,scene:o,key:s,groupIds:c,groupStatus:l,parameters:h,minimumScale:g,maximumMergedScale:_,output:v,outputCapacity:y,spatialContext:b,maximumRowsPerGroup:x=_e}=a(t,[`id`,`scene`,`key`,`groupIds`,`groupStatus`,`parameters`,`minimumScale`,`maximumMergedScale`,`output`,`outputCapacity`,`spatialContext`,`maximumRowsPerGroup`]);if(this.id=i,this.spatialContext=r(n(i,b,{coordinateSpaces:[`planar`],metrics:[`native`]})),e(i,c!=null!=(s!=null),`supply exactly one of groupIds and key`),l!==void 0){e(i,c!=null,`groupStatus requires groupIds`);let t=j(i,`groupStatus`,l,$);for(let n of Q)e(i,t[n]!=null,`groupStatus.${n} must be given`);this.groupStatus=t}let{voxel:S,colorLevels:C,normalLevels:w,semanticClass:T}=a(s??{},[`voxel`,`colorLevels`,`normalLevels`,`semanticClass`]);e(i,c!=null||S!=null||C!==void 0||w!==void 0||T===!0,`key must select voxel, colorLevels, normalLevels or semanticClass`),e(i,T===void 0||typeof T==`boolean`,`key.semanticClass must be boolean`);let E=S==null?void 0:Object.freeze({origin:S.origin&&[...S.origin],cellSize:S.cellSize,dimensions:S.dimensions&&[...S.dimensions]});this.voxelBits=E?Math.ceil(Math.log2(R(i,E))):0,C!==void 0&&d(i,`key.colorLevels`,C,1,256,`GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS`),w!==void 0&&d(i,`key.normalLevels`,w,1,256,`GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS`),d(i,`key combined bit count`,this.voxelBits+(C===void 0?0:4*Math.ceil(Math.log2(C)))+(w===void 0?0:2+2*Math.ceil(Math.log2(w)))+(T?32:0),0,62,`GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS`),this.key={voxel:E,colorLevels:C,normalLevels:w,semanticClass:T},this.groupIds=c??void 0,this.parameters=h,this.initialValues=Y(i,{minimumScale:g,maximumMergedScale:_},E),e(i,o!=null,`scene must be given`),this.scene=ne(o);let D=ee(i,this.scene,{colors:C!==void 0,semanticIds:T});d(i,`scene row count`,D,0,me,`GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS`),d(i,`outputCapacity`,y,0,he,`GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY`),d(i,`maximumRowsPerGroup`,x,1,ge,`GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP`),c!=null&&(f(c,[`uint32`],`${i} groupIds`),u(i,`groupIds`,c,D)),h!==void 0&&(f(h,[`float32`],`${i} parameters`),u(i,`parameters`,h,6)),this.maximumOutputRows=Math.min(D,y),this.maximumRowsPerGroup=x,this.estimatedCommandNodeCount=D>0?308:5,p(i,this.estimatedCommandNodeCount),e(i,v!=null,`output must be given`);let O=a(v,[...X,`status`]);te(i,O.status,Z);let k=a(O.status,Z),A={};for(let t of X){let n=O[t];if((t===`colors`||t===`semanticIds`)&&e(i,n?.format===this.scene[t]?.format,`output.${t} must match the presence and format of scene.${t}`),n===void 0&&(t===`colors`||t===`semanticIds`||t===`outputRows`))continue;let r=`output.${t}`;e(i,n!=null,`${r} must be given`),f(n,ve[t],`${i} ${r}`),u(i,r,n,t===`outputRows`?D:y),A[r]=n}for(let t of Z){let n=k[t];if((t===`complete`||t===`maskedCount`)&&n===void 0)continue;let r=`output.status.${t}`;e(i,n!=null,`${r} must be given`),f(n,[`uint32`],`${i} ${r}`),u(i,r,n,1),A[r]=n}let M=Object.fromEntries(Object.entries(this.scene).map(([e,t])=>[`scene.${e}`,t])),N=Object.fromEntries(Object.entries(this.groupStatus??{}).map(([e,t])=>[`groupStatus.${e}`,t])),P={...M,...N,groupIds:c,parameters:h};m(i,A,P);let F={};for(let[e,t]of Object.entries(A))m(i,{[e]:t},F),F[e]=t;this.output={...O,status:k},this.graphViews={...P,...A};let I=D>0,L=this.maximumOutputRows>0;this.bindingViews={...I?M:{},"scene.semanticIds":I&&(T||L)?this.scene.semanticIds:void 0,groupIds:I?c:void 0,...Object.fromEntries($.map(e=>[`groupStatus.${e}`,this.groupStatus?.[e]])),parameters:h,...Object.fromEntries(Object.entries(A).filter(([e])=>e.startsWith(`output.status.`))),...L?Object.fromEntries(X.filter(e=>e!==`mask`&&e!==`outputRows`).map(e=>[`output.${e}`,O[e]])):{},"output.mask":y>0?O.mask:void 0,"output.positions":y>0?O.positions:void 0,"output.outputRows":I?O.outputRows:void 0}}getCommandNodes(e){let{id:t,scene:n}=this;l(t,e,Object.values(this.graphViews)),o(e,t,this.bindingViews);let r=n.positions.length;for(let[n,i]of[[`fit scratch`,r*20],[`geometry key scratch`,3*r],[`segment starts scratch`,r>0?2*r+2:0],[`mass scratch`,4*r],[`publication scratch`,3*this.maximumOutputRows],[`diagnostic scratch`,2],[`parameter scratch`,this.parameters?0:6]]){let r=i*Uint32Array.BYTES_PER_ELEMENT;d(t,`${n} allocation byteLength`,r,0,e.device.limits.maxBufferSize),c(e.device,t,n,r,`reduce scene row count or outputCapacity`)}return fe(e,{id:t,scene:n,key:this.key,groupIds:this.groupIds,groupStatus:this.groupStatus,voxelBits:this.voxelBits,parameters:this.parameters,initialValues:this.initialValues,output:this.output,maximumOutputRows:this.maximumOutputRows,maximumRowsPerGroup:this.maximumRowsPerGroup})}},be=ae(H,`key.voxel.cellSize`),xe=z({entries:V.map((e,t)=>({label:e,swatch:t}))});function Se(e){let t=V.map(()=>[]);for(let n=0;n<e.count;n++){let r=n*3;t[e.semanticIds[n]].push(e.positions[r],e.positions[r+1],e.positions[r+2])}return t.flatMap((e,t)=>e.length?[{classIndex:t,positions:Float32Array.from(e)}]:[])}var Ce=ie({parameters:H,caption:`Swipe from original to simplified centres in a synthetic mountain survey. Colours mark the same classes on both sides. The class key keeps classes separate within each voxel. With the key off, a mixed fit inherits its heaviest source’s class. Fits above maximumMergedScale pass through as original rows. “Approx.” flags fit diagnostics.`,createInputs:({aspect:e,world:t})=>{let n=le(e);return{data:n,sourceClasses:Se(n),size:oe(e),world:t}},build(e,{data:n,sourceClasses:r,size:i,world:a},o){let s=se(e,n),c=w(e,`simplified`,n.count),l=D(n,o[`key.voxel.cellSize`],be.min),u=e.upload(`simplify-settings`,`float32`,J({maximumMergedScale:o.maximumMergedScale},l));e.graph.add(new ye({scene:s.scene,key:{voxel:l,semanticClass:o[`key.semanticClass`]===1},parameters:u.view,outputCapacity:n.count,maximumRowsPerGroup:k,output:c.views}));let d=e.upload(`view-camera`,`float32`,t(ce(n,i)));return{outputs:{sourceClasses:r.map(({classIndex:t,positions:n})=>{let r=`source-class-${t}`,o=e.upload(`${r}-centres`,`float32x3`,n);return{classIndex:t,positions:B(e,r,o,d,i,a).positions}}),simplified:B(e,`simplified-image`,c.positions,d,i,a,c.mask).positions,classes:c.semanticIds,status:c.status},update:e=>u.write(J({maximumMergedScale:e.maximumMergedScale},{...l,cellSize:e[`key.voxel.cellSize`]}))}},rebuildOn:[`key.semanticClass`],buildCache:2,interaction:{kind:`swipe`,hint:`swipe to compare`,rest:[.4,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let{count:i,diagnostic:a}=x(n.status,r),o=t.data.count.toLocaleString(`en-US`);return{curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:`${o} → ${i} rows${a}`}}},draw:({outputs:e,interaction:t,world:n,theme:r})=>{let i=t.curtain??n.width*.4;return[...e.sourceClasses.map(({classIndex:e,positions:t})=>({layer:`dots`,context:!0,positions:t,color:[...r.categories[e],.82],radius:1.9,clip:{side:`left`,x:i}})),{layer:`dots`,positions:e.simplified,values:e.classes,categories:r.categories,range:[0,V.length-1],radius:2.8,clip:{side:`right`,x:i}},{layer:`text`,...xe}]}});export{Ce as default};