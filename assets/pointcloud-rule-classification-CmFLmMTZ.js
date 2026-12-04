import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,P as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,r as f}from"./plane-segmentation-parameters-CyuZJLFO.js";import{n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{b as v,d as y,s as b,t as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{ch as T,lh as E}from"./entry-preview-BpX85BBF.js";var D=`gpu-pointcloud-rule-classification`,O=2**24,k=2**-126,A=[`minimumBuildingPlanarity`,`minimumBuildingHeight`,`maximumBuildingReturnNumber`,`minimumPlaneSupport`,`maximumVegetationPlanarity`,`minimumVegetationHeight`,`minimumVegetationReturnNumber`],j=A.length,M=Object.freeze({unknown:1,ground:2,vegetation:5,building:6,missing:4294967295});function N(t){let n=A.map(e=>t[e]),[r,i,a,s,c,l,f]=n,p=D;u(p,`minimumBuildingPlanarity`,r,0,1),u(p,`minimumBuildingHeight`,i,0),o(p,`maximumBuildingReturnNumber`,a,1,15),o(p,`minimumPlaneSupport`,s,3,d),u(p,`maximumVegetationPlanarity`,c,0,1),u(p,`minimumVegetationHeight`,l,0),o(p,`minimumVegetationReturnNumber`,f,1,15);for(let[t,r]of n.entries()){let n=Math.fround(r);e(p,n===0||n>=k,`${A[t]} must encode zero or a normal float32 value (at least 2^-126)`)}return Float32Array.from(n)}var P=`GPUPointCloudRuleClassification`,F=`
const QUALIFIED_PLANE: u32 = 1u;
const INCOMPLETE_PLANE: u32 = 2u;
const INCOMPLETE_GROUND: u32 = 4u;
const INVALID_PARAMETERS: u32 = 8u;
const LIVE_PLANE: u32 = 16u;
const MALFORMED_PLANE: u32 = 32u;
// The WGSL test parser needs an explicit u32 cast when folding a bitwise constant.
const INCOMPLETE_INPUT: u32 = u32(INCOMPLETE_PLANE | INCOMPLETE_GROUND);
const TAIL_BEGIN_WORD: u32 = 1u;
const OMITTED_COUNT_WORD: u32 = 2u;
const MEMBERSHIP_BASE: u32 = 3u;
`,I=`
const ADMITTED: u32 = 1u;
const USABLE_EVIDENCE: u32 = 2u;
const BUILDING_EVIDENCE: u32 = 4u;
const VEGETATION_EVIDENCE: u32 = 8u;
`,L=A.map((e,t)=>`let ${e} = bitcast<f32>(thresholds[thresholdsOffset + ${t}u]);`).join(`
`),R=A.map((e,t)=>`!isSubnormalWord(thresholds[thresholdsOffset + ${t}u])`).join(` && `),z=`
fn isSubnormalWord(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude > 0u && magnitude < 0x00800000u;
}

fn inUnitInterval(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value <= 1.0;
}
`,B=`
fn isHeightThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}

fn isReturnThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 1.0 &&
    value <= 15.0 && value == floor(value);
}
`;function V(e,t,n){let{returnNumber:r,mask:i,features:a,height:o,ground:s,plane:c,parameters:l,output:u}=n,p=r.length,{status:m}=u,h=(n,r)=>v(e,`${t}-internal-${n}`,`uint32`,r),g=h(`plane-state`,p+3),C=[],w=y,T={...w(`thresholds`,l),type:`u32`},E=(n,r)=>C.push(b(e,{...r,id:`${t}-${n}`,operation:P,variant:n}));if(C.push(x(e,{id:`${t}-clear-plane-state`,operation:P,view:g,type:`u32`,value:`0u`})),E(`check-evidence`,{invocationCount:1,bindings:[T,w(`planeValidity`,c.validity),w(`planeCount`,c.status.count),w(`planeRequiredCount`,c.status.requiredCount),w(`planeOverflow`,c.status.overflow),w(`planeCode`,c.status.code),...s.complete?[w(`groundComplete`,s.complete)]:[],w(`planeState`,g,`read_write`)],declarations:S+F+z+B,body:`
      ${L}
      let parametersValid = ${R} && inUnitInterval(minimumBuildingPlanarity) &&
        isHeightThreshold(minimumBuildingHeight) &&
        isReturnThreshold(maximumBuildingReturnNumber) &&
        isFiniteValue(minimumPlaneSupport) && minimumPlaneSupport >= 3.0 &&
        minimumPlaneSupport <= ${d}.0 &&
        minimumPlaneSupport == floor(minimumPlaneSupport) &&
        inUnitInterval(maximumVegetationPlanarity) &&
        isHeightThreshold(minimumVegetationHeight) &&
        isReturnThreshold(minimumVegetationReturnNumber);
      let liveCount = planeCount[planeCountOffset];
      let requiredCount = planeRequiredCount[planeRequiredCountOffset];
      let overflow = planeOverflow[planeOverflowOffset];
      let outcome = planeCode[planeCodeOffset];
      let planeIsValid = planeValidity[planeValidityOffset];
      let fullPrefix = overflow == 0u && liveCount == requiredCount;
      let clippedPrefix = overflow == 1u && liveCount == ${c.sourceRows.length}u &&
        requiredCount > liveCount;
      let emptyPlane = (outcome == ${f.degenerate}u ||
        outcome == ${f.insufficientSupport}u) && planeIsValid == 0u &&
        liveCount == 0u && fullPrefix;
      let usablePlane = outcome == ${f.valid}u && planeIsValid == 1u &&
        requiredCount >= 3u && requiredCount <= ${p}u &&
        requiredCount <= ${d}u &&
        liveCount <= ${c.sourceRows.length}u && (fullPrefix || clippedPrefix);
      var flags = select(INCOMPLETE_PLANE | MALFORMED_PLANE, 0u, emptyPlane || usablePlane);
      if (usablePlane) {
        flags |= select(0u, INCOMPLETE_PLANE, clippedPrefix);
        flags |= LIVE_PLANE;
        planeState[planeStateOffset + OMITTED_COUNT_WORD] = requiredCount - liveCount;
        if (parametersValid && f32(requiredCount) >= minimumPlaneSupport) {
          flags |= QUALIFIED_PLANE;
        }
      }
      flags |= select(INVALID_PARAMETERS, 0u, parametersValid);
      ${s.complete?`flags |= select(INCOMPLETE_GROUND, 0u, groundComplete[groundCompleteOffset] == 1u);`:``}
      planeState[planeStateOffset] = flags;
    `}),p>0){c.sourceRows.length>0&&E(`scatter-plane-membership`,{invocationCount:c.sourceRows.length,bindings:[w(`planeRows`,c.sourceRows),w(`planeCount`,c.status.count),w(`planeState`,g,`atomic`)],declarations:F,body:`
          let liveCount = planeCount[planeCountOffset];
          if (index >= liveCount ||
              (atomicLoad(&planeState[planeStateOffset]) & LIVE_PLANE) == 0u) {
            return;
          }
          let sourceRow = planeRows[planeRowsOffset + index];
          if (sourceRow >= ${p}u ||
              (index > 0u && planeRows[planeRowsOffset + index - 1u] >= sourceRow)) {
            atomicOr(&planeState[planeStateOffset], INCOMPLETE_PLANE | MALFORMED_PLANE);
            return;
          }
          // Even malformed nonadjacent duplicate IDs cannot create a write race.
          atomicStore(&planeState[planeStateOffset + MEMBERSHIP_BASE + sourceRow], 1u);
          if (index + 1u == liveCount) {
            let firstOmittedRow = sourceRow + 1u;
            let omittedCount = atomicLoad(&planeState[planeStateOffset + OMITTED_COUNT_WORD]);
            if (omittedCount > ${p}u - firstOmittedRow) {
              atomicOr(&planeState[planeStateOffset], INCOMPLETE_PLANE | MALFORMED_PLANE);
            }
            atomicStore(&planeState[planeStateOffset + TAIL_BEGIN_WORD], firstOmittedRow);
          }
        `});let n=h(`row-rules`,p),l=h(`invalid-flags`,p);E(`evaluate-non-ground-rules`,{invocationCount:p,bindings:[w(`returnNumbers`,r),...i?[w(`sourceMask`,i)]:[],{...w(`shapes`,a.shapes),type:`u32`},w(`featureStatus`,a.status),{...w(`heights`,o.heights),type:`u32`},w(`heightStatus`,o.status),T,w(`rowRules`,n,`read_write`)],declarations:S+I+z,body:`
        ${i?`if (sourceMask[sourceMaskOffset + index] == 0u) {
          rowRules[rowRulesOffset + index] = 0u;
          return;
        }`:``}
        let planarityWord = shapes[shapesOffset + 3u * index + 1u];
        let heightWord = heights[heightsOffset + index];
        let planarity = bitcast<f32>(planarityWord);
        let relativeHeight = bitcast<f32>(heightWord);
        let returnNumber = returnNumbers[returnNumbersOffset + index];
        var flags = ADMITTED;
        if (featureStatus[featureStatusOffset + index] == 0u &&
            heightStatus[heightStatusOffset + index] == 0u &&
            !isSubnormalWord(planarityWord) && !isSubnormalWord(heightWord) &&
            inUnitInterval(planarity) && isFiniteValue(relativeHeight) &&
            returnNumber >= 1u && returnNumber <= 15u) {
          ${L}
          flags |= USABLE_EVIDENCE;
          if (planarity >= minimumBuildingPlanarity && relativeHeight >= minimumBuildingHeight &&
              f32(returnNumber) <= maximumBuildingReturnNumber) {
            flags |= BUILDING_EVIDENCE;
          }
          if (planarity <= maximumVegetationPlanarity && relativeHeight >= minimumVegetationHeight &&
              f32(returnNumber) >= minimumVegetationReturnNumber) {
            flags |= VEGETATION_EVIDENCE;
          }
        }
        rowRules[rowRulesOffset + index] = flags;
      `}),E(`publish-classifications`,{invocationCount:p,bindings:[w(`rowRules`,n),w(`groundMask`,s.groundMask),w(`groundEvidence`,s.evidence),w(`planeState`,g),w(`classOut`,u.classifications,`read_write`),w(`validityOut`,u.validity,`read_write`),w(`invalidFlags`,l,`read_write`)],declarations:F+I,body:`
        let frameFlags = planeState[planeStateOffset];
        let rules = rowRules[rowRulesOffset + index];
        let admitted = (rules & ADMITTED) != 0u;
        var label = ${M.missing}u;
        if (admitted && (frameFlags & INCOMPLETE_GROUND) == 0u &&
            groundEvidence[groundEvidenceOffset + index] ${s.kind===`cloth`?`!=`:`==`} 0u) {
          if (groundMask[groundMaskOffset + index] != 0u) {
            label = ${M.ground}u;
          } else if ((frameFlags & INVALID_PARAMETERS) == 0u &&
                     (rules & USABLE_EVIDENCE) != 0u) {
            let buildingCandidate = (rules & BUILDING_EVIDENCE) != 0u;
            let qualifiedPlane = (frameFlags & QUALIFIED_PLANE) != 0u;
            let planeMember = planeState[planeStateOffset + MEMBERSHIP_BASE + index] != 0u;
            let malformedPlane = (frameFlags & MALFORMED_PLANE) != 0u;
            let firstOmittedRow = planeState[planeStateOffset + TAIL_BEGIN_WORD];
            let omittedCount = planeState[planeStateOffset + OMITTED_COUNT_WORD];
            let inOmittedRange = omittedCount != 0u && index >= firstOmittedRow;
            let allTailRowsAreMembers = omittedCount == ${p}u - firstOmittedRow;
            let unresolved = buildingCandidate &&
              (malformedPlane || (qualifiedPlane && inOmittedRange && !allTailRowsAreMembers));
            if (!unresolved) {
              label = select(${M.unknown}u, ${M.vegetation}u, (rules & VEGETATION_EVIDENCE) != 0u);
              if (buildingCandidate && qualifiedPlane &&
                  (planeMember || (inOmittedRange && allTailRowsAreMembers))) {
                label = ${M.building}u;
              }
            }
          }
        }
        let valid = label != ${M.missing}u;
        classOut[classOutOffset + index] = label;
        validityOut[validityOutOffset + index] = u32(valid);
        invalidFlags[invalidFlagsOffset + index] = u32(admitted && !valid);
      `}),C.push(...new _({id:`${t}-internal-count-invalid`,input:l,output:m.invalidCount,operation:`sum`}).getCommandNodes(e))}else C.push(x(e,{id:`${t}-clear-invalid-count`,operation:P,view:m.invalidCount,type:`u32`,value:`0u`}));return E(`publish-status`,{invocationCount:1,bindings:[w(`planeState`,g),w(`invalidCount`,m.invalidCount),w(`inputIncompleteOut`,m.inputIncomplete,`read_write`),w(`completeOut`,m.complete,`read_write`)],declarations:F,body:`
      let flags = planeState[planeStateOffset];
      inputIncompleteOut[inputIncompleteOutOffset] = u32((flags & INCOMPLETE_INPUT) != 0u);
      completeOut[completeOutOffset] = u32(
        (flags & (INCOMPLETE_INPUT | INVALID_PARAMETERS)) == 0u && invalidCount[invalidCountOffset] == 0u
      );
    `}),C}var H=[`complete`,`invalidCount`,`inputIncomplete`],U=256,W=3*U*Uint32Array.BYTES_PER_ELEMENT,G=10,K=new WeakMap,q=class{id;output;planeStatus;estimatedCommandNodeCount=G;bindings;frameViews;rowViews;constructor(t){let n=p(t,[`id`,`returnNumber`,`mask`,`features`,`height`,`ground`,`plane`,`parameters`,`output`]),i=n.id??`gpu-pointcloud-rule-classification`,u={id:i,contributor:D};this.id=i;let{returnNumber:f,mask:h,parameters:_}=n;s(f,[`uint32`],u,`returnNumber`);let v=f.length;o(i,`returnNumber.length`,v,0,O),s(_,[`float32`],u,`parameters`),r(i,`parameters`,_,j),h!==void 0&&(s(h,[`uint32`],u,`mask`),r(i,`mask`,h,v)),e(i,n.features!=null&&typeof n.features==`object`,`features must supply shapes and status`);let{shapes:y,status:b}=p(n.features,[`shapes`,`status`]);s(y,[`float32x3`],u,`features.shapes`),r(i,`features.shapes`,y,v),e(i,n.height!=null&&typeof n.height==`object`,`height must supply heights and status`);let{heights:x,status:S}=p(n.height,[`heights`,`status`]);s(x,[`float32`],u,`height.heights`),r(i,`height.heights`,x,v),e(i,n.ground!=null&&typeof n.ground==`object`,`ground must supply groundMask and evidence`);let{kind:C,groundMask:w,status:T}=p(n.ground,[`kind`,`groundMask`,`status`]);e(i,C===`ground`||C===`smrf`||C===`cloth`,`ground.kind must be ground, smrf or cloth`),s(w,[`uint32`],u,`ground.groundMask`),r(i,`ground.groundMask`,w,v);let E,k;if(C===`cloth`){let t=n.ground;({validity:E}=p(t,[`validity`]));let a=T;e(i,typeof a==`object`&&!!a,`ground.status must supply complete`),{complete:k}=p(a,[`complete`]),s(k,[`uint32`],u,`ground.status.complete`),r(i,`ground.status.complete`,k,1)}else E=T;let A=C===`cloth`?`ground.validity`:`ground.status`;e(i,n.plane!=null&&typeof n.plane==`object`,`plane must supply compact source rows and status`);let{sourceRows:M,validity:N,status:P}=p(n.plane,[`sourceRows`,`validity`,`status`]);e(i,typeof P==`object`&&!!P,`plane.status must supply count, requiredCount, overflow, code and iteration diagnostics`);let F=p(P,[`count`,`requiredCount`,`overflow`,`code`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`]);this.planeStatus=F,s(M,[`uint32`],u,`plane.sourceRows`),o(i,`plane.sourceRows.length`,M.length,0,d),e(i,n.output!=null&&typeof n.output==`object`,`output must supply caller-owned views`);let{classifications:I,validity:L,status:R}=p(n.output,[`classifications`,`validity`,`status`]);e(i,typeof R==`object`&&!!R,`output.status must supply scalar views`);let z=m(i,R,H),B=Object.freeze({classifications:I,validity:L,status:z});s(b,[`uint32`],u,`features.status`),s(S,[`uint32`],u,`height.status`),s(E,[`uint32`],u,A),s(I,[`uint32`],u,`output.classifications`),s(L,[`uint32`],u,`output.validity`);let V={"features.status":b,"height.status":S,[A]:E,"output.classifications":I,"output.validity":L};for(let[e,t]of Object.entries(V))r(i,e,t,v);let U={"plane.validity":N,"plane.status.count":F.count,"plane.status.requiredCount":F.requiredCount,"plane.status.overflow":F.overflow,"plane.status.code":F.code},W={"output.status.complete":z.complete,"output.status.invalidCount":z.invalidCount,"output.status.inputIncomplete":z.inputIncomplete},G={"plane.status.iterationCount":F.iterationCount,"plane.status.converged":F.converged,"plane.status.iterationLimitReached":F.iterationLimitReached,"plane.status.approximation":F.approximation};for(let[e,t]of Object.entries({...U,...G,...W}))s(t,[`uint32`],u,e),r(i,e,t,1);let q={returnNumber:f,mask:h,"features.shapes":y,"features.status":b,"height.heights":x,"height.status":S,"ground.groundMask":w,[A]:E},J={parameters:_,"ground.status.complete":k,...U},Y={...q,...J,...G,"plane.sourceRows":M},X={"output.classifications":I,"output.validity":L},Z={"output.status.complete":z.complete,"output.status.inputIncomplete":z.inputIncomplete},Q={...X,...W};this.frameViews={...J,...W},this.rowViews={...q,...X},l(i,Q,Y),g(i,Q,{separateDispatches:!0}),v>0&&g(i,X),g(i,Z),a(i,Z,{"output.status.invalidCount":z.invalidCount}),this.output=B,this.bindings={returnNumber:f,mask:h,parameters:_,output:B,features:{shapes:y,status:b},height:{heights:x,status:S},ground:{kind:C,groundMask:w,evidence:E,complete:k},plane:{sourceRows:M,validity:N,status:F}},c(i,this.estimatedCommandNodeCount),K.set(this,{inputViews:Y,outputViews:Q})}getCommandNodes(e){let{id:r,bindings:a}=this,{limits:o}=e.device,s=a.returnNumber.length,{inputViews:c,outputViews:l}=K.get(this),u={...c,...l};n(r,e,Object.values(u)),h(e,r,s>0?{...this.frameViews,...this.rowViews,"plane.sourceRows":a.plane.sourceRows.length>0?a.plane.sourceRows:void 0}:this.frameViews);let d=a.ground.complete||s>0&&a.mask?8:7;i(r,`kernel storage bindings`,d,o.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let f=(s+3)*Uint32Array.BYTES_PER_ELEMENT;return t(e.device,r,`plane membership scratch`,f,`reduce the point count`),i(r,`plane membership scratch byteLength`,f,o.maxBufferSize,`maxBufferSize`),s>0&&(i(r,`reduction workgroup size`,U,o.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),i(r,`reduction workgroup size`,U,o.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`),i(r,`reduction workgroup storage bytes`,W,o.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`)),V(e,r,a)}},{unknown:J,ground:Y,vegetation:X,building:Z}=M,Q=Array.from({length:8},(e,t)=>{let n=T[[Y,Z,X,J].indexOf(t)]?.color??`#808080`;return[1,3,5].map(e=>Number.parseInt(n.slice(e,e+2),16)/255)}),$=C({parameters:E,caption:`GPU labels on generated lidar returns with supplied roof membership, ground labels, and local shape and height evidence. Unknown marks a usable return that matches neither rule.`,createInputs({world:e}){let t=[],n=[],r=[],i=[],a=[],o=[];for(let s=0;s<12;s++)for(let c=0;c<18;c++){let l=s>=4&&s<=8&&c>=3&&c<=8,u=((c-13)/3)**2+((s-6)/4)**2<=1,d=s===2&&c>=6&&c<=11,f=(c*5+s*3)%11/10;l&&o.push(r.length),t.push(e.width*(c+1)/19,(s+1)/13),n.push(.9,l?.4+f*.55:.125+f*.55,.1),r.push(l?3:u?1.25+2*f:d?.75:0),i.push(Number(!l&&!u&&!d)),a.push(l?1:2)}return{footprints:Float32Array.from(t),shapes:Float32Array.from(n),heights:Float32Array.from(r),groundMask:Uint32Array.from(i),returnNumbers:Uint32Array.from(a),sourceRows:Uint32Array.from(o)}},build(e,t){let n=t.heights.length,r=(t,n)=>e.upload(t,`uint32`,Uint32Array.of(n)),i=e.upload(`footprints`,`float32x2`,t.footprints),a=e.allocate(`clean-evidence`,`uint32`,n),o=e.allocate(`thresholds`,`float32`,j),s=e.allocate(`classifications`,`uint32`,n);return e.graph.add(new q({returnNumber:e.upload(`return-numbers`,`uint32`,t.returnNumbers).view,features:{shapes:e.upload(`shapes`,`float32x3`,t.shapes).view,status:a.view},height:{heights:e.upload(`heights`,`float32`,t.heights).view,status:a.view},ground:{kind:`ground`,groundMask:e.upload(`ground-mask`,`uint32`,t.groundMask).view,status:a.view},plane:{sourceRows:e.upload(`source-rows`,`uint32`,t.sourceRows).view,validity:r(`plane-validity`,1).view,status:{count:r(`plane-count`,t.sourceRows.length).view,requiredCount:r(`plane-required-count`,t.sourceRows.length).view,overflow:r(`plane-overflow`,0).view,code:r(`plane-code`,0).view,iterationCount:r(`plane-iterations`,1).view,converged:r(`plane-converged`,0).view,iterationLimitReached:r(`plane-iteration-limit-reached`,1).view,approximation:r(`plane-approximation`,1).view}},parameters:o.view,output:{classifications:s.view,validity:e.allocate(`validity`,`uint32`,n).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{footprints:i,classifications:s},update:({minimumBuildingPlanarity:e,maximumVegetationPlanarity:t})=>o.write(N({minimumBuildingPlanarity:e,minimumBuildingHeight:2,maximumBuildingReturnNumber:2,minimumPlaneSupport:7,maximumVegetationPlanarity:t,minimumVegetationHeight:1,minimumVegetationReturnNumber:2}))}},interaction:w(E,{kind:`pad`,hint:`adjust planarity thresholds`,x:`minimumBuildingPlanarity`,y:`maximumVegetationPlanarity`,decorate({minimumBuildingPlanarity:e,maximumVegetationPlanarity:t},n){return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Building ≥ ${e.toFixed(3)} · Vegetation ≤ ${t.toFixed(3)}`}}}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.footprints,radius:2},{layer:`dots`,positions:e.footprints,values:e.classifications,ramp:`categorical`,range:[0,7],categories:Q,radius:3}]});export{$ as default};