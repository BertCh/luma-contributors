import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as s}from"./gpu-reduction-3lRYdrui.js";import{C as c,D as l,F as u,N as d,_ as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,s as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as v}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{i as y}from"./splat-limits-CvlJG0xx.js";import{i as b}from"./splat-scene-BBLMb_cA.js";import{a as x,i as S,o as C,t as w}from"./splat-ray-walk-nodes-ImH_tsHt.js";import{l as T,o as E,r as D}from"./graph-k_NDdRny.js";import{n as O,t as k}from"./gpu-splat-ray-grid-BQuqnt1M.js";import{i as A}from"./scene-B2czsKer.js";var j=8192;function M(t,{startOffset:n=0,maximumDistance:r=1e3,minimumAlpha:i=y}){e(t,Number.isFinite(Math.fround(n))&&n>=0,`startOffset must be finite float32 in [0, maximum finite float32]`),e(t,Number.isFinite(Math.fround(r))&&Math.fround(r)>=2**-126,`maximumDistance must be finite float32 in [2^-126, maximum finite float32]`),e(t,i>=0&&i<=1,`minimumAlpha must be in [0, 1]`);let a=new Float32Array([n,r,i]),o=Math.fround(a[0]+a[1]);return e(t,Number.isFinite(o)&&o>a[0],`startOffset + maximumDistance must be finite and greater than startOffset in float32`),a}var N=`
let startOffset = readParameters(0u);
let maximumDistance = readParameters(1u);
let responseThreshold = readParameters(2u);
// Preserve small offsets by clipping in ray-parameter space.
tMin = startOffset;
tMax = startOffset + maximumDistance;
let invalidDirectionSegment: bool = !isSplatFinite(tMin) || tMin < 0.0 ||
  !isSplatFinite(maximumDistance) || maximumDistance < 0x1p-126f ||
  !isSplatFinite(tMax) || tMax <= tMin ||
  !isSplatFinite(responseThreshold) || responseThreshold < 0.0 || responseThreshold > 1.0;
`,P=Object.freeze({invalidTarget:1,outsideGrid:2,truncatedWalk:4}),F=4,I=4,L=P.invalidTarget|P.outsideGrid,R=L|P.truncatedWalk;function z(e,t){return`readParameters(${t}u)`}function B(t){let n=a(t,[`id`,`operation`,`scene`,`rayGrid`,`targets`,`normals`,`directionCount`,`parameters`,`parameterValues`,`maximumRayCells`,`maximumCellSplats`,`directionInputs`,`directionDeclarations`,`generateDirection`,`reductionDeclarations`,`initialize`,`accumulate`,`finish`,`outputs`,`validity`,`targetStatus`,`candidateOverflow`,`invalidCount`,`approximation`,`countInvalidSceneRows`]),{id:r,targets:i,normals:o,directionCount:s,parameters:c,validity:l,targetStatus:g,candidateOverflow:_,invalidCount:v,approximation:y}=n;f(r,`directionCount`,s,1,j,`MAXIMUM_SPLAT_DIRECTION_COUNT`),e(r,i!=null,`targets must be given`),p(i,[`float32x3`],`${r} targets`);let b=i.length,S=b*s;f(r,`targets.length * directionCount`,S,0,w,`GPU_SPLAT_MAXIMUM_RAY_COUNT`),o&&(p(o,[`float32x3`],`${r} normals`),d(r,`normals`,o,b)),c&&p(c,[`float32`],`${r} parameters`);let C=c??n.parameterValues?.slice()??M(r,{});e(r,C.length>=3,`parameters must supply at least 3 words`);let T={...n.directionInputs};e(r,Object.keys(T).length<=1,`directionInputs supports at most one storage binding`);let E=Object.fromEntries(Object.entries(n.outputs).map(([e,t])=>[e,a(t,[`view`,`stride`])]));e(r,Object.keys(E).length<=4,`outputs supports at most four product views`);for(let[t,{view:n,stride:i=1}]of Object.entries(E))e(r,n!=null,`output.${t} must be given`),p(n,[`float32`],`${r} output.${t}`),d(r,`output.${t}`,n,b*i);for(let[t,n,i]of[[`validity`,l,b],[`targetStatus`,g,b],[`candidateOverflow`,_,1],[`invalidCount`,v,1]])e(r,n!=null,`output.${t} must be given`),p(n,[`uint32`],`${r} output.${t}`),d(r,`output.${t}`,n,i);y!==void 0&&(e(r,y!=null,`output.status.approximation must be a uint32 view`),p(y,[`uint32`],`${r} output.status.approximation`),d(r,`output.status.approximation`,y,1));let D=x({id:r,operation:n.operation,scene:n.scene,rayGrid:n.rayGrid,dispatch:{kind:`generated`,rayCount:S,generate:`
let targetIndex = index / ${s}u;
let directionIndex = index % ${s}u;
${o?`
let targetPosition = readPackedTargets(targetIndex * 2u);
let normal = readPackedTargets(targetIndex * 2u + 1u);`:`
let targetPosition = readDirectionTargets(targetIndex);
let normal = vec3f(0.0, 0.0, 1.0);`}
var sampleWeight = 1.0;
var sampleSector = 0u;
${n.generateDirection}
${N}
zeroLength = !isRayVectorFinite(direction) || isRayDirectionZero(direction) ||
  !isSplatFinite(sampleWeight) || sampleWeight <= 0.0;
origin = targetPosition;
if (zeroLength) {
  sampleWeight = 0.0;
  direction = vec3f(0.0, 0.0, 1.0);
}
invalidRay = invalidDirectionSegment || !isRayVectorFinite(targetPosition) ||
  !isRayVectorFinite(normal) || isRayDirectionZero(normal);
let unitNormal = getSplatUnitVector(normal);
`},walk:`unordered`,parameters:c,minimumAlpha:c?{parameterIndex:2}:void 0,maximumRayCells:n.maximumRayCells,maximumCellSplats:n.maximumCellSplats,inputs:{directionTargets:i,...T},candidateOverflow:S===0?_:void 0,declarations:n.directionDeclarations,initialize:`
let targetInGrid = targetPosition - gridOrigin;
let localError = vec3f(
  getAdditionRoundingError(targetPosition.x, -gridOrigin.x, targetInGrid.x),
  getAdditionRoundingError(targetPosition.y, -gridOrigin.y, targetInGrid.y),
  getAdditionRoundingError(targetPosition.z, -gridOrigin.z, targetInGrid.z)
);
let excess = fma(vec3f(-cellSize), vec3f(shape), targetInGrid);
let outsideGrid = !invalidRay && gridValid && (any(targetPosition < gridOrigin) || any(excess >= -localError));
zeroLength = zeroLength || outsideGrid;
let incidence = max(0.0, dot(unitNormal, direction));
`,finish:`
let code = select(0u, ${P.invalidTarget}u, invalidRay) |
  select(0u, ${P.outsideGrid}u, outsideGrid) |
  select(0u, ${P.truncatedWalk}u, truncated);
writeDirectionSamples(index, vec4f(segmentTransmittance, sampleWeight, incidence, f32(code | (sampleSector << 3u))));
`}),O={...Object.fromEntries(Object.entries(E).map(([e,{view:t}])=>[e,t])),validity:l,targetStatus:g,candidateOverflow:_,invalidCount:v,approximation:y},k={targets:i,normals:o,parameters:c,...T,...D.scene,gridParameters:D.rayGrid.parameters,gridOffsets:D.rayGrid.cellOffsets,sceneRows:D.rayGrid.sceneRows,...Object.fromEntries(Object.entries(D.rayGrid.status).map(([e,t])=>[`rayGrid.status.${e}`,t]))};h(r,O,k);let A=new Map;for(let[t,n]of Object.entries(O)){if(!n)continue;let i=n.buffer.defaultBuffer?u(n.buffer.defaultBuffer):n.buffer;e(r,!A.has(i),`output.${t} must not share a buffer with output.${A.get(i)}`),A.set(i,t)}let F=n.countInvalidSceneRows?D.rayGrid.status.invalidCount:void 0,L=!!(n.countInvalidSceneRows&&!F&&D.rowCount),R=(S?D.estimatedCommandNodeCount+3+Number(!!o)+I:D.estimatedCommandNodeCount)+Number(S!==0&&!c)+Number(!!y)+(L?5:1);return m(r,R),{...n,outputs:E,destinations:O,upstream:k,ray:D,pairCount:S,targetCount:b,sceneInvalidCount:F,classifyScene:L,directionInputs:T,parameterSource:C,estimatedCommandNodeCount:R}}function V(e,a){let{id:u,operation:d,pairCount:p,targetCount:m,directionCount:h,ray:y,targets:x,normals:C,directionInputs:w,parameters:T,outputs:E,validity:D,targetStatus:O,candidateOverflow:k,approximation:A,parameterSource:j}=a,M=e.device.limits.maxComputeWorkgroupsPerDimension,N=y.rayGrid.status,I=p!==0&&y.hasCandidates||a.classifyScene;l(u,e,[...Object.values(a.upstream),...Object.values(a.destinations)]),g(e,u,{"output.status.candidateOverflow":k,"output.status.invalidCount":a.invalidCount,"output.status.approximation":A,...p?{...Object.fromEntries(Object.entries(E).map(([e,{view:t}])=>[e,t])),validity:D,targetStatus:O,targets:x,normals:C,parameters:T,...w,"rayGrid.parameters":y.rayGrid.parameters}:{},...I?{"scene.positions":y.scene.positions,"scene.scales":y.scene.scales,"scene.rotations":y.scene.rotations,"scene.opacities":y.scene.opacities,"scene.mask":y.scene.mask}:{},...p&&y.hasCandidates?{"rayGrid.cellOffsets":y.rayGrid.cellOffsets,"rayGrid.sceneRows":y.rayGrid.sceneRows,"rayGrid.status.count":N.count}:{},"rayGrid.status.overflow":N.overflow,"rayGrid.status.candidateOverflow":N.candidateOverflow,"rayGrid.status.complete":N.complete,"rayGrid.status.unresolvedCount":N.unresolvedCount,"rayGrid.status.invalidCount":a.sceneInvalidCount});let z=[N.candidateOverflow,N.complete,N.unresolvedCount].filter(Boolean).length,B=(t,n)=>{c(e.device,u,t,n,`reduce the ray, target or scene count`),f(u,`${t} byteLength`,n,0,e.device.limits.maxBufferSize,`maxBufferSize`)},V=a.classifyScene?5+Number(!!y.scene.mask):0,U=()=>A?[r(e,{id:`${u}-approximation`,operation:d,invocationCount:1,bindings:[n(`approximation`,A,`read_write`)],body:`approximation[approximationOffset] = 1u;`})]:[];if(a.classifyScene&&(B(`scene invalid flags`,y.rowCount*4),o(u,y.rowCount,t(y.rowCount),M),o(u,y.rowCount,256,M)),!p)return f(u,`storage bindings per dispatch`,Math.max(2+z,V),0,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),[...S(e,y),...H(e,a),...U()];let W=Object.keys(w).length,G=3+Number(y.hasCandidates)+z,K=Math.max(V,G,y.hasCandidates?5+Number(!!y.scene.mask):0,4+Number(!!C)+Object.keys(E).length,4+3*Number(y.hasCandidates)+W);f(u,`storage bindings per dispatch`,K,0,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),o(`${u} target-direction pairs`,p,32,M);for(let e of[p,m,y.hasCandidates?y.rowCount:1])o(u,e,t(e),M);o(`${u} diagnostic rows`,m,256,M),B(`target-direction sample scratch`,p*F*4),B(`target diagnostic scratch`,m*4),B(`ray grid metadata scratch`,32),j instanceof Float32Array&&B(`parameter scratch`,j.byteLength),C&&B(`packed target and normal scratch`,m*24),y.hasCandidates&&B(`packed ray scene scratch`,y.rowCount*48);let{parameters:q,nodes:J}=_(e,`${u}-direction-parameters`,j),Y=y.inputs;if(C){let t=i(e,`${u}-targets-and-normals`,`float32x3`,m*2);J.push(r(e,{id:`${u}-pack-targets`,operation:d,invocationCount:m,bindings:[n(`directionTargets`,x),n(`normals`,C),n(`packedTargets`,t,`read_write`)],body:Array.from({length:6},(e,t)=>{let n=t<3?`directionTargets`:`normals`;return`packedTargets[packedTargetsOffset + index * 6u + ${t}u] =
           ${n}[${n}Offset + index * 3u + ${t%3}u];`}).join(`
`)})),Y={packedTargets:t,...w}}let X=i(e,`${u}-direction-samples`,`float32x4`,p);J.push(...S(e,{...y,declarations:y.declarations?.replaceAll(v,``),parameters:q,minimumAlpha:{parameterIndex:2},inputs:Y,outputs:{directionSamples:X}})),J.push(r(e,{id:`${u}-reduce-directions`,operation:d,bindings:[n(`samples`,X),n(`targetValidity`,D,`read_write`),n(`targetStatus`,O,`read_write`),n(`parameters`,q),...C?[n(`normals`,C)]:[],...Object.entries(E).map(([e,{view:t}])=>n(e,t,`read_write`))],invocationCount:m,declarations:`
${C?b:``}
fn readParameters(word: u32) -> f32 { return parameters[parametersOffset + word]; }
${a.reductionDeclarations??``}`,body:`
let sampleStart = samplesOffset + index * ${h*F}u;
var statusCode = 0u;
var missingWord = 0x7fc00000u;
let missingValue = bitcast<f32>(missingWord);
${a.initialize??``}
for (var directionIndex = 0u; directionIndex < ${h}u; directionIndex++) {
  let address = sampleStart + directionIndex * ${F}u;
  let sampleCode = u32(samples[address + 3u]);
  statusCode |= sampleCode & ${R}u;
  if ((sampleCode & ${L}u) != 0u) { continue; }
  let transmission = samples[address];
  let sampleWeight = samples[address + 1u];
  let incidence = samples[address + 2u];
  let sampleSector = sampleCode >> 3u;
  ${a.accumulate}
}
let targetValid = statusCode == 0u;
${C?`
let normalAddress = normalsOffset + index * 3u;
let targetNormal = vec3f(normals[normalAddress], normals[normalAddress + 1u], normals[normalAddress + 2u]);
let unitTargetNormal = getSplatUnitVector(targetNormal);`:`let unitTargetNormal = vec3f(0.0, 0.0, 1.0);`}
let normalUp = unitTargetNormal.z;
targetStatus[targetStatusOffset + index] = statusCode;
targetValidity[targetValidityOffset + index] = u32(targetValid);
${a.finish}
`}));let Z=i(e,`${u}-truncated-targets`,`uint32`,m);return J.push(r(e,{id:`${u}-diagnostics`,operation:d,invocationCount:m,bindings:[n(`targetStatus`,O),n(`lossRows`,Z,`read_write`)],body:`
let code = targetStatus[targetStatusOffset + index];
lossRows[lossRowsOffset + index] = u32((code & ${P.truncatedWalk}u) != 0u);`})),J.push(...new s({id:`${u}-candidate-overflow`,operation:`max`,input:Z,output:k}).getCommandNodes(e)),J.push(...H(e,a),...U()),J}function H(e,t){let{id:a,operation:o,invalidCount:c,classifyScene:l,ray:{scene:u,rowCount:d}}=t,{sceneInvalidCount:f}=t;if(!l)return[r(e,{id:`${a}-publish-invalid-count`,operation:o,invocationCount:1,bindings:[...f?[n(`sceneInvalid`,f)]:[],n(`invalidCount`,c,`read_write`)],body:`invalidCount[invalidCountOffset] = ${f?`sceneInvalid[sceneInvalidOffset]`:`0u`};`})];let p=i(e,`${a}-invalid-scene-rows`,`uint32`,d);return[r(e,{id:`${a}-classify-scene`,operation:o,invocationCount:d,bindings:[n(`positions`,u.positions),n(`scales`,u.scales),n(`rotations`,u.rotations),n(`opacities`,u.opacities),...u.mask?[n(`sceneMask`,u.mask)]:[],n(`invalidSceneRows`,p,`read_write`)],declarations:b,body:`
${u.mask?`if (sceneMask[sceneMaskOffset + index] == 0u) {
  invalidSceneRows[invalidSceneRowsOffset + index] = 0u;
  return;
}`:``}
let positionWord = positionsOffset + 3u * index;
let scaleWord = scalesOffset + 3u * index;
let rotationWord = rotationsOffset + 4u * index;
let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
let scale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
invalidSceneRows[invalidSceneRowsOffset + index] = u32(
  !isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index]));`}),...new s({id:`${a}-scene-invalid-total`,operation:`sum`,input:p,output:c}).getCommandNodes(e)]}var U=4,W=28,G=32,K={maximumRayCells:256,maximumCellSplats:384};function q(e,t){let n=A(e),r=E(n,t),i=r.width*r.height,a=new Float32Array(i*3);for(let e=0;e<r.height;e++){let t=r.northEdge-(e+.5)*r.cellSize;for(let i=0;i<r.width;i++){let o=r.westEdge+(i+.5)*r.cellSize,s=n.getGroundElevation(o,t)+U;a.set([o,t,s],(e*r.width+i)*3)}}return{data:n,grid:r,positions:a,targetCount:i}}function J(e,t){O(t.count);let{scene:n}=T(e,t),r=Math.max(400,t.extent.halfEast+G),i=t.extent.halfNorth+G,a=[Math.ceil(2*r/W),Math.ceil(2*i/W),Math.ceil((t.extent.top+64)/W)],o=e.upload(`ray-grid-settings`,`float32`,C({origin:[-r,-i,-32],cellSize:W})),s=a[0]*a[1]*a[2],c=e.allocate(`ray-grid-offsets`,`uint32`,s+1),l=e.allocate(`ray-grid-pairs`,`uint32`,t.count*12),u=D(e,`ray-grid`,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`invalidCount`,`unresolvedCount`,`complete`]),d=new k({scene:n,dimensions:a,parameters:o.view,maximumRowCells:27,output:{cellOffsets:c.view,sceneRows:l.view,status:u.views}});return e.graph.add(d),{scene:n,rayGrid:d.port}}export{P as a,M as c,j as i,B as l,J as n,z as o,q as r,V as s,K as t};