import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as g,n as _,r as v,t as y}from"./splat-collision-query-kernels-DD-zYPzX.js";import{i as b,n as x,r as S,t as C}from"./splat-scene-BBLMb_cA.js";import{p as w}from"./wgsl-common-BKrfDSni.js";import{d as T,s as E,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as O,f as k,u as A}from"./splat-walkable-surface-parameters-CJwXGUyg.js";import{t as ee}from"./gpu-reduction-3lRYdrui.js";import{t as te}from"./gpu-segmented-reduction-CKOHljCl.js";import{n as ne}from"./define-run-CmSjKmXo.js";import{a as re}from"./pointer-overlay-BrluZLp7.js";import{n as ie,o as j,t as M}from"./display-DupAEhRQ.js";import{r as N}from"./graph-k_NDdRny.js";import{lr as P}from"./entry-preview-BpX85BBF.js";var F=`gpu-splat-clearance-corridor`,I=4097,L=262144;function R(e={},t=F){let{sigmaLevel:n=3,minimumClearance:r=.25}=e;h(t,`sigmaLevel`,n,k,16),h(t,`minimumClearance`,r,A,O);let i=e.maximumClearance??Math.max(1,r);return h(t,`maximumClearance`,i,Math.fround(r),O),new Float32Array([n,r,i])}var z=Object.freeze({clear:1,blocked:2,unresolved:3,clearLimitedByContact:4,clearLimitedByUnresolved:5}),B=z,V=`
const SCENE_SKIPPED: u32 = 0u;
const SCENE_READY: u32 = 1u;
const SCENE_INVALID: u32 = 2u;
`,H=`
const CANDIDATE_WORDS: u32 = 5u;
const CANDIDATE_RADIUS: u32 = 3u;
const CANDIDATE_CLEARANCE: u32 = 4u;
const CLEARANCE_LEVEL_COUNT: u32 = 5u;
const CLEARANCE_LEVEL_STEP: f32 = 1.0 / f32(CLEARANCE_LEVEL_COUNT - 1u);
`,U=`
const NO_CORRIDOR_WITNESS: u32 = 0xffffffffu;
const UNRESOLVED_WITNESS_BIT: u32 = 0x80000000u;
const CORRIDOR_CHOICE_WORDS: u32 = 3u;
`,W=`
const MAXIMUM_LOCAL_DISTANCE: f32 = ${D(O)};
fn readCorridorWaypoint(row: u32) -> vec3u {
  let base = pathOffset + 3u * row;
  return vec3u(path[base], path[base + 1u], path[base + 2u]);
}
`,G=`
${b}
${_}
${V}

fn storeCorridorAxis(base: u32, axis: vec3f, radiusWord: u32) {
  let words = bitcast<vec3u>(axis);
  preparedScene[base] = words.x;
  preparedScene[base + 1u] = words.y;
  preparedScene[base + 2u] = words.z;
  preparedScene[base + 3u] = radiusWord;
}
`,K=`
${H}
${W}
${w}

fn isCorridorParameterRange(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}

fn isCorridorFrameValid(sigma: f32, minimum: f32, maximum: f32) -> bool {
  return isCorridorParameterRange(sigma, ${D(k)},
    ${D(16)}) &&
    isCorridorParameterRange(minimum, ${D(A)},
      MAXIMUM_LOCAL_DISTANCE) && isCorridorParameterRange(maximum, minimum, MAXIMUM_LOCAL_DISTANCE);
}

fn getCorridorEndpointExtent(endpoint: vec3f, center: vec3f) -> f32 {
  let delta = endpoint - center;
  // Keep the sqrt input normal. The distance floor is 2^-32 meters, well below any tested clearance.
  return sqrt(max(dot(delta, delta), 0x1p-64f));
}
`,q=`
  let section = index / CLEARANCE_LEVEL_COUNT;
  let level = index % CLEARANCE_LEVEL_COUNT;
  let base = candidatesOffset + index * CANDIDATE_WORDS;
  let pathFlag = invalidFlagsOffset + section;
  let sigma = parameters[parametersOffset];
  let minimum = parameters[parametersOffset + 1u];
  let maximum = parameters[parametersOffset + 2u];
  if ((invalidFlags[pathFlag] | invalidFlags[pathFlag + 1u]) != 0u ||
      !isCorridorFrameValid(sigma, minimum, maximum)) {
    candidates[base + CANDIDATE_RADIUS] = 0u;
    return;
  }
  let start = bitcast<vec3f>(readCorridorWaypoint(section));
  let finish = bitcast<vec3f>(readCorridorWaypoint(section + 1u));
  let center = 0.5 * (start + finish);
  let fraction = f32(level) * CLEARANCE_LEVEL_STEP;
  let nominal = clamp(minimum + (maximum - minimum) * fraction, minimum, maximum);
  let clearance = select(nominal, maximum, level == CLEARANCE_LEVEL_COUNT - 1u);
  // Measure from the actual rounded center. By convexity the maximum centreline distance
  // occurs at one of the endpoints. The 2^-18 relative pad covers endpoint differences,
  // dot, sqrt and both radius operations. The distance floor covers flushed tiny products.
  let extent = max(getCorridorEndpointExtent(start, center), getCorridorEndpointExtent(finish, center));
  let radius = (extent + clearance) * (1.0 + 0x1p-18f);
  let centerWords = bitcast<vec3u>(center);
  candidates[base] = centerWords.x;
  candidates[base + 1u] = centerWords.y;
  candidates[base + 2u] = centerWords.z;
  candidates[base + CANDIDATE_RADIUS] = bitcast<u32>(radius);
  candidates[base + CANDIDATE_CLEARANCE] = bitcast<u32>(clearance);
`,J=`
${y}
${H}
${U}
${V}
${v(`Splat`,`preparedScene`)}

override SCENE_COUNT: u32;

fn testCorridorContact(candidateBase: u32, sceneRow: u32) -> u32 {
  let radiusWord = candidates[candidateBase + CANDIDATE_RADIUS];
  let sceneBase = preparedSceneOffset + sceneRow * COLLISION_SHAPE_WORD_COUNT;
  let sceneState = preparedScene[sceneBase + 3u];
  if (radiusWord == 0u || sceneState == SCENE_SKIPPED) { return NO_CORRIDOR_WITNESS; }
  if (sceneState == SCENE_INVALID) { return UNRESOLVED_WITNESS_BIT | sceneRow; }
  let sceneCenter = readSplatGroup(sceneBase);
  let ellipsoid = readSplatShape(sceneBase);
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  let sphere = CollisionShape(identity, vec3u(radiusWord));
  let sphereCenter = vec3u(candidates[candidateBase], candidates[candidateBase + 1u], candidates[candidateBase + 2u]);
  let score = getCollisionContactScore(sphere, ellipsoid, sphereCenter, sceneCenter.xyz,
    bitcast<u32>(parameters[parametersOffset]));
  if (score == NO_CONTACT_SCORE) { return UNRESOLVED_WITNESS_BIT | sceneRow; }
  return select(NO_CORRIDOR_WITNESS, sceneRow,
    bitcast<f32>(score) - 1.0 <= ${g});
}
`,ae=`
  let firstCandidate = index * CLEARANCE_LEVEL_COUNT;
  let radiusWord = candidates[candidatesOffset + firstCandidate * CANDIDATE_WORDS + CANDIDATE_RADIUS];
  var chosen = NO_CORRIDOR_WITNESS;
  var witness = NO_CORRIDOR_WITNESS;
  var code = ${B.unresolved}u;
  if (radiusWord != 0u) {
    code = ${B.clear}u;
    for (var level = 0u; level < CLEARANCE_LEVEL_COUNT; level++) {
      let candidateIndex = firstCandidate + level;
      let failure = readCorridorFailure(candidateIndex);
      if (failure != NO_CORRIDOR_WITNESS) {
        witness = failure & ~UNRESOLVED_WITNESS_BIT;
        let unresolved = (failure & UNRESOLVED_WITNESS_BIT) != 0u;
        if (level == 0u) {
          code = select(${B.blocked}u, ${B.unresolved}u, unresolved);
        } else {
          code = select(${B.clearLimitedByContact}u, ${B.clearLimitedByUnresolved}u, unresolved);
        }
        break;
      }
      chosen = candidateIndex;
    }
  }
  let choiceBase = choicesOffset + index * CORRIDOR_CHOICE_WORDS;
  choices[choiceBase] = chosen;
  choices[choiceBase + 1u] = witness;
  choices[choiceBase + 2u] = code;
  sectionStops[sectionStopsOffset + index] = select(NO_CORRIDOR_WITNESS, index, chosen == NO_CORRIDOR_WITNESS);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(code == ${B.unresolved}u);
`,Y=`GPUSplatClearanceCorridor`;function oe(e,t,r,i,a,o){let c=r.positions.length,l=i.length-1,u=l*5,{parameters:d,nodes:f}=s(e,`${t}-parameters`,o),p=n(e,`${t}-invalid-flags`,`uint32`,i.length+c),m=n(e,`${t}-candidates`,`uint32`,u*5),h={name:`path`,view:i,type:`u32`,access:`read`};f.push(E(e,{id:`${t}-validate-path`,operation:Y,invocationCount:i.length,bindings:[h,T(`invalidFlags`,p,`read_write`)],declarations:W,body:`
        let magnitudes = readCorridorWaypoint(index) & vec3u(0x7fffffffu);
        let limitWord = bitcast<u32>(MAXIMUM_LOCAL_DISTANCE);
        invalidFlags[invalidFlagsOffset + index] = u32(any(magnitudes > vec3u(limitWord)));
      `}),E(e,{id:`${t}-prepare-candidates`,operation:Y,invocationCount:u,bindings:[h,T(`parameters`,d),T(`invalidFlags`,p),T(`candidates`,m,`read_write`)],declarations:K,body:q}));let g=c>0?se(e,t,f,r,i.length,d,p,m):void 0,_=n(e,`${t}-choices`,`uint32`,l*3),v=n(e,`${t}-section-stops`,`uint32`,l),y=n(e,`${t}-unresolved-flags`,`uint32`,l),b=n(e,`${t}-first-stop`,`uint32`,1);f.push(E(e,{id:`${t}-classify-sections`,operation:Y,invocationCount:l,bindings:[T(`candidates`,m),...g?[T(`failures`,g)]:[],T(`choices`,_,`read_write`),T(`sectionStops`,v,`read_write`),T(`unresolvedFlags`,y,`read_write`)],declarations:H+U+`
        fn readCorridorFailure(candidateIndex: u32) -> u32 {
          return ${g?`failures[failuresOffset + candidateIndex]`:`NO_CORRIDOR_WITNESS`};
        }
      `,body:ae}));for(let[n,r,i,o]of[[`first-stop`,v,b,`min`],[`invalid-count`,p,a.status.invalidCount,`sum`],[`unresolved-count`,y,a.status.unresolvedCount,`sum`]])f.push(...new ee({id:`${t}-${n}-reduction`,input:r,output:i,operation:o}).getCommandNodes(e));return f.push(...le(e,t,m,_,b,a)),f}function se(e,t,r,i,a,o,s,c){let l=i.positions.length,u=c.length/5,d=n(e,`${t}-scene-shapes`,`uint32`,l*64/4),f=n(e,`${t}-pair-evidence`,`uint32`,l*u),p=n(e,`${t}-segments`,`uint32`,u+1),m=n(e,`${t}-candidate-failures`,`uint32`,u);return r.push(ce(e,t,i,a,d,s),E(e,{id:`${t}-write-segments`,operation:Y,invocationCount:u+1,bindings:[T(`segments`,p,`read_write`)],declarations:`override SCENE_COUNT: u32;`,constants:{SCENE_COUNT:l},body:`segments[segmentsOffset + index] = SCENE_COUNT * index;`}),E(e,{id:`${t}-test-pairs`,operation:Y,invocationCount:f.length,workgroupSize:64,bindings:[T(`candidates`,c),T(`preparedScene`,d),T(`parameters`,o),T(`pairEvidence`,f,`read_write`)],declarations:J,constants:{SCENE_COUNT:l},body:`
        let candidateBase = candidatesOffset + (index / SCENE_COUNT) * CANDIDATE_WORDS;
        pairEvidence[pairEvidenceOffset + index] = testCorridorContact(candidateBase, index % SCENE_COUNT);
      `}),...new te({id:`${t}-reduce-pair-evidence`,input:f,segmentOffsets:p,output:m,operation:`min`}).getCommandNodes(e)),m}function ce(e,t,{positions:n,scales:r,rotations:i,opacities:a,mask:o},s,c,l){return E(e,{id:`${t}-prepare-scene`,operation:Y,invocationCount:n.length,bindings:[{name:`scenePositions`,view:n,type:`u32`,access:`read`},{name:`sceneScales`,view:r,type:`u32`,access:`read`},T(`sceneRotations`,i),T(`sceneOpacities`,a),...o?[T(`sceneMask`,o)]:[],T(`preparedScene`,c,`read_write`),T(`invalidFlags`,l,`read_write`)],declarations:G+`override WAYPOINT_COUNT: u32;`,constants:{WAYPOINT_COUNT:s},body:`
      let base = preparedSceneOffset + index * COLLISION_SHAPE_WORD_COUNT;
      let flagIndex = invalidFlagsOffset + WAYPOINT_COUNT + index;
      ${o?`
        if (sceneMask[sceneMaskOffset + index] == 0u) {
          invalidFlags[flagIndex] = 0u;
          preparedScene[base + 3u] = SCENE_SKIPPED;
          return;
        }
      `:``}
      let positionBase = scenePositionsOffset + 3u * index;
      let scaleBase = sceneScalesOffset + 3u * index;
      let rotationBase = sceneRotationsOffset + 4u * index;
      let center = vec3u(scenePositions[positionBase], scenePositions[positionBase + 1u], scenePositions[positionBase + 2u]);
      let radiusWords = vec3u(sceneScales[scaleBase], sceneScales[scaleBase + 1u], sceneScales[scaleBase + 2u]);
      let rotation = vec4f(sceneRotations[rotationBase], sceneRotations[rotationBase + 1u],
        sceneRotations[rotationBase + 2u], sceneRotations[rotationBase + 3u]);
      // Apply the same raw centre/scale and shared quaternion/opacity checks as the collision query.
      let valid = all((center & vec3u(0x7fffffffu)) < vec3u(0x7f800000u)) &&
        all(radiusWords > vec3u(0u)) && all(radiusWords < vec3u(0x7f800000u)) &&
        isSplatRowValid(vec3f(0.0), vec3f(1.0), rotation, sceneOpacities[sceneOpacitiesOffset + index]);
      invalidFlags[flagIndex] = u32(!valid);
      preparedScene[base + 3u] = select(SCENE_INVALID, SCENE_READY, valid);
      if (!valid) { return; }
      let axes = getSplatRotationMatrix(rotation);
      preparedScene[base] = center.x;
      preparedScene[base + 1u] = center.y;
      preparedScene[base + 2u] = center.z;
      storeCorridorAxis(base + 4u, axes[0], radiusWords.x);
      storeCorridorAxis(base + 8u, axes[1], radiusWords.y);
      storeCorridorAxis(base + 12u, axes[2], radiusWords.z);
    `})}function le(e,t,n,r,i,a){let{positions:o,radii:s,clearance:c,validity:l,obstacleIds:u,rowStatus:d,status:f}=a,p=l.length,m=[E(e,{id:`${t}-publish-geometry`,operation:Y,invocationCount:p,bindings:[T(`candidates`,n),T(`choices`,r),T(`firstStop`,i),{name:`positions`,view:o,type:`u32`,access:`read_write`},{name:`radii`,view:s,type:`u32`,access:`read_write`},{name:`clearance`,view:c,type:`u32`,access:`read_write`},T(`validity`,l,`read_write`)],declarations:H+U,body:`
        let outputBase = positionsOffset + 3u * index;
        let live = index < firstStop[firstStopOffset];
        var center = vec3u(0x7fc00000u);
        var radiusWord = 0x7fc00000u;
        var clearanceWord = 0x7fc00000u;
        if (live) {
          let chosen = choices[choicesOffset + index * CORRIDOR_CHOICE_WORDS];
          let base = candidatesOffset + chosen * CANDIDATE_WORDS;
          center = vec3u(candidates[base], candidates[base + 1u], candidates[base + 2u]);
          radiusWord = candidates[base + CANDIDATE_RADIUS];
          clearanceWord = candidates[base + CANDIDATE_CLEARANCE];
        }
        positions[outputBase] = center.x;
        positions[outputBase + 1u] = center.y;
        positions[outputBase + 2u] = center.z;
        radii[radiiOffset + index] = radiusWord;
        clearance[clearanceOffset + index] = clearanceWord;
        validity[validityOffset + index] = u32(live);
      `}),E(e,{id:`${t}-publish-diagnostics`,operation:Y,invocationCount:p,bindings:[T(`choices`,r),T(`obstacleIds`,u,`read_write`),T(`rowStatus`,d,`read_write`)],declarations:U,body:`
        let base = choicesOffset + index * CORRIDOR_CHOICE_WORDS;
        obstacleIds[obstacleIdsOffset + index] = choices[base + 1u];
        rowStatus[rowStatusOffset + index] = choices[base + 2u];
      `})];for(let[n,r,o]of[[`first-blocked-or-unresolved-section`,a.firstBlockedOrUnresolvedSection,`stop`],[`count`,f.count,`min(stop, ${p}u)`],[`complete`,f.complete,`u32(stop == NO_CORRIDOR_WITNESS)`]])m.push(E(e,{id:`${t}-publish-${n}`,operation:Y,invocationCount:1,bindings:[T(`firstStop`,i),T(`destination`,r,`read_write`)],declarations:U,body:`let stop = firstStop[firstStopOffset]; destination[destinationOffset] = ${o};`}));return m}var ue=[`positions`,`radii`,`clearance`,`validity`,`obstacleIds`,`rowStatus`],X=[`count`,`complete`,`invalidCount`,`unresolvedCount`],de=25,fe=class{id;spatialContext;estimatedCommandNodeCount=de;scene;path;output;parameters;bindingViews;inactiveViews;constructor(n){let a=r(n,[`id`,`search`,`scene`,`path`,`spatialContext`,`parameters`,`output`,`sigmaLevel`,`minimumClearance`,`maximumClearance`]),s=a.id??`gpu-splat-clearance-corridor`;this.id=s,e(s,a.search===`exhaustive`,`search must be 'exhaustive'`),this.spatialContext=t(s,a.spatialContext??{coordinateSpace:`planar`,metric:`native`,units:`meters`},{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`],measure:`distance`}),e(s,this.spatialContext.units===`meters`,`spatialContext.units must be meters`),e(s,a.scene!=null&&typeof a.scene==`object`,`scene must be given as an object`);let c=C(a.scene),l=x(s,c),{path:h,parameters:g}=a;f(h,[`float32x3`],`${s} path`,s),d(s,`path.length`,h.length,2,I,`GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_WAYPOINTS`);let _=h.length-1;d(s,`(path.length - 1) * clearance level count * scene.positions.length`,_*5*l,0,L,`GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_COLLISION_PAIRS`);let v=R(a,s);g!==void 0&&(f(g,[`float32`],`${s} parameters`,s),u(s,`parameters`,g,3)),e(s,a.output!=null&&typeof a.output==`object`,`output must be given as an object`);let y=r(a.output,[...ue,`firstBlockedOrUnresolvedSection`,`status`]);S(s,y.status,X);let b=i(s,y.status,X),w={...y,status:b},T=[[`output.positions`,w.positions,`float32x3`,_],[`output.radii`,w.radii,`float32`,_],[`output.clearance`,w.clearance,`float32`,_],[`output.validity`,w.validity,`uint32`,_],[`output.obstacleIds`,w.obstacleIds,`uint32`,_],[`output.rowStatus`,w.rowStatus,`uint32`,_],[`output.firstBlockedOrUnresolvedSection`,w.firstBlockedOrUnresolvedSection,`uint32`,1],...X.map(e=>[`output.status.${e}`,b[e],`uint32`,1])];for(let[e,t,n,r]of T)f(t,[n],`${s} ${e}`,s),u(s,e,t,r);let E=Object.fromEntries(T.map(([e,t])=>[e,t])),D={"scene.positions":c.positions,"scene.scales":c.scales,"scene.rotations":c.rotations,"scene.opacities":c.opacities,"scene.mask":c.mask};m(s,E,{path:h,parameters:g,...D,"scene.colors":c.colors,"scene.semanticIds":c.semanticIds}),o(s,E,{separateDispatches:!0}),o(s,{"output.positions":w.positions,"output.radii":w.radii,"output.clearance":w.clearance,"output.validity":w.validity}),o(s,{"output.obstacleIds":w.obstacleIds,"output.rowStatus":w.rowStatus}),p(s,this.estimatedCommandNodeCount),this.bindingViews={path:h,parameters:g,...l>0?D:{},...E},this.inactiveViews=[c.colors,c.semanticIds,...l===0?Object.values(D):[]],this.path=h,this.scene=c,this.parameters=g??v,this.output=w}getCommandNodes(e){let{id:t,scene:n,path:r}=this;a(e,t,this.bindingViews),l(t,e,this.inactiveViews);let i=n.positions.length,o=(r.length-1)*5,s=[[`prepared scene`,i*64],[`pair evidence`,i*o*4],[`prepared candidates`,o*5*4],[`invalid input flags`,(i+r.length)*4]];for(let[n,r]of s)r>0&&c(e.device,t,n,r,`use a smaller batch`);return oe(e,t,n,r,this.output,this.parameters)}},Z=[[0,0],[1.55,0],[2.9,.75],[4.5,.75]],Q=[[.775,1.58,.18,.24],[2.225,-1.03,.18,.24],[3.7,2.4,.18,.24]],$=40,pe=.75,me=ne({parameters:P,caption:`Blue outlines show certified spheres around a synthetic path. Orange marks obstacle extents.`,createInputs({world:e}){let t=Math.min(e.width/7.4,e.height/5.3),n=e.width/2-2.25*t,r=e.height/2-.55*t,i=(e,i)=>[n+e*t,r+i*t];return{scale:t,offsetX:n,offsetY:r,project:i,pathSegments:Z.slice(1).flatMap(([e,t],n)=>{let[r,a]=Z[n];return[...i(r,a),...i(e,t)]})}},build(e,t){let n=Z.length-1,r=e.upload(`waypoints`,`float32x3`,Float32Array.from(Z.flatMap(([e,t])=>[e,t,0]))),i={positions:e.upload(`obstacle-positions`,`float32x3`,Float32Array.from(Q.flatMap(([e,t])=>[e,t,0]))).view,scales:e.upload(`obstacle-scales`,`float32x3`,Float32Array.from(Q.flatMap(([,,e,t])=>[e,t,e]))).view,rotations:e.upload(`obstacle-rotations`,`float32x4`,Float32Array.from(Q.flatMap(()=>[1,0,0,0]))).view,opacities:e.upload(`obstacle-opacities`,`float32`,new Float32Array(Q.length).fill(1)).view},a=e.allocate(`parameters`,`float32`,3),o=e.allocate(`sphere-centres`,`float32x3`,n),s=e.allocate(`sphere-radii`,`float32`,n),c=e.allocate(`clearance`,`float32`,n),l=e.allocate(`validity`,`uint32`,n),u=e.allocate(`row-status`,`uint32`,n),d=e.allocate(`first-stop`,`uint32`,1),f=N(e,`corridor`,[`count`,`complete`,`invalidCount`,`unresolvedCount`]);e.graph.add(new fe({search:`exhaustive`,scene:i,path:r.view,parameters:a.view,output:{positions:o.view,radii:s.view,clearance:c.view,validity:l.view,obstacleIds:e.allocate(`obstacle-ids`,`uint32`,n).view,rowStatus:u.view,firstBlockedOrUnresolvedSection:d.view,status:f.views}}));let p=e.upload(`path-lines`,`float32x4`,Float32Array.from(t.pathSegments)),m=e.allocate(`obstacle-lines`,`float32x4`,Q.length*$),h=e.allocate(`sphere-lines`,`float32x4`,n*$);return ie(e,{id:`display-corridor-spheres`,count:h.length,bindings:{positions:{buffer:o,type:`f32`,access:`read`},radii:{buffer:s,type:`f32`,access:`read`},validity:{buffer:l,type:`u32`,access:`read`},sphereLines:{buffer:h,type:`f32`,access:`read_write`}},declarations:`
fn sphereOutlinePoint(centre: vec2f, radius: f32, angle: f32) -> vec2f {
  let point = centre + radius * vec2f(cos(angle), sin(angle));
  return vec2f(${j(t.offsetX)}, ${j(t.offsetY)}) +
    point * ${j(t.scale)};
}`,body:`
let section = index / ${$}u;
let edge = index % ${$}u;
var endpoints = vec4f(${M});
if (validity[validityOffset + section] != 0u) {
  let centreBase = positionsOffset + section * 3u;
  let centre = vec2f(positions[centreBase], positions[centreBase + 1u]);
  let radius = radii[radiiOffset + section];
  let angleStep = 6.28318530718 / ${j($)};
  endpoints = vec4f(sphereOutlinePoint(centre, radius, f32(edge) * angleStep),
    sphereOutlinePoint(centre, radius, f32(edge + 1u) * angleStep));
}
let destination = sphereLinesOffset + index * 4u;
sphereLines[destination] = endpoints.x;
sphereLines[destination + 1u] = endpoints.y;
sphereLines[destination + 2u] = endpoints.z;
sphereLines[destination + 3u] = endpoints.w;`}),{outputs:{pathLines:p,obstacleLines:m,sphereLines:h,clearance:c,firstStop:d,rowStatus:u},update({sigmaLevel:e,minimumClearance:n}){a.write(R({sigmaLevel:e,minimumClearance:n,maximumClearance:pe}));let r=Q.flatMap(([n,r,i,a])=>{let o=o=>{let s=2*Math.PI/$*o;return t.project(n+e*i*Math.cos(s),r+e*a*Math.sin(s))};return Array.from({length:$},(e,t)=>[...o(t),...o(t+1)]).flat()});m.write(Float32Array.from(r))}}},interaction:re(P,{kind:`pad`,hint:`set sigma and clearance`,x:`sigmaLevel`,y:`minimumClearance`,decorate({sigmaLevel:e,minimumClearance:t},n,{outputs:r,peek:i}){let a=i(r.firstStop)?.[0],o=i(r.rowStatus),s=i(r.clearance),c=`σ ${e.toFixed(2)} · min ${t.toFixed(3)} m`;if(a===4294967295&&s)c=`Certified ≥ ${Math.min(...s).toFixed(3)} m`;else if(a!==void 0&&a!==4294967295&&o){let e=o[a]===z.blocked;c=`Section ${a+1} ${e?`blocked`:`unresolved`}`}return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:c}}}),draw:({outputs:e})=>[{layer:`lines`,segments:e.pathLines,context:!0,radius:1.4},{layer:`lines`,segments:e.obstacleLines,context:!0,color:[.94,.49,.19,.9]},{layer:`lines`,segments:e.sphereLines,color:[.17,.61,.86,.95],radius:1.6}]});export{me as default};