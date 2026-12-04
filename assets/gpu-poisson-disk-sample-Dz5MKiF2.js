import{b as e,s as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as a,D as o,N as s,_ as c,b as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./spatial-output-validation-j0DABPkV.js";import{t as h}from"./units-table-CAwk7KVH.js";import{t as g}from"./crs-identifier-Dtoa_xyB.js";import{t as _}from"./wkt-crs-BF9NujhX.js";import{a as v}from"./spatial-frame-DJCrTFVk.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{t as b}from"./gpu-scan-DYqXBYCv.js";import{r as x}from"./analysis-validation-error-CvcPbFHS.js";import{o as S,s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as w,t as T}from"./philox-random-CF1QEW4n.js";var E=2**20,D=1/512,O=4096,k=1/256,A=1/3,j=(1-1/64)/Math.SQRT2,M=2**-50,N=2**50;function ee(e){return c(`poisson-disk-sample`,`seed`,e,0,4294967295),Uint32Array.of(e)}function P(e,t,n,r,i,a,o){let s=o*O;p(e,t+` origin`,n,-s,s),p(e,t+` terminal`,r,-s,s);let l=Math.ceil(Math.abs(i)/(o*j)),u=a*l;return c(e,t+` sampling cells`,u,1,E),{origin:n,terminal:r,parentStep:i,subdivisions:l,cellCount:u}}function F(e,t,n,r,i){let a=r-n;return x(e,a>=i*k,`${t} extent must be at least radius / ${1/k}`),P(e,t,n,r,a,1,i)}function I(e,t,n,r,i,a){return x(e,Number.isFinite(r)&&Math.abs(r)>=a*.3333333333333333,`${t} absolute pixel size must be finite and at least radius / 3`),P(e,t,n,n+i*r,r,i,a)}function L(e){return typeof e==`number`&&Number.isFinite(e)&&e>0?e:void 0}function R(e){let t=e&&typeof e==`object`&&`unit`in e?e.unit:void 0;if(t&&typeof t==`object`&&`type`in t)return t.type===`AngularUnit`?`angular`:t.type===`LinearUnit`&&`conversion_factor`in t?L(t.conversion_factor):void 0;if(typeof t!=`string`)return;let n=t.toLowerCase();return[`metre`,`meter`].includes(n)?1:[`degree`,`radian`,`grad`].includes(n)?`angular`:n===`foot`?h.ft.metersPerUnit:Object.values(h).find(e=>e.name===n)?.metersPerUnit}function te(e){let t=e?.coordinate_system;if(!t||typeof t!=`object`||!(`axis`in t))return[];let n=Array.isArray(t.axis)?t.axis:[];return[R(n[0]),R(n[1])]}function ne(e){let t;try{({root:t}=_(e))}catch{return[void 0]}let n=t.values.filter(e=>e.type===`node`),r=e=>[`LENGTHUNIT`,`UNIT`,`ANGLEUNIT`].includes(e.keyword),i=n.find(r),a=n.filter(e=>e.keyword===`AXIS`);return a.length===0&&!i?[]:[a[0],a[1]].map(e=>{let t=e?.values.find(e=>e.type===`node`&&r(e))??i;if(t?.type!==`node`)return;if(t.keyword===`ANGLEUNIT`)return`angular`;let n=t.values[1];return n?.type===`number`?L(n.value):void 0})}function re(e){return JSON.stringify(e,(e,t)=>t&&typeof t==`object`&&!Array.isArray(t)?Object.fromEntries(Object.keys(t).sort().map(e=>[e,t[e]])):t)}function z(e,t,n){let i=`domain.grid.coordinateReferenceSystem`,a=n?.frame?.crs,o=a===void 0?void 0:g(a),s=n?.frame?.unit?.metersPerUnit??(o?v(o)?.metersPerUnit:void 0),c=n?.units===`meters`?1:void 0;if(!t){x(e,c===void 0||s===c,`${i} or spatialContext.frame must establish the raster's metre scale`);return}let{authority:l,wellKnownText:u,projectionJson:d}=r(t,[`authority`,`wellKnownText`,`projectionJson`]),f=d?.id,p=f&&typeof f==`object`&&`authority`in f&&typeof f.authority==`string`&&`code`in f&&(typeof f.code==`string`||typeof f.code==`number`)?g(`${f.authority}:${f.code}`):void 0,m=l===void 0?void 0:g(l);x(e,!m||!p||m===p,`${i} authority identifiers must agree`);let h=m??p,_=h&&v(h),y=d?.type,b=/^\s*(?:GEOGCS|GEOGCRS|GEODCRS|GEODETICCRS|GEOGRAPHICCRS)\s*[[(]/i,S=/^\s*(?:PROJCS|PROJCRS|PROJECTEDCRS|LOCAL_CS|ENGCRS|ENGINEERINGCRS)\s*[[(]/i,C=[...te(d),...u&&S.test(u)?ne(u):[]];x(e,!(_&&_.degreesPerUnit)&&!(u&&b.test(u))&&y!==`GeographicCRS`&&y!==`GeodeticCRS`&&!C.includes(`angular`),`${i} must use planar linear coordinates; project geographic rasters first`),x(e,!h||!n?.frame||n.frame.kind===`crs`,`${i}.authority must agree with the kind of spatialContext.frame`),x(e,!h||!o||h===o,`${i}.authority must match spatialContext.frame.crs`),x(e,!!(_||u&&S.test(u)||y===`ProjectedCRS`||y===`EngineeringCRS`),`${i} must identify a supported projected or engineering CRS`);let w=_?_.metersPerUnit:void 0,T=c??s??w;return T!==void 0&&(x(e,(w!==void 0||C.length>0)&&!C.includes(void 0),`${i} must establish a linear unit scale for both horizontal axes`),x(e,(w===void 0||w===T)&&(s===void 0||s===T)&&C.every(e=>e===T),`${i} linear units must match spatialContext units`)),re([h,u,d])}function ie(e,t,n,i){let a=r(t,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]),o=Array.isArray(a.affine)?[...a.affine]:[];x(e,o.length===6&&o.every(Number.isFinite)&&o[1]===0&&o[3]===0,`domain.grid.affine must be a finite, axis-aligned six-element transform`);let[s,,l,,u,d]=o;x(e,a.pixelInterpretation===`area`,`domain.grid.pixelInterpretation must be area`);let{width:f,height:p}=a;c(e,`domain.grid.width`,f,1,E),c(e,`domain.grid.height`,p,1,E);let m=z(e,a.coordinateReferenceSystem,i);return{column:I(e,`domain.grid.affine x`,l,s,f,n),row:I(e,`domain.grid.affine y`,d,u,p,n),width:f,height:p,crsKey:m}}function ae(e,t,n,i){p(e,`radius`,n,M,N);let a=Math.fround(n),o=t?.kind;x(e,o===`rectangle`||o===`raster`,`domain.kind must be rectangle or raster`);let d,f,m;if(o===`rectangle`){let n=r(t,[`bounds`]);x(e,Array.isArray(n.bounds),`domain.bounds must have four planar edges`);let i=n.bounds.map(e=>typeof e==`number`?Math.fround(e):NaN);l(e,i,`domain.bounds in float32`),d=F(e,`domain.bounds x`,i[0],i[2],a),f=F(e,`domain.bounds y`,i[1],i[3],a)}else{let n=r(t,[`grid`,`mask`]);x(e,n.grid&&typeof n.grid==`object`,`domain.grid must be raster metadata`),x(e,n.mask&&typeof n.mask==`object`,`domain.mask must be a uint32 buffer raster band`);let o=ie(e,n.grid,a,i);({column:d,row:f}=o);let{width:l,height:p}=o,h=r(n.mask,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),g=h.storage&&typeof h.storage==`object`?r(h.storage,[`kind`,`values`]):void 0;x(e,h.format===`uint32`&&g?.kind===`buffer`,`domain.mask must be a uint32 buffer raster band`),x(e,(h.scale??1)===1&&(h.offset??0)===0,`domain.mask calibration must have scale 1 and offset 0`),h.noDataValue!==void 0&&c(e,`domain.mask.noDataValue`,h.noDataValue,0,4294967295);let _={id:e,contributor:`GPUPoissonDiskSample`};u(g.values,[`uint32`],_,`domain.mask.storage.values`),s(e,`domain.mask.storage.values`,g.values,l*p),h.validity!==void 0&&(u(h.validity,[`uint32`],_,`domain.mask.validity`),s(e,`domain.mask.validity`,h.validity,l*p)),m=Object.freeze({...h,storage:g})}let h=d.cellCount*f.cellCount;return c(e,`domain sampling cells`,h,1,E),{column:d,row:f,cellCount:h,radius:a,mask:m}}var B=11,V=`
override COLUMN_COUNT: u32;
override ROW_COUNT: u32;
override COLUMN_SUBDIVISIONS: u32;
override ROW_SUBDIVISIONS: u32;
const SEED_WORD: u32 = 0u;
const ROUND_WORD: u32 = 1u;
const RADIUS_WORD: u32 = 3u;
const ORIGIN_WORD: u32 = 4u;
const PARENT_STEP_WORD: u32 = 6u;
const TERMINAL_WORD: u32 = 8u;

fn poissonCellId(cell: vec2<u32>) -> u32 {
  return cell.y * COLUMN_COUNT + cell.x;
}

fn poissonCell(index: u32) -> vec2<u32> {
  return vec2<u32>(index % COLUMN_COUNT, index / COLUMN_COUNT);
}
`,H=`
${V}
override RASTER_INSET: f32;
const PROBE_AXIS_COUNT: u32 = 8u;
const PROBE_COUNT: u32 = 64u;
const NEIGHBOUR_REACH: i32 = 4;
struct PoissonCellEdges {
  lower: vec2<f32>,
  upper: vec2<f32>,
}

fn poissonCoordinates(firstWord: u32) -> vec2<f32> {
  return vec2<f32>(
    bitcast<f32>(settings[settingsOffset + firstWord]),
    bitcast<f32>(settings[settingsOffset + firstWord + 1u])
  );
}

fn poissonGridEdge(cellEdge: vec2<u32>) -> vec2<f32> {
  let subdivisions = vec2<u32>(COLUMN_SUBDIVISIONS, ROW_SUBDIVISIONS);
  let parent = cellEdge / subdivisions;
  let parentCount = vec2<u32>(COLUMN_COUNT, ROW_COUNT) / subdivisions;
  let origin = poissonCoordinates(ORIGIN_WORD);
  let parentStep = poissonCoordinates(PARENT_STEP_WORD);
  let terminal = poissonCoordinates(TERMINAL_WORD);
  let first = select(fma(parentStep, vec2<f32>(parent), origin), terminal, parent == parentCount);
  let last = select(fma(parentStep, vec2<f32>(parent + vec2<u32>(1u)), origin),
    terminal, parent + vec2<u32>(1u) >= parentCount);
  let fraction = vec2<f32>(cellEdge % subdivisions) / vec2<f32>(subdivisions);
  return fma(last - first, fraction, first);
}

fn poissonCellEdges(cell: vec2<u32>) -> PoissonCellEdges {
  let first = poissonGridEdge(cell);
  let last = poissonGridEdge(cell + vec2<u32>(1u));
  // Inset each axis from the float32 edges to stay inside the original raster pixel.
  let radius = bitcast<f32>(settings[settingsOffset + RADIUS_WORD]);
  let inset = vec2<f32>(radius * RASTER_INSET);
  return PoissonCellEdges(min(first, last) + inset, max(first, last) - inset);
}

fn poissonInterpolate(edges: PoissonCellEdges, fraction: vec2<f32>) -> vec2<f32> {
  let span = edges.upper - edges.lower;
  let point = fma(span, fraction, edges.lower);
  // A dart that rounds to an edge uses the middle of that axis. Mask edges never leak points.
  let middle = fma(span, vec2<f32>(0.5), edges.lower);
  return select(select(point, middle, point <= edges.lower), middle, point >= edges.upper);
}

fn poissonProbe(edges: PoissonCellEdges, probe: u32) -> vec2<f32> {
  let tile = vec2<u32>(probe % PROBE_AXIS_COUNT, probe / PROBE_AXIS_COUNT);
  return poissonInterpolate(edges, (vec2<f32>(tile) + vec2<f32>(0.5)) / f32(PROBE_AXIS_COUNT));
}

fn poissonConflicts(cell: vec2<u32>, point: vec2<f32>) -> bool {
  let start = max(vec2<i32>(cell) - vec2<i32>(NEIGHBOUR_REACH), vec2<i32>(0));
  let end = min(vec2<i32>(cell) + vec2<i32>(NEIGHBOUR_REACH),
    vec2<i32>(i32(COLUMN_COUNT) - 1, i32(ROW_COUNT) - 1));
  let radius = bitcast<f32>(settings[settingsOffset + RADIUS_WORD]);
  for (var row = start.y; row <= end.y; row++) {
    for (var column = start.x; column <= end.x; column++) {
      let neighbour = poissonCellId(vec2<u32>(u32(column), u32(row)));
      if (occupied[occupiedOffset + neighbour] == 0u) { continue; }
      let stored = vec2<f32>(samples[samplesOffset + 2u * neighbour],
        samples[samplesOffset + 2u * neighbour + 1u]);
      let delta = (stored - point) / radius;
      // Slightly expand the squared threshold to preserve separation through float32 rounding.
      if (dot(delta, delta) <= 1.0000152587890625) { return true; }
    }
  }
  return false;
}
`,oe=B+25,se=`
override SEED: u32 = 0u;
override RADIUS: f32;
override ORIGIN_X: f32;
override ORIGIN_Y: f32;
override PARENT_STEP_X: f32;
override PARENT_STEP_Y: f32;
override TERMINAL_X: f32;
override TERMINAL_Y: f32;
`,U=`
override WIDTH: u32;
override HEIGHT: u32;
override COLUMN_PARTS: u32;
override ROW_PARTS: u32;
`;function W(e,t){let n=t?`
  let originWords = vec2<u32>(rasterWords[rasterWordsOffset], rasterWords[rasterWordsOffset + 1u]);
  let stepWords = vec2<u32>(rasterWords[rasterWordsOffset + 2u], rasterWords[rasterWordsOffset + 3u]);
  let terminalWords = vec2<u32>(rasterWords[rasterWordsOffset + 4u], rasterWords[rasterWordsOffset + 5u]);
  // Reject NaN and infinity before interpreting any packet word as a float.
  let exponentMask = vec2<u32>(0x7f800000u);
  if (any((originWords & exponentMask) == exponentMask) ||
      any((stepWords & exponentMask) == exponentMask) ||
      any((terminalWords & exponentMask) == exponentMask)) { return; }
  let origin = bitcast<vec2<f32>>(originWords);
  let step = bitcast<vec2<f32>>(stepWords);
  let terminal = bitcast<vec2<f32>>(terminalWords);
  let maximumCoordinate = RADIUS * ${O}.0;
  let subdivisions = vec2<f32>(f32(COLUMN_PARTS), f32(ROW_PARTS));
  let nominalSize = RADIUS * ${j};
  let minimumStep = max(vec2<f32>(RADIUS * ${A}),
    (subdivisions - vec2<f32>(1.0)) * nominalSize);
  // Bound the finite operands before reconstructing the terminal coordinate.
  if (any(abs(origin) > vec2<f32>(maximumCoordinate)) ||
      any(abs(terminal) > vec2<f32>(maximumCoordinate)) ||
      any(abs(step) < minimumStep * 0.999999) ||
      any(abs(step) > subdivisions * nominalSize * 1.000001)) { return; }
  let reconstructed = fma(step, vec2<f32>(f32(WIDTH), f32(HEIGHT)), origin);
  if (any(abs(reconstructed - terminal) > vec2<f32>(RADIUS * ${D}))) {
    return;
  }`:`
  let origin = vec2<f32>(ORIGIN_X, ORIGIN_Y);
  let step = vec2<f32>(PARENT_STEP_X, PARENT_STEP_Y);
  let terminal = vec2<f32>(TERMINAL_X, TERMINAL_Y);`;return`
  settings[settingsOffset] = ${e?`seedWords[seedWordsOffset]`:`SEED`};
  settings[settingsOffset + 1u] = 0u;
  settings[settingsOffset + 2u] = 0u;
  settings[settingsOffset + 3u] = bitcast<u32>(RADIUS);
  ${t?`settings[settingsOffset + 10u] = 0u;`:``}
  ${n}
  settings[settingsOffset + 4u] = bitcast<u32>(origin.x);
  settings[settingsOffset + 5u] = bitcast<u32>(origin.y);
  settings[settingsOffset + 6u] = bitcast<u32>(step.x);
  settings[settingsOffset + 7u] = bitcast<u32>(step.y);
  settings[settingsOffset + 8u] = bitcast<u32>(terminal.x);
  settings[settingsOffset + 9u] = bitcast<u32>(terminal.y);
  settings[settingsOffset + 10u] = 1u;`}var G=`
${w}
override PHASE_COUNT: u32;
fn poissonShufflePhases() {
  let seed = settings[settingsOffset];
  let round = settings[settingsOffset + 1u];
  for (var phase = 0u; phase < PHASE_COUNT; phase++) {
    settings[settingsOffset + ${B}u + phase] = phase;
  }
  let key = vec2<u32>(seed, ${T.poissonDiskSampling.id}u);
  for (var last = PHASE_COUNT - 1u; last > 0u; last--) {
    // Word 2 is reserved for phase order here, disjoint from the bounded dart attempts.
    let randomWord = philox4x32(vec4<u32>(last, round, 0x80000000u, 0u), key).x;
    let chosen = randomWord % (last + 1u);
    let lastSlot = settingsOffset + ${B}u + last;
    let chosenSlot = settingsOffset + ${B}u + chosen;
    let lastPhase = settings[lastSlot];
    settings[lastSlot] = settings[chosenSlot];
    settings[chosenSlot] = lastPhase;
  }
}
`;function ce(e,t){return{declarations:e?`${V}\noverride MASK_NODATA: u32;`:``,body:`
  occupied[occupiedOffset + index] = 0u;
  ${e?`
  let cell = poissonCell(index);
  let pixel = cell.x / COLUMN_SUBDIVISIONS + (COLUMN_COUNT / COLUMN_SUBDIVISIONS) *
    (cell.y / ROW_SUBDIVISIONS);
  let value = mask[maskOffset + pixel];
  let enabled = value != 0u && value != MASK_NODATA && settings[settingsOffset + 10u] != 0u${t?` && validity[validityOffset + pixel] != 0u`:``};
  unresolved[unresolvedOffset + index] = select(0u, 1u, enabled);`:`unresolved[unresolvedOffset + index] = 1u;`}`}}var le=`
${H}
${w}
override PHASE_SLOT: u32;
override PHASE_COLUMNS: u32;
override DISPATCH_COLUMNS: u32;
override ATTEMPTS_PER_ROUND: u32;
const PHASE_STRIDE: u32 = 5u;
const FALLBACK_PROBES: u32 = 4u;
const POISSON_RANDOM_NAMESPACE: u32 = ${T.poissonDiskSampling.id}u;

fn poissonAccept(cellIndex: u32, point: vec2<f32>) {
  samples[samplesOffset + 2u * cellIndex] = point.x;
  samples[samplesOffset + 2u * cellIndex + 1u] = point.y;
  occupied[occupiedOffset + cellIndex] = 1u;
}
`,ue=`
  let seed = settings[settingsOffset + SEED_WORD];
  let round = settings[settingsOffset + ROUND_WORD];
  let phase = settings[settingsOffset + ${B}u + PHASE_SLOT];
  let cell = vec2<u32>(index % DISPATCH_COLUMNS, index / DISPATCH_COLUMNS) * PHASE_STRIDE +
    vec2<u32>(phase % PHASE_COLUMNS, phase / PHASE_COLUMNS);
  if (cell.x >= COLUMN_COUNT || cell.y >= ROW_COUNT) { return; }
  let cellIndex = poissonCellId(cell);
  if (unresolved[unresolvedOffset + cellIndex] == 0u || occupied[occupiedOffset + cellIndex] != 0u) {
    return;
  }
  let edges = poissonCellEdges(cell);
  let key = vec2<u32>(seed, POISSON_RANDOM_NAMESPACE);
  for (var attempt = 0u; attempt < ATTEMPTS_PER_ROUND; attempt++) {
    let words = philox4x32(vec4<u32>(cellIndex, round, attempt + 1u, 0u), key);
    let point = poissonInterpolate(edges,
      vec2<f32>(philoxOpenUnitFloat(words.x), philoxOpenUnitFloat(words.y)));
    if (!poissonConflicts(cell, point)) {
      poissonAccept(cellIndex, point);
      return;
    }
  }
  let firstProbe = philox4x32(vec4<u32>(cellIndex, 0u, 0u, 0u), key).x;
  for (var probe = 0u; probe < FALLBACK_PROBES; probe++) {
    let point = poissonProbe(edges, (firstProbe + round * FALLBACK_PROBES + probe) % PROBE_COUNT);
    if (!poissonConflicts(cell, point)) {
      poissonAccept(cellIndex, point);
      return;
    }
  }`,de=H,fe=`
  if (unresolved[unresolvedOffset + index] == 0u) { return; }
  // Every point of an occupied cell is closer than the radius to its own sample.
  if (occupied[occupiedOffset + index] == 0u) {
    let cell = poissonCell(index);
    let edges = poissonCellEdges(cell);
    for (var probe = 0u; probe < PROBE_COUNT; probe++) {
      if (!poissonConflicts(cell, poissonProbe(edges, probe))) { return; }
    }
  }
  unresolved[unresolvedOffset + index] = 0u;`,pe=`
  if (occupied[occupiedOffset + index] == 0u) { return; }
  let slot = prefix[prefixOffset + index] - 1u;
  if (slot >= CAPACITY) { return; }
  ids[idsOffset + slot] = index;
  positions[positionsOffset + 2u * slot] = samples[samplesOffset + 2u * index];
  positions[positionsOffset + 2u * slot + 1u] = samples[samplesOffset + 2u * index + 1u];`,K=`GPUPoissonDiskSample`,q=256;function J(e){let t=[];do t.push([e,q]),e=Math.ceil(e/q);while(e>1);return t.push([1]),t}function Y(e,t,n,r=`u32`){return{name:e,view:t,access:n,type:r}}function me(e,t){let{id:r,layout:i,parameters:a,rasterParameters:o,maximumIterations:s,output:c}=t,{column:l,row:u,cellCount:d,mask:f}=i,p={COLUMN_COUNT:l.cellCount,ROW_COUNT:u.cellCount,COLUMN_SUBDIVISIONS:l.subdivisions,ROW_SUBDIVISIONS:u.subdivisions},m=Math.min(l.cellCount,5),h=m*Math.min(u.cellCount,5),g=Math.ceil(l.cellCount/5),_=g*Math.ceil(u.cellCount/5),v=n(e,`${r}-occupied`,`uint32`,d),w=n(e,`${r}-samples`,`float32x2`,d),T=n(e,`${r}-unresolved`,`uint32`,d),E=n(e,`${r}-remaining`,`uint32`,1),O=n(e,`${r}-settings`,`uint32`,oe),k=n(e,`${r}-prefix`,`uint32`,d),A=[],j=(t,n)=>{A.push(C(e,{id:`${r}-${t}`,operation:K,...n}))};j(`reset-settings`,{variant:`reset-settings`,invocationCount:1,bindings:[Y(`settings`,O,`read_write`),...a?[Y(`seedWords`,a,`read`)]:[],...o?[Y(`rasterWords`,o,`read`)]:[]],declarations:se+(o?U:``),constants:{...a?{}:{SEED:t.seed},RADIUS:i.radius,...o?{WIDTH:l.cellCount/l.subdivisions,HEIGHT:u.cellCount/u.subdivisions,COLUMN_PARTS:l.subdivisions,ROW_PARTS:u.subdivisions}:{ORIGIN_X:Math.fround(l.origin),ORIGIN_Y:Math.fround(u.origin),PARENT_STEP_X:Math.fround(l.parentStep),PARENT_STEP_Y:Math.fround(u.parentStep),TERMINAL_X:Math.fround(l.terminal),TERMINAL_Y:Math.fround(u.terminal)}},body:W(!!a,!!o)}),j(`initialize-grid`,{variant:`initialize-grid`,invocationCount:d,bindings:[Y(`occupied`,v,`read_write`),Y(`unresolved`,T,`read_write`),...f?[Y(`settings`,O,`read`),Y(`mask`,f.storage.values,`read`)]:[],...f?.validity?[Y(`validity`,f.validity,`read`)]:[]],constants:f?{COLUMN_COUNT:p.COLUMN_COUNT,COLUMN_SUBDIVISIONS:p.COLUMN_SUBDIVISIONS,ROW_SUBDIVISIONS:p.ROW_SUBDIVISIONS,MASK_NODATA:f.noDataValue??0}:void 0,...ce(!!f,!!f?.validity)});let M=t=>new y({id:`${r}-${t}`,input:T,output:E,operation:`sum`}).getCommandNodes(e);if(A.push(...M(`initial-remaining`)),s>0){let n=J(d),i=S(e,{id:`${r}-round-dispatch`,operation:K,shapes:[[_],[d],...n]});j(`open-rounds`,{variant:`open-rounds`,invocationCount:1,bindings:[Y(`remaining`,E,`read`),Y(`settings`,O,`read_write`),i.binding],declarations:G,constants:{PHASE_COUNT:h},body:`
  let needsRound = remaining[remainingOffset] != 0u;
  settings[settingsOffset + 2u] = select(0u, 1u, needsRound);
  if (needsRound) { poissonShufflePhases(); ${i.armWGSL} } else { ${i.disarmWGSL} }`});for(let e=0;e<s;e++){for(let n=0;n<h;n++)j(`round-${e}-phase-${n}`,{variant:`throw-darts`,invocationCount:_,bindings:[Y(`settings`,O,`read`),Y(`unresolved`,T,`read`),Y(`occupied`,v,`read_write`),Y(`samples`,w,`read_write`,`f32`)],declarations:le,constants:{...p,PHASE_SLOT:n,PHASE_COLUMNS:m,RASTER_INSET:f?D:0,DISPATCH_COLUMNS:g,ATTEMPTS_PER_ROUND:t.attemptsPerRound},body:ue,...i.getGate(0)});j(`round-${e}-coverage`,{variant:`check-coverage`,invocationCount:d,bindings:[Y(`settings`,O,`read`),Y(`unresolved`,T,`read_write`),Y(`occupied`,v,`read`),Y(`samples`,w,`read`,`f32`)],declarations:de,constants:{...p,RASTER_INSET:f?D:0},body:fe,...i.getGate(1)});let a=M(`round-${e}-remaining`);x(r,a.length===n.length,`GPUReduction round dispatch layout must match the documented 256-row hierarchy and finalizer`);for(let[e,t]of a.entries()){x(r,t.type===`compute`,`GPUReduction round nodes must be compute nodes`);let n=i.getGate(2+e);A.push({...t,condition:n.condition,resources:[...t.resources??[],...n.extraResources]})}j(`round-${e}-close`,{variant:`close-round`,invocationCount:1,bindings:[Y(`remaining`,E,`read`),Y(`settings`,O,`read_write`),i.binding],declarations:G,constants:{PHASE_COUNT:h},body:`
  if (settings[settingsOffset + 2u] == 0u) { return; }
  settings[settingsOffset + 1u] += 1u;
  if (remaining[remainingOffset] == 0u) {
    settings[settingsOffset + 2u] = 0u;
    ${i.disarmWGSL}
  } else { poissonShufflePhases(); }`})}}A.push(...new b({id:`${r}-prefix-scan`,input:v,output:k,mode:`inclusive`}).getCommandNodes(e)),c.ids.length>0&&j(`scatter`,{variant:`compact-points`,invocationCount:d,bindings:[Y(`occupied`,v,`read`),Y(`samples`,w,`read`,`f32`),Y(`prefix`,k,`read`),Y(`ids`,c.ids,`read_write`),Y(`positions`,c.positions,`read_write`,`f32`)],declarations:`override CAPACITY: u32;`,constants:{CAPACITY:c.ids.length},body:pe});let{status:N}=c;return j(`publish-cardinality`,{variant:`publish-cardinality`,invocationCount:1,bindings:[Y(`prefix`,k,`read`),Y(`remaining`,E,`read`),Y(`count`,N.count,`read_write`),Y(`requiredCount`,N.requiredCount,`read_write`),Y(`overflow`,N.overflow,`read_write`),Y(`complete`,N.complete,`read_write`),Y(`settings`,O,`read`)],declarations:`override CELL_COUNT: u32; override CAPACITY: u32;`,constants:{CELL_COUNT:d,CAPACITY:c.ids.length},body:`
  let total = prefix[prefixOffset + CELL_COUNT - 1u];
  count[countOffset] = min(CAPACITY, total);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
  complete[completeOffset] = select(0u, 1u, total <= CAPACITY && remaining[remainingOffset] == 0u && settings[settingsOffset + 10u] != 0u);`}),j(`publish-progress`,{variant:`publish-progress`,invocationCount:1,bindings:[Y(`remaining`,E,`read`),Y(`settings`,O,`read`),Y(`unresolvedCount`,N.unresolvedCount,`read_write`),Y(`iterationCount`,N.iterationCount,`read_write`),Y(`converged`,N.converged,`read_write`),Y(`iterationLimitReached`,N.iterationLimitReached,`read_write`),Y(`approximation`,N.approximation,`read_write`)],body:`
  let pending = remaining[remainingOffset];
  unresolvedCount[unresolvedCountOffset] = pending;
  iterationCount[iterationCountOffset] = settings[settingsOffset + 1u];
  converged[convergedOffset] = select(0u, 1u, pending == 0u && settings[settingsOffset + 10u] != 0u);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, pending != 0u);
  approximation[approximationOffset] = 1u;`}),A}var X=[`count`,`requiredCount`,`overflow`,`complete`],Z=[`unresolvedCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],Q=[...X,...Z];function $(e,t){for(let n=t;n&&n!==Object.prototype;n=Object.getPrototypeOf(n))for(let r of Reflect.ownKeys(n))(n===t||r!==`constructor`)&&x(e,Q.some(e=>e===r),`output.status.${String(r)} is unsupported; allowed fields are ${Q.join(`, `)}`)}var he=class{id;spatialContext;estimatedCommandNodeCount;gridSize;layout;seed;rasterParameters;parameters;attemptsPerRound;maximumIterations;output;constructor(n){let i=r(n,[`id`,`spatialContext`,`domain`,`radius`,`attemptsPerRound`,`maximumIterations`,`seed`,`parameters`,`rasterParameters`,`output`]),a=i.id??`poisson-disk-sample`;this.id=a,this.spatialContext=e(a,i.spatialContext,{...t,metricsByCoordinateSpace:{planar:[`native`]}}),this.layout=ae(a,i.domain,i.radius,this.spatialContext),this.gridSize=Object.freeze([this.layout.column.cellCount,this.layout.row.cellCount]),this.attemptsPerRound=i.attemptsPerRound??8,this.maximumIterations=i.maximumIterations??16,this.seed=i.seed??0,this.parameters=i.parameters,this.rasterParameters=i.rasterParameters,c(a,`attemptsPerRound`,this.attemptsPerRound,1,32),c(a,`maximumIterations`,this.maximumIterations,0,16),c(a,`seed`,this.seed,0,4294967295);let o={id:a,contributor:`GPUPoissonDiskSample`};this.parameters!==void 0&&(u(this.parameters,[`uint32`],o,`parameters`),s(a,`parameters`,this.parameters,1)),this.rasterParameters!==void 0&&(x(a,this.layout.mask!==void 0,`rasterParameters require a raster domain`),u(this.rasterParameters,[`float32`],o,`rasterParameters`),s(a,`rasterParameters`,this.rasterParameters,6)),x(a,i.output&&typeof i.output==`object`,`output must contain positions, ids and status`);let l=r(i.output,[`ids`,`positions`,`status`]);x(a,l.status&&typeof l.status==`object`,`output.status must contain the named uint32 scalars`),$(a,l.status);let p=r(l.status,Q);this.output=Object.freeze({...l,status:p}),u(l.ids,[`uint32`],o,`output.ids`),c(a,`output.ids capacity`,l.ids.length,0,E),u(l.positions,[`float32x2`],o,`output.positions`),s(a,`output.positions`,l.positions,l.ids.length,`output.ids capacity`);for(let e of Q)u(p[e],[`uint32`],o,`output.status.${e}`),s(a,`output.status.${e}`,p[e],1);let h=this.getOutputViews();f(a,h,this.getInputViews()),m(a,h,[[l.ids,l.positions],X.map(e=>p[e]),Z.map(e=>p[e])]);let g=this.gridSize.reduce((e,t)=>e*Math.min(t,5),1);c(a,`sampling phases`,g,1,25);let _=J(this.layout.cellCount).length;this.estimatedCommandNodeCount=18+_+this.maximumIterations*(g+2+_),d(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,layout:n}=this,r={...this.getInputViews(),...this.getOutputViews()};return o(t,e,Object.values(r)),i(e,t,r),a(e.device,t,`sampling grid positions`,n.cellCount*8,`increase radius or reduce domain extent`),me(e,{id:t,layout:n,seed:this.seed,parameters:this.parameters,rasterParameters:this.rasterParameters,attemptsPerRound:this.attemptsPerRound,maximumIterations:this.maximumIterations,output:this.output})}getInputViews(){return{parameters:this.parameters,rasterParameters:this.rasterParameters,"domain.mask.storage.values":this.layout.mask?.storage.values,"domain.mask.validity":this.layout.mask?.validity}}getOutputViews(){let{ids:e,positions:t,status:n}=this.output;return{"output.ids":e,"output.positions":t,...Object.fromEntries(Q.map(e=>[`output.status.${e}`,n[e]]))}}};export{ee as a,E as i,Q as n,$ as r,he as t};