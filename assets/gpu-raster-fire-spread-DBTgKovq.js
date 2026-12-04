import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-DyQ7IG51.js";import{i as n,n as r,t as i}from"./gpu-active-set-B6c8ALLx.js";import{r as a,u as o}from"./raster-grid-004g_EJ0.js";import{D as s,I as c,N as l,O as u,_ as d,j as f,v as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as h,n as g}from"./construction-snapshot-DoJVhTks.js";import{a as _,d as v,m as y,s as b,t as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as C,c as w,d as T,i as E,m as D,p as O}from"./raster-band-utils-CSuUYOxG.js";import{a as k,n as A}from"./raster-grid-metadata-DO6MhI3g.js";import{r as j}from"./raster-storage-preflight-7PdhsIKy.js";import{t as M}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as N}from"./raster-grid-utils-CJiC51Z9.js";import{c as P,i as F,l as I,r as L,s as R}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as z}from"./fire-spread-parameters-Bj9TTpxC.js";var B=64,V=20;function H(e,t){let{id:n,operation:r,cellCount:a,frontierCapacity:o,maximumIterations:s,first:c,physics:l,ignitionMask:u,status:d,settingsBinding:f,gridWGSL:p,stepDeclarations:m,relaxDeclarations:g,relaxLabel:y,seedTime:x}=t,S=h(e,`${n}-seed-flags`,`uint32`,a),C=h(e,`${n}-candidate-stamps`,`uint32`,a),w=h(e,`${n}-source-rows`,`uint32`,o),T=h(e,`${n}-source-count`,`uint32`,1),E=h(e,`${n}-candidate-rows`,`uint32`,o),D=h(e,`${n}-candidate-count`,`uint32`,1),O=h(e,`${n}-proposals`,`float32x3`,o),k=h(e,`${n}-frontier-overflow`,`uint32`,1),A=h(e,`${n}-frontier-control`,`uint32`,2),j=[b(e,{id:`${n}-seed`,operation:r,variant:`seed-frontier`,invocationCount:a,bindings:[f,v(`ignitionMask`,u),v(`physics`,l),v(`first`,c,`read_write`),v(`seedFlags`,S,`read_write`),v(`stamps`,C,`read_write`)],declarations:p,body:`
  ${x}
  seedFlags[seedFlagsOffset + index] = select(0u, 1u, burning);
  stamps[stampsOffset + index] = 0u;`}),...new i({id:`${n}-compact-seeds`,mask:S,output:{ids:w,status:{count:T,overflow:k}},workgroupSize:B}).getCommandNodes(e),b(e,{id:`${n}-reset-frontier-control`,operation:r,variant:`reset-frontier`,invocationCount:1,bindings:[v(`control`,A,`read_write`),v(`candidateCount`,D,`read_write`),v(`sourceCount`,T,`read_write`),v(`overflow`,k)],body:`
  control[controlOffset] = 0u;
  control[controlOffset + 1u] = 0u;
  candidateCount[candidateCountOffset] = 0u;
  if (overflow[overflowOffset] != 0u) { sourceCount[sourceCountOffset] = 0u; }`})];for(let t=0;t<s;t++){let i=`${n}-frontier-${t}`,a=_(e,{id:`${i}-dispatch-sources`,operation:r,count:T,maximumItemCount:o,workgroupSize:B}),s=_(e,{id:`${i}-dispatch-candidates`,operation:r,count:D,maximumItemCount:o,workgroupSize:B});j.push(a.updateNode,b(e,{id:`${i}-expand`,operation:r,variant:`expand-frontier`,invocationCount:o,workgroupSize:B,condition:a.condition,extraResources:[{buffer:a.condition.buffer,usage:`indirect`}],bindings:[f,v(`physics`,l),v(`sourceRows`,w),v(`sourceCount`,T),v(`candidateRows`,E,`read_write`),v(`candidateCount`,D,`atomic`),v(`stamps`,C,`atomic`),v(`control`,A)],declarations:`${m}\noverride FRONTIER_CAPACITY: u32;`,constants:{FRONTIER_CAPACITY:o},body:`
  if (index >= sourceCount[sourceCountOffset]) { return; }
  let source = sourceRows[sourceRowsOffset + index];
  let origin = vec2i(i32(source % GRID_WIDTH), i32(source / GRID_WIDTH));
  let stamp = control[controlOffset] + 1u;
  for (var direction = 0u; direction < STENCIL_SIZE; direction++) {
    let destination = origin + getStepOffset(direction);
    if (any(destination < vec2i(0)) || any(destination >= vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) { continue; }
    let cell = getCellIndex(destination);
    if (physics[physicsOffset + 4u * cell] <= 0.0) { continue; }
    if (atomicExchange(&stamps[stampsOffset + cell], stamp) == stamp) { continue; }
    let slot = atomicAdd(&candidateCount[candidateCountOffset], 1u);
    if (slot < FRONTIER_CAPACITY) { candidateRows[candidateRowsOffset + slot] = cell; }
  }`}),b(e,{id:`${i}-prepare-gather`,operation:r,variant:`prepare-frontier-gather`,invocationCount:1,bindings:[v(`sourceCount`,T,`read_write`),v(`candidateCount`,D,`read_write`),v(`overflow`,k,`read_write`),v(`control`,A,`read_write`)],declarations:`override FRONTIER_CAPACITY: u32;`,constants:{FRONTIER_CAPACITY:o},body:`
  sourceCount[sourceCountOffset] = 0u;
  if (candidateCount[candidateCountOffset] > FRONTIER_CAPACITY) {
    overflow[overflowOffset] = 1u;
  }
  if (overflow[overflowOffset] != 0u || control[controlOffset + 1u] != 0u) {
    candidateCount[candidateCountOffset] = 0u;
    return;
  }
  control[controlOffset] += 1u;`}),s.updateNode,b(e,{id:`${i}-gather`,operation:r,variant:`gather-frontier`,invocationCount:o,workgroupSize:B,condition:s.condition,extraResources:[{buffer:s.condition.buffer,usage:`indirect`}],bindings:[f,v(`physics`,l),v(`previous`,c),v(`candidateRows`,E),v(`candidateCount`,D),v(`proposals`,O,`read_write`)],declarations:g,body:`
  if (index >= candidateCount[candidateCountOffset]) { return; }
  let cell = candidateRows[candidateRowsOffset + index];
  ${y}
  let proposal = proposalsOffset + 3u * index;
  proposals[proposal] = bestTime.x;
  proposals[proposal + 1u] = bestTime.y;
  proposals[proposal + 2u] = select(0.0, bestMove, isEarlier(bestTime, previousTime));`}),b(e,{id:`${i}-commit`,operation:r,variant:`commit-frontier`,invocationCount:o,workgroupSize:B,condition:{...s.condition,id:`${i}-commit-dispatch`},extraResources:[{buffer:s.condition.buffer,usage:`indirect`}],bindings:[v(`candidateRows`,E),v(`candidateCount`,D),v(`proposals`,O),v(`first`,c,`read_write`),v(`sourceRows`,w,`read_write`),v(`sourceCount`,T,`atomic`)],body:`
  if (index >= candidateCount[candidateCountOffset]) { return; }
  let proposal = proposalsOffset + 3u * index;
  let incomingStep = proposals[proposal + 2u];
  if (incomingStep == 0.0) { return; }
  let cell = candidateRows[candidateRowsOffset + index];
  let labelWord = firstOffset + 3u * cell;
  first[labelWord] = proposals[proposal];
  first[labelWord + 1u] = proposals[proposal + 1u];
  first[labelWord + 2u] = incomingStep;
  // A candidate occurs once, so the new source count cannot exceed the admitted candidate count.
  let slot = atomicAdd(&sourceCount[sourceCountOffset], 1u);
  sourceRows[sourceRowsOffset + slot] = cell;`}),b(e,{id:`${i}-finish`,operation:r,variant:`finish-frontier-round`,invocationCount:1,bindings:[v(`candidateCount`,D,`read_write`),v(`sourceCount`,T),v(`overflow`,k),v(`control`,A,`read_write`)],body:`
  candidateCount[candidateCountOffset] = 0u;
  if (overflow[overflowOffset] == 0u && sourceCount[sourceCountOffset] == 0u) {
    control[controlOffset + 1u] = 1u;
  }`}))}return j.push(b(e,{id:`${n}-finalize`,operation:r,variant:`finalize-frontier`,invocationCount:1,bindings:[v(`control`,A),v(`overflow`,k),v(`iterationCount`,d.iterationCount,`read_write`),v(`converged`,d.converged,`read_write`),v(`iterationLimitReached`,d.iterationLimitReached,`read_write`),...d.candidateOverflow?[v(`candidateOverflow`,d.candidateOverflow,`read_write`)]:[]],body:`
  let finished = control[controlOffset + 1u] != 0u;
  let lost = overflow[overflowOffset];
  iterationCount[iterationCountOffset] = control[controlOffset];
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, !finished && lost == 0u);
  ${d.candidateOverflow?`candidateOverflow[candidateOverflowOffset] = lost;`:``}`})),j}var U=`
const KNIGHT_STEPS = array<vec2i, 8>(
  vec2i(2, 1), vec2i(1, 2), vec2i(-1, 2), vec2i(-2, 1),
  vec2i(-2, -1), vec2i(-1, -2), vec2i(1, -2), vec2i(2, -1)
);

fn getStepOffset(direction: u32) -> vec2i {
  if (direction < 8u) {
    return vec2i(getD8ColumnOffset(direction), getD8RowOffset(direction));
  }
  return KNIGHT_STEPS[direction - 8u];
}

fn getCellIndex(coordinate: vec2i) -> u32 {
  return u32(coordinate.y) * GRID_WIDTH + u32(coordinate.x);
}

// Unit direction, scaled length, then ground scale at the midpoint row.
fn getGroundStep(step: vec2i, row: i32) -> vec4f {
  let midpointRow = f32(row) + 0.5 - 0.5 * f32(step.y);
  let ground = getGroundCellSizeAtRowCoordinate(midpointRow);
  if (!isFiniteValue(ground.x) || !isFiniteValue(ground.y) || any(ground <= vec2f(0.0))) {
    return vec4f(0.0);
  }
  let scale = max(select(0.0, ground.x, step.x != 0), select(0.0, ground.y, step.y != 0));
  let scaleParts = frexp(scale);
  let groundParts = frexp(min(ground, vec2f(scale)));
  let scaledGround = ldexp(groundParts.fract / scaleParts.fract, groundParts.exp - vec2i(scaleParts.exp));
  let scaledDisplacement = vec2f(step) * scaledGround;
  let scaledLength = length(scaledDisplacement);
  return vec4f(scaledDisplacement / scaledLength, scaledLength, scale);
}
`,W=`
${M}

fn getFireTimeRoundingError(first: f32, second: f32, rounded: f32) -> f32 {
  let smallerMagnitude = min(abs(first), abs(second));
  if (smallerMagnitude >= 0x1p-103f || smallerMagnitude < 0x1p-126f) {
    return getAdditionRoundingError(first, second, rounded);
  }
  if (!isFiniteValue(rounded)) { return 0.0; }
  // If either operand survived unchanged, the whole other operand is the residual.
  let roundedBits = bitcast<u32>(rounded);
  if (roundedBits == bitcast<u32>(first)) { return second; }
  if (roundedBits == bitcast<u32>(second)) { return first; }
  // Both operands are small here: an operand of magnitude at least 1 would swallow the other.
  // Scale by 2^23 to bring the smaller normal operand into the shared helper's range.
  let correction = getAdditionRoundingError(first * 0x1p23f, second * 0x1p23f, rounded * 0x1p23f);
  return correction * 0x1p-23f;
}

fn addFireTravelTime(accumulator: vec2f, value: f32) -> vec2f {
  let rounded = accumulator.x + value;
  return vec2f(rounded, accumulator.y + getFireTimeRoundingError(accumulator.x, value, rounded));
}

fn isPassable(cell: u32) -> bool {
  return physics[physicsOffset + 4u * cell] > 0.0;
}

// Rear-focus ellipse: R(theta) = headRate * (1 - eccentricity) / (1 - eccentricity*cos(theta)).
// Use 1 + angularFactor * (1 - cos(theta)) for the reciprocal shape term, including at the head.
fn getTravelTime(cell: u32, groundStep: vec4f, fraction: f32) -> f32 {
  let word = physicsOffset + 4u * cell;
  let head = vec2f(physics[word + 2u], physics[word + 3u]);
  let alignment = clamp(dot(groundStep.xy, head), -1.0, 1.0);
  let shape = 1.0 + physics[word + 1u] * (1.0 - alignment);
  // Cancel the distance and rate exponents before reconstructing a time. Neither the full
  // distance nor its reciprocal needs to fit in f32, including on a large diagonal.
  let distanceScale = frexp(groundStep.w);
  let rate = frexp(physics[word]);
  let scaledTime = frexp((distanceScale.fract / rate.fract) * groundStep.z * fraction * shape);
  let exponent = distanceScale.exp - rate.exp + scaledTime.exp;
  // 128 is the largest f32 exponent in frexp form.
  if (exponent > 128) { return getInfinity(); }
  return ldexp(scaledTime.fract, exponent);
}

fn getEdgeTime(start: vec2i, end: vec2i, step: vec2i, groundStep: vec4f) -> vec2f {
  if (groundStep.w <= 0.0) { return vec2f(getInfinity(), 0.0); }
  let startCell = getCellIndex(start);
  let endCell = getCellIndex(end);
  if (step.x != 0 && step.y != 0) {
    // Diagonals touch two side cells at the corner. Knights cross two cells between endpoints.
    let unitStep = sign(step);
    let firstAxis = select(vec2i(0, unitStep.y), vec2i(unitStep.x, 0), abs(step.x) >= abs(step.y));
    let firstSide = getCellIndex(start + firstAxis);
    let secondSide = getCellIndex(end - firstAxis);
    if (!isPassable(firstSide) || !isPassable(secondSide)) { return vec2f(getInfinity(), 0.0); }
    if (abs(step.x) != abs(step.y)) {
      // The knight's segment spends a quarter of its length in each of four cells.
      var time = vec2f(getTravelTime(startCell, groundStep, 0.25), 0.0);
      time = addFireTravelTime(time, getTravelTime(firstSide, groundStep, 0.25));
      time = addFireTravelTime(time, getTravelTime(secondSide, groundStep, 0.25));
      return addFireTravelTime(time, getTravelTime(endCell, groundStep, 0.25));
    }
  }

  let first = vec2f(getTravelTime(startCell, groundStep, 0.5), 0.0);
  return addFireTravelTime(first, getTravelTime(endCell, groundStep, 0.5));
}

fn addEdgeTime(arrival: vec2f, edgeTime: vec2f) -> vec2f {
  let partial = addFireTravelTime(arrival, edgeTime.x);
  let remainder = partial.y + edgeTime.y;
  let rounded = partial.x + remainder;
  // Re-normalize the residual so comparisons can use the rounded word, then its remainder.
  return vec2f(rounded, getFireTimeRoundingError(partial.x, remainder, rounded));
}

fn isEarlier(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}
`,G=`
  let previousWord = previousOffset + 3u * cell;
  let previousTime = vec2f(previous[previousWord], previous[previousWord + 1u]);
  var bestTime = previousTime;
  var bestMove = previous[previousWord + 2u];
  if (isPassable(cell) && previousTime.x != 0.0) {
    let destination = vec2i(i32(cell % GRID_WIDTH), i32(cell / GRID_WIDTH));
    for (var direction = 0u; direction < STENCIL_SIZE; direction++) {
      let step = getStepOffset(direction);
      let origin = destination - step;
      if (any(origin < vec2i(0)) || any(origin >= vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) { continue; }
      let originWord = previousOffset + 3u * getCellIndex(origin);
      let originTime = vec2f(previous[originWord], previous[originWord + 1u]);
      if (!isFiniteValue(originTime.x) || !isEarlier(originTime, bestTime)) { continue; }
      let groundStep = getGroundStep(step, destination.y);
      let edgeTime = getEdgeTime(origin, destination, step, groundStep);
      if (!isFiniteValue(edgeTime.x) || edgeTime.x <= 0.0) { continue; }
      let candidate = addEdgeTime(originTime, edgeTime);
      if (isFiniteValue(candidate.x) && isEarlier(candidate, bestTime)) {
        bestTime = candidate;
        bestMove = f32(direction + 1u);
      }
    }
  }`;function K(e){let t=Math.fround(e.scale??1),n=Math.fround(e.offset??0);if(t===0)return`let headRate = ${S(n)};`;let r=e.format===`sint32`,i=r?-(2**31):0,a=Math.max(i,Math.min(r?2**31-1:2**32-1,Math.round(-n/t))),o=a-i,s=Math.trunc(a/65536)*65536,c=s*t+n+(a-s)*t;return Number.isFinite(Math.fround(c))?`
  // Bias signed samples into unsigned order so either magnitude of the difference fits in u32.
  let wordInOrder = bitcast<u32>(rawRate)${r?` ^ 0x80000000u`:``};
  let difference = wordInOrder - ${o}u;
  let signedDifference = select(-f32(0u - difference), f32(difference), wordInOrder >= ${o}u);
  let headRate = fma(signedDifference, ${S(t)}, ${S(c)});`:`let headRate = getInfinity();`}function q(e,t,n,r,i,a,o){let{grid:s,output:c}=r,{width:l,height:u}=s,d=l*u,f=N({width:l,height:u,cellSizeMode:r.cellSizeMode??`uniform`}),{band:p,nodes:m}=a?E(e,t,r.headRate,s,!0):{band:r.headRate,nodes:[]},g=h(e,`${t}-physics`,`float32x4`,d),_=h(e,`${t}-first-state`,`float32x3`,d),y=v(`settings`,r.parameters),C=[[`barrierMask`,r.barrierMask],[`lengthToBreadth`,r.lengthToBreadth],[`headDirectionRadians`,r.headDirectionRadians]],w=r.cellSizeMode??`uniform`,T=w===`uniform`?``:`&& isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])
         ${w===`geographic`?`&& abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0`:``}`,D=`
fn readHeadRate(index: u32) -> f32 {
  let rawRate = ${p.storage.kind===`buffer`?`rate[rateOffset + index]`:`textureLoad(rateTexture, vec2i(i32(index % GRID_WIDTH), i32(index / GRID_WIDTH)), 0)[${p.storage.channel??0}]`};
  ${p.format!==`float32`&&p.noDataValue!==void 0?`if (bitcast<u32>(rawRate) == ${p.noDataValue>>>0}u) { return 0.0; }`:``}
  ${p.format===`float32`?`let headRate = rawRate;`:K(p)}
  return headRate;
}
`;m.push(b(e,{id:`${t}-prepare-physics`,operation:n,variant:`prepare-physics`,invocationCount:d,bindings:[y,...p.storage.kind===`buffer`?[v(`rate`,p.storage.values)]:[],...p.validity?[v(`validity`,p.validity)]:[],...C.flatMap(([e,t])=>t?[v(e,t)]:[]),v(`physics`,g,`read_write`)],textures:p.storage.kind===`texture`?[{name:`rateTexture`,texture:p.storage.view,sampleType:p.format===`uint32`?`uint`:p.format===`sint32`?`sint`:`unfilterable-float`}]:void 0,declarations:`${f}\n${D}`,body:`
  let word = physicsOffset + 4u * index;
  let headRate = readHeadRate(index);
  let ratio = ${r.lengthToBreadth?`lengthToBreadth[lengthToBreadthOffset + index]`:`settings[settingsOffset + 4u]`};
  let angle = ${r.headDirectionRadians?`headDirectionRadians[headDirectionRadiansOffset + index]`:`settings[settingsOffset + 5u]`};
  let gridSize = vec2f(settings[settingsOffset], settings[settingsOffset + 1u]);
  let valid = isFiniteValue(headRate) && headRate > 0.0 &&
    isFiniteValue(ratio) && ratio >= 1.0 && ratio <= ${S(16)} &&
    isFiniteValue(angle) && abs(angle) <= ${S(z)} &&
    isFiniteValue(gridSize.x) && isFiniteValue(gridSize.y) && all(gridSize > vec2f(0.0))
    ${T}
    ${p.validity?`&& validity[validityOffset + index] != 0u`:``}
    ${r.barrierMask?`&& barrierMask[barrierMaskOffset + index] == 0u`:``};
  if (!valid) {
    physics[word] = 0.0;
    return;
  }
  let squaredRatio = ratio * ratio;
  let eccentricity = sqrt(1.0 - 1.0 / squaredRatio);
  physics[word] = headRate;
  physics[word + 1u] = eccentricity * (1.0 + eccentricity) * squaredRatio;
  physics[word + 2u] = cos(angle);
  physics[word + 3u] = sin(angle);`}));let O=`
${f}
${U}
${W}
const STENCIL_SIZE: u32 = ${r.stencil??16}u;`,k=`
  let burning = ignitionMask[ignitionMaskOffset + index] != 0u && physics[physicsOffset + 4u * index] > 0.0;
  let initialTime = select(getInfinity(), 0.0, burning);
  first[firstOffset + 3u * index] = initialTime;
  first[firstOffset + 3u * index + 1u] = 0.0;
  first[firstOffset + 3u * index + 2u] = 0.0;`,A=c.status.approximation;if(A&&m.push(x(e,{id:`${t}-approximation`,operation:n,view:A,type:`u32`,value:`1u`})),o!==void 0)return m.push(...H(e,{id:t,operation:n,cellCount:d,maximumIterations:i,frontierCapacity:o,first:_,physics:g,ignitionMask:r.ignitionMask,status:c.status,settingsBinding:y,gridWGSL:f,stepDeclarations:`${f}\n${U}\nconst STENCIL_SIZE: u32 = ${r.stencil??16}u;`,relaxDeclarations:O,relaxLabel:G,seedTime:k}),J(e,{id:t,operation:n,cellCount:d,settingsBinding:y,gridWGSL:f,output:c,labelBindings:[v(`first`,_)],readLabel:`
  let time = first[firstOffset + 3u * index];
  let incomingStep = first[firstOffset + 3u * index + 2u];`})),m;let j=h(e,`${t}-second-state`,`float32x3`,d),M=P(e,`${t}-iteration`,n,d);m.push(b(e,{id:`${t}-seed`,operation:n,variant:`seed`,invocationCount:d,bindings:[y,v(`ignitionMask`,r.ignitionMask),v(`physics`,g),v(`first`,_,`read_write`),v(`second`,j,`read_write`)],declarations:f,body:`
  ${k}
  second[secondOffset + 3u * index] = initialTime;
  second[secondOffset + 3u * index + 1u] = 0.0;
  second[secondOffset + 3u * index + 2u] = 0.0;`}),R(e,{id:`${t}-reset`,operation:n,state:M}));for(let r=0;r<i;r++){let[a,o]=r%2==0?[_,j]:[j,_],s=`${t}-relax-${r}`;m.push(b(e,{id:s,operation:n,variant:`relax`,invocationCount:d,workgroupSize:256,...I(M,s),bindings:[y,v(`physics`,g),v(`previous`,a),v(`next`,o,`read_write`),v(`status`,M.status,`atomic`)],declarations:O,body:`
  let cell = index;
  ${G}
  next[nextOffset + 3u * index] = bestTime.x;
  next[nextOffset + 3u * index + 1u] = bestTime.y;
  next[nextOffset + 3u * index + 2u] = bestMove;
  if (isEarlier(bestTime, previousTime)) { atomicOr(&status[statusOffset], 1u); }`}),F(e,{id:`${t}-gate-${r}`,operation:n,state:M,maximumIterations:i}))}return m.push(J(e,{id:t,operation:n,cellCount:d,settingsBinding:y,gridWGSL:f,output:c,labelBindings:[v(`first`,_),v(`second`,j),v(`status`,M.status)],readLabel:`
  let odd = (status[statusOffset + 2u] & 1u) != 0u;
  let time = select(first[firstOffset + 3u * index], second[secondOffset + 3u * index], odd);
  let incomingStep = select(first[firstOffset + 3u * index + 2u], second[secondOffset + 3u * index + 2u], odd);`}),L(e,{id:`${t}-finalize`,operation:n,state:M,...c.status})),c.status.candidateOverflow&&m.push(x(e,{id:`${t}-candidate-overflow`,operation:n,view:c.status.candidateOverflow,type:`u32`,value:`0u`})),m}function J(e,{id:t,operation:n,cellCount:r,settingsBinding:i,gridWGSL:a,output:o,labelBindings:s,readLabel:c}){return b(e,{id:`${t}-publish`,operation:n,variant:`publish`,invocationCount:r,bindings:[i,...s,v(`arrivalTime`,o.arrivalTime,`read_write`),v(`spreadDirection`,o.spreadDirection,`read_write`)],declarations:`${a}\n${U}`,body:`
  ${c}
  var direction = vec2f(0.0);
  if (incomingStep > 0.0) {
    direction = getGroundStep(getStepOffset(u32(incomingStep) - 1u), i32(index / GRID_WIDTH)).xy;
  }
  arrivalTime[arrivalTimeOffset + index] = time;
  spreadDirection[spreadDirectionOffset + 2u * index] = direction.x;
  spreadDirection[spreadDirectionOffset + 2u * index + 1u] = direction.y;`})}var Y=1024,ee=128,te=1073741824,ne=10,X=`GPURasterFireSpread`,re=8,Z=[`iterationCount`,`converged`,`iterationLimitReached`],Q=[...Z,`approximation`,`candidateOverflow`],ie=class{id;maximumIterations;estimatedCommandNodeCount;props;inputs;outputs;frontierCapacity;constructor(n){let r=g(n,[`id`,`grid`,`cellSizeMode`,`headRate`,`ignitionMask`,`barrierMask`,`lengthToBreadth`,`headDirectionRadians`,`parameters`,`stencil`,`maximumIterations`,`dispatchMode`,`frontierCapacity`,`output`]),i=r.id??`raster-fire-spread`;this.id=i;let a=A(r.grid),o=w(r.headRate),s=g(r.output,[`arrivalTime`,`spreadDirection`,`status`]),u=s.status;e(i,typeof u==`object`&&!!u,`output.status must provide the three iteration views`);for(let t=u;t&&t!==Object.prototype;t=Object.getPrototypeOf(t))for(let n of Reflect.ownKeys(t))(t===u||n!==`constructor`)&&e(i,Q.some(e=>e===n),`output.status.${String(n)} is not supported; allowed fields are ${Q.join(`, `)}`);let d=g(u,Q);this.props=Object.freeze({...r,grid:a,headRate:o,output:Object.freeze({...s,status:d})});let{cellCount:p,maximumIterations:h,frontierCapacity:_,estimatedCommandNodeCount:v}=$(i,this.props,d.candidateOverflow!==void 0);this.maximumIterations=h,this.frontierCapacity=_,this.estimatedCommandNodeCount=v,e(i,_===void 0||_===p||d.candidateOverflow!==void 0,`output.status.candidateOverflow must provide one uint32 row when frontierCapacity is smaller than grid cell count`),m(i,`headRate.scale`,o.scale??1),m(i,`headRate.offset`,o.offset??0),e(i,Number.isFinite(Math.fround(o.scale??1))&&Number.isFinite(Math.fround(o.offset??0)),`headRate.scale and headRate.offset must fit in finite float32 values`),o.storage.kind===`texture`?C(`${i} headRate`,o,a):new t({id:`${i} headRate`,metadata:a,bands:[o]}),this.inputs={"headRate.values":o.storage.kind===`buffer`?o.storage.values:void 0,"headRate.validity":o.validity,parameters:r.parameters,ignitionMask:r.ignitionMask,barrierMask:r.barrierMask,lengthToBreadth:r.lengthToBreadth,headDirectionRadians:r.headDirectionRadians},this.outputs={"output.arrivalTime":s.arrivalTime,"output.spreadDirection":s.spreadDirection,"output.status.iterationCount":d.iterationCount,"output.status.converged":d.converged,"output.status.iterationLimitReached":d.iterationLimitReached,"output.status.approximation":d.approximation,"output.status.candidateOverflow":d.candidateOverflow};for(let[t,n,a,o,c]of[[`parameters`,r.parameters,`float32`,6,!1],[`ignitionMask`,r.ignitionMask,`uint32`,p,!1],[`barrierMask`,r.barrierMask,`uint32`,p,!0],[`lengthToBreadth`,r.lengthToBreadth,`float32`,p,!0],[`headDirectionRadians`,r.headDirectionRadians,`float32`,p,!0],[`output.arrivalTime`,s.arrivalTime,`float32`,p,!1],[`output.spreadDirection`,s.spreadDirection,`float32x2`,p,!1],...Z.map(e=>[`output.status.${e}`,d[e],`uint32`,1,!1]),[`output.status.approximation`,d.approximation,`uint32`,1,!0],[`output.status.candidateOverflow`,d.candidateOverflow,`uint32`,1,!0]])c&&n===void 0||(e(i,n!==void 0,`${t} must be a packed ${a} view with ${o} rows`),l(i,t,n,o),f(n,[a],`${i} ${t}`));let y=new Map(Object.entries(this.inputs).flatMap(([e,t])=>t?[[c(t),e]]:[]));for(let[t,n]of Object.entries(this.outputs)){if(!n)continue;let r=c(n),a=y.get(r);e(i,a===void 0,`${t} must use a buffer distinct from ${a}`),y.set(r,t)}}getCommandNodes(e){let{id:t,props:n,maximumIterations:i}=this,{width:a,height:o}=n.grid,c=a*o,l=this.frontierCapacity,{headRate:d}=n,f=(d.format===`float32`||(d.offset??0)===0)&&(d.storage.kind!==`buffer`||d.format!==`float32`||!d.validity||d.scale!==void 0||d.offset!==void 0||d.noDataValue!==void 0);T(t,e,n.headRate,[]);let p=[...Object.values(this.inputs),...Object.values(this.outputs)];s(t,e,p),j(e,t,p,{"canonical head-rate band values or validity":f?c*4:0,"fire physics":c*16,"one fire relaxation state":c*12,"fire frontier stamps or seed flags":l===void 0?0:c*4,"fire frontier proposals":(l??0)*12});let{limits:m}=e.device;if(l!==void 0&&r(e.device,t,`frontierCapacity`,l,B),d.storage.kind===`texture`&&!f&&u(t,`sampled textures per fire kernel`,1,m.maxSampledTexturesPerShaderStage),f){let e=re;u(t,`headRate conversion horizontal workgroups`,Math.ceil(a/e),m.maxComputeWorkgroupsPerDimension),u(t,`headRate conversion vertical workgroups`,Math.ceil(o/e),m.maxComputeWorkgroupsPerDimension),u(t,`headRate conversion workgroup size Y`,e,m.maxComputeWorkgroupSizeY),d.storage.kind===`buffer`&&u(t,`headRate conversion workgroup storage bytes`,512,m.maxComputeWorkgroupStorageSize)}return u(t,`storage bindings per fire kernel`,Math.max(l===void 0?6:8,4+Number(!!n.barrierMask)+Number(!!n.lengthToBreadth)+Number(!!n.headDirectionRadians)),m.maxStorageBuffersPerShaderStage),y(e,{id:t,operation:X,bindings:[],invocationCount:c,workgroupSize:256}),q(e,t,X,n,i,f,l)}};function $(t,{grid:r,cellSizeMode:i,stencil:s,maximumIterations:c=ee,dispatchMode:l=`whole-grid`,frontierCapacity:f},m){let h=k(t,r);if(u(t,`grid cell count`,h,te),o(t,i),O(t,r,i),D(t,r),i===`geographic`){let{northEdge:n,southEdge:i}=a(r);e(t,Math.abs(n)<=90&&Math.abs(i)<=90,`grid.affine geographic row edges must lie in [-90, 90] degrees`)}d(t,`maximumIterations`,c,0,Y),e(t,s===void 0||s===8||s===16,`stencil must be 8 or 16`),e(t,l===`whole-grid`||l===`active-set`,`dispatchMode must be whole-grid or active-set`),l===`active-set`?(u(t,`active-set grid cell count`,h,n),f===void 0&&(f=h),d(t,`frontierCapacity`,f,1,h)):e(t,f===void 0,`frontierCapacity requires dispatchMode active-set`);let g=l===`active-set`?V+7*c:ne+Number(m)+2*c;return p(t,g),{cellCount:h,maximumIterations:c,frontierCapacity:f,estimatedCommandNodeCount:g}}export{$ as n,ie as t};