import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{D as i,N as a,O as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as f}from"./raster-storage-preflight-7PdhsIKy.js";import{t as p}from"./raster-view-validation-CV1Y_wvR.js";import{n as m,r as h,t as g}from"./gpu-scalar-field-persistence-CU0rA0uE.js";import{d as _,o as v,s as y,t as b,u as x}from"./wgsl-kernel-nodes-fscJqtt3.js";var S=`const MISSING: u32 = 0xffffffffu;`;function C(e,t){return`
${S}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const PADDED_WIDTH: u32 = WIDTH + 2u;
const FOUR_OFFSETS = array<vec2<i32>, 4>(
  vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
);
const EIGHT_OFFSETS = array<vec2<i32>, 8>(
  vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
  vec2<i32>(-1, -1), vec2<i32>(-1, 1), vec2<i32>(1, -1), vec2<i32>(1, 1)
);

fn toPaddedCell(cell: u32) -> u32 {
  return (cell / WIDTH + 1u) * PADDED_WIDTH + cell % WIDTH + 1u;
}

fn getNeighbor(cell: u32, delta: vec2<i32>) -> u32 {
  let position = vec2<i32>(i32(cell % WIDTH), i32(cell / WIDTH)) + delta;
  if (any(position < vec2<i32>(0)) || any(position >= vec2<i32>(i32(WIDTH), i32(HEIGHT)))) {
    return MISSING;
  }
  return u32(position.y) * WIDTH + u32(position.x);
}`}function w(e){return`
fn isForbidden(firstClass: u32, secondClass: u32) -> bool {
  let lowerClass = min(firstClass, secondClass);
  let upperClass = max(firstClass, secondClass);
  return ${e.map(({firstClass:e,secondClass:t})=>`(lowerClass == ${Math.min(e,t)}u && upperClass == ${Math.max(e,t)}u)`).join(` || `)||`false`};
}`}function T(e){let t=t=>e.map((e,n)=>`select(0u, 0x${(2**n).toString(16)}u, classValue == ${e[t]}u)`).join(` | `)||`0u`;return`
fn getFirstClassRules(classValue: u32) -> u32 { return ${t(`firstClass`)}; }
fn getSecondClassRules(classValue: u32) -> u32 { return ${t(`secondClass`)}; }`}var E=`
  let column = index % PADDED_WIDTH;
  let row = index / PADDED_WIDTH;
  var value = -1.0;
  var isValid = parameterValidity[parameterValidityOffset];
  var isBackground = isValid;
  if (column > 0u && column <= WIDTH && row > 0u && row <= HEIGHT) {
    let cell = (row - 1u) * WIDTH + (column - 1u);
    value = probabilities[probabilitiesOffset + cell];
    isValid = observations[observationsOffset + cell];
    isBackground = isValid * u32(survivorInstances[survivorInstancesOffset + cell] == 0u);
    let cut = settings[settingsOffset];
    if (isBackground != 0u && value >= cut) {
      // Place demoted foreground immediately below the cut in the supported float32 domain.
      let cutBits = bitcast<u32>(cut);
      if (cut == 0.0) {
        value = -1.1754943508222875e-38;
      } else if (cutBits == 0x00800000u) {
        value = 0.0;
      } else {
        value = bitcast<f32>(cutBits - 1u);
      }
    }
  }
  paddedValues[paddedValuesOffset + index] = value;
  paddedValidity[paddedValidityOffset + index] = isValid;
  background[backgroundOffset + index] = isBackground;`,D=`
  if (index >= count[countOffset]) { return; }
  // A retained birth may lie outside the probability cut.
  let birth = births[birthsOffset + index];
  let root = roots[rootsOffset + birth];
  if (root != MISSING) {
    atomicStore(&retained[retainedOffset + root], 1u);
  }`,O=`
  var owner = MISSING;
  if (foreground[foregroundOffset + index] != 0u) {
    let root = roots[rootsOffset + index];
    if (foregroundComplete[foregroundCompleteOffset] == 0u ||
        foregroundConverged[foregroundConvergedOffset] == 0u ||
        (root != MISSING && retained[retainedOffset + root] != 0u)) {
      owner = index;
    }
  }
  owners[ownersOffset + index] = owner;`,k=`
  let owner = owners[ownersOffset + index];
  var classValue = 0u;
  var instance = MISSING;
  if (owner != MISSING) {
    classValue = proposedClasses[proposedClassesOffset + owner];
    instance = proposedInstances[proposedInstancesOffset + owner];
    let probability = probabilities[probabilitiesOffset + index];
    for (var direction = 0u; direction < 4u; direction++) {
      let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
      if (neighbor == MISSING) { continue; }
      let otherOwner = owners[ownersOffset + neighbor];
      if (otherOwner == MISSING) { continue; }
      let otherClass = proposedClasses[proposedClassesOffset + otherOwner];
      let otherProbability = probabilities[probabilitiesOffset + neighbor];
      let loses = probability < otherProbability || (probability == otherProbability && index > neighbor);
      if (loses && isForbidden(classValue, otherClass)) {
        classValue = 0u;
        instance = MISSING;
        break;
      }
    }
  }
  candidateClasses[candidateClassesOffset + index] = classValue;
  candidateInstances[candidateInstancesOffset + index] = instance;`,ee=`
  var classValue = MISSING;
  var instance = MISSING;
  if (observations[observationsOffset + index] != 0u) {
    classValue = 0u;
    instance = 0u;
    let candidate = candidateInstances[candidateInstancesOffset + index];
    if (candidate != MISSING) {
      let root = instanceRoots[instanceRootsOffset + index];
      if (instanceConverged[instanceConvergedOffset] == 0u ||
          root == winningRoots[winningRootsOffset + candidate - 1u]) {
        classValue = candidateClasses[candidateClassesOffset + index];
        instance = candidate;
      }
    }
  }
  classes[classesOffset + index] = classValue;
  instances[instancesOffset + index] = instance;`,A=`
  let root = backgroundRoots[backgroundRootsOffset + toPaddedCell(index)];
  if (root == MISSING) { return; }
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getNeighbor(index, EIGHT_OFFSETS[direction]);
    if (neighbor != MISSING && observations[observationsOffset + neighbor] == 0u) {
      atomicStore(&backgroundKeep[backgroundKeepOffset + root], 1u);
      break;
    }
  }`,te=`
  let root = repairRoots[repairRootsOffset + index];
  if (root == MISSING || repairConverged[repairConvergedOffset] == 0u) { return; }
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
    if (neighbor == MISSING) { continue; }
    let classValue = survivorClasses[survivorClassesOffset + neighbor];
    if (classValue == 0u || classValue == MISSING) { continue; }
    atomicOr(&firstContacts[firstContactsOffset + root], getFirstClassRules(classValue));
    atomicOr(&secondContacts[secondContactsOffset + root], getSecondClassRules(classValue));
  }`,ne=`
  let root = repairRoots[repairRootsOffset + index];
  if (root == MISSING || repairConverged[repairConvergedOffset] == 0u) { return; }
  let first = firstContacts[firstContactsOffset + root];
  let second = secondContacts[secondContactsOffset + root];
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = getNeighbor(index, FOUR_OFFSETS[direction]);
    if (neighbor == MISSING) { continue; }
    let classValue = survivorClasses[survivorClassesOffset + neighbor];
    if (classValue == 0u || classValue == MISSING) { continue; }
    let conflicts = (first & getSecondClassRules(classValue)) | (second & getFirstClassRules(classValue));
    if (conflicts == 0u) {
      atomicMin(&holeOwners[holeOwnersOffset + root], neighbor);
    }
  }`,re=`
  var donor = MISSING;
  if (repairConverged[repairConvergedOffset] != 0u && eligibleHoles[eligibleHolesOffset + index] != 0u) {
    let root = repairRoots[repairRootsOffset + index];
    if (root != MISSING) { donor = holeOwners[holeOwnersOffset + root]; }
    if (donor == MISSING) { atomicStore(&repairComplete[repairCompleteOffset], 0u); }
  }
  donors[donorsOffset + index] = donor;`,ie=`
  let donor = donors[donorsOffset + index];
  let sourceCell = select(index, donor, donor != MISSING);
  classes[classesOffset + index] = survivorClasses[survivorClassesOffset + sourceCell];
  instances[instancesOffset + index] = survivorInstances[survivorInstancesOffset + sourceCell];`,j=`GPUSegmentationTopologyCleanup`;function M(e){return 1+4*e}function N(e,n,r){let{id:i,width:a,height:o,connectivity:s,categories:c,enabled:l,maximumIterations:u}=r,d=a*o,f=(n,r=1)=>t(e,`${i}-${n}`,`uint32`,r),p=f(`roots`,d),m=f(`proposals`,d),h=f(`changed`),g=f(`converged`),b=f(`iteration-count`),x=v(e,{id:`${i}-dispatch`,operation:j,shapes:[[d]]}),w=_,T=(e,t)=>w(e,t,`read_write`),E=(t,r,a,o,s=``,c=!1)=>{n.push(y(e,{id:`${i}-${t}`,operation:j,invocationCount:o,declarations:s,bindings:r,body:a,...c?x.getGate(0):{}}))};E(`initialize`,[w(`categories`,c),w(`enabled`,l),T(`roots`,p),T(`converged`,g),T(`iterationCount`,b),x.binding],`
  let run = enabled[enabledOffset] != 0u;
  let category = categories[categoriesOffset + index];
  roots[rootsOffset + index] = select(MISSING, index, run && category != 0u && category != MISSING);
  if (index == 0u) {
    iterationCount[iterationCountOffset] = 0u;
    converged[convergedOffset] = u32(!run);
    if (run) { ${x.armWGSL} } else { ${x.disarmWGSL} }
  }`,d,S);let D=s,O=s===4?`FOUR_OFFSETS`:`EIGHT_OFFSETS`,k=C(a,o);for(let e=0;e<u;e++)E(`round-${e}-snapshot`,[w(`roots`,p),T(`proposals`,m),T(`changed`,h)],`
  proposals[proposalsOffset + index] = roots[rootsOffset + index];
  if (index == 0u) { changed[changedOffset] = 0u; }`,d,``,!0),E(`round-${e}-propose`,[w(`roots`,p),w(`categories`,c),w(`proposals`,m,`atomic`)],`
  let parent = roots[rootsOffset + index];
  if (parent == MISSING) { return; }
  let category = categories[categoriesOffset + index];
  for (var direction = 0u; direction < ${D}u; direction++) {
    let neighbor = getNeighbor(index, ${O}[direction]);
    if (neighbor == MISSING || neighbor <= index) { continue; }
    let otherParent = roots[rootsOffset + neighbor];
    if (otherParent == MISSING || otherParent == parent || categories[categoriesOffset + neighbor] != category) {
      continue;
    }
    atomicMin(&proposals[proposalsOffset + max(parent, otherParent)], min(parent, otherParent));
  }`,d,k,!0),E(`round-${e}-apply`,[w(`proposals`,m),T(`roots`,p),w(`changed`,h,`atomic`)],`
  let parent = proposals[proposalsOffset + index];
  if (parent == MISSING) { return; }
  let nextParent = proposals[proposalsOffset + parent];
  if (nextParent != roots[rootsOffset + index]) {
    roots[rootsOffset + index] = nextParent;
    atomicStore(&changed[changedOffset], 1u);
  }`,d,S,!0),E(`round-${e}-advance`,[w(`changed`,h),T(`converged`,g),T(`iterationCount`,b),x.binding],`
  if (dispatch[dispatchOffset] == 0u) { return; }
  iterationCount[iterationCountOffset] += 1u;
  if (changed[changedOffset] == 0u) {
    converged[convergedOffset] = 1u;
    ${x.disarmWGSL}
  }`,1);return{roots:p,converged:g,iterationCount:b}}var P=`segmentation-topology-cleanup`,F=2**-126,I=4294967294;function L(t=.5,n=0){let r=P;d(r,`probabilityThreshold`,t,0,1),d(r,`persistenceThreshold`,n,0,1);for(let[i,a]of[[`probabilityThreshold`,t],[`persistenceThreshold`,n]]){let t=Math.fround(a);e(r,t===0||t>=F,`${i} must pack to zero or a normal float32 in [0, 1]`)}return new Float32Array([t,n])}function R(t,r=[]){e(t,Array.isArray(r),`forbiddenAdjacencies must be an array`);let i=r.length;s(t,`forbiddenAdjacencies.length`,i,0,32);let a=new Set,o=new Set;return Array.from({length:i},(i,c)=>{let l=r[c],u=`forbiddenAdjacencies[${c}]`;e(t,typeof l==`object`&&!!l,`${u} must be a named class pair`);let d=n(l,[`name`,`firstClass`,`secondClass`]),{name:f,firstClass:p,secondClass:m}=d;e(t,typeof f==`string`&&f.trim().length>0&&!a.has(f),`${u}.name must be a nonempty unique name`),s(t,`${u}.firstClass`,p,1,I),s(t,`${u}.secondClass`,m,1,I);let h=`${Math.min(p,m)}:${Math.max(p,m)}`;return e(t,!o.has(h),`${u} must name a unique unordered class pair`),a.add(f),o.add(h),d})}var z=`
fn isProbability(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Reject subnormals before float comparisons. Either signed zero is valid.
  return (bits & 0x7fffffffu) == 0u || (bits >= 0x00800000u && bits <= 0x3f800000u);
}

fn hasValidParameters() -> bool {
  return isProbability(settings[settingsOffset]) && isProbability(settings[settingsOffset + 1u]);
}`,B=`GPUSegmentationTopologyCleanup`;function V(e,n,r){let{id:i,grid:a,probability:o,instanceCount:s,maximumIterations:c,parameters:l,output:u}=n,d=a.width*a.height,f=r.width*r.height,p=[],m=C(a.width,a.height),h=(n,r=1)=>t(e,`${i}-${n}`,`uint32`,r),g=_,v=(e,t)=>g(e,t,`read_write`),D=(e,t)=>g(e,t,`atomic`),j=(t,n,r,a,o=``)=>{p.push(y(e,{id:`${i}-${t}`,operation:B,invocationCount:n,bindings:r,declarations:o,body:a}))},M=(t,n,r=`0u`)=>{p.push(b(e,{id:`${i}-${t}`,operation:B,view:n,type:`u32`,value:r}))},P=h(`parameter-validity`),F=t(e,`${i}-persistence-settings`,`float32`,1);j(`settings`,1,[g(`settings`,l),v(`parameterValidity`,P),v(`persistenceSettings`,F)],`
  let usable = hasValidParameters();
  parameterValidity[parameterValidityOffset] = u32(usable);
  persistenceSettings[persistenceSettingsOffset] = select(-1.0, settings[settingsOffset + 1u], usable);`,z);let I=o.storage.values,L=h(`observations`,d),R=h(`foreground-cut`,d),V=Math.fround(o.noDataValue??NaN),oe=V===0||V>=2**-126&&V<=1?` && value != ${x(V)}`:``;j(`foreground-cut`,d,[g(`probabilities`,I),g(`settings`,l),g(`parameterValidity`,P),g(`proposedClasses`,n.classes),g(`proposedInstances`,n.instanceIds),v(`observations`,L),v(`foreground`,R),...o.validity?[g(`inputValidity`,o.validity)]:[]],`
  let value = probabilities[probabilitiesOffset + index];
  let isForeground = value >= settings[settingsOffset];
  var usable = parameterValidity[parameterValidityOffset] != 0u && isProbability(value)${oe};
  ${o.validity?`usable = usable && inputValidity[inputValidityOffset + index] != 0u;`:``}
  if (usable && isForeground) {
    let classValue = proposedClasses[proposedClassesOffset + index];
    let instance = proposedInstances[proposedInstancesOffset + index];
    usable = classValue != 0u && classValue != MISSING && instance != 0u && instance <= ${s}u;
  }
  observations[observationsOffset + index] = u32(usable);
  foreground[foregroundOffset + index] = u32(usable && isForeground);`,`${S}${z}`);let H=ae(e,p,{id:`${i}-foreground`,grid:a,values:I,validity:L,cut:R,maximumIterations:c,persistenceSettings:F,parameterValidity:P,filtration:`superlevel`,connectivity:4}),se=h(`foreground-owners`,d);j(`select-foreground-owners`,d,[g(`foreground`,R),g(`roots`,H.roots),g(`retained`,H.retained),g(`foregroundComplete`,H.complete),g(`foregroundConverged`,H.converged),v(`owners`,se)],O,S);let U=h(`candidate-classes`,d),W=h(`candidate-instances`,d);j(`resolve-adjacencies`,d,[g(`owners`,se),g(`proposedClasses`,n.classes),g(`proposedInstances`,n.instanceIds),g(`probabilities`,I),v(`candidateClasses`,U),v(`candidateInstances`,W)],k,`${m}${w(n.forbiddenAdjacencies)}`);let G=N(e,p,{id:`${i}-instance-components`,width:a.width,height:a.height,connectivity:4,categories:W,enabled:P,maximumIterations:c}),K=h(`instance-component-sizes`,d),q=h(`instance-winning-sizes`,s),J=h(`instance-winning-roots`,s);M(`reset-component-sizes`,K),M(`reset-winning-sizes`,q),M(`reset-winning-roots`,J,`0xffffffffu`),j(`count-instance-cells`,d,[g(`roots`,G.roots),g(`converged`,G.converged),D(`sizes`,K)],`
  let root = roots[rootsOffset + index];
  if (converged[convergedOffset] != 0u && root != MISSING) {
    atomicAdd(&sizes[sizesOffset + root], 1u);
  }`,S),j(`select-largest-instance-component`,d,[g(`sizes`,K),g(`candidates`,W),D(`winningSizes`,q)],`
  let size = sizes[sizesOffset + index];
  if (size != 0u) {
    let instance = candidates[candidatesOffset + index];
    atomicMax(&winningSizes[winningSizesOffset + instance - 1u], size);
  }`),j(`break-instance-size-ties`,d,[g(`sizes`,K),g(`candidates`,W),g(`winningSizes`,q),D(`winningRoots`,J)],`
  let size = sizes[sizesOffset + index];
  if (size != 0u) {
    let instance = candidates[candidatesOffset + index];
    if (size == winningSizes[winningSizesOffset + instance - 1u]) {
      atomicMin(&winningRoots[winningRootsOffset + instance - 1u], index);
    }
  }`);let Y=h(`survivor-classes`,d),ce=h(`survivor-instances`,d);j(`prune-instances`,d,[g(`observations`,L),g(`candidateClasses`,U),g(`candidateInstances`,W),g(`instanceRoots`,G.roots),g(`winningRoots`,J),g(`instanceConverged`,G.converged),v(`classes`,Y),v(`instances`,ce)],ee,S);let le=t(e,`${i}-padded-values`,`float32`,f),ue=h(`padded-validity`,f),de=h(`background-cut`,f);j(`background-cut`,f,[g(`settings`,l),g(`parameterValidity`,P),g(`probabilities`,I),g(`observations`,L),g(`survivorInstances`,ce),v(`paddedValues`,le),v(`paddedValidity`,ue),v(`background`,de)],E,m);let X=ae(e,p,{id:`${i}-background`,grid:r,values:le,validity:ue,cut:de,maximumIterations:c,persistenceSettings:F,parameterValidity:P,filtration:`sublevel`,connectivity:8}),fe=h(`repair-ready`);j(`arm-hole-repair`,1,[g(`parameterValidity`,P),g(`instanceConverged`,G.converged),g(`backgroundConverged`,X.converged),g(`backgroundComplete`,X.complete),v(`repairReady`,fe)],`
  repairReady[repairReadyOffset] = parameterValidity[parameterValidityOffset] &
    instanceConverged[instanceConvergedOffset] & backgroundConverged[backgroundConvergedOffset] &
    backgroundComplete[backgroundCompleteOffset];`),j(`protect-missing-contacts`,d,[g(`observations`,L),g(`backgroundRoots`,X.roots),D(`backgroundKeep`,X.retained)],A,m);let pe=h(`eligible-holes`,d);j(`select-eligible-holes`,d,[g(`repairReady`,fe),g(`backgroundRoots`,X.roots),g(`backgroundKeep`,X.retained),v(`eligibleHoles`,pe)],`
  let root = backgroundRoots[backgroundRootsOffset + toPaddedCell(index)];
  eligibleHoles[eligibleHolesOffset + index] = u32(
    repairReady[repairReadyOffset] != 0u && root != MISSING && backgroundKeep[backgroundKeepOffset + root] == 0u
  );`,m);let Z=N(e,p,{id:`${i}-repair-components`,width:a.width,height:a.height,connectivity:4,categories:pe,enabled:fe,maximumIterations:c}),me=h(`first-boundary-classes`,d),Q=h(`second-boundary-classes`,d),he=h(`hole-owners`,d);M(`reset-first-boundary-classes`,me),M(`reset-second-boundary-classes`,Q),M(`reset-hole-owners`,he,`0xffffffffu`);let ge=`${m}${T(n.forbiddenAdjacencies)}`;j(`collect-hole-boundaries`,d,[g(`repairRoots`,Z.roots),g(`repairConverged`,Z.converged),g(`survivorClasses`,Y),D(`firstContacts`,me),D(`secondContacts`,Q)],te,ge),j(`select-hole-donors`,d,[g(`repairRoots`,Z.roots),g(`repairConverged`,Z.converged),g(`survivorClasses`,Y),g(`firstContacts`,me),g(`secondContacts`,Q),D(`holeOwners`,he)],ne,ge);let _e=h(`repair-complete`),ve=h(`repair-donors`,d);M(`reset-repair-complete`,_e,`1u`),j(`finish-hole-repair`,d,[g(`repairRoots`,Z.roots),g(`repairConverged`,Z.converged),g(`eligibleHoles`,pe),g(`holeOwners`,he),D(`repairComplete`,_e),v(`donors`,ve)],re,S),j(`publish-labels`,d,[g(`survivorClasses`,Y),g(`survivorInstances`,ce),g(`donors`,ve),v(`classes`,u.classes),v(`instances`,u.instanceIds)],ie,S),j(`publish-validity`,d,[g(`observations`,L),v(`validity`,u.validity)],`validity[validityOffset + index] = observations[observationsOffset + index];`);let ye=h(`filtration-status`,3);j(`summarize-filtrations`,1,[g(`foregroundComplete`,H.complete),g(`backgroundComplete`,X.complete),g(`foregroundConverged`,H.converged),g(`backgroundConverged`,X.converged),g(`foregroundRounds`,H.iterationCount),g(`backgroundRounds`,X.iterationCount),v(`summary`,ye)],`
  summary[summaryOffset] = max(foregroundRounds[foregroundRoundsOffset], backgroundRounds[backgroundRoundsOffset]);
  summary[summaryOffset + 1u] = foregroundConverged[foregroundConvergedOffset] &
    backgroundConverged[backgroundConvergedOffset];
  summary[summaryOffset + 2u] = foregroundComplete[foregroundCompleteOffset] &
    backgroundComplete[backgroundCompleteOffset];`);let be=h(`selection-status`,2);j(`summarize-selection`,1,[g(`instanceConverged`,G.converged),g(`repairConverged`,Z.converged),g(`instanceRounds`,G.iterationCount),g(`repairRounds`,Z.iterationCount),v(`summary`,be)],`
  summary[summaryOffset] = max(instanceRounds[instanceRoundsOffset], repairRounds[repairRoundsOffset]);
  summary[summaryOffset + 1u] = instanceConverged[instanceConvergedOffset] & repairConverged[repairConvergedOffset];`);let{status:$}=u;return j(`publish-status`,1,[g(`parameterValidity`,P),g(`filtrationStatus`,ye),g(`selectionStatus`,be),g(`repairComplete`,_e),v(`iterationCount`,$.iterationCount),v(`converged`,$.converged),v(`iterationLimitReached`,$.iterationLimitReached),v(`complete`,$.complete)],`
  let usable = parameterValidity[parameterValidityOffset];
  let allConverged = filtrationStatus[filtrationStatusOffset + 1u] & selectionStatus[selectionStatusOffset + 1u];
  iterationCount[iterationCountOffset] = max(filtrationStatus[filtrationStatusOffset], selectionStatus[selectionStatusOffset]);
  converged[convergedOffset] = usable & allConverged;
  iterationLimitReached[iterationLimitReachedOffset] = usable & (1u - allConverged);
  complete[completeOffset] = usable & allConverged & filtrationStatus[filtrationStatusOffset + 2u] &
    repairComplete[repairCompleteOffset];`),p}function ae(e,n,r){let{id:i,grid:a,values:o,validity:s,cut:c,maximumIterations:l,persistenceSettings:u,parameterValidity:d,filtration:f,connectivity:p}=r,{width:m,height:h}=a,v=m*h,x=(n,r=1)=>t(e,`${i}-${n}`,`uint32`,r),{roots:C,converged:w,iterationCount:T}=N(e,n,{id:`${i}-cut-components`,width:m,height:h,connectivity:p,categories:c,enabled:d,maximumIterations:l}),E=x(`births`,v),O=x(`pair-count`),k=x(`persistence-complete`),ee=new g({id:`${i}-persistence`,grid:a,connectivity:p,filtration:f,scalarField:{id:`${i}-field`,format:`float32`,storage:{kind:`buffer`,values:o},validity:s},parameters:u,output:{labels:x(`persistence-labels`,v),pairs:{ids:E,deathCells:x(`death-cells`,v),values:t(e,`${i}-pair-values`,`float32x2`,v),status:{count:O,complete:k,requiredCount:x(`required-count`),overflow:x(`overflow`)}}}});n.push(...ee.getCommandNodes(e));let A=x(`retained-cut-components`,v);return n.push(b(e,{id:`${i}-reset-retained-components`,operation:B,view:A,type:`u32`,value:`0u`}),y(e,{id:`${i}-mark-retained-components`,operation:B,invocationCount:v,bindings:[_(`count`,O),_(`births`,E),_(`roots`,C),_(`retained`,A,`atomic`)],declarations:S,body:D})),{roots:C,converged:w,iterationCount:T,complete:k,retained:A}}var oe=[`iterationCount`,`converged`,`iterationLimitReached`,`complete`],H=h,se=class{id;estimatedCommandNodeCount;props;paddedGrid;views;constructor(t){let i=n(t,[`id`,`grid`,`probability`,`classes`,`instanceIds`,`instanceCount`,`forbiddenAdjacencies`,`maximumIterations`,`parameters`,`output`]),o=i.id??`segmentation-topology-cleanup`,{grid:s,cellCount:d,paddedGrid:f,instanceCount:m,maximumIterations:h,forbiddenAdjacencies:g}=U(o,i),_=W(o,i.probability);e(o,i.output!=null&&typeof i.output==`object`,`output must provide classes, instanceIds, validity and status`);let v=n(i.output,[`classes`,`instanceIds`,`validity`,`status`]);e(o,v.status!=null&&typeof v.status==`object`,`output.status must provide iterationCount, converged, iterationLimitReached and complete`);let y=r(o,v.status,oe),b={"probability.storage.values":_.storage.values,"probability.validity":_.validity,classes:i.classes,instanceIds:i.instanceIds,parameters:i.parameters},x={"output.classes":v.classes,"output.instanceIds":v.instanceIds,"output.validity":v.validity,"output.status.iterationCount":y.iterationCount,"output.status.converged":y.converged,"output.status.iterationLimitReached":y.iterationLimitReached,"output.status.complete":y.complete};for(let[e,t,n,r]of[[`probability.storage.values`,_.storage.values,`float32`,d],..._.validity===void 0?[]:[[`probability.validity`,_.validity,`uint32`,d]],[`classes`,i.classes,`uint32`,d],[`instanceIds`,i.instanceIds,`uint32`,d],[`parameters`,i.parameters,`float32`,2],...Object.entries(x).map(([e,t])=>[e,t,`uint32`,e.startsWith(`output.status.`)?1:d])])c(t,[n],`${o} ${e}`,o),a(o,e,t,r);u(o,x,b),p(o,[],Object.values(x),[{inputs:[],outputs:[v.classes,v.instanceIds]},{inputs:[],outputs:Object.values(y)}]),this.id=o,this.props={...i,id:o,grid:s,probability:_,instanceCount:m,maximumIterations:h,forbiddenAdjacencies:g,output:{...v,status:y}},this.paddedGrid=f,this.views=[...Object.values(b),...Object.values(x)],this.estimatedCommandNodeCount=4648+4*M(h),l(o,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r,paddedGrid:a,views:s}=this;i(n,t,s),e(n,t.device.type===`webgpu`,`device must support WebGPU`);let{limits:c}=t.device;o(n,`storage bindings per shader stage`,8,c.maxStorageBuffersPerShaderStage),e(n,c.maxComputeWorkgroupSizeX>=256&&c.maxComputeInvocationsPerWorkgroup>=256,`device must support a 256-thread linear workgroup`);let l=a.width*a.height;return f(t,n,s,{"padded persistence merge tree":l*5*2*Uint32Array.BYTES_PER_ELEMENT,"instance selection":r.instanceCount*Uint32Array.BYTES_PER_ELEMENT}),V(t,r,a)}};function U(t,r){e(t,r.grid!=null&&typeof r.grid==`object`,`grid must be raster metadata`);let i=n(r.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`level`,`levelZeroOrigin`]),{pixelInterpretation:a,level:o,levelZeroOrigin:c}=i;e(t,a===`area`||a===`point`,`grid.pixelInterpretation must be area or point`),o!==void 0&&s(t,`grid.level`,o,0,2**53-1),e(t,c===void 0||Array.isArray(c)&&c.length===2&&Array.from(c).every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`);let{grid:l,cellCount:u}=m(t,i),d={width:l.width+2,height:l.height+2,affine:[1,0,0,0,1,0],pixelInterpretation:`point`};s(t,`(grid.width + 2) * (grid.height + 2)`,d.width*d.height,1,H);let f=r.instanceCount;s(t,`instanceCount`,f,1,u);let p=r.maximumIterations??32;return s(t,`maximumIterations`,p,1,64),{grid:l,paddedGrid:d,cellCount:u,instanceCount:f,maximumIterations:p,forbiddenAdjacencies:R(t,r.forbiddenAdjacencies)}}function W(t,r){e(t,typeof r==`object`&&!!r,`probability must be a raster band`);let i=n(r,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);return e(t,typeof i.id==`string`&&i.id.length>0,`probability.id must be nonempty`),e(t,i.format===`float32`,`probability.format must be float32`),e(t,i.storage?.kind===`buffer`,`probability.storage.kind must be buffer`),e(t,(i.scale??1)===1&&(i.offset??0)===0,`probability.scale and probability.offset must be 1 and 0`),i.noDataValue!==void 0&&!Number.isNaN(i.noDataValue)&&d(t,`probability.noDataValue`,i.noDataValue),{...i,storage:n(i.storage,[`kind`,`values`])}}export{z as a,M as c,U as i,se as n,L as o,W as r,N as s,oe as t};