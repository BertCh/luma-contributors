import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,m as r,o as i,s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{D as l,I as u,N as d,O as f,_ as p,j as ee,v as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./gpu-raster-DyQ7IG51.js";import{b as _,c as v,d as y,i as b}from"./raster-band-utils-CSuUYOxG.js";import{a as x,n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{r as T}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as E}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as D}from"./raster-band-CkYV6eRc.js";import{t as O}from"./gpu-raster-grid-Czdi1kaA.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{st as j}from"./entry-preview-BpX85BBF.js";var M=`vegetation-stand-model`,N=1048576,P=999999995904,F=Math.fround(1e-6),I=Math.fround(1e-6),L=1e9,R=2**-20,z=.25,B={elevation:0,insolation:3,moisture:6,recruitmentCover:9,annualGrowthRate:10,annualMortalityRate:11,shadeSensitivity:12,maximumBiomass:13,crowdingMortalityRate:14};function V({yearCount:e,seed:t,scenario:n=0}){let r=4294967295;return p(M,`yearCount`,e,0,r),p(M,`seed`,t,0,r),p(M,`scenario`,n,0,r),Uint32Array.of(e,t,n)}function H(t){let n=t.length;p(M,`species.length`,n,1,8);let r=Array.from({length:n},(e,n)=>t[n]),i=new Float32Array(n*15),a=B;for(let[t,n]of r.entries()){let r=t*15,o=`species[${t}]`;e(M,n!=null,`${o} must supply species parameters`);for(let t of[`elevation`,`insolation`,`moisture`]){let c=n[t];e(M,c!=null,`${o}.${t} must supply minimum, optimum and maximum`);let l=s(c,[`minimum`,`optimum`,`maximum`]);for(let e of[`minimum`,`optimum`,`maximum`])h(M,`${o}.${t}.${e}`,l[e],-999999995904,P);let u=Math.fround(l.minimum),d=Math.fround(l.optimum),f=Math.fround(l.maximum),p=F;e(M,Math.fround(d-u)>=p&&Math.fround(f-d)>=p,`${o}.${t} minimum, optimum and maximum must increase by at least ${p} in float32`),i.set([u,d,f],r+a[t])}for(let e of[`recruitmentCover`,`annualGrowthRate`,`annualMortalityRate`,`shadeSensitivity`]){let t=n[e];h(M,`${o}.${e}`,t,0,1),i[r+a[e]]=t}let c=n.maximumBiomass;h(M,`${o}.maximumBiomass`,c,I,L),i[r+a.maximumBiomass]=c;let l=n.crowdingMortalityRate??z;h(M,`${o}.crowdingMortalityRate`,l,0,1),i[r+a.crowdingMortalityRate]=l}return i}var U=B,W=`
const SPECIES_PARAMETERS_VALID: u32 = 0u;
const EXECUTED_YEARS: u32 = 1u;
const HORIZON_REACHED: u32 = 2u;
const YEAR_LIMIT_REACHED: u32 = 3u;
`,G=`
const ELEVATION_NICHE: u32 = ${U.elevation}u;
const INSOLATION_NICHE: u32 = ${U.insolation}u;
const MOISTURE_NICHE: u32 = ${U.moisture}u;
const RECRUITMENT_COVER: u32 = ${U.recruitmentCover}u;
const ANNUAL_GROWTH_RATE: u32 = ${U.annualGrowthRate}u;
const ANNUAL_MORTALITY_RATE: u32 = ${U.annualMortalityRate}u;
const SHADE_SENSITIVITY: u32 = ${U.shadeSensitivity}u;
const MAXIMUM_BIOMASS: u32 = ${U.maximumBiomass}u;
const CROWDING_MORTALITY_RATE: u32 = ${U.crowdingMortalityRate}u;

fn getSpeciesParameter(speciesIndex: u32, wordIndex: u32) -> f32 {
  return speciesParameters[speciesParametersOffset +
    speciesIndex * 15u + wordIndex];
}
`,te=`
${C}
${W}
${G}

override SPECIES_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;

fn isParameterInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

fn isNicheValid(speciesIndex: u32, wordIndex: u32) -> bool {
  let minimum = getSpeciesParameter(speciesIndex, wordIndex);
  let optimum = getSpeciesParameter(speciesIndex, wordIndex + 1u);
  let maximum = getSpeciesParameter(speciesIndex, wordIndex + 2u);
  let bound = ${P}f;
  let interval = ${F}f;
  return isParameterInRange(minimum, -bound, bound) &&
    isParameterInRange(optimum, -bound, bound) &&
    isParameterInRange(maximum, -bound, bound) &&
    optimum - minimum >= interval && maximum - optimum >= interval;
}
`,ne=`
  var parametersValid = true;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    parametersValid = parametersValid &&
      isNicheValid(speciesIndex, ELEVATION_NICHE) &&
      isNicheValid(speciesIndex, INSOLATION_NICHE) &&
      isNicheValid(speciesIndex, MOISTURE_NICHE) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, RECRUITMENT_COVER), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, ANNUAL_GROWTH_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, ANNUAL_MORTALITY_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, CROWDING_MORTALITY_RATE), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, SHADE_SENSITIVITY), 0.0, 1.0) &&
      isParameterInRange(getSpeciesParameter(speciesIndex, MAXIMUM_BIOMASS),
        ${I}f, ${L.toFixed(1)}f);
  }
  let yearCount = settings[settingsOffset];
  control[controlOffset + SPECIES_PARAMETERS_VALID] = u32(parametersValid);
  control[controlOffset + EXECUTED_YEARS] = select(0u, min(yearCount, MAXIMUM_ITERATIONS), parametersValid);
  control[controlOffset + HORIZON_REACHED] = u32(parametersValid && yearCount <= MAXIMUM_ITERATIONS);
  control[controlOffset + YEAR_LIMIT_REACHED] = u32(parametersValid && yearCount > MAXIMUM_ITERATIONS);
`,K=`
override CELL_COUNT: u32;
const MISSING_INDEX: u32 = 0xffffffffu;

fn getCoverIndex(cell: u32, speciesIndex: u32) -> u32 {
  return speciesIndex * CELL_COUNT + cell;
}
`,re=`
${W}
${G}
${K}

override SPECIES_COUNT: u32;

fn getNicheSuitability(value: f32, speciesIndex: u32, wordIndex: u32) -> f32 {
  let minimum = getSpeciesParameter(speciesIndex, wordIndex);
  let optimum = getSpeciesParameter(speciesIndex, wordIndex + 1u);
  let maximum = getSpeciesParameter(speciesIndex, wordIndex + 2u);
  if (value <= minimum || value >= maximum) {
    return 0.0;
  }
  return select((maximum - value) / (maximum - optimum),
    (value - minimum) / (optimum - minimum), value <= optimum);
}
`,ie=`
  let environmentStart = environmentOffset + 4u * index;
  let usable = environment[environmentStart + 3u] != 0.0 &&
    control[controlOffset + SPECIES_PARAMETERS_VALID] != 0u;
  cellValidity[cellValidityOffset + index] = u32(usable);
  standCover[standCoverOffset + getCoverIndex(index, SPECIES_COUNT)] = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let coverIndex = getCoverIndex(index, speciesIndex);
    standCover[standCoverOffset + coverIndex] = 0.0;
    var suitability = 0.0;
    if (usable) {
      suitability =
        getNicheSuitability(environment[environmentStart], speciesIndex, ELEVATION_NICHE) *
        getNicheSuitability(environment[environmentStart + 1u], speciesIndex, INSOLATION_NICHE) *
        getNicheSuitability(environment[environmentStart + 2u], speciesIndex, MOISTURE_NICHE);
    }
    suitabilityValues[suitabilityValuesOffset + coverIndex] = suitability;
  }
`,q=`
override SPECIES_COUNT: u32;
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const MINIMUM_COVER: f32 = ${R}f;

fn getNeighbors(cell: u32) -> vec4<u32> {
  let column = cell % GRID_WIDTH;
  let row = cell / GRID_WIDTH;
  return vec4<u32>(
    select(MISSING_INDEX, cell - GRID_WIDTH, row > 0u),
    select(MISSING_INDEX, cell - 1u, column > 0u),
    select(MISSING_INDEX, cell + 1u, column + 1u < GRID_WIDTH),
    select(MISSING_INDEX, cell + GRID_WIDTH, row + 1u < GRID_HEIGHT)
  );
}

fn getNeighborCover(neighbors: vec4<u32>) -> f32 {
  var total = 0.0;
  var count = 0u;
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = neighbors[direction];
    if (neighbor != MISSING_INDEX && cellValidity[cellValidityOffset + neighbor] != 0u) {
      total += previousCover[previousCoverOffset + getCoverIndex(neighbor, SPECIES_COUNT)];
      count += 1u;
    }
  }
  return total / f32(max(1u, count));
}

fn getGrowthEnvironment(cell: u32, speciesIndex: u32, neighborCover: f32) -> f32 {
  let suitability = suitabilityValues[suitabilityValuesOffset + getCoverIndex(cell, speciesIndex)];
  let light = 1.0 - getSpeciesParameter(speciesIndex, SHADE_SENSITIVITY) * neighborCover;
  return suitability * light;
}
`,ae=G+K+q,oe=`
${ae}
${E}
override YEAR_INDEX: u32;
`,se=`
  var candidate = MISSING_INDEX;
  var priority = 0u;
  if (cellValidity[cellValidityOffset + index] != 0u) {
    let neighborCover = getNeighborCover(getNeighbors(index));
    for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
      let cover = previousCover[previousCoverOffset + getCoverIndex(index, speciesIndex)];
      let seedCover = getSpeciesParameter(speciesIndex, RECRUITMENT_COVER) *
        getGrowthEnvironment(index, speciesIndex, neighborCover);
      if (cover == 0.0 && seedCover >= MINIMUM_COVER) {
        let randomPriority = counterRandomUint32(CounterRandomKey(
          settings[settingsOffset + 1u], settings[settingsOffset + 2u], index, YEAR_INDEX,
          speciesIndex
        ));
        if (candidate == MISSING_INDEX || randomPriority > priority) {
          priority = randomPriority;
          candidate = speciesIndex;
        }
      }
    }
  }
  let proposalIndex = proposalsOffset + 2u * index;
  proposals[proposalIndex] = candidate;
  proposals[proposalIndex + 1u] = priority;
`,ce=`
${ae}

fn getRecruitingSpecies(cell: u32, neighbors: vec4<u32>) -> u32 {
  let proposalIndex = proposalsOffset + 2u * cell;
  let candidate = proposals[proposalIndex];
  if (candidate == MISSING_INDEX) {
    return MISSING_INDEX;
  }
  let priority = proposals[proposalIndex + 1u];
  for (var direction = 0u; direction < 4u; direction++) {
    let neighbor = neighbors[direction];
    if (neighbor != MISSING_INDEX) {
      let neighborProposal = proposalsOffset + 2u * neighbor;
      let neighborPriority = proposals[neighborProposal + 1u];
      if (proposals[neighborProposal] != MISSING_INDEX &&
        (neighborPriority > priority || (neighborPriority == priority && neighbor < cell))) {
        return MISSING_INDEX;
      }
    }
  }
  return candidate;
}
`,le=`
  let neighbors = getNeighbors(index);
  let neighborCover = getNeighborCover(neighbors);
  let localCover = previousCover[previousCoverOffset + getCoverIndex(index, SPECIES_COUNT)];
  let recruitingSpecies = getRecruitingSpecies(index, neighbors);
  var provisional: array<f32, 8>;
  var provisionalTotal = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let oldCover = previousCover[previousCoverOffset + getCoverIndex(index, speciesIndex)];
    let growthEnvironment = getGrowthEnvironment(index, speciesIndex, neighborCover);
    let backgroundSurvival = 1.0 - getSpeciesParameter(speciesIndex, ANNUAL_MORTALITY_RATE);
    let crowdingSurvival = 1.0 - getSpeciesParameter(speciesIndex, CROWDING_MORTALITY_RATE) * localCover;
    let survival = oldCover * backgroundSurvival * crowdingSurvival;
    let growth = getSpeciesParameter(speciesIndex, ANNUAL_GROWTH_RATE) * growthEnvironment *
      oldCover * (1.0 - oldCover);
    let recruitment = select(0.0,
      getSpeciesParameter(speciesIndex, RECRUITMENT_COVER) * growthEnvironment,
      speciesIndex == recruitingSpecies);
    let cover = survival + growth + recruitment;
    provisional[speciesIndex] = cover;
    provisionalTotal += cover;
  }
  let divisor = max(1.0, provisionalTotal);
  var retainedTotal = 0.0;
  for (var speciesIndex = 0u; speciesIndex < SPECIES_COUNT; speciesIndex++) {
    let normalized = provisional[speciesIndex] / divisor;
    let retained = select(0.0, normalized, normalized >= MINIMUM_COVER);
    nextCover[nextCoverOffset + getCoverIndex(index, speciesIndex)] = retained;
    retainedTotal += retained;
  }
  nextCover[nextCoverOffset + getCoverIndex(index, SPECIES_COUNT)] = min(1.0, retainedTotal);
`,J=`GPUVegetationStandModel`,Y=8,ue=4,de=[`elevation`,`insolation`,`moisture`];function fe(e,s,c,l,u){let{grid:d,parameters:p,speciesParameters:ee,maximumIterations:m,output:h}=c,g=h.species.length,_=de.map(e=>c[e]),{limits:v}=e.device;if(f(s,`storage bindings per shader stage`,7,v.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),_.some(e=>e.storage.kind===`texture`)&&f(s,`sampled raster textures per shader stage`,1,v.maxSampledTexturesPerShaderStage,`maxSampledTexturesPerShaderStage`),_.some(e=>e.storage.kind===`texture`||e.format!==`float32`||!e.validity||e.scale!==void 0||e.offset!==void 0||e.noDataValue!==void 0))for(let[e,t,n,r]of[[`raster conversion workgroup size X`,Y,v.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`],[`raster conversion workgroup size Y`,Y,v.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`],[`raster conversion invocations per workgroup`,Y**2,v.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`],[`grid.width raster conversion workgroups`,Math.ceil(d.width/Y),v.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`],[`grid.height raster conversion workgroups`,Math.ceil(d.height/Y),v.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`]])f(s,e,t,n,r);let y=t(l);r(e,{id:s,operation:J,bindings:[],invocationCount:l,workgroupSize:y});let x=Float32Array.BYTES_PER_ELEMENT,S=(g+1)*l;T(e,s,u,{"conditioned environment":4*x*l,"species suitability":g*x*l,"stand cover state":S*x,"recruitment proposals":m===0?0:2*x*l,"simulation control":ue*x,"annual dispatch":m===0?0:3*x});let E=[],D=de.map((t,n)=>{let r=b(e,`${s}-${t}`,_[n],d,`reuse-canonical`);return E.push(...r.nodes),{name:t,band:r.band}}),O=(t,n,r)=>o(e,`${s}-${t}`,n,r),k=O(`control`,`uint32`,ue),A=O(`environment`,`float32x4`,l),j=O(`suitability`,`float32`,g*l),M=O(`even-cover`,`float32`,S),N=(t,n)=>{E.push(a(e,{id:`${s}-${t}`,operation:J,...n}))},P=n,F=(e,t)=>n(e,t,`read_write`),I=P(`settings`,p),L=P(`speciesParameters`,ee),R=P(`control`,k),z=P(`cellValidity`,h.validity),B=P(`suitabilityValues`,j),V={invocationCount:l,workgroupSize:y},H={CELL_COUNT:l,SPECIES_COUNT:g};N(`check-parameters`,{invocationCount:1,bindings:[I,L,F(`control`,k)],declarations:te,constants:{SPECIES_COUNT:g,MAXIMUM_ITERATIONS:m},body:ne}),N(`condition-environment`,{...V,bindings:[...D.flatMap(({name:e,band:t})=>[P(`${e}Values`,t.storage.values),...t.validity?[P(`${e}Validity`,t.validity)]:[]]),F(`environment`,A)],declarations:C,body:`
  ${D.map(({name:e})=>`let ${e} = ${e}Values[${e}ValuesOffset + index];`).join(`
  `)}
  let usable = insolation >= 0.0 && ${D.map(({name:e,band:t})=>`isFiniteValue(${e})${t.validity?` && ${e}Validity[${e}ValidityOffset + index] != 0u`:``}`).join(` &&
    `)};
  let start = environmentOffset + 4u * index;
  environment[start] = elevation;
  environment[start + 1u] = insolation;
  environment[start + 2u] = moisture;
  environment[start + 3u] = select(0.0, 1.0, usable);`}),N(`initialize-cover`,{...V,bindings:[P(`environment`,A),R,L,F(`cellValidity`,h.validity),F(`standCover`,M),F(`suitabilityValues`,j)],declarations:re,constants:H,body:ie});let U=m>0?O(`odd-cover`,`float32`,S):void 0;if(U){let t=O(`proposals`,`uint32x2`,l),n=i(e,{id:`${s}-annual-dispatch`,operation:J,shapes:[[l,y]]}),r=n.getGate(0),a={...H,GRID_WIDTH:d.width,GRID_HEIGHT:d.height};for(let e=0;e<m;e++){let i=e%2==0?M:U,o=e%2==0?U:M,s=[P(`previousCover`,i),B,z,L];N(`year-${e}-gate`,{invocationCount:1,bindings:[R,n.binding],declarations:`${W}\noverride YEAR_INDEX: u32;`,constants:{YEAR_INDEX:e},body:`
  ${n.armWGSL}
  if (YEAR_INDEX >= control[controlOffset + EXECUTED_YEARS]) {
    ${n.disarmWGSL}
  }`}),N(`year-${e}-propose`,{...V,...r,variant:`stand-propose-recruitment`,bindings:[...s,I,F(`proposals`,t)],declarations:oe,constants:{...a,YEAR_INDEX:e},body:se}),N(`year-${e}-advance`,{...V,...r,variant:`stand-advance-cover`,bindings:[...s,P(`proposals`,t),F(`nextCover`,o)],declarations:ce,constants:a,body:le})}}for(let[e,t]of h.species.entries())N(`publish-species-${e}`,{...V,bindings:[...U?[R,P(`oddCover`,U)]:[],P(`evenCover`,M),z,L,F(`biomass`,t.biomass),F(`cover`,t.cover)],declarations:`${w}${K}${W}${G}
override SPECIES_INDEX: u32;`,constants:{CELL_COUNT:l,SPECIES_INDEX:e},body:`
  var resultCover = getNaN();
  var resultBiomass = resultCover;
  if (cellValidity[cellValidityOffset + index] != 0u) {
    let coverIndex = getCoverIndex(index, SPECIES_INDEX);
    resultCover = evenCover[evenCoverOffset + coverIndex];
    ${U?`if ((control[controlOffset + EXECUTED_YEARS] & 1u) != 0u) {
      resultCover = oddCover[oddCoverOffset + coverIndex];
    }`:``}
    resultBiomass = resultCover * getSpeciesParameter(SPECIES_INDEX, MAXIMUM_BIOMASS);
  }
  cover[coverOffset + index] = resultCover;
  biomass[biomassOffset + index] = resultBiomass;`});let q=h.status;return N(`publish-status`,{invocationCount:1,bindings:[R,F(`validity`,q.validity),F(`iterationCount`,q.iterationCount),F(`converged`,q.converged),F(`iterationLimitReached`,q.iterationLimitReached)],declarations:W,body:`
  validity[validityOffset] = control[controlOffset + SPECIES_PARAMETERS_VALID];
  iterationCount[iterationCountOffset] = control[controlOffset + EXECUTED_YEARS];
  converged[convergedOffset] = control[controlOffset + HORIZON_REACHED];
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + YEAR_LIMIT_REACHED];`}),E}var X=[`elevation`,`insolation`,`moisture`],Z=[`biomass`,`cover`],pe=[`validity`,`iterationCount`,`converged`,`iterationLimitReached`],me=class{id;estimatedCommandNodeCount;raster;props;cellCount;views;constructor(t){let n=s(t,[`id`,`grid`,...X,`parameters`,`speciesParameters`,`maximumIterations`,`output`]),r=n.id??`vegetation-stand-model`;e(r,n.grid!=null,`grid must supply raster metadata`),e(r,Array.isArray(n.grid.affine),`grid.affine must contain six finite values`);let i=S(n.grid),a=x(r,i);f(r,`grid cell count`,a,N),e(r,i.pixelInterpretation===`area`||i.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let o=n.maximumIterations??32;p(r,`maximumIterations`,o,0,128),e(r,n.output!=null,`output must supply species, validity and status`);let l=s(n.output,[`species`,`validity`,`status`]);e(r,Array.isArray(l.species),`output.species must be an array`);let y=l.species.length;p(r,`output.species.length`,y,1,8);let b=[];for(let e=0;e<y;e++)b.push(l.species[e]);let C=Object.freeze(b.map((t,n)=>(e(r,t!=null,`output.species[${n}] must supply biomass and cover`),s(t,Z))));e(r,l.status!=null,`output.status must supply status views`);let w=c(r,l.status,pe),T={...l,species:C,status:w},E=[[`parameters`,n.parameters,`uint32`,3],[`speciesParameters`,n.speciesParameters,`float32`,y*15]],D=t=>{let o=n[t];e(r,o!=null,`${t} must supply a raster band`),e(r,o.storage?.kind===`buffer`||o.storage?.kind===`texture`,`${t}.storage must supply buffer or texture storage`);let s=v(o);return e(r,typeof s.id==`string`&&s.id.length>0,`${t}.id must be nonempty`),e(r,s.format===`float32`||s.format===`uint32`||s.format===`sint32`,`${t}.format must be float32, sint32 or uint32`),s.scale!==void 0&&h(r,`${t}.scale`,s.scale),s.offset!==void 0&&h(r,`${t}.offset`,s.offset),s.validity!==void 0&&E.push([`${t}.validity`,s.validity,`uint32`,a]),s.storage.kind===`buffer`?(e(r,s.storage.values!=null,`${t}.storage.values must be a view`),E.push([`${t}.storage.values`,s.storage.values,s.format,a])):(e(r,s.storage.view!=null,`${t}.storage.view must be a texture view`),_(`${r} ${t}`,s,i)),s},O=D(`elevation`),k=D(`insolation`),A=D(`moisture`),j=[...C.flatMap((e,t)=>Z.map(n=>[`output.species[${t}].${n}`,e[n],`float32`,a])),[`output.validity`,T.validity,`uint32`,a],...pe.map(e=>[`output.status.${e}`,w[e],`uint32`,1])],M=new Map;for(let[e,t,n,i]of E)d(r,e,t,i),ee(t,[n],`${r} ${e}`),M.set(u(t),e);let P={elevation:O,insolation:k,moisture:A};for(let e of X){let t=P[e];t.storage.kind===`buffer`&&new g({id:`${r} ${e}`,metadata:i,bands:[t]})}for(let[t,n,i,a]of j){d(r,t,n,a),ee(n,[i],`${r} ${t}`);let o=u(n),s=M.get(o);e(r,s===void 0,`${t} must use a distinct physical buffer; conflicts with ${s}`),M.set(o,t)}this.estimatedCommandNodeCount=7+3*o+y,m(r,this.estimatedCommandNodeCount),this.id=r,this.cellCount=a,this.views=Object.fromEntries([...E,...j].map(([e,t])=>[e,t])),this.props={...n,grid:i,...P,maximumIterations:o,output:T},this.raster=new g({id:`${r}-output`,metadata:i,bands:C.flatMap((e,t)=>Z.map(n=>({id:`${n}-${t}`,format:`float32`,storage:{kind:`buffer`,values:e[n]},validity:T.validity})))})}getCommandNodes(e){l(this.id,e,Object.values(this.views));for(let t of X)y(this.id,e,this.props[t],[]);return fe(e,this.id,this.props,this.cellCount,this.views)}},Q=64,he=36,$=2304,ge={columns:Q,rows:he},_e=[{elevation:{minimum:0,optimum:8,maximum:29},insolation:{minimum:500,optimum:2600,maximum:6400},moisture:{minimum:-2,optimum:6,maximum:10},recruitmentCover:.55,annualGrowthRate:.65,annualMortalityRate:.12,shadeSensitivity:.35,maximumBiomass:20},{elevation:{minimum:4,optimum:24,maximum:48},insolation:{minimum:500,optimum:4500,maximum:7500},moisture:{minimum:-7,optimum:-.5,maximum:8},recruitmentCover:.48,annualGrowthRate:.7,annualMortalityRate:.08,shadeSensitivity:.7,maximumBiomass:30}],ve=k({parameters:j,caption:`Species cover in a synthetic valley. Stronger color means more cover.`,createInputs(){let e=new Float32Array($),t=new Float32Array($),n=new Float32Array($);for(let r=0;r<$;r++){let i=r%Q/63,a=Math.floor(r/Q)/35,o=.5+.13*Math.sin(i*2*Math.PI),s=Math.abs(a-o);e[r]=5+44*s**1.15+4*i,t[r]=3200+2100*(a-o)+700*Math.cos(i*7+a*4),n[r]=7-17*s+Math.sin(i*13+a*9)}return{elevation:e,insolation:t,moisture:n}},build(e,t){let n=O({width:Q,height:he,cellSize:4,origin:[0,144]}),r=e.upload(`elevation`,`float32`,t.elevation),i=e.upload(`insolation`,`float32`,t.insolation),o=e.upload(`moisture`,`float32`,t.moisture),s=e.allocate(`parameters`,`uint32`,3),c=e.allocate(`species-parameters`,`float32`,_e.length*15),l=e.allocate(`validity`,`uint32`,$),u=t=>e.allocate(t,`uint32`,1).view,d=e.allocate(`valley-cover`,`float32`,$),f=e.allocate(`upland-cover`,`float32`,$);e.graph.add(new me({grid:n,elevation:D(r.view,n),insolation:D(i.view,n),moisture:D(o.view,n),parameters:s.view,speciesParameters:c.view,output:{species:[d,f].map((t,n)=>({biomass:e.allocate(`biomass-${n}`,`float32`,$).view,cover:t.view})),validity:l.view,status:{validity:u(`status-validity`),iterationCount:u(`iteration-count`),converged:u(`converged`),iterationLimitReached:u(`iteration-limit-reached`)}}}));let p=e.allocate(`stand-colors`,`float32x4`,$);return e.graph.add({getCommandNodes:e=>[a(e,{id:`color-stand-cover`,operation:`VegetationStandRunDisplay`,invocationCount:$,bindings:[{name:`valleyCover`,view:d.view,type:`f32`,access:`read`},{name:`uplandCover`,view:f.view,type:`f32`,access:`read`},{name:`validity`,view:l.view,type:`u32`,access:`read`},{name:`colors`,view:p.view,type:`f32`,access:`read_write`}],body:`
var color = vec4f(0.0);
if (validity[validityOffset + index] != 0u) {
  let valley = valleyCover[valleyCoverOffset + index];
  let upland = uplandCover[uplandCoverOffset + index];
  let total = valley + upland;
  if (total > 0.0) {
    let opacity = sqrt(min(total, 1.0));
    let pigment = (valley * vec3f(0.06, 0.665, 0.342) + upland * vec3f(0.939, 0.497, 0.095)) / total;
    color = vec4f(pigment * opacity, opacity);
  }
}
let colorOffset = colorsOffset + index * 4u;
colors[colorOffset] = color.r;
colors[colorOffset + 1u] = color.g;
colors[colorOffset + 2u] = color.b;
colors[colorOffset + 3u] = color.a;`})]}),{outputs:{elevation:r,colors:p},update({yearCount:e,crowdingMortalityRate:t}){s.write(V({yearCount:e,seed:1})),c.write(H(_e.map(e=>({...e,crowdingMortalityRate:t}))))}}},interaction:A(j,{kind:`pad`,hint:`years and crowding`,x:`yearCount`,y:`crowdingMortalityRate`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`raster`,...ge,values:e.elevation,context:!0,ramp:`grey`,range:[5,35],hillshade:.65,elevation:4,smoothing:!0},{layer:`image`,...ge,colors:e.colors}]});export{ve as default};