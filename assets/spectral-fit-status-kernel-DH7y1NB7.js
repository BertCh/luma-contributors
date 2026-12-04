import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as t}from"./raster-kernel-utils-DFXVd3el.js";var n=`
const FIT_VALID: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CONVERGED: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`;function r(r,i,a,o,s,c){return e(r,{id:`${i}-publish-status`,operation:a,invocationCount:1,bindings:[t(`state`,o),t(`iterationCount`,s.iterationCount,!0),t(`converged`,s.converged,!0),t(`iterationLimitReached`,s.iterationLimitReached,!0),t(`invalidCount`,s.invalidCount,!0),...c?[t(`approximation`,c,!0)]:[]],declarations:n,body:`
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
let didConverge = state[stateOffset + CONVERGED] != 0.0;
iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
converged[convergedOffset] = u32(usableFit && didConverge);
iterationLimitReached[iterationLimitReachedOffset] = u32(usableFit && !didConverge);
invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
${c?`approximation[approximationOffset] = u32(usableFit);`:``}`})}export{r as n,n as t};