const fs=require('node:fs');
const [source,destination,profile='deep']=process.argv.slice(2);
const profiles={
  deep:{strategy:true,mixed:true,link:0.65,wall:0.05,mix:0.23,follow:4,future:0.48,
        reply:6,depth:0.02,secure:0.25,mob:0.65,dist:0.65,race:45,pool:50}
};
if(!source||!destination||!Object.hasOwn(profiles,profile)) throw Error('node az/configure.js input.json output.json deep');
const model=JSON.parse(fs.readFileSync(source,'utf8'));
if(model.planner!=='beam') throw Error('Expected a trained beam planner');
fs.writeFileSync(destination,JSON.stringify({...model,config:profiles[profile]}));
