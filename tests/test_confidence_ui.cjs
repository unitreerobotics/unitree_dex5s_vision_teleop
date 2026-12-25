const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('showcase/static/index.html','utf8');
const code = fs.readFileSync('showcase/static/js/preferences.js', 'utf8') + '\n' + html.match(/<script>([\s\S]*?)<\/script>/)[1].split('function updateCamera(state)')[0];
const nodes=new Map();function node(id){if(!nodes.has(id))nodes.set(id,{value:'',disabled:true,textContent:'',classList:{toggle(){}}});return nodes.get(id)}
let requests=[];const sandbox={document:{getElementById:node},fetch:async(url,options)=>{assert.equal(url,'/api/confidence');const p=JSON.parse(options.body);requests.push(p);return{ok:true,json:async()=>({enabled:true,value:p.value,})}}};
vm.createContext(sandbox);vm.runInContext(code,sandbox);
(async()=>{
 vm.runInContext('updateConfidence({enabled:true,value:.3,applied_value:.3})',sandbox);
 assert.equal(node('confidence-threshold').disabled,false);assert.match(node('confidence-message').textContent,/已生效/);
 node('confidence-threshold').value='.8';node('confidence-threshold').oninput();
 vm.runInContext('updateConfidence({enabled:true,value:.3,applied_value:.3})',sandbox);
 assert.equal(node('confidence-threshold').value,'.8','Polling must preserve the pending drag');
 await node('confidence-threshold').onchange();assert.equal(requests[0].value,.8);
 assert.match(node('confidence-message').textContent,/等待推理帧/);
 vm.runInContext('updateConfidence({enabled:true,value:.8,applied_value:.8})',sandbox);
 assert.match(node('confidence-message').textContent,/已生效/);
 await node('confidence-reset').onclick();assert.equal(requests[1].value,.3);
 vm.runInContext('updateConfidence({enabled:false,value:.3})',sandbox);
 assert.equal(node('confidence-threshold').disabled,true);assert.equal(node('confidence-reset').disabled,true);
 console.log('Confidence UI drag/polling, apply acknowledgement, reset and disable passed');
})().catch(e=>{console.error(e);process.exitCode=1});
