const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('showcase/static/index.html','utf8');
const code = fs.readFileSync('showcase/static/js/preferences.js', 'utf8') + '\n' + html.match(/<script>([\s\S]*?)<\/script>/)[1].split('function updateCamera(state)')[0];
const nodes=new Map();function node(id){if(!nodes.has(id))nodes.set(id,{value:'',disabled:true,textContent:'',classList:{toggle(){}}});return nodes.get(id)}
let requests=[];const sandbox={document:{getElementById:node},fetch:async(url,options)=>{assert.equal(url,'/api/ema');const p=JSON.parse(options.body);requests.push(p);return{ok:true,json:async()=>({enabled:true,strength:p.strength,alpha:1-p.strength/100})}}};
vm.createContext(sandbox);vm.runInContext(code,sandbox);
(async()=>{
 vm.runInContext('updateEMA({enabled:true,strength:50,alpha:.5,applied_alpha:.5})',sandbox);
 assert.equal(node('ema-strength').disabled,false);assert.match(node('ema-message').textContent,/已生效/);
 node('ema-strength').value='80';node('ema-strength').oninput();
 vm.runInContext('updateEMA({enabled:true,strength:50,alpha:.5,applied_alpha:.5})',sandbox);
 assert.equal(node('ema-strength').value,'80','Polling must preserve the pending drag');
 await node('ema-strength').onchange();assert.equal(requests[0].strength,80);
 assert.match(node('ema-message').textContent,/等待推理帧/);
 vm.runInContext('updateEMA({enabled:true,strength:80,alpha:.2,applied_alpha:.2})',sandbox);
 assert.match(node('ema-message').textContent,/已生效/);
 await node('ema-reset').onclick();assert.equal(requests[1].strength,50);
 vm.runInContext('updateEMA({enabled:false,strength:50,alpha:.5})',sandbox);
 assert.equal(node('ema-strength').disabled,true);assert.equal(node('ema-reset').disabled,true);
 console.log('EMA UI drag/polling, apply acknowledgement, reset and disable passed');
})().catch(e=>{console.error(e);process.exitCode=1});
