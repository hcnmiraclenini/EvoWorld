// Quick offline logic test, no browser or dependencies.
const html=require('node:fs').readFileSync(__dirname+'/../reports/explore.html','utf8');
const nodes={};
for(const id of ['version','method','tol','task','lead','summary','scope','out'])
    nodes[id]={value:'全部',addEventListener(){}};
nodes.tol.value='0'; nodes.method.value='Envelope'; nodes.version.value='精简版 Lean';
const doc={getElementById(id){return nodes[id]}};
const draw=new Function('document',html.split('<script>')[1].split('</script>')[0]+';return draw;')(doc);
for(const [key,n,h] of [['Envelope','4 / 9','13 / 30'],['CARNet','8 / 9','29 / 30'],['TStruct','3 / 7','12 / 28']]){
    nodes.method.value=key;draw();
    for(const t of [n,h])if(!nodes.summary.innerHTML.includes('>'+t+'<'))throw Error(t);
}
nodes.method.value='Envelope';
nodes.tol.value='0.0005';draw();
if(!nodes.summary.innerHTML.includes('>12 / 30<'))throw Error('rounding');
nodes.tol.value='0';nodes.task.value='ETTh1'; nodes.lead.value='96';draw();
if(!nodes.out.innerHTML.includes('0.357517')||nodes.out.innerHTML.includes('ETTh2'))throw Error('filter');
for (const name of ['单策略 · 均值优先','高精度存档 · 四项不退','最低 MSE 存档','最低 MAE 记录']){
    nodes.version.value=name; nodes.task.value='全部';nodes.lead.value='全部';draw();
    console.log(name,nodes.summary.innerHTML.match(/<strong>[^<]*/g));
}
console.log('Offline explorer OK');

