'use strict';
const $ = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));
const byId = id => document.getElementById(id);
const esc = v => String(v ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const ico = (k,size=20) => `<svg class="icon" aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24"><use href="/static/icons.svg#${k}"/></svg>`;
const num = (x,d=0) => x.toLocaleString('ru-RU',{minimumFractionDigits:d,maximumFractionDigits:d,useGrouping:true}).replace(/\u00a0/g,'\u202f');
const amount = c => num(c/100,c%100?2:0);
let hidden = localStorage.getItem('private')==='1';
const money = (c,unit='₸') => hidden?'••••••':`${amount(c)} ${unit}`;
const valueOf = p=>money(p.amount,p.source==='paysim'?'CU':'₸');
const pct = p=>num(100*p,Math.abs(p*100-Math.round(p*100))<.00001?0:2)+'%';
const times = new Intl.DateTimeFormat('ru-RU',{timeZone:'Asia/Almaty',day:'numeric',month:'short'});
const hours = new Intl.DateTimeFormat('ru-RU',{timeZone:'Asia/Almaty',hour:'2-digit',minute:'2-digit'});
const shortDate = d=>times.format(new Date(d)).replace('.','');
const dayNum = d=>Math.floor((Date.parse(d)+18000000)/86400000);
const dayLabel = day=>shortDate(day*86400000);
const rowDate=p=>p.source==='paysim'?'Шаг '+p.step:`${shortDate(p.created)}, ${hours.format(new Date(p.created))}`;
const stateNames = {approve:'Выполнено',approved:'Одобрено',review:'На проверке',partial:'Частично',block:'Заблокировано',rejected:'Отклонено'};
const tone = {approve:'green',approved:'green',review:'amber',partial:'amber',block:'red',rejected:'red'};
const stateIcon = {approve:'CircleCheck',approved:'CircleCheck',review:'Clock3',partial:'Timer',block:'ShieldX',rejected:'CircleX'};
const badge = st=>`<span class="badge ${tone[st]}"><i></i>${stateNames[st]}</span>`;
const sourceName = {demo:'Демо-пример',model:'Модель SafeTransfer',paysim:'Архив PaySim'};
const pending = p=>['review','partial'].includes(p.status);
const navItems=[['overview','LayoutGrid','Обзор'],['send','ArrowLeftRight','Переводы'],['history','History','История'],['review','ShieldCheck','Проверки']];
const dialog=$('#dialog');
let data, statusApi, wallet=[], archive=[], lookup, today, section='overview', period=7, mode='sum', selected='wallet';
let filters={query:'',result:'all',date:0,level:'all',source:'all',page:0};
let reviewTab='pending',reviewPage=0, reviewSearch='',sending=false, draft, noticeId, currentModal, revision=0;
const level = p=>['review','partial'].includes(p.initial)?'mid':p.initial==='block'?'high':'low';
const riskNames={low:'Низкий',mid:'Средний',high:'Высокий'};
const levelColors={low:'green',mid:'amber',high:'red'};
const sourceOf = ()=>selected==='wallet'?wallet:archive;
const getPage = ()=>navItems.some(n=>n[0]===location.hash.slice(1))?location.hash.slice(1):'overview';
async function api(path,payload) {
  const config=payload===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Demo':'safetransfer'},body:JSON.stringify(payload)};
  const result=await fetch('/api/'+path,{cache:'no-store',...config});
  let obj;
  try {obj=await result.json()}catch{throw new Error('Сервис недоступен. Обновите страницу.')}
  if(!result.ok)throw new Error(typeof obj.detail==='string'?obj.detail:'Проверьте заполненные поля.');
  return obj;
}
function notify(text,error=false){
 clearTimeout(noticeId);const el=$('#notice');el.className='show'+(error?' error':'');
 el.innerHTML=ico(error?'CircleAlert':'CircleCheck')+esc(text);noticeId=setTimeout(()=>el.className='',4200)
}
function setData(d){
 data=d;wallet=d.payments.filter(p=>p.source!=='paysim');archive=d.payments.filter(p=>p.source==='paysim');
 lookup=new Map(d.payments.map(p=>[p.id,p]));today=dayNum(d.clock);
}
async function sync(){
 const rev=++revision;
 const [next,st]=await Promise.all([api('state'),api('health').catch(()=>({online:false}))]);
 if(revision!==rev)return;setData(next);statusApi=st;header()
}
const within = (days,shift=0)=>wallet.filter(p=>{let age=today-dayNum(p.created);return age>=shift && age<days+shift});
function header(){
 const unread=data.events.filter(e=>!e.seen).length, count=wallet.filter(pending).length;
 $('#header').innerHTML=`<div class="wrap header-row">
 <a class="brand" href="#overview"><img src="/static/mark.svg" width="34" height="38" alt="">SafeTransfer</a>
 <nav>${navItems.map(([id,icon,label])=>`<a href="#${id}" ${id===section?'aria-current="page"':''}>${ico(icon,18)}${label}${id==='review'&&count?`<b>${count}</b>`:''}</a>`).join('')}</nav>
 <div class="account"><button class="online ${statusApi.online?'':'off'}" data-action="profile"><i></i>${statusApi.online?'API онлайн':'API офлайн'}</button>
 <button class="bell icon-btn" data-action="alerts" aria-label="Уведомления, непрочитанных ${unread}">${ico('Bell',21)}${unread?'<i></i>':''}</button>
 <button class="me" aria-label="Мой демо-счёт" data-action="profile">ДА</button></div></div>`
}
function heading(title, actions='', demo=false){
 return `<div class="heading"><div class="inline"><h1>${title}</h1>${demo?`<button class="demo" data-action="profile">${ico('FlaskConical',14)}Демо-счёт</button>`:''}</div><div class="actions">${actions}</div></div>`
}
const newButton = `<a class="primary" href="#send">${ico('Plus',20)}Новый перевод</a>`;
function options(list,chosen){return list.map(([v,label])=>`<option value="${v}" ${String(v)===String(chosen)?'selected':''}>${label}</option>`).join('')}
function selector(id,name,items,val,icon=''){
 return `<label class="selector">${icon?ico(icon,17):''}<select id="${id}" aria-label="${name}">${options(items,val)}</select>${ico('ChevronDown',15)}</label>`
}
const dateChoices=[[7,'7 дней'],[14,'14 дней'],[30,'30 дней']];
function card(){
 return `<section class="card" aria-label="Демо-карта">
 <div class="between"><div class="inline"><span>Доступный баланс</span><button class="see" data-action="hide" aria-label="${hidden?'Показать':'Скрыть'} суммы">${ico(hidden?'EyeOff':'Eye',18)}</button></div><span class="contact">${ico('Wifi',29)}</span></div>
 <div class="balance">${money(data.balance.available)}</div>
 <button class="reserve" data-action="reserve">В резерве  ${money(data.balance.reserved)} ${ico('ChevronRight',15)}</button>
 <div class="cardbottom"><div><div class="digits"><span>••••</span> <span>••••</span> <span>••••</span> 4821</div>
 <div class="holder">DINMUHAMED A.</div></div><div class="circles" aria-hidden="true"></div></div></section>`
}
function avatar(name){
 const words=name.trim().split(/\s+/), initials=words.slice(0,2).map(w=>Array.from(w)[0]).join('').toLocaleUpperCase();
 const idx=Array.from(name).reduce((a,b)=>a+b.charCodeAt(0),0)%6;
 return `<span class="avatar av${idx}">${esc(initials)}</span>`
}
const groups = [['all','Всего операций','ArrowLeftRight','purple'],['green','Выполнено','CircleCheck','green'],['amber','На проверке','Clock3','amber'],['red','Заблокировано','ShieldX','red']];
function filterStatus(p,key){return key==='all'||key===p.status||key===tone[p.status]&&key!=='red'||(key==='red'&&p.status==='block')}
function bucket(rows,days,offset=0,field='count'){
 const arr=Array(days).fill(0);
 for(let p of rows){
  const i=days-1-(today-dayNum(p.created)-offset);
  if(i>=0&&i<days)arr[i]+=field==='count'?1:p.amount/100;
 }
 return arr
}
function curve(vals,start,end,height,top,ceiling) {
 const gap=(end-start)/(vals.length-1), pts=vals.map((v,i)=>[start+i*gap,top+height*(1-v/ceiling)]);
 let d=`M${pts[0].join(' ')}`
 for(let i=1;i<pts.length;i++){
  const [x,y]=pts[i-1],[u,v]=pts[i];d+=` C${x+gap*.44} ${y} ${u-gap*.44} ${v} ${u} ${v}`;
 }
 return {d,pts}
}
function sparkline(arr,id){
 const line=curve(arr,1,88,26,4,Math.max(1,...arr));
 return `<svg class="spark" viewBox="0 0 90 36" aria-hidden="true"><defs><linearGradient id="${id}" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".23"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs><path d="${line.d} L88 36H1Z" fill="url(#${id})"/><path d="${line.d}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>`
}
function stats(rows){
 return `<div class="stats">${groups.map(([key,title,icon,color])=>{
  const own=rows.filter(p=>filterStatus(p,key));
  return `<button class="panel stat ${color}" data-action="kpi" data-key="${key}"><span class="statIcon">${ico(icon,21)}</span><span class="statText"><span>${title}</span><strong>${own.length}</strong></span>${sparkline(bucket(own,period),'spark'+key)}</button>`
 }).join('')}</div>`
}
function chartCard(){
 return `<section class="panel activity"><div class="between"><h2>Динамика переводов</h2><div class="switch">
 <button data-action="chart" data-key="sum" class="${mode==='sum'?'chosen':''}">Сумма</button><button data-action="chart" data-key="count" class="${mode==='count'?'chosen':''}">Количество</button></div></div>
 <div class="legend"><span><b></b>${dayLabel(today-period+1)} – ${dayLabel(today)}</span><span><b></b>${dayLabel(today-2*period+1)} – ${dayLabel(today-period)}</span></div>
 <div id="chart" aria-label="Заявки на перевод по дням, включая заблокированные"></div></section>`
}
function drawChart(){
 const host=$('#chart');if(!host)return;
 const width=host.clientWidth,h=host.clientHeight;if(width<10||h<30)return;
 const a=bucket(wallet,period,0,mode), b=bucket(wallet,period,period,mode);
 const high=Math.max(1,...a,...b),unit=10**Math.floor(Math.log10(high/4));
 const step=Math.max(mode==='count'?1:0,([1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*unit>=high/4)||10)*unit);
 const max=step*4, x=mode==='sum'?(width<430?44:65):24,right=width-18,y=9,base=h-25;
 const path=curve(a,x,right,base-y,y,max),prior=curve(b,x,right,base-y,y,max);
 const tick=v=>mode==='count'?num(v,Number.isInteger(v)?0:1):hidden?'•••':v>=1e6?num(+((v/1e6).toFixed(2)),v%1e6?2:0)+' млн':v===0?'0':num(v/1000,v%1000?1:0)+(width<430?'к':' тыс.');
 let html=`<svg width="100%" height="100%" aria-hidden="true"><defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#956bff" stop-opacity=".37"/><stop offset="1" stop-color="#956bff" stop-opacity=".015"/></linearGradient></defs>`;
 for(let i=0;i<5;i++){
  const yy=base-i*(base-y)/4;
  html+=`<path d="M${x} ${yy}H${right}" class="gridline"/><text x="${x-10}" y="${yy+4}" text-anchor="end">${tick(i*step)}</text>`
 }
 const labelCount=Math.min(period,Math.max(3,Math.floor((right-x)/62)+1));
 for(let i=0;i<labelCount;i++){
  const j=Math.round(i*(period-1)/(labelCount-1));
  html+=`<text x="${path.pts[j][0]}" y="${h-3}" text-anchor="middle">${dayLabel(today-period+1+j)}</text>`
 }
 html+=`<path fill="url(#fill)" d="${path.d}V${base}H${x}Z"/><path class="previous" d="${prior.d}"/><path class="current" d="${path.d}"/>${path.pts.map(([u,v],i)=>`<circle cx="${u}" cy="${v}" r="${period===7||i===period-1?4:2}" class="point"/>`).join('')}</svg>`;
 const fmt=v=>mode==='count'?v+' оп.':money(Math.round(v*100));
 host.innerHTML=html+path.pts.map(([u,v],i)=>`<button class="hit" data-i="${i}" aria-label="${dayLabel(today-period+1+i)}, ${fmt(a[i])}" style="left:${u}px;width:${Math.min((right-x)/(period-1),Math.max(28,Math.min(u,width-u)*2))}px;--y:${v}px"></button>`).join('')+'<div class="tip" hidden></div>';
 const tip=host.querySelector('.tip');
 const hover=i=>{tip.style.left=Math.min(width-176,Math.max(0,path.pts[i][0]-84))+'px';
 tip.innerHTML=`<span>${dayLabel(today-period+1+i)} <b>${fmt(a[i])}</b></span><span>${dayLabel(today-period*2+1+i)} <b>${fmt(b[i])}</b></span>`;tip.hidden=false};
 host.querySelectorAll('button.hit').forEach((btn,i)=>{
  btn.onpointerenter=btn.onfocus=btn.onclick=()=>hover(i);btn.onblur=()=>tip.hidden=true;
 });
 host.onpointerleave=()=>tip.hidden=true;
}

function breakdown(rows){
 let offset=0, arcs='',legend='';
 for(const [key,label] of Object.entries(riskNames)){
  const count=rows.filter(p=>level(p)===key).length,portion=count*100/Math.max(1,rows.length);
  if(count)arcs+=`<circle cx="84" cy="84" r="69" pathLength="100" fill="none" stroke="currentColor" stroke-width="17" stroke-dasharray="${Math.max(.15,portion-(portion<100?.68:0))} 100" stroke-dashoffset="${-offset}" class="${levelColors[key]}" data-action="level" data-key="${key}"><title>${label} риск · ${count}</title></circle>`;
  offset+=portion;
  legend+=`<button class="riskline ${levelColors[key]}" data-action="level" data-key="${key}" data-count="${count}"><i></i>${label}<b>${count}</b><small>${num(portion,1)}%</small></button>`
 }
 return `<section class="panel risks"><div class="between"><h2>Уровень риска</h2><button data-action="riskinfo" class="icon-btn" aria-label="Как считается риск">${ico('Info',17)}</button></div>
 <div class="donutWrap"><div class="donut"><svg viewBox="0 0 168 168"><circle cx="84" cy="84" r="69" fill="none" stroke="#272933" stroke-width="17"/>${arcs}</svg>
 <div><strong>${rows.length}</strong><span>операций</span></div></div>
 <div class="risklist">${legend}</div></div></section>`
}
function rowsHTML(rows,compact=false){
 if(!rows.length)return `<div class="empty">${ico('ClipboardCheck',34)}<b>Нет операций</b><span>Здесь появятся подходящие переводы.</span></div>`;
 return `<div class="rows ${compact?'compact':''}"><div class="row heads"><span>Получатель</span><span>Дата</span><span>Сумма</span>${compact?'':'<span>Риск</span>'}<span>Статус</span><span></span></div>
 ${rows.map(p=>`<button class="row entry" data-action="details" data-key="${esc(p.id)}"><span class="person">${avatar(p.recipient)}<span><b>${esc(p.recipient)}</b><small>${p.source==='paysim'?esc(p.id):p.kind==='CASH_OUT'?'Снятие наличных':'Перевод'}<span class="mobile-date"> · ${rowDate(p)}</span></small></span></span>
 <span class="stamp">${rowDate(p)}</span><b class="amt">${valueOf(p)}</b>${compact?'':`<span class="prob ${levelColors[level(p)]}">${pct(p.probability)}</span>`}
 <span class="state">${badge(p.status)}</span>${ico('ChevronRight',16)}</button>`).join('')}</div>`
}
function overview(){
 const rows=within(period);
 return heading('Обзор счёта',selector('period','Период',dateChoices,period,'CalendarDays')+newButton,true)+
 `<div class="hero">${card()}${chartCard()}</div>${stats(rows)}
 <div class="bottom"><section class="panel latest"><div class="between"><h2>Последние операции</h2><a href="#history" class="textlink">Вся история ${ico('ArrowRight',16)}</a></div>${rowsHTML(rows.slice(0,5),true)}</section>${breakdown(rows)}</div>`
}
const searchBox = (id,query)=>`<label class="search">${ico('Search',18)}<input type="search" id="${id}" placeholder="Получатель или номер операции" aria-label="Поиск по получателю или номеру" value="${esc(query)}"></label>`;
function match(p,query){
 return [p.recipient,p.id,p.sender||''].some(x=>x.toLowerCase().includes(query.trim().toLowerCase()));
}
function filtered(){
 return (filters.date?within(filters.date):wallet).filter(p=>match(p,filters.query)&&filterStatus(p,filters.result)&&
 (filters.level==='all'||level(p)===filters.level)&&(filters.source==='all'||p.source===filters.source))
}
function historyPage(){
 return heading('История переводов',`<button class="secondary" data-action="csv">${ico('Download',17)}Скачать CSV</button>`+newButton)+
 `<section class="panel listpanel"><div class="tools">${searchBox('query',filters.query)}
 ${selector('date','Период',[[0,'За всё время'],...dateChoices],filters.date,'CalendarDays')}
 ${selector('result','Решение',[['all','Все статусы'],['green','Выполненные'],['amber','На проверке'],['block','Заблокированные'],['approved','Одобрил аналитик'],['rejected','Отклонённые']],filters.result)}
 ${selector('level','Риск',[['all','Любой риск'],['low','Низкий'],['mid','Средний'],['high','Высокий']],filters.level)}
 ${selector('source','Источник',[['all','Все операции'],['model','Мои переводы'],['demo','Демо-примеры']],filters.source)}
 <button class="icon-btn" data-action="reset" aria-label="Сбросить фильтры" title="Сбросить фильтры">${ico('RefreshCw',18)}</button></div>
 <div id="list"></div></section>`
}
function reviewPageHTML(){
 const items=sourceOf(), open=items.filter(pending).length;
 return heading('Проверка операций',`<div class="switch large">${[['wallet','Демо-счёт'],['paysim','Архив PaySim']].map(([key,v])=>`<button data-action="source" data-key="${key}" class="${selected===key?'chosen':''}">${v}</button>`).join('')}</div>`)+
 `<div class="guide">${ico('ShieldCheck',22)}<span>${selected==='wallet'?'Выберите перевод, изучите причины и примите решение. До проверки сумма остаётся в резерве.':'Здесь собраны примеры из тестового периода PaySim. Решения сохраняются отдельно и не меняют баланс демо-счёта.'}</span></div>
 <section class="panel listpanel"><div class="tools rev"><div class="subtabs">
 ${[['pending','Ожидают',open],['done','Рассмотрены',items.filter(p=>p.resolved).length],['blocked','Блокировки',items.filter(p=>p.status==='block').length]].map(([k,v,n])=>`<button data-action="tab" class="${reviewTab===k?'active':''}" data-key="${k}">${v}<b>${n}</b></button>`).join('')}</div>
 ${searchBox('reviewSearch',reviewSearch)}</div><div id="list"></div></section>`
}
function list(){
 const review=section==='review';
 const rows=review?sourceOf().filter(p=>match(p,reviewSearch)&&(reviewTab==='pending'?pending(p):reviewTab==='done'?p.resolved:p.status==='block')):filtered();
 const total=Math.max(Math.ceil(rows.length/10),1),page=Math.min(total-1,review?reviewPage:filters.page);
 if(review)reviewPage=page;else filters.page=page;
 $('#list').innerHTML=rowsHTML(rows.slice(page*10,page*10+10))+`<div class="pages between"><span>Операций: ${rows.length}</span><div class="inline"><button class="icon-btn" data-action="page" data-key="-1" aria-label="Предыдущая страница" ${page===0?'disabled':''}>${ico('ChevronLeft',17)}</button>${page+1} из ${total}<button class="icon-btn" data-action="page" data-key="1" aria-label="Следующая страница" ${page>=total-1?'disabled':''}>${ico('ChevronRight',17)}</button></div></div>`
}
function exportHistory(){
 const rows=filtered();
 if(!rows.length||hidden)return notify(hidden?'Покажите суммы перед экспортом.':'Нет данных для выгрузки.',true);
 const san=v=>'"'+String(v).replace(/^[\s]*[=+\-@]/,"'$&").replaceAll('"','""')+'"';
 const content=[['ID','Дата','Получатель','Запрошено KZT','Списано KZT','Риск','Статус','Источник','Решено','Комментарий'],
 ...rows.map(p=>[p.id,p.created,p.recipient,p.amount/100,p.sent/100,p.probability,stateNames[p.status],sourceName[p.source],p.resolved||'',p.comment||''])];
 let link=document.createElement('a');link.download='SafeTransfer.csv';link.href=URL.createObjectURL(new Blob(['\uFEFF'+content.map(row=>row.map(san).join(';')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1500)
}
function transfer(){
 const contacts=['Айдана К.','Тимур А.','Алина М.','Данияр С.'];
 return heading('Новый перевод',`<a class="textlink" href="#history">История переводов ${ico('ArrowRight',17)}</a>`,true)+
 `<div class="transfer"><div class="stack">${card()}
 <section class="panel presets"><h2>Сценарии для проверки</h2>
 ${[['UserRound','Знакомому','15 000 ₸ днём'],['Clock3','Новому получателю','70 000 ₸ днём'],['ShieldAlert','Весь баланс','Ночью в 03:00']].map(([ic,n,t],i)=>`<button data-action="preset" data-key="${i}"><span class="statIcon ${['green','amber','red'][i]}">${ico(ic)}</span><span>${n}<small>${t}</small></span>${ico('ChevronRight',17)}</button>`).join('')}
 <p class="sub">Решение зависит от суммы, баланса и истории операций.</p></section></div>
 <form class="panel payform" id="pay"><div class="between"><h2>Параметры операции</h2>${ico('ArrowUpRight',22)}</div>
 <div class="switch wide"><button type="button" data-action="kind" class="chosen" data-key="TRANSFER">${ico('Send',17)}Перевод</button><button type="button" data-action="kind" data-key="CASH_OUT">${ico('Banknote',18)}Снятие наличных</button></div>
 <input type="hidden" id="kind" value="TRANSFER">
 <label for="recipient" id="recipientLabel">Получатель</label><input required id="recipient" minlength="2" maxlength="50" autocomplete="off" placeholder="Имя или ID получателя">
 <div class="contacts">${contacts.map(n=>`<button type="button" data-action="contact" data-key="${n}">${avatar(n)}${n}</button>`).join('')}</div>
 <label for="amount">Сумма</label><div class="inputMoney"><input id="amount" inputmode="decimal" autocomplete="off" required placeholder="0"><b>₸</b></div>
 <div class="shortcuts">${[5000,15000,70000,0].map(n=>`<button type="button" data-action="sum" data-key="${n}">${n===0?'Весь баланс':num(n)+' ₸'}</button>`).join('')}</div>
 <div class="timeRow"><label for="step">Время в PaySim <small>Шаг симуляции от 1 до 743</small></label><input type="number" id="step" required min="1" max="743" value="420"><span id="hour">12:00</span></div>
 <div class="balance-note between"><span>После перевода</span><strong id="left">${money(data.balance.available)}</strong></div>
 <p id="feedback" role="alert"></p><button class="primary full" type="submit">Продолжить ${ico('ArrowRight',19)}</button>
 <p class="sub centered">${ico('LockKeyhole',14)}Симуляция без реального списания денег</p></form></div>`
}
function refreshForm(){
 const input=$('#amount').value.replace(/\s/g,'').replace(',','.');
 const cents=/^\d{1,10}(\.\d{1,2})?$/.test(input)?Math.round(Number(input)*100):0;
 const available=data.balance.available;
 $('#left').textContent=available>=cents?money(available-cents):'Недостаточно средств';
 $('#hour').textContent=String(Number($('#step').value)%24).padStart(2,'0')+':00';
 $('#feedback').textContent=cents>available?'Сумма превышает доступный баланс.':'';
 return cents
}
function setKind(type){
 $('#kind').value=type;
 all('[data-action="kind"]').forEach(b=>b.classList.toggle('chosen',b.dataset.key===type));
 $('#recipientLabel').textContent=type==='TRANSFER'?'Получатель':'Пункт выдачи';
 $('.contacts').hidden=type!=='TRANSFER';const el=$('#recipient');el.placeholder=type==='TRANSFER'?'Имя или ID получателя':'Название или ID банкомата';
 if(type==='CASH_OUT')el.value='Банкомат № 24';else if(el.value==='Банкомат № 24')el.value=''
}
function prepare(){
 const cents=refreshForm(), recipient=$('#recipient').value.trim();
 if(!statusApi.online)return $('#feedback').textContent='Нет подключения к модели. Проверьте API и обновите страницу.';
 if(recipient.length<2)return $('#feedback').textContent='Введите получателя.';
 if(!cents)return $('#feedback').textContent='Введите сумму больше нуля, до двух знаков после запятой.';
 if(cents>data.balance.available)return;
 const args={amount:cents,recipient,step:Number($('#step').value),kind:$('#kind').value};
 const fingerprint=JSON.stringify(args);
 if(!draft||draft.fingerprint!==fingerprint)draft={fingerprint,params:{...args,key:crypto.randomUUID()}};
 modal('Подтвердите операцию',`<div class="confirm">${avatar(recipient)}<h3>${esc(recipient)}</h3><strong>${money(cents)}</strong></div>
 ${field('Операция',args.kind==='TRANSFER'?'Перевод':'Снятие наличных')}${field('Шаг PaySim',args.step+' · '+$('#hour').textContent)}
 <p class="sub">Модель оценит риск и определит, можно ли провести учебную операцию. Реальные деньги не используются.</p>
 <div id="failure" role="alert"></div><div class="modalButtons"><button class="secondary" data-action="close">Назад</button><button class="primary" data-action="confirm">${ico('Send',17)}Подтвердить</button></div>`,'confirm')
}

function modal(title,body,id){
 currentModal=id;
 dialog.innerHTML=`<div class="modalTop between"><h2 id="dialogTitle">${title}</h2><button data-action="close" class="icon-btn" aria-label="Закрыть">${ico('X',21)}</button></div><div class="modalInner">${body}</div>`;
 if(!dialog.open)dialog.showModal();
 dialog.scrollTop=0;
}
const field=(a,b)=>`<div class="field between"><span>${a}</span><strong>${b}</strong></div>`;
function translate(s){
 let map={
  "transfer empties the sender's balance exactly":"Сумма равна всему балансу",
  'receiver has never received money before':'Получатель раньше не принимал переводы',
  'transaction type is TRANSFER':'Перевод на другой счёт',
  'transaction type is CASH_OUT':'Снятие наличных',
  'first transaction we see from this sender':'Первая операция отправителя',
  'known sender':'Знакомый отправитель',
  'amount is larger than the recorded balance':'Сумма выше указанного баланса',
  'sender balance before the transfer is zero':'До операции баланс был нулевым'
 };
 return esc(map[s]||s.replace(/^made at /,'Время операции ').replace(/^large amount: /,'Крупная сумма · ').replace(/^sends (.+)% of the balance$/,'Перевод $1% баланса').replace(/^receiver got money from (\d+) senders in the last 24 h \((\d+) in total\)$/,'Отправителей за сутки — $1, всего поступлений — $2'))
}
function plotRisk(p){
 if(!p.curve||!p.curve.length)return '';
 const lines=p.curve.map((c,i)=>`${i*400/(p.curve.length-1)},${94-c.fraud_probability*86}`).join(' ');
 return `<details class="limit"><summary>Smart Limit · как меняется риск</summary>
 <p class="sub">Меняем сумму выдачи. Доля запрошенного баланса сохраняется.</p>
 <svg viewBox="-5 0 410 105" width="100%" height="106" aria-hidden="true"><path d="M0 8H400M0 51H400M0 94H400" class="gridline"/><polyline points="${lines}" class="current"/><circle id="markRisk" cx="400" cy="${94-p.curve.at(-1).fraud_probability*86}" r="5" class="point"/></svg>
 <input type="range" aria-label="Сумма выдачи" min="0" max="${p.curve.length-1}" id="release" value="${p.curve.length-1}">
 <div class="between"><b id="hypAmount">${money(p.amount)}</b><span id="hypRisk">Риск ${pct(p.curve.at(-1).fraud_probability)}</span></div>
 <p class="sub">Порог одобрения ${num(p.thresholds.t_low*100,5)}%. Верхний порог ${pct(p.thresholds.t_high)}.</p></details>`
}
function details(pid,showDecision=false){
 const p=lookup.get(pid);if(!p)return;
 const unit=p.source==='paysim'?'CU':'₸';
 const desc={approve:'Перевод выполнен. Средства списаны с демо-счёта.',block:'Операция остановлена. Деньги остались на счёте.',review:'Сумма зарезервирована до решения аналитика.',partial:'Часть суммы отправлена. Остаток зарезервирован до решения аналитика.',approved:'Аналитик одобрил операцию. Сумма списана.',rejected:p.sent?'Аналитик отклонил остаток. Частичная выплата сохранена.':'Аналитик отклонил операцию. Резерв снят.'};
 const canReview=pending(p)&&(section==='review'||showDecision);
 modal(canReview?'Решение аналитика':'Детали операции',`<div class="detail-head"><div class="person">${avatar(p.recipient)}<span><b>${esc(p.recipient)}</b><small>${esc(p.id)} · ${rowDate(p)}</small></span></div>${badge(p.status)}</div>
 <div class="bigMoney">${valueOf(p)}</div>
 <p class="lead">${p.source==='paysim'?'Учебное решение по архивной записи. Баланс демо-счёта не меняется.':desc[p.status]}</p>
 ${field('Источник',sourceName[p.source])}
 ${p.sender?field('Отправитель',esc(p.sender)):''}
 ${field('Операция',p.kind==='TRANSFER'?'Перевод':'Снятие наличных')}
 ${field('Исходный риск',`<span class="${levelColors[level(p)]}">${pct(p.probability)} · ${riskNames[level(p)]}</span>`)}
 ${p.before!=null?field('Баланс перед запросом',money(p.before,unit)):''}
 ${p.source==='model'?field('Шаг симуляции',p.step):''}
 ${p.source!=='paysim'?field('Списано',money(p.sent))+field('В резерве',money(pending(p)?p.amount-p.sent:0)):''}
 ${p.reasons.length?`<div class="reasons"><h3>${p.source==='demo'?'Условия примера':'Причины решения · SHAP'}</h3>${p.reasons.map(r=>`<div class="reason">${ico('ShieldAlert',16)}<span>${translate(r.text)}</span>${r.impact!=null?`<b>+${num(r.impact,2)}</b>`:''}</div>`).join('')}${p.source==='model'?'<small>Вклад в оценку до калибровки, в логарифме отношения шансов.</small>':''}</div>`:''}
 ${plotRisk(p)}
 ${p.resolved?`<div class="resolved"><h3>Решение аналитика</h3><small>${shortDate(p.resolved)} · ${hours.format(new Date(p.resolved))} · ${stateNames[p.status]}</small><p>${esc(p.comment)}</p></div>`:''}
 ${canReview?`<label class="comment">Комментарий аналитика<textarea maxlength="280" placeholder="Причина решения (необязательно)" id="comment"></textarea></label><div id="failure" role="alert"></div>
 <div class="modalButtons"><button class="danger" data-action="reject" data-key="${esc(pid)}">${ico('X',17)}Отклонить</button><button class="accept" data-action="approve" data-key="${esc(pid)}">${ico('Check',18)}Одобрить</button></div>`:
 pending(p)?`<button class="primary full" data-action="analyse" data-key="${esc(pid)}">${ico('ShieldCheck',18)}Проверить как аналитик</button>`:
 '<button class="secondary full" data-action="close">Закрыть</button>'}`,pid);
 const input=$('#release');
 if(input)input.oninput=()=>{
  const i=+input.value, v=p.curve[i];
  $('#hypAmount').textContent=money(Math.round(v.amount*100));
  $('#hypRisk').textContent='Риск '+pct(v.fraud_probability);
  $('#markRisk').setAttribute('cx',400*i/(p.curve.length-1));
  $('#markRisk').setAttribute('cy',94-v.fraud_probability*86)
 };
}
function alerts(){
 const titles={block:'Подозрительная операция заблокирована',review:'Перевод ожидает проверки',partial:'Часть суммы удержана',approved:'Аналитик одобрил перевод',rejected:'Аналитик отклонил перевод'};
 modal('Уведомления',`<div class="between"><p class="sub">Новых: ${data.events.filter(e=>!e.seen).length}</p><button class="textlink" data-action="seen">${ico('CheckCheck',16)}Прочитать все</button></div>
 ${data.events.map(e=>{const p=lookup.get(e.payment);return `<button class="message ${e.seen?'':'unread'}" data-action="alert" data-key="${e.id}"><span class="statIcon ${tone[e.action]}">${ico(stateIcon[e.action],19)}</span><span><b>${titles[e.action]}</b><span>${esc(p.recipient)} · ${valueOf(p)}</span><small>${shortDate(e.created)}, ${hours.format(new Date(e.created))} · ${sourceName[p.source]}</small></span></button>`}).join('')||'<p>Уведомлений пока нет.</p>'}`,'alerts')
}
function info(){
 modal('Демо-счёт',`<div class="detail-head"><div class="person"><span class="me">ДА</span><span><b>Динмухамед А.</b><small>Демо-карта •• 4821</small></span></div></div>
 ${field('Баланс',money(data.balance.total))}${field('В резерве',money(data.balance.reserved))}${field('Доступно',money(data.balance.available))}
 ${field('SafeTransfer API',statusApi.online?'Онлайн':'Недоступен')}${field('История PaySim',statusApi.features?'Подключена':'Не подключена')}
 <p class="sub">Стартовая история и остаток смоделированы. Новые запросы оценивает LightGBM через FastAPI. Для демонстрации одна условная единица PaySim отображается как один тенге. Все суммы виртуальные.</p>
 <p class="sub">Локальный учебный режим. Роли клиента и аналитика доступны в одном интерфейсе. Используйте только вымышленные данные.</p>
 <div class="between"><a class="textlink" target="_blank" rel="noopener" href="http://127.0.0.1:8000/docs">FastAPI ${ico('ArrowUpRight',15)}</a><a class="textlink" target="_blank" rel="noopener" href="http://127.0.0.1:8501/">Streamlit ${ico('ArrowUpRight',15)}</a></div>`,'profile')
}
async function execute(task){
 if(sending)return;
 sending=true;const btns=dialog.querySelectorAll('button');btns.forEach(b=>b.disabled=true);
 try{await task()}catch(err){
  if($('#failure'))$('#failure').textContent=err.message;
  else notify(err.message,true)
 }finally{sending=false;btns.forEach(b=>b.disabled=false)}
}
async function mutate(path,body){
 const result=await api(path,body);
 await sync();dialog.close();render();
 return result
}
function historyFilter(params){
 filters={query:'',result:'all',date:0,level:'all',source:'all',page:0,...params};
 if(section==='history')render();else location.hash='history'
}
const chartSize=new ResizeObserver(()=>drawChart());
function render(){
 section=getPage();chartSize.disconnect();header();
 $('#content').innerHTML=({overview,history:historyPage,review:reviewPageHTML,send:transfer})[section]();
 if(section==='overview'){
  drawChart();chartSize.observe($('#chart'));
  all('.riskline').forEach(btn=>{
   btn.onmouseenter=btn.onfocus=()=>{$('.donut strong').textContent=btn.dataset.count;$('.donut span').textContent=riskNames[btn.dataset.key]};
   btn.onmouseleave=btn.onblur=()=>{$('.donut strong').textContent=within(period).length;$('.donut span').textContent='операций'};
  })
 }
 if(section==='history'||section==='review')list();
 if(section==='send')$('#pay').onsubmit=e=>{e.preventDefault();prepare()}
}
document.addEventListener('input',e=>{
 const {id,value}=e.target;
 if(id==='query'){filters.query=value;filters.page=0;list()}
 if(id==='reviewSearch'){reviewSearch=value;reviewPage=0;list()}
 if(id==='amount'||id==='step')refreshForm()
});
document.addEventListener('change',e=>{
 const {id,value}=e.target;
 if(id==='period'){period=Number(value);render()}
 if(section==='history'&&['result','date','level','source'].includes(id)){
  filters[id]=id==='date'?+value:value;filters.page=0;list()
 }
});
dialog.addEventListener('cancel',e=>{if(sending)e.preventDefault()});
dialog.addEventListener('click',e=>{if(e.target===dialog&&!sending){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}});
document.addEventListener('click',async e=>{
 const action=e.target.closest('[data-action]');
 if(!action||sending)return;
 const {action:a,key:k}=action.dataset;
 try{
 switch(a){
  case 'retry':return init();
  case 'profile':return info();
  case 'riskinfo':return modal('Уровень риска','<p class="lead">Диаграмма группирует заявки по исходному решению. Низкий риск соответствует одобрению, средний — ручной проверке, высокий — блокировке или частичной выдаче.</p><p class="sub">Решение аналитика меняет статус операции. Исходная оценка сохраняется. Стартовая история содержит учебные примеры, новые оценки поступают от модели.</p><button class="primary full" data-action="close">Понятно</button>','riskinfo');
  case 'alerts':return alerts();
  case 'seen':if(data.events.length){await api('seen/'+data.events[0].id,{});await sync();alerts()}break;
  case 'alert':{
   const ev=data.events.find(e=>e.id===Number(k));
   if(!ev.seen){await api('read/'+ev.id,{});ev.seen=true;header()}
   return details(ev.payment)
  }
  case 'close':return dialog.close();
  case 'hide':{
   hidden=!hidden;localStorage.setItem('private',hidden?'1':'0');
   if(section==='send'){$('.card').outerHTML=card();refreshForm()}else render();break
  }
  case 'reserve':return historyFilter({result:'amber'});
  case 'chart':mode=k;return render();
  case 'kpi':return historyFilter({result:k,date:period});
  case 'level':return historyFilter({level:k,date:period});
  case 'details':return details(k);
  case 'analyse':return details(k,true);
  case 'reset':return historyFilter({});
  case 'csv':return exportHistory();
  case 'source':selected=k;reviewTab='pending';reviewPage=0;reviewSearch='';return render();
  case 'tab':reviewTab=k;reviewPage=0;reviewSearch='';return render();
  case 'page':if(section==='review')reviewPage+=Number(k);else filters.page+=Number(k);list();window.scrollTo(0,0);break;
  case 'kind':return setKind(k);
  case 'contact':$('#recipient').value=k;$('#amount').focus();break;
  case 'sum':$('#amount').value=Number(k)||data.balance.available/100;refreshForm();break;
  case 'preset':{
   const idx=+k;setKind('TRANSFER');$('#recipient').value=['Айдана К.','Новый клиент','Получатель X'][idx];
   $('#amount').value=[15000,70000,data.balance.available/100][idx];$('#step').value=[420,420,411][idx];refreshForm();$('#amount').focus();break;
  }
  case 'confirm':return execute(async()=>{
   action.textContent='Проверяем…';
   try{
    const result=await mutate('transfers',draft.params);draft=null;
    details(result.id);notify(stateNames[result.status]);
   }finally{action.textContent='Подтвердить'}
  });
  case 'approve':case 'reject':return execute(async()=>{
   const result=await mutate('review/'+encodeURIComponent(k),{choice:a,comment:$('#comment').value});
   notify('Решение сохранено · '+stateNames[result.status]);details(result.id)
  });
 }
 }catch(err){notify(err.message,true)}
});
window.addEventListener('hashchange',()=>{
 if(dialog.open)dialog.close();window.scrollTo(0,0);
 if(data)render()
});
async function init(){
 try{await sync();render()}catch(err){$('#content').innerHTML=`<section class="panel empty"><h2>Не удалось загрузить операции</h2><p>${esc(err.message)}</p><button class="primary" data-action="retry">Повторить</button></section>`}
}
async function poll(){
 if(!data||document.hidden||sending||dialog.open)return;
 const prev=[data.payments.length,data.events[0]?.id,data.events.filter(e=>!e.seen).length].join('/');
 const last=data.events[0]?.id||0;
 try{
  const old=await api('version');
  if(prev===old.version){statusApi=await api('health');header();return}
  await sync();
  if(section==='send'){$('.card').outerHTML=card();refreshForm()}else if(!['query','reviewSearch'].includes(document.activeElement.id))render();else list();
  if((data.events[0]?.id||0)>last)notify('Новое уведомление · '+stateNames[data.events[0].action])
 }catch{statusApi={online:false,features:false};header()}
}
window.addEventListener('focus',poll);setInterval(poll,12000);
init();

