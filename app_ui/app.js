const views=['home','library','people','events','timeline','imports','settings'];
const labels={home:'Home',library:'Library',people:'People',events:'Events',timeline:'Timeline',imports:'Scan & imports',settings:'Settings'};
const nav=[...document.querySelectorAll('[data-view]')],toast=document.getElementById('toast'),modal=document.getElementById('modal');
let toastTimer;
function notify(text){toast.textContent=text;toast.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>toast.classList.remove('show'),2600)}
function go(view){if(!views.includes(view))return;document.querySelectorAll('.view').forEach(v=>v.classList.toggle('show',v.id===view));nav.forEach(b=>b.classList.toggle('active',b.dataset.view===view));document.getElementById('current').textContent=labels[view];window.scrollTo({top:0,behavior:'smooth'})}
nav.forEach(b=>b.addEventListener('click',()=>go(b.dataset.view)));
document.querySelectorAll('[data-go]').forEach(b=>b.addEventListener('click',()=>go(b.dataset.go)));
function openModal(title,text){document.getElementById('modaltitle').textContent=title;document.getElementById('modaltext').textContent=text;modal.classList.add('open')}
function closeModal(){modal.classList.remove('open')}
document.getElementById('close').addEventListener('click',closeModal);document.getElementById('cancel').addEventListener('click',closeModal);document.getElementById('confirm').addEventListener('click',closeModal);modal.addEventListener('click',e=>{if(e.target===modal)closeModal()});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeModal();if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();document.getElementById('search').focus()}});
document.getElementById('search').addEventListener('input',e=>{const q=e.target.value.trim().toLowerCase();if(q.length>1){go('library');document.querySelectorAll('#library .tile').forEach(c=>c.style.display=c.innerText.toLowerCase().includes(q)?'':'none')}else document.querySelectorAll('#library .tile').forEach(c=>c.style.display='')});
document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===b));const f=b.dataset.filter;document.querySelectorAll('#library .tile').forEach(c=>{c.style.display=(f==='all'||f==='photos')?'':f==='videos'?'none':c.querySelector('.favorite')?.classList.contains('fav')?'':'none'});if(f==='videos')notify('No demo videos in this prototype.')}));
document.querySelectorAll('.favorite').forEach(b=>b.addEventListener('click',e=>{e.stopPropagation();b.classList.toggle('fav');b.textContent=b.classList.contains('fav')?'♥':'♡';notify('Favorite changed in this prototype only.')}));
document.querySelectorAll('[data-photo]').forEach(b=>b.addEventListener('click',()=>openModal(b.dataset.photo,'This is illustrative demo imagery. The photo viewer will display your real local media after the Python bridge is connected.')));
document.getElementById('addperson').addEventListener('click',()=>openModal('Add a person','The person editor will connect to your local PersonRegistry later. This prototype does not save names.'));
document.getElementById('review').addEventListener('click',()=>openModal('Review face group','Face review will show detected crops, similarity suggestions, and controls to confirm or separate a person.'));
document.getElementById('createevent').addEventListener('click',()=>openModal('Create an event','Event grouping is planned for a later milestone.'));
document.getElementById('startscan').addEventListener('click',()=>openModal('Python bridge required','This UI is separate from the current scanner. The next integration step will expose a safe local function to start a scan and return real counts.'));
document.getElementById('changefolder').addEventListener('click',()=>openModal('Choose a media folder','Folder selection will be implemented through the desktop Python bridge. This page does not access your filesystem.'));
document.getElementById('local').addEventListener('click',()=>notify('Local-first prototype · no photo uploads from this UI.'));
document.querySelectorAll('.reviewbtn').forEach(b=>b.addEventListener('click',()=>openModal('Review suggestion','This is a demo review item. Real face-match review will be wired to the registry later.')));
document.querySelectorAll('.settingnav button').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.settingnav button').forEach(x=>x.classList.toggle('selected',x===b));notify(b.textContent+' settings will be available as Medo grows.')}));
