const form=document.querySelector('#chat-form');
const log=document.querySelector('#chat-log');
const field=document.querySelector('#chat-input');
function addMessage(text,role){const item=document.createElement('div');item.className=`chat-message ${role}`;item.textContent=text;log.appendChild(item);log.scrollTop=log.scrollHeight;return item}
async function sendQuestion(text){if(!text.trim())return;addMessage(text,'user');field.value='';field.disabled=true;const pending=addMessage(window.FIELDWISE_LANG==='kn'?'ಉತ್ತರ ಹುಡುಕಲಾಗುತ್ತಿದೆ…':'Thinking…','assistant');try{const body=new URLSearchParams({message:text,lang:window.FIELDWISE_LANG});const response=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body});const data=await response.json();pending.textContent=data.reply||'Could not get a response.'}catch(_){pending.textContent=window.FIELDWISE_LANG==='kn'?'ಸಂಪರ್ಕ ಸಮಸ್ಯೆ. ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.':'Connection issue. Please try again.'}finally{field.disabled=false;field.focus()}}
form.addEventListener('submit',event=>{event.preventDefault();sendQuestion(field.value)});
document.querySelectorAll('.quick-questions button').forEach(button=>button.addEventListener('click',()=>sendQuestion(button.textContent)));
