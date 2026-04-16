import os, json, re
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
import google.generativeai as genai
import concurrent.futures

# ── Configure Gemini ──────────────────────────────────────
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_KEY)

MODELS_TO_TRY = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite-001",
    "gemini-2.5-flash",
    "gemini-pro",
]

gemini = None
for model_name in MODELS_TO_TRY:
    try:
        m = genai.GenerativeModel(
            model_name,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 1500,
                "top_p": 0.8,
            }
        )
        test = m.generate_content("Reply with one word: OK")
        if test.text:
            gemini = m
            print(f"✅ Using model: {model_name}")
            break
    except Exception as e:
        print(f"❌ {model_name} failed: {str(e)[:60]}")

if not gemini:
    print("❌ No working Gemini model found. Check GEMINI_API_KEY.")

# ── System Prompt ─────────────────────────────────────────
SYS_PROMPT = """You are a fake news detector. Analyze the content and reply ONLY with valid JSON.

Return exactly this structure:
{
  "verdict": "FAKE",
  "verdictSub": "One sentence summary here",
  "confidence": 85,
  "signals": [
    {"name": "Signal Name", "value": "Detail here", "ok": false, "warn": true},
    {"name": "Signal Name", "value": "Detail here", "ok": false, "warn": true},
    {"name": "Signal Name", "value": "Detail here", "ok": true, "warn": false},
    {"name": "Signal Name", "value": "Detail here", "ok": false, "warn": true}
  ],
  "analysis": "Two sentence analysis here.",
  "flags": [{"severity": "HIGH", "text": "Reason here"}],
  "sources": ["source1", "source2"]
}

Rules:
- verdict must be one of: FAKE, MISLEADING, UNVERIFIED, LIKELY TRUE, TRUE
- confidence must be a number between 0 and 100
- signals must have at least 4 items
- flags must have at least 1 item
- Start your response with the character { and end with }
- No markdown, no code fences, no extra text before or after the JSON"""

# ── HTML Page ─────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fake News Detector</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;700;800&family=Inter:wght@300;400;500&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:#f4f3ff;min-height:100vh;padding:20px}
.wrap{max-width:860px;margin:0 auto}
.hero{border-radius:16px;background:linear-gradient(135deg,#7F77DD 0%,#D4537E 50%,#D85A30 100%);padding:1.5rem;margin-bottom:1.25rem;position:relative;overflow:hidden}
.hero::before{content:'';position:absolute;top:-30px;right:-30px;width:120px;height:120px;border-radius:50%;background:rgba(255,255,255,0.08)}
.hero-top{display:flex;align-items:center;gap:12px;margin-bottom:10px}
.hero-badge{background:rgba(255,255,255,0.18);border:1px solid rgba(255,255,255,0.3);border-radius:8px;width:40px;height:40px;display:flex;align-items:center;justify-content:center}
.hero-name{font-family:'Syne',sans-serif;font-size:18px;font-weight:800;color:#fff}
.hero-desc{font-size:12px;color:rgba(255,255,255,0.7);margin-top:1px}
.live-chip{margin-left:auto;background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.25);border-radius:20px;padding:4px 10px;font-size:11px;color:#fff;display:flex;align-items:center;gap:5px}
.live-dot{width:6px;height:6px;border-radius:50%;background:#A8F5C8;animation:blink 1.4s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0.3}}
.stats-row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.stat-pill{background:rgba(255,255,255,0.12);border:1px solid rgba(255,255,255,0.2);border-radius:10px;padding:8px 10px;text-align:center}
.stat-num{font-family:'Syne',sans-serif;font-size:16px;font-weight:700;color:#fff}
.stat-lbl{font-size:10px;color:rgba(255,255,255,0.65);margin-top:1px}
.tabs{display:flex;gap:6px;margin-bottom:1rem;flex-wrap:wrap}
.tab{padding:7px 14px;border-radius:20px;font-size:12px;font-weight:500;border:1.5px solid #D3D1C7;cursor:pointer;background:#fff;color:#5F5E5A;transition:all 0.18s;font-family:'Syne',sans-serif}
.tab.t-text.active{background:#534AB7;border-color:#534AB7;color:#fff}
.tab.t-img.active{background:#993556;border-color:#993556;color:#fff}
.tab.t-url.active{background:#993C1D;border-color:#993C1D;color:#fff}
.tab.t-hist.active{background:#3B6D11;border-color:#3B6D11;color:#fff}
.tab:hover:not(.active){background:#f0f0f0}
.panel{display:none}.panel.active{display:block}
.slabel{font-size:10px;font-weight:500;color:#888;text-transform:uppercase;letter-spacing:0.07em;margin-bottom:6px;font-family:'Syne',sans-serif}
.icard{border-radius:14px;border:1.5px solid #e0dfe8;background:#fff;padding:1rem 1.25rem;margin-bottom:10px}
textarea{width:100%;border:1.5px solid #e0dfe8;border-radius:10px;padding:10px 12px;font-size:13px;font-family:'Inter',sans-serif;color:#222;background:#f9f8ff;resize:vertical;min-height:110px;outline:none;line-height:1.6}
textarea:focus{border-color:#7F77DD}
input[type=text]{width:100%;border:1.5px solid #e0dfe8;border-radius:10px;padding:9px 12px;font-size:13px;font-family:'Inter',sans-serif;color:#222;background:#f9f8ff;outline:none}
input[type=text]:focus{border-color:#D85A30}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}
.chip{padding:5px 12px;border-radius:20px;font-size:11px;font-weight:500;border:1.5px solid #ddd;cursor:pointer;background:#f5f5f5;color:#555;transition:all 0.15s;font-family:'Syne',sans-serif;user-select:none}
.chip.on.purple{background:#EEEDFE;border-color:#7F77DD;color:#3C3489}
.chip.on.pink{background:#FBEAF0;border-color:#D4537E;color:#72243E}
.chip.on.coral{background:#FAECE7;border-color:#D85A30;color:#712B13}
.chip.on.teal{background:#E1F5EE;border-color:#1D9E75;color:#085041}
.chip.on.amber{background:#FAEEDA;border-color:#BA7517;color:#633806}
.drop-zone{border:2px dashed #AFA9EC;border-radius:12px;padding:2rem 1rem;text-align:center;cursor:pointer;background:#EEEDFE;transition:all 0.2s}
.drop-zone:hover{border-color:#7F77DD}
.dz-icon{width:36px;height:36px;margin:0 auto 8px;background:#7F77DD;border-radius:8px;display:flex;align-items:center;justify-content:center}
.dz-txt{font-size:13px;color:#3C3489;font-weight:500}
.dz-sub{font-size:11px;color:#534AB7;margin-top:3px}
#img-preview{max-width:100%;max-height:160px;border-radius:8px;display:none;margin:10px auto 0}
.abtn{width:100%;padding:11px;border-radius:12px;border:none;cursor:pointer;font-size:14px;font-weight:600;font-family:'Syne',sans-serif;transition:opacity 0.2s;display:flex;align-items:center;justify-content:center;gap:8px;color:#fff;margin-bottom:6px}
.abtn:disabled{opacity:0.45;cursor:not-allowed}
.abtn:hover:not(:disabled){opacity:0.88}
.btn-t{background:linear-gradient(90deg,#534AB7,#7F77DD)}
.btn-i{background:linear-gradient(90deg,#72243E,#D4537E)}
.btn-u{background:linear-gradient(90deg,#712B13,#D85A30)}
.spin{width:14px;height:14px;border:2px solid rgba(255,255,255,0.3);border-top-color:#fff;border-radius:50%;animation:spin 0.7s linear infinite;display:none}
@keyframes spin{to{transform:rotate(360deg)}}
.retry-btn{width:100%;padding:9px;border-radius:12px;border:1.5px solid #D3D1C7;background:#fff;color:#534AB7;font-size:13px;font-weight:600;cursor:pointer;font-family:'Syne',sans-serif;display:none;margin-top:4px}
.result{border-radius:14px;border:1.5px solid #e0dfe8;background:#fff;overflow:hidden;margin-top:1rem;display:none;animation:pop 0.3s ease}
@keyframes pop{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.vbar{padding:1.1rem 1.25rem;display:flex;align-items:center;gap:12px}
.vbar.fake{background:#FCEBEB}
.vbar.misleading{background:#FAEEDA}
.vbar.unverified{background:#E6F1FB}
.vbar.true{background:#EAF3DE}
.vice{width:42px;height:42px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:700;flex-shrink:0;font-family:'Syne',sans-serif}
.vlabel{font-family:'Syne',sans-serif;font-size:15px;font-weight:700}
.vsub{font-size:12px;color:#777;margin-top:2px}
.vconf{margin-left:auto;text-align:right}
.vpct{font-family:'Syne',sans-serif;font-size:22px;font-weight:800}
.vclbl{font-size:10px;color:#888;text-transform:uppercase;letter-spacing:0.05em}
.bwrap{padding:0 1.25rem 1rem;border-bottom:1px solid #e0dfe8}
.btrack{height:8px;border-radius:4px;background:#e0dfe8;overflow:hidden;margin-top:6px}
.bfill{height:100%;border-radius:4px;transition:width 0.9s cubic-bezier(0.25,0.46,0.45,0.94);width:0}
.sgrid{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#e0dfe8}
.scell{padding:10px 1.25rem;background:#fff;display:flex;align-items:flex-start;gap:8px}
.sdot{width:9px;height:9px;border-radius:50%;margin-top:4px;flex-shrink:0}
.sname{font-size:12px;font-weight:500;color:#222}
.sval{font-size:11px;color:#777;margin-top:1px}
.abody{padding:1rem 1.25rem;font-size:13px;line-height:1.7;color:#555;border-bottom:1px solid #e0dfe8}
.flags{padding:0.75rem 1.25rem;display:flex;flex-direction:column;gap:6px}
.flag{display:flex;align-items:flex-start;gap:8px;font-size:12px}
.fbadge{font-size:10px;font-weight:600;padding:2px 8px;border-radius:5px;flex-shrink:0;margin-top:1px;font-family:'Syne',sans-serif}
.srcs{padding:0.75rem 1.25rem;background:#f9f8ff;display:flex;gap:6px;flex-wrap:wrap;border-top:1px solid #e0dfe8}
.src{font-size:11px;padding:3px 10px;border-radius:20px;border:1px solid #AFA9EC;color:#3C3489;background:#EEEDFE;font-family:'Syne',sans-serif}
.hitem{display:flex;align-items:center;gap:10px;border-radius:12px;border:1.5px solid #e0dfe8;padding:10px 14px;background:#fff;margin-bottom:8px}
.hdot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.htxt{font-size:13px;color:#222;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.hsub{font-size:10px;color:#aaa;margin-top:1px}
.hpct{font-family:'Syne',sans-serif;font-size:13px;font-weight:700}
.empty{text-align:center;padding:3rem 1rem;color:#aaa;font-size:13px}
.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);background:#222;color:#fff;padding:10px 22px;border-radius:10px;font-size:13px;font-family:'Syne',sans-serif;display:none;z-index:999;white-space:nowrap}
</style>
</head>
<body>
<div class="toast" id="toast"></div>
<div class="wrap">

<div class="hero">
  <div class="hero-top">
    <div class="hero-badge">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/><path d="M11 8v3l2 2"/>
      </svg>
    </div>
    <div>
      <div class="hero-name">Fake News Detector</div>
      <div class="hero-desc">AI-powered misinformation analysis agent</div>
    </div>
    <div class="live-chip"><div class="live-dot"></div>Live</div>
  </div>
  <div class="stats-row">
    <div class="stat-pill"><div class="stat-num" id="s-total">0</div><div class="stat-lbl">Analyzed</div></div>
    <div class="stat-pill"><div class="stat-num" id="s-fake">0</div><div class="stat-lbl">Flagged</div></div>
    <div class="stat-pill"><div class="stat-num" id="s-true">0</div><div class="stat-lbl">Verified</div></div>
  </div>
</div>

<div class="tabs">
  <button class="tab t-text active" onclick="sw('text')">Text &amp; Article</button>
  <button class="tab t-img" onclick="sw('img')">Image Analysis</button>
  <button class="tab t-url" onclick="sw('url')">URL / Source</button>
  <button class="tab t-hist" onclick="sw('hist')">History</button>
</div>

<div class="panel active" id="tab-text">
  <div class="icard">
    <div class="slabel">Paste content to analyze</div>
    <textarea id="ti" placeholder="Paste a news article, headline, social media post..."></textarea>
  </div>
  <div class="slabel">Analysis focus</div>
  <div class="chips" id="tc">
    <span class="chip on purple" data-c="purple" data-v="factual accuracy">Factual accuracy</span>
    <span class="chip on pink" data-c="pink" data-v="bias detection">Bias detection</span>
    <span class="chip on coral" data-c="coral" data-v="sentiment">Sentiment</span>
    <span class="chip" data-c="teal" data-v="satire check">Satire check</span>
    <span class="chip" data-c="amber" data-v="clickbait">Clickbait</span>
  </div>
  <button class="abtn btn-t" id="btn-text" onclick="doText()">
    <div class="spin" id="sp-text"></div><span id="lb-text">Analyze content</span>
  </button>
  <button class="retry-btn" id="retry-text" onclick="doText()">Try again</button>
</div>

<div class="panel" id="tab-img">
  <div class="icard">
    <div class="slabel">Upload image to verify</div>
    <div class="drop-zone" onclick="document.getElementById('imgf').click()">
      <input type="file" id="imgf" accept="image/*" onchange="prevImg(event)" style="display:none">
      <div class="dz-icon">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round">
          <rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>
        </svg>
      </div>
      <div class="dz-txt">Click to upload image</div>
      <div class="dz-sub">JPG, PNG, GIF, WebP — max 10MB</div>
    </div>
    <img id="img-preview" alt="preview">
  </div>
  <div class="icard">
    <div class="slabel">Context (optional)</div>
    <input type="text" id="ictx" placeholder="Where did you see this image? Add context...">
  </div>
  <div class="chips" id="ic">
    <span class="chip on purple" data-c="purple" data-v="manipulation detection">Manipulation</span>
    <span class="chip on pink" data-c="pink" data-v="deepfake detection">Deepfake</span>
    <span class="chip on coral" data-c="coral" data-v="metadata analysis">Metadata</span>
    <span class="chip" data-c="teal" data-v="context misuse">Context misuse</span>
  </div>
  <button class="abtn btn-i" id="btn-img" onclick="doImg()">
    <div class="spin" id="sp-img"></div><span id="lb-img">Analyze image</span>
  </button>
  <button class="retry-btn" id="retry-img" onclick="doImg()">Try again</button>
</div>

<div class="panel" id="tab-url">
  <div class="icard">
    <div class="slabel">Article URL or news source</div>
    <input type="text" id="ui" placeholder="https://example.com/news/article...">
  </div>
  <div class="chips" id="uc">
    <span class="chip on coral" data-c="coral" data-v="source credibility">Source credibility</span>
    <span class="chip on purple" data-c="purple" data-v="content accuracy">Content accuracy</span>
    <span class="chip" data-c="amber" data-v="domain history">Domain history</span>
    <span class="chip" data-c="teal" data-v="cross-referencing">Cross-reference</span>
  </div>
  <button class="abtn btn-u" id="btn-url" onclick="doURL()">
    <div class="spin" id="sp-url"></div><span id="lb-url">Analyze source</span>
  </button>
  <button class="retry-btn" id="retry-url" onclick="doURL()">Try again</button>
</div>

<div class="panel" id="tab-hist">
  <div id="hist-list">
    <div class="empty">No analyses yet. Run a check to see history here.</div>
  </div>
</div>

<div class="result" id="result">
  <div class="vbar" id="vbar">
    <div class="vice" id="vice"></div>
    <div><div class="vlabel" id="vlabel"></div><div class="vsub" id="vsub"></div></div>
    <div class="vconf"><div class="vpct" id="vpct"></div><div class="vclbl">confidence</div></div>
  </div>
  <div class="bwrap">
    <div style="font-size:11px;color:#888;font-family:'Syne',sans-serif;text-transform:uppercase;letter-spacing:0.05em">Reliability score</div>
    <div class="btrack"><div class="bfill" id="bfill"></div></div>
  </div>
  <div class="sgrid" id="sgrid"></div>
  <div class="abody" id="abody"></div>
  <div class="flags" id="flist"></div>
  <div class="srcs" id="srcs"></div>
</div>

</div>
<script>
let hist=[],total=0,flagged=0,verified=0,timer=null;

function toast(msg,dur){
  const t=document.getElementById('toast');
  t.textContent=msg;t.style.display='block';
  setTimeout(()=>t.style.display='none',dur||4000);
}

function sw(t){
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.panel').forEach(p=>p.classList.remove('active'));
  const m={'text':'t-text','img':'t-img','url':'t-url','hist':'t-hist'};
  document.querySelector('.'+m[t]).classList.add('active');
  document.getElementById('tab-'+t).classList.add('active');
  document.getElementById('result').style.display='none';
}

document.querySelectorAll('.chip').forEach(c=>{
  c.addEventListener('click',()=>{
    c.classList.toggle('on');
    const col=c.dataset.c;
    if(c.classList.contains('on'))c.classList.add(col);
    else c.classList.remove(col);
  });
});

function prevImg(e){
  const f=e.target.files[0];if(!f)return;
  const r=new FileReader();
  r.onload=ev=>{
    const i=document.getElementById('img-preview');
    i.src=ev.target.result;i.style.display='block';
  };
  r.readAsDataURL(f);
}

function opts(id){
  return[...document.querySelectorAll('#'+id+' .chip.on')].map(c=>c.dataset.v).join(', ');
}

function busy(k,on){
  const sp=document.getElementById('sp-'+k);
  const lb=document.getElementById('lb-'+k);
  const btn=document.getElementById('btn-'+k);
  const retry=document.getElementById('retry-'+k);
  sp.style.display=on?'block':'none';
  btn.disabled=on;
  retry.style.display='none';
  clearInterval(timer);
  if(on){
    let s=0;
    lb.textContent='Analyzing... (0s)';
    timer=setInterval(()=>{
      s++;
      lb.textContent='Analyzing... ('+s+'s)';
      if(s===8) toast('Still working, Gemini is thinking...');
      if(s===20)toast('Almost done, hang tight...');
      if(s===35)toast('Taking longer than usual, please wait...');
    },1000);
  } else {
    lb.textContent=k==='text'?'Analyze content':k==='img'?'Analyze image':'Analyze source';
  }
}

function showRetry(k){
  document.getElementById('retry-'+k).style.display='block';
}

async function api(messages){
  const controller=new AbortController();
  const to=setTimeout(()=>controller.abort(),60000);
  try{
    const r=await fetch('/api/analyze',{
      method:'POST',
      headers:{'Content-Type':'application/json','Accept':'application/json'},
      body:JSON.stringify({messages:messages}),
      signal:controller.signal
    });
    clearTimeout(to);
    if(!r.ok){
      let msg='Server error '+r.status;
      try{msg=(await r.json()).error;}catch(e){}
      throw new Error(msg);
    }
    const d=await r.json();
    if(d.error)throw new Error(d.error);
    return d.content[0].text;
  }catch(e){
    clearTimeout(to);
    if(e.name==='AbortError')throw new Error('Timed out after 60s. Please try again.');
    throw e;
  }
}

const VM={
  'FAKE':      {cls:'fake',      icon:'X', bg:'#E24B4A', dark:'#791F1F', fill:'#E24B4A'},
  'MISLEADING':{cls:'misleading',icon:'!', bg:'#BA7517', dark:'#633806', fill:'#EF9F27'},
  'UNVERIFIED':{cls:'unverified',icon:'?', bg:'#185FA5', dark:'#0C447C', fill:'#378ADD'},
  'LIKELY TRUE':{cls:'true',     icon:'~', bg:'#3B6D11', dark:'#27500A', fill:'#639922'},
  'TRUE':      {cls:'true',      icon:'V', bg:'#3B6D11', dark:'#27500A', fill:'#639922'},
};

function show(res){
  const rc=document.getElementById('result');
  rc.style.display='block';
  rc.scrollIntoView({behavior:'smooth',block:'nearest'});
  const m=VM[res.verdict]||VM['UNVERIFIED'];
  document.getElementById('vbar').className='vbar '+m.cls;
  const vi=document.getElementById('vice');
  vi.style.background=m.bg;vi.style.color='#fff';vi.textContent=m.icon;
  document.getElementById('vlabel').style.color=m.dark;
  document.getElementById('vlabel').textContent=res.verdict;
  document.getElementById('vsub').textContent=res.verdictSub||'';
  document.getElementById('vpct').style.color=m.dark;
  document.getElementById('vpct').textContent=Math.round(res.confidence||0)+'%';
  setTimeout(()=>{
    const f=document.getElementById('bfill');
    f.style.width=(res.confidence||0)+'%';
    f.style.background=m.fill;
  },80);
  document.getElementById('sgrid').innerHTML=(res.signals||[]).map(s=>{
    const dc=s.ok?'#639922':s.warn?'#BA7517':'#E24B4A';
    return'<div class="scell"><div class="sdot" style="background:'+dc+'"></div><div><div class="sname">'+s.name+'</div><div class="sval">'+s.value+'</div></div></div>';
  }).join('');
  document.getElementById('abody').textContent=res.analysis||'';
  const fc={
    HIGH:'background:#FCEBEB;color:#791F1F',
    MEDIUM:'background:#FAEEDA;color:#633806',
    LOW:'background:#EAF3DE;color:#27500A'
  };
  document.getElementById('flist').innerHTML=(res.flags||[]).map(f=>
    '<div class="flag"><span class="fbadge" style="'+(fc[f.severity]||fc.LOW)+'">'+f.severity+'</span><span style="color:#555">'+f.text+'</span></div>'
  ).join('');
  document.getElementById('srcs').innerHTML=(res.sources||[]).map(s=>
    '<span class="src">'+s+'</span>'
  ).join('');
  addH(res);
}

function addH(r){
  hist.unshift(r);total++;
  if(['FAKE','MISLEADING'].includes(r.verdict))flagged++;
  if(['TRUE','LIKELY TRUE'].includes(r.verdict))verified++;
  document.getElementById('s-total').textContent=total;
  document.getElementById('s-fake').textContent=flagged;
  document.getElementById('s-true').textContent=verified;
  const cols={
    'FAKE':'#E24B4A','MISLEADING':'#BA7517',
    'UNVERIFIED':'#378ADD','LIKELY TRUE':'#639922','TRUE':'#639922'
  };
  document.getElementById('hist-list').innerHTML=hist.map(h=>
    '<div class="hitem">'+
    '<div class="hdot" style="background:'+(cols[h.verdict]||'#888')+'"></div>'+
    '<div style="flex:1;overflow:hidden">'+
    '<div class="htxt">'+h.snippet+'</div>'+
    '<div class="hsub">'+h.type+' · '+h.verdict+'</div>'+
    '</div>'+
    '<div class="hpct" style="color:'+(cols[h.verdict]||'#888')+'">'+Math.round(h.confidence)+'%</div>'+
    '</div>'
  ).join('');
}

async function doText(){
  const t=document.getElementById('ti').value.trim();
  if(!t){toast('Please paste some content first.');return;}
  busy('text',true);
  try{
    const raw=await api([{role:'user',content:'Analyze for fake news. Focus on: '+opts('tc')+'. Content: '+t.substring(0,1500)}]);
    const cleaned=raw.replace(/```json|```/g,'').trim();
    const start=cleaned.indexOf('{');
    const end=cleaned.lastIndexOf('}')+1;
    const r=JSON.parse(cleaned.substring(start,end));
    r.snippet=t.substring(0,60)+(t.length>60?'...':'');
    r.type='Text';
    show(r);
  }catch(e){
    toast('Failed: '+e.message,7000);
    showRetry('text');
  }
  busy('text',false);
}

async function doImg(){
  const fi=document.getElementById('imgf');
  if(!fi.files[0]){toast('Please upload an image first.');return;}
  busy('img',true);
  const f=fi.files[0];
  const ctx=document.getElementById('ictx').value;
  try{
    const content='Analyze this image for fake news and manipulation. Focus on: '+opts('ic')+(ctx?'. Context: '+ctx:'')+'. Image: '+f.name+' ('+Math.round(f.size/1024)+'KB).';
    const raw=await api([{role:'user',content:content}]);
    const cleaned=raw.replace(/```json|```/g,'').trim();
    const start=cleaned.indexOf('{');
    const end=cleaned.lastIndexOf('}')+1;
    const r=JSON.parse(cleaned.substring(start,end));
    r.snippet=(ctx||f.name).substring(0,60);
    r.type='Image';
    show(r);
  }catch(e){
    toast('Failed: '+e.message,7000);
    showRetry('img');
  }
  busy('img',false);
}

async function doURL(){
  const u=document.getElementById('ui').value.trim();
  if(!u){toast('Please enter a URL.');return;}
  busy('url',true);
  try{
    const raw=await api([{role:'user',content:'Analyze this URL for credibility and fake news risk. Focus on: '+opts('uc')+'. URL: '+u}]);
    const cleaned=raw.replace(/```json|```/g,'').trim();
    const start=cleaned.indexOf('{');
    const end=cleaned.lastIndexOf('}')+1;
    const r=JSON.parse(cleaned.substring(start,end));
    r.snippet=u.substring(0,60)+(u.length>60?'...':'');
    r.type='URL';
    show(r);
  }catch(e){
    toast('Failed: '+e.message,7000);
    showRetry('url');
  }
  busy('url',false);
}
</script>
</body>
</html>"""

# ── Flask App ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.route("/")
def index():
    return HTML_PAGE, 200, {"Content-Type": "text/html; charset=utf-8"}

@app.route("/health")
def health():
    return jsonify({"status": "ok", "message": "Server running"}), 200

@app.route("/api/analyze", methods=["POST", "OPTIONS"])
def analyze():
    if request.method == "OPTIONS":
        res = jsonify({"status": "ok"})
        res.headers.add("Access-Control-Allow-Origin", "*")
        res.headers.add("Access-Control-Allow-Headers", "Content-Type")
        res.headers.add("Access-Control-Allow-Methods", "POST, OPTIONS")
        return res, 200

    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body"}), 400

    messages = data.get("messages", [])
    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    if not gemini:
        return jsonify({"error": "Gemini model not available. Check GEMINI_API_KEY."}), 500

    try:
        user_msg = messages[-1]["content"]
        if isinstance(user_msg, list):
            user_msg = " ".join(
                p.get("text", "") for p in user_msg
                if isinstance(p, dict) and p.get("type") == "text"
            )

        full_prompt = SYS_PROMPT + "\n\nAnalyze this content:\n" + str(user_msg)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(gemini.generate_content, full_prompt)
            try:
                response = future.result(timeout=45)
            except concurrent.futures.TimeoutError:
                return jsonify({"error": "Gemini timed out. Please try again."}), 504

        result = response.text.strip()
        result = re.sub(r'```json|```', '', result).strip()

        start = result.find("{")
        end   = result.rfind("}") + 1
        if start != -1 and end > start:
            result = result[start:end]

        parsed = json.loads(result)

        parsed.setdefault("verdict",    "UNVERIFIED")
        parsed.setdefault("verdictSub", "Could not determine verdict")
        parsed.setdefault("confidence", 50)
        parsed.setdefault("signals",    [{"name": "Analysis", "value": "Completed", "ok": True, "warn": False}])
        parsed.setdefault("analysis",   "Analysis completed.")
        parsed.setdefault("flags",      [{"severity": "LOW", "text": "No major flags found"}])
        parsed.setdefault("sources",    ["Manual verification recommended"])

        return jsonify({"content": [{"text": json.dumps(parsed)}]}), 200

    except json.JSONDecodeError as e:
        return jsonify({"error": "AI returned invalid format. Please try again. Detail: " + str(e)}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
