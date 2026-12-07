// Shared by 기록물 평가 (/) and 공개 재분류 (/disclosure/): DOM and text helpers, the JSON API call, header tabs,
// the "?" help and the 사용 안내 docs.
const $ = s => document.querySelector(s);
const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const fmt = n => Number(n || 0).toLocaleString();
const showErr = (el, e) => { $(el).innerHTML = e ? `<div class="err">${esc(e.message || e)}</div>` : ''; };
const VR = '<span class="vr" aria-hidden="true"></span>';
// 로/으로 after a word: 폐기로, 보류로, 재책정 10년으로, 공개로, 비공개로.
const ro = w => { const c = w.charCodeAt(w.length - 1) - 0xAC00; return c < 0 || c > 11171 || c % 28 === 0 || c % 28 === 8 ? '로' : '으로'; };
// A small "?" that opens the matching 사용 안내 page or section in a dialog; the screens keep only short labels.
const help = id => `<button type="button" class="help" data-help="${id}" aria-label="설명 보기" title="설명 보기">?</button>`;

// JSON API call with `base` before every path. 401 = the login session ended: back to the login page, then here.
function makeApi(base) {
  return async function api(path, opts = {}) {
    const res = await fetch(base + path, opts);
    if (res.status === 401) {
      location.href = '/login?next=' + encodeURIComponent(location.pathname);
      throw new Error('로그인이 필요합니다.');
    }
    if (!res.ok) {
      let msg = `요청 실패 (${res.status})`;
      try { const j = await res.json(); if (j.detail) msg = typeof j.detail === 'string' ? j.detail : j.detail.map(d => d.msg).join(', '); } catch (e) {}
      throw new Error(msg);
    }
    return res.json();
  };
}

// Header tabs: a button with data-tab="x" shows <section id="tab-x">; onShow.x() runs when it opens.
function initTabs(onShow) {
  document.querySelectorAll('nav button[data-tab]').forEach(b => b.onclick = () => {
    document.querySelectorAll('nav button[data-tab]').forEach(x => x.classList.toggle('on', x === b));
    document.querySelectorAll('main > section').forEach(s => s.classList.toggle('hidden', s.id !== 'tab-' + b.dataset.tab));
    document.querySelector('main').classList.toggle('wide', b.dataset.tab === 'batch');
    if (onShow[b.dataset.tab]) onShow[b.dataset.tab]();
  });
}

// ---------- 사용 안내: a docs site in #tab-guide. One page (article.gpage) at a time, 차례 on the left (.dnav),
// 이 쪽의 내용 on the right (#dtoc), 이전/다음 below (#gPager). "?" (data-help) opens a page or section in #dlg;
// data-goto jumps to it in the guide tab. ----------
const headTarget = h => h.parentElement.tagName === 'SECTION' && h.parentElement.id ? h.parentElement.id : h.id;
// A heading's words without the numbered marker that ties it to a figure (①, ② …).
const headText = h => [...h.childNodes].filter(n => !(n.classList && n.classList.contains('callno'))).map(n => n.textContent).join('').trim();
function initGuide(first) {
  const pages = [...document.querySelectorAll('#tab-guide .gpage')], links = [...document.querySelectorAll('.dnav a[data-goto]')];
  const groups = [...document.querySelectorAll('.dnav > .grp')];
  const linksOf = g => { const out = []; for (let n = g.nextElementSibling; n && !n.classList.contains('grp'); n = n.nextElementSibling) if (n.dataset.goto) out.push(n); return out; };
  pages.forEach(p => p.querySelectorAll('h2').forEach((h, k) => { if (!h.id) h.id = `${p.id}-${k + 1}`; }));
  $('#gSelect').innerHTML = groups.map(g => `<optgroup label="${esc(g.textContent)}">${linksOf(g).map(a => `<option value="${a.dataset.goto}">${esc(a.textContent)}</option>`).join('')}</optgroup>`).join('');
  function page(id) {
    const el = document.getElementById(id), pg = el && el.closest('.gpage');
    if (!pg) return null;
    pages.forEach(p => p.classList.toggle('hidden', p !== pg));
    links.forEach(a => a.classList.toggle('on', a.dataset.goto === pg.id));
    $('#gSelect').value = pg.id;
    const heads = [...pg.querySelectorAll('h2')];
    $('#dtoc').innerHTML = heads.length > 1 ? `<div class="k">이 쪽의 내용</div>${heads.map(h => `<a href="#" data-goto="${headTarget(h)}">${esc(headText(h))}</a>`).join('')}` : '';
    const k = pages.indexOf(pg), prev = pages[k - 1], next = pages[k + 1];
    const link = (p, cls, label) => `<a href="#" class="${cls}" data-goto="${p.id}"><span class="k">${label}</span><span class="t">${esc(p.querySelector('h1').textContent)}</span></a>`;
    $('#gPager').innerHTML = (prev ? link(prev, 'prev', '이전') : '<span></span>') + (next ? link(next, 'next', '다음') : '');
    return {pg, el};
  }
  function show(id) {
    if ($('#dlg').open) $('#dlg').close();
    document.querySelector('nav button[data-tab="guide"]').click();
    const r = page(id);
    if (!r) return;
    if (r.el === r.pg) window.scrollTo(0, 0); else r.el.scrollIntoView({block: 'start'});
  }
  // A "?" pressed inside an open dialog (a form) keeps that dialog's nodes in a hidden box inside #dlgBody: typed values and
  // handlers survive ← 돌아가기, and async code of the form (e.g. a dry run that returns later) still finds its ids.
  // If something else rewrites #dlgBody while the help shows (a form that rebuilds itself), the help state is dropped.
  let before = null, shown = null;
  const drop = () => { $('#dlg').classList.remove('helpdlg'); before = null; shown = null; };
  const restore = () => {
    const b = before;
    $('#dlgTitle').textContent = b.title;
    $('#dlgBody').replaceChildren(...b.keep.childNodes);
    drop();
    $('#dlgBody').scrollTop = b.scroll;
    if (b.focus && b.focus.isConnected && $('#dlgBody').contains(b.focus)) b.focus.focus({preventScroll: true});
  };
  new MutationObserver(() => { if (shown && !$('#dlgBody').contains(shown)) drop(); }).observe($('#dlgBody'), {childList: true});
  function openHelp(id) {
    const src = document.getElementById(id);
    if (!src) return;
    const inHelp = $('#dlg').open && shown && $('#dlgBody').contains(shown);
    if ($('#dlg').open && !inHelp) {
      const keep = document.createElement('div');
      keep.hidden = true;
      before = {title: $('#dlgTitle').textContent, keep, scroll: $('#dlgBody').scrollTop, focus: document.activeElement};
      keep.append(...$('#dlgBody').childNodes);
    } else if (!$('#dlg').open) before = null;
    const body = src.cloneNode(true);
    [body, ...body.querySelectorAll('[id]')].forEach(x => x.removeAttribute('id'));
    body.querySelectorAll('.crumb').forEach(x => x.remove());
    const h = body.querySelector('h1') || body.querySelector('h2');
    $('#dlgTitle').textContent = h ? headText(h) : '설명';
    if (h) h.remove();
    const wrap = document.createElement('div');
    wrap.className = 'gpage inhelp';
    wrap.innerHTML = `${before ? `<p style="margin:0 0 14px"><button type="button" class="btn ghost small" data-back>← ${esc(before.title)}${ro(before.title)} 돌아가기</button></p>` : ''}${body.innerHTML}<p class="more"><a href="#" data-goto="${id}">사용 안내에서 보기 →</a></p>`;
    if (before) wrap.querySelector('[data-back]').onclick = restore;
    shown = wrap;
    $('#dlgBody').replaceChildren(...(before ? [before.keep] : []), wrap);
    $('#dlg').classList.add('helpdlg');
    if (!$('#dlg').open) $('#dlg').showModal();
    $('#dlgBody').scrollTop = 0;
  }
  // Capture phase: a "?" inside a <summary>, a tab or a table head must not also toggle, filter or sort.
  document.addEventListener('click', e => {
    const h = e.target.closest('[data-help]'), g = e.target.closest('[data-goto]');
    if (!h && !g) return;
    e.preventDefault();
    e.stopPropagation();
    if (h) openHelp(h.dataset.help); else show(g.dataset.goto);
  }, true);
  $('#dlg').addEventListener('close', drop);
  $('#gSelect').onchange = e => show(e.target.value);
  // 안내에서 찾기: keeps the pages whose text has the words; Enter opens the first.
  $('#gSearch').addEventListener('input', () => {
    const q = $('#gSearch').value.trim().toLowerCase();
    links.forEach(a => a.classList.toggle('hidden', !!q && !document.getElementById(a.dataset.goto).textContent.toLowerCase().includes(q)));
    groups.forEach(g => g.classList.toggle('hidden', !linksOf(g).some(a => !a.classList.contains('hidden'))));
    $('#gNone').classList.toggle('hidden', links.some(a => !a.classList.contains('hidden')));
  });
  $('#gSearch').addEventListener('keydown', e => {
    const a = links.find(x => !x.classList.contains('hidden'));
    if (e.key === 'Enter' && a) show(a.dataset.goto);
  });
  page(first);
  return {show, openHelp};
}

// ---------- the steps of a job after 판정: (유형 확정 →) 확인 → 심의서 내려받기 → 심의 결과 올리기 ----------
// st: {n, reviewed, finished (epoch s), download: {time, reviewed} | null, changed: rows changed since the download,
// result: {time, written, matched, …} | null, hasTypes: the page has the 유형 확정 step (공개 재분류), types: {by, time} | null}.
// The page wires the buttons by data-step: types | todo | download | result | compare.
const shortTime = t => String(t || '').slice(5, 16);  // '2026-11-20 10:02' -> '11-20 10:02'
const stepNames = st => ['judge', ...(st.hasTypes ? ['types'] : []), 'todo', 'download', 'result'];
function jobStep(st) {  // the step to do now: types, todo (확인), download (심의서), result (심의 결과) or done
  if (st.result) return 'done';
  if (st.download) return 'result';
  if (st.hasTypes && !st.types) return 'types';  // the order is shown, not enforced: 확인 can start before
  return st.n && st.reviewed >= st.n ? 'download' : 'todo';
}
function stagesHtml(st, paper) {
  const now = jobStep(st), p = st.n ? 100 * st.reviewed / st.n : 0, left = st.n - st.reviewed;
  // The number always shows the order. Green and ✓ only for a step really finished (확인 may be left unfinished when the
  // 심의서 is taken early); blue for the one to do.
  const done = {judge: true, types: !!st.types, todo: left <= 0, download: !!st.download, result: !!st.result};
  const names = stepNames(st);
  const step = (k, title, body) => `<li class="stage ${k === now ? 'now' : done[k] ? 'done' : ''}"><span class="sn">${names.indexOf(k) + 1}</span><div class="sb"><b>${title}${done[k] && k !== now ? ' <span class="okmark">✓</span>' : ''}</b>${body}</div></li>`;
  const btn = (act, label, main) => `<button type="button" class="btn small${main ? '' : ' ghost'}" data-step="${act}">${label}</button>`;
  const finished = st.finished ? new Date(st.finished * 1000).toLocaleString('ko-KR', {month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'}) : '';
  const d = st.download, r = st.result, t = st.types;
  const sT = t ? `<span class="ss">${esc(shortTime(t.time))} 확정${t.by ? ` · ${esc(t.by)}` : ''}</span>${btn('types', '유형별 보기')}`
    : `<span class="ss">기록마다 유형을 정합니다</span>${btn('types', '유형 확정하기', now === 'types')}`;
  const s2 = st.reviewed >= st.n ? `<span class="ss">모두 확인했습니다</span>`
    : `<span class="ss">${fmt(st.reviewed)} / ${fmt(st.n)}건 · ${p.toFixed(1)}%</span><div class="mbar"><div style="width:${p}%"></div></div>${btn('todo', `남은 ${fmt(left)}건 확인`, now === 'todo')}`;
  const s3 = !d ? `<span class="ss">아직 받지 않았습니다</span>${now === 'download' ? btn('download', `${paper} 내려받기`, true) : btn('download', '지금 받기')}${(now === 'todo' || now === 'types') && left ? `<span class="ss">지금 받으면 미확인 ${fmt(left)}건은 빈칸</span>` : ''}`
    : `<span class="ss">${esc(shortTime(d.time))} 받음${d.reviewed < st.n ? ` · 그때 미확인 ${fmt(st.n - d.reviewed)}건` : ''}</span>${
      st.changed ? `<span class="ss warn">받은 뒤 ${fmt(st.changed)}건이 바뀌었습니다</span>${btn('download', '다시 받기', true)}` : btn('download', '다시 받기')}`;
  const s4 = !r ? `<span class="ss">${now === 'result' ? '심의가 끝나면 최종 심의서를 올립니다' : '심의서를 받은 뒤에 올립니다'}</span>${btn('result', '심의 결과 올리기', now === 'result')}`
    : `<span class="ss">${esc(shortTime(r.time))} 올림 · ${fmt(r.matched)}건 맞춤</span>${btn('compare', '결과 비교', true)}${btn('result', '다시 올리기')}`;
  return `<ol class="stages" style="--n:${stepNames(st).length}">${step('judge', '판정', `<span class="ss">${fmt(st.n)}건${finished ? ` · ${finished}` : ''}</span>`)}${st.hasTypes ? step('types', '유형 확정', sT) : ''}${step('todo', '확인', s2)}${step('download', paper, s3)}${step('result', '심의 결과', s4)}</ol>`;
}
// One line for 작업 기록: where the job is and the button for the next step.
function stageCell(j, paper) {
  if (j.status !== 'done' || !j.summary) return '';
  const st = {n: j.summary.n, reviewed: j.reviewed || 0, download: j.review_download, changed: j.changed, result: j.result,
    hasTypes: j.task === 'disclosure', types: j.types_confirmed || null}, k = jobStep(st), names = stepNames(st);
  const text = {types: `유형 확정 전${st.reviewed ? ` · 확인 ${fmt(st.reviewed)} / ${fmt(st.n)}` : ''}`, todo: `확인 중 ${fmt(st.reviewed)} / ${fmt(st.n)}`,
    download: `확인 끝 · ${paper} 받기 전`, result: `${paper} 받음 ${shortTime(st.download && st.download.time)}${st.changed ? ` · 받은 뒤 ${fmt(st.changed)}건 바뀜` : ''}`,
    done: `심의 결과 올림 ${shortTime(st.result && st.result.time)}`}[k];
  const act = {types: ['types', '유형 확정하기'], todo: ['todo', '이어서 확인'], download: ['download', `${paper} 내려받기`], result: ['result', '심의 결과 올리기'], done: ['compare', '결과 비교']}[k];
  const num = k === 'done' ? names.length : names.indexOf(k) + 1;
  return `<div class="stagecell"><span class="sn${k === 'done' ? ' done' : ''}">${num}</span>${esc(text)}${k === 'done' ? ' <span class="okmark">✓</span>' : ''}</div>
    <button type="button" class="btn small" data-stage="${act[0]}" data-job="${j.id}">${act[1]}</button>`;
}
// ---------- the job screen's step line, shared by both pages. Each page defines jobState (job, stats, reviews, stage,
// only), JOBS (the jobs API path for its api()), PAPER (its 심의서 name), showRows and applyFilters. ----------
const stageData = () => ({n: jobState.stats.n, reviewed: Object.keys(jobState.reviews).length, finished: jobState.job.finished, ...jobState.stage});
function drawStages() { if ($('#stageRow')) $('#stageRow').innerHTML = stagesHtml(stageData(), PAPER); }
async function refreshStage() {
  const id = jobState.job.id;
  try {
    const st = await api(`${JOBS}/${id}/stage`);
    if (!jobState || jobState.job.id !== id) return;
    Object.assign(jobState.stage, {download: st.download, changed: st.changed, result: st.result});
    if ('types' in st) jobState.stage.types = st.types;
    drawStages();
  } catch (err) {}
}
let stageTimer = null;
const refreshStageSoon = () => { clearTimeout(stageTimer); stageTimer = setTimeout(refreshStage, 800); };
// "표에서 보기" from the 결과 비교: only those rows stay in the table, with a bar to go back to all.
function showOnly(label, rows) {
  $('#dlg').close();
  showRows('');
  jobState.only = {label, rows: new Set(rows)};
  applyFilters();
  $('#tw').scrollIntoView({behavior: 'smooth', block: 'start'});
}
function drawOnly() {
  const o = jobState.only, el = $('#onlyBar');
  if (!el) return;
  el.innerHTML = o ? `<span>${esc(o.label)} <b>${fmt(o.rows.size)}건</b>만 보는 중</span>${o.back ? `<button type="button" class="btn ghost small" id="onlyBack">${esc(o.back.label)}</button>` : ''}<button type="button" class="btn ghost small" id="onlyOff">모두 보기</button>` : '';
  if (o) $('#onlyOff').onclick = () => { jobState.only = null; applyFilters(); };
  if (o && o.back) $('#onlyBack').onclick = o.back.go;
}
// 심의 결과 올리기 for one job: drop the final 심의서, see what it adds and how it compares, then register.
// o: {api, url (POST, takes file/dry_run/force), title, what (html), accept, preview(r) -> html, done(r)}
function openResultUpload(o) {
  let file = null, gen = 0;
  $('#dlgTitle').textContent = '심의 결과 올리기';
  $('#dlgBody').innerHTML = `<p class="sub" style="margin-top:0">${o.what}</p>
    <div class="drop" id="rDrop"><b>최종 심의서 엑셀(.xls·.xlsx)·CSV를 끌어다 놓거나 눌러서 고르기</b><br><span class="hint">${esc(o.title)}</span></div>
    <input type="file" id="rFile" accept="${o.accept}" class="hidden"><div class="hint" id="rName" style="margin-top:6px"></div><div id="rMsg"></div>`;
  const z = $('#rDrop'), inp = $('#rFile');
  const send = (dry, force) => { const fd = new FormData(); fd.append('file', file); fd.append('dry_run', dry); fd.append('force', !!force); return o.api(o.url, {method: 'POST', body: fd}); };
  const pick = async f => {
    if (!f) return;
    inp.value = ''; file = f; const g = ++gen;
    $('#rName').textContent = `${f.name} (${(f.size / 1024).toFixed(0)} KB)`;
    $('#rMsg').innerHTML = '<div class="ok">심의서를 읽고 이 작업과 맞춰 보는 중…</div>';
    try {
      const r = await send(true);
      if (g !== gen) return;
      const mismatch = r.title_year && r.title_year !== r.year;
      $('#rMsg').innerHTML = `${o.preview(r)}
        ${mismatch ? `<div class="err">파일 제목은 <b>${r.title_year}년</b>인데 이 작업의 연도는 <b>${r.year}년</b>입니다.
          <label style="display:block;margin-top:6px"><input type="checkbox" id="rForce"> 연도가 다르다는 것을 확인했고 ${r.year}년으로 등록합니다</label></div>` : ''}
        <div class="row" style="margin-top:12px"><button type="button" class="btn" id="rGo"${mismatch ? ' disabled' : ''}>${r.year}년 심의 결과로 등록</button><button type="button" class="btn ghost" id="rCancel">취소</button></div>`;
      if (mismatch) $('#rForce').onchange = e => { $('#rGo').disabled = !e.target.checked; };
      $('#rCancel').onclick = () => $('#dlg').close();
      $('#rGo').onclick = async () => {
        $('#rGo').disabled = true; $('#rGo').textContent = '등록 중…';
        try { o.done(await send(false, mismatch)); } catch (err) { showErr('#rMsg', err); }
      };
    } catch (err) { if (g === gen) showErr('#rMsg', err); }
  };
  z.onclick = () => inp.click();
  z.ondragover = e => { e.preventDefault(); z.classList.add('over'); };
  z.ondragleave = () => z.classList.remove('over');
  z.ondrop = e => { e.preventDefault(); z.classList.remove('over'); pick(e.dataTransfer.files[0]); };
  inp.onchange = () => pick(inp.files[0]);
  if (!$('#dlg').open) $('#dlg').showModal();
}
