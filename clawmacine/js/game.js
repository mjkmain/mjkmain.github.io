// Lucky Draw: the director. One list of names, two ways to draw from it.
// Wheel: every name still in play (or 24 of them, dealt at random) holds a numbered pocket; the ball picks one.
// Board: a light chases across the name tiles and stops on one.
// Either way the name takes the room and the host marks it: winner, or not here (drawn again).
// A marked name sits out every later draw, in both games. Names and marks are saved in the browser.
(() => {
  const $ = s => document.querySelector(s);
  const t = (k, v) => I18N.t(k, v);
  const body = document.body, stage = $('#stage');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const sfx = (n, v) => SFX[n] && SFX[n](v);
  const CAP = 24;                   // the most names the wheel carries at once
  const SAMPLE = Array.from({ length: 12 }, (_, i) => `참가자 ${i + 1}`);

  let mode = 'wheel', settling = false;
  let revealCan = null, revealAt = 0, holdTimer = null, lastMark = null, pendingNext = null, absentTimer = null;
  // a mark waits for the name card to close, so the room sees the tile fly; landing = the tile is in the air
  let boardPending = null, landing = false;
  // beats that wait on a timer (a result settling, the name card coming in, an absent name leaving): Skip runs them now
  const pend = new Map();
  function later(fn, ms) { const id = setTimeout(() => { pend.delete(id); fn(); }, ms); pend.set(id, fn); return id; }
  function cancel(id) { if (id) { clearTimeout(id); pend.delete(id); } }
  const modalEl = $('#modal'), revealEl = $('#reveal');
  // game speed (the slider): scales physics, animation and the gaps between beats; holds for calling a name stay readable
  let speed = 1;
  try { speed = Math.max(.5, Math.min(3, +localStorage.getItem('rcc-speed') || 1)); } catch (e) {}
  const T = ms => ms / speed, HOLD = ms => Math.max(1500, ms / speed);
  try { const m = localStorage.getItem('rcc-order-mode'); mode = m === 'board' || m === 'marble' ? m : 'wheel'; } catch (e) {}

  // ---------- small helpers ----------
  const names = n => I18N.count(n, 'n.name', 'n.names');
  const today = () => new Date().toLocaleDateString(I18N.lang === 'ko' ? 'ko-KR' : 'en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
  function say(state, line = '') { $('#msg').textContent = state; $('#sub').textContent = line; }
  // a control clicked with the mouse gives the keyboard back to the game, so Space never re-presses it
  const release = el => { if (el && el.blur) el.blur(); stage.focus({ preventScroll: true }); };
  const canOf = name => ({ name, ...ART.canStyle(name), w: 60, h: 80 });

  // ---------- fit the 1600x900 stage to the window ----------
  function fit() {
    const flow = innerWidth < 760 && innerHeight > innerWidth * 1.05;
    body.classList.toggle('flow', flow);
    stage.style.setProperty('--fit', Math.min(innerWidth / 1600, innerHeight / 900));
    lightDirty = true;
  }
  let lightDirty = true;
  fit(); addEventListener('resize', fit);

  // ---------- the wheel ----------
  // deal: the names on the wheel now, by pocket number. It is dealt again whenever the names in play change
  // and after every result, so a list longer than the wheel gets a fresh, uniformly drawn 24 for each spin.
  let deal = [], dealKey = null, dealUsed = false;
  const wheel = Roulette($('#wheel'), {
    unlock: SFX.unlock, sfx, roll: v => SFX.roll(v),
    onLaunch() { $('#spin').disabled = true; say(t('s.ball')); },
    onWeak() { say(t('s.slow')); },
    onResult(i) {
      const name = deal[i];
      wheel.lock(true); sfx('ding'); settling = true; dealUsed = true;
      renderLegend(i);
      say(t('s.landed', { n: i + 1 }), name);
      later(() => { settling = false; if (mode === 'wheel') showReveal(canOf(name)); }, T(1500));
    },
  });
  function dealWheel() {
    const live = board.live, key = live.join('\n');
    if (key === dealKey && !dealUsed) return;
    dealKey = key; dealUsed = false;
    deal = live.slice();
    if (deal.length > CAP) {
      for (let i = 0; i < CAP; i++) { const j = i + Math.floor(Math.random() * (deal.length - i)); [deal[i], deal[j]] = [deal[j], deal[i]]; }
      deal.length = CAP;
    }
    wheel.setGroups(deal.map((name, i) => ({ no: i + 1, sty: i, name })));
    wheel.lock(false);
    renderLegend();
  }
  function renderLegend(win = -1) {
    const ol = $('#rows'), n = deal.length, rows = n > 12 ? Math.ceil(n / 2) : Math.max(1, n);
    const rh = Math.min(58, 660 / rows);
    ol.innerHTML = '';
    ol.style.setProperty('--rows', rows);
    ol.style.setProperty('--rh', rh.toFixed(1) + 'px');
    ol.style.setProperty('--wf', Math.min(n > 12 ? 24 : 30, rh * .6).toFixed(1) + 'px');
    deal.forEach((name, i) => {
      const li = document.createElement('li'), no = document.createElement('span'), who = document.createElement('span');
      no.className = 'n'; no.textContent = i + 1; who.className = 'who'; who.textContent = name;
      if (i === win) li.className = 'win';
      li.append(no, who); ol.append(li);
    });
    $('#listHead').textContent = t('list.onwheel');
    const left = board.left;
    $('#pool').textContent = left > n ? t('list.sample', { n, left }) : '';
    fitLegend();
  }
  // long names: the type steps down until every name fits its column (measured only while the wheel is on screen)
  function fitLegend() {
    const ol = $('#rows');
    if (!ol.offsetParent) return;
    const whos = [...ol.querySelectorAll('.who')];
    let wf = parseFloat(ol.style.getPropertyValue('--wf')) || 24;
    while (wf > 14 && whos.some(w => w.scrollWidth > w.clientWidth + 1)) { wf -= 1.5; ol.style.setProperty('--wf', wf.toFixed(1) + 'px'); }
  }

  // ---------- the light board (it also keeps the names and the marks for both games) ----------
  const board = Board($('#boardbox'), {
    sfx,
    onStart() { $('#spin').disabled = true; say(t('s.lights')); },
    onShuffle() { $('#spin').disabled = true; say(t('s.shuffling')); },
    onShuffled() { idle(); },
    onPick(name) { if (mode === 'board') showReveal(canOf(name)); },
    onChange() { if (!board.busy && !landing && revealEl.hidden) idle(); },
    onDuplicate(name) { say(t('s.onboard'), name); },
    linesOf(name) { return sheetMeta[name] || null; },
    onEditExit() { setEditing(false); },
  }, $('#lbTray'));

  // ---------- marbles: Marble Roulette (lazygyu, MIT) in a frame, driven by messages ----------
  // Every name still in play is one marble ("name*1"). The marble that reaches the goal first wins, or the last one.
  const mb = { frame: $('#marble'), ready: false, running: false, fast: false, key: null, rank: 'first', map: new Map() };
  try { if (localStorage.getItem('rcc-marble-rank') === 'last') mb.rank = 'last'; } catch (e) {}
  const mbPost = m => { if (mb.frame.contentWindow) mb.frame.contentWindow.postMessage(m, location.origin); };
  const mbLoad = () => { if (!mb.frame.getAttribute('src')) mb.frame.src = mb.frame.dataset.src; };
  const mbSafe = n => n.replace(/\//g, '／').replace(/\*/g, '＊');     // the game reads "/" and "*" as weight and count
  function mbSync(force) {
    if (!mb.ready || mb.running) return;
    const live = board.live, key = live.join('\n');
    if (!force && key === mb.key) return;
    mb.key = key; mb.map = new Map(live.map(n => [mbSafe(n), n]));
    mbPost({ type: 'names', names: live.map(n => `${mbSafe(n)}*1`) });
  }
  function mbRank(r) {
    if (r && mb.running) return;
    if (r) { mb.rank = r; try { localStorage.setItem('rcc-marble-rank', r); } catch (e) {} }
    $('#mbFirst').setAttribute('aria-checked', String(mb.rank === 'first'));
    $('#mbLast').setAttribute('aria-checked', String(mb.rank === 'last'));
  }
  function mbStop() {                   // a round given up: the marbles go back to the top
    mb.running = false; mb.fast = false; mbPost({ type: 'speed', value: speed });
    mbSync(true); idle();
  }
  addEventListener('message', e => {
    if (e.origin !== location.origin || e.source !== mb.frame.contentWindow) return;
    const m = e.data || {};
    if (m.source !== 'marble') return;
    if (m.type === 'focus') { if (modalEl.hidden) stage.focus({ preventScroll: true }); }
    else if (m.type === 'ready') { mb.ready = true; mb.key = null; mbPost({ type: 'speed', value: speed }); if (mode === 'marble') idle(); }
    else if (m.type === 'goal' && mb.running && !settling) {
      const name = mb.map.get(m.winner);
      if (!name || !board.live.includes(name)) { mbStop(); return; }
      sfx('ding'); settling = true; $('#spin').disabled = true;
      say(t('s.goal'), name);
      later(() => {
        settling = false; mb.running = false; mb.fast = false; mbPost({ type: 'speed', value: speed });
        if (mode === 'marble') showReveal(canOf(name));
      }, T(2500));
    }
  });
  [['#mbFirst', 'first'], ['#mbLast', 'last']].forEach(([id, r]) => $(id).addEventListener('click', e => { mbRank(r); release(e.currentTarget); }));

  // nothing is playing and nothing waits for a decision
  const quiet = () => !board.busy && !landing && !boardPending && !settling && !wheel.busy && !mb.running && revealEl.hidden;
  function idle() {
    const left = board.left, total = board.names.length;
    const blocked = board.editing || board.busy || landing;
    $('#rosterCount').textContent = `· ${names(total)}`;
    if (mode === 'wheel') {
      if (wheel.busy || settling) return;
      dealWheel();
      $('#spinLabel').textContent = t('btn.spin');
      $('#spin').disabled = !left || blocked;
    } else if (mode === 'marble') {
      if (mb.running || settling) return;
      mbSync();
      $('#spinLabel').textContent = t(mb.ready ? 'btn.roll' : 'btn.loading');
      $('#spin').disabled = !left || blocked || !mb.ready;
      if (!mb.ready) { say(t('s.loading')); return; }
    } else {
      $('#spinLabel').textContent = t('btn.light');
      $('#spin').disabled = !left || blocked;
    }
    $('#lbShuffle').disabled = left < 2 || blocked;
    if (board.editing) say(t('s.editing'), names(total));
    else if (!total) say(t('s.nonames'), t('bar.roster'));
    else if (!left) say(t('s.allpicked'), names(total));
    else say(t('s.ready'), t('n.leftof', { left, total }));
  }
  function setEditing(on) {
    if (board.busy || landing || !revealEl.hidden) return;
    if (on && sheet) { say(t('s.sheetlocked'), t('sh.locked')); return; }
    on = board.edit(on);
    const b = $('#lbEdit'); b.setAttribute('aria-pressed', String(on)); b.textContent = t(on ? 'btn.done' : 'btn.edit');
    if (!on) stage.focus({ preventScroll: true });
    idle();
  }

  // ---------- modes ----------
  const skipLabel = () => { $('#skip span').textContent = t(mode === 'marble' ? 'btn.ff' : 'btn.skip'); };
  function applyMode() {
    body.dataset.mode = mode; lightDirty = true;
    $('#modeWheel').setAttribute('aria-checked', String(mode === 'wheel'));
    $('#modeBoard').setAttribute('aria-checked', String(mode === 'board'));
    $('#modeMarble').setAttribute('aria-checked', String(mode === 'marble'));
    if (mode === 'marble') mbLoad();
    skipLabel();
    if (mode === 'board') board.render();      // render ends in idle()
    else { idle(); if (mode === 'wheel') renderLegend(); }
  }
  function setMode(m) {
    if (m === mode) return;
    if (!quiet()) { say(t('s.wait')); return; }
    if (board.editing) setEditing(false);
    cancel(pendingNext); pendingNext = null;
    board.clearWin();
    mode = m; try { localStorage.setItem('rcc-order-mode', m); } catch (e) {}
    applyMode();
  }
  [['#modeWheel', 'wheel'], ['#modeBoard', 'board'], ['#modeMarble', 'marble']].forEach(([id, m]) =>
    $(id).addEventListener('click', e => { setMode(m); release(e.currentTarget); }));

  // ---------- tools: edit in place; clearing needs a second, real click ----------
  function shuffleBoard() {
    if (mode !== 'board' || board.editing || !quiet()) return;
    SFX.unlock(); board.clearWin(); board.shuffle();
  }
  $('#lbShuffle').addEventListener('click', e => { release(e.currentTarget); shuffleBoard(); });
  $('#lbEdit').addEventListener('click', e => { release(e.currentTarget); setEditing(!board.editing); });
  function armed(btn, key, armedKey, run) {
    btn.addEventListener('click', e => {
      release(btn);
      if (!quiet()) return;
      if (btn.classList.contains('arm')) {
        if (e.detail === 0) return;               // a keyboard press never confirms
        clearTimeout(btn._t); btn.classList.remove('arm'); btn.textContent = t(key); run(); return;
      }
      btn.classList.add('arm'); btn.textContent = t(armedKey);
      btn._t = setTimeout(() => { btn.classList.remove('arm'); btn.textContent = t(key); }, 3000);
    });
  }
  armed($('#lbClear'), 'btn.clear', 'btn.clear2', () => { cancel(pendingNext); pendingNext = null; lastMark = null; Promise.resolve(board.clearMarks()).then(idle); });
  function picksText() {
    let n = 0;
    return `${t('copy.board')} · ${today()}\n` + board.marks.map(m => m.kind === 'here' ? `${++n}. ${m.name}` : `   ${m.name} (${t('copy.absent')})`).join('\n');
  }
  function copyText(txt, btn, key) {
    (navigator.clipboard ? navigator.clipboard.writeText(txt) : Promise.reject())
      .then(() => { if (btn) { btn.textContent = t('btn.copied'); setTimeout(() => btn.textContent = t(key), 1500); } })
      .catch(() => say(t('s.clip')));
  }
  $('#lbCopy').addEventListener('click', e => { const b = e.currentTarget; release(b); copyText(picksText(), b, 'btn.copy'); });

  // ---------- draw ----------
  function spin() {
    SFX.unlock();
    if (board.editing || !quiet() || !modalEl.hidden) return;
    cancel(pendingNext); pendingNext = null;
    if (!board.left) { idle(); return; }
    if (mode === 'board') { board.clearWin(); board.pick(); return; }
    if (mode === 'marble') {
      if (!mb.ready) return;
      mbSync(); mb.running = true; mb.fast = false;
      mbPost({ type: 'speed', value: speed }); mbPost({ type: 'start', rank: mb.rank });
      $('#spinLabel').textContent = t('btn.abort');
      say(t('s.rolling'), t(mb.rank === 'last' ? 'mb.last' : 'mb.first'));
      return;
    }
    dealWheel();
    if (deal.length) wheel.spin();
  }
  let guardUntil = 0;                 // Skip sits where Spin is: the second click of a double click on Skip is not a Spin
  $('#spin').addEventListener('click', e => {
    const b = e.currentTarget;
    if (performance.now() < guardUntil) { release(b); return; }
    // while the marbles roll the button stops the round; only a real click does, never a key
    if (mode === 'marble' && mb.running && !settling) { if (e.detail > 0) mbStop(); release(b); return; }
    spin(); release(b);
  });

  // ---------- reveal ----------
  const pc = $('#portrait'), pg = pc.getContext('2d');
  let pdpr = 1;
  function sizePortrait() { const d = Math.min(2, window.devicePixelRatio || 1); if (d !== pdpr || pc.width !== 520 * d) { pdpr = d; pc.width = 520 * d; pc.height = 560 * d; } }
  sizePortrait();
  const rv = { t: 0, squash: 0, running: false, last: 0 };
  function paintPortrait(now) {
    if (!rv.running) return;
    const dt = Math.min(.05, (now - rv.last) / 1000 || 0); rv.last = now; rv.t += dt;
    const can = revealCan || rv.can;
    pg.setTransform(pdpr, 0, 0, pdpr, 0, 0); pg.clearRect(0, 0, 520, 560);
    // the lamp's beam and an elliptical pool that fades out well inside the canvas
    const beam = pg.createLinearGradient(0, 0, 0, 500);
    beam.addColorStop(0, 'rgba(255,233,196,0)'); beam.addColorStop(1, 'rgba(255,233,196,.16)');
    pg.fillStyle = beam; pg.beginPath(); pg.moveTo(190, 0); pg.lineTo(330, 0); pg.lineTo(470, 500); pg.lineTo(50, 500); pg.closePath(); pg.fill();
    pg.save(); pg.translate(260, 478); pg.scale(1, .3);
    const pool = pg.createRadialGradient(0, 0, 8, 0, 0, 250);
    pool.addColorStop(0, 'rgba(255,233,196,.6)'); pool.addColorStop(1, 'rgba(255,233,196,0)');
    pg.fillStyle = pool; pg.beginPath(); pg.arc(0, 0, 250, 0, Math.PI * 2); pg.fill(); pg.restore();
    if (can) {
      const k = Math.min(1, rv.t * speed / 1.1), e = 1 - Math.pow(1 - k, 3);
      const sq = rv.squash, w = 240, h = w * (can.h / can.w);
      ART.drawCan(pg, can, 260, 470 - h / 2 * (1 - sq * .7), 0, w, h, { spin: reduced ? 0 : .5 * (1 - e), squash: sq, shadow: true, rim: 1 });
    }
    rv.raf = requestAnimationFrame(paintPortrait);
  }
  function fitName(el, maxW) {
    for (let s = 125; s >= 62; s -= 3) { el.style.fontStretch = s + '%'; if (el.scrollWidth <= maxW) return; }
    let size = parseFloat(getComputedStyle(el).fontSize);
    while (el.scrollWidth > maxW && size > 24) { size -= 4; el.style.fontSize = size + 'px'; }
  }
  function showReveal(can) {
    sizePortrait();
    revealCan = can; rv.can = can; rv.t = 0; rv.squash = 0;
    const [first, last] = ART.splitName(can.name);
    $('#rvGroup').textContent = t('pick.n', { n: board.marks.filter(m => m.kind === 'here').length + 1 });
    const f = $('#rvFirst'), l = $('#rvLast');
    f.className = ''; l.className = ''; f.style.fontSize = ''; l.style.fontSize = '';
    f.textContent = first; l.textContent = last;
    $('#rvNext').innerHTML = ''; $('#stamp').className = 'stamp'; $('#stamp').textContent = '';
    $('#rvKeys').classList.remove('on'); $('#undo').hidden = true;
    $('#here').disabled = $('#absent').disabled = false;
    revealEl.hidden = false;
    const maxW = $('.rv-text').clientWidth || innerWidth * .5;
    fitName(f, maxW); fitName(l, maxW);
    revealAt = performance.now();
    sfx('vacuum', 500);
    say(t('s.picked'), can.name);
    if (!rv.running) { rv.running = true; rv.last = performance.now(); cancelAnimationFrame(rv.raf); rv.raf = requestAnimationFrame(paintPortrait); }
    later(() => { if (revealCan === can) { f.classList.add('in'); sfx('sting'); rv.t = Math.max(rv.t, 1.2 / speed); } }, reduced ? 0 : T(1100));
    later(() => { if (revealCan === can) l.classList.add('in'); }, reduced ? 0 : T(1550));
    later(() => { if (revealCan === can) { $('#rvKeys').classList.add('on'); revealAt = -Infinity; } }, reduced ? 0 : T(1800));
  }
  function stamp(kind) {
    const st = $('#stamp'); st.textContent = t(kind === 'ok' ? 'stamp.present' : 'stamp.absent');
    st.className = 'stamp ' + kind; void st.offsetWidth; st.classList.add('go');
    sfx('stamp');
  }
  function holdBar(nx, ms) {
    const barEl = document.createElement('span'); barEl.className = 'bar'; nx.append(barEl);
    barEl.animate([{ transform: 'scaleX(1)' }, { transform: 'scaleX(0)' }], { duration: ms, easing: 'linear', fill: 'forwards' });
  }
  function crushCan() {
    const t0 = performance.now(), c0 = rv.can;
    const crush = now => { if (rv.can !== c0) return; const k = Math.min(1, (now - t0) / 320); rv.squash = .62 * k * k; if (k < 1) requestAnimationFrame(crush); };
    if (!reduced) requestAnimationFrame(crush); else rv.squash = .62;
  }
  const canDecide = () => revealCan && !revealEl.hidden && performance.now() - revealAt > (reduced ? 200 : T(1200));

  // ---------- winner, not here, undo ----------
  function markHere() {
    if (!canDecide()) return;
    const can = revealCan; revealCan = null;
    $('#here').disabled = $('#absent').disabled = true;
    stamp('ok'); setTimeout(() => sfx('popTop'), 110);
    boardPending = { name: can.name, kind: 'here' };
    lastMark = { kind: 'here', can };
    $('#undo').hidden = false;
    say(t('s.present'), can.name);
    const holdMs = HOLD(3000), nx = $('#rvNext'); nx.innerHTML = '';
    nx.append(board.left - 1 ? t('n.left', { n: board.left - 1 }) : t('all.picked'));
    holdBar(nx, holdMs);
    holdTimer = later(closeReveal, holdMs);
  }
  function closeReveal() {
    cancel(holdTimer); holdTimer = null;
    rv.running = false; revealEl.hidden = true;
    board.clearWin();
    return landPending().then(idle);
  }
  // the card is gone: now the picked name goes to the tray (on the board, its tile flies there)
  function landPending() {
    const p = boardPending;
    if (!p) return Promise.resolve();
    boardPending = null; landing = true;
    $('#spin').disabled = true; $('#lbShuffle').disabled = true;
    return Promise.resolve(board.mark(p.name, p.kind)).then(() => { landing = false; });
  }
  function markAbsent() {
    if (!canDecide()) return;
    const can = revealCan; revealCan = null;
    $('#here').disabled = $('#absent').disabled = true;
    stamp('no'); setTimeout(() => sfx('crush'), 90); crushCan();
    boardPending = { name: can.name, kind: 'absent' };
    lastMark = { kind: 'absent', can };
    $('#undo').hidden = false;
    cancel(absentTimer);
    absentTimer = later(() => {
      absentTimer = null;
      rv.running = false; revealEl.hidden = true; board.clearWin();
      landPending().then(() => {
        idle();
        if (!board.left) return;
        say(t('s.absent'), t('n.left', { n: board.left }));
        if (mode !== 'board') return;                 // the wheel waits for the next spin
        const again = () => { pendingNext = null; if (mode === 'board' && quiet() && !board.editing) board.pick(); };
        if (performance.now() - skipAt < 600) { again(); skip(true); }       // skipped through the stamp: straight to the next name
        else pendingNext = later(again, T(700));
      });
    }, T(1300));
  }
  function undo() {
    if (board.editing) return;
    const m = lastMark;
    if (holdTimer && m && m.kind === 'here') {
      // still on the name: take the mark back and decide again
      cancel(holdTimer); holdTimer = null;
      boardPending = null;
      revealCan = m.can; revealAt = 0; lastMark = null;
      $('#stamp').className = 'stamp'; $('#rvNext').innerHTML = ''; $('#undo').hidden = true;
      $('#here').disabled = $('#absent').disabled = false;
      say(t('s.undone'), m.can.name);
      return;
    }
    if (absentTimer && m && m.kind === 'absent') {
      cancel(absentTimer); absentTimer = null;
      boardPending = null;
      rv.squash = 0; revealCan = m.can; revealAt = 0; lastMark = null;
      $('#stamp').className = 'stamp'; $('#undo').hidden = true; $('#here').disabled = $('#absent').disabled = false;
      say(t('s.undone'), m.can.name);
      return;
    }
    // otherwise take back the most recent mark (and stop a re-pick that has not started yet)
    if (!quiet()) return;
    cancel(pendingNext); pendingNext = null;
    const marks = board.marks, lastM = marks[marks.length - 1];
    if (!lastM) return;
    lastMark = null;
    Promise.resolve(board.unmark(lastM.name)).then(() => { idle(); say(t('s.undone'), lastM.name); });
  }
  function proceed() { if (holdTimer) closeReveal(); }
  $('#here').addEventListener('click', e => { markHere(); release(e.currentTarget); });
  $('#absent').addEventListener('click', e => { markAbsent(); release(e.currentTarget); });
  $('#undo').addEventListener('click', e => { undo(); release(e.currentTarget); });

  // ---------- skip ----------
  // ends what is playing now with the result it was going to give (the board draws its winner before the lights,
  // the wheel runs the same ball physics to the end), then runs the waiting beats up to the next decision
  function flush() {
    for (let n = 0; pend.size && n < 16; n++) { const [id, fn] = pend.entries().next().value; clearTimeout(id); pend.delete(id); fn(); }
  }
  function skippable() {
    if (!modalEl.hidden) return false;
    if (pend.size) return true;
    if (mode === 'marble') return mb.running && !mb.fast && !settling;      // marbles cannot be skipped, only sped up
    return mode === 'wheel' ? !!wheel.canSkip : !!board.canSkip;
  }
  let skipAt = -1e9;
  function skip(force) {
    if (!force && performance.now() - skipAt < 450) return false;   // a double click must not land on the next decision
    if (!skippable() || !keys.hidden) return false;
    let did = false;
    for (let n = 0; n < 4; n++) {
      let step = false;
      if (mode === 'wheel' && wheel.canSkip) { step = wheel.skip(); ts = 1; }
      else if (mode === 'board' && board.canSkip) step = board.skip();
      else if (mode === 'marble' && mb.running && !mb.fast && !settling) { mb.fast = true; mbPost({ type: 'speed', value: 5 }); say(t('s.fast'), t(mb.rank === 'last' ? 'mb.last' : 'mb.first')); step = true; }
      if (pend.size) { flush(); step = true; }
      if (!step) break;
      did = true;
    }
    if (did) { skipAt = performance.now(); guardUntil = skipAt + 450; }
    if (did) document.getAnimations().forEach(a => { if (a.effect && a.effect.target && a.effect.target.closest && a.effect.target.closest('#reveal')) a.finish(); });
    return did;
  }
  $('#skip').addEventListener('click', e => { SFX.unlock(); skip(); release(e.currentTarget); });

  // ---------- controls ----------
  function setSpeed(v) {
    speed = Math.max(.5, Math.min(3, Math.round(v * 4) / 4));
    try { localStorage.setItem('rcc-speed', speed); } catch (e) {}
    $('#speed').value = speed; $('#speedOut').textContent = `${speed}×`;
    board.setSpeed(speed);
    if (!mb.fast) mbPost({ type: 'speed', value: speed });
  }
  $('#speed').addEventListener('input', e => setSpeed(+e.target.value));
  $('#speed').addEventListener('change', e => release(e.target));
  const labelSound = () => { const b = $('#sound'); b.setAttribute('aria-pressed', String(SFX.on)); b.textContent = `${t('bar.sound')}: ${t(SFX.on ? 'on' : 'off')}`; };
  function toggleSound() { SFX.unlock(); SFX.toggle(); labelSound(); }
  $('#sound').addEventListener('click', e => { toggleSound(); release(e.currentTarget); });
  function toggleFull() {
    const d = document;
    if (d.fullscreenElement) d.exitFullscreen && d.exitFullscreen();
    else d.documentElement.requestFullscreen && d.documentElement.requestFullscreen().catch(() => {});
  }
  $('#full').addEventListener('click', e => { toggleFull(); release(e.currentTarget); });
  document.addEventListener('fullscreenchange', () => { body.classList.toggle('presenting', !!document.fullscreenElement); lightDirty = true; });
  let idleT = null;
  addEventListener('pointermove', () => { body.classList.remove('idle'); clearTimeout(idleT); idleT = setTimeout(() => body.classList.add('idle'), 2200); });
  const keys = $('#keys');
  $('#keysBtn').addEventListener('click', () => { keys.hidden = false; $('#keysClose').focus(); });
  $('#keysClose').addEventListener('click', () => { keys.hidden = true; stage.focus(); });

  // ---------- the names sheet: one name per line ----------
  const rText = $('#rText');
  const norm = s => String(s == null ? '' : s).replace(/\s+/g, ' ').trim();
  const cleanLine = s => norm(String(s).replace(/^\s*(?:[-*•·–]|\d+[.)])\s+/, '').replace(/[,;]+\s*$/, '')).slice(0, 40).trim();
  function parseNames(text) {
    const seen = new Set(), list = [];
    let dupes = 0;
    for (const line of text.split(/\r?\n/)) {
      const n = cleanLine(line);
      if (!n) continue;
      if (seen.has(n.toLowerCase())) { dupes++; continue; }
      seen.add(n.toLowerCase()); list.push(n);
    }
    return { list, dupes };
  }
  const sheetCount = () => { const { list, dupes } = parseNames(rText.value); $('#rCount').textContent = names(list.length) + (dupes ? ` · ${t('r.dupes', { n: dupes })}` : ''); };
  function openNames() {
    if (!quiet()) { say(t('s.wait')); return; }
    if (board.editing) setEditing(false);
    cancel(pendingNext); pendingNext = null;
    rText.value = board.names.join('\n'); sheetCount();
    $('#shUrl').value = sheet ? sheet.url : DEFAULT_SHEET; sheetUi();
    modalEl.hidden = false; (sheet ? $('#shOff') : rText).focus();
  }
  function closeNames() { modalEl.hidden = true; stage.focus({ preventScroll: true }); }
  function saveNames() {
    if (sheet) return;
    const { list, dupes } = parseNames(rText.value);
    lastMark = null;
    closeNames();
    board.syncNames(list);                        // marks stay on the names that are still listed
    idle();
    say(t('s.rostersaved'), names(list.length) + (dupes ? ` · ${t('r.dupes', { n: dupes })}` : ''));
  }
  rText.addEventListener('input', sheetCount);
  $('#openRoster').addEventListener('click', e => { release(e.currentTarget); openNames(); });
  $('#rCancel').addEventListener('click', closeNames);
  $('#rSave').addEventListener('click', saveNames);
  modalEl.addEventListener('keydown', e => {
    if (e.key === 'Escape') { e.preventDefault(); closeNames(); }
    else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); saveNames(); }
  });
  modalEl.addEventListener('pointerdown', e => { if (e.target === modalEl) closeNames(); });

  // ---------- Google Sheet: the names follow a shared sheet ----------
  // The sheet must be readable by anyone with the link. DEFAULT_SHEET is connected on its own on every visit;
  // a browser that disconnects it, or connects another sheet, remembers that choice instead.
  // The page reads the sheet every few seconds and applies a change between draws, never during one.
  // A name that has been drawn stays in the tray even if its row later leaves the sheet.
  const SHEET_KEY = 'rcc-sheet', POLL = 5000;
  const DEFAULT_SHEET = 'https://docs.google.com/spreadsheets/d/1rCr-2pDwBSsbORDzMuUL-iYOVC6_D1qJRXr0KFLqzLg/edit?gid=82848643#gid=82848643';
  let sheet = null, sheetNext = null, sheetState = 'ok', sheetBusy = false;
  // what the sheet says about each label: { top: the name, sub: the lab }. The board prints it on the tiles.
  const META_KEY = 'rcc-sheet-meta';
  let sheetMeta = {};
  try { const v = JSON.parse(localStorage.getItem(META_KEY)); if (v && typeof v === 'object') sheetMeta = v; } catch (e) {}
  function parseSheetUrl(s) {
    const m = /\/spreadsheets\/d\/([\w-]{20,})/.exec(String(s)); if (!m) return null;
    const g = /[?#&]gid=(\d+)/.exec(s);
    return { id: m[1], gid: g ? g[1] : '', url: String(s).trim() };
  }
  sheet = parseSheetUrl(DEFAULT_SHEET);
  try { const v = JSON.parse(localStorage.getItem(SHEET_KEY)); if (v && v.off) sheet = null; else if (v && parseSheetUrl(v.url)) sheet = parseSheetUrl(v.url); } catch (e) {}
  function parseCsv(text) {
    const rows = []; let row = [], cell = '', q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += c; }
      else if (c === '"') q = true;
      else if (c === ',') { row.push(cell); cell = ''; }
      else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cell); rows.push(row); row = []; cell = ''; }
      else cell += c;
    }
    if (cell || row.length) { row.push(cell); rows.push(row); }
    return rows;
  }
  // one label per row with a name. The first row of a name keeps the plain name, so its label never changes when a
  // namesake registers later; later namesakes add their lab or year, then a number.
  function sheetNames(rows) {
    const head = (rows[0] || []).map(h => norm(h).toLowerCase());
    const col = (...keys) => { for (const k of keys) { const i = head.indexOf(k); if (i >= 0) return i; } return -1; };
    const ni = col('name', '이름', '성명', '성함');
    if (ni < 0) throw new Error('nocol');
    const extra = [col('lab_display'), col('lab', '연구실'), col('affiliation', '소속'), col('grad_year', '졸업연도', '기수')].filter(i => i >= 0);
    const under = [col('lab_display'), col('lab', '연구실'), col('affiliation', '소속'), col('staff_role')].filter(i => i >= 0);
    const seen = new Set(), out = [], meta = {};
    for (const r of rows.slice(1)) {
      const name = norm(r[ni]).slice(0, 40).trim();
      if (!name) continue;
      let label = name;
      if (seen.has(label.toLowerCase())) { const x = extra.map(i => norm(r[i])).find(Boolean); if (x) label = `${name} ${x}`.slice(0, 40).trim(); }
      let no = '';
      for (let k = 2, base = label; seen.has(label.toLowerCase()); k++) { label = `${base.slice(0, 36).trim()} ${k}`; no = ` ${k}`; }
      seen.add(label.toLowerCase()); out.push(label);
      meta[label] = { top: name, sub: ((under.map(i => norm(r[i])).find(Boolean) || '') + no).trim() };
    }
    out.meta = meta;
    return out;
  }
  async function fetchSheet(s) {
    const u = `https://docs.google.com/spreadsheets/d/${s.id}/gviz/tq?tqx=out:csv&headers=1${s.gid ? `&gid=${s.gid}` : ''}`;
    const ac = new AbortController(), to = setTimeout(() => ac.abort(), 8000);
    try {
      const r = await fetch(u, { cache: 'no-store', credentials: 'omit', signal: ac.signal });
      if (!r.ok || !/text\/csv/.test(r.headers.get('content-type') || '')) throw new Error('access');
      return sheetNames(parseCsv(await r.text()));
    } finally { clearTimeout(to); }
  }
  function sheetLabel() {
    const tag = $('#sheetTag');
    tag.hidden = !sheet; tag.className = sheetState === 'err' ? 'err' : '';
    tag.textContent = sheet ? ` ${t(sheetState === 'err' ? 'sh.tagerr' : 'sh.tag')}` : '';
  }
  async function pollSheet() {
    if (!sheet || sheetBusy || document.hidden) return;
    sheetBusy = true;
    const s = sheet;
    try {
      const list = await fetchSheet(s);
      if (sheet === s) { sheetState = 'ok'; if (list.length) sheetNext = list; }
    } catch (e) { if (sheet === s) sheetState = 'err'; }
    sheetBusy = false;
    sheetLabel(); applySheet();
  }
  function applySheet() {
    if (!sheet || !sheetNext || !quiet() || board.editing || !modalEl.hidden || pendingNext) return;
    const next = sheetNext; sheetNext = null;
    const old = board.names, has = new Set(next), was = new Set(old), marked = new Set(board.marks.map(m => m.name));
    const kept = old.filter(n => has.has(n) || marked.has(n)), fresh = next.filter(n => !was.has(n));
    const a = fresh.length, r = old.length - kept.length;
    // labels of drawn names whose rows have left the sheet keep what was known about them
    const meta = { ...next.meta };
    for (const n of kept) if (!meta[n] && sheetMeta[n]) meta[n] = sheetMeta[n];
    const metaChanged = JSON.stringify(meta) !== JSON.stringify(sheetMeta);
    if (metaChanged) { sheetMeta = meta; try { localStorage.setItem(META_KEY, JSON.stringify(meta)); } catch (e) {} }
    if (!a && !r) { if (metaChanged) board.render(); return; }
    lastMark = null;
    board.syncNames(kept.concat(fresh));          // names keep their places; new ones join at the end
    idle();
    say(t('s.sheetsync'), t('sh.delta', { a, r }));
  }
  function sheetUi(msg, err) {
    const on = !!sheet, st = $('#shStatus');
    $('#shUrl').readOnly = on; $('#shConnect').hidden = on; $('#shOff').hidden = !on;
    rText.readOnly = on; $('#rSave').hidden = on; $('#rHint').hidden = on;
    st.className = 'hint' + (err ? ' err' : '');
    st.textContent = msg !== undefined ? msg : on ? t('sh.on', { n: names(board.names.length) }) : '';
  }
  async function connectSheet() {
    const s = parseSheetUrl($('#shUrl').value);
    if (!s) { sheetUi(t('sh.badurl'), true); return; }
    sheetUi(t('sh.loading'));
    $('#shConnect').disabled = true;
    let list = null, why = 'sh.fail';
    try { list = await fetchSheet(s); if (!list.length) { list = null; why = 'sh.empty'; } }
    catch (e) { if (e && e.message === 'nocol') why = 'sh.nocol'; }
    $('#shConnect').disabled = false;
    if (modalEl.hidden) return;
    if (!list) { sheetUi(t(why), true); return; }
    sheet = s; sheetNext = list; sheetState = 'ok';
    try { localStorage.setItem(SHEET_KEY, JSON.stringify({ url: s.url })); } catch (e) {}
    closeNames(); sheetLabel(); applySheet();
  }
  function disconnectSheet() {
    sheet = null; sheetNext = null; sheetState = 'ok';
    try { localStorage.setItem(SHEET_KEY, JSON.stringify({ off: true })); } catch (e) {}
    sheetLabel(); sheetUi(); $('#shUrl').focus();
  }
  $('#shConnect').addEventListener('click', connectSheet);
  $('#shOff').addEventListener('click', disconnectSheet);
  $('#shUrl').addEventListener('keydown', e => { if (e.key === 'Enter' && !sheet) { e.preventDefault(); connectSheet(); } });
  setInterval(pollSheet, POLL);
  setInterval(applySheet, 1000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) pollSheet(); });

  // ---------- performance: a render-resolution governor ----------
  // Canvas modules size their backing stores from devicePixelRatio, so capping it here lowers their cost.
  // Auto steps the cap down when frames run slow for a while and back up when they are fast again.
  const NATIVE_DPR = window.devicePixelRatio || 1;
  const STEPS = [Math.min(2, NATIVE_DPR), Math.min(1.5, NATIVE_DPR), 1, .75];
  let quality = 'auto', qStep = 0, slowFor = 0, fastFor = 0, ema = 1 / 60;
  try { quality = ['auto', 'high', 'low'].includes(localStorage.getItem('rcc-quality')) ? localStorage.getItem('rcc-quality') : 'auto'; } catch (e) {}
  try { Object.defineProperty(window, 'devicePixelRatio', { configurable: true, get: () => STEPS[qStep] }); } catch (e) {}
  function setQuality(q) {
    quality = q; try { localStorage.setItem('rcc-quality', q); } catch (e) {}
    qStep = q === 'high' ? 0 : q === 'low' ? 2 : qStep;
    slowFor = fastFor = 0; labelQuality(); sizePortrait();
  }
  const labelQuality = () => { $('#quality').textContent = `${t('bar.quality')}: ${t('q.' + quality)}`; };
  $('#quality').addEventListener('click', e => { setQuality({ auto: 'high', high: 'low', low: 'auto' }[quality]); release(e.currentTarget); });
  function govern(rdt) {
    if (document.hidden) return;
    ema += (rdt - ema) * .08;
    if (quality !== 'auto') return;
    if (ema > 1 / 42) { slowFor += rdt; fastFor = 0; } else if (ema < 1 / 57) { fastFor += rdt; slowFor = 0; } else { slowFor = fastFor = 0; }
    if (slowFor > 1.5 && qStep < STEPS.length - 1) { qStep++; slowFor = 0; }
    if (fastFor > 8 && qStep > 0) { qStep--; fastFor = 0; }
  }

  // ---------- language ----------
  function relabel() {
    labelSound(); labelQuality(); sheetLabel();
    $('#lbEdit').textContent = t(board.editing ? 'btn.done' : 'btn.edit');
    if (!$('#lbClear').classList.contains('arm')) $('#lbClear').textContent = t('btn.clear');
    renderLegend();
    if (mode === 'marble' && mb.running) $('#spinLabel').textContent = t('btn.abort');
    skipLabel();
    if (mode === 'board') board.render(); else idle();
  }
  $('#lang').addEventListener('click', e => { I18N.set(I18N.lang === 'ko' ? 'en' : 'ko'); release(e.currentTarget); });
  I18N.onChange(relabel);

  addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('.sheet')) return;
    if (!modalEl.hidden) return;
    const k = e.key;
    if (!keys.hidden) { if (k === 'Escape' || k === '?') keys.hidden = true; return; }
    if (e.target.tagName === 'INPUT' && e.target.type === 'range') { if (k === ' ' || k === 'Enter') release(e.target); else return; }
    else if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.repeat && (k === ' ' || k === 'Enter' || k === 'ArrowRight' || k === 'PageDown')) { e.preventDefault(); return; }
    SFX.unlock();
    const lower = k.length === 1 ? k.toLowerCase() : k;
    if (k === 'Escape') { if (board.editing) { setEditing(false); e.preventDefault(); } return; }
    if (lower === 'f') { toggleFull(); e.preventDefault(); return; }
    if (lower === 'm') { toggleSound(); e.preventDefault(); return; }
    if (k === '[' || k === '-') { setSpeed(speed - .25); e.preventDefault(); return; }
    if (k === ']' || k === '=' || k === '+') { setSpeed(speed + .25); e.preventDefault(); return; }
    if (lower === '?') { keys.hidden = false; e.preventDefault(); return; }
    if (lower === 'k') { if (!e.repeat) skip(); e.preventDefault(); return; }
    if ((k === ' ' || k === 'Enter') && e.target === skipBtn) { skip(); release(skipBtn); e.preventDefault(); return; }
    if (lower === 'z' || (k === 'Backspace' && !revealEl.hidden)) { undo(); e.preventDefault(); return; }
    if (lower === 'r' && revealEl.hidden) { openNames(); e.preventDefault(); return; }
    if (lower === 's' && mode === 'board' && revealEl.hidden) { shuffleBoard(); e.preventDefault(); return; }
    if (!revealEl.hidden) {
      if (lower === 'p' || lower === 'h') { markHere(); e.preventDefault(); }
      else if (lower === 'a' || lower === 'x') { markAbsent(); e.preventDefault(); }
      else if ((k === ' ' || k === 'Enter' || k === 'ArrowRight') && holdTimer) { if (e.target.tagName === 'BUTTON') release(e.target); proceed(); e.preventDefault(); }
      return;
    }
    if (k === ' ' || k === 'Enter' || k === 'ArrowRight' || k === 'PageDown') {
      // Space and Enter always drive the game; they never re-press whatever button was clicked last
      if (e.target.tagName === 'BUTTON') release(e.target);
      spin();
      e.preventDefault();
    }
  });
  addEventListener('pointerdown', () => SFX.unlock(), { capture: true });
  // a hidden tab stops drawing frames, so the looping sounds would hold their last level: pause the audio instead
  document.addEventListener('visibilitychange', () => SFX.pause(document.hidden));

  // ---------- the loop: time, light, sound ----------
  const bulbRows = [...document.querySelectorAll('.bulbs')];
  bulbRows.forEach(row => { for (let i = 0; i < 18; i++) row.append(document.createElement('i')); });
  const bulbs = bulbRows.map(row => [...row.children]);
  const house = $('#house'), bars = [...document.querySelectorAll('.bars i')];
  let last = performance.now(), ts = 1, drama = 0, shownDrama = -1, beat = 0, lightsDown = false, bulbKey = '', lightT = 0, skipShown = false;
  const skipBtn = $('#skip');
  // the house light is centred on whatever the room is looking at; measured only when the layout changes
  function lightCenter() {
    const r = $(mode === 'wheel' ? '.wheelbox' : mode === 'board' ? '.boardbox' : '.marblebox').getBoundingClientRect();
    if (!r.width) return;
    house.style.setProperty('--cx', ((r.left + r.width / 2) / innerWidth * 100).toFixed(1) + '%');
    house.style.setProperty('--cy', ((r.top + r.height / 2) / innerHeight * 100).toFixed(1) + '%');
    lightDirty = false;
  }
  function frame(now) {
    const rdt = Math.min(.05, (now - last) / 1000); last = now;
    govern(rdt);
    const dt = rdt * speed;
    let d = 0;
    if (mode === 'wheel') { const want = 1 - (wheel.wantSlow || 0); ts += (want - ts) * (1 - Math.exp(-dt * 12)); wheel.step(dt * ts, dt); d = wheel.drama || 0; }
    else { ts = 1; board.step(dt); d = board.drama; }
    if (!revealEl.hidden) d = 1;
    drama += (d - drama) * (1 - Math.exp(-rdt * 5));
    // light and letterbox: written to their own layers, and only when the value moves
    const dq = Math.round(drama * 100) / 100;
    if (dq !== shownDrama) {
      shownDrama = dq;
      house.style.opacity = (dq * .6).toFixed(2);
      for (const b of bars) b.style.transform = `scaleY(${dq})`;
      const down = dq > .35;
      if (down !== lightsDown) { lightsDown = down; body.classList.toggle('lightsdown', down); }
    }
    if (SFX.slow) SFX.slow(ts);
    lightT += rdt;
    if (lightDirty || lightT > 1) { lightT = 0; if (dq > 0 || lightDirty) lightCenter(); }
    const sk = skippable();
    if (sk !== skipShown) { skipShown = sk; skipBtn.hidden = !sk; body.classList.toggle('canskip', sk); if (!sk && document.activeElement === skipBtn) stage.focus({ preventScroll: true }); }
    // heartbeat while the camera is close
    if (drama > .55 && !reduced) { beat += rdt * (1.2 + drama * .6); if (beat >= 1) { beat = 0; sfx('heart', drama); } } else beat = .6;
    // bulbs: a chase when idle, dark when the room is; touched only when the pattern changes
    const k = Math.floor(now / 140), allOff = drama > .5, key = allOff ? 'off' : String(k % 3);
    if (key !== bulbKey) {
      bulbKey = key;
      bulbs.forEach((row, ri) => row.forEach((b, i) => b.classList.toggle('on', !allOff && (reduced || (i + k + ri) % 3 === 0))));
    }
    requestAnimationFrame(frame);
  }

  I18N.apply();
  labelSound(); labelQuality();
  setSpeed(speed);
  board.load(SAMPLE);
  mbRank();
  applyMode();
  sheetLabel(); pollSheet();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (mode === 'wheel' && !wheel.busy && !settling) renderLegend(); });
  requestAnimationFrame(frame);
  if (location.hash === '#debug') window.__draw = {
    wheel, board, skip, mb, get deal() { return deal.slice(); }, get mode() { return mode; },
    tick(n = 60) { for (let i = 0; i < n; i++) { if (mode === 'wheel') wheel.step(1 / 60, 1 / 60); else board.step(1 / 60); } },
  };
})();
