// UI language: Korean (default) or English. Static labels carry data-i18n keys; scripts call I18N.t(key, vars).
// Names are data and are never translated.
window.I18N = (() => {
  const KEY = 'rcc-lang';
  const D = {
    en: {
      'mode.wheel': 'Wheel', 'mode.board': 'Board', 'mode.marble': 'Marbles',
      'btn.roll': 'Roll', 'btn.ff': 'Fast forward', 'btn.loading': 'Loading', 'btn.abort': 'Stop', 's.rolling': 'MARBLES ROLLING', 's.goal': 'GOAL', 's.loading': 'LOADING', 's.fast': 'FAST FORWARD',
      'mb.first': 'First wins', 'mb.last': 'Last wins',
      'btn.spin': 'Spin', 'btn.light': 'Light up',
      'btn.present': 'Winner', 'btn.absent': 'Not here', 'btn.undo': 'Undo',
      'btn.shuffle': 'Shuffle', 'btn.edit': 'Edit names', 'btn.done': 'Done', 'btn.clear': 'Clear picks', 'btn.clear2': 'Press again to clear',
      'btn.copy': 'Copy picks', 'btn.copied': 'Copied', 'btn.close': 'Close', 'add.name': 'Add name',
      'bar.roster': 'Names', 'bar.sound': 'Sound', 'bar.speed': 'Speed', 'bar.full': 'Full screen', 'bar.keys': 'Keys',
      'bar.quality': 'Quality', 'q.auto': 'Auto', 'q.high': 'High', 'q.low': 'Low', 'on': 'on', 'off': 'off', 'bar.lang': '한국어',
      'tray.picked': 'WINNERS', 'tray.absent': 'Not here', 'plate': 'LUCKY DRAW',
      'list.onwheel': 'On the wheel', 'list.sample': '{n} of the {left} names left are on the wheel. A new {n} are dealt for every spin.',
      's.ready': 'READY', 's.ball': 'BALL IN PLAY', 's.slow': 'TOO SLOW', 's.landed': 'NUMBER {n}',
      's.picked': 'PICKED', 's.present': 'WINNER', 's.absent': 'NOT HERE', 's.undone': 'UNDONE',
      's.allpicked': 'ALL PICKED', 's.nonames': 'NO NAMES', 's.editing': 'EDITING', 's.lights': 'LIGHTS ON', 's.shuffling': 'SHUFFLING',
      's.clip': 'CLIPBOARD BLOCKED', 's.onboard': 'ALREADY LISTED', 's.wait': 'ONE MOMENT', 's.power': 'POWER ON', 's.rostersaved': 'NAMES SAVED',
      'stamp.present': 'WINNER', 'stamp.absent': 'NOT HERE',
      'n.names': '{n} names', 'n.name': '{n} name', 'n.left': '{n} left', 'n.leftof': '{left} of {total} left',
      'pick.n': 'Winner {n}', 'all.picked': 'All picked',
      'btn.skip': 'Skip', 'keys.k': 'Skip (marbles: fast forward)',
      'keys.space': 'Spin · Light up · Roll · Next', 'keys.p': 'Winner', 'keys.a': 'Not here, draw again', 'keys.z': 'Undo', 'keys.s': 'Shuffle the board',
      'keys.f': 'Full screen', 'keys.m': 'Sound', 'keys.speed': 'Slower · faster', 'keys.r': 'Names',
      'copy.board': 'Lucky draw', 'copy.absent': 'not here',
      'r.title': 'Names', 'r.hint': 'One name per line. Names that are still on the list keep their marks.',
      'r.cancel': 'Cancel', 'r.save': 'Save', 'r.dupes': '{n} duplicates left out',
      'sh.label': 'Google Sheet', 'sh.ph': 'Paste the sheet link', 'sh.connect': 'Connect', 'sh.off': 'Disconnect', 'sh.loading': 'Reading the sheet…',
      'sh.badurl': 'That is not a Google Sheets link.', 'sh.fail': 'Could not read the sheet. Check that it is shared as "Anyone with the link can view".',
      'sh.nocol': 'No "name" column found in the first row.', 'sh.empty': 'The sheet has no names yet.',
      'sh.on': 'Connected · {n} · checked every 5 seconds. The names now come from the sheet; drawn names stay drawn.',
      'sh.tag': '· sheet live', 'sh.tagerr': '· sheet offline', 's.sheetsync': 'NAMES UPDATED', 'sh.delta': '{a} joined · {r} left',
      's.sheetlocked': 'SHEET CONNECTED', 'sh.locked': 'Change names in the sheet',
    },
    ko: {
      'mode.wheel': '룰렛', 'mode.board': '보드', 'mode.marble': '구슬',
      'btn.roll': '굴리기', 'btn.ff': '빨리 감기', 'btn.loading': '불러오는 중', 'btn.abort': '중단', 's.rolling': '구슬 굴러가는 중', 's.goal': '골인', 's.loading': '불러오는 중', 's.fast': '빨리 감기',
      'mb.first': '1등 당첨', 'mb.last': '꼴찌 당첨',
      'btn.spin': '돌리기', 'btn.light': '뽑기',
      'btn.present': '당첨', 'btn.absent': '부재', 'btn.undo': '되돌리기',
      'btn.shuffle': '섞기', 'btn.edit': '이름 편집', 'btn.done': '완료', 'btn.clear': '결과 지우기', 'btn.clear2': '한 번 더 누르면 지워집니다',
      'btn.copy': '결과 복사', 'btn.copied': '복사됨', 'btn.close': '닫기', 'add.name': '이름 추가',
      'bar.roster': '명단', 'bar.sound': '소리', 'bar.speed': '속도', 'bar.full': '전체 화면', 'bar.keys': '단축키',
      'bar.quality': '화질', 'q.auto': '자동', 'q.high': '높음', 'q.low': '낮음', 'on': '켜짐', 'off': '꺼짐', 'bar.lang': 'English',
      'tray.picked': '당첨자', 'tray.absent': '부재', 'plate': '경품 추첨',
      'list.onwheel': '룰렛에 오른 이름', 'list.sample': '남은 {left}명 중 {n}명이 룰렛에 올랐습니다. 돌릴 때마다 {n}명을 새로 뽑아 올립니다.',
      's.ready': '준비', 's.ball': '공이 도는 중', 's.slow': '너무 약함', 's.landed': '{n}번',
      's.picked': '뽑혔다', 's.present': '당첨', 's.absent': '부재', 's.undone': '되돌림',
      's.allpicked': '모두 뽑힘', 's.nonames': '이름 없음', 's.editing': '편집 중', 's.lights': '뽑는 중', 's.shuffling': '섞는 중',
      's.clip': '복사 차단됨', 's.onboard': '이미 있음', 's.wait': '잠시만', 's.power': '전원 켜짐', 's.rostersaved': '명단 저장됨',
      'stamp.present': '당첨', 'stamp.absent': '부재',
      'n.names': '{n}명', 'n.name': '{n}명', 'n.left': '{n}명 남음', 'n.leftof': '{total}명 중 {left}명 남음',
      'pick.n': '{n}번째 당첨', 'all.picked': '모두 뽑힘',
      'btn.skip': '건너뛰기', 'keys.k': '건너뛰기 (구슬: 빨리 감기)',
      'keys.space': '돌리기 · 뽑기 · 굴리기 · 다음', 'keys.p': '당첨', 'keys.a': '부재, 다시 뽑기', 'keys.z': '되돌리기', 'keys.s': '보드 섞기',
      'keys.f': '전체 화면', 'keys.m': '소리', 'keys.speed': '느리게 · 빠르게', 'keys.r': '명단',
      'copy.board': '경품 추첨', 'copy.absent': '부재',
      'r.title': '명단', 'r.hint': '한 줄에 한 명씩 적습니다. 명단에 그대로 남는 이름은 당첨·부재 표시가 유지됩니다.',
      'r.cancel': '취소', 'r.save': '저장', 'r.dupes': '중복 {n}개 제외',
      'sh.label': 'Google 시트', 'sh.ph': '시트 링크 붙여넣기', 'sh.connect': '연결', 'sh.off': '연결 해제', 'sh.loading': '시트를 읽는 중…',
      'sh.badurl': 'Google 시트 링크가 아닙니다.', 'sh.fail': '시트를 읽지 못했습니다. "링크가 있는 모든 사용자 보기"로 공유되어 있는지 확인하세요.',
      'sh.nocol': '첫 행에서 name(이름) 열을 찾지 못했습니다.', 'sh.empty': '시트에 아직 이름이 없습니다.',
      'sh.on': '연결됨 · {n} · 5초마다 확인합니다. 명단은 시트를 따라가고, 이미 뽑힌 이름은 그대로 남습니다.',
      'sh.tag': '· 시트 연결됨', 'sh.tagerr': '· 시트 끊김', 's.sheetsync': '명단 갱신', 'sh.delta': '{a}명 추가 · {r}명 제외',
      's.sheetlocked': '시트 연결 중', 'sh.locked': '명단은 시트에서 수정합니다',
    },
  };
  let lang = 'ko';
  try { lang = localStorage.getItem(KEY) === 'en' ? 'en' : 'ko'; } catch (e) {}
  const listeners = [];
  function t(key, vars) {
    const v = (D[lang] && D[lang][key] !== undefined ? D[lang][key] : D.en[key]);
    if (v === undefined) return key;
    if (typeof v !== 'string') return v;
    return vars ? v.replace(/\{(\w+)\}/g, (m, k) => (vars[k] !== undefined ? vars[k] : m)) : v;
  }
  // counts: English needs singular/plural, Korean does not
  const count = (n, one, many) => t(n === 1 ? one : many, { n });
  function apply(root = document) {
    root.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
    root.querySelectorAll('[data-i18n-ph]').forEach(el => { el.setAttribute('placeholder', t(el.dataset.i18nPh)); });
    root.querySelectorAll('[data-i18n-label]').forEach(el => { el.setAttribute('aria-label', t(el.dataset.i18nLabel)); });
    document.documentElement.lang = lang;
    document.title = t('plate').replace(/\b\w+/g, w => w[0] + w.slice(1).toLowerCase());
    document.body && document.body.classList.toggle('ko', lang === 'ko');
    // Korean faces load only when Korean is chosen
    if (lang === 'ko' && !document.getElementById('koFonts')) {
      const l = document.createElement('link'); l.id = 'koFonts'; l.rel = 'stylesheet';
      l.href = 'https://fonts.googleapis.com/css2?family=Black+Han+Sans&family=Noto+Sans+KR:wght@500;700;900&display=swap';
      document.head.append(l);
    }
  }
  function set(l) {
    lang = l === 'ko' ? 'ko' : 'en';
    try { localStorage.setItem(KEY, lang); } catch (e) {}
    apply(); listeners.forEach(f => f(lang));
  }
  return { t, count, apply, set, onChange: f => listeners.push(f), get lang() { return lang; } };
})();
