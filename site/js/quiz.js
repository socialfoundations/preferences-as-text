// Guess what the example user chose. Each pick flips its card and moves a live race against the three models.
// Readers who do not play see the answers once the grid is in the upper part of the window.
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
const SOLVE_AT = 1 / 3; // where the grid's centre is when it solves itself: 0 is the top of the window, 1 the bottom
const MODELS = { Text: 'GPT-5', Tags: 'Categorical MLP', Interactions: 'Collaborative filtering at 1M interactions' };

function animate(element, frames, options) {
  if (!calm.matches && element.animate) element.animate(frames, { fill: 'backwards', ...options });
}

// Small paper squares fly out from a point in the window.
function burst(x, y, count, spread, color) {
  if (calm.matches || !document.body.animate) return;
  const layer = document.createElement('div');
  layer.className = 'quiz-burst';
  layer.setAttribute('aria-hidden', 'true');
  layer.style.left = x + 'px';
  layer.style.top = y + 'px';
  for (let i = 0; i < count; i++) {
    const bit = document.createElement('i');
    const angle = 2 * Math.PI * (i + Math.random()) / count, reach = spread * (.45 + .55 * Math.random());
    const dx = Math.cos(angle) * reach, dy = Math.sin(angle) * reach * .8 - spread * .25, turn = 540 * (Math.random() - .5);
    layer.append(bit);
    if (color) bit.style.background = color;
    bit.animate([
      { transform: 'translate(0,0) scale(.4)', opacity: 1 },
      { transform: `translate(${dx}px,${dy}px) rotate(${turn}deg) scale(1)`, opacity: 1, offset: .55, easing: 'ease-in' },
      { transform: `translate(${dx * 1.15}px,${dy + spread * .7}px) rotate(${turn * 1.6}deg) scale(.7)`, opacity: 0 },
    ], { duration: 750 + 350 * Math.random(), easing: 'cubic-bezier(.15,.8,.4,1)', fill: 'both' });
  }
  document.body.append(layer);
  setTimeout(() => layer.remove(), 1200);
}

// Confetti falls over a box in the window.
function shower(box, count) {
  if (calm.matches || !document.body.animate) return;
  const layer = document.createElement('div');
  layer.className = 'quiz-burst';
  layer.setAttribute('aria-hidden', 'true');
  layer.style.left = box.left + 'px';
  layer.style.top = Math.max(0, box.top) - 20 + 'px';
  const fall = Math.min(innerHeight, box.bottom) - Math.max(0, box.top) + 30;
  for (let i = 0; i < count; i++) {
    const bit = document.createElement('i'), x = Math.random() * box.width, sway = 30 + 40 * Math.random(), side = Math.random() < .5 ? -1 : 1;
    layer.append(bit);
    bit.animate([0, .25, .5, .75, 1].map(t => ({
      transform: `translate(${x + side * sway * Math.sin(t * Math.PI * 3)}px,${fall * t}px) rotate(${side * 720 * t}deg) rotateX(${900 * t}deg)`,
      opacity: t === 1 ? 0 : 1,
    })), { duration: 1600 + 1100 * Math.random(), delay: 700 * Math.random(), fill: 'both' });
  }
  document.body.append(layer);
  setTimeout(() => layer.remove(), 3500);
}

const icon = body => `<svg viewBox="0 0 48 48" aria-hidden="true">${body}</svg>`;
const CROWN = '<path class="gold" d="M8 36 5 15l10 8 9-14 9 14 10-8-3 21Z"/>';
const ROBOT = '<path d="M16 15l-4-6m20 6 4-6"/><rect class="shade" x="8" y="15" width="32" height="24" rx="6"/><circle class="ink" cx="18" cy="25" r="2.4"/><circle class="ink" cx="30" cy="25" r="2.4"/><path d="M17 31q7 5 14 0"/>';
const SCENES = {
  win: icon('<path class="gold" d="M14 7h20v11q0 11-10 12Q14 29 14 18Z"/><path d="M14 11H7q0 11 8 12M34 11h7q0 11-8 12M24 30v7m-8 4h16"/><path class="shine" d="m24 12 2 4 4 .6-3 3 .7 4.4L24 22l-3.7 2 .7-4.4-3-3 4-.6Z"/>'),
  good: icon('<path class="ribbon" d="M15 5l7 16M33 5l-7 16"/><circle class="gold" cx="24" cy="30" r="12"/><path class="shine" d="m18 30 4 4 8-8"/>'),
  draw: icon('<path d="M24 8v32M14 40h20M10 14h28M10 14 4 27h12Zm28 0-6 13h12Z"/>'),
  loss: icon(ROBOT),
};

// The example user's face from the drawing above, looking on. It follows the mouse and reacts to each pick.
const MOUTHS = { calm: 'M-5 14q6 5 13-1', happy: 'M-7 12q8 13 16-1Z', sad: 'M-5 18q6-6 13-1' };
function drawFace(quiz) {
  const art = document.querySelector('.dream > g').cloneNode(true), user = quiz.closest('.sc-panel').id.slice(-3);
  const users = Array.from(document.querySelectorAll('.sc-tabs input'), input => input.value);
  for (const part of art.querySelectorAll('[class]')) {
    const own = users.filter(name => part.classList.contains(name));
    if (own.length && !own.includes(user)) part.remove();
  }
  art.removeAttribute('transform');
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'onlooker');
  svg.setAttribute('viewBox', '-46 -46 92 92');
  svg.setAttribute('aria-hidden', 'true');
  svg.append(art);
  art.insertAdjacentHTML('beforeend', `<g class="prize"><path d="M-17-34-21-52l11 7 9-14 9 14 11-7-4 18Z"/></g>
    <g class="gloom"><path class="cloud" d="M-18-40q-11-1-9-11 3-8 12-6 6-11 18-5 11-5 16 5 11 0 10 9-1 8-10 8Z"/><path class="rain" d="M-16-33l-3 8M-2-33l-3 8M12-33l-3 8M24-33l-3 8"/></g>`);
  const eyes = svg.querySelector('.eyes');
  const mouths = Array.from(svg.querySelectorAll('path')).filter(path => /^M-5 1[45]q6 5 13-1$/.test(path.getAttribute('d')));
  let rest;
  return {
    svg,
    // win: a crown drops on; loss: a small rain cloud; null: neither
    end(result) { svg.classList.toggle('crowned', result === 'win'); svg.classList.toggle('rained', result === 'loss'); },
    look(x, y) {
      const box = svg.getBoundingClientRect(), dx = x - box.left - box.width / 2, dy = y - box.top - box.height / 2;
      const far = Math.hypot(dx, dy) || 1, reach = Math.min(1, far / 120);
      eyes.style.transform = `translate(${dx / far * 3 * reach}px,${dy / far * 2.6 * reach}px)`;
    },
    feel(mood, hold) {
      clearTimeout(rest);
      for (const mouth of mouths) mouth.setAttribute('d', MOUTHS[mood]);
      if (mood === 'happy') animate(svg, [0, -9, 0, -4, 0].map(y => ({ transform: `translateY(${y}px)` })), { duration: 520, easing: 'ease-out' });
      if (mood === 'sad') animate(svg, [0, -7, 7, -5, 0].map(turn => ({ transform: `rotate(${turn}deg)` })), { duration: 480 });
      if (mood !== 'calm' && !hold) rest = setTimeout(() => this.feel('calm'), 1500);
    },
  };
}

// The ten visible list items double as the no-script answer key.
// Returns a function that ends the round. next: { label, run } adds a button for another example user.
function initQuiz(quiz, next) {
  const closing = new AbortController(), { signal } = closing;
  const list = quiz.querySelector('ul');
  const answers = new Set();
  const options = Array.from(list.children, item => {
    const button = document.createElement('button');
    button.type = 'button';
    button.append(...item.childNodes);
    if (!item.hidden) answers.add(button);
    item.hidden = false;
    item.replaceChildren(button);
    return button;
  });

  const head = quiz.querySelector('.held-head');
  head.innerHTML = '<strong></strong><span class="pips" aria-hidden="true"></span><span role="status"></span>';
  head.querySelector('strong').textContent = quiz.dataset.question;
  const pips = head.querySelector('.pips');
  pips.innerHTML = '<i></i>'.repeat(answers.size);
  const status = head.querySelector('[role=status]');
  const name = quiz.closest('.sc-panel').id + '-question';
  head.querySelector('strong').id = name;
  list.setAttribute('aria-labelledby', name);
  const face = drawFace(quiz);
  head.prepend(face.svg);

  const board = document.createElement('div');
  board.className = 'standings';
  board.innerHTML = '<div><div class="scoreline"><i class="scene" aria-hidden="true"></i><strong role="status"></strong> <span></span></div><div class="scores"></div></div>';
  const [scene, headline, hint] = board.querySelector('.scoreline').children;
  const scores = board.querySelector('.scores');
  // the buttons stay in the bottom right corner, below the scores
  const foot = document.createElement('div');
  foot.className = 'quiz-foot';
  const action = document.createElement('button');
  action.type = 'button';
  action.className = 'solve';
  foot.append(action);
  if (next) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'next-user';
    button.textContent = next.label;
    button.onclick = next.run;
    foot.append(button);
  }
  quiz.append(board, foot);

  let correct, streak, revealed, solved, centreArmed, endArmed;
  let timers = [], frame = 0;
  const guesses = [];
  const later = (run, delay) => calm.matches ? run() : timers.push(setTimeout(run, delay));

  // Ranks on each title are Text, Tags, and Interactions, in that order. A model's picks are its first n titles.
  const teams = Object.keys(MODELS).map((label, i) => {
    const rank = button => Number(button.parentNode.dataset.ranks.split(' ')[i]);
    return [label, options.slice().sort((a, b) => rank(a) - rank(b))];
  });
  const picksOf = (label, n) => label === 'You' ? guesses : teams.find(team => team[0] === label)[1].slice(0, n);
  const score = picks => picks.filter(button => answers.has(button)).length;

  function say(element, text) {
    if (element.textContent === text) return;
    element.textContent = text;
    animate(element, [{ opacity: 0, transform: 'translateY(4px)' }, { opacity: 1, transform: 'none' }], { duration: 280, easing: 'ease-out' });
  }

  function lane(label) {
    const tab = document.createElement('button');
    tab.type = 'button';
    tab.dataset.model = label;
    tab.textContent = label;
    tab.title = MODELS[label] || '';
    tab.append(document.createElement('b'));
    tab.onclick = () => { if (solved) highlight(tab); };
    scores.append(tab);
  }

  // Scores of everyone after the same number of picks. The bars slide to their new length.
  function race() {
    const picked = guesses.length, n = picked || answers.size;
    if (!scores.children.length) [...(picked ? ['You'] : []), ...Object.keys(MODELS)].forEach(lane);
    board.classList.add('open');
    for (const tab of scores.children) {
      const hits = score(picksOf(tab.dataset.model, n)), value = tab.lastChild;
      const gained = hits > Number(value.dataset.hits || 0);
      value.textContent = hits + '/' + n;
      value.dataset.hits = hits;
      if (gained) animate(value, [{ transform: 'scale(1.45)' }, { transform: 'none' }], { duration: 380, easing: 'ease-out' });
      tab.style.setProperty('--score', 100 * hits / n + '%');
      if (solved) tab.setAttribute('aria-pressed', 'false');
      tab.toggleAttribute('aria-disabled', !solved);
    }
  }

  function raceText() {
    const ahead = teams.map(([label]) => label).filter(label => score(picksOf(label, guesses.length)) > correct);
    if (ahead.length === 3) return 'All three models are ahead.';
    if (ahead.length) return ahead.join(' and ') + (ahead.length > 1 ? ' are' : ' is') + ' ahead.';
    return teams.some(([label]) => score(picksOf(label, guesses.length)) === correct) ? 'Level with the best model.' : 'You lead all three models!';
  }

  function verdict() {
    const hits = teams.map(([label]) => [label, score(picksOf(label, guesses.length))]);
    const ahead = hits.filter(([, n]) => n > correct).map(([label]) => label);
    const beaten = hits.filter(([, n]) => n < correct).length, tied = 3 - beaten - ahead.length;
    const result = beaten === 3 ? 'win' : beaten > ahead.length ? 'good' : beaten === ahead.length ? 'draw' : 'loss';
    return {
      result,
      best: Math.max(correct, ...hits.map(([, n]) => n)),
      title: result === 'win' ? 'You win!' : result === 'good' ? 'Nice round!' : result === 'draw' ? 'It’s a draw.' :
        ahead.length === 3 ? 'The models win.' : ahead.join(' and ') + (ahead.length > 1 ? ' win.' : ' wins.'),
      detail: beaten === 3 ? 'You beat all three models.' : ahead.length === 3 ? 'All three found more real picks.' :
        !beaten ? 'You tied ' + (tied === 3 ? 'all three models.' : tied + (tied > 1 ? ' models.' : ' model.')) :
        'You beat ' + beaten + ' of 3 models' + (tied ? ' and tied ' + tied : '') + '.',
    };
  }

  // The last race: everyone starts from zero at the same speed, so the best score is the last to stop.
  function lastRace(best, done) {
    const n = guesses.length, lanes = Array.from(scores.children, tab => [tab, score(picksOf(tab.dataset.model, n))]);
    if (calm.matches || !best) return done();
    const length = 700 + 90 * best;
    let began;
    board.classList.add('racing');
    say(headline, 'Final scores …');
    hint.textContent = '';
    function step(now) {
      began ??= now;
      const reached = Math.min(1, (now - began) / length) * best;
      for (const [tab, hits] of lanes) {
        const at = Math.min(hits, reached);
        tab.lastChild.textContent = Math.floor(at + 1e-6) + '/' + n;
        tab.style.setProperty('--score', 100 * at / n + '%');
      }
      if (reached < best) frame = requestAnimationFrame(step);
      else { board.classList.remove('racing'); later(done, 180); }
    }
    frame = requestAnimationFrame(step);
  }

  function finale(manual) {
    const { result, best, title, detail } = verdict();
    lastRace(best, () => {
      board.dataset.result = result;
      scene.innerHTML = SCENES[result];
      headline.textContent = title;
      hint.textContent = detail + ' Select a score to highlight the picks.';
      animate(headline, [{ opacity: 0, transform: 'scale(2.2) rotate(-5deg)' }, { opacity: 1, transform: 'scale(.94) rotate(1deg)', offset: .6 }, { transform: 'none' }], { duration: 480, easing: 'ease-in' });
      animate(scene, [{ opacity: 0, transform: 'translateY(26px) scale(.3)' }, { opacity: 1, transform: 'translateY(-8px) scale(1.15)', offset: .6 }, { transform: 'none' }], { duration: 560, delay: 160, easing: 'ease-out' });
      animate(hint, [{ opacity: 0 }, { opacity: 1 }], { duration: 400, delay: 450 });
      for (const tab of scores.children) {
        if (Number(tab.lastChild.dataset.hits) !== best || !best) continue;
        tab.classList.add('best');
        tab.lastChild.insertAdjacentHTML('beforebegin', icon(CROWN));
        animate(tab.querySelector('svg'), [{ opacity: 0, transform: 'translateY(-22px) rotate(-25deg)' }, { opacity: 1, transform: 'translateY(2px)', offset: .7 }, { transform: 'none' }], { duration: 480, delay: 250, easing: 'ease-in' });
      }
      face.feel(result === 'loss' ? 'sad' : result === 'draw' ? 'calm' : 'happy', true);
      face.end(result);
      const box = list.getBoundingClientRect(), cards = options.filter(button => result === 'loss' || answers.has(button));
      if (result === 'win') shower(quiz.closest('.sc-panel').getBoundingClientRect(), 130);
      if (result === 'win' || result === 'good') cards.forEach((button, i) => animate(button,
        [0, -9, 0].map(y => ({ transform: `translateY(${y}px)` })), { duration: 420, delay: 200 + i * 55, easing: 'ease-in-out' }));
      if (result === 'loss') {
        animate(list, [{ filter: 'none' }, { filter: 'grayscale(1) brightness(.93)', offset: .25 }, { filter: 'grayscale(1) brightness(.93)', offset: .6 }, { filter: 'none' }], { duration: 2200 });
        cards.forEach((button, i) => animate(button,
          [{ transform: 'none' }, { transform: `translateY(7px) rotate(${i % 2 ? 1.6 : -1.6}deg)`, offset: .3 }, { transform: `translateY(7px) rotate(${i % 2 ? 1.6 : -1.6}deg)`, offset: .65 }, { transform: 'none' }],
          { duration: 1700, delay: (button.getBoundingClientRect().top - box.top) / box.height * 260, easing: 'ease-in-out' }));
      }
      if (manual) foot.scrollIntoView({ block: 'nearest', behavior: calm.matches ? 'auto' : 'smooth' });
      // the best score celebrates in its own colour; a good round is yours to celebrate
      for (const tab of scores.querySelectorAll(result === 'good' ? '[data-model=You]' : '.best')) later(() => {
        const at = tab.getBoundingClientRect();
        burst(at.right - 24, at.top + 8, result === 'draw' ? 12 : 22, 90, tab.dataset.model === 'You' ? '' : getComputedStyle(tab).getPropertyValue('--tone'));
      }, 620);
    });
  }

  function highlight(tab) {
    const show = tab.getAttribute('aria-pressed') !== 'true', label = tab.dataset.model;
    const picks = picksOf(label, guesses.length || answers.size);
    for (const other of scores.children) other.setAttribute('aria-pressed', show && other === tab);
    options.forEach(button => {
      const index = picks.indexOf(button);
      button.classList.toggle('muted', show && index < 0);
      button.querySelector('small')?.remove();
      if (show && index >= 0) {
        const number = document.createElement('small');
        number.textContent = '#' + (index + 1);
        button.append(number);
      }
      button.setAttribute('aria-label', button.dataset.label + (show && index >= 0 ? ' · ' + label + ' pick ' + (index + 1) : ''));
    });
  }

  function start(again) {
    timers.forEach(clearTimeout);
    timers = [];
    cancelAnimationFrame(frame);
    face.end(null);
    scene.replaceChildren();
    delete board.dataset.result;
    board.classList.remove('racing');
    list.getAnimations?.().forEach(animation => animation.cancel());
    guesses.length = correct = streak = 0;
    revealed = solved = false;
    face.feel('calm');
    board.classList.remove('open');
    scores.replaceChildren();
    say(status, 'Can you beat the models?');
    action.textContent = 'See solution';
    action.classList.remove('done');
    for (const pip of pips.children) pip.className = '';
    const before = new Map(again ? options.map(button => [button, button.getBoundingClientRect()]) : []);
    for (let i = options.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [options[i], options[j]] = [options[j], options[i]];
    }
    options.forEach(button => {
      button.getAnimations?.().forEach(animation => animation.cancel());
      button.className = '';
      button.querySelector('small')?.remove();
      button.removeAttribute('aria-disabled');
      button.setAttribute('aria-label', button.parentNode.dataset.tip);
      button.querySelector('.predictions')?.remove();
      list.append(button.parentNode);
    });
    // a new round deals the cards into their new places
    if (again) options.forEach((button, i) => {
      const a = before.get(button), b = button.getBoundingClientRect();
      animate(button, [{ transform: `translate(${a.left - b.left}px,${a.top - b.top}px)` }, { transform: 'none' }],
        { duration: 520, delay: i * 14, easing: 'cubic-bezier(.3,0,.2,1)' });
    });
    centreArmed = endArmed = false;
    watchScroll();
  }

  function mark(button, chosen) {
    const hit = answers.has(button);
    button.className = (hit ? 'hit' : 'miss') + (chosen ? ' chosen' : '');
    button.setAttribute('aria-disabled', 'true');
    button.setAttribute('aria-label', button.parentNode.dataset.tip + (hit ? ', in history' : ', sampled') + (chosen ? ', your pick' : ''));
  }

  // The answers sweep across the grid from the top left; the models' dots and scores follow.
  function reveal(manual) {
    revealed = true;
    const picked = guesses.length, top = list.offsetTop, spots = options.map(button => button.parentNode);
    const steps = spots.map(item => (item.offsetLeft - list.offsetLeft) / list.offsetWidth * 5 + (item.offsetTop - top) / list.offsetHeight * 7);
    const end = Math.max(...steps) * 85 + 420;
    options.forEach((button, i) => {
      button.setAttribute('aria-disabled', 'true');
      if (!guesses.includes(button)) later(() => mark(button, false), steps[i] * 85);
    });
    const summary = picked ? correct + ' of ' + picked + ' correct' : 'Checks mark recorded interactions.';
    say(status, summary);
    action.textContent = 'Play again';
    action.classList.add('done');
    later(() => {
      solved = true;
      say(status, summary); // a pick made just before may have written its own
      for (const button of options) {
        const dots = document.createElement('span');
        dots.className = 'predictions';
        button.append(dots);
      }
      const n = picked || answers.size;
      for (const [label] of teams) for (const button of picksOf(label, n)) {
        const dot = document.createElement('i');
        dot.dataset.model = label;
        dot.setAttribute('aria-hidden', 'true');
        button.lastChild.append(dot);
        animate(dot, [{ transform: 'scale(0)' }, { transform: 'scale(1.5)', offset: .6 }, { transform: 'none' }],
          { duration: 360, delay: steps[options.indexOf(button)] * 40, easing: 'ease-out' });
      }
      for (const button of options) {
        const models = Array.from(button.querySelectorAll('.predictions i'), dot => dot.dataset.model);
        if (models.length) button.setAttribute('aria-label', button.getAttribute('aria-label') + ', picked by ' + models.join(', '));
        button.dataset.label = button.getAttribute('aria-label');
      }
      race();
      if (picked) later(() => finale(manual), 350);
      else {
        say(headline, 'Top ' + answers.size + ' picks per model');
        hint.textContent = 'Select a score to highlight the picks.';
        face.feel('happy', true);
      }
      if (manual) later(() => foot.scrollIntoView({ block: 'nearest', behavior: calm.matches ? 'auto' : 'smooth' }), 600); // once the scores have opened
    }, end);
  }

  function pick(button, x, y) {
    guesses.push(button);
    const hit = answers.has(button), picked = guesses.length;
    if (hit) correct++;
    streak = hit ? streak + 1 : 0;
    button.setAttribute('aria-disabled', 'true');
    button.style.removeProperty('--rx');
    button.style.removeProperty('--ry');
    // turn the card, change its face when it is edge-on, then celebrate or shake
    animate(button, [{ transform: 'perspective(700px) rotateX(0)' }, { transform: 'perspective(700px) rotateX(90deg)' }], { duration: 130, easing: 'ease-in' });
    later(() => {
      mark(button, true);
      pips.children[picked - 1].className = hit ? 'hit' : 'miss';
      animate(button, [{ transform: 'perspective(700px) rotateX(-90deg)' }, { transform: 'perspective(700px) rotateX(12deg)', offset: .7 }, { transform: 'none' }], { duration: 300, easing: 'ease-out' });
      face.feel(hit ? 'happy' : 'sad');
      if (hit) burst(x, y, 10 + 4 * Math.min(streak, 4), 60 + 14 * Math.min(streak, 4));
      else later(() => animate(button, [0, -5, 5, -3, 2, 0].map(dx => ({ transform: `translateX(${dx}px)` })), { duration: 320 }), 230);
      say(status, (!hit ? 'Miss.' : streak > 2 ? streak + ' in a row!' : 'Match!') + ' ' + correct + ' of ' + picked + ' correct');
      race();
      say(headline, raceText());
      hint.textContent = 'Scores after ' + picked + (picked === 1 ? ' pick.' : ' picks.');
    }, 130);
    if (picked === answers.size) {
      revealed = true;
      later(() => reveal(true), 900);
    }
  }

  list.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button || revealed || button.hasAttribute('aria-disabled')) return;
    const box = button.getBoundingClientRect(), pointer = event.detail > 0;
    pick(button, pointer ? event.clientX : box.left + box.width / 2, pointer ? event.clientY : box.top + box.height / 2);
  });
  action.addEventListener('click', () => revealed ? start(true) : reveal(true));

  // Cards lean towards the mouse, with a soft light under it.
  let leaning;
  function level() {
    leaning?.style.removeProperty('--rx');
    leaning?.style.removeProperty('--ry');
    leaning = null;
  }
  list.addEventListener('pointermove', event => {
    const button = event.target.closest('button');
    if (button !== leaning) level();
    if (!button || event.pointerType !== 'mouse' || calm.matches || button.hasAttribute('aria-disabled')) return;
    const box = button.parentNode.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width, y = (event.clientY - box.top) / box.height;
    leaning = button;
    button.style.setProperty('--rx', (.5 - y) * 16 + 'deg');
    button.style.setProperty('--ry', (x - .5) * 12 + 'deg');
    button.style.setProperty('--mx', x * 100 + '%');
    button.style.setProperty('--my', y * 100 + '%');
  });
  list.addEventListener('pointerleave', level);
  quiz.addEventListener('pointermove', event => face.look(event.clientX, event.clientY), { passive: true, signal });

  // Solve when the grid's centre passes SOLVE_AT on its way up. Once someone plays, wait until the grid has
  // almost left: its last row is then in the top quarter.
  function watchScroll() {
    if (revealed || !quiz.offsetHeight) return;
    const box = list.getBoundingClientRect(), line = innerHeight * SOLVE_AT;
    if ((box.top + box.bottom) / 2 > line) centreArmed = true;
    else if (centreArmed && !guesses.length) return reveal();
    if (box.bottom > innerHeight / 4) endArmed = true;
    else if (endArmed) reveal();
  }
  start();
  window.addEventListener('scroll', watchScroll, { passive: true, signal });
  return () => {
    closing.abort();
    timers.forEach(clearTimeout);
    cancelAnimationFrame(frame);
  };
}

// Each dataset starts with the user written in the page. data/example-users.json can add more; its format is in
// scripts/tools/build_site_data.py. The drawing stays the same for all users of a dataset.
const escapeHTML = text => String(text).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const titleHTML = item => item.artist ?
  `<span class="album">${escapeHTML(item.title)}</span> · <span class="artist">${escapeHTML(item.artist)}</span>` : escapeHTML(item.title);

function userHTML(user) {
  const dislikes = user.dislikes || [], written = user.profile.join('');
  const disliked = text => dislikes.reduce((html, part) => html.replace(escapeHTML(part), '<mark class="dis">$&</mark>'), escapeHTML(text));
  return {
    '.c-int .field': user.history.length + ' items, oldest first',
    '.items': user.history.map(item => `<li tabindex="0" data-tip="${escapeHTML(item.tip)}" aria-label="${escapeHTML(item.id + ', ' + item.tip)}"><code>${escapeHTML(item.id)}</code><span class="st">${titleHTML(item)}</span></li>`).join(''),
    '.c-cat .field': user.tags.length + ' tags',
    '.taglist': '[' + user.tags.map(tag => `<span class="tg${dislikes.includes(tag) ? ' tg-dis' : ''}">'${escapeHTML(tag)}'</span>`).join(', ') + ']',
    '.c-txt .field': written.length.toLocaleString('en') + ' characters',
    '.profile-scroll': user.profile.map(text => `<p>${disliked(text)}</p>`).join('') + (dislikes.length ? '<p class="prof-note">Dislikes <span class="dis-key">underlined</span>.</p>' : ''),
    '.held': '<p class="held-head"></p><ul class="held-items">' + user.candidates.map(item =>
      `<li data-tip="${escapeHTML(item.tip)}" data-ranks="${item.ranks.join(' ')}"${item.picked ? '' : ' hidden'}><span class="label">${titleHTML(item)}</span></li>`).join('') + '</ul>',
  };
}

// Arrows and one dot per user, at the top of a panel.
function switcher(panel, count, go) {
  const bar = document.createElement('div');
  bar.className = 'sc-users';
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Example users of this dataset');
  const arrow = (name, path) => `<button type="button" class="${name}" aria-label="${name === 'prev' ? 'Previous' : 'Next'} user"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg></button>`;
  bar.innerHTML = '<strong role="status"></strong>' + arrow('prev', 'M15 5l-7 7 7 7') +
    Array.from({ length: count }, (_, i) => `<button type="button" class="dot" aria-label="User ${i + 1}"><i></i></button>`).join('') + arrow('next', 'M9 5l7 7-7 7');
  const label = bar.querySelector('strong'), dots = Array.from(bar.querySelectorAll('.dot'));
  let at = 0;
  bar.querySelector('.prev').onclick = () => go(at - 1, -1);
  bar.querySelector('.next').onclick = () => go(at + 1, 1);
  dots.forEach((dot, i) => { dot.onclick = () => go(i); });
  bar.mark = user => {
    at = user;
    label.textContent = `User ${user + 1} of ${count}`;
    dots.forEach((dot, i) => dot.setAttribute('aria-current', i === user));
  };
  panel.prepend(bar);
  return bar;
}

function initPanel(panel, extra) {
  const held = panel.querySelector('.held'), selectors = ['.c-int .field', '.items', '.c-cat .field', '.taglist', '.c-txt .field', '.profile-scroll', '.held'];
  const users = [Object.fromEntries(selectors.map(selector => [selector, panel.querySelector(selector).innerHTML])), ...extra.map(userHTML)];
  let at = 0, busy = false, stop;
  const bar = users.length > 1 && switcher(panel, users.length, go);
  const begin = () => {
    stop = initQuiz(held, bar && { label: `Next user (${at + 1}/${users.length})`, run: () => go(at + 1, 1, true) });
    if (bar) bar.mark(at);
  };
  // Slides to another user. side: 1 for the next one, -1 for the previous one.
  function go(to, side = Math.sign(to - at), fromGame) {
    to = (to + users.length) % users.length;
    if (busy || to === at) return;
    busy = true;
    const moving = [panel.querySelector('.tri'), held];
    const swap = () => {
      stop();
      at = to;
      for (const selector of selectors) panel.querySelector(selector).innerHTML = users[at][selector];
      panel.querySelector('.profile-scroll').scrollTop = 0;
      begin();
      if (fromGame) held.querySelector('.next-user').focus({ preventScroll: true });
      for (const part of moving) animate(part, [{ opacity: 0, transform: `translateX(${36 * side}px)` }, { opacity: 1, transform: 'none' }], { duration: 380, easing: 'cubic-bezier(.2,.8,.3,1)' });
      // back to the top of the new profile
      if (panel.getBoundingClientRect().top < 0) panel.scrollIntoView({ block: 'start', behavior: calm.matches ? 'auto' : 'smooth' });
      busy = false;
    };
    if (calm.matches || !held.animate) return swap();
    const leaving = moving.map(part => part.animate([{ opacity: 1, transform: 'none' }, { opacity: 0, transform: `translateX(${-36 * side}px)` }], { duration: 200, easing: 'ease-in' }));
    leaving[0].onfinish = swap;
  }
  begin();
}

const moreUsers = (window.PAPERFIGS_DATA || {})['example-users'] || {};
document.querySelectorAll('.sc-panel').forEach(panel => initPanel(panel, moreUsers[panel.id.slice(-3)] || []));

const dream = document.querySelector('.dream');
const observer = new IntersectionObserver(entries => {
  if (!entries[0].isIntersecting) return;
  dream.classList.add('awake');
  observer.disconnect();
});
observer.observe(dream);
document.querySelector('.sc-tabs').addEventListener('change', () => {
  dream.getAnimations({ subtree: true }).forEach(animation => {
    animation.currentTime = 0;
    animation.play();
  });
});
