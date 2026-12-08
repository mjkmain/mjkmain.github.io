// Embedded build of Marble Roulette (https://github.com/lazygyu/roulette, MIT) for the lucky draw page.
// Only the game engine is used: no ads, no analytics, no keyword sprites, no community maps, no recording.
// The parent page drives it with postMessage:
//   in : { type: 'names', names: string[] } | { type: 'start', rank: 'first' | 'last' } | { type: 'speed', value: number }
//   out: { type: 'ready' } | { type: 'goal', winner: string } | { type: 'focus' }
import { KeywordService } from './keywordService';
import options from './options';
import { Roulette } from './roulette';
import { RouletteRenderer } from './rouletteRenderer';

class NoKeywords extends KeywordService {
  async init(): Promise<void> {}
  async fetchKeywords(): Promise<void> {}
  getSprite(): CanvasImageSource | undefined {
    return undefined;
  }
}
class EmbedRenderer extends RouletteRenderer {
  protected createKeywordService(): KeywordService {
    return new NoKeywords();
  }
}
class EmbedRoulette extends Roulette {
  protected createRenderer(): RouletteRenderer {
    return new EmbedRenderer();
  }

  // the original opens on the waiting marbles at 1.5x to 3x; the embedded view starts further back
  public setMarbles(names: string[]) {
    super.setMarbles(names);
    const c = this._camera;
    if (names.length) c.initializePosition({ x: c.x, y: c.y }, Math.max(1, c.zoom * 0.6));
  }
}

options.autoRecording = false;
const game = new EmbedRoulette();
game.setAutoRecording(false);

const send = (msg: object) => window.parent.postMessage({ source: 'marble', ...msg }, location.origin);

game.addEventListener('goal', (e) => {
  send({ type: 'goal', winner: (e as CustomEvent).detail.winner });
});

window.addEventListener('message', (e) => {
  if (e.origin !== location.origin || e.source !== window.parent || !game.isReady) return;
  const m = e.data || {};
  if (m.type === 'names' && Array.isArray(m.names)) {
    game.setMarbles(m.names.map(String));
  } else if (m.type === 'start') {
    const n = game.getCount();
    if (!n) return;
    game.setWinningRank(m.rank === 'last' ? n - 1 : 0);
    game.start();
  } else if (m.type === 'speed') {
    const v = Number(m.value);
    if (v > 0) game.setSpeed(v);
  }
});

// a click on the game must not keep the keyboard: the parent page owns Space, P, A and the rest
window.addEventListener('pointerup', () => send({ type: 'focus' }));

(function waitReady() {
  if (game.isReady) send({ type: 'ready' });
  else setTimeout(waitReady, 100);
})();
