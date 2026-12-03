import assert from 'node:assert/strict';
import test from 'node:test';
import {
  STORAGE_KEY_USER_LANG, checkAndApplyLanguageRedirect, getTargetRedirectUrl,
  setupLanguageSwitcherListener, syncLanguageOnRoute, setupLanguageRouteQuery,
} from '../.vitepress/theme/i18n.ts';

function browser(t, { path = '/frameflow/', saved = null, languages = ['zh-CN'], denied = false } = {}) {
  const previous = new Map(['window', 'navigator', 'localStorage', 'document'].map(name => [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
  const values = new Map(saved === null ? [] : [[STORAGE_KEY_USER_LANG, saved]]);
  const replacements = [];
  const listeners = new Set();
  const cleanups = [];
  const location = {};
  const setPath = path => {
    const url = new URL(path, 'https://docs.example');
    Object.assign(location, { pathname: url.pathname, search: url.search, hash: url.hash, origin: url.origin, href: url.href });
  };
  setPath(path);
  location.replace = target => replacements.push(target);
  const objects = {
    window: { location },
    navigator: { languages, language: languages[0] },
    localStorage: {
      getItem(key) { if (denied) throw new Error('storage denied'); return values.get(key) ?? null; },
      setItem(key, value) { if (denied) throw new Error('storage denied'); values.set(key, value); },
    },
    document: {
      addEventListener(type, handler, capture) { assert.equal(type, 'click'); assert.equal(capture, true); listeners.add(handler); },
      removeEventListener(type, handler, capture) { assert.equal(type, 'click'); assert.equal(capture, true); listeners.delete(handler); },
    },
  };
  for (const [name, value] of Object.entries(objects)) Object.defineProperty(globalThis, name, { configurable: true, value });
  t.after(() => {
    for (const cleanup of cleanups) cleanup();
    for (const [name, descriptor] of previous) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else delete globalThis[name];
    }
  });
  const click = (href, { menu = true, hreflang = '' } = {}) => {
    const link = {
      closest: () => menu ? {} : null,
      getAttribute: name => ({ href, hreflang })[name] ?? null,
    };
    for (const listener of listeners) listener({ target: { closest: () => link } });
  };
  return { values, replacements, setPath, click, listeners, cleanups };
}

test('explicit English and Chinese paths take precedence over saved and browser language', t => {
  const b = browser(t);
  for (const base of ['/', '/frameflow/']) {
    for (const [relative, expected, opposite] of [['en/', 'en', 'zh'], ['en/docs/', 'en', 'zh'], ['docs/', 'zh', 'en']]) {
      b.setPath(base + relative + '?from=bookmark#section');
      b.values.set(STORAGE_KEY_USER_LANG, opposite);
      assert.equal(checkAndApplyLanguageRedirect(base), false, base + relative);
      assert.equal(b.values.get(STORAGE_KEY_USER_LANG), expected);
      assert.deepEqual(b.replacements, []);
    }
  }
});

test('only exact neutral root selects saved preference and preserves query and hash', t => {
  const b = browser(t, { saved: 'en' });
  for (const base of ['/', '/frameflow/']) {
    b.setPath(base + '?from=root#section');
    b.values.set(STORAGE_KEY_USER_LANG, 'en');
    syncLanguageOnRoute(new URL(globalThis.window.location.href).pathname, base);
    assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
    assert.equal(checkAndApplyLanguageRedirect(base), true);
    assert.equal(b.replacements.at(-1), base + 'en/?from=root#section');
    b.values.set(STORAGE_KEY_USER_LANG, 'zh');
    assert.equal(checkAndApplyLanguageRedirect(base), false);
    b.setPath(base + 'index.html');
    b.values.set(STORAGE_KEY_USER_LANG, 'en');
    assert.equal(checkAndApplyLanguageRedirect(base), false);
  }
});

test('first neutral visit uses browser preference with unknown language falling back to Chinese', t => {
  const b = browser(t, { languages: ['en-US'] });
  assert.equal(checkAndApplyLanguageRedirect('/frameflow/'), true);
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  b.values.clear();
  globalThis.navigator.languages = ['fr-FR'];
  assert.equal(checkAndApplyLanguageRedirect('/frameflow/'), false);
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'zh');
});

test('route synchronization strips actual base and ignores other projects and neutral root', t => {
  const b = browser(t, { saved: 'en' });
  for (const route of ['/frameflow/', '/frameflowish/en/', '/pvsspw/en/']) {
    syncLanguageOnRoute(route, '/frameflow/');
    assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  }
  syncLanguageOnRoute('/frameflow/docs/', '/frameflow/');
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'zh');
  syncLanguageOnRoute('/frameflow/en/docs/', '/frameflow/');
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  b.setPath('/pvsspw/docs/');
  assert.equal(checkAndApplyLanguageRedirect('/frameflow/'), false);
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
});

test('language menu is base aware, same origin, isolated from ordinary links and removable', t => {
  const b = browser(t, { saved: 'zh' });
  const cleanup = setupLanguageSwitcherListener('/frameflow/');
  b.cleanups.push(cleanup);
  assert.equal(setupLanguageSwitcherListener('/frameflow/'), cleanup);
  assert.equal(b.listeners.size, 1);
  b.click('/frameflow/en/docs/?from=menu#section');
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  for (const href of ['https://elsewhere.example/frameflow/docs/', '/pvsspw/docs/', '/frameflowish/docs/']) {
    b.click(href, { hreflang: 'zh-CN' });
    assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  }
  b.click('/frameflow/docs/', { menu: false });
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'en');
  b.click('/frameflow/');
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'zh');
  cleanup();
  assert.equal(b.listeners.size, 0);
  b.click('/frameflow/en/');
  assert.equal(b.values.get(STORAGE_KEY_USER_LANG), 'zh');
});

test('explicit language conversion keeps deep path and suffix on the same origin', t => {
  browser(t, { path: '/frameflow/docs/guide?next=https%3A%2F%2Felsewhere.example%2F#heading' });
  assert.equal(getTargetRedirectUrl('en', '/frameflow/docs/guide', '/frameflow/'),
    '/frameflow/en/docs/guide?next=https%3A%2F%2Felsewhere.example%2F#heading');
  assert.equal(getTargetRedirectUrl('zh', '/frameflow/en/docs/guide', '/frameflow/'),
    '/frameflow/docs/guide?next=https%3A%2F%2Felsewhere.example%2F#heading');
});

test('storage denial does not redirect or break explicit document navigation', t => {
  const b = browser(t, { path: '/frameflow/en/docs/', denied: true });
  assert.equal(checkAndApplyLanguageRedirect('/frameflow/'), false);
  assert.doesNotThrow(() => syncLanguageOnRoute('/frameflow/docs/', '/frameflow/'));
  const cleanup = setupLanguageSwitcherListener('/frameflow/');
  b.cleanups.push(cleanup);
  assert.doesNotThrow(() => b.click('/frameflow/docs/'));
  b.setPath('/frameflow/');
  assert.equal(checkAndApplyLanguageRedirect('/frameflow/'), false);
  assert.deepEqual(b.replacements, []);
});

test('router query preservation uses exact language counterparts and one real history entry', async t => {
  const b = browser(t);
  for (const base of ['/', '/frameflow/']) {
    for (const [from, to] of [['en/docs/', 'docs/'], ['docs/', 'en/docs/']]) {
      b.setPath(base + from + '?from=menu&next=https%3A%2F%2Fevil.invalid%2F#source');
      const guards = [], history = [];
      const router = {
        async onBeforeRouteChange(to) { assert.equal(this, router); guards.push(to); return true; },
        async go(to) {
          if (await this.onBeforeRouteChange?.(to) === false) return;
          history.push(to); b.setPath(to);
        },
      };
      setupLanguageRouteQuery(router, base);
      await router.go(base + to + '#translated');
      const expected = 'https://docs.example' + base + to + '?from=menu&next=https%3A%2F%2Fevil.invalid%2F#translated';
      assert.deepEqual(history, [expected]);
      assert.deepEqual(guards, [expected]);
    }
  }
});

test('ordinary, explicit-query, other-project and external navigations keep the previous hook', async t => {
  const b = browser(t);
  const guards = [], redirected = [];
  const router = {
    onBeforeRouteChange(to) { assert.equal(this, router); guards.push(to); return false; },
    async go(to) { redirected.push(to); },
  };
  setupLanguageRouteQuery(router, '/frameflow/');
  for (const to of [
    '/frameflow/docs/?explicit=target#part',
    '/frameflow/docs/other#part',
    '/frameflow/en/docs/#other',
    '/pvsspw/docs/',
    '/frameflowish/docs/',
    'https://elsewhere.example/frameflow/docs/',
    'http://[invalid',
  ]) {
    b.setPath('/frameflow/en/docs/?source=value#part');
    assert.equal(await router.onBeforeRouteChange(to), false);
    assert.equal(guards.at(-1), to);
  }
  assert.deepEqual(redirected, []);
});

test('an asynchronous previous guard may still reject the corrected language route', async t => {
  const b = browser(t, { path: '/frameflow/en/docs/?source=value#part' });
  const guards = [], history = [];
  const router = {
    async onBeforeRouteChange(to) { guards.push(to); return false; },
    async go(to) {
      if (await this.onBeforeRouteChange?.(to) === false) return;
      history.push(to); b.setPath(to);
    },
  };
  setupLanguageRouteQuery(router, '/frameflow/');
  await router.go('/frameflow/docs/#part');
  assert.deepEqual(guards, ['https://docs.example/frameflow/docs/?source=value#part']);
  assert.deepEqual(history, []);
  assert.equal(globalThis.window.location.pathname, '/frameflow/en/docs/');
});
