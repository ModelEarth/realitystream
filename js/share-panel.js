// "Share for review" section of realitystream/models/: sends a run's report to the visitor's own fork of
// modelearth/reports, so others can review it at {account}.github.io/reports before it's added to model.earth.
//
// Needs run-panel.js (loaded first) and an element #rsShare. The steps:
//   1. Your fork: the GitHub account typed here, remembered in this browser (localStorage). GitHub's public API says
//      whether it has forks of reports and localsite (report pages load shared files from /localsite/), with Pages on.
//   2. Your token: GITHUB_REPORTS_TOKEN saved in this browser on the keys page, with write access to the fork.
//   3. Send: POST /share on the API (api/main.py), which commits the report folder to the fork's default branch.
//      It only accepts forks of modelearth/reports, and only uses the visitor's token.
//   4. Submit: a link to GitHub's form for a pull request to modelearth/reports.
// Other folders (such as scenes) can't be read by a web page, so the section also gives the command that sends them
// (--sync-only in api/run_models.py, described in README.md).

(function () {
  const UPSTREAM = 'ModelEarth/reports';
  const SITE_FILES = 'ModelEarth/localsite';
  const FORK_STORE = 'realitystreamFork';
  const RECHECK_MS = 10000; // Between checks on focus: GitHub's public API allows 60 calls an hour

  const STYLE = `
.rs-share-steps { margin:12px 0 0; padding-left:22px; }
.rs-share-steps > li { margin:0 0 14px; }
.rs-share-steps b { font-weight:600; }
.rs-share-fork { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:6px 0; }
.rs-share-fork input { padding:6px 8px; border-radius:8px; border:1px solid rgba(127,127,127,.4); background:transparent; color:inherit; width:240px; max-width:100%; }
.rs-share-small { border:1px solid rgba(127,127,127,.4); border-radius:8px; padding:6px 14px; font-size:14px; background:transparent; color:inherit; cursor:pointer; }
.rs-share-small:hover { background:rgba(127,127,127,.12); }
.rs-share-line { margin:4px 0; }
.rs-share-ok::before { content:"✓ "; color:var(--color-success, #6aa442); }
.rs-share-todo { color:#c2410c; } .dark .rs-share-todo { color:#fb923c; }
.rs-share-todo a { color:inherit; text-decoration:underline; }
.rs-share-send { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; margin:6px 0; }
.rs-share-result { overflow-wrap:anywhere; }
.rs-share-command { display:flex; flex-wrap:wrap; gap:8px; align-items:flex-start; margin-top:8px; }
.rs-share-command code { flex:1 1 320px; min-width:0; overflow-wrap:anywhere; padding:8px 10px; border-radius:8px; background:rgba(127,127,127,.12); }
#rsShare details { margin-top:4px; } #rsShare summary { cursor:pointer; }
`;

  let host = null;
  let fork = null;       // null, or {repo, state: 'checking' | 'ok' | 'missing' | 'original' | 'other' | 'unknown', pages, site, sitePages}
  let checkedAt = 0;
  let token = '';        // The browser's GitHub token: only whether it's set is shown
  let sending = false;
  let sent = null;       // {runId, repo, data} or {runId, repo, error}

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const link = (url, text) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(text)}</a>`;
  const github = path => 'https://github.com/' + path;
  const owner = repo => repo.split('/')[0];
  const same = (a, b) => String(a || '').toLowerCase() === b.toLowerCase();

  // "useraccount", "@useraccount", "useraccount/reports" or a github.com address, as owner/name; '' when it's none of these
  function parseFork(text) {
    const clean = text.trim().replace(/^(https?:\/\/)?(www\.)?github\.com\//i, '').replace(/^@/, '').replace(/(\.git)?\/*$/, '');
    const match = clean.match(/^([a-z0-9][a-z0-9-]{0,38})(?:\/([\w.-]{1,100}))?$/i);
    return match ? `${match[1]}/${match[2] || 'reports'}` : '';
  }

  function savedFork() {
    try { return localStorage.getItem(FORK_STORE) || ''; } catch (e) { return ''; }
  }

  // A public repo from GitHub, null when there's none. Throws when GitHub can't say (offline, or its hourly limit)
  async function readRepo(repo) {
    const resp = await fetch('https://api.github.com/repos/' + repo, { headers: { Accept: 'application/vnd.github+json' } });
    if (resp.status === 404) return null;
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    return resp.json();
  }

  async function checkFork(repo) {
    const checking = fork = { repo, state: 'checking' };
    checkedAt = Date.now();
    render();
    let found;
    try {
      const [reports, site] = await Promise.all([readRepo(repo), readRepo(owner(repo) + '/localsite')]);
      const original = reports && same(reports.full_name, UPSTREAM);
      const isFork = reports && reports.source && same(reports.source.full_name, UPSTREAM);
      found = {
        repo: isFork ? reports.full_name : repo,
        state: !reports ? 'missing' : original ? 'original' : isFork ? 'ok' : 'other',
        pages: !!(reports && reports.has_pages), site: !!site, sitePages: !!(site && site.has_pages),
      };
    } catch (e) {
      found = { repo, state: 'unknown' }; // The API checks the fork again before sending
    }
    if (fork !== checking) return; // Another account was entered meanwhile
    fork = found;
    render();
  }

  const line = (html, kind) => `<div class="rs-share-line ${kind || ''}">${html}</div>`;

  function forkHtml() {
    if (!fork) return '';
    const name = esc(fork.repo);
    if (fork.state === 'invalid') return line('Enter your GitHub account name, such as useraccount.', 'rs-share-todo');
    if (fork.state === 'checking') return line(`Checking ${name}…`);
    if (fork.state === 'unknown') return line(`GitHub couldn't be asked about ${name} just now. It's checked again when you send.`);
    if (fork.state === 'original') return line(`${name} is the original. Enter the account that has your fork.`, 'rs-share-todo');
    if (fork.state === 'other') return line(`${name} isn't a fork of ${UPSTREAM}.`, 'rs-share-todo');
    if (fork.state === 'missing') {
      return line(`There's no public ${name} yet. ${link(github(UPSTREAM + '/fork'), 'Fork ' + UPSTREAM)}, then choose Check.`, 'rs-share-todo');
    }
    const siteRepo = owner(fork.repo) + '/localsite';
    const pagesSteps = ' (Deploy from a branch: main, / root).';
    return line(link(github(fork.repo), fork.repo) + ' is your fork.', 'rs-share-ok')
      + (fork.pages ? line('Its GitHub Pages site is on.', 'rs-share-ok')
        : line(`To review reports as web pages, ${link(github(fork.repo + '/settings/pages'), 'turn on GitHub Pages')} for it` + pagesSteps, 'rs-share-todo'))
      + (fork.site && fork.sitePages ? line('Your localsite fork, which report pages load shared files from, is on too.', 'rs-share-ok')
        : line('Report pages load shared files from localsite. ' + (fork.site
          ? `${link(github(siteRepo + '/settings/pages'), 'Turn on GitHub Pages')} for your localsite fork too` + pagesSteps
          : `${link(github(SITE_FILES + '/fork'), 'Fork ' + SITE_FILES)} and turn on its GitHub Pages too.`), 'rs-share-todo'));
  }

  function tokenHtml() {
    const keys = link(RSRunPanel.keysUrl + '#need=GITHUB_REPORTS_TOKEN', 'keys page');
    if (token) return line(`A GitHub token is saved in this browser. Change it on the ${keys}.`, 'rs-share-ok');
    const account = fork && fork.state === 'ok' ? owner(fork.repo) : '';
    const create = 'https://github.com/settings/personal-access-tokens/new?' + new URLSearchParams({
      name: 'RealityStream reports fork', contents: 'write', ...(account ? { target_name: account } : {}),
    });
    return line(`${link(create, 'Create a token on GitHub')}: under Repository access, choose Only select repositories and your `
      + `reports fork, with Contents set to Read and write. Then save it on the ${keys}. It stays in this browser.`);
  }

  // Why Send can't be used yet, or ''
  function blocked() {
    const run = RSRunPanel.lastRun(), info = RSRunPanel.info();
    if (!fork || !['ok', 'unknown'].includes(fork.state)) return 'Add your fork first.';
    if (!token) return 'Save a GitHub token first.';
    if (!info) return 'The RealityStream service could not be reached.';
    if (!(info.endpoints || {})['POST /share']) return 'This RealityStream service can\'t send reports to a fork until it\'s redeployed.';
    if (!run) return RSRunPanel.mode() === 'active' ? 'Run a model first.' : 'Run a model first, in Active mode at the top of the page.';
    return '';
  }

  // The result of sending the run now on the page to the fork now chosen, or null
  function currentResult() {
    const run = RSRunPanel.lastRun();
    return sent && run && fork && sent.runId === run.run_id && same(sent.repo, fork.repo) ? sent : null;
  }

  function resultHtml() {
    const result = currentResult();
    if (!result || sending) return '';
    if (result.error) return line(esc(result.error), 'rs-share-todo');
    const d = result.data;
    return (d.view_url
      ? line(`Review at ${link(d.view_url, d.view_url)}. GitHub Pages can take a few minutes to update.`, 'rs-share-ok')
      : line(`Sent to ${link(d.github_url, d.github_url)}. To see it as a web page, ${link(d.pages_url, 'turn on GitHub Pages')}.`, 'rs-share-ok'));
  }

  function submitHtml() {
    const result = currentResult(), run = RSRunPanel.lastRun();
    const live = run && run.github && run.github.pushed_to && same(run.github.repo, UPSTREAM);
    if (live) return line(`This run's report is already in ${UPSTREAM}, so there's nothing to submit.`);
    if (!result || !result.data) return line(`After the review, open a pull request to add the report to ${UPSTREAM}.`);
    return line(`${link(result.data.submit_url, 'Open a pull request on GitHub')} when the review is done. `
      + 'It includes everything your fork has that the original doesn\'t.');
  }

  function command() {
    const repo = fork && ['ok', 'unknown'].includes(fork.state) ? fork.repo : 'useraccount/reports';
    return `env/bin/python realitystream/api/run_models.py --sync-only --report-dir my-folder --repo ${repo} --remote-dir my-folder`;
  }

  function render() {
    if (!host) return;
    const part = name => host.querySelector('.rs-share-' + name);
    part('fork-state').innerHTML = forkHtml();
    part('token-state').innerHTML = tokenHtml();
    const why = blocked();
    const button = part('button');
    button.disabled = sending || !!why;
    button.textContent = sending ? 'Sending…' : 'Send to my fork';
    part('why').textContent = why;
    part('result').innerHTML = resultHtml();
    part('submit').innerHTML = submitHtml();
    part('command-text').textContent = command();
  }

  async function send() {
    const run = RSRunPanel.lastRun();
    if (sending || blocked()) return;
    const repo = fork.repo;
    sending = true;
    render();
    let result;
    try {
      const resp = await fetch(RSRunPanel.apiBase() + 'share', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-GitHub-Token': token },
        body: JSON.stringify({ run_id: run.run_id, repo }),
      });
      const data = await resp.json().catch(() => ({}));
      result = resp.ok && data.status === 'success' ? { data } : { error: data.message || `The report wasn't sent (HTTP ${resp.status}).` };
    } catch (e) {
      result = { error: 'The service did not respond, so the report may not have been sent. Try again.' };
    }
    sent = { runId: run.run_id, repo, ...result };
    sending = false;
    render();
  }

  function refreshToken() {
    return RSRunPanel.browserGithubToken().then(value => {
      if (value === token) return;
      token = value;
      render();
    });
  }

  function useFork() {
    const text = host.querySelector('input').value;
    const repo = parseFork(text);
    try { repo ? localStorage.setItem(FORK_STORE, repo) : localStorage.removeItem(FORK_STORE); } catch (e) {}
    if (repo) return checkFork(repo);
    fork = text.trim() ? { repo: '', state: 'invalid' } : null;
    render();
  }

  function init() {
    host = document.getElementById('rsShare');
    if (!host || !window.RSRunPanel) return;
    const style = document.createElement('style');
    style.textContent = STYLE;
    document.head.appendChild(style);
    host.innerHTML = `
<h2>Share for review</h2>
<div>Send a report to your own fork of ${link(github(UPSTREAM), UPSTREAM)}, so others can review it on your github.io site before it's added to model.earth.</div>
<ol class="rs-share-steps">
  <li><b>Your fork</b>
    <form class="rs-share-fork"><label>GitHub account <input type="text" name="github-account" autocomplete="off" autocapitalize="off" spellcheck="false" placeholder="useraccount"></label>
      <button type="submit" class="rs-share-small">Check</button></form>
    <div class="rs-share-fork-state" aria-live="polite"></div></li>
  <li><b>Your token</b><div class="rs-share-token-state"></div></li>
  <li><b>Send</b>
    <div class="rs-share-send"><button type="button" class="rs-share-button rs-run-button rs-btn-shape" disabled>Send to my fork</button><span class="rs-share-why"></span></div>
    <div class="rs-share-result" aria-live="polite"></div></li>
  <li><b>Submit</b><div class="rs-share-submit"></div></li>
</ol>
<details><summary>Share another folder from your computer</summary>
  <div class="rs-share-line">To share something other than a model report, such as a scene, run this from your webroot folder, with your folder's name in place of my-folder:</div>
  <div class="rs-share-command"><code class="rs-share-command-text"></code><button type="button" class="rs-share-small rs-share-copy">Copy</button></div>
</details>`;
    const saved = savedFork();
    const input = host.querySelector('input');
    input.value = saved.replace(/\/reports$/, '');
    host.querySelector('form').addEventListener('submit', e => { e.preventDefault(); useFork(); });
    host.querySelector('.rs-share-button').addEventListener('click', send);
    host.querySelector('.rs-share-copy').addEventListener('click', e => {
      const button = e.currentTarget;
      const done = text => { button.textContent = text; setTimeout(() => { button.textContent = 'Copy'; }, 2000); };
      navigator.clipboard.writeText(command()).then(() => done('Copied'), () => done('Select the text to copy'));
    });
    document.addEventListener('rsRunPanelChange', render); // A run started or finished, or the mode or service changed
    window.addEventListener('focus', () => {
      refreshToken();
      // Back from GitHub, perhaps after making the fork or turning on Pages
      const complete = fork && fork.state === 'ok' && fork.pages && fork.sitePages;
      if (fork && fork.repo && !complete && fork.state !== 'checking' && Date.now() - checkedAt > RECHECK_MS) checkFork(fork.repo);
    });
    render();
    refreshToken();
    if (saved) checkFork(saved);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
