import test from 'node:test';
import assert from 'node:assert/strict';
import { access, chmod, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { setImmediate as tick } from 'node:timers/promises';
import { SessionManager } from '@earendil-works/pi-coding-agent';
import { fixture, user, assistant, result } from './history-fixture.mjs';
import { historyFiles } from '../src/history.ts';

const missing = (path) => assert.rejects(access(path), { code: 'ENOENT' });
async function read({ path, count }) {
  const data = await readFile(path, 'utf8');
  const rows = data
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
  assert.equal(rows.length, count);
  return rows;
}
function setup(t, ms) {
  const sm = SessionManager.inMemory();
  const files = historyFiles(ms);
  t.after(() => files.reset());
  const get = (id = 'script', signal) => files.get(id, sm, signal);
  const start = (id = 'script', signal) => {
    files.start(id);
    return get(id, signal);
  };
  return { sm, files, get, start };
}

test('real Code Mode uses one snapshot with read and bash, no history in the next request', async (t) => {
  const f = await fixture(async (sm, cwd) => {
    await writeFile(join(cwd, 'sample.txt'), '17');
    sm.appendMessage(user('old-private-marker'));
    sm.appendMessage(
      assistant([
        { type: 'thinking', thinking: 'never-show' },
        {
          type: 'toolCall',
          id: 'w1',
          name: 'write',
          arguments: { path: 'sample.txt', content: '12' },
          thoughtSignature: 'do-not-show',
        },
        { type: 'toolCall', id: 'b1', name: 'bash', arguments: { command: 'marker-command' } },
      ]),
    );
    sm.appendMessage({ ...result('write', 'ok', 'w1'), details: { other: 'internal-marker' } });
    sm.appendMessage(user('latest-secret-marker'));
  });
  t.after(f.close);
  assert.match((await f.run(`return await api('history_file')`)).text, /history_file/);
  const r = await f.run(`
    const [a,b]=await Promise.all([tools.history_file({}),tools.history_file({})]);
    if(a.path!==b.path) throw Error('export repeated');
    const raw=await tools.read({path:a.path});
    if(['never-'+'show','do-not-'+'show','internal-'+'marker'].some(x=>raw.includes(x))) throw Error('isolation');
    const rows=raw.trim().split('\\n').map(line=>JSON.parse(line));
    const change=rows.find(x=>x.tool==='write' && x.role==='toolCall');
    const receipt=rows.find(x=>x.role==='toolResult' && x.callId===change.callId);
    const [current, version]=await Promise.all([tools.read({path:change.arguments.path}),tools.bash({command:'printf test-ok'})]);
    if(!rows.some(r=>r.arguments?.command==='marker-'+'command')) throw Error('missing command');
    return {delta:Number(current)-Number(change.arguments.content), ok:!receipt.error, users:rows.filter(r=>r.role==='user').length,check:version.output};
  `);
  assert.match(r.text, /"delta":5,"ok":true,"users":4,"check":"test-ok"/);
  assert.equal(
    JSON.stringify(r.sent).match(/history_file includes messages and tool results from before compaction/g)?.length,
    1,
  );
  assert.doesNotMatch(JSON.stringify(r.sent), /old-private-marker|latest-secret-marker/);
  const last = f.session.messages.findLast((m) => m.role === 'toolResult');
  assert.deepEqual(last.nestedCalls.calls.map((c) => c.name).sort(), [
    'bash',
    'history_file',
    'history_file',
    'read',
    'read',
  ]);
  assert.doesNotMatch(JSON.stringify(last), /old-private-marker|latest-secret-marker/);
});

test('a single factual availability note, without legacy recall instructions or tool recipes', async (t) => {
  const f = await fixture((sm) => sm.appendMessage(user('example')));
  t.after(f.close);
  assert(!f.session.getActiveToolNames().includes('recall'));
  const { sent, text } = await f.run("return await api('history_file')");
  const prompt = f.session.systemPrompt + JSON.stringify(sent);
  assert.doesNotMatch(prompt, /Use recall|Search by query/);
  assert.equal(prompt.match(/history_file includes messages and tool results from before compaction/g)?.length, 1);
  assert.match(prompt, /chronological JSONL/);
  assert.match(prompt, /history_file path expires/);
  assert.match(text, /Read-only JSONL/);
  assert.doesNotMatch(text, /\b(?:python|jq|node|rg|bash)\b/i);
});

test('a saved legacy tool selection neither restores recall nor hides history_file', async (t) => {
  const f = await fixture((sm) => {
    sm.appendMessage({
      role: 'system',
      content: '',
      timestamp: Date.now(),
      toolsAdded: [{ name: 'recall', description: 'Old search', parameters: { type: 'object' } }],
    });
    sm.appendMessage(user('old transcript'));
  });
  t.after(f.close);
  assert(!f.session.getCallableToolNames().includes('recall'));
  assert.equal(f.session.getActiveToolNames().filter((n) => n === 'history_file').length, 1);
});

test('uncompacted tool changes preserve unrelated declarations, calls and registered recall tools', async (t) => {
  const recall = { name: 'recall', description: 'Old search', parameters: { type: 'object' } };
  const other = { ...recall, name: 'read' };
  const head = { role: 'system', content: 'base', timestamp: 0, toolsAdded: [recall, other] };
  const change = { role: 'system', content: 'update', timestamp: 3, toolsRemoved: [{ name: 'gone' }] };
  const history = [assistant([{ type: 'toolCall', id: 'r', name: 'recall', arguments: {} }]), result('recall', 'old', 'r')];
  const messages = [head, ...history, change];
  for (const registered of [false, true]) {
    const extra = registered ? [(pi) => pi.registerTool({ ...recall, label: 'Search', execute: async () => ({ content: [] }) })] : [];
    const f = await fixture((sm) => sm.appendMessage(user('example')), extra);
    t.after(f.close);
    if (registered) f.session.setActiveToolsByName(['history_file']);
    const sent = await f.session.extensionRunner.emitContext(messages);
    assert.deepEqual(sent, [
      registered ? head : { ...head, toolsAdded: [other] }, ...history,
      { role: 'system', content: 'update', timestamp: 3 },
    ]);
    assert.deepEqual(change.toolsRemoved, [{ name: 'gone' }]);
  }
});

test('whole branch in chronological order across compactions, edits and navigation', async (t) => {
  const { sm, files, start } = setup(t);
  const root = sm.appendMessage(user('first'));
  const sibling = sm.appendMessage(user('sibling'));
  sm.branch(root);
  const hidden = sm.appendMessage(user('redacted'));
  sm.appendContextEdit(hidden, null);
  const old = sm.appendMessage(user('old'));
  const tail = sm.appendMessage(user('tail'));
  sm.appendCompaction('summary', tail, 100);
  const texts = async () => {
    const data = await read(await start());
    await files.close('script');
    return data.map((x) => x.text);
  };
  assert.deepEqual(await texts(), ['first', 'old', 'tail']);
  sm.appendContextEdit(old, null);
  assert.deepEqual(await texts(), ['first', 'tail']);
  sm.appendCompaction('cut', null, 100);
  assert.deepEqual(await texts(), ['first', 'tail']);
  sm.branch(sibling);
  assert.deepEqual(await texts(), ['first', 'sibling']);
  sm.appendCompaction('other', null, 100);
  assert.deepEqual(await texts(), ['first', 'sibling']);
});

test('before any cut, preserve interleaved text and arbitrary arguments, without private blocks or excluded commands', async (t) => {
  const { sm, start, files } = setup(t);
  const args = { instructions: 'Investigate', settings: { paths: ['a', 'b'], count: 2 }, flag: false };
  sm.appendMessage(
    assistant([
      { type: 'text', text: 'before' },
      { type: 'thinking', thinking: 'hidden' },
      {
        type: 'toolCall',
        name: 'unknown',
        namespace: 'example',
        arguments: args,
        id: 'c',
        thoughtSignature: 'hidden',
      },
      { type: 'text', text: 'after' },
    ]),
  );
  const cmd = {
    role: 'bashExecution',
    command: 'echo hi',
    output: 'hi',
    exitCode: 0,
    cancelled: false,
    truncated: false,
    timestamp: Date.now(),
  };
  sm.appendMessage({ ...cmd, command: 'hidden', excludeFromContext: true });
  sm.appendMessage(cmd);
  sm.appendCustomMessageEntry('note', 'hidden', false);
  sm.appendCustomMessageEntry('note', 'visible', true, { private: 'hidden' });
  const rows = await read(await start());
  assert.deepEqual(
    rows.map((r) => r.role),
    ['assistant', 'toolCall', 'assistant', 'bashExecution', 'custom'],
  );
  assert.deepEqual(
    rows.map((r) => r.text),
    ['before', undefined, 'after', 'hi', 'visible'],
  );
  assert.deepEqual(rows[1].arguments, args);
  assert.equal(rows[1].namespace, 'example');
  assert.equal(new Set(rows.map((r) => r.id)).size, rows.length);
  assert.doesNotMatch(JSON.stringify(rows), /hidden/);
  await files.close('script');
  sm.appendMessage(result('unknown', 'completed', 'c'));
  const updated = await read(await start());
  assert.deepEqual(updated.slice(0, -1), rows);
  assert.equal(updated.at(-1).callId, rows[1].callId);
});

test('a malformed call retains the submitted argument error', async (t) => {
  const { sm, start } = setup(t);
  const argumentsError = 'Invalid JSON: {"key":';
  sm.appendMessage(
    assistant([{ type: 'toolCall', id: 'invalid', name: 'example', arguments: {}, argumentsError }]),
  );
  assert.equal((await read(await start()))[0].argumentsError, argumentsError);
});

test('warm reads tolerate concurrent appends without walking the archive; paths stay private and expire', async (t) => {
  const { sm, files, start } = setup(t);
  for (let i = 0; i < 2000; i++) sm.appendMessage(user('record ' + i));
  sm.appendCompaction('cut', null, 100);
  const first = await start();
  const info = await stat(first.path);
  assert.equal(info.mode & 0o777, 0o400);
  assert.equal((await stat(dirname(first.path))).mode & 0o777, 0o700);
  await files.close('script');
  await missing(first.path);
  sm.appendMessage(user('uncompacted chat'));
  const get = sm.getEntry.bind(sm);
  let visited = 0;
  sm.getEntry = (id) => {
    visited++;
    return get(id);
  };
  const building = start();
  sm.appendCustomEntry('agent', { state: 'running' });
  sm.appendMessage(user('during export'));
  const next = await building;
  assert.notEqual(first.path, next.path);
  assert.equal((await stat(next.path)).ino, info.ino);
  assert(visited <= 5, `walked ${visited} entries`);
  assert.equal(next.count, 2001);
  assert.equal((await read(next)).at(-1).text, 'uncompacted chat');
  assert.equal((await stat(next.path)).mode & 0o777, 0o400);
  await files.close('script');
  await missing(next.path);
  assert.equal((await read(await start())).at(-1).text, 'during export');
});

test('direct refresh stops at its invocation leaf even when queued', async (t) => {
  const { sm, get } = setup(t);
  sm.appendMessage(user('first'));
  const first = await get('');
  sm.appendMessage(user('second'));
  const pending = get('');
  sm.appendMessage(user('third'));
  const next = await pending;
  assert.equal(next.path, first.path);
  assert.deepEqual((await read(next)).map((r) => r.text), ['first', 'second']);
  assert.equal((await get('')).count, 3);
});

test('a sibling branch or reset during export invalidates the snapshot', async (t) => {
  const { sm, files, start, get } = setup(t);
  const root = sm.appendMessage(user('root'));
  sm.appendMessage(user('abandoned'));
  const pending = start();
  sm.branch(root);
  sm.appendMessage(user('sibling'));
  await assert.rejects(pending, /changed/);
  const current = await get();
  assert.equal((await read(current)).at(-1).text, 'sibling');
  const other = start('other');
  await Promise.all([assert.rejects(other, /abort/i), files.reset()]);
  await missing(current.path);
});

test('concurrent scripts never share a writable inode; changed and deleted snapshots are rebuilt', async (t) => {
  const { sm, files, start } = setup(t);
  sm.appendMessage(user('pristine'));
  sm.appendCompaction('cut', null, 1);
  const [a, b] = await Promise.all([start('a'), start('b')]);
  assert.notEqual((await stat(a.path)).ino, (await stat(b.path)).ino);
  await chmod(a.path, 0o600);
  await writeFile(a.path, 'tampered');
  assert.equal((await read(b))[0].text, 'pristine');
  await files.close('a');
  const c = await start('c');
  assert.equal((await read(c))[0].text, 'pristine');
  await rm(c.path);
  await files.close('c');
  assert.equal((await read(await start('d')))[0].text, 'pristine');
  await Promise.all(['b', 'd'].map((id) => files.close(id)));
  await missing(a.path);
  await missing(b.path);
});

test('a JSON row exactly as large as the buffer still gets its newline', async (t) => {
  const { sm, start } = setup(t);
  const { id, timestamp, message } = sm.getEntry(sm.appendMessage(user('')));
  const overhead = Buffer.byteLength(JSON.stringify({ id, timestamp, role: 'user', text: '' }));
  message.content = 'x'.repeat(512 * 1024 - overhead);
  sm.appendMessage(user('next'));
  assert.deepEqual((await read(await start())).map((r) => r.text), [message.content, 'next']);
});

test('UTF-8, large lines and edit requests round-trip across byte batches', async (t) => {
  const { sm, start } = setup(t);
  const body = 'a🌗\n"\\é'.repeat(160000);
  sm.appendMessage(user('first'));
  sm.appendMessage(result('read', body, 'huge'));
  const edits = [{ oldText: 'b', newText: 'c' }];
  sm.appendMessage(
    assistant([
      { type: 'toolCall', id: 'e', name: 'edit', arguments: { path: 'a', edits: JSON.stringify(edits) } },
    ]),
  );
  for (let i = 0; i < 2000; i++) sm.appendMessage(user('t\n\t🦊' + i + 'α'.repeat(110)));
  sm.appendCompaction('cut', null, 1);
  const rows = await read(await start());
  assert.equal(rows.length, 2003);
  assert.equal(rows[0].text, 'first');
  assert.equal(rows[1].text, body);
  assert.deepEqual(rows[2].arguments, { path: 'a', edits: JSON.stringify(edits) });
});

test('no eager export, and a failed Code Mode script revokes its visible path', async (t) => {
  let path;
  const observe = (pi) =>
    pi.on('tool_execution_end', (e) => {
      if (e.toolName === 'history_file') path = e.result.structuredContent.path;
    });
  const f = await fixture((sm) => sm.appendMessage(user('archive text')), [observe]);
  t.after(f.close);
  await f.run('return 42');
  assert.equal(path, undefined);
  await assert.rejects(
    f.run('await tools.history_file({}); throw Error("intentional failure")'),
    /intentional failure/,
  );
  assert(path);
  await missing(path);
});

test('cancellation or edit during a build does not publish a stale file; later calls can retry', async (t) => {
  const { sm, start, get } = setup(t);
  const target = sm.appendMessage(user('no longer visible'));
  for (let i = 0; i < 2500; i++) sm.appendMessage(user('x'.repeat(1500)));
  sm.appendCompaction('cut', null, 100);
  const signal = new AbortController();
  const pending = start('a', signal.signal);
  const other = start('b');
  await tick();
  signal.abort();
  await assert.rejects(pending, /abort/i);
  assert.equal((await other).count, 2501);
  const retry = get('a');
  await tick();
  sm.appendContextEdit(target, null);
  await assert.rejects(retry, /changed/);
  assert.equal((await get('a')).count, 2500);
});

test('warm cancellation and shared waiter cancellation do not orphan the active file', async (t) => {
  const { sm, files, start, get } = setup(t);
  sm.appendMessage(user('archived'));
  sm.appendCompaction('cut', null, 1);
  await start();
  await files.close('script');
  const a = new AbortController();
  const warm = start('script', a.signal);
  a.abort();
  await assert.rejects(warm, /abort/i);
  const success = get();
  const b = new AbortController();
  const waiter = get('script', b.signal);
  b.abort();
  await assert.rejects(waiter, /abort/i);
  const file = await success;
  assert.equal((await read(file))[0].text, 'archived');
  const closing = files.close('script');
  await files.reset();
  await missing(file.path);
  await closing;
});

test('idle expiry forces a fresh walk without expiring an active file', async (t) => {
  const { sm, files, start } = setup(t, 30);
  sm.appendMessage(user('archived'));
  sm.appendCompaction('cut', null, 99);
  const active = await start();
  await new Promise((resolve) => setTimeout(resolve, 70));
  await access(active.path);
  await files.close('script');
  await new Promise((resolve) => setTimeout(resolve, 70));
  const get = sm.getEntry.bind(sm);
  let visits = 0;
  sm.getEntry = (id) => {
    visits++;
    return get(id);
  };
  await start();
  assert(visits > 0);
});
