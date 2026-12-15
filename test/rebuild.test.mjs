import assert from 'node:assert/strict';
import test from 'node:test';
import { createAssistantMessageEventStream } from '@earendil-works/pi-ai';
import { SessionManager } from '@earendil-works/pi-coding-agent';
import { rebuild } from '../src/rebuild.ts';

const text = (text) => ({ type: 'text', text });
const tool = { type: 'toolCall', id: 'private-id', name: 'read', arguments: { path: 'example.ts' } };

function fixture() {
  const sm = SessionManager.inMemory();
  const model = { provider: 'offline', api: 'test', id: 'selected', baseUrl: 'test:', contextWindow: 10_000, maxTokens: 4000 };
  const calls = [];
  const pi = { appendUsage: ({ kind, provider, model, usage }) => sm.appendUsage(kind, provider, model, usage) };
  const ctx = {
    model, sessionManager: sm,
    modelRegistry: {
      streamSimple(target, context, opts) {
        assert.equal(target, model);
        assert.equal(opts.maxRetries, 0);
        assert.equal(opts.disableContinuation, true);
        assert.equal(opts.maxTokens, 2500);
        opts.onPayload({ model: model.id }, model);
        calls.push(JSON.stringify(context));
        const stream = createAssistantMessageEventStream();
        const reply = {
          role: 'assistant', provider: model.provider, model: model.id, stopReason: 'stop',
          content: [text(`summary ${calls.length}`)], usage: { totalTokens: 10 },
        };
        queueMicrotask(() => {
          ctx.respond?.(reply);
          stream.end(reply);
        });
        return stream;
      },
    },
  };
  const user = (content) => sm.appendMessage({ role: 'user', content, timestamp: Date.now() });
  const cut = (first = null) => sm.appendCompaction('private-checkpoint', first, 100, { native: 'private-blob' });
  return { sm, ctx, user, cut, calls, run: (id, signal) => rebuild(pi, ctx, id, signal) };
}

test('only projected prefix, including latest edits across cuts and after the retained tail', async () => {
  const { sm, user, cut, calls, run } = fixture();
  const root = user('first request');
  user('private-sibling');
  sm.branchWithSummary(root, 'private-branch-summary');
  sm.appendModelChange('private-provider', 'private-model');
  sm.appendMessage({ role: 'system', content: 'private-system' });
  const old = user('private-original');
  sm.appendContextEdit(old, { content: 'private-stale' });
  const hidden = user('private-removed');
  cut();
  for (const stopReason of ['aborted', 'error'])
    sm.appendMessage({ role: 'assistant', stopReason, content: [text('private-partial')] });
  sm.appendMessage({ role: 'assistant', stopReason: 'toolUse', model: 'private-model', content: [
    { type: 'thinking', thinking: 'private-reason' }, tool, text('answer'),
  ] });
  sm.appendMessage({ role: 'toolResult', toolName: 'private-tool', content: [text('x'.repeat(2100) + 'result-end')] });
  const tail = user('private-tail');
  sm.appendContextEdit(hidden, null);
  const id = cut(tail);
  user('private-later');
  cut();
  sm.appendContextEdit(old, { content: 'replacement' });
  assert.equal(await run(id), 'summary 1');
  assert.equal(calls.length, 1);
  assert.match(calls[0], /first request.*replacement.*answer/);
  assert.match(calls[0], /Assistant tool calls.*read.*example.ts.*more characters truncated/);
  assert.doesNotMatch(calls[0], /private-|result-end/);
});

test('self boundary, whole-message updates, usage per call, no cache', async () => {
  const { sm, user, cut, calls, run } = fixture();
  for (let i = 0; i < 4; i++) user(`part${i} ` + 'x'.repeat(2500));
  const id = cut();
  user('later-input');
  assert.equal(await run(id), 'summary 4');
  assert.equal(calls.length, 4);
  for (const [i, call] of calls.entries()) {
    assert.deepEqual(call.match(/part\d/g), [`part${i}`]);
    assert.doesNotMatch(call, /later-input/);
    if (i) assert.ok(call.includes(`summary ${i}`));
  }
  assert.deepEqual(sm.getBranch().filter((e) => e.type === 'usage').map((e) => e.usage.totalTokens), [10, 10, 10, 10]);
  assert.equal(await run(id), 'summary 8');
});

test('reject missing, off-branch, empty, unsupported and excessive input before inference', async () => {
  const { sm, user, cut, calls, run } = fixture();
  await assert.rejects(run(cut()));
  const root = user('root');
  const other = cut();
  sm.branch(root);
  await assert.rejects(run(other));
  await assert.rejects(run(root));
  await assert.rejects(run(cut('missing')));
  user('界'.repeat(2000));
  await assert.rejects(run(cut()), /budget/);
  sm.branch(root);
  for (let i = 0; i < 5; i++) user('a'.repeat(2500));
  await assert.rejects(run(cut()), /budget/);
  sm.branch(root);
  user([{ type: 'image', data: 'image' }]);
  await assert.rejects(run(cut()), /Unsupported/);
  assert.equal(calls.length, 0);
});

test('never accept incomplete, tool-calling, empty or oversized summaries', async () => {
  for (const patch of [
    { stopReason: 'aborted' }, { stopReason: 'length' }, { stopReason: 'error' },
    { content: [text('partial'), tool] }, { content: [text('  ')] }, { content: [text('x'.repeat(4097))] },
  ]) {
    const { ctx, user, cut, run } = fixture();
    user('question');
    ctx.respond = (reply) => Object.assign(reply, patch);
    await assert.rejects(run(cut()));
  }
});

test('abort, route drift and new edits stop the rebuild before a second call', async () => {
  for (const change of ['abort', 'model', 'edit']) {
    const { sm, ctx, calls, user, cut, run } = fixture();
    const first = user('x'.repeat(2500));
    user('y'.repeat(2500));
    const id = cut();
    const controller = new AbortController();
    ctx.respond = () => {
      if (change === 'abort') controller.abort();
      if (change === 'model') ctx.model.baseUrl = 'elsewhere:';
      if (change === 'edit') sm.appendContextEdit(first, null);
    };
    await assert.rejects(run(id, controller.signal));
    assert.equal(calls.length, 1);
  }
});
