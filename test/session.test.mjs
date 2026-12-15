import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createAssistantMessageEventStream, getCurrentTools } from '@earendil-works/pi-ai';
import { getBuiltinModel } from '@earendil-works/pi-ai/providers/all';
import {
  createAgentSession,
  DefaultResourceLoader,
  getLatestCompactionEntry,
  ModelRuntime,
  SessionManager,
  SettingsManager,
} from '@earendil-works/pi-coding-agent';
import { checkpoint, deferred, route } from '../src/native.ts';

const codex = { ...getBuiltinModel('openai-codex', 'gpt-6-luna'), contextWindow: 10000 };
const claude = {
  ...codex,
  provider: 'claude-code',
  api: 'claude-code-stream-json',
  id: 'claude-haiku-5-5',
  baseUrl: 'process://claude-code',
};
const anthropic = {
  ...codex,
  provider: 'anthropic',
  api: 'anthropic-messages',
  id: 'claude-haiku-5-5',
  baseUrl: 'https://api.anthropic.com',
};
const text = (text) => [{ type: 'text', text }];
const user = (content) => ({ role: 'user', content, timestamp: Date.now() });
function assistant(model, content, totalTokens = 100) {
  return {
    role: 'assistant',
    provider: model.provider,
    model: model.id,
    api: model.api,
    timestamp: Date.now(),
    stopReason: 'stop',
    content: text(content),
    usage: {
      input: totalTokens - 5,
      output: 5,
      cacheWrite: 0,
      cacheRead: 0,
      totalTokens,
      cost: { input: 0, output: 0, cacheWrite: 0, cacheRead: 0, total: 0 },
    },
  };
}
const item = { type: 'compaction', id: 'cmp_a', encrypted_content: 'encrypted-test' };
const block = { type: 'compaction', content: 'portable handoff', signature: 'signed-test' };

// Real Pi dispatch, projection, disk, /compact and extension loader. Script only the model transport.
async function fixture(t, model, options = {}) {
  const dir = await mkdtemp(join(tmpdir(), 'native-test-'));
  const errors = [],
    sent = [],
    handoffs = [],
    native = [];
  const sm = SessionManager.create(dir, dir);
  options.seed?.(sm);
  const old = sm.appendMessage(user('Old evidence A820'));
  sm.appendMessage(assistant(model, 'Earlier work.'));
  if (options.image) sm.appendMessage(user([{ type: 'image', mimeType: 'image/png', data: 'secret-image' }]));
  sm.appendMessage(user('Next task'));
  sm.appendMessage(assistant(model, 'Retained answer. '.repeat(24)));
  const settingsManager = SettingsManager.inMemory({
    compaction: {
      enabled: options.enabled ?? true,
      reserveTokens: 200,
      keepRecentTokens: options.keepRecentTokens ?? 40,
      modelOverrides: { [`${model.provider}/${model.id}`]: { reserveTokens: 1000 } },
    },
    images: { blockImages: Boolean(options.image) },
    cacheWarming: 'off',
    retry: { enabled: true, baseDelayMs: 1, maxRetries: 1 },
  });
  const runtime = await ModelRuntime.create({
    authPath: join(dir, 'auth'),
    modelsPath: null,
    modelsStorePath: join(dir, 'catalog'),
    refreshOnCreate: false,
  });
  runtime.hasConfiguredAuth = () => true;
  runtime.checkAuth = async () => ({ type: 'api_key' });
  runtime.getAuth = async () => ({ auth: { apiKey: 'fixture' } });
  runtime.getRegisteredNativeProvider = () => ({ supportsSignedCompaction: options.patched ?? true });
  runtime.streamSimple = (m, { messages }, opts) => {
    const stream = createAssistantMessageEventStream();
    queueMicrotask(async () => {
      if (opts.signal?.aborted) {
        stream.push({ type: 'error', reason: 'aborted', error: { ...assistant(m, ''), stopReason: 'aborted' } });
        stream.end();
        return;
      }
      options.inspect?.(messages);
      const tools = getCurrentTools(messages).map((t) => t.name);
      const chat = messages
        .filter((x) => x.role !== 'system')
        .map((x) => ({
          role: x.role,
          content: typeof x.content === 'string' ? text(x.content) : structuredClone(x.content),
        }));
      const payload =
        m.provider === 'claude-code'
          ? { api: m.api, frames: chat.map((message) => ({ message })), tools }
          : m.provider === 'anthropic'
            ? { model: m.id, messages: chat, betas: ['base'], tools }
            : {
              model: m.id,
              input: [
                { type: 'additional_tools', tools },
                { role: 'developer', content: 'sys' },
                ...chat.map((x) => ({ ...x, content: x.content.map((c) => ({ ...c, type: 'input_text' })) })),
              ],
            };
      const request = (await opts.onPayload?.(payload, m)) ?? payload;
      let reply;
      if (request.compaction || request.input?.at(-1).type === 'compaction_trigger') {
        native.push({ request, signal: opts.signal, disableContinuation: opts.disableContinuation });
        options.started?.resolve();
        await options.gate;
        reply = assistant(m, '');
        if (m.provider === 'anthropic') {
          const content_block = { ...block, signature: options.invalid ? '' : block.signature };
          await opts.onProviderStreamEvent({ type: 'content_block_start', index: 0, content_block }, m);
          await opts.onProviderStreamEvent(
            {
              type: 'message_delta',
              delta: { stop_reason: 'compaction' },
              usage: { input_tokens: 0, output_tokens: 0, iterations: [{ input_tokens: 95, output_tokens: 5 }] },
            },
            m,
          );
          Object.assign(reply, {
            content: [],
            usage: { ...reply.usage, input: 0, output: 0, totalTokens: 0 },
            stopReason: 'error',
            rawStopReason: 'compaction',
            errorMessage: 'Unhandled stop reason: compaction',
          });
        } else if (request.compaction) {
          reply.rawStopReason = 'compaction';
          reply.diagnostics = [
            {
              type: 'claude-code.compaction',
              details: { block: { ...block, signature: options.invalid ? '' : block.signature } },
            },
          ];
          if (options.billing)
            Object.assign(reply, {
              stopReason: 'error',
              errorMessage:
                'Claude Code billing: this request was charged to Claude usage credits instead of your plan limits.',
            });
        } else
          await opts.onProviderStreamEvent({
            type: 'response.completed',
            response: { status: options.invalid ? 'incomplete' : 'completed', output: [item] },
          });
      } else if (request.input?.some((x) => x.type === 'compaction') && messages.length === 1) {
        handoffs.push({ request, model: m, signal: opts.signal });
        reply = (await options.handoff?.(m)) ?? assistant(m, 'portable handoff');
      } else {
        sent.push(request);
        reply =
          options.answer?.(m, request, sent.length) ??
          assistant(m, 'new response', sent.length === 1 ? 8400 : (options.nextUsage ?? 100));
      }
      stream.push({ type: 'start', partial: reply });
      stream.push(
        reply.stopReason === 'error'
          ? { type: 'error', reason: 'error', error: reply }
          : { type: 'done', reason: reply.stopReason, message: reply },
      );
      stream.end();
    });
    return stream;
  };
  const open = async (target, manager) => {
    const resourceLoader = new DefaultResourceLoader({
      cwd: dir,
      agentDir: dir,
      settingsManager,
      noSkills: true,
      noThemes: true,
      noPromptTemplates: true,
      noContextFiles: true,
      systemPromptOverride: () => 'Synthetic test.',
      additionalExtensionPaths: [join(import.meta.dirname, '../src/index.ts')],
      extensionFactories: options.context ? [(pi) => pi.on('context', options.context)] : [],
    });
    await resourceLoader.reload();
    assert.deepEqual(resourceLoader.getExtensions().errors, []);
    const { session } = await createAgentSession({
      model: target,
      modelRuntime: runtime,
      cwd: dir,
      agentDir: dir,
      sessionManager: manager,
      settingsManager,
      noTools: 'builtin',
      resourceLoader,
    });
    await session.bindExtensions({
      mode: 'rpc',
      uiContext: options.ui,
      onError: (e) => errors.push(e.error),
    });
    assert.deepEqual(session.getActiveToolNames(), ['history_file']);
    return session;
  };
  let session = await open(model, sm);
  t.after(async () => {
    session.dispose();
    await rm(dir, { recursive: true, force: true });
    assert.deepEqual(errors, []);
  });
  return {
    sm,
    old,
    handoffs,
    native,
    sent,
    session,
    async reopen(target) {
      session.dispose();
      session = await open(target, SessionManager.open(sm.getSessionFile(), dir));
      return session;
    },
  };
}

for (const model of [claude, anthropic]) {
  test(`${model.provider}: retired recall never reaches tool changes after reload or during compaction`, async (t) => {
    const requests = [];
    const f = await fixture(t, model, {
      seed(sm) {
        sm.appendMessage({
          role: 'system', content: '', timestamp: Date.now(),
          toolsAdded: [{ name: 'recall', description: 'Old search', parameters: { type: 'object' } }],
        });
        sm.appendMessage(user('Earlier task'));
        sm.appendCompaction('Old summary', null, 50000);
      },
      inspect(messages) {
        requests.push(messages.filter((m) => m.role === 'system').flatMap((m) =>
          [...(m.toolsAdded ?? []), ...(m.toolsRemoved ?? [])].map((t) => t.name)));
      },
    });
    await f.session.reload();
    await f.session.prompt('Continue.');
    await f.session.compact();
    assert.equal(f.native.length, 1);
    const session = await f.reopen(model);
    await session.prompt('Continue again.');
    assert.equal(requests.length, 3);
    for (const names of requests) assert(!names.includes('recall'), JSON.stringify(requests));
    assert.deepEqual(f.sent.map((r) => r.tools), [['history_file'], ['history_file']]);
    assert.equal(f.sm.getBranch()[0].message.toolsAdded[0].name, 'recall');
    assert.equal(f.sm.getBranch().find((e) => e.type === 'compaction').systemMessage.toolsAdded[0].name, 'recall');
  });
}

for (const model of [codex, claude, anthropic]) {
  test(
    `${model.provider}: background overlap, intact tail, reopen, portable switch`,
    { timeout: 15000 },
    async (t) => {
      const gate = Promise.withResolvers();
      const f = await fixture(t, model, { gate: gate.promise });
      await f.session.prompt('Start prefetch.');
      assert.equal(f.native.length, 1);
      await f.session.prompt('Keep this later instruction.');
      assert.equal(getLatestCompactionEntry(f.sm.getBranch()), null);
      gate.resolve();
      const result = await f.session.compact();
      assert.equal(result.summary, model === codex ? deferred : block.content);
      assert.equal(f.native.length, 1);
      const charges = f.sm.getBranch().filter((e) => e.type === 'usage' && e.kind === 'native-compaction');
      assert.equal(
        charges.reduce((n, e) => n + e.usage.totalTokens, 0),
        100,
      );
      if (model === anthropic) assert(charges.every((e) => e.usage.cost.total > 0));
      assert.equal(result.usage, undefined);
      assert.match(JSON.stringify(f.sm.buildSessionContext().messages), /Keep this later instruction/);
      assert.doesNotMatch(JSON.stringify(f.sm.buildSessionContext().messages), /Old evidence/);
      const session = await f.reopen(model);
      await session.prompt('Continue.');
      const wire = f.sent.at(-1);
      assert.match(JSON.stringify(wire), /history_file includes messages and tool results from before compaction/);
      assert.doesNotMatch(JSON.stringify(session.messages), /history_file includes messages and tool results from before compaction/);
      if (model === codex) {
        assert.deepEqual(wire.input[0].tools, ['history_file']);
        assert.deepEqual(
          wire.input.find((x) => x.type === 'compaction'),
          item,
        );
      } else {
        assert.deepEqual(wire.tools, ['history_file']);
        assert.deepEqual((wire.frames?.[0].message ?? wire.messages[0]).content[0], block);
        if (model === anthropic) assert.deepEqual(wire.betas, ['base', 'compact-2026-09-04']);
      }
      const other = await f.reopen(model === codex ? claude : codex);
      assert.equal(f.handoffs.length, 0);
      await other.prompt('Switch.');
      assert.equal(JSON.stringify(f.sent.at(-1)).match(/history_file includes messages and tool results from before compaction/g)?.length, 1);
      if (model === codex) {
        assert.equal(f.handoffs[0].model.id, codex.id);
        assert.doesNotMatch(
          JSON.stringify(f.handoffs[0].request),
          /Switch\.|Keep this later instruction|Retained answer/,
        );
        const cached = await f.reopen(claude);
        await cached.prompt('Continue on the new model.');
        assert.equal(
          cached.sessionManager.getBranch().filter((e) => e.kind === 'native-compaction').length,
          2,
        );
      }
      assert.equal(f.handoffs.length, model === codex ? 1 : 0);
      assert.match(JSON.stringify(f.sent.at(-1)), /portable handoff/);
      assert.doesNotMatch(JSON.stringify(f.sent.at(-1)), /signed-test|encrypted-test/);
    },
  );
  test(`${model.provider}: Pi threshold consumes one prefetched prefix`, async (t) => {
    const f = await fixture(t, model, { nextUsage: 9100 });
    await f.session.prompt('Start prefetch.');
    await f.session.prompt('Cross limit.');
    const entry = getLatestCompactionEntry(f.sm.getBranch());
    assert.equal(entry?.summary, model === codex ? deferred : block.content);
    assert.equal(f.handoffs.length, 0);
    assert.equal(f.native.length, 1);
    assert.match(JSON.stringify(f.sm.buildSessionContext().messages), /Cross limit/);
  });
  test(`${model.provider}: repeated summary text on a sibling branch never restores its checkpoint`, async (t) => {
    const f = await fixture(t, model);
    const first = await f.session.compact();
    const prior = getLatestCompactionEntry(f.sm.getBranch());
    // Give the old entry a distinct opaque marker. Both providers return the same summary on branch B.
    if (model === codex)
      prior.details.window.users = [{ role: 'user', content: [{ type: 'input_text', text: 'A-private' }] }];
    else prior.details.window.block = { ...block, signature: 'A-private' };
    f.sm.branch(f.old);
    f.sm.appendMessage(user('B-only instruction'));
    f.sm.appendMessage(assistant(model, 'B response. '.repeat(24)));
    f.session.refreshContext();
    await f.session.extensionRunner.emit({ type: 'session_tree' });
    const second = await f.session.compact();
    assert.equal(first.summary, second.summary);
    await f.session.prompt('Branch B');
    const wire = JSON.stringify(f.sent.at(-1));
    assert.doesNotMatch(wire, /A-private/);
    assert.match(wire, model === codex ? /encrypted-test/ : /signed-test/);

    // An SDK switch (or an earlier tree listener) can send before our tree notification.
    f.sm.branch(prior.id);
    f.session.refreshContext();
    await f.session.prompt('Back on A');
    assert.match(JSON.stringify(f.sent.at(-1)), /A-private/);
  });
  test(`${model.provider}: overflow retry can cut past an oversized final input`, async (t) => {
    const f = await fixture(t, model, {
      answer(m, request) {
        if (JSON.stringify(request).length <= 40000) return assistant(m, 'recovered');
        return {
          ...assistant(m, ''),
          content: [],
          stopReason: 'error',
          errorMessage:
            'Your input exceeds the context window of this model. Please adjust your input and try again.',
        };
      },
    });
    f.sm.appendMessage(assistant(model, 'x'.repeat(8500)));
    f.session.refreshContext();
    await f.session.prompt('HUGE' + 'Zy4Q'.repeat(8300));
    assert.equal(f.native.length, 0);
    assert.doesNotMatch(JSON.stringify(f.sent.at(-1)), /HUGE/);
    assert.equal(f.session.messages.at(-1).stopReason, 'stop');
  });
  test(`${model.provider}: Pi image blocking applies to native requests`, async (t) => {
    const f = await fixture(t, model, { image: true });
    await f.session.compact();
    const wire = JSON.stringify(f.native[0].request);
    assert.doesNotMatch(wire, /secret-image/);
    assert.match(wire, /Image reading is disabled/);
  });
  test(`${model.provider}: large tool result is summarized, not left over threshold`, async (t) => {
    const f = await fixture(t, model);
    const call = assistant(model, '');
    call.stopReason = 'toolUse';
    call.content = [{ type: 'toolCall', id: 'large', name: 'lookup', arguments: {} }];
    f.sm.appendMessage(call);
    f.sm.appendMessage({
      role: 'toolResult',
      toolName: 'lookup',
      toolCallId: 'large',
      content: text('heavy'.repeat(7300)),
      timestamp: Date.now(),
      isError: false,
    });
    f.sm.appendMessage(assistant(model, 'short'));
    await f.session.compact();
    assert.match(JSON.stringify(f.native[0].request), /heavy/);
    assert.doesNotMatch(JSON.stringify(f.sm.buildSessionContext().messages), /heavy/);
  });
  test(`${model.provider}: invalid native result falls back to Pi`, async (t) => {
    const f = await fixture(t, model, { invalid: true });
    const result = await f.session.compact();
    assert.equal(f.native.length, 1);
    assert.equal(result.details?.native, undefined);
    assert.match(result.summary, /new response/);
  });
}

for (const source of [codex, getBuiltinModel('openai', 'gpt-5.4')]) {
  test(`${source.provider}: repeated cuts stay native until another model needs text`, async (t) => {
    const f = await fixture(t, source, { enabled: false });
    await f.session.compact();
    f.sm.appendMessage(user('Earlier note'));
    f.sm.appendMessage(assistant(source, 'Another answer. '.repeat(24)));
    await f.session.compact();
    assert.equal(f.handoffs.length, 0);
    assert.match(JSON.stringify(f.native[1].request), /encrypted-test/);
    const next = await f.reopen({ ...source, id: 'different-model' });
    await next.prompt('Switch model.');
    await next.prompt('Stay here.');
    assert.equal(f.handoffs.length, 1);
    assert.equal(f.handoffs[0].model.provider, source.provider);
    for (const payload of f.sent) {
      assert.match(JSON.stringify(payload), /portable handoff/);
      assert.doesNotMatch(JSON.stringify(payload), /encrypted-test|native checkpoint/);
    }
    const original = await f.reopen(source);
    await original.prompt('Switch back.');
    assert.match(JSON.stringify(f.sent.at(-1)), /encrypted-test/);
    assert.equal(f.handoffs.length, 1);
  });
}

for (const provider of ['openai', 'openai-codex']) {
  test(`${provider}: a short intact tail does not evict earlier prompts on the second cut`, async (t) => {
    const model = getBuiltinModel(provider, 'gpt-6.3-astra');
    const f = await fixture(t, model, { enabled: false, keepRecentTokens: 60 });
    const prompts = [
      'The secret codeword is PELICAN-42. Reply only: noted.',
      'Use the bash tool to run `echo recipe`, then write three short sentences about recipe data models.',
      'What is the secret codeword? Answer with the codeword only.',
      'Write five short sentences about ingredient tables.',
    ];
    f.sm.resetLeaf();
    for (const [i, reply] of ['noted.', 'Recipe. '.repeat(40), 'PELICAN-42', 'Table. '.repeat(40)].entries()) {
      f.sm.appendMessage(user(prompts[i]));
      f.sm.appendMessage(assistant(model, reply));
      if (i === 1 || i === 3) await f.session.compact();
    }
    const sequence = (request) =>
      request.input
        .filter((x) => x.role === 'user' || x.type === 'compaction')
        .map((x) => (x.type === 'compaction' ? x : x.content[0].text));
    assert.deepEqual(sequence(f.native[1].request), [prompts[0], prompts[1], item, prompts[2], prompts[3]]);
    const next = await f.reopen(model);
    await next.prompt(prompts[2]);
    const replay = sequence(f.sent[0]);
    assert.match(replay[prompts.length + 1], /history_file includes messages and tool results from before compaction/);
    assert.deepEqual(replay, [...prompts, item, replay[prompts.length + 1], prompts[2]]);
    await next.prompt('Continue.');
    const first = f.sent[0].input;
    assert.deepEqual(f.sent[1].input.slice(0, first.length), first);
    assert.equal(JSON.stringify(f.sent[1]).match(/history_file includes messages and tool results from before compaction/g)?.length, 1);
    assert.equal(f.handoffs.length, 0);
  });
}

test('prompt replay respects zero, short tails, small windows and the default budget', async (t) => {
  // Fill the replay budget exactly. No older prompt should fit.
  for (const [keep, contextWindow, budget] of [
    [0, 500_000, 0],
    [60, 500_000, 120],
    [600, 10_000, 1000],
    [20_000, 500_000, 20_000],
  ]) {
    const model = { ...codex, contextWindow };
    const f = await fixture(t, model, { enabled: false, keepRecentTokens: keep });
    f.sm.appendMessage(user('old'));
    f.sm.appendMessage(user('x'.repeat(Math.max(1, budget * 4))));
    f.sm.appendMessage(assistant(model, 'y'.repeat(keep * 4 + 1)));
    const { details } = await f.session.compact();
    const lengths = details.window.users.map((u) => u.content[0].text.length);
    assert.deepEqual(lengths, budget ? [budget * 4] : []);
  }
});

test('signed fallback matches tool identities, not summary prose or another MCP server', () => {
  const summary = 'Use recall if available.';
  const read = (tool_changes) => checkpoint({
    type: 'compaction', id: 'legacy', timestamp: new Date().toISOString(), summary,
    details: { native: route(claude), window: { block: { ...block, content: summary, tool_changes } } },
  });
  const mcp = (server_name) => ({ type: 'tool_removal', tool: { type: 'mcp_tool_reference', server_name, name: 'recall' } });
  for (const changes of [null, [], [mcp('other')]]) assert.deepEqual(read(changes).window.block.tool_changes, changes);
  assert.equal(read([mcp('pi')]), null);
  assert.equal(read([{ type: 'tool_addition', tool: { type: 'tool_definition', definition: { name: 'recall' } } }]), null);
});

for (const model of [claude, anthropic]) {
  for (const [type, name] of [
    ['tool_removal', 'recall'],
    ['tool_addition', 'mcp__pi__recall'],
    ['tool_addition', 'history_file'],
  ]) {
    test(`${model.provider}: saved signed block with ${type} of ${name} after reload`, async (t) => {
      const saved = {
        ...block, content: 'Summary of earlier work', encrypted_content: 'opaque-test',
        tool_changes: [{ type, tool: { type: 'tool_reference', name } }],
      };
      const f = await fixture(t, model, {
        enabled: false,
        seed(sm) {
          sm.appendMessage(user('Earlier task'));
          sm.appendCompaction(saved.content, null, 50000, {
            native: route(model), window: { block: structuredClone(saved) },
          });
        },
      });
      const session = await f.reopen(model);
      await session.reload();
      await session.prompt('Continue.');
      assert.deepEqual(f.sent[0].tools, ['history_file']);
      assert.match(JSON.stringify(f.sent[0]), /Retained answer/);
      assert.deepEqual(getLatestCompactionEntry(session.sessionManager.getBranch()).details.window.block, saved);
      await session.compact();
      assert.equal(f.native.length, 1);
      for (const request of [f.sent[0], f.native[0].request]) {
        const first = (request.frames?.[0].message ?? request.messages[0]).content[0];
        if (name === 'history_file') assert.deepEqual(first, saved);
        else {
          assert.equal(first.type, 'text');
          assert.match(first.text, /Summary of earlier work/);
          assert.doesNotMatch(JSON.stringify(request), /opaque-test|tool_changes|signed-test/);
        }
      }
      await session.prompt('Use the fresh checkpoint.');
      assert.deepEqual((f.sent[1].frames?.[0].message ?? f.sent[1].messages[0]).content[0], block);
    });
  }
}

test('anthropic: a repeated cut summarizes the signed block outside message threads', async (t) => {
  const f = await fixture(t, anthropic, { enabled: false });
  await f.session.compact();
  f.sm.appendMessage(user('Earlier note'));
  f.sm.appendMessage(assistant(anthropic, 'Another answer. '.repeat(24)));
  await f.session.compact();
  assert.equal(f.native.length, 2);
  assert.deepEqual(f.native[1].request.messages[0].content[0], block);
  for (const n of f.native) assert.deepEqual(n.request.betas, ['base', 'compact-2026-09-04']);
  assert(f.native.every((n) => n.disableContinuation));
});

test('switch then compact without a chat turn uses the handoff in the new checkpoint', async (t) => {
  const f = await fixture(t, codex);
  await f.session.compact();
  f.sm.appendMessage(user('Earlier note'));
  f.sm.appendMessage(assistant(codex, 'Another answer. '.repeat(24)));
  const next = await f.reopen(claude);
  await next.compact();
  assert.equal(f.handoffs.length, 1);
  assert.match(JSON.stringify(f.native[1].request), /portable handoff/);
  assert.doesNotMatch(JSON.stringify(f.native[1].request), /encrypted-test|native checkpoint/);
});

test('instruction and failed native fallback give Pi the previous text, not a placeholder', async (t) => {
  for (const instructions of ['only files', undefined]) {
    const options = {};
    const f = await fixture(t, codex, options);
    await f.session.compact();
    f.sm.appendMessage(user('Earlier note'));
    f.sm.appendMessage(assistant(codex, 'Another answer. '.repeat(24)));
    options.invalid = true;
    await f.session.compact(instructions);
    assert.equal(f.handoffs.length, 1);
    assert.match(JSON.stringify(f.sent), /portable handoff/);
    assert.doesNotMatch(JSON.stringify(f.sent), /encrypted-test|native checkpoint/);
  }
});

const summarizing = 'Summarizing native checkpoint…';

for (const outcome of ['incomplete', 'cancelled']) {
  test(`pre-prompt handoff: ${outcome} does not cause a second attempt`, async (t) => {
    const working = [];
    const f = await fixture(t, codex, {
      ui: { setWorkingMessage: (message) => working.push(message), notify() {} },
      handoff(m) {
        if (outcome === 'cancelled') next.abortCompaction();
        else return { ...assistant(m, 'partial'), stopReason: 'length' };
      },
    });
    await f.session.compact();
    f.sm.appendMessage(user('Earlier note'));
    f.sm.appendMessage({ ...assistant(codex, 'More work. '.repeat(24), 8400), timestamp: Date.now() + 1 });
    const next = await f.reopen({ ...claude, contextWindow: 8500 });
    const starts = [];
    next.subscribe((e) => {
      if (e.type === 'compaction_start') starts.push(e.reason);
    });
    await next.prompt('Switch.');
    assert.deepEqual(starts, ['threshold']);
    assert.deepEqual(working, [summarizing, undefined]);
    assert.equal(f.handoffs.length, 1);
    assert.equal(f.sent.length, 0);
  });
}

test('failed handoff aborts the destination request and is not cached', async (t) => {
  const options = { handoff: (m) => ({ ...assistant(m, 'partial'), stopReason: 'length' }) };
  const f = await fixture(t, codex, options);
  await f.session.compact();
  const next = await f.reopen(claude);
  await next.prompt('Switch.');
  assert.equal(f.sent.length, 0);
  assert.equal(f.handoffs.length, 1);
  delete options.handoff;
  await next.prompt('Try again.');
  assert.equal(f.handoffs.length, 2);
  assert.match(JSON.stringify(f.sent.at(-1)), /portable handoff/);
});

test('only an uncached handoff changes the working message while the source model runs', async (t) => {
  const working = [];
  const f = await fixture(t, codex, {
    ui: { setWorkingMessage: (message) => working.push(message) },
    handoff() {
      working.push('source request');
    },
  });
  await f.session.compact();
  const next = await f.reopen(anthropic);
  await next.prompt('Switch.');
  await next.prompt('Continue.');
  assert.deepEqual(working, [summarizing, 'source request', undefined]);
});

test('aborting a model switch keeps the submitted message but does not cache a partial handoff', async (t) => {
  const started = Promise.withResolvers();
  const gate = Promise.withResolvers();
  const options = {
    handoff() {
      started.resolve();
      return gate.promise;
    },
  };
  const f = await fixture(t, codex, options);
  await f.session.compact();
  const next = await f.reopen(anthropic);
  const prompt = next.prompt('Switch models.');
  await started.promise;
  const abort = next.abort();
  gate.resolve();
  await Promise.all([prompt, abort]);
  const branch = next.sessionManager.getBranch();
  const users = branch.filter((e) => e.type === 'message' && e.message.role === 'user');
  assert.deepEqual(users.at(-1).message.content, text('Switch models.'));
  assert(!branch.some((e) => e.customType === 'native-compaction:handoff'));
  assert.equal(f.sent.length, 0);
  delete options.handoff;
  await next.prompt('Retry.');
  assert.equal(f.handoffs.length, 2);
  assert.equal(f.sent.length, 1);
  assert.match(JSON.stringify(f.sent[0]), /portable handoff.*Retry\./);
});

test('concurrent readers share one handoff, but an edit during the request prevents persistence', async (t) => {
  const gate = Promise.withResolvers();
  const f = await fixture(t, codex, { handoff: () => gate.promise });
  await f.session.compact();
  const next = await f.reopen(claude);
  const read = () => next.extensionRunner.emitContext(next.messages);
  const readers = [read(), read()];
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(f.handoffs.length, 1);
  next.sessionManager.appendContextEdit(f.old, null);
  gate.resolve();
  const results = await Promise.all(readers);
  assert.doesNotMatch(JSON.stringify(results), /portable handoff/);
  assert(!next.sessionManager.getBranch().some((e) => e.customType === 'native-compaction:handoff'));
});

test('a different source endpoint cannot receive the checkpoint, even for text compaction', async (t) => {
  const f = await fixture(t, { ...codex, baseUrl: 'https://other.invalid' });
  await f.session.compact();
  f.sm.appendMessage(user('Earlier note'));
  f.sm.appendMessage(assistant(codex, 'Another answer. '.repeat(24)));
  const next = await f.reopen(claude);
  await assert.rejects(next.compact('only files'), /cancelled/i);
  assert.equal(f.handoffs.length + f.sent.length, 0);
  assert.equal(getLatestCompactionEntry(next.sessionManager.getBranch()).summary, deferred);
});

test('older checkpoints with portable summaries never pay for a handoff', async (t) => {
  const f = await fixture(t, codex);
  const { details, firstKeptEntryId } = await f.session.compact();
  f.sm.appendCompaction('existing summary', firstKeptEntryId, 100, details);
  const next = await f.reopen(claude);
  await next.prompt('Switch.');
  assert.match(JSON.stringify(f.sent.at(-1)), /existing summary/);
  assert.equal(f.handoffs.length, 0);
});

test('no speculation when disabled; custom instructions and unpatched Claude stay on Pi', async (t) => {
  const f = await fixture(t, codex, { enabled: false });
  await f.session.prompt('task');
  await f.session.compact('include only files');
  assert.equal(f.native.length, 0);
  const other = await fixture(t, claude, { patched: false });
  await other.session.compact();
  assert.equal(other.native.length, 0);
  assert(other.sent.length > 0);
  assert(other.sent.every((req) => !req.compaction));
});

test('a 503 retry, reopen and subsequent cut all keep the encrypted checkpoint', async (t) => {
  const f = await fixture(t, codex, {
    answer(m, _, n) {
      if (n === 1)
        return { ...assistant(m, ''), stopReason: 'error', errorMessage: '503 Service Unavailable' };
      return assistant(m, 'New answer. '.repeat(24));
    },
  });
  await f.session.compact();
  const events = [];
  f.session.subscribe((e) => events.push(e.type));
  await f.session.prompt('retry me');
  assert(events.includes('auto_retry_start'));
  assert.equal(f.sent.length, 2);
  assert(f.sm.getBranch().some((e) => e.type === 'context_edit'));
  const next = await f.reopen(codex);
  await next.prompt('continue');
  await next.compact();
  assert.equal(f.native.length, 2);
  for (const request of [...f.sent, f.native[1].request]) {
    assert.match(JSON.stringify(request), /encrypted-test/);
    assert.doesNotMatch(JSON.stringify(request), /native checkpoint/);
  }
  assert.equal(f.handoffs.length, 0);
});

for (const reason of ['overflow', 'length']) {
  test(`${reason} recovery after a cut gives Pi real history exactly once`, async (t) => {
    const model = { ...codex, maxTokens: 400 };
    const f = await fixture(t, model, {
      answer(m, _, n) {
        if (n > 1) return assistant(m, 'Recovered');
        const reply = { ...assistant(m, 'partial'), timestamp: Date.now() + 1 };
        if (reason === 'length') return { ...reply, stopReason: 'length' };
        const errorMessage = 'Your input exceeds the context window of this model.';
        return { ...reply, stopReason: 'error', errorMessage };
      },
    });
    await f.session.compact();
    await f.session.prompt('follow-up'.repeat(60));
    assert.equal(f.handoffs.length, 1);
    assert.match(JSON.stringify(f.sent[1]), /portable handoff/);
    assert.doesNotMatch(JSON.stringify(f.sent), /native checkpoint/);
    assert.equal(f.session.messages.at(-1).stopReason, 'stop');
  });
}

test('editing the first retained entry preserves a cached handoff without reviving that entry', async (t) => {
  const f = await fixture(t, codex);
  const { firstKeptEntryId } = await f.session.compact();
  const next = await f.reopen(claude);
  await next.prompt('switch');
  next.sessionManager.appendContextEdit(firstKeptEntryId, null);
  next.refreshContext();
  await next.prompt('after edit');
  assert.equal(f.handoffs.length, 1);
  assert.match(JSON.stringify(f.sent.at(-1)), /portable handoff/);
  assert.doesNotMatch(JSON.stringify(f.sent.at(-1)), /Retained answer|encrypted-test/);
});

test('a prepended message does not hide the checkpoint', async (t) => {
  const f = await fixture(t, codex, {
    context: ({ messages }) => ({ messages: [user('Extra context'), ...messages] }),
  });
  await f.session.compact();
  await f.session.prompt('continue');
  const wire = JSON.stringify(f.sent.at(-1));
  assert.match(wire, /Extra context.*encrypted-test/);
  assert.doesNotMatch(wire, /native checkpoint/);
});

test('switching back during request preparation cannot insert the previous route’s checkpoint', async (t) => {
  const f = await fixture(t, codex, { context: async () => f.session.setModel(codex) });
  await f.session.compact();
  await f.session.setModel({ ...codex, provider: 'openai', api: 'openai-responses' });
  await f.session.prompt('switch during preparation');
  assert.doesNotMatch(JSON.stringify(f.sent), /encrypted-test|A820/);
});

test('an absent tail boundary cannot make an archived edit look safe', async (t) => {
  const f = await fixture(t, codex);
  const { details } = await f.session.compact();
  f.sm.appendCompaction(
    'Earlier history is in a native checkpoint. Use recall to recover specific messages.',
    'missing-id',
    100,
    details,
  );
  f.sm.appendContextEdit(f.old, null);
  const next = await f.reopen(codex);
  await next.prompt('continue');
  assert.doesNotMatch(JSON.stringify(f.sent), /A820|encrypted-test|Use recall/);
});

test('an edit after compaction invalidates detached user text on replay and subsequent cuts', async (t) => {
  const f = await fixture(t, codex);
  const first = await f.session.compact();
  assert.match(JSON.stringify(first.details.window.users), /A820/);
  f.sm.appendContextEdit(f.old, null);
  const session = await f.reopen(codex);
  await session.prompt('continue');
  assert.doesNotMatch(JSON.stringify(f.sent.at(-1)), /A820|encrypted-test/);
  session.sessionManager.appendMessage(user('follow-up'));
  session.sessionManager.appendMessage(assistant(codex, 'more'.repeat(200)));
  await session.compact();
  assert.equal(f.native.length, 2);
  assert.doesNotMatch(JSON.stringify(f.native[1].request), /A820|encrypted-test/);
});

test('already cancelled compaction makes no model requests', async (t) => {
  const f = await fixture(t, codex);
  f.session.subscribe((e) => {
    if (e.type === 'compaction_start') f.session.abortCompaction();
  });
  await assert.rejects(f.session.compact(), /cancelled/i);
  assert.equal(f.native.length + f.sent.length, 0);
});

test('billing stop during background compaction stops tool-loop continuation', async (t) => {
  const f = await fixture(t, claude, {
    billing: true,
    answer(m, _, n) {
      if (n === 1)
        return {
          ...assistant(m, '', 8150),
          stopReason: 'toolUse',
          content: [{ type: 'toolCall', id: 'call1', name: 'history_file', arguments: {} }],
        };
    },
  });
  await f.session.prompt('start');
  assert.equal(f.native.length, 1);
  assert.equal(f.sent.length, 1);
});

test('ordinary billing error does not start a recovery compaction', async (t) => {
  const f = await fixture(t, claude, {
    answer(m) {
      const error = assistant(m, '');
      return {
        ...error,
        content: [],
        usage: { ...error.usage, input: 0, output: 0, totalTokens: 0 },
        stopReason: 'error',
        errorMessage:
          'Claude Code billing: this request was charged to Claude usage credits instead of your plan limits.',
      };
    },
  });
  f.sm.appendMessage(assistant(claude, 'last turn', 8850));
  f.session.refreshContext();
  await f.session.prompt('Start.'.repeat(120));
  assert.equal(f.sent.length, 1);
  assert.equal(f.native.length, 0);
});

test('a provider billing stop cancels instead of issuing paid fallback requests', async (t) => {
  const f = await fixture(t, claude, { billing: true });
  await assert.rejects(f.session.compact(), /cancelled/i);
  assert.equal(f.native.length, 1);
  assert.equal(f.sent.length, 0);
  assert.equal(getLatestCompactionEntry(f.sm.getBranch()), null);
});

for (const change of ['branch', 'edit', 'append']) {
  test(`revalidate at commit after concurrent ${change}`, async (t) => {
    const gate = Promise.withResolvers();
    const started = Promise.withResolvers();
    const { session, sm, old } = await fixture(t, codex, { gate: gate.promise, started });
    const pending = session.compact();
    await started.promise;
    if (change === 'branch') sm.branch(old);
    if (change === 'edit') sm.appendContextEdit(old, null);
    sm.appendMessage(user('Keep this new turn.'));
    gate.resolve();
    if (change === 'append') assert.equal((await pending).summary, deferred);
    else {
      await assert.rejects(pending, /cancelled/i);
      assert.equal(getLatestCompactionEntry(sm.getBranch()), null);
    }
    assert.match(JSON.stringify(sm.buildSessionContext().messages), /Keep this new turn/);
  });
}

test('SDK disposal aborts pending prefetch', async (t) => {
  const gate = Promise.withResolvers();
  const f = await fixture(t, codex, { gate: gate.promise });
  await f.session.prompt('Prefetch.');
  f.session.dispose();
  assert(f.native[0].signal.aborted);
  gate.resolve();
});

test('cancellation discards a pending background result', async (t) => {
  const gate = Promise.withResolvers();
  const f = await fixture(t, codex, { gate: gate.promise });
  await f.session.prompt('Start prefetch.');
  assert.equal(f.native.length, 1);
  await f.session.extensionRunner.emit({ type: 'session_shutdown', reason: 'reload' });
  assert(f.native[0].signal.aborted);
  gate.resolve();
  assert.equal(getLatestCompactionEntry(f.sm.getBranch()), null);
});

test('direct calls refresh the same file within a run and revoke it at agent end', async (t) => {
  const f = await fixture(t, codex, {
    enabled: false,
    answer(m, _, n) {
      if (n <= 2)
        return {
          ...assistant(m, ''),
          stopReason: 'toolUse',
          content: [{ type: 'toolCall', id: 'history-' + n, name: 'history_file', arguments: {} }],
        };
    },
  });
  const reads = [];
  f.session.subscribe((e) => {
    if (e.type === 'tool_execution_end' && e.toolName === 'history_file' && !e.isError) {
      const { path, count } = JSON.parse(e.result.content[0].text);
      reads.push({ path, count, body: readFileSync(path, 'utf8') });
    }
  });
  await f.session.prompt('recent request');
  assert.equal(reads.length, 2);
  assert.equal(reads[0].path, reads[1].path);
  assert.match(reads[0].body, /Old evidence A820/);
  assert.match(reads[0].body, /recent request/);
  assert(reads[1].body.startsWith(reads[0].body));
  assert(reads[1].count > reads[0].count);
  assert(!existsSync(reads[1].path));
});

test('old encrypted checkpoints survive native replay and a provider switch', async (t) => {
  const f = await fixture(t, codex);
  const { details } = await f.session.compact();
  f.sm.appendCompaction(
    'Earlier history is in a native checkpoint. Use recall to recover specific messages.',
    null,
    100,
    details,
  );
  const same = await f.reopen(codex);
  await same.prompt('continue');
  assert.deepEqual(
    f.sent.at(-1).input.find((x) => x.type === 'compaction'),
    item,
  );
  assert.doesNotMatch(JSON.stringify(f.sent.at(-1)), /Use recall/);
  const switched = await f.reopen(claude);
  await switched.prompt('different provider');
  assert.equal(f.handoffs.length, 1);
  assert.match(JSON.stringify(f.sent.at(-1)), /portable handoff/);
});
