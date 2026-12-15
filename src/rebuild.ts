import {
  buildSessionProjection,
  convertToLlm,
  generateSummaryWithUsage,
  serializeConversation,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionEntry,
  type SessionProjection,
} from '@earendil-works/pi-coding-agent';
import { isDeferred, route } from './native.ts';

function prefix(branch: SessionEntry[], id: string) {
  if (branch.length > 50_000) throw new Error('Checkpoint branch too large');
  const cut = branch.find((e) => e.id === id);
  if (cut?.type !== 'compaction') throw new Error('Checkpoint not on current branch');
  const end = branch.findIndex((e) => e.id === cut.firstKeptEntryId);
  if (end < 0 || end > branch.indexOf(cut)) throw new Error('Invalid checkpoint boundary');

  // Projection walks parent IDs. Bridge removed cuts and keep even post-cut edits,
  // but never project the retained tail, later conversation or a branch summary.
  const seen = new Map<string, SessionEntry>();
  const path: SessionEntry[] = [];
  for (const [i, e] of branch.entries()) {
    if (!e.id || seen.has(e.id) || e.parentId !== (branch[i - 1]?.id ?? null))
      throw new Error('Incomplete checkpoint branch');
    if (e.type === 'context_edit') {
      const target = seen.get(e.targetId);
      if (
        target?.type !== 'custom_message' &&
        !(target?.type === 'message' && ['user', 'assistant', 'toolResult'].includes(target.message.role))
      )
        throw new Error('Invalid checkpoint edit');
    }
    seen.set(e.id, e);
    if (e.type === 'context_edit' || (i < end && (e.type === 'message' || e.type === 'custom_message')))
      path.push({ ...e, parentId: path.at(-1)?.id ?? null });
  }
  return buildSessionProjection(path).messages;
}

export async function rebuild(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  id: string,
  signal?: AbortSignal,
): Promise<string> {
  signal?.throwIfAborted();
  const { model, sessionManager } = ctx;
  if (!model) throw new Error('No selected model');
  const selected = route(model);
  const branch = sessionManager.getBranch();
  const check = () => {
    signal?.throwIfAborted();
    if (ctx.model !== model || route(model) !== selected) throw new Error('Checkpoint route changed');
    const now = ctx.sessionManager.getBranch();
    if (branch.some((e, i) => now[i] !== e) || now.slice(branch.length).some((e) => e.type !== 'usage'))
      throw new Error('Checkpoint branch changed');
  };

  // Charge one token per UTF-8 byte; reserve prompt framing, previous summary
  // and output separately. Plan all calls before spending any quota.
  const window = Math.min(model.contextWindow, 128 * 1024);
  const summaryBytes = Math.min(16 * 1024, Math.floor(window / 4));
  const maxTokens = Math.min(model.maxTokens, 4096, Math.floor(window / 4));
  const budget = window - 2048 - summaryBytes - maxTokens;
  if (!Number.isSafeInteger(budget) || budget < 1024 || maxTokens <= 0) throw new Error('Invalid model budget');
  const chunks: SessionProjection['messages'][] = [];
  let remaining = 0;
  for (const message of prefix(branch, id)) {
    if (message.role === 'assistant' && ['aborted', 'error'].includes(message.stopReason)) continue;
    if (message.role === 'custom' && !message.display) continue;
    if (message.role === 'branchSummary' || message.role === 'compactionSummary' || message.role === 'system') continue;
    if ('content' in message && Array.isArray(message.content) && message.content.some((b) => b.type === 'image'))
      throw new Error('Unsupported checkpoint image');
    // Measure exactly what Pi will summarize, including tool arguments and its
    // standard tool-result clipping. Keep the original projected messages.
    const serialized = serializeConversation(convertToLlm([message]));
    if (!serialized) continue;
    const bytes = Buffer.byteLength(serialized) + 2;
    if (bytes > remaining) {
      if (bytes > budget || chunks.length === 4) throw new Error('Checkpoint exceeds rebuild budget');
      chunks.push([]);
      remaining = budget;
    }
    chunks.at(-1)!.push(message);
    remaining -= bytes;
  }
  if (!chunks.length) throw new Error('No checkpoint history');

  let summary = '';
  for (const chunk of chunks) {
    const { text } = await generateSummaryWithUsage(
      chunk, model, undefined, undefined, undefined, signal, undefined, summary, 'off',
      async (_, context, options) => {
        const stream = ctx.modelRegistry.streamSimple(model, context, {
          ...options, maxTokens, maxRetries: 0, disableContinuation: true,
          onPayload(payload, target) {
            check();
            const wire = (payload as { model?: string }).model;
            if (route(target) !== selected || (wire !== undefined && wire !== model.id))
              throw new Error('Checkpoint route changed');
          },
        });
        // Pi's result() is a shared promise. Check the actual stop reason before
        // Pi extracts text (even an aborted stream can contain partial text).
        const result = await stream.result();
        const { provider, model: name, usage } = result;
        if (usage.totalTokens) pi.appendUsage({ kind: 'native-compaction', provider, model: name, usage });
        check();
        if (provider !== model.provider || name !== model.id) throw new Error('Checkpoint route changed');
        if (result.stopReason !== 'stop' || result.content.some((b) => b.type === 'toolCall'))
          throw new Error('Incomplete checkpoint summary');
        return stream;
      },
    );
    check();
    summary = text.trim();
    if (!summary || isDeferred(summary) || Buffer.byteLength(summary) > summaryBytes)
      throw new Error('Invalid checkpoint summary');
  }
  return summary;
}
