import { getCurrentTools, registerSessionResourceCleanup, toToolDeclaration, type Api, type Model, type SystemMessage } from '@earendil-works/pi-ai';
import {
  buildSessionProjection,
  calculateContextTokens,
  convertToLlm,
  estimateTokens,
  SettingsManager,
  type CompactionEntry,
  type ContextWithSystemEvent,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionEntry,
} from '@earendil-works/pi-coding-agent';
import {
  billingStop,
  checkpoint,
  compact,
  deferred,
  handoff,
  isDeferred,
  nativeModel,
  readable,
  rejected,
  restore,
  route,
} from './native.ts';
import { ancestors, registerHistory } from './history.ts';

type Checkpoint = NonNullable<ReturnType<typeof checkpoint>>;
type Replay = { leaf: string | null; saved: Checkpoint | null };
const handoffType = 'native-compaction:handoff';
const rejectedType = 'native-compaction:rejected';

// Walk back to the newest cut. Edits to the visible tail (including Pi hiding a
// failed attempt) are safe. An edit still unresolved at the boundary is not.
function lookup(path: Iterable<SessionEntry>, cache?: Replay) {
  const edited = new Set<string>();
  let cut: CompactionEntry | undefined;
  let cached: { id: string; summary: string } | undefined;
  let disabled: string | undefined;
  let editsAfterCache: Set<string> | undefined;
  for (const e of path) {
    if (!cut) {
      if (e.id === cache?.leaf && !cached && !disabled && !edited.size) return cache.saved;
      if (e.type === 'context_edit') edited.add(e.targetId);
      if (e.type === 'custom' && e.customType === rejectedType) disabled ??= (e.data as { id: string })?.id;
      if (!cached && e.type === 'custom' && e.customType === handoffType) {
        cached = e.data as typeof cached;
        if (edited.size) editsAfterCache = new Set(edited);
      }
      if (e.type === 'compaction') {
        if (!(e.details as { native?: string } | undefined)?.native) return null;
        cut = e;
      }
    }
    if (edited.size) edited.delete(e.id);
    editsAfterCache?.delete(e.id);
    // Once we enter the retained range, require its boundary to exist on this branch.
    if (cut && e.id === cut.firstKeptEntryId) {
      const saved = checkpoint(cut);
      if (!saved) return null;
      // An edit to the archived prefix invalidates derived text as well as native data.
      saved.disabled = !!edited.size || disabled === cut.id;
      if (edited.size) saved.summary = deferred;
      if (!editsAfterCache?.size && cached?.id === cut.id && readable(cached.summary)) saved.summary = cached.summary;
      return saved;
    }
  }
  // A dangling boundary cannot prove the summary still reflects the branch.
  const broken = cut && checkpoint(cut);
  return broken ? { ...broken, disabled: true, summary: deferred } : null;
}

// Only inspect new entries. Ordinary turns can follow the snapshot, but edits,
// another cut, system changes or leaving the branch invalidate its prefix.
function unchanged(sm: ExtensionContext['sessionManager'], anchor: string, allowSystem = false) {
  for (const e of ancestors(sm)) {
    if (e.id === anchor) return true;
    if (
      e.type === 'compaction' ||
      e.type === 'context_edit' ||
      (!allowSystem && e.type === 'message' && e.message.role === 'system')
    )
      return false;
  }
  return false;
}

// Pi's transcript may refer to extensions that disappeared or changed schema.
// Fold the same tool deltas for chat and compaction, even when the last change
// falls in the retained tail. Only declarations, never tail content, move up.
type Messages = ContextWithSystemEvent['messages'];
function projectTools(pi: ExtensionAPI, messages: Messages, all?: Messages, hidden?: string[]) {
  const systems = (all ?? messages).filter((m): m is SystemMessage => m.role === 'system');
  if (!systems.length || (!all && !systems.some((m, i) => m.toolsRemoved?.length || (i && m.toolsAdded?.length)))) return;
  const registered = new Map(pi.getAllTools().map((t) => [t.name, t]));
  const active = all ? new Set(pi.getActiveTools()) : undefined;
  const tools = getCurrentTools(systems).flatMap((t) => {
    if (active && (!active.has(t.name) || hidden?.includes(t.name))) return [];
    const live = registered.get(t.name);
    if (!live) return [];
    // Pi 1.10's registry omits constrainedSampling and loadout descriptions.
    // Rebuilding an unchanged declaration changes the provider's cache key.
    // Only refresh a stale schema (e.g. /compact before the first turn after reload).
    if (all && JSON.stringify(t.parameters) !== JSON.stringify(live.parameters)) return [toToolDeclaration(live)];
    return [t];
  });
  let head = true;
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m.role !== 'system') continue;
    const { toolsAdded, toolsRemoved, ...rest } = m;
    messages[i] = head && tools.length ? { ...rest, toolsAdded: tools } : rest;
    head = false;
  }
}

// Native Claude compaction bypasses context_with_system. Keep this note at
// the same position in both requests so the cached prefix survives later cuts.
function addHistoryNote(pi: ExtensionAPI, messages: ContextWithSystemEvent['messages']) {
  const cut = messages.findIndex((m) => m.role === 'compactionSummary');
  if (cut < 0 || !pi.getActiveTools().includes('history_file')) return;
  messages.splice(cut + 1, 0, {
    role: 'custom',
    customType: 'native-compaction:resume',
    display: false,
    timestamp: messages[cut].timestamp,
    content: 'history_file includes messages and tool results from before compaction.',
  });
}

function start(pi: ExtensionAPI, ctx: ExtensionContext, model: Model<Api>, keep: number, hidden?: string[]) {
  const sm = ctx.sessionManager;
  // Let Pi project edits and message types, but don't index months of archived entries.
  const path = [];
  let boundary: string | undefined;
  for (const e of ancestors(sm)) {
    path.push(e);
    if (e.type === 'compaction') boundary ??= e.firstKeptEntryId;
    if (e.id === boundary) break;
  }
  const previous = lookup(path);
  const { entries, messages: all } = buildSessionProjection(path.reverse());
  // Direct compaction requests bypass Pi's context hook. Never compact a placeholder.
  const summary = entries[0]?.messages.find((m) => m.role === 'compactionSummary');
  if (summary && (isDeferred(summary.summary) || previous?.disabled)) {
    if (!previous) return;
    if (previous.disabled || previous.native !== route(model)) {
      if (!readable(previous.summary)) return;
      summary.summary = previous.summary;
    }
  }
  // Retain a whole assistant reply with its reasoning and tool results. If a
  // large result crosses the budget, keep the reply *after* it.
  let remaining = keep,
    cut = -1;
  for (let i = entries.length - 1; i >= 0; i--) {
    const { messages } = entries[i];
    if (messages[0]?.role === 'assistant') cut = i;
    for (const m of messages) remaining -= estimateTokens(m);
    if (remaining <= 0 && cut >= 0) break;
  }
  if (remaining > 0 || cut <= 0) return;
  const prefix = entries.slice(0, cut).flatMap((e) => e.messages);
  if (!prefix.some((m) => m.role === 'user' || m.role === 'toolResult')) return;

  const anchor = path.at(-1)!.id;
  const sessionId = sm.getSessionId();
  const controller = new AbortController();
  const release = registerSessionResourceCleanup((id) => {
    if (!id || id === sessionId) controller.abort();
  });
  projectTools(pi, prefix, all, hidden);
  if (summary && (model.provider === 'anthropic' || model.provider === 'claude-code')) addHistoryNote(pi, prefix);
  const result = compact(pi, ctx, model, convertToLlm(prefix), previous, keep, controller.signal)
    .catch(() => undefined)
    .finally(release);
  return { controller, result, firstKeptEntryId: entries[cut].sourceEntry.id, route: route(model), anchor };
}

export default function nativeCompaction(pi: ExtensionAPI) {
  registerHistory(pi);
  // Pi applies loadout visibility (e.g. Code Mode only) after context hooks,
  // not in the stored transcript used by a direct compaction request.
  let hidden: string[] | undefined;
  pi.on('before_agent_start', ({ systemPromptOptions }) => {
    hidden = systemPromptOptions.hiddenTools;
  });
  let active: Replay | undefined;
  let job: ReturnType<typeof start>;
  let inserted: Checkpoint | undefined;
  let offRecovery: (() => void) | undefined;

  function cancel() {
    job?.controller.abort();
    job = undefined;
    inserted = undefined;
    offRecovery?.();
    offRecovery = undefined;
  }
  function reset() {
    cancel();
    active = undefined;
  }
  function resetBranch() {
    hidden = undefined;
    reset();
  }
  pi.on('session_start', resetBranch);
  pi.on('session_tree', resetBranch);
  pi.on('session_compact', reset);
  pi.on('session_shutdown', cancel);
  pi.on('model_select', cancel);

  function current(ctx: ExtensionContext) {
    const leaf = ctx.sessionManager.getLeafId();
    if (active?.leaf !== leaf) active = { leaf, saved: lookup(ancestors(ctx.sessionManager), active) };
    return active.saved;
  }

  // Share work only between readers of the same branch snapshot.
  const pending = new WeakMap<Checkpoint, { signal?: AbortSignal; task: Promise<string | undefined> }>();
  async function portable(ctx: ExtensionContext, saved: Checkpoint, signal?: AbortSignal) {
    if (signal?.aborted) return;
    if (readable(saved.summary)) return saved.summary;
    const existing = pending.get(saved);
    if (existing && !existing.signal?.aborted) return existing.task;
    // Escape can be followed by a resubmission before the cancelled transport settles.
    const { ui } = ctx;
    ui.setWorkingMessage('Summarizing native checkpoint…');
    const task = generate(ctx, saved, signal).finally(() => {
      if (pending.get(saved)?.task !== task) return;
      pending.delete(saved);
      ui.setWorkingMessage();
    });
    pending.set(saved, { signal, task });
    return task;
  }
  async function generate(ctx: ExtensionContext, saved: Checkpoint, signal?: AbortSignal) {
    try {
      const target = ctx.model && route(ctx.model);
      const valid = () => !signal?.aborted && ctx.model && route(ctx.model) === target && current(ctx) === saved;
      let summary = saved.disabled ? undefined : await handoff(pi, ctx, saved, signal);
      if (!valid()) return;
      if (summary === false) {
        pi.appendEntry(rejectedType, { id: saved.id });
        const updated = current(ctx);
        if (!updated?.disabled || updated.id !== saved.id) return;
        saved = updated;
      }
      if (!summary) {
        const { rebuild } = await import('./rebuild.ts');
        if (!valid()) return;
        ctx.ui.notify('Checkpoint unavailable. Summarizing earlier branch history with the selected model.', 'warning');
        summary = await rebuild(pi, ctx, saved.id, signal);
      }
      if (!valid() || !readable(summary)) return;
      pi.appendEntry(handoffType, { id: saved.id, summary });
      active = undefined;
      return summary;
    } catch {
      if (!signal?.aborted)
        ctx.ui.notify('Checkpoint recovery stopped. Check the original model or resume before this compaction.', 'error');
    }
  }

  let preparedLeaf: string | null = null;
  function branchChanged(ctx: ExtensionContext) {
    if (!preparedLeaf || unchanged(ctx.sessionManager, preparedLeaf, true)) return false;
    ctx.ui.notify('Branch changed during request preparation. Retry on the selected branch.', 'warning');
    ctx.abort();
    return true;
  }
  pi.on('context_with_system', async ({ messages }, ctx) => {
    if (branchChanged(ctx)) return;
    projectTools(pi, messages);
    const cut = messages.findIndex((m) => m.role === 'compactionSummary');
    const message = messages[cut];
    if (message?.role !== 'compactionSummary') return;
    const saved = current(ctx);
    if (isDeferred(message.summary) || saved?.disabled) {
      if (!saved) {
        ctx.ui.notify('Missing checkpoint boundary. Resume before this compaction.', 'error');
        return ctx.abort();
      }
      if (saved.disabled || (ctx.model && saved.native !== route(ctx.model))) {
        const summary = await portable(ctx, saved, ctx.signal);
        if (!summary) return ctx.abort();
        message.summary = summary;
      }
    }
    addHistoryNote(pi, messages);
  });
  // Pi 1.10 exposes the live selection, not the physical target, on ordinary requests.
  let turnRoute: string | undefined;
  pi.on('turn_start', (_, ctx) => {
    inserted = undefined;
    offRecovery?.();
    offRecovery = undefined;
    preparedLeaf = ctx.sessionManager.getLeafId();
    turnRoute = ctx.model && route(ctx.model);
  });
  pi.on('before_provider_request', ({ payload }, ctx) => {
    if (!ctx.model || ctx.signal?.aborted || branchChanged(ctx)) return;
    const saved = current(ctx);
    if (!saved) return;
    if (turnRoute !== route(ctx.model)) {
      ctx.ui.notify('Model changed during request preparation. Retry on the selected model.', 'warning');
      return ctx.abort();
    }
    const sent = restore(pi, payload, ctx.model, saved);
    if (sent === false) {
      ctx.ui.notify('Checkpoint position changed. Cannot send an incomplete request.', 'error');
      return ctx.abort();
    }
    inserted = sent;
  });

  // Prefetch one reserve ahead. Only Pi decides when to install the result.
  pi.on('message_end', ({ message }, ctx) => {
    if (message.role !== 'assistant') return;
    if (billingStop(message)) {
      cancel();
      return ctx.abort(); // Do not let Pi start a recovery summary after a billing error.
    }
    if (inserted && rejected(message, inserted) && ctx.model && route(ctx.model) === turnRoute) {
      const id = inserted.id;
      cancel();
      // A boundary preview is expensive. Subscribe only for this failed request.
      offRecovery = pi.on('agent_before_settle', (event, ctx) => {
        offRecovery?.();
        offRecovery = undefined;
        const last = event.context.contextEntries.findLast((e) => e.messages.length)?.sourceEntry;
        if (event.outcome !== 'error' || last?.type !== 'message' || last.message !== message ||
            !ctx.model || route(ctx.model) !== turnRoute || current(ctx)?.id !== id) return;
        ctx.ui.notify('Provider rejected the checkpoint. Retrying once with text.', 'warning');
        return {
          entries: [...event.entries,
            { type: 'custom', customType: rejectedType, data: { id } },
            { type: 'context_edit', targetId: last.id, replacement: null },
          ],
          continue: true,
        };
      });
      return;
    }
    if (job || !['stop', 'toolUse'].includes(message.stopReason)) return;
    const model = nativeModel(ctx);
    if (!model) return;
    const { compaction } = pi.getSettings();
    const settings = SettingsManager.inMemory({ compaction }).getCompactionSettings(model);
    const threshold = model.contextWindow - 2 * settings.reserveTokens;
    if (settings.enabled && calculateContextTokens(message.usage) >= threshold)
      job = start(pi, ctx, model, settings.keepRecentTokens, hidden);
  });

  pi.on('session_before_compact', async (event, ctx) => {
    const { preparation, signal, customInstructions, willRetry, reason } = event;
    // Pi checks the threshold before it allows the failed turn to settle.
    if (offRecovery && reason === 'threshold') return { cancel: true };
    if (signal.aborted) {
      cancel();
      return { cancel: true };
    }
    const model = nativeModel(ctx);
    let saved = current(ctx);
    if (isDeferred(preparation.previousSummary) && !saved) {
      cancel();
      ctx.ui.notify('Missing checkpoint boundary. Resume before this compaction.', 'error');
      return { cancel: true };
    }
    if (saved?.disabled) preparation.previousSummary = saved.summary;
    async function prepareText() {
      if (!saved || !isDeferred(preparation.previousSummary)) return;
      const summary = await portable(ctx, saved, signal);
      if (!summary) {
        // Cancelling just pre-prompt compaction lets the same prompt request a second handoff.
        if (reason !== 'manual') ctx.abort();
        return { cancel: true };
      }
      preparation.previousSummary = summary;
    }
    // Pi's text summarizer reads preparation directly, not the context hook.
    if (willRetry || customInstructions || !model) {
      cancel();
      return prepareText();
    }
    if (job && (job.route !== route(model) || !unchanged(ctx.sessionManager, job.anchor))) cancel();
    if (saved && (saved.disabled || saved.native !== route(model))) {
      const failure = await prepareText();
      if (failure) return failure;
      if (!ctx.model || route(ctx.model) !== route(model)) return { cancel: true };
    }
    job ??= start(pi, ctx, model, preparation.settings.keepRecentTokens, hidden);
    if (!job) return prepareText();
    const running = job;
    const abort = () => running.controller.abort();
    signal.addEventListener('abort', abort, { once: true });
    try {
      const value = await running.result;
      if (
        running !== job ||
        signal.aborted ||
        value?.cancel ||
        !unchanged(ctx.sessionManager, running.anchor)
      )
        return { cancel: true };
      if (!value || 'rejected' in value) {
        if (value?.rejected && saved) {
          pi.appendEntry(rejectedType, { id: saved.id });
          saved = current(ctx);
        }
        ctx.ui.notify('Native compaction unavailable; using Pi summary.', 'warning');
        return prepareText();
      }
      const { firstKeptEntryId } = running;
      return { compaction: { ...value, firstKeptEntryId, tokensBefore: preparation.tokensBefore } };
    } finally {
      signal.removeEventListener('abort', abort);
      if (running === job) job = undefined;
    }
  });
}
