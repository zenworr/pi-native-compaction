import {
  calculateCost,
  contentText,
  type Api,
  type AssistantMessage,
  type Message,
  type Model,
  type SimpleStreamOptions,
} from '@earendil-works/pi-ai';
import {
  convertToLlm,
  DEFAULT_COMPACTION_SETTINGS,
  sessionEntryToContextMessages,
  type CompactionEntry,
  type ExtensionAPI,
  type ExtensionContext,
} from '@earendil-works/pi-coding-agent';

type Block = {
  type: 'compaction';
  content: string;
  signature: string;
  tool_changes?: { type: string; tool?: { name?: string; server_name?: string } }[] | null;
};
type Item = { type: 'compaction'; encrypted_content: string };
type User = { role: 'user'; content: { type: string; text?: string }[] };
type Input = (User | Item | { role?: string; type?: string })[];
type Details = { native: string; window: { block: Block } | { item: Item; users: User[] } };
type Turn = { content: { type: string; text?: string }[] };
type Request = {
  model?: string;
  api?: string;
  frames?: { message: Turn }[];
  messages?: Turn[];
  betas?: string[];
  input?: Input;
};
type Iteration = {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens?: number;
  cache_creation_input_tokens?: number;
  cache_creation?: { ephemeral_1h_input_tokens?: number };
};

export function route({ provider, api, baseUrl, id }: Model<Api>) {
  return JSON.stringify([provider, api, baseUrl, id]);
}

export function billingStop(message: AssistantMessage) {
  return message.provider === 'claude-code' && message.errorMessage?.includes('Claude Code billing:');
}

export function nativeModel({ model, modelRegistry }: ExtensionContext) {
  if (!model) return;
  if (model.provider === 'claude-code' && model.api === 'claude-code-stream-json') {
    const provider = modelRegistry.getRegisteredNativeProvider(model.provider);
    if (provider && 'supportsSignedCompaction' in provider && provider.supportsSignedCompaction === true)
      return model;
  }
  if (model.provider === 'openai-codex' && model.api === 'openai-codex-responses') return model;
  if (model.provider === 'openai' && model.api === 'openai-responses') return model;
  if (model.provider === 'anthropic' && model.api === 'anthropic-messages') return model;
}

// Raw transcript readers need an honest fallback until a model needs the handoff.
export const deferred = 'Earlier history is in a native checkpoint.';

// The original marker is part of saved checkpoints. Never rewrite its wire text.
export function isDeferred(summary: string | undefined) {
  return (
    summary === deferred ||
    summary === 'Earlier history is in a native checkpoint. Use recall to recover specific messages.'
  );
}

// Derive Pi's exact wire text once per checkpoint, not once per request.
export function checkpoint(entry: CompactionEntry) {
  const saved = entry.details as Details | undefined;
  if (!saved?.native) return null;
  const summary = convertToLlm(sessionEntryToContextMessages(entry)).at(-1);
  if (summary?.role !== 'user') return null;
  if ('block' in saved.window && saved.window.block.content !== entry.summary) return null;
  return { ...saved, id: entry.id, text: contentText(summary.content), summary: entry.summary, disabled: false };
}

function addCompactionBeta(body: Request) {
  body.betas = [...new Set(body.betas).add('compact-2026-09-04')];
}

function isUser(item: object): item is User {
  return 'role' in item && item.role === 'user';
}

// Signed changes must be replayed verbatim. Keep Pi's text if the current
// loadout cannot substantiate the references, removals or inline definitions.
function compatible(pi: ExtensionAPI, block: Block) {
  if (!block.tool_changes?.length) return true;
  const active = new Set(pi.getActiveTools());
  return block.tool_changes.every(({ type, tool }) =>
    type === 'tool_addition' && tool?.name && (!tool.server_name || tool.server_name === 'pi') &&
    active.has(tool.name.replace(/^mcp__pi__/, '')));
}

export function readable(text: unknown): text is string {
  return typeof text === 'string' && !!text.trim() && !isDeferred(text.trim());
}

// Only attribute a provider validation error to a checkpoint actually sent.
export function rejected(message: AssistantMessage, saved: Details) {
  if (message.stopReason !== 'error' || message.content.length) return false;
  const [provider, api, , model] = JSON.parse(saved.native);
  if (message.provider !== provider || message.api !== api || message.model !== model) return false;
  const error = message.errorMessage ?? '';
  if ('item' in saved.window) return /\binvalid_encrypted_content\b|encrypted content.{0,80}could not be verified/i.test(error);
  return /tool_changes\b.*tool_reference_unresolved|\b(?:invalid|expired) compaction (?:block|signature)\b|compaction.{0,40}invalid signature/i.test(error);
}

// Match Pi's summary, not a user message another extension may have prepended.
export function restore(pi: ExtensionAPI, payload: unknown, model: Model<Api>, saved: ReturnType<typeof checkpoint>) {
  if (!saved || saved.disabled || saved.native !== route(model)) return;
  const body = payload as Request;
  const { frames, messages, api, input, model: target } = body;
  if (target !== undefined && target !== model.id) return 'item' in saved.window ? false : undefined;
  const { window, text } = saved;
  if ('block' in window) {
    const content = (api === model.api ? frames?.[0]?.message : messages?.[0])?.content;
    if (content?.[0]?.text !== text || !compatible(pi, window.block)) return;
    content[0] = window.block;
    if (messages) addCompactionBeta(body);
    return saved;
  }
  if (input) {
    const i = input.findIndex((u) => isUser(u) && u.content.length === 1 && u.content[0].text === text);
    if (i < 0) return false;
    // A verification failure could instead refer to retained encrypted reasoning.
    const ambiguous = input.some((item) => 'encrypted_content' in item && item.encrypted_content);
    input.splice(i, 1, ...window.users, window.item);
    return ambiguous ? undefined : saved;
  }
  return false;
}

// Direct registry requests bypass Pi's image filter.
function withoutImages(message: Message): Message {
  if ((message.role !== 'user' && message.role !== 'toolResult') || typeof message.content === 'string')
    return message;
  if (!message.content.some((c) => c.type === 'image')) return message;
  const content = message.content.map((c) =>
    c.type === 'image' ? { type: 'text' as const, text: 'Image reading is disabled.' } : c,
  );
  return { ...message, content };
}

// Walk only as far as the retention budget allows, including on repeated cuts.
function recentUsers(input: Input, budget: number) {
  const users: User[] = [];
  for (let i = input.length - 1; i >= 0; i--) {
    const user = input[i];
    if (!isUser(user)) continue;
    if (user.content.some((p) => p.type !== 'input_text')) break;
    budget -= Math.ceil(user.content.reduce((n, p) => n + (p.text?.length ?? 0), 0) / 4);
    if (budget < 0) break;
    users.push(user);
  }
  return users.reverse();
}

const handoffPrompt =
  'Write a concise handoff so another agent can continue without the original conversation. Preserve exact details, what is uncertain, and what the user still expects. Do not execute tasks.';

async function request(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  messages: Message[],
  options: SimpleStreamOptions,
) {
  options.signal?.throwIfAborted();
  let iterations: Iteration[] | undefined;
  const stream = ctx.modelRegistry.streamSimple(
    model,
    { messages },
    {
      transport: 'sse',
      maxRetries: 0,
      disableContinuation: true,
      ...options,
      onPayload(payload, target) {
        const wireModel = (payload as Request).model;
        if (route(target) !== route(model) || (wireModel !== undefined && wireModel !== model.id))
          throw new Error('Checkpoint route changed');
        return options.onPayload?.(payload, target);
      },
      onProviderStreamEvent(data, target) {
        const { type, usage } = data as { type: string; usage?: { iterations?: Iteration[] } };
        if (type === 'message_delta') iterations = usage?.iterations;
        return options.onProviderStreamEvent?.(data, target);
      },
    },
  );
  const result = await stream.result();
  options.signal?.throwIfAborted();
  const { usage, provider, model: id } = result;
  if (!usage.totalTokens && iterations) {
    for (const step of iterations) {
      usage.input += step.input_tokens;
      usage.output += step.output_tokens;
      usage.cacheRead += step.cache_read_input_tokens ?? 0;
      usage.cacheWrite += step.cache_creation_input_tokens ?? 0;
      usage.cacheWrite1h = (usage.cacheWrite1h ?? 0) + (step.cache_creation?.ephemeral_1h_input_tokens ?? 0);
    }
    usage.totalTokens = usage.input + usage.output + usage.cacheRead + usage.cacheWrite;
    calculateCost(model, usage);
  }
  if (usage.totalTokens) pi.appendUsage({ kind: 'native-compaction', provider, model: id, usage });
  return result;
}

// Only the original route receives the checkpoint, never the new turn or the retained tail.
export async function handoff(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  { native, window }: NonNullable<ReturnType<typeof checkpoint>>,
  signal?: AbortSignal,
) {
  const [provider, , , id] = JSON.parse(native);
  if (provider !== 'openai-codex' && provider !== 'openai') throw new Error('Unknown checkpoint provider');
  const model = ctx.modelRegistry.find(provider, id);
  if (!model) return;
  if (route(model) !== native || !('item' in window)) throw new Error('Original route changed');
  if (!ctx.modelRegistry.hasConfiguredAuth(model)) return;
  const result = await request(
    pi,
    ctx,
    model,
    [{ role: 'user', timestamp: Date.now(), content: handoffPrompt }],
    {
      signal,
      reasoning: 'low',
      onPayload(payload) {
        const body = payload as Request;
        if (!body.input) throw new Error('Missing Responses input');
        return { ...body, input: [...window.users, window.item, ...body.input] };
      },
    },
  );
  if (rejected(result, { native, window })) return false;
  const summary = contentText(result.content, '').trim();
  if (result.stopReason !== 'stop' || !readable(summary) || result.content.some((c) => c.type === 'toolCall'))
    throw new Error('Incomplete handoff');
  return summary;
}

export async function compact(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  messages: Message[],
  previous: ReturnType<typeof checkpoint>,
  keep: number,
  signal: AbortSignal,
) {
  let item: Item | undefined;
  let block: Block | undefined;
  let users: User[] = [];
  let inserted: ReturnType<typeof restore> = undefined;
  const prefix = pi.getSettings().images?.blockImages ? messages.map(withoutImages) : messages;
  const result = await request(pi, ctx, model, prefix, {
    signal,
    reasoning: ctx.thinkingLevel === 'off' ? undefined : ctx.thinkingLevel,
    sessionId: ctx.sessionManager.getSessionId(),
    onPayload(payload) {
      inserted = restore(pi, payload, model, previous);
      if (inserted === false) throw new Error('Missing checkpoint position');
      const body = payload as Request;
      if (body.messages) addCompactionBeta(body);
      if (body.frames || body.messages) return { ...body, compaction: { type: 'summarize' } };
      if (!body.input) throw new Error('Missing Responses input');
      // Allow one extra tail of prompts across cuts without inflating the default replay budget.
      if (keep > 0) {
        const allowance = Math.min(
          2 * keep,
          DEFAULT_COMPACTION_SETTINGS.keepRecentTokens,
          Math.floor(model.contextWindow / 10),
        );
        users = recentUsers(body.input, Math.max(keep, allowance));
      }
      return { ...body, input: [...body.input, { type: 'compaction_trigger' }] };
    },
    onProviderStreamEvent(data) {
      const { type, response, content_block } = data as {
        type: string;
        response?: { status: string; output?: Item[] };
        content_block?: Block;
      };
      if (type === 'content_block_start' && content_block?.type === 'compaction') block = content_block;
      if (type !== 'response.completed' && type !== 'response.done') return;
      if (response?.status === 'completed' && response.output?.length === 1) item = response.output[0];
    },
  });
  if (billingStop(result)) {
    ctx.abort(); // Cancelling only the compaction still allows the active tool loop to continue.
    ctx.ui.notify(result.errorMessage!, 'error');
    return { cancel: true as const };
  }
  if (inserted && rejected(result, inserted)) return { rejected: true as const };
  const native = route(model);
  // Pi 1.10 reports Anthropic's compaction stop reason as an error.
  if (result.rawStopReason === 'compaction') {
    const diagnostic = result.diagnostics?.find((d) => d.type === 'claude-code.compaction');
    block ??= diagnostic?.details?.block as Block | undefined;
    if (block?.type !== 'compaction' || !block.signature || !block.content.trim()) return;
    return { summary: block.content, details: { native, window: { block } } };
  }
  if (result.stopReason !== 'stop' || item?.type !== 'compaction' || !item.encrypted_content) return;

  return { summary: deferred, details: { native, window: { users, item } } };
}
