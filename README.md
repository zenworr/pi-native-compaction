# pi-native-compaction

> [!NOTE]
> **Archived.** [Bitter Pi](https://github.com/zenworr/bitter-pi) now provides [Checkpoints](https://github.com/zenworr/bitter-pi/blob/main/docs/context.md#checkpoints) for provider-native compaction and [History](https://github.com/zenworr/bitter-pi/blob/main/docs/context.md#history) for reading earlier messages and tool results.

Native checkpoints for [Pi](https://pi.dev). Switch models without starting over. Text handoffs are generated on demand.

## Install

Pi 1.10+. Remove other compaction extensions first.

```sh
pi install git:github.com/zenworr/pi-native-compaction@main
```

Restart Pi and resume your session. No conversion needed.

## Use

Compaction is automatic. `/compact` runs it now. `/compact <instructions>` requests a text summary.

`history_file` returns the current branch as temporary, read-only JSONL, oldest first. It works directly and in Code Mode. Saved messages, tool arguments and results can contain sensitive data.

Codex, OpenAI Responses and Anthropic support native checkpoints. Claude Code requires [this provider fork](https://github.com/zenworr/pi-claude-code). Other providers use Pi’s summaries. Background requests consume quota.

**Checkpoint recovery.** An incompatible signed Claude checkpoint uses its existing text. If a provider rejects a restored checkpoint, Pi can retry that turn once with text. It reuses a saved handoff first. If an encrypted checkpoint is rejected or its source model is no longer configured, the **selected model** may receive earlier messages, tool arguments and tool results from this branch to reconstruct the missing summary. This can spend quota on up to four additional summary calls. No other branches or projects are read. Incomplete, oversized or unsupported input stops recovery rather than silently dropping the missing context. Ordinary authentication, billing and transient errors do not invalidate checkpoints.

**Upgrading from 0.2?** Replace `recall` with `history_file` in any tool lists or exclusions. If Claude rejects an old session with `tool_reference_unresolved` for `recall`, update to 0.3.5 or newer, run `/reload` and retry. If the signed checkpoint itself references the retired tool, Pi uses its saved text summary instead. No session edits or new compaction needed.
