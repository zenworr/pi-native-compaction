# pi-native-compaction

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

**Upgrading from 0.2?** Replace `recall` with `history_file` in any tool lists or exclusions. If Claude rejects an old session with `tool_reference_unresolved` for `recall`, update to 0.3.5 or newer, run `/reload` and retry. If the signed checkpoint itself references the retired tool, Pi uses its saved text summary instead. No session edits or new compaction needed.
