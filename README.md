<div align="center">
  <h1>🗣️ orca-talkback</h1>
  <p><strong>Hear your Orca coding agents talk back.</strong><br>
  A one-to-three sentence spoken summary of every finished reply, voiced locally on your Mac.<br>
  Talk over it to stop it.</p>
</div>

<p align="center">
  <a href="https://github.com/CallumJMac/orca-talkback/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CallumJMac/orca-talkback/ci.yml?branch=main&style=for-the-badge&label=tests" alt="Tests"></a>
  <img src="https://img.shields.io/badge/macOS-Apple_Silicon-black?style=for-the-badge&logo=apple&logoColor=white" alt="macOS on Apple Silicon">
  <img src="https://img.shields.io/badge/python-3.11--3.14-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11 to 3.14">
  <a href="https://github.com/stablyai/orca"><img src="https://img.shields.io/badge/Orca-plugin-orange?style=for-the-badge" alt="Orca plugin"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-green?style=for-the-badge" alt="Apache 2.0"></a>
</p>

<p align="center">
  <sub><strong>Status:</strong> 0.1, early. Tested on macOS (Apple Silicon) with Orca 1.4.265 and Claude Code agents. 113 daemon tests and 14 plugin tests.</sub>
</p>

---

[Orca](https://github.com/stablyai/orca) is a desktop app that runs coding agents such as Claude Code side by side. You can already talk *to* them with any dictation tool (Wispr Flow, macOS Dictation, ...). `orca-talkback` makes them talk *back*, like voice mode in the Claude apps: when an agent in the workspace you are looking at finishes, you hear what it did and what it is asking you, in plain speech, with no code or file paths read aloud.

### What you hear after a real turn

From the daemon's log after an actual Claude Code turn (lines trimmed):

```text
[status] structured-agent-session-...:cd834849 done -> speak
[say] I fixed the cutoff issue where replies were getting chopped at 200 characters.
[say] The daemon now pulls the full text from orca agent read instead, and all 73 tests are passing.
[say] When you get a chance, try talking over a long reply to check barge-in works.
[status] structured-agent-session-...:cd834849 working -> stop (agent started working)
```

The last line is the next prompt being sent: playback stops the moment the agent starts working again.

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Turning it on and off](#turning-it-on-and-off)
- [Speaking or reading](#speaking-or-reading)
- [Configuration](#configuration)
- [Summaries on demand](#summaries-on-demand)
- [Questions by voice](#questions-by-voice)
- [Privacy](#privacy)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Why Kokoro?](#why-kokoro)
- [Development](#development)

---

## Quick start

**You need:** macOS on Apple Silicon, [uv](https://docs.astral.sh/uv/) and [Orca](https://github.com/stablyai/orca) 1.4.248 or newer. No API keys and no Homebrew: everything runs on your Mac.

### 1. Install and set up

```bash
uv tool install --python 3.14 orca-talkback
orca-talkback setup
```

`setup` installs the Claude Code voice-mode hook (see [Speaking or reading](#speaking-or-reading)), downloads the Kokoro voice (about 340 MB), checks your microphone and checks the Orca plugin. The first install also downloads PyTorch for voice detection, so it takes a few minutes.

To upgrade later, run `uv tool upgrade orca-talkback`, then `orca-talkback setup` again so the Claude Code hook matches the new version.

### 2. Add the Talkback plugin to Orca

In Orca, open **Settings, Plugins**, add the community marketplace (`https://github.com/stablyai/orca-community-plugins.git`, ref `main`) and install **Talkback**. Or from a terminal (the `orca` CLI ships inside the app; if it is not on your PATH, use `/Applications/Orca.app/Contents/Resources/bin/orca`):

```bash
orca plugin install CallumJMac/orca-talkback-plugin
```

Orca lists the access the plugin asks for (read workspace focus and agent status) and prints a `Fingerprint: ap1-...` line; re-run the command with `--approve` and that fingerprint.

### 3. Run it

```bash
orca-talkback
```

When it is ready you will see `orca-talkback listening on http://127.0.0.1:47823`. Ask a Claude Code agent something in an Orca chat and listen.

> [!NOTE]
> The first time it opens the microphone, macOS asks for permission for your terminal app. Barge-in needs it; playback works without it. If your default input is a virtual device (Zoom, Teams, BlackHole), orca-talkback picks your real microphone instead.

---

## How it works

```mermaid
sequenceDiagram
    autonumber
    participant You
    participant Orca as Orca agent pane
    participant Plugin as Talkback plugin
    participant Daemon as orca-talkback
    participant Speakers

    You->>Orca: dictate a prompt
    Orca-->>Plugin: agent working
    Plugin->>Daemon: focus, then status
    Daemon->>Speakers: stop anything still playing
    Orca-->>Plugin: agent done
    Plugin->>Daemon: focus, then status
    Daemon->>Orca: read the full reply
    Daemon->>Daemon: take its hidden spoken line
    Daemon->>Speakers: Kokoro speaks it, first sentence first
    You->>Daemon: start talking (echo-cancelled mic)
    Daemon->>Speakers: fade out
```

1. The **Talkback plugin** is a tiny Orca worker. It forwards workspace focus and agent status to the daemon on `127.0.0.1:47823`, in order, and re-sends focus before every status so a restarted daemon catches up.
2. The **daemon** decides what to do with each event (table below). When a reply should be spoken, it reads the agent's full message through the Orca CLI and takes the agent's own hidden spoken line (see [Speaking or reading](#speaking-or-reading)), or, if there is none, a cleaned-up version of the reply with code, tables and links removed.
3. **Kokoro** synthesises the first sentence on its own, so you hear it while the rest is still being synthesised. A newer reply replaces the current one; replies never queue up.
4. While it speaks, **barge-in** listens: every sample it plays is fed to WebRTC AEC3 as the echo reference, so only *your* voice gets through to Silero VAD. It needs about 160 ms of your voice to trigger, then fades out over 30 ms.

If the daemon is not running, Orca behaves exactly as before.

### When it speaks

It only speaks while you are looking at the agent: **an Orca window must be visible** (on any screen, and not hidden behind other windows, so a second monitor counts while you type in another app), and the agent must be **in the workspace on screen, or the chat you just sent a prompt to**. The second case exists because Orca's focus signal follows the sidebar, not chats, so sending a chat a prompt is the reliable sign you are viewing it. Only your own prompts count: the hook tells the daemon when a prompt is really a message from another agent (an Orca worker reporting back, or a background task finishing), so an agent waking itself in another workspace stays quiet. Orca repeats `working` events throughout a turn, so only a change of state counts.

| Event | Action |
|---|---|
| An agent you are viewing finishes, with an Orca window visible | Speak its reply |
| An agent you are viewing finishes while Orca is covered, minimised or hidden | Hold it, and speak it when Orca is visible again (unless you moved on, or after 10 minutes) |
| An agent finishes in another workspace | Nothing yet: it plays once when you go to that workspace (within 10 minutes, unless the agent started working again) |
| You send a prompt, or the agent on screen starts working again | Stop |
| You pick another workspace, or switch away from Orca | Stop (and the chat you prompted no longer counts as on screen) |
| You start talking | Stop |

The design document, with the full rules and trade-offs, is in [`docs/design.md`](docs/design.md).

---

## Turning it on and off

| To | Do |
|---|---|
| Mute or unmute the workspace or chat on screen | Click **🔊 Talkback** in Orca's status bar, or run **Talkback: Toggle for this workspace** from the command palette |
| Mute everything | Run **Talkback: Toggle everywhere** (the status bar reads **🔇 Talkback off**) |
| Stop the current reply | Talk over it |

Muting something that is speaking stops it at once, and your choices are remembered across restarts. Both commands can be bound to a shortcut in Orca's keyboard settings.

---

## Speaking or reading

The Talkback switch can also change how Claude Code *writes* in Orca chats. With the voice-mode hook installed:

| Talkback for the session | Claude Code writes | You hear | Time to first word |
|---|---|---|---|
| 🔊 On | Its normal reply, plus a hidden `[//]: # (spoken: ...)` line at the end | That line, as the agent wrote it | under a second |
| 🔇 Muted | Its normal reply, for reading | Nothing | |

The spoken line is a markdown comment (a link reference definition), which Orca's chat view hides. Claude Code's terminal would print it, so the hook only asks for it in Orca chats; agents running in a terminal are spoken as cleaned-up text instead. The agent that did the work says what it means, and nothing else sits between the reply and the voice. Without the hook, or when an agent forgets the line, a cleaned-up version of the reply is spoken instead: code, tables and links are dropped and long replies are cut at a sentence boundary.

`orca-talkback setup` installs the hook for you. To do it by hand instead, copy `src/orca_talkback/hooks/talkback-voice-mode.sh` somewhere stable and add it to `~/.claude/settings.json` (it needs `jq` and `curl`, both built into recent macOS):

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [{ "type": "command", "command": "/path/to/talkback-voice-mode.sh", "timeout": 2 }] }
    ]
  }
}
```

On each prompt it asks the daemon whether Talkback is on for that session, and if so adds the spoken-line instruction as hidden context. If the daemon is not running, it adds nothing.

---

## Configuration

```bash
uv run orca-talkback --help
```

| Flag | Default | What it does |
|---|---|---|
| `--voice` | `bf_emma` | Kokoro voice. Try `af_heart`, `af_bella` or `bm_george` |
| `--speed` | `1.1` | Speaking rate |
| `--no-barge-in` | barge-in on | Turn off talking over it |
| `--barge-in-ms` | `160` | Continuous speech needed to interrupt. Raise it if it stops too easily |
| `--vad-threshold` | `0.8` | Speech probability threshold. Lower it if it never stops |
| `--input-device` | your real microphone | Microphone for barge-in, matched by name, for example `"MacBook Pro Microphone"`. By default it uses the system input, skipping virtual devices |
| `--speak-when-hidden` | off | Also speak while no Orca window is visible (the workspace rule still applies) |
| `--verbose` | off | Log every event the plugin forwards, with the focused workspace, for troubleshooting |
| `--port` | `47823` | Leave as is: the plugin hard-codes this port (`DAEMON_URL` in the plugin's [`src/worker.ts`](https://github.com/CallumJMac/orca-talkback-plugin/blob/main/src/worker.ts)) |

Set `ORCA_CLI_COMMAND` if your `orca` binary lives somewhere unusual.

---

## Summaries on demand

Off by default. When an agent wrote no spoken line, the daemon reads a cleaned-up copy of the whole reply. To hear a short version instead, point the daemon at any OpenAI-compatible chat endpoint (a local model server, or a gateway in front of one) and send `POST /summarize` (for example from an Orca command bound to a shortcut):

```bash
orca-talkback --summary-url http://127.0.0.1:8000/v1 --summary-model your-model
curl -s -X POST -H 'content-type: application/json' -d '{}' 127.0.0.1:47823/summarize
```

`POST /read-whole` works with or without summaries: it reads the whole last reply, cleaned up like the normal reading but not cut short, and never replaced by a spoken line.

The daemon stops what it is saying, takes the reply it last spoke (or is holding until Orca is visible), and speaks a two-to-four sentence summary as it streams in. A reply that already has a spoken line is summarised by that line, with no model call. If the endpoint fails before the first sentence, you hear "No summary right now."

| Flag | Default | What it does |
|---|---|---|
| `--summary-url` | off | OpenAI-compatible base URL (`http` or `https`) |
| `--summary-model` | off | Model name the endpoint expects |
| `--summary-key-command` | none | Command that prints the API key, run without a shell, so the key stays out of flags and logs |
| `--summary-extra-body` | none | JSON merged into the request, for endpoint-specific options such as turning a model's thinking off |
| `--summary-timeout` | `20` | Seconds to wait for the endpoint |
| `--summary-by-default` | off | Speak every finished reply as its summary (the normal reading if the summary fails); `POST /read-whole` then reads the whole last reply |

---

## Questions by voice

Off by default. Ask a follow-up question about the reply Talkback last read ("why did it fail?") and hear an answer. A streaming voice gateway does the listening and answering: it detects when you stop speaking, transcribes you, asks a model and speaks the answer over one WebSocket (`config` message first, then 16 kHz mono 16-bit PCM in; transcripts, `audio.start`, PCM and `turn_complete` out). Send `POST /ask` (for example from an Orca command bound to a shortcut), then speak.

The answer comes from a read-only voice agent: its system prompt carries the agent's recent conversation (`orca agent read`) and the last reply, marked as a record rather than instructions; it never prompts the coding agent. The gateway session keeps your questions, so follow-ups work until you move on (another workspace, a new prompt, a new reply). The answer plays through the same speaker as replies, so talking over it stops it.

| Flag | Default | What it does |
|---|---|---|
| `--voice-gateway-url` | off | The gateway's WebSocket address |
| `--voice-gateway-model` | off | Model the gateway answers with |
| `--voice-gateway-fallback-model` | none | Model the gateway switches to when the first gives no answer in time |
| `--voice-gateway-llm-options` | none | JSON the gateway adds to its model request, for example to turn a model's thinking off |
| `--voice-gateway-first-token-timeout` | `8` | Seconds before the fallback model takes over |
| `--voice-gateway-language` | `en` | Language of questions and answers |

---

## Privacy

| Data | Where it goes |
|---|---|
| Microphone audio | Stays on your Mac. Opened only while it is speaking, used only for barge-in, never recorded. |
| Speech | Synthesised on your Mac. |
| The agent's reply text | Read from Orca on your Mac and never sent anywhere. orca-talkback makes no network calls, unless you turn on [summaries](#summaries-on-demand): then a cleaned-up reply you ask to summarise goes to the endpoint you configured. With [questions by voice](#questions-by-voice), your spoken question, the agent's recent conversation and the reply go to the voice gateway. |
| The daemon | Listens on `127.0.0.1` only and rejects non-JSON requests, which blocks simple cross-site requests from web pages. |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Nothing is ever spoken | Daemon not running, or plugin not installed | `curl -s 127.0.0.1:47823/health`; `orca plugin list` should show `talkback` running |
| One agent never speaks | Its workspace was not on screen when it finished, or you moved on before returning to Orca | By design. Run with `--verbose` to see every event and which workspace Orca reports as focused |
| It stops when another window covers Orca | Replies only play while an Orca window is visible | By design; pass `--speak-when-hidden` to keep listening anyway |
| It reads the reply word for word | The agent did not write a spoken line | Check the voice-mode hook is installed (see [Speaking or reading](#speaking-or-reading)) and that Talkback is on for the session |
| Talking over it never stops it | The system input is a virtual device (Zoom, BlackHole), permission was denied, or the threshold is too strict | Check the `[audio] barge-in microphone:` line at startup and pass `--input-device "MacBook Pro Microphone"`; allow your terminal under System Settings, Privacy & Security, Microphone; try `--vad-threshold 0.6` |
| It stops on its own | Speaker echo is getting through | Lower the volume or use headphones; try `--barge-in-ms 250` |
| `orca plugin logs` says `daemon unreachable` | Orca sent an event while the daemon was down | Start the daemon. The plugin re-sends focus with the next event, so nothing needs restarting |

---

## Limitations

- **macOS only.** Tested on Apple Silicon. Linux may work but is untested.
- **Claude Code is the tested agent.** Other Orca agents report the same events and should work, but have not been tried.
- **Orca does not report which chat or tab is on screen.** orca-talkback infers it from the sidebar focus and from the chat you last prompted. If you prompt one chat and then just look at another without prompting it, the first one's reply still plays. In a worktree running several agents, any of them can speak; the newer reply wins.
- **Dictation overlap.** Your dictation tool records from its own microphone, without echo cancellation. If you start dictating at the exact moment you barge in, it may catch the last fraction of a second of speech.

---

## Why Kokoro?

I compared open text-to-speech models on public leaderboards (November 2026) before picking the default:

| Model | Naturalness (UTMOS) | Word error rate | Size | License |
|---|---|---|---|---|
| **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** (default) | **4.50** | 0.76% | 82M | Apache-2.0 |
| [Inflect-Mini-v3](https://huggingface.co/owensong/Inflect-Mini-v3) | 4.48 | 0.76% | 34M | Apache-2.0 |
| [Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS) | 4.45 | **0.65%** | 297M | CC-BY-NC-4.0 |
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox) | 4.40 | 1.00% | 800M | MIT |
| [pocket-tts](https://huggingface.co/kyutai/pocket-tts) | 4.33 | 0.85% | 100M | CC-BY-4.0 |

Kokoro scored the highest naturalness of the 56 models on Hugging Face's [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) (English, Seed-TTS), with an error rate within 0.11 points of the best, and it is small and Apache-2.0. It also had the lowest error rate of 33 models on [VoiceHub's Seed-TTS-Eval](https://huggingface.co/datasets/kadirnar/voicehub-arena-seed-tts-eval), and it is the top open model with a meaningful vote count on the human-voted [TTS Arena V2](https://huggingface.co/spaces/TTS-AGI/TTS-Arena-V2).

---

## Development

```bash
git clone https://github.com/CallumJMac/orca-talkback.git && cd orca-talkback
uv sync
uv run pytest -q          # daemon tests, no audio hardware needed
uv run orca-talkback      # run from the checkout
```

The plugin's code and tests are in [orca-talkback-plugin](https://github.com/CallumJMac/orca-talkback-plugin).

Issues and pull requests are welcome. On the roadmap:

- **More speech engines.** Synthesis is one `synthesize(text)` function; [pocket-tts](https://huggingface.co/kyutai/pocket-tts) (about 125 ms to first audio on CPU) is the first candidate.
- **Launch at login** with a launchd agent.

---

## Credits

- [Trelis Research voice-loop](https://github.com/TrelisResearch/voice-loop): the echo cancellation and barge-in approach this project ports (Apache-2.0, see [`NOTICE`](NOTICE)).
- [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) and [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx): speech synthesis.
- [Silero VAD](https://github.com/snakers4/silero-vad): voice activity detection.
- [LiveKit Python SDK](https://github.com/livekit/python-sdks): WebRTC AEC3 bindings.
- [Orca](https://github.com/stablyai/orca): the agent workspace this plugs into.

Licensed under the [Apache License 2.0](LICENSE). Not affiliated with Anthropic or Stably.
