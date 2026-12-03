<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Running XeStrata Behind llama-swap

English | [日本語](LLAMA_SWAP.ja.md)

[llama-swap](https://github.com/mostlygeek/llama-swap) places multiple model servers behind one address, starting the
requested model and stopping others to free GPU memory. XeStrata can run as one of its backends.

## Configuration

Run `xestrata --setup --no-start` (or `./setup.sh --no-start` from source) first to create the config JSON, then launch
`serve.server` directly so it listens on `llama-swap`'s `${PORT}`.

```yaml
healthCheckTimeout: 300            # model loading takes 1-2 minutes

models:
  xestrata:
    # Packaged install (from source: cd /path/to/XeStrata && exec .venv/bin/python -m serve.server ...)
    cmd: >-
      sh -c 'exec python3 -m serve.server
      --config ~/.config/xestrata/xestrata-<model>.json --port ${PORT}'
    env: ["XESTRATA_ALLOWED_HOSTS=my-server"]     # hostname clients connect to
    checkEndpoint: /health
    ttl: 1800
```

- `exec` ensures `llama-swap`'s `SIGTERM` reaches the server directly so it cleanly stops the engine.
- `/health` answers only after the model finishes loading.
- If sharing a GPU with other models, put them in a mutually exclusive `llama-swap` group.

## Fixing `403 Host ... is not allowed`

```text
403 Host 'my-server:8040' is not allowed (DNS rebinding protection)
```

XeStrata rejects unknown `Host` headers to prevent DNS rebinding (IP addresses and `localhost` are always allowed).
Allow your proxy hostname using any one of:

- `XESTRATA_ALLOWED_HOSTS=my-server` (comma-separated hostnames, without port)
- `"allowed_hosts": ["my-server"]` in `xestrata-<model>.json`
- Setting `"api_key"` (switches protection to key authentication)

## Accessing status endpoints

`llama-swap` forwards `/upstream/<model>/...` directly (calling it loads the model if stopped):

```bash
curl http://my-server:8040/upstream/xestrata/health
curl http://my-server:8040/upstream/xestrata/v1/status
```

## Thinking effort with Claude Code and Anthropic API clients

Claude Code and the Claude Agent SDK send `"output_config": {"effort": "high"}` by default. Set
`CLAUDE_CODE_EFFORT_LEVEL=medium` (or `low`) in the client environment to lower thinking effort.
