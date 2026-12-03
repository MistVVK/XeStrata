<!--
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# llama-swap の後ろで XeStrata を動かす

[English](LLAMA_SWAP.md) | 日本語

[llama-swap](https://github.com/mostlygeek/llama-swap) を使うと、複数のモデルサーバーを 1 つのアドレスの背後に束ね、
要求されたモデルだけを起動して他のモデルを停止できます。XeStrata もその 1 つとして組み込めます。

## 設定例

先に通常どおり `xestrata --setup --no-start`（ソース版は `./setup.sh --no-start`）で設定 JSON を作成しておきます。
`llama-swap` が割り当てる `${PORT}` を使うため、`serve.server` を直接起動します。

```yaml
healthCheckTimeout: 300            # 初回読み込みに 1〜2 分かかる

models:
  xestrata:
    # パッケージ版の例（ソース版は cd /path/to/XeStrata && exec .venv/bin/python -m serve.server ...）
    cmd: >-
      sh -c 'exec python3 -m serve.server
      --config ~/.config/xestrata/xestrata-<model>.json --port ${PORT}'
    env: ["XESTRATA_ALLOWED_HOSTS=my-server"]     # クライアントが使うホスト名
    checkEndpoint: /health
    ttl: 1800
```

- `exec` を使うことで `llama-swap` の `SIGTERM` がサーバーへ直接届き、配下のエンジンも確実に終了します。
- `/health` はモデルの読み込みが完了してから応答します。
- 他のサーバーと GPU を共有する場合は、`llama-swap` のグループ制御で排他的に切り替えてください。

## `403 Host ... is not allowed` が出るとき

```text
403 Host 'my-server:8040' is not allowed (DNS rebinding protection)
```

XeStrata は DNS リバインディング対策として、既知のホスト名（`localhost`・IP アドレス・許可リスト）以外からの `Host` ヘッダーを拒否します。
次のいずれかで許可します。

- `XESTRATA_ALLOWED_HOSTS=my-server`（カンマ区切り、ポート番号は不要）
- 設定 JSON に `"allowed_hosts": ["my-server"]`
- `"api_key"` を設定する（認証鍵チェックへ切り替わる）

## 管理エンドポイントへのアクセス

`llama-swap` は `/upstream/<model>/...` を透過転送するため、状態確認も可能です（呼ぶとモデルが起動します）。

```bash
curl http://my-server:8040/upstream/xestrata/health
curl http://my-server:8040/upstream/xestrata/v1/status
```

## Claude Code など Anthropic API クライアントの思考量

Claude Code / Claude Agent SDK は既定で `"output_config": {"effort": "high"}` を送信します。
思考量を抑えたい場合は、クライアント側で `CLAUDE_CODE_EFFORT_LEVEL=medium`（または `low`）を設定してください。
