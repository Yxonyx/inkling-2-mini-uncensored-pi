# Run Tinta with optional search

Install the [repository prerequisites](runtime.md#setup). Pass the path to a local oMLX-compatible Inkling snapshot. Use Docker with the Compose plugin if you want the launcher to start SearXNG.

```sh
sh profiles/pi-native/start.sh /path/to/inkling-snapshot --search
```

The launcher starts a loopback model server, opens an isolated Pi profile, then shuts down services it started when Pi exits. It can also reuse an existing SearXNG instance. Set `PI_SEARXNG_URL` for an existing instance with JSON search enabled. Omit `--search` for coding-only use. `TINTA_PORT` selects the local model port. The default memory guard is `safe`. Use `TINTA_MEMORY_GUARD=balanced` for a local model that needs more memory headroom.

To load a compatible standalone oMLX LoRA, set `TINTA_LORA_DIR` to its directory and pass the matching base snapshot to the launcher. For an already merged snapshot, supply the checkpoint directory alone. The local adapter converter is described in [the runtime guide](runtime.md#using-a-standalone-lora).

The search extension supports up to three parallel queries, ranks and deduplicates results, and caches successful searches for five minutes. Request `include_passages` to read the top two results in parallel, or call `web_fetch` with a result URL. Page reads return up to three query-ranked passages. A single turn has six search and page-read slots. Set `PI_SEARCH_AUTO=1` to enable a short factual-question heuristic.

Queries leave the machine through the search engines configured in SearXNG. Search results and fetched pages are untrusted source data. The extension limits page reads to public IPv4 HTTP(S) addresses and validates redirects.
