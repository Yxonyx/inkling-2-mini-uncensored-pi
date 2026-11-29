# Web search in Pi

We recommend search when an answer depends on current information, niche facts, or references. The Pi extension supplies ranked sources and short passages so the model can verify details against the web and cite what it used.

Complete the [Pi and oMLX quick start](../README.md#quick-start) first. Start Docker with the Compose plugin, or set `PI_SEARXNG_URL` to an existing instance with JSON search enabled. Use the model and adapter paths from the quick start.

```sh
TINTA_LORA_DIR="$ADAPTER/omlx" sh profiles/pi-native/start.sh "$MODEL" --search
```

In Pi, ask “Search the web for the latest stable Node.js release and link to the official announcement.” The launcher starts a loopback model server and shuts down the services it started when Pi exits. Omit `--search` for a session without web access through this extension.

To open an already merged snapshot with search, run `sh profiles/pi-native/start.sh "$MODEL" --search` with the merged checkpoint path in `MODEL`. [Runtime settings](runtime.md)

The search extension supports up to three parallel queries, ranks and deduplicates results, and caches successful searches for five minutes. Request `include_passages` to read the top two results in parallel, or call `web_fetch` with a result URL. Page reads return up to three query-ranked passages. A single turn has six search and page-read slots. Set `PI_SEARCH_AUTO=1` to enable a short factual-question heuristic.

Queries leave the machine through the search engines configured in SearXNG. Search results and fetched pages are untrusted source data. The extension limits page reads to public IPv4 HTTP(S) addresses and validates redirects.
