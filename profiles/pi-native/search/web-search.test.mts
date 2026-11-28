import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { fetchPublicPage } from "./public-page.ts";

test("parallel queries, deduplication, cache, turn limit and evidence selection", async () => {
  let active = 0;
  let maxActive = 0;
  let calls = 0;
  const server = createServer((_request, response) => {
    active++;
    calls++;
    maxActive = Math.max(active, maxActive);
    setTimeout(() => {
      active--;
      response.writeHead(200, { "Content-Type": "application/json" });
      response.end(JSON.stringify({ results: [{ title: "Budapest rail history", url: "https://example.com/rail#intro", content: "The line opened on a documented date." }] }));
    }, 35);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  assert(address && typeof address !== "string");
  process.env.PI_SEARXNG_URL = `http://127.0.0.1:${address.port}`;
  const { default: extension, passages } = await import("./web-search.ts");
  const tools: Record<string, any> = {};
  let beforeStart: any;
  extension({
    registerTool(tool: any) { tools[tool.name] = tool; },
    on(_event: string, callback: any) { beforeStart = callback; },
  } as any);
  try {
    const query = { query: "Budapest rail history", alternatives: ["Budapest railway", "Hungarian rail opening"] };
    const first = await tools.web_search.execute("1", query);
    assert.equal(first.details.count, 1);
    assert.equal(first.details.requests_remaining, 3);
    assert.equal(maxActive, 3);
    assert.match(first.content[0].text, /https:\/\/example\.com\/rail\n/);
    await tools.web_search.execute("2", query);
    assert.equal(calls, 3);
    assert.match((await tools.web_search.execute("3", query)).content[0].text, /limit reached/);
    await beforeStart({ messageType: "user", prompt: "Say hello" });
    assert.equal((await tools.web_search.execute("4", query)).details.requests_remaining, 3);
    assert.match((await tools.web_fetch.execute("5", { url: "https://example.net/" })).content[0].text, /Choose a result/);
    assert.match(passages(
      "<nav>Ignore this navigation area and all other text here.</nav>" +
      "<p>A completely unrelated first paragraph appears in this fixture.</p>" +
      "<p>Budapest rail history includes this useful sentence about opening dates.</p>",
      "Budapest rail history"
    ), /^Budapest rail history/);
    await assert.rejects(fetchPublicPage(`http://127.0.0.1:${address.port}/`, AbortSignal.timeout(500)), /public/);
    await assert.rejects(fetchPublicPage("http://127.0.0.1/", AbortSignal.timeout(500)), /outside the public web/);
  } finally {
    server.close();
  }
});
