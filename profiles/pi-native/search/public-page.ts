import { lookup } from "node:dns/promises";
import * as http from "node:http";
import * as https from "node:https";
import { BlockList, isIP } from "node:net";

const MAX_BYTES = 512 * 1024;
const blocked = new BlockList();
for (const [address, bits] of [
  ["0.0.0.0", 8], ["10.0.0.0", 8], ["100.64.0.0", 10], ["127.0.0.0", 8],
  ["169.254.0.0", 16], ["172.16.0.0", 12], ["192.0.0.0", 24],
  ["192.0.2.0", 24], ["192.168.0.0", 16], ["198.18.0.0", 15],
  ["198.51.100.0", 24], ["203.0.113.0", 24], ["224.0.0.0", 3],
] as const) blocked.addSubnet(address, bits);

function publicUrl(value: string): URL {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password ||
      url.port || url.hostname.endsWith(".local") || url.hostname.startsWith("[") ||
      !url.hostname.includes(".")) {
    throw new Error("Expected a public HTTP(S) URL on its default port.");
  }
  return url;
}

export async function fetchPublicPage(value: string, signal: AbortSignal): Promise<string> {
  let url = publicUrl(value);
  for (let hop = 0; hop <= 3; hop++) {
    signal.throwIfAborted();
    const records = await lookup(url.hostname, { family: 4, all: true });
    if (!records.length || records.some(({ address }) => isIP(address) !== 4 || blocked.check(address))) {
      throw new Error("The address is outside the public web.");
    }
    // Connect to the validated address and keep the hostname for TLS verification.
    const address = records[0].address;
    const transport = url.protocol === "https:" ? https : http;
    const response = await new Promise<http.IncomingMessage>((resolve, reject) => {
      const request = transport.get(url, {
        agent: false, family: 4, signal,
        lookup: (_host, options, callback) => {
          if (options.all) callback(null, [{ address, family: 4 }]);
          else callback(null, address, 4);
        },
        headers: { "User-Agent": "Tinta Pi web reader", Accept: "text/html, text/plain" },
      }, resolve);
      request.on("error", reject);
    });
    const status = response.statusCode ?? 0;
    if (status >= 300 && status < 400 && response.headers.location) {
      response.destroy();
      url = publicUrl(new URL(response.headers.location, url).href);
      continue;
    }
    if (status !== 200 || !/^text\/(html|plain)\b/i.test(response.headers["content-type"] ?? "")) {
      response.destroy();
      throw new Error("The source did not return a readable text page.");
    }
    const chunks: Buffer[] = [];
    let bytes = 0;
    for await (const chunk of response as AsyncIterable<Buffer>) {
      const take = chunk.subarray(0, MAX_BYTES - bytes);
      chunks.push(take);
      bytes += take.length;
      if (bytes >= MAX_BYTES) break;
    }
    return Buffer.concat(chunks).toString("utf8");
  }
  throw new Error("Too many redirects.");
}
