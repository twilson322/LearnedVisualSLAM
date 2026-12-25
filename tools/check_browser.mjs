// Finds the page's photos in the page's map, with the page's own code: node tools/check_browser.mjs <page folder>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import vm from "node:vm";
import { execFileSync } from "node:child_process";

const page = process.argv[2];
const answers = new Map();
const context = vm.createContext({
  console, performance, WebAssembly, TextDecoder, Uint8Array, Int8Array, Int32Array, Float32Array, Float64Array,
  fetch: async name => ({ arrayBuffer: async () => new Uint8Array(readFileSync(join(page, name))).buffer }),
  postMessage: ({ id, answer, error }) => answers.set(id, answer ?? error),
});
context.importScripts = name => vm.runInContext(readFileSync(join(page, name), "utf8"), context);
vm.runInContext(readFileSync(join(page, "worker.js"), "utf8"), context);

const { turn, shift, photos } = JSON.parse(readFileSync(join(page, "data/room.json")));
let worst = 0;
for (const [k, truth] of photos.entries()) {
  const file = join(page, "photos", `${k + 1}.jpg`);
  const photo = execFileSync("ffmpeg", ["-loglevel", "error", "-i", file, "-f", "rawvideo", "-pix_fmt", "rgba", "-"], {
    maxBuffer: 1 << 24,
  });
  await context.onmessage({ data: { id: k, photo: new Uint8Array(photo).buffer } });
  const { agreeing, pose, look, search } = answers.get(k);
  const [w, x, y, z, ...moved] = pose;
  const rows = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
  const inMap = [0, 1, 2].map(c => -rows.reduce((sum, row, r) => sum + row[c] * moved[r], 0));
  const inWorld = [0, 1, 2].map(r => shift[r] + inMap.reduce((sum, v, c) => sum + turn[3 * r + c] * v, 0));
  const miss = agreeing ? Math.hypot(...inWorld.map((v, axis) => v - truth[axis])) : Infinity;
  worst = Math.max(worst, miss);
  console.log(`photo ${k + 1}: ${agreeing} points agree, ${(100 * miss).toFixed(1)} cm off, ${look.toFixed(0)} + ${search.toFixed(0)} ms`);
}
process.exit(worst < 0.1 ? 0 : 1);
