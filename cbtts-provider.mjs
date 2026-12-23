// Chatterbox-Nano ported to Rust (Resemble AI, MIT code and weights), local and offline.
//
// This provider is only a caller: it runs the standalone `cbtts` binary as an external command, so
// anything the engine can synthesise can also be run by hand from a shell, and the port is usable
// with no engine at all:
//
//   cbtts --text "One line." --out take --ref voice/george.wav --seed 1234
//   cbtts --script script.txt --out out/voice --ref voice/george.wav
//
// One model load per film: the first take starts `cbtts --serve` and every later line goes to that
// same process, so twenty lines pay for the models once. The server is an ordinary mode of the
// binary, not a daemon: nothing else needs it, and it exits when this process does.
//
// No python, no service, no key, CPU only. About 1.6 GB of RAM while the server holds the models.
//
// voice: { ref: "voice/george.wav", seed: 1234, model: "/path/to/models", bin: "/path/to/cbtts" }
//   ref    reference clip to clone, 10-15 s of clean speech, resolved against the script's folder.
//          Omit it for the built-in voice shipped with the model.
//   seed   sampler seed (default 1234). Determinism is per run, not across builds.
//   model  model directory; defaults to CBTTS_MODEL, then ~/.local/share/cbtts/models
//   bin    the binary; defaults to CBTTS_BIN, then PATH, then vendor/cbtts/cbtts
import { execFileSync, spawn } from "node:child_process";
import { existsSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createInterface } from "node:readline";
import { which } from "./util.mjs";

export const id = "cbtts", cloud = false;
export const about = "Chatterbox-Nano ported to Rust (local, MIT)";

const here = dirname(fileURLToPath(import.meta.url));
const vendored = join(here, "..", "..", "..", "vendor", "cbtts", "cbtts");

/** The standalone binary: voice.bin, CBTTS_BIN, PATH, then the copy shipped with the engine. */
const bin = (voice = {}) => {
  if (voice.bin) return resolve(String(voice.bin));
  if (process.env.CBTTS_BIN) return resolve(process.env.CBTTS_BIN);
  return which("cbtts") ?? (existsSync(vendored) ? vendored : null);
};

/** The model directory: voice.model, CBTTS_MODEL, then the per-user data folder. */
const models = (voice = {}) => {
  if (voice.model) return resolve(String(voice.model));
  if (process.env.CBTTS_MODEL) return resolve(process.env.CBTTS_MODEL);
  return join(process.env.HOME || "", ".local", "share", "cbtts", "models");
};

export const available = () => {
  const b = bin();
  if (!b) return { ok: false, why: "no cbtts binary: put it on PATH, set CBTTS_BIN, or drop it in vendor/cbtts/ (build with: cargo build --release, then copy target/release/cbtts)" };
  if (!existsSync(b)) return { ok: false, why: `no cbtts binary at ${b}` };
  try {
    execFileSync(b, ["--help"], { stdio: ["ignore", "ignore", "pipe"] });
  } catch (e) {
    return { ok: false, why: `${b} --help failed: ${String(e.stderr ?? e).split("\n").slice(-2).join(" ")}` };
  }
  return { ok: true };
};

// ---------------------------------------------------------------- the long-lived server
// One process per voice config, started on the first take and reused for the rest of the film.
// Protocol: "<out prefix>\x1f<text>\n" in, "ok\t<wav>\t<samples>" or "err\t<message>" out.
let srv = null;          // { proc, rl, key, pending }
let chain = Promise.resolve(); // takes are asked one at a time, in order

const keyOf = (voice, scriptDir) => JSON.stringify({
  b: bin(voice), m: models(voice),
  ref: voice.ref ? resolve(scriptDir ?? ".", String(voice.ref)) : null,
  seed: voice.seed ?? 1234,
});

const start = (voice, scriptDir) => {
  const b = bin(voice);
  if (!b) throw new Error("cbtts: no binary: put it on PATH, set CBTTS_BIN, or drop it in vendor/cbtts/");
  const args = ["--serve", "--model", models(voice)];
  if (voice.ref) args.push("--ref", resolve(scriptDir ?? ".", String(voice.ref)));
  if (voice.seed != null) args.push("--seed", String(voice.seed));
  const proc = spawn(b, args, { stdio: ["pipe", "pipe", "inherit"] });
  // the server must not keep node alive once the film is rendered
  proc.unref(); proc.stdout.unref?.(); proc.stdin.unref?.();
  const st = { proc, key: keyOf(voice, scriptDir), pending: null };
  st.rl = createInterface({ input: proc.stdout });
  st.rl.on("line", (l) => { const p = st.pending; if (p) { st.pending = null; p(l); } });
  proc.on("exit", () => { if (srv === st) srv = null; });
  proc.on("error", () => { if (srv === st) srv = null; });
  srv = st;
  return st;
};

const ask = (st, req) => new Promise((res, rej) => {
  const to = setTimeout(() => { st.pending = null; rej(new Error("cbtts: the server did not answer within 10 minutes")); }, 600000);
  st.pending = (l) => { clearTimeout(to); res(l); };
  st.proc.stdin.write(req);
});

const stop = () => {
  if (!srv) return;
  try { srv.proc.stdin.write("bye\n"); } catch { /* already gone */ }
  const s = srv; srv = null;
  setTimeout(() => { try { s.proc.kill(); } catch { /* already gone */ } }, 2000).unref?.();
};

process.on("exit", () => stop());

export const synth = ({ text, voice = {}, raw, scriptDir }) => {
  const run = async () => {
    const out = raw + ".wav";
    writeFileSync(raw + ".txt", text); // the exact text handed to the voice, next to the take
    let st = srv && srv.key === keyOf(voice, scriptDir) && srv.proc.exitCode === null ? srv : null;
    if (!st) { stop(); st = start(voice, scriptDir); }
    let line;
    try {
      line = await ask(st, raw + "\u001f" + text + "\n");
    } catch (e) {
      stop();
      throw e;
    }
    if (line.startsWith("err\t")) { stop(); throw new Error(`cbtts: ${line.slice(4)}`); }
    if (!existsSync(out)) throw new Error(`cbtts: the server reported ok but wrote no wav at ${out}`);
    return out;
  };
  const p = chain.then(run, run);
  chain = p.catch(() => {});
  return p;
};
