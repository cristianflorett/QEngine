# MIGRATION-2.1 — upstream 1.3.6 → 2.1.0 migration audit for the club-3090 INT8 stack

Date: 2026-12-11. Read-only audit: scratch clone `E:/Proyectos/QEngine-bpx03/_audit210/` (deleted after this report; v2.1.0 = `7793da1`, all forks/branches fetched there only), ssh passive reads on `cristian@192.168.1.133`. Nothing on the rig was modified; no real worktree was touched; no push. Citations `file:line` are v2.1.0 unless prefixed `Nov:` (Nov tree = `E:/Proyectos/QEngine-bpx03/vision-int8/`, fork 1.3.6-based). Prior context: `rig-speed/SPEED-ANALYSIS.md` (v1+v2) and `vision-int8/VISION-INT8-PLAN.md`.

## VERDICT — CONDITIONAL GO (with a redefinition)

**Do not think of this as "upgrade the soak container".** The box the soak was built for no longer exists: as of today the rig has **3 GPUs** (not 6), **220 GiB RAM** (not 125.6), the NVLink-bridge partner `41:00.0` is **physically gone**, the soak container has been **cleanly stopped since 2026-11-20T09:50:52Z (exit 0, restart=no)**, and a stock `ghcr.io/bpx03/qengine:1.3.6-vision` container (`qengine-qfn-int4-tp3`, TP3, BF16 1.3.4.1) is running on all three cards (Q6 evidence below). Treat every 6-card number in the brief as historical.

On that reality:
- **GO for 2.1.0 on the current 3-card box** in a *new, separately named* container, never touching `qengine-qfn-int4-tp3`: on ≤3 cards `FLASH_KV=ram` is fine (mode is TP), the config translates almost identity-wise, and 2.1.0 brings the archive-pinning design that **supersedes our local pinning patch** (Q4), the 1.5.1 archive eviction fix, and dynamic conversation slots (Q2).
- **NO-GO for a like-for-like soak revival**: stock 2.1.0 **hard-refuses** `FLASH_PAR=pptp/pp + FLASH_KV=ram` on >3 cards (`flash_capi.cpp:4404–4417` returns nullptr; `flash.cu:2829` CHECK) — exactly what our unmerged **kvpp** commits exist to change. The kvpp work is **not redundant**; it is the single piece that must be re-ported for any future 6-card PP box (Q1, Q3).
- The INT8 W8 chain (fork branches behind PRs #27/#29/#30 and fork #6) is **not made redundant by 2.1.0** (no `qfn-int8` manifest/sidecar support upstream) and its rebase is the heavy part: 4–19 conflicted files per branch (Q3). Sequence: pull/build 2.1.0, smoke it on the BF16 checkpoint side-by-side, rebase the INT8 chain in parallel, then and only then run INT8 on 2.1.0. Rollback stays trivial: the old images (`qengine:pinning-exp-f2e4643c32a7[-prepinning]`, `qengine:kvpp-pr5-…-prepinning`) are untouched on the rig.

Upstream movement dd6b8b0 (1.3.6) → v2.1.0 is 15 commits (`git log --oneline dd6b8b0..v2.1.0`: d091eae 1.5.0, 2d171c0 1.5.1, 654f782 1.6.0, a43bcfb 1.6.1, 380e3c7 1.6.2, b3db738 1.7.0, e836bdd–3fe0a6b 1.7.1–1.7.4, fb7e324 2.0.0, f76c5e5 + 7793da1 2.1.0).

---

## Q1 — kvpp survival in 2.1.0: NOT supported, refusal kept and widened

**Upstream 2.1.0 has no FLASH_KV_PP, no per-stage pool sizing, no equivalent.** It refuses KV-in-RAM under pipeline even more thoroughly than the Nov tree did:

- `FLASH_KV_PP` appears **0 times** in the whole v2.1.0 tree (the var exists only in our fork; the Nov→2.1.0 knob-set diff lists it under REMOVED).
- Per-stage pool sizing (`stage_nq`, worst-stage clamp — our `7e7d9c0`/`e83929c`): `git grep "stage_nq\|worst.*nq"` in v2.1.0 = **0 hits**. `g_kv_ram_plan` (`flash.cu:2523–2525`) is the *host-RAM* plan (host_budget), not a per-stage clamp.
- Refusal points in v2.1.0:
  - `flash_capi.cpp:4408–4413` — AUTO mode + `FLASH_KV=ram` + `ndev > kMaxTp` (4, `flash.h:278`): "not started (use FLASH_KV=vram)", `return nullptr` (this pre-flight check is *new* vs the Nov tree — Nov had it at `Nov:src/flash/flash_capi.cpp:2800–2816`).
  - `flash_capi.cpp:4414–4417` — forced `pp`/`pptp` + ram + `ndev > 3`: `refuse4(...)` (text at 4415: "FLASH_PAR=pptp needs the KV in VRAM …") → `return nullptr` → engine never built → **container dies at boot**.
  - `flash.cu:2829` — per-rank `CHECK(!(kvs_ && p_.pp()), "FLASH_KV=ram is not supported with pipeline stages … yet")`, unconditional (`pp()` = `nstage > 1`, `flash.h:293`).
  - `flash_capi.cpp:4419–4423` — forced PP + ram on **≤3 cards**: falls back to plain TP ("pp refused: FLASH_KV=ram") instead of refusing.
- Upstream interest exists but stopped short: v2.1.0 **ships `tests/qfn_pp_plan_unit.cpp`** (added in `f76c5e5`, the 2.1.0 commit — same path as *our* test from `f1be4c7`, hence an add/add conflict in Q3), and `pp_plan.h:253` still keeps `kMaxGroupTp = 3` (PP×TP groups of 1–3 cards, `FLASH_PP_MAP` semantics unchanged, `pp_plan.h:249`; `FLASH_PP_LAYERS` kept, `pp_plan.h:223`).

**Quantified loss.** On any **>3-card** box: the exact soak env (`FLASH_PAR=pptp FLASH_KV=ram FLASH_KV_PP=1`) does not start on stock 2.1.0 at all — you must either run `FLASH_KV=vram` under PP, which upstream itself calls unvalidated for stage splits ("a stage holds a few of them: not validated yet", `flash.cu:2827–2828`) and which at ctx 262144 puts the KV pool in VRAM the stage budgets do not have (Nov arithmetic: 14.2 GB pinned host KV + 0.31 GiB free per card, SPEED-ANALYSIS §1.2/R3), or give up PP. On the **current 3-card rig: zero loss** — PP needs ≥4 cards (2 stages × 2 ranks minimum), and `FLASH_PP_MAP=0,1|2,3|4,5` itself is illegal on 3 devices; KV=ram under TP3 is a supported, already-running posture (`qengine-qfn-int4-tp3`, Q6). kvpp therefore survives as *our* patch, dormant until a 6-card box exists again.

## Q2 — env/config drift: everything soak sets survives; two semantic changes bite

Soak env from `docker inspect qengine-soak` (Dec 11): `FLASH_KV_PP=1 FLASH_PREFIX_GB=8 FLASH_NGRAM=int8 FLASH_EC_MARGIN_MB=256 FLASH_OOM_RESERVE_MB=64 QE_MODEL=…/Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2 QE_GPUS=3,4,5,2,0,1 FLASH_KV=ram FLASH_KV_ARCHIVE_GB=12 FLASH_PIN_THP=0 QE_DEVICES=3,4,5,2,0,1 FLASH_KV_RAM_TOKENS=1048576 FLASH_EC=1 FLASH_PIN_VRAM_MB_PER_GB=2 QE_DECODE_COMM=auto FLASH_PAR=pptp FLASH_PP_MAP=0,1|2,3|4,5 FLASH_MAX_SEQS=4 FLASH_NGRAM_PIN=1 FLASH_EC_BUDGET=1 FLASH_COMM=auto` + entrypoint args `--vision 0 --max-ctx 262144 --mtp-k 3`. (Note: brief said `QE_DEVICES=3,2,5,4,0,1`; inspect says `3,4,5,2,0,1` — same six, different order. The model dir name is `…-INT8-QE-V2`, as VISION-INT8-PLAN already corrected.)

| Var | 2.1.0 status | Evidence / default |
|---|---|---|
| QE_DEVICES / QE_GPUS | kept (container entrypoint: QE_DEVICES else QE_GPUS else all) | `Dockerfile:153,163,170`; `server/app.py:5102–5119` (run.sh maps QE_DEVICES→`--devices`) |
| QE_MODEL | kept (entrypoint model source; container Args carry no path) | `docker inspect` Args + entrypoint block in `Dockerfile` |
| FLASH_PAR (pptp) | kept, same parser | `flash_capi.cpp:4336`; pptp→PP mapping `flash_capi.cpp:4406–4407` |
| FLASH_PP_MAP | kept, groups still 2–3 cards | `pp_plan.h:249,253,288–290` |
| FLASH_KV=ram | kept; default still VRAM | `flash.cu:2480–2484`; `flash.h:223 kKvRamDefault=false` (same Nov) |
| **FLASH_KV_PP** | **GONE** (ours, unmerged) | 0 hits v2.1.0 |
| FLASH_KV_RAM_TOKENS | kept (k/M/G parsing incl. "1M") | `flash.cu:2526–2532`, `flash.h:225` |
| FLASH_KV_ARCHIVE_GB | kept; **default 48.0 in both trees** (soak's 12 is an explicit override) | defaults grep `48.0`; Nov same |
| **FLASH_MAX_SEQS** | kept but **semantics changed: setting it now PINs the slot count** (disables 2.1.0 dynamic slots) | `flash_capi.cpp:4233 slots_fixed = env_set("FLASH_MAX_SEQS")`; `:4601`; docs/advanced.md:142 |
| FLASH_MTP_K / `--mtp-k` | kept; default still 3 (Flash-Next) — **no flip** | app help `server/app.py:5310–5311` ("Flash-Next 3"); same in Nov (`Nov:server/app.py:3645`) |
| FLASH_COMM / QE_DECODE_COMM | kept; auto unchanged. PP still never decode-calibrated (R2 gap intact): `comm_probe.cuh:405 if (!c.pp_stages)` (same line as Nov) and `flash_capi.cpp:5056 dtimed = !pptp && … && !stages …` | `flash_capi.cpp:4913,4916,5056` |
| FLASH_EC / FLASH_EC_BUDGET / FLASH_EC_MARGIN_MB | kept; defaults 1 / 1 unchanged | `flash_capi.cpp` defaults grep |
| FLASH_PREFIX_GB | kept, default 8.0 (both trees) | `flash_capi.cpp:5675` |
| FLASH_NGRAM / FLASH_NGRAM_PIN / FLASH_PIN_THP / FLASH_PIN_VRAM_MB_PER_GB / FLASH_OOM_RESERVE_MB | all kept, same defaults (int8 table, PIN=1, THP=0, 2.0, 64) | `flash.h:270,510`; defaults grep |
| FLASH_ARCHIVE_* | soak sets **none** (only FLASH_KV_ARCHIVE_GB). 2.1.0 *adds*: `FLASH_ARCHIVE_SLAB_MB` (default **128**, "was 1024"), `FLASH_ARCHIVE_HEADROOM_GB` (default now the whole budget), `FLASH_ARCHIVE_THP` (=1), `FLASH_ARCHIVE_CHECK`, `FLASH_ARCHIVE_EARLY` (Windows), `FLASH_ARCHIVE_REG_DELAY_TEST_MS` | `flash_capi.cpp:5681–5698,5142,170`; see Q4 |

Flagged default flips / semantic changes (beyond FLASH_MAX_SEQS): **FLASH_DYN_SLOTS=1** and **FLASH_DYN_KVRAM=1** (new, docs/advanced.md:142,148 — dynamic slots *with* KV=ram included); **FLASH_SS_LEND=1** (new, idle-slot memory lent to the expert cache; **off in pp/pptp** by design, docs/advanced.md:141 — relevant since soak sets `FLASH_EC_BUDGET=1`); FLASH_PFB_BIG default expression changed (now `slow_link ? 16384 : cpw ? 8192 : …`, was `slow_link ? 16384 : (ngpu==2 || pp …)`; not set by soak). NOT flips: `FLASH_KV_CACHE_BLOCKS` was already 16384 in the Nov tree (`Nov:src/flash/flash.cu:1920`). Names present in the Nov tree but absent in v2.1.0: `FLASH_KV_PP`, `FLASH_MTP_FILE`, `FLASH_NGRAM_PATH`, `QE_PPTP_IMG` — all four are **ours/local**, none are set in the soak env. `docs/advanced.md` moved ~2340 diff-lines between the Nov tree and v2.1.0 — re-read the shipped doc on migration, do not trust old line numbers.

## Q3 — INT8 chain rebase cost onto v2.1.0 (measured with real merges in the scratch clone; git 2.37 lacks `merge-tree --write-tree`, so each branch was `git merge --no-commit --no-ff` into a detached v2.1.0 worktree and aborted)

All four fork branches have merge-base `dd6b8b0` with v2.1.0 (verified). Conflict counts are *file-level*; severity adds scope (`git diff --shortstat merge-base..branch`).

| Branch (fork) | Conflicts | Branch scope | Class |
|---|---|---|---|
| `split/int8-format` | **4**: CMakeLists.txt, src/safetensors.cpp, src/safetensors.h, tools/convert_flash_next.py | 9 files +4155/−68 | **light** (count) / medium (both sides grew safetensors.*) |
| `int8-r3-fix-sidecar` | **4**: same four files | 13 files +4436/−108 (new checkpoint.h 726, sidecar_load.h 143, tests 2054, quant_int8.py +1201) | **light–medium** (additive new files; conflicts inherited from the format layer it stacks on) |
| `int8-r3-part2` | **16**: CMakeLists, README, flash.cu, flash.h, flash_batch.cuh, flash_capi.cpp, flash_kernels.cuh, flash_main.cpp, flash_pfq.cuh, pp_plan.h, host_budget.h, kernels/gemv.cu, kernels/gemv.cuh, safetensors.cpp/.h, convert_flash_next.py | 27 files +6764/−554 | **heavy** — conflicts across the whole flash core, which 2.x rewrote around the same seams |
| `int8-r3-pr4-kvpp` (whole fork #6 = stack incl. TP5 + fixes + 4 kvpp commits) | **19**: the 16 above + server/run.sh, src/kernels/comm.cuh, tests/qfn_pp_plan_unit.cpp (add/add — upstream shipped its own in `f76c5e5`) | 36 files +8044/−891 | **heavy** |

kvpp 4-commit range `574b59d..e83929c` itself: **5 files, +326/−16** (flash.cu +52, flash.h +3, flash_capi.cpp +28, pp_plan.h +11, tests/qfn_pp_plan_unit.cpp +248) — but all five land in conflict-heavy files; the code it patches is the `refuse4` block, which moved from `Nov:flash_capi.cpp:2800–2816` to `flash_capi.cpp:4404–4423` and gained the AUTO branch. Port = re-edit the two refusal sites + the `flash.cu:2829` CHECK + re-fit the clamp — **light code, medium context work**, and only worth doing for a PP box.

Pinning patch `de6f9c6` (rig branch `exp/kvpp-pinning-20261119`, worktree `/home/cristian/exp-kvpp-pinning-20261119`; single commit, flash_capi.cpp +25/−7, "Re-based-on: 2d2fca1"): `git apply --check` on v2.1.0 **fails** (`patch failed: src/flash/flash_capi.cpp:148`) — moot, because it is functionally superseded (Q4).

## Q4 — does 2.1.0 make our patches redundant? Pinning YES, sidecar/manifest NO, vision loaders NO

**Archive pinning — superseded.** 2.1.0's design (commits `d091eae` 1.5.0 / `2d171c0` 1.5.1 onward) directly implements the issue #25/#32 remedy, and quotes our field data back: "Issue #32 field data: with MemAvailable low (< ~16 GB at an 8 GB margin) one 1 GB registration takes 6–16 s instead of 0.2–0.3 s" (`flash_capi.cpp:152–154`). Mechanics: whole archive budget pinned right after the load (`flash_capi.cpp:5681–5684`, `FLASH_ARCHIVE_HEADROOM_GB` default = `budget + pin_budget` at `:5685`); growth only in scheduler **idle gaps (20 ms without an engine job)** behind a driver gate (`qe_drv::Reg`, `flash_capi.cpp:176–196`, drv_gate.h) — registrations **never overlap a step**; growth additionally held when host headroom is short (8-slab spare, `flash_capi.cpp:156`); slabs **128 MB** by default (`FLASH_ARCHIVE_SLAB_MB`, "was 1024", `flash_capi.cpp:5687–5688,5698`). Our `de6f9c6` (QeWdSlow + `FLASH_ARCHIVE_PIN_GAP_MS=50` + `FLASH_ARCHIVE_SLAB_MB=256`) is the cruder ancestor of the same idea — `FLASH_ARCHIVE_PIN_GAP_MS` does not exist upstream (`git grep` 0) because the driver gate replaced the "sleep between registrations" trick; upstream deliberately keeps **no** QeWdSlow on the background pinner ("a background registration … would keep the device watchdog from catching a real hang", `flash_capi.cpp:176–178; QeWdSlow lives only on foreground driver calls, e.g. `flash.cu:3825,12287`, `flash_seq.cu:684`). **Kill candidate.**

**Sidecar/manifest validation — NO overlap.** v2.1.0 has **no** `src/flash/checkpoint.h` at all (`ls` — file absent; our `int8-r3-fix-sidecar` adds 726 lines there + `sidecar_load.h` 143), zero `qfn-int8` hits in src, and its "sidecar" mentions (Dockerfile:3, docs/advanced.md:8, docs/api.md:2, `server/qe_capi.h:1`) are about the **27B** `dense8.safetensors` INT8-at-load feature (`server/app.py:5095–5097`), not the qfn-int8 manifest. PR #27/#30 scope stays ours; nothing to shrink.

**Vision loader gaps — NO overlap** (see Q5): both gaps still exist in v2.1.0's `server/vision.py`.

## Q5 — vision on INT8 in 2.1.0: path intact, both guards intact, both loader gaps still open

- Path present: `qe_start_mm` (`server/qe_capi.h:166`, `src/flash/flash_capi.cpp:7067`), `--vision` server flag (`server/app.py:5364`, default 0), `server/vision.py` shipped.
- **pptp image guards still in 2.1.0**: engine `flash_capi.cpp:6178` ("image prompts are not supported with FLASH_PAR=pptp; run with FLASH_PAR=tp or pp") and server `engine.py:243` (`refused = {"vision": ...}`). Our M3a (`QE_PPTP_IMG` opt-in, branch `qe-pptp-img`) is **not upstream**. And under stock 2.1.0 pptp can't carry KV=ram anyway (Q1), so M3a's target config doesn't exist upstream at all.
- **The two loader gaps survive**: weight map is still "index json else single-file `model.safetensors`" (`vision.py:85–94`) — no sharded `model-*.safetensors` scan, so our INT8-V2 dir still dies with FileNotFoundError; the processor read still opens `processor_config.json` unconditionally (`vision.py:60`) — the new `[q35-vision]` fallback (`:61–62`) only covers *file-exists-but-key-missing* (Qwen4), not our *missing-file* case. Our M1 fixes (`visual_weight_map` header scan + flat `preprocessor_config.json` fallback, VISION-INT8-PLAN M1, CERRADO 2026-11-19) remain necessary and must be **re-ported** — the file was rewritten between Nov and 2.1.0 (whole-file diff), but the two spots are the same shape.
- INT8+vision support story upstream: the **default Flash-Next checkpoint revision has shipped INT8 DeltaNet projections since 1.3.4.1 with vision on** (`docs/models/qwen3.8-flash-next.md:32`; every 1.7.x/2.x benchmark line says "vision on", e.g. `:106–120`) — i.e. upstream vision demonstrably runs on a partially-INT8 Flash-Next. Full W8-expert checkpoints like ours are **never mentioned**; `[INFERENCE]` the engine-side mm path is format-agnostic exactly as VISION-INT8-PLAN §(a) found (it is unchanged in 2.1.0's refusal sites), so after porting the two loader fixes, INT8-V2 + `--vision 1` under **TP3** (the running posture) is the cheapest realistic proof — the M2 milestone, unchanged, now with a free 3-card TP3 shape. No "Hy4 SigLIP2 / #65–67 / TP #99" artifacts exist in the v2.1.0 tag (no siglip hits; those PRs are not in the tag's history `dd6b8b0..v2.1.0`).

## Q6 — rig passive state, 2026-12-11T18:42Z (pure reads)

- **Soak is NOT running.** `docker ps -a --filter name=soak`: `qengine-soak … qengine:pinning-exp-f2e4643c32a7 … Exited (0) 3 weeks ago`; `docker inspect`: `started=2026-11-20T08:50:36Z finished=2026-11-20T09:50:52Z exit=0 restarts=0 restart-policy=no`. Last log lines are normal traffic (`[chat] slot 1 … gen 369 @ 179.5 tok/s | stop`) — a clean stop, not a crash. A second stopped container (`…-prepinning` image `bcd589339e50`) exited (75) — the old #32 abort signature, historical.
- **Env unchanged** since the image was built: full env printed above; `FLASH_KV_PP=1` still there, no `QE_P2P` key, args `--vision 0 --max-ctx 262144 --mtp-k 3`. Nothing merged/restarted since Nov (the only boot of this image was Nov 20).
- **Hardware changed: 3 GPUs, not 6.** `nvidia-smi -L` → GPU0/1/2 only; `lspci | grep -i nvidia` → exactly 3 GA102: `01:00.0`, `81:00.0`, `c1:00.0`. **`41:00.0` (the NVLink bridge partner) is absent** → the "bridge untrained" question is moot on this rig; `nvidia-smi nvlink -s` on the three remaining cards: "all links are inActive" ×3. Power limits all 230 W, utilization 0 % (idle). `[INFERENCE]` four cards were physically removed between Nov 20 and now.
- **RAM: `MemTotal: 230745748 kB` (220.1 GiB), `MemAvailable: 122521016 kB` (116.8 GiB)** — host `uptime -s` = `2026-12-11 17:46:51` (rebooted ~1 h before this audit). Resolves SPEED-ANALYSIS §0.1: the box was RAM-upgraded after November (launcher believed 192 G).
- **Images: no 2.x on the rig.** `docker images | grep -i qengine`: newest upstream pulls are `ghcr.io/bpx03/qengine:1.3.6-vision` (created 2026-11-15) and `ghcr.io/bpx03/qengine:latest` which is **stale: version label 1.2, rev c158d36, created 2026-10-24** — do not trust the `:latest` tag, pin by release tag. All our experiment tags still exist (`qengine:pinning-exp-f2e4643c32a7`, `…-prepinning`, `kvpp-pr5-…`, `kvpp-pr5-…-prepinning`, the qfn/flash-int8 families).
- **Something else is live**: `docker ps` → `qengine-qfn-int4-tp3 … Up 11 minutes`, image `ghcr.io/bpx03/qengine:1.3.6-vision`, entrypoint `[--vision 1]`, env `FLASH_PAR=tp QE_GPUS=0… FLASH_KV=ram FLASH_KV_RAM_TOKENS=1M FLASH_KV_ARCHIVE_GB=48 FLASH_MAX_SEQS=4 …` on model `Qwen3.8-Flash-Next-QE-1.3.4.1` — the stock TP3+vision+KV=ram posture on 3 cards. Models dir still carries `Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2` (+ `…-INT8-QEngine`, 27B INT8s, 1.3.4.1, INT4). **This is someone's live workload: any migration container must use other names/ports and must not restart it.**

---

## Proposed migration sequence

0. **Decide the rig's role first** (owner decision, not a code issue): 3-card TP3 box vs future 6-card restoration. Everything below assumes the 3-card box; the kvpp/Window-E/NVLink track is a *runbook for hardware that is currently gone*.
1. **Get 2.1.0 onto the rig**: `docker pull ghcr.io/bpx03/qengine:2.1.0` (tag-existence on ghcr unverified from here `[INFERENCE]`; fallback = build from the tag — `Dockerfile` at v2.1.0, the rig already builds our images). **Never** rely on `:latest` (rig copy is 1.2).
2. **Side-by-side smoke, no INT8, no rename**: new container `qengine-210-smoke`, image 2.1.0, model `Qwen3.8-Flash-Next-QE-1.3.4.1`, `FLASH_PAR=tp FLASH_KV=ram` on the 3 cards — coexist test vs `qengine-qfn-int4-tp3` first (share or schedule windows; do not touch it). Gate: boots, serves, `nvlink -s` unaffected, `/health` 200, decode TPS vs the 1.3.6 container.
3. **Config translation (old soak → new container)**:
   | old (soak) | 2.1.0 action |
   |---|---|
   | `FLASH_PAR=pptp` + `FLASH_PP_MAP=0,1\|2,3\|4,5` + `FLASH_KV_PP=1` | **drop** on 3 cards (illegal + opt-in gone); future 6-card box: only with a re-ported kvpp |
   | `QE_DEVICES=3,4,5,2,0,1` / `QE_GPUS=…` | `--devices`/`QE_DEVICES` for the 3 present cards (entrypoint honors both) |
   | `FLASH_KV=ram FLASH_KV_RAM_TOKENS=1048576` | keep verbatim (k/M/G parse OK — running int4 container uses `1M`) |
   | `FLASH_KV_ARCHIVE_GB=12` | keep; with 220 GiB RAM consider upstream default (48) and let pin-whole-budget run |
   | `FLASH_MAX_SEQS=4` | **decide**: keep = fixed 4 slots (old behavior); drop = dynamic slots 1..16 (`FLASH_DYN_SLOTS=1` default). A/B both — this is the 2.1.0 headline feature |
   | `--mtp-k 3`, `FLASH_COMM=auto`, `QE_DECODE_COMM=auto`, `FLASH_EC*`, `FLASH_PREFIX_GB=8`, `FLASH_NGRAM*`, `FLASH_PIN_*`, `FLASH_OOM_RESERVE_MB=64` | keep verbatim (all kept, defaults unchanged) |
   | (none) | new knobs to *know*, not to set day-1: `FLASH_DYN_SLOTS`, `FLASH_DYN_KVRAM`, `FLASH_SS_LEND`, `FLASH_ARCHIVE_SLAB_MB(128)`, `FLASH_ARCHIVE_THP`, `FLASH_CTX_FIT` |
4. **Keep from our stack**: INT8 W8 chain — rebase order `split/int8-format` (4 files) → `int8-r3-fix-sidecar` (its 4 conflicts mostly die once the format layer lands) → `int8-r3-part2` (the heavy flash-core re-port, 16 files) → TP5/kvpp **last and local-only**, gated on a PP box existing. **Drop**: the pinning patch (Q4), the `FLASH_ARCHIVE_*` knobs it adds, `QE_PPTP_IMG` M3a (revisit only after vision-INT8 M2 on 2.1.0-TP3 proves the mm path). Port the two **vision.py loader fixes** onto 2.1.0's rewritten vision.py (Q5) — they are small and independent.
5. **Order vs Window E / NVLink probe**: both are **cancelled by hardware** on this rig (Window E needs 6 cards; the NVLink bridge partner `41:00.0` is physically gone; remaining 3 cards show inActive with no bridge ever measured on these pairs). Rank: 2.1.0 smoke (cheap, now) → INT8 rebase (the real cost) → INT8-on-2.1.0 soak → Window E + R2/R4/R5 windows **only if/when** six cards return, in the SPEED-ANALYSIS §4.3 order (R1 needs a bridge-capable pair reinstalled).
6. **Rollback path**: none of the old images change; rollback = stop the new container and `docker start` a new one from `qengine:pinning-exp-f2e4643c32a7` (or `-prepinning` to skip our pin experiment). Keep both `-prepinning` tags until a 2.1.0-based INT8 soak has run ≥1 week clean.

## Kill list (obsolete after the 2.1.0 step, in order)

- `de6f9c6` pinning patch + rig branch `exp/kvpp-pinning-20261119` + worktree `/home/cristian/exp-kvpp-pinning-20261119` — superseded by upstream drv_gate design (delete branch/worktree only with owner sign-off; read-only audit didn't).
- Knobs `FLASH_ARCHIVE_PIN_GAP_MS`, our `FLASH_ARCHIVE_SLAB_MB=256` choice — upstream 128 MB + driver gate.
- `qengine:pinning-exp-f2e4643c32a7` as *the* soak image; then the `qengine:kvpp-pr4*/pr5*` intermediate tags; `-prepinning` tags last (they are the rollback).
- R1 NVLink window + "bridge untrained" tracking **on this rig** (hardware gone); Window E launcher work parked, not executed.
- SPEED-ANALYSIS §0.1 RAM discrepancy — closed (220 GiB measured; upgrade happened post-Nov).
- `ghcr.io/bpx03/qengine:latest` as an upgrade channel (rig copy = 1.2 from Oct 24) — always pin the tag.

## Open risks

1. **Hardware churn**: the brief's "6×3090 / 125.6 GiB / never-restart soak" was 3 weeks stale — the box changed under the program. Re-verify inventory before any future window, and ask the owner whether the 4 absent cards are expected (they may live in another host now).
2. **Rebase weight**: `int8-r3-part2`'s 16-file flash-core conflict set against a 2.x core that kept evolving (DFLASH, CP, ckpt knobs — 371 new env names between the trees: 602→973) — the W8 paths could collide with the 2.x hot paths silently (textual merge success ≠ numerical parity). Gate the rebased INT8 build with the existing checkpoint/quant test suites (`flash_checkpoint_unit`, `test_quant_int8.py`) before rig boot.
3. **Dynamic slots × our KV=ram posture**: `FLASH_DYN_KVRAM` + slot lending (`FLASH_SS_LEND`) move slot memory under the expert cache — untested against our `FLASH_EC_BUDGET=1`/archive-12 tuning; A/B `FLASH_DYN_SLOTS=0` first, then on.
4. **The running `qengine-qfn-int4-tp3`** is live traffic (Up 11 min at audit time). Any new container must prove no port/GPU-contention interference before touching either.
5. **kvpp rot**: our unmerged PP+ram patch sits on a refusal site that moved once already (2800→4404) and gained a branch; every upstream release re-spends its port cost. If 6-card PP returns, the durable fix is a **fresh upstream PR** with the stage-clamp story, not a permanent local patch.
6. **Vision-INT8 proof is still only M1 (CPU)** — one ported loader + one GPU smoke (M2) stand between us and INT8 vision on 2.1.0-TP3; upstream's INT8-projections-with-vision default (§Q5) reduces but does not close the risk on W8 experts.
7. ghcr 2.1.0 image availability on the rig network unverified from here; if pulls fail, the build path (rig already builds 9.7 GB images) works but needs a CUDA 13.1 toolchain check first.
