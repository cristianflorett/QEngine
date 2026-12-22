# SPEED-ANALYSIS — decode TPS on the club-3090 rig (QEngine INT8 Flash-Next)

Date: 2026-11-19 (evening). Analysis-only session: read-only ssh (docker inspect/logs/exec cat, nvidia-smi, /proc), no GPU jobs, no container touched.

Subject: container `qengine-soak` on cristian@192.168.1.133, QEngine 1.3.6 build `2d2fca1`, model `Qwen3.8-Flash-Next-Uncensored-INT8-QE-V2`, `FLASH_PAR=pptp`, `FLASH_PP_MAP=0,1|2,3|4,5` (pipe separator confirmed via `docker inspect`), 6×RTX 3090 @ 230 W, started 2026-11-19T19:50:28Z, RestartCount 0.

Log line numbers below refer to `docker logs qengine-soak` as of ~22:45Z; the same lines are greppable by their bracket prefixes.

---

## 0. Corrections to the mission brief (verified on host/container)

1. **Host RAM is 125.6 GiB, not ~202 GB.** Host `/proc/meminfo` (via ssh, not docker exec): `MemTotal: 131753236 kB` = 125.6 GiB; `MemAvailable: 10498716 kB` at 22:45Z. The Nov-16 campaign figure (202.5 GB MemTotal) does not match this host today — either the record is about another box or RAM changed. All issue-25 margin arithmetic below uses the measured 125.6 GiB. `[UNVERIFIED: why the discrepancy]`
2. **The container is NOT running `QE_P2P=0`.** `docker inspect qengine-soak` env has no `QE_P2P` key; the comm cache files (`/root/.cache/qengine/comm_probe_*.txt` inside the container) record `ngpu 2 p2p 1`. Peer access is ON: prefill runs on **copy engine**, decode collectives on **pinned host memory** — picked by the auto rule from the measured co-run tax (log line `[comm] decode collectives ... pinned host memory (QE_DECODE_COMM=auto, the prefill rule leaves P2P: P2P tax severe ...)`), not by `QE_P2P=0`. The 4.4 GB/s host-staged numbers in the prior brief are real (`probe GB/s ... host-staged 4.4` per group) but the posture label is wrong.
3. **MTP runs at k=3, not 2.** argv: `app.py ... --max-ctx 262144 --mtp-k 3`; `docs/advanced.md:476` lists Flash-Next default 3 (`src/flash/flash_capi.cpp:2914` `e->kmax = env_int("FLASH_MTP_K", 3)`). The "MTP=2 canonical" claim in the brief does not match what is deployed here.
4. **229.9 tok/s is not the ceiling of the current build**: live `/metrics` right now shows `qengine_decode_tokens_per_second 227.2` at `active_sequences 1`, and the current container log's max `[chat]` decode is **239.7** (`gen ... @ 239.7`); the 18:33Z isolated qbench measured `decode_TPS mean=238.76 min=227.76 max=247.89` (`/home/cristian/qe-int8-split/qbench-20261119T183344Z/RESUMEN.md`).

---

## 1. Current bottleneck decomposition (evidence-first)

### 1.1 Production decode distribution (passive, current container log)

Last 400 `[chat] ... gen N @ X tok/s` completions (`docker logs qengine-soak | grep [chat]`, up to ~22:40Z):

| n | min | p25 | p50 | p75 | max |
|---|-----|-----|-----|-----|-----|
| 400 | 19.6 | 138.7 | **156.3** | 177.5 | 239.7 |

Isolated single-stream (qbench 18:33Z, same engine build, exclusive): 233.1 wall / 238.8 decode mean.
**So concurrency costs ~35% of per-stream TPS in production (238.8 → 156.3 p50).** The gap decomposes into three visible mechanisms, all in the same log:

**(a) Prefill cut-ins.** `[sched] 166 tokens to prefill cut in on 12068 at 0`; cold small prefills run at 54.4 tok/s (`prompt eval time = 3051.57 ms / 166 tokens`), large ones 1.1–2.9 k tok/s. Decode samples taken while prefills run: 61.2, 112.5, 118.9, 138.8 tok/s vs 158–240 when alone. `[INFERENCE]` — pairing is by log adjacency, not instrumented per-step.

**(b) Speculative-decoding acceptance.** SpecDecoding stats show acceptance rate 54.7–85.6%, mean acceptance length 2.64–3.57 per turn at k=3. ms/token tracks acceptance directly: 4.96 ms/token @ accept 85.6% (201.5 tok/s) vs 8.41 ms/token @ 63.5% (118.9 tok/s), same prompt scale.

**(c) Host-archive churn and background pinning.** `archive full` appears **275×**, `lost conversation` **109×** in ~11 h of this container (long ones: 222,943 and 135,257 tokens lost). Each lost conversation means a full re-prefill later (GPU work stolen from decode). And `archive pool: pinning resumed at 18.9 GB` shows slab `cudaHostRegister` runs *while serving* — on this build `src/flash/flash_capi.cpp:150` still has **no `QeWdSlow` and 1 GB slabs** (PR #34 not merged; `FLASH_ARCHIVE_SLAB_MB`/`FLASH_ARCHIVE_PIN_GAP_MS` absent from this tree, `FLASH_ARCHIVE_HEADROOM_GB` default 4.0 exists at `flash_capi.cpp:3660`). Issue #25 (gbinka, 2026-11-19) measured that exact path: 0.2–0.3 s/GB idle → **6–16 s/GB when MemAvailable < ~16 GB**, stalling rank 0's `batch_launch` up to 10.2 s against the 20 s LL16 budget. **This host's MemAvailable is 10.5 GB right now — inside the danger band.** `[INFERENCE: stall→decode dips correlation not yet instrumented here]`

### 1.2 Transport / placement structure

Topology (host `nvidia-smi topo -m` + `/sys/bus/pci/*/current_link_width`, and `snapshot.log` of `tp2pp3-deploy-20261119T195026Z`):

| CUDA logical | physical BDF | slot width | host-pinned solo (probe.json) | stage |
|---|---|---|---|---|
| 0 | 81:00.0 | x16 (gen3 8 GT/s) | 13.04 GB/s | stage 0 (layers 0–15) |
| 1 | 42:00.0 | **x8** | 6.72 GB/s | stage 0 |
| 2 | c1:00.0 | x16 | 13.04 GB/s | stage 1 (layers 16–32) |
| 3 | 85:00.0 | **x8** | 6.65 GB/s | stage 1 |
| 4 | 01:00.0 | x16 | 13.06 GB/s | stage 2 (layers 33–47 + head + MTP) |
| 5 | **41:00.0** | **x8** | 6.72 GB/s | stage 2 |

(`CUDA_VISIBLE_DEVICES=3,2,5,4,0,1`; layer ranges from `[layout] worker N GPU...` lines 229–234 of the container log.)

- **Every TP pair is x16+x8**, so every host-staged decode collective is bounded by the x8 card (6.7 GB/s wire, 4.4 GB/s staged as probed). P2P CE prefill likewise: `probe GB/s ... 6.6/4.2/6.6/4.4`.
- **Co-run tax makes SM-store P2P toxic on PCIe here**: store tax 40.8–62.8×, receiver-load tax 2.8–3.7×, CE tax 1.01–1.09 (comm cache files inside the container, `bw0_1/bw1_0` rows; measured 19:50). The auto rule reads exactly this (`src/kernels/comm_rule.h:88-102`) and keeps decode on host memory. Under `FLASH_PAR=pp` there is **no real-decode calibration at all** (`src/kernels/comm_probe.cuh:405` — `if (!c.pp_stages)` prints the rule pick and returns), so today's host pick for PP has never been timed against alternatives on real steps.
- **The NVLink bridge pair exists and is currently DOWN.** `p2p-probe-20261119T161921Z/p2p.jsonl` (16:19Z, *while the previous soak held the GPUs*): pair `01:00.0 ↔ 41:00.0` = `nvlink_bridge: true, bw_postenable_gbs: 52.53, native_atomics: 1`. Same day 19:50Z, the running container's own probe of the same pair: 6.58 GB/s, `nvl -` in `comm_probe_a014e7bda0257705.txt`; host `nvidia-smi nvlink -s`: *all links inActive*; `nvidia-smi topo -m`: PHB/NODE only. The host **rebooted at 18:23:44Z** (`uptime -s`) between the two observations. Conclusion: QEngine never validated NVLink because **after this boot the bridge never trained** — not because QEngine mis-probed. `[INFERENCE: open-module 610.57.04 link training is boot-flaky; needs one reboot-window test]` Pair 01-41 sits on **stage 2**, which is the heaviest stage (15 layers + head + MTP + sample).
- **Stage balance (single-stream decode sample, `/metrics`):** per-card utilization gpu0/1 (stage 0) = 41/41%, gpu2/3 (stage 1) = 28/26%, gpu4/5 (stage 2) = 30/29%. Stage 0 (16 layers + embed + n-gram front end) is the most-loaded stage, stage 1 the least. Auto split = 16/17/15 (`[layout]` lines); `FLASH_PP_LAYERS` accepts explicit counts (`src/flash/pp_plan.h:179-197`). Note the mission's suggested **18/16/14 shifts load onto stage 0, which the utilization sample says is already the busiest** — the evidence-based direction is the opposite (e.g. 14/17/17). `[INFERENCE from one sample; needs a per-stage timed test]`

### 1.3 What is NOT the bottleneck (evidence it's healthy)

- **Expert residency in decode**: `expert cache: ... cold-group hit rate 99.9–100.0% decode`; misses/step mean 0.44–2.85, p50 0. *Prefill* is where it misses: one sample `47.5% prefill` with 16,740 copies and 16,561 evicted slabs in ~500 steps — cold prefill drags GB through 12.7 GB/s H2D next to decode.
- **CUDA graphs**: `graphs: est 107 MB (peak 143) of 256 MB per card, 0 destroyed ... 0 eager` — nothing to gain.
- **KV block cache**: max observed 6,336/16,384 blocks; not saturated. Pool: 518,488/1,048,576 tokens used.
- **Temperatures/power**: 36–58 °C, 157–219 W of 230 W caps — power capping bites at heavy prefill/multi-stream, not single-stream decode. `[INFERENCE]`
- **NVMe/disk**: n-gram fully pinned (`pinned 51.8 GB ... ngram_int8.safetensors`), disk mode not in play.
- **CPU/NUMA**: single NUMA node (`numa -1,-1 (1 node)`; `lscpu`: 1 NUMA node, 16 CPUs). No cpuset set (`HostConfig.CpusetCpus=""`). Host load 11.7/14.1/13.6 at 16 CPUs but `vmstat` 87% idle — busy threads, spare cycles. No cross-NUMA penalty available to remove.

---

## 2. Ranked improvement candidates

Ranked by expected TPS effect ÷ risk. "Window" = needs an agreed exclusive slot (container stop/restart or reboot); everything else can coexist with the soak.

### R1. Bring the 01:00.0–41:00.0 NVLink bridge back, then let stage 2 use P2P — driver/config, later code
- **Hypothesis**: the bridge worked on the previous boot (probe.json 52.53 GB/s, atomics, 16:19Z co-resident with the soak); the 18:23Z reboot failed to train it (open module 610.57.04). With NVLink up, stage 2's TP all-reduce leaves the 4.4 GB/s host path for a ~50 GB/s native-atomic link, and its co-run tax (currently 55.6/57.9 measured over PCIe) should collapse (NVLink remote stores don't hammer the root complex).
- **Expected effect**: removes the host-staged hop on 1 of 3 TP groups — stage 2 carries ~30% of step time. Order **+3–10% decode TPS**; larger if the tax on that link is what currently forces host serialization even at CE level. `[UNVERIFIED until links are up]`
- **Measurement plan**: (passive, coexisting) re-run the standalone probe from `probe-src` against idx 0/1 while the soak runs — that exact pattern already worked at 16:19Z — to see if *any* process can still bring the link up now; (window) reboot with `nvidia-persistenced` confirmed running (`pgrep nvidia-persistenced` → nothing found today; persistence mode reports Enabled), check `nvidia-smi nvlink -s` + container `[box]` line for GPU4→GPU5 at boot; then QE_COMM_CACHE=refresh startup and compare `probe GB/s` / `co-run tax` for that group.
- **Risk**: low; probe is the same 50 ms copy the engine already does at boot. Reboot needs a window.
- **Code or config**: config/driver for bring-up. **Code needed afterwards**: `QE_DECODE_COMM` is one global value (`src/kernels/comm_probe.cuh:418-427`); there is no per-TP-group decode-path override, so forcing `p2p` would also push the two still-PCIe groups (tax 40–62) onto P2P. Per-group pick (or making the rule NVLink-aware) is a small change in `comm_rule.h`/`comm_probe.cuh`.

### R2. Time real decode steps on the comm paths under PP (`QE_DECODE_COMM` A/B) — config, code follow-up
- **Hypothesis**: with `FLASH_PAR=pp` the decode path is the rule's guess, never measured (`comm_probe.cuh:405` skips calibration for pp). Alternatives exist: `pull` (receiver SM *loads*, tax 2.8–3.7 here vs store 40–62) and `p2p`/`host` forces (docs/advanced.md:417). On the reference 3090 box, real-step timing flipped picks vs the tax rule; nobody has timed `pull` on this rig.
- **Expected effect**: unknown until timed; the idle microbench can't see co-run stalls, which is precisely why the engine's own `decode_calibrate` (flash_capi.cpp:5777) exists — it just isn't wired for PP. If host staging is costing even 10% of step time, this finds it.
- **Measurement plan**: (window) qbench decode legs with `QE_DECODE_COMM=host|pull|p2p` (fresh cache each: `QE_COMM_CACHE=refresh`), 1-stream and 4-stream; (passive afterwards) the `[chat]` distribution.
- **Risk**: low in a window (config-only container restart); `p2p` leg may be slow but stays correct (data check passes: `P2P data check ... ok on every pair`).
- **Code or config**: config to measure; wiring calibration (or per-group override) into PP is the code follow-up.

### R3. Host-RAM margin / archive pinning (issue #25 arithmetic on this rig) — config + code (PR #34)
- **Hypothesis**: MemAvailable **10.5 GB** is inside the band where one 1 GB slab registration takes 6–16 s and blocks rank 0 (issue #25, gbinka 2026-11-19). This build has none of the mitigations (no `QeWdSlow`, no `FLASH_ARCHIVE_SLAB_MB`/`GAP`). Stalls show as decode dips and, past 20 s, as the #32 abort signature; separately the 12 GB archive is chronically full (275 × `archive full`, 109 conversations lost → re-prefill waste).
- **Expected effect**: removes a 6–16 s stall source near the p10 tail and reduces lost-conversation re-prefills (each big one costs ~1–4 s of full prefill GPU time + the lost cache hit). TPS-median maybe small, **TPS-tail and throughput-waste clearly positive**.
- **Measurement plan**: (passive) timestamp correlation of `pinning resumed` / `slot released -> archive` lines against `[chat]` low samples; watch `MemAvailable` trend. (Window) port PR #34 (slabs 256 MB + gap + QeWdSlow) and/or `FLASH_KV_RAM_TOKENS=524288` (frees ~7 GB pinned; docs floor is ≥ context 262144, docs/advanced.md:268) to lift MemAvailable back over ~16 GB; qbench before/after.
- **Risk**: shrinking the KV pool cuts resident conversation capacity (pool already at 518k/1M tokens → at 512k the working set would spill to archive more; net archive *pressure* may rise — needs the A/B, not a blind change).
- **Code or config**: PR #34 = code; RAM-token trim = config.

### R4. MTP depth A/B at k=2 vs k=3 — config
- **Hypothesis**: verify width per sequence is k+1; k=3 costs 33% more verify rows per step than k=2. Acceptance length here runs 2.64–3.57 at k=3 — if per-token step time dominates at batch 4, k=2 can net-win under concurrency (issue #25 MTP table shows k matters ~1.7–2.4× vs 0, so sensitivity is high).
- **Expected effect**: ±5–15% depending on work mix; batched decode is where fewer draft rows pay off most. Note the deployed run contradicts the brief's "MTP=2 canonical" (§0.3) — settle which is canonical with data.
- **Measurement plan**: (window) qbench with `--mtp-k 2` vs `3` at 1 and 4 concurrent streams, narrative + code; passive afterwards: `[stats]` acceptance per stream in the soak log.
- **Risk**: low; revert = env/arg change.
- **Code or config**: config (`--mtp-k`, `FLASH_MTP_K`).

### R5. PP layer split A/B: `FLASH_PP_LAYERS` 14/17/17 vs auto 16/17/15 vs the proposed 18/16/14 — config
- **Hypothesis**: stage utilization sample says stage 0 is already the busiest (41% vs 27/30) despite having the second-smallest layer count — its front end (embed + n-gram lookup) is extra. Rebalancing should target equal stage time, not equal layers; 18/16/14 likely moves the wrong way.
- **Expected effect**: PP decode step ≈ Σ stage times, so a 40/27/30 → 33/33/34 rebalance is worth up to **~10%** of decode TPS `[UNVERIFIED]`.
- **Measurement plan**: (window) three qbench runs: auto, `18,16,14`, `14,17,17`; compare decode TPS and the `/metrics` per-card utilization pattern. Passive pre-work: a few more utilization samples during the soak.
- **Risk**: low (validated at startup: bad counts are refused, `pp_plan.h:179-197`), but stage VRAM must hold — each added layer moves ~0.5 GB of resident experts; all cards currently ~0.3 GiB free (`[layout] ... 0.31 GiB free`), so any split that moves *residency* up could trip promotion pressure. Watch `FLASH_EC` budget lines.
- **Code or config**: config.

### R6. Prefill/decode interference policy — measure first
- **Hypothesis**: the p50→isolated gap is mostly prefill cut-ins + the prefill expert-cache miss storm (47.5% prefill hit, 16,740 H2D copies at 12.7 GB/s) and archive insertions sharing the stage with decode steps.
- **Expected effect**: unclear without per-step attribution; candidate knobs live in the scheduler/`FLASH_PFB_BIG` space (docs/advanced.md tuning section).
- **Measurement plan**: (passive) bucket `[chat]` decode rates by whether a `[sched]`/archive line falls inside the generation window; (window) qbench with prefill-only vs decode-only vs mixed at fixed concurrency to size the interference before touching knobs.
- **Risk**: medium — scheduler changes alter TTFT; needs maintainer sign-off.
- **Code or config**: TBD by measurement.

### R7. `FLASH_ROUTE` variants — config, low expected
- Default (`FLASH_ROUTE=0`): v5 for m≤8 else v4/route2 (`src/flash/flash.cu:4890-4903`). Batched verify rows are seqs×(k+1)=16 > 8, so batched decode silently runs v4 while solo decode runs v5. `=1` (v4 always) / `=2` (route2) are config-only flips; single-block routing rebuild per row means µs-level differences per layer — plausible **<2%**.
- **Measurement plan**: fold into the R2/R4 qbench window as a third axis. Low priority.

### R8. CPU affinity / load — config, low
- Single NUMA node, no cpuset, 16 CPUs with host load 11–14 (desktop + monitors). Nothing NUMA to fix; a `--cpuset-cpus` reservation for the engine could shave launch-thread jitter but changing it restarts the container (window).
- **Expected effect**: ≈0–2% tail. Do last.

### Explicitly ruled out (with evidence)
- **`FLASH_MOE_DN_1W`**: debug correctness switch (warp-0 deterministic down-proj sum; `src/flash/flash_batch.cuh:535-536`, `flash_kernels.cuh:4856`) — no speed upside, off is correct. Undocumented in advanced.md by design.
- **`QE_P2P=0`**: would move *prefill* from CE (tax 1.01–1.09) to host staging; issue #25 measures that shape losing ~42% of prefill while decode was already host here. Keep P2P on.
- **Raising `FLASH_KV_ARCHIVE_GB` alone**: no host RAM margin (MemAvailable 10.5 GB); must free RAM first (R3).
- **Raising `FLASH_GRAPH_MB`**: graphs never hit the budget (§1.3).
- **Power limit 230 W**: decode draws ≤219 W; cap only bites multi-stream/prefill. Hardware-frozen (PSU), noted not ranked.

---

## 3. NEEDS APPROVAL — active experiments requested

All coexist-possible steps are done; everything left needs either the box's spare cycles (negligible) or a maintenance window. In priority order:

1. **Coexisting probe (no window needed, asking anyway since it touches GPUs ~2 s):** rerun the standalone `probe-src` p2p/host probe on GPUs 01:00.0/41:00.0 while the soak runs, to determine whether the NVLink bridge can still train at all post-reboot. Precedent: the 16:19Z probe ran alongside the soak with `contention 1.000` on all pairs.
2. **Window A (≈30 min): NVLink bring-up test.** Reboot with driver-persistence setup (nvidia-persistenced is not running as a process today, though persistence mode reads Enabled); check `nvidia-smi nvlink -s` and the container's `[box] GPU4 -> GPU5` line on the first soak start after. If links train: follow-up soak restart with `QE_COMM_CACHE=refresh` to get the new tax/probe picture, then decide the per-group decode path (code) question.
3. **Window B (≈1–2 h): comm-path A/B under PP.** qbench matrix `QE_DECODE_COMM ∈ {host(auto), pull, p2p}` × streams {1,4}, fresh cache each run. Produces the numbers PP mode never collects (R2), and directly answers "QE_P2P vs host-staging per pair" beyond the NVLink case.
4. **Window C (≈1 h): MTP k=2 vs k=3** at 1 and 4 streams (R4) — resolves the brief-vs-deployment conflict with data.
5. **Window D (≈1 h): layer split A/B** auto vs `18,16,14` vs `14,17,17` (R5), with `/metrics` stage-utilization snapshots per run.
6. **Code approval (no window until merge): port PR #34** (256 MB slabs + `FLASH_ARCHIVE_PIN_GAP_MS` + `QeWdSlow`) into this branch (`src/flash/flash_capi.cpp:147-165`), plus evaluate `FLASH_KV_RAM_TOKENS=524288` in the same restart to lift MemAvailable out of the 6–16 s/GB band (R3).

Nothing in §2 ships on passive evidence alone; each candidate's measurement plan is the gate.

---

# v2 append (2026-11-20) — PP2×TP3 topology + QE_P2P drift resolution

## 4. R1B (new, ranked between R1 and R2): PP2×TP3 — two stages of three cards

Maintainer theory: `FLASH_PAR=pptp FLASH_PP_MAP=0,1,2|3,4,5` may beat the deployed PP3×TP2 because the engine is tuned for TP3. Verified against code before ranking; the theory survives verification and is one of the two highest-value window experiments.

### 4.1 Code verification of the four leads

1. **TP3 stages are legal, config-only.** `src/flash/pp_plan.h:209` — `constexpr int kMaxGroupTp = 3; // make_plan: 2 or 3 TP ranks (TP4 is a separate item)`; groups >3 are the only rejection (`pp_plan.h:244-246`). Groups come from `FLASH_PP_MAP`, `,` inside a stage, `|` between stages (`pp_plan.h:205-207`, README:371 "stages are tensor-parallel groups of 2-3 cards"). The TP2 default is just `env_int("FLASH_PP_TP", 2)` (`src/flash/flash_pp.cpp:1637`) — TP2 is the *default*, not a ceiling. **No engine change needed**; the campaign launcher hard-codes the PP3×TP2 `MAPA` (launcher snapshot line `## SLOTMAP=... MAPA=0,1|2,3|4,5`), so the launcher needs the map/slotmap passed, not the engine.
2. **TP3 is the tuned regime — mostly confirmed, mechanism slightly different from the brief.** README:19 "Tuned for 3 cards, also runs on 2"; README:174 "3 cards (tuned)". The auto picker allows TP4 only with verified peer access (`src/flash/flash_capi.cpp:2858-2860`: `if (!forced && e->ng > kMaxTp) par = PP;` with `kMaxTp = 4` at `src/flash/flash.h:155`, and `tp_max = 3` for `pp_prefill`); comment at `flash_capi.cpp:2858`: "mode A's TP decode on 2 or 3". The decode-path tuning history is a 3×3090 TP3 box (`src/kernels/comm_rule.h:88-95`: "our 3x3090 ... decode fastest over P2P", the `QE_KV_SPLIT` optimization is documented as "3 cards with P2P only", docs/advanced.md:445). So the *spirit* — engine decode expectations are calibrated at TP ≤ 3, 3-card TP being the blessed width — holds; there is no literal "decode TP cap at 3" beyond `pp_prefill`.
3. **Stage-2 head+MTP moves onto a 3-card stage.** Today: `[layout] worker 4/5 GPU4/5: stage 2 ... layers 33-47 + head + MTP` (container log lines 233-234) on 2 cards, MTP experts resident there (log lines 96-97). Under `0,1,2|3,4,5` the last stage is 3 cards → per-card weight work of head + MTP + sample drops 2/3, and the stage is 24 layers instead of 15+head+MTP.
4. **EC-budget per-card relief — arithmetic checks out.** The device-resident expert budget is dynamic and byte-denominated: "device-resident groups = what fits after everything else" (`src/flash/flash.cu:1013`). A group's per-rank shard is the matrix split across the stage's TP ranks, so TP3 makes each resident slot 2/3 of its TP2 size → **~1.5× resident groups per card at the same MB**. Demand per card is unchanged (24 layers × 1282 groups / 3 ranks ≈ 16 × 1282 / 2 ranks). Current residency runs at 18,847–18,995 / 19,947 cold groups (~95%, effectively full) with the 47.5% prefill-hit-rate / 16,740-copy storm observed (§1.1) → TP3 is the only candidate that attacks that miss storm head-on.

### 4.2 Cost model — why it can win, and what could eat it

Serial single-token decode compute = Σ_stages (L_s / TP_s) × t_layer. Uniform: PP3×TP2 → 48/2 = **24 layer-equivalents**; PP2×TP3 → 48/3 = **16**. The GEMV serial path shrinks by 1/3 **by topology alone**, independent of any transport change — plus one fewer inter-stage hop per decode step (2 vs 3). Model-derived `[UNVERIFIED]`, assumes near-linear TP scaling of the GEMV.

What can erode it (all measurable, none disqualifying):
- 3-rank host-staged LL16 collectives carry ~+50% bytes per layer (3 ranks' words at the same 4.4 GB/s path, §1.2) at 48 layers total — unchanged count, larger fan-out; latency-dominated small messages should dilute this, but decode on this rig *is* on the host path.
- QSA/KV-head split at TP3: the `QE_KV_SPLIT` position split is documented "3 cards **with P2P** only" (docs/advanced.md:445) — on the host path the KV-head layout at 3 ranks is the untrodden corner; the KV pool clamp changes from `stage_nq 4|4|5` to `6|7` (log line 9 arithmetic); bytes/position/rank ≈ 7/3 vs 5/2 → equal-or-smaller per card, but it's new code territory.
- VRAM: per-card weight share is identical (48 layers ÷ 6 cards = 8 layer-equivalents either way); expect `[layout]` ≈ the same 24.1 GB/card + 0.31–0.33 GiB free — verify at window start.

**NVLink asymmetry counter (checked, it is NOT an argument against TP3):** only physical 01:00.0–41:00.0 can host the bridge. With slotmap `3,2,5,4,0,1`, map `0,1,2|3,4,5` puts that pair inside stage {85 x8, 01 x16, 41 x8-NVLink}: the bridge covers 2 of 3 cards of one stage, and a 3-rank all-reduce is only as fast as its slowest leg — with the bridge down (today) TP3 gains nothing from it; with it up, the PCIe x8 leg still gates the stage. Conversely PP2×TP3 gives up nothing vs today's arrangement (the bridge is equally stranded in the current map's stage 2 pair). Read: R1 and R1B are **not additive on the comm side** — don't double-count when combining.

**Expected effect:** between **−5% and +40%** decode TPS; midpoint well above every other candidate. Direction decided only by A/B.

### 4.3 Experiment plan

- **Passive, pre-window (CPU-only, coexists with the soak):** the launcher's GPU-free validator `qfn_pp_plan_unit` (binary on the rig at `/home/cristian/qe-int8-split/archive-pinning-exp-20261119/qfn_pp_plan_unit`) checks the *fixed* TP2×PP3 plan only; a one-line plan-test for `0,1,2|3,4,5` (parse + bounds + stage_nq 6|7) would prove legality and pool sizing without touching a GPU. Needs approval only because it builds/runs code; zero GPU contact.
- **Window E (≈1 h, own window — map change requires a soak restart):** A/B `FLASH_PP_MAP=0,1,2|3,4,5` vs `0,1|2,3|4,5`, everything else frozen (slotmap `3,2,5,4,0,1` keeps the NVLink pair in the last stage either way), same image, `QE_COMM_CACHE=refresh` boot, then qbench decode 1-stream/4-stream + the standard soak identity diff. Capture: `[layout]` stage table + per-card GB, KV pool clamp lines, `[comm]` group lines (3-rank host path must initialize), decode TPS distribution over ≥100 `[chat]` lines per arm, `/metrics` stage-utilization pattern, expert-cache hit/copy rates (the EC-relief claim is directly readable there).
- **Risk:** medium-low. Untested corner = KV/QSA layout at TP3 *on the host decode path* (`QE_KV_SPLIT` is P2P-only) — a wrong clamp shows at pool size-up, i.e., at boot, not mid-serve. Rollback = relaunch with the old map. Launcher currently bakes `MAPA`; pass it through (launcher change, trivial).
- **Code or config:** engine **config-only** (kMaxGroupTp=3 confirms); launcher needs a `QE6_PP_MAP` passthrough; the CPU plan-test is code.

**Ranking update:** R1 (NVLink bring-up) stays first — cheapest to test, orthogonal win for prefill CE bytes. **R1B second**, above R2 (decode-comm A/B): PP2×TP3 changes the compute topology that R2's comm paths ride on; if R1B wins, re-run R2 inside it (3-rank `pull` may then flip the pick). Old §2 numbering otherwise unchanged.

## 5. QE_P2P drift: resolved — deliberate posture, mislabeled header

- Launcher `E:/Proyectos/QEngine-TP2-PP3/campaña-vision/launcher/QEngine-TP2PP3.sh` (and `QEngine-TP2PP3_UPDATED.sh`): line 59/60 `P2PIN=${QE6_P2P:-0}`; the export block line 77-79 (UPDATED: 77-78): `if [ "$P2PIN" = 1 ]; then COMMENV=(-e QE_P2P=1 -e FLASH_COMM=p2p); ... else COMMENV=(-e FLASH_COMM=auto); fi`. **`QE_P2P` is deliberately never exported at the default** — `QE6_P2P` is a launcher tri-state (1 = force P2P per stage, 0 = stock auto), documented at header lines 21-22: "QE6_P2P=1 opt-in fuerza P2P por par; default: transporte auto (P2P si todos los pares pasan; decode auto mide)".
- The `snapshot.log` header `## ... P2P=0 LAYERS=auto` prints the **launcher flag** (`P2P=$P2PIN`, line 202/208), not an engine env value. The brief's "QE_P2P=0 posture" is this label read literally. `docker inspect` agrees with the launcher's intent: no `QE_P2P` key, `FLASH_COMM=auto` → engine auto posture, which chose CE-prefill + host-decode from measured tax (v1 §0.2). **Verdict: not export failure, not drift — mislabeled header.** Suggested one-liner: print `TRANSPORTE=auto|p2p-forzado` instead of `P2P=$P2PIN`.
- Two side-facts from the launcher, relevant elsewhere: (a) its hardware map (line 36/37) already documents `01 <-> 41 NVLink NV4 4 links x 14 GB/s, P2P+atomicos — PAR PUENTEADO` with `[box]` bridge measurement at `card_probe.cu:249-306` — the bridge being down since the 18:23Z reboot is a state change, not a hardware unknown; (b) line 57/58 comments size the RAM gate to "192 G del upgrade" while the host today reports `MemTotal` 125.6 GiB (v1 §0.1) — the launch gate (`QE6_MINFREE=112`) still passed at boot (118 free in snapshot.log), so nothing was violated, but the RAM discrepancy from §0.1 is *believed* by tooling to be 192 GB and remains unresolved `[UNVERIFIED]`.

## 6. NEEDS APPROVAL — updated list

Add to §3:

7. **Window E: PP2×TP3 vs PP3×TP2 A/B** (§4.3) — one soak restart per arm, qbench + `[layout]`/`[comm]`/expert-cache capture. Highest expected upside of all window items.
8. **CPU-only plan check** for `FLASH_PP_MAP=0,1,2|3,4,5` (extend `qfn_pp_plan_unit`, run on the rig CPU) — no GPU, no container touched, can run any time.

---

# v3 status re-pin (2026-12-12) — what is dormant vs actionable on the 3-card box

Nothing was executed from §3/§6: the soak stopped cleanly 2026-11-20T09:50:52Z (15 min after the v2 append) and the rig lost three GPUs. Re-measured today (ssh, read-only): `nvidia-smi` → 3× RTX 3090 (230 W caps); host `/proc/meminfo` → `MemTotal 230745748 kB` (220.1 GiB — the missing RAM from §0.1 was added, not found), `MemAvailable 71518328 kB` (≈68 GiB); live workload `qengine-qfn-int4-tp3-220-vision-ctx1048576` (INT4 Q6, TP3, FLASH_PAR=tp, vision, ctx 1M) — someone's live container, do not touch. Migration policy for the stack: `MIGRATION-2.1.md` (this worktree, 2026-12-11).

| Cand. | Status on today's box |
|---|---|
| R1 NVLink bring-up | **Dormant** — partner `41:00.0` physically gone; evidence (52.53 GB/s @16:19Z pre-reboot) kept for the 6-card revival |
| R1B PP2×TP3 (Window E) | **Dormant** — needs 6 cards; §4 analysis stands as the runbook, unrun |
| R5 layer split | **Dormant** — PP-only |
| R3 archive/pinning margin | **Zombie** — 68 GiB available is far above the 6–16 s/GB band (was 10.5 GB); PR #34 port dropped per `MIGRATION-2.1.md` Q4 (2.1.0 ships the replacement design). The 12 GB archive cap itself was sized for the old 125 GiB box — on a future INT8 deployment revisit it (and `FLASH_KV_RAM_TOKENS`) against the new RAM: the 275 `archive full` / 109-lost-conversations waste is now cheap to fix. |
| R2 decode-comm paths (`pull` never timed) | **Actionable** — transport-level, not map-level; today's stock 1.3.6 TP3 auto *does* calibrate (only `pp` skips it, `comm_probe.cuh:405`), so the untested corner is `QE_DECODE_COMM=pull/p2p` vs auto on real qbench legs. Note: applies to whatever model the user chooses; all Nov numbers were INT8. |
| R4 MTP k A/B, R6 prefill/decode interference | **Actionable but re-based** — the Nov numbers belong to the INT8 soak (stopped); re-measure baseline on the current INT4 Q6 before flipping knobs |
| R7 FLASH_ROUTE, R8 CPU affinity | Low, unchanged |

**Revival checklist if the three cards come back** (all still open from Nov): (1) Window E first (R1B, biggest modelled delta), (2) coexisting p2p probe on 01/41 + reboot-window link training (R1), (3) comm-path A/B inside the winning map (R2), (4) archive/RAM budget re-sizing against 220 GiB (R3), (5) MTP/layer-split A/B (R4/R5). §1's bottleneck decomposition is methodology, not law — its numbers are historical to the 6-card INT8 soak.

