# UPSTREAM — INT8 prefill down dequantizes W8 records as NF4 in slot/win mode (non-QE_Q35)

Read-only, evidence at `ea4c03e` (`vision/pptp-int8-v2`; engine files identical to
`origin/main b6e103c`). Status: **BUG**, not a contract doubt — the production boot log shows
the affected path is live. Resolution on `vision/pptp-int8-v2`: fixed in `a35403d4` (gate extended to
`defined(QE_Q35) || defined(QE_FLASH_WF)` at `flash.cu:8820`, INT8 label in the warning, centinela
`tests/qfn_int8_slot_down_unit.cpp`); the upstream question below still stands for `origin/main`.

---

## Draft issue (for bpx03/QEngine)

**Title:** INT8 prefill MoE down runs `k_moe_dn_q` (NF4 dequant) in slot/win mode on
QE_FLASH_WF builds; the record route is QE_Q35-only

**Body:**

On a QE_FLASH_WF (non-QE_Q35) INT8 build, the prefill down loses the INT8 record route when
it takes the slot/win path. In `Worker::moe()` the dispatch is `if (slot || win) { ... } else
{ ... }` (`flash.cu:8781`, `flash.cu:8840`). The block that routes `L.wf != 0` to
`k_moe_dn_q2<2,{1,4,5}>` (the only slot down with a W8 record path) is compiled only under
`QE_Q35` (`flash.cu:8820-8831`). A QE_FLASH_WF build falls to the `k_moe_dn_q` chain
(`flash.cu:8832-8836`); with the launcher defaults (`FLASH_MOE_DQT=2`, `FLASH_MOE_DN_PK=1`,
`FLASH_MOE_DN2` default 0 outside QE_Q35 — `flash.cu:8809,8812,8818`) it selects
`k_moe_dn_q<2,true,3>` (`flash.cu:8835`). `k_moe_dn_q` never reads `job_s8`: `dn_q_job`
dequantizes `dq` through the NF4 nibbles and reads `ds` as half (`flash_pfq.cuh:539-557`).

The jobs are INT8 records: `g_grp_bytes = g_int8() ? ExpertLayout<8>::bytes : ...`
(`flash.h:680`, == 998400, `flash.h:441`), so `grp_job` sets bit0 of `gq` for every group,
shared expert included (`flash.h:525-532`); prefill jobs are built with the same `grp_job`
(`flash_kernels.cuh:8585`). The record route lives only in the non-slot else branch,
`k_moe_dn_pf<2,1>` (`flash.cu:8842`; W8 path `flash_kernels.cuh:8756`), reached when
`slot`/`win` are false. Because `slot`/`win` depend only on `!detpart_` + `moe_slots_` +
batch size (`flash.cu:8688,8695`) and `detpart_` is allocated only under
`FLASH_DETERMINISTIC=1` (`flash.cu:3829`), an INT8 prefill that does not set that flag
enters slot/win and takes the NF4 path.

Boot evidence (Qwen3.8-Flash-Next INT8, `libqflash.so`, no `FLASH_DETERMINISTIC`):
`[flash] MoE down in slot windows: 4096 rows x 11 slots over 22528 slot rows`. The down
is dequantizing W8 records through the NF4 path.

**Question for the maintainer:** should the `L.wf != 0` down gate at `flash.cu:8820` be
extended to `QE_FLASH_WF` (or should INT8 prefill be forced off slot/win), so the record
route is reached on non-Q35 INT8 builds?

*(~230 words)*

---

## Answers

### (1) Which kernel runs the slot/win down — exact structure 8781-8848

`if (slot || win) {` at `flash.cu:8781`; the matching `} else {` at `flash.cu:8840`. The
win branch is inside the `if (slot||win)` true-branch (its log print is at `8783-8789`). The
QE_Q35 record dispatch (`if (L.wf != 0) k_moe_dn_q2<2,{1,4,5}>`) is bracketed by
`#ifdef QE_Q35` / `} else` / `#endif` (`8820-8831`) and is **absent** in a QE_FLASH_WF build.
The following chain is therefore the QE_FLASH_WF path:

- `8832 dtt==1 && dpk` → false (dtt=2)
- `8833 dtt==1` → false
- `8834 dpk && dn2` → false (dn2=0, the non-Q35 default `8818`)
- `8835 dpk` → **true → `k_moe_dn_q<2,true,3>`** (dn_q_job, NF4 dequant, no `job_s8`)
- `8836` not reached

`k_moe_dn_pf<2,1>` (the record route) sits in the `} else {` of `8840`, i.e. only when
`slot` and `win` are both false. So the win mode cannot reach it. Verdict: win → `8835`.

### (2) Does the INT8 shared expert arrive as a W8 record with bit0, or as NF4/BF16?

W8 record, bit0 set — for routed **and** shared experts.

- The loader stores the shared expert from its own INT8 gate/up/down tensors and reassembles
  it into a normal group record (`flash.cu:2461-2477`), and it is gathered like any INT8
  group because the `sh8` exclusion is false in a non-QE_Q35 build (`sh8` is a `QE_Q35`-only
  `bool`, `flash.cu:2394,2405`; gather loop `flash.cu:2513-2515` runs over `(NE+1)*NGRP`).
- `g_grp_bytes = g_int8() ? ExpertLayout<8>::bytes : GRP_BYTES4` (`flash.h:680`) and
  `ExpertLayout<8>::bytes == 998400` (`flash.h:441`), so `grp_job`'s INT8 branch
  (`flash.h:525-532`) ORs bit0 into `gq` for every group; `k_jobs_pf` builds the prefill
  jobs with `grp_job` (`flash_kernels.cuh:8585`), so the records carry bit0.
- The `CHECK` at `flash.cu:2348` ("a BF16 shared expert ... needs NF4/kf/INT6") is inside
  `nf4_layer_format`, itself inside `#ifdef QE_Q35` (`flash.cu:2264`); in our non-Q35 boot
  that function is not compiled, so the `CHECK` cannot fire. Its silence tells us nothing
  about our format; `sh8` (a BF16 shared expert quantized to INT8 at load) is a Q35-only
  concept and does not apply to our native INT8 checkpoint.
- Corroboration: the gate-up side already depends on `job_s8` for INT8 — `k_moe_gu_q<...,1>`
  takes the W8 route only when `job_s8<1>(gq)` is true (`flash_pfq.cuh:482-483`), and that
  path works in production. If bit0 were absent, gate-up would also be NF4 and the model
  would be far more broken than "noise". So bit0 is set.

### (3) Verdict

**SI.** With the container's env (no `FLASH_DETERMINISTIC`/`FLASH_MOE_*`), INT8 prefill runs
in slot/win mode (the boot log is the evidence) and its down executes `k_moe_dn_q<2,true,3>`,
which dequantizes the bit0-tagged W8 down records through the NF4 nibble path — the weights
are int8 decoded as NF4 codes, and the bf16 group scales are read as fp16.

Sign: **systematic wrong output (salidas peores), not just nondeterminism.** The gate/up is
correct (INT8); only the down weights are decoded with the wrong quantizer, so every token's
MoE down (routed + shared) is numerically wrong and feeds a wrong value into the residual —
degraded/incoherent generation, reproducible within a batch but incorrect. The log's
"not batch-invariant" caveat is a separate, milder concern; the quantizer mismatch is the
real bug. Magnitude on end-to-end quality could not be measured (no GPU run allowed).

This is a bug in both this branch and `origin/main` (same dispatch, same QE_FLASH_WF build,
same default env). It is masked only when `FLASH_DETERMINISTIC=1` is set, which forces
`detpart_` non-null and pushes the down to the correct `k_moe_dn_pf<2,1>`.

---

## Correction to REBASE-240-REPORT.md:95

REBASE-240-REPORT.md:95 says the served model uses `libqflash_q35.so`
(`server/model_profile.py:125,160`). Wrong. `libqflash_q35.so` is the Qwen4-35B-A3B profile
default only (`Q35_DEFAULTS`, `model_profile.py:125`, selected when
`model_type.startswith("qwen4_moe")`, `model_profile.py:158`). Our Qwen3.8-Flash-Next
(`model_type` startswith `qwen4_exp` → family `qwen38-flash-next`) uses the family default
`build/libqflash.so` (`model_profile.py:114-115`), matching `/proc/*/maps` and the artifact
hashes in `VISION-PP2TP3-REPORT.md:8,46`. The served engine is the QE_FLASH_WF build, so the
non-QE_Q35 dispatch above is the one running in production. This also strengthens the bug
report: the production lib is exactly the build where the slot/win down lacks the record
route.
