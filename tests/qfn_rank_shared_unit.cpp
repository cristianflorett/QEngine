// CPU-only contract test for rank-indexed __shared__ arrays in the Flash-Next kernels (incident: the first
// speculative decode step at 6 ranks died with "kernel k_qsa_comb2: an illegal memory access" in k_qsa_comb2_ll -
// its `__shared__ float pr[4][HD + 2 + 6]` held the peers' records but both combine loops index pr[g] for
// g < p.ngpu, so ngpu >= 5 wrote past the array (ngpu = 5 too: g = 4 was already out; the served pptp line has
// 3 ranks and never passed g = 2, and the TP5 GPU fixture never ran the path). Three messengers, one site:
// GRAPH=1 reported the sticky error at Worker::forward_mtp's sync, GRAPH=0 + FLASH_KCHK at the launch check.
// v2.5.0 fixed the site upstream (issue #157: every per-rank array of the exchange kernels is sized by
// kXchgRanks, never by a literal, static_assert'd kXchgRanks >= kMaxTp); the fork raises kMaxTp to 6, so the
// five/six-rank paths run. The contract this test pins for 5..6 ranks:
//   1. k_qsa_comb2_ll keeps pr sized by a rank constant (kXchgRanks upstream or kMaxTp) and never a literal;
//   2. no kernel that loops `g < p.ngpu` over its rows may index a __shared__ array declared with a
//      first-dimension literal of 2..5 by [g] (rank-indexed shared fixed below kMaxTp = the same bug, in any
//      kernel of src/models/qfn/kernels/).
// Known shapes the scan must NOT flag: struct fields sized by kMaxTp / kXchgRanks (Xchg.recv, QllSend.xd),
// local row pointers (`float* pb` ... pb[g]), symbolic sizes (shg[NGRP], ys[4] of k_hcd_fz whose g is a lane
// group and whose FzAr is gated at 2 ranks: it is not indexed [g] at all), and device helpers below a kernel
// (ps[g] of the k_qsa_rowt/rowp helpers take a `__half (*ps)[8 + 2]` parameter - the kernels that call them
// have no g < p.ngpu loop).
//   g++ -std=c++20 -O2 -DQE_SRC_DIR='"src"' tests/qfn_rank_shared_unit.cpp -o /tmp/rsu && /tmp/rsu
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int fails = 0;

static std::string slurp(const std::string& path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "FAIL cannot read %s (built without QE_SRC_DIR? run from the repo root)\n", path.c_str()); fails++; return ""; }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
static size_t findn(const std::string& s, const std::string& sub, size_t from = 0) { return s.find(sub, from); }

// rank-indexed shared literals of one kernel body: __shared__ declarations whose first dimension is the literal
// 2..5 and whose name is later indexed [g] inside the same body. Any declarator on the line counts (wm[4][16],
// wl[4][16] are both checked); the incident's pr[4] + pr[g] is exactly what it must catch.
static void sweep_body(const std::string& src, size_t beg, size_t end, const std::string& kname) {
    const std::string body = src.substr(beg, end - beg);
    if (body.find("g < p.ngpu") == std::string::npos) return;
    size_t r = 0;
    while ((r = body.find("__shared__", r)) != std::string::npos) {
        const size_t q = body.find('\n', r);
        for (size_t i = r; i + 2 < q; i++) {
            const char c = body[i];
            if (!(c == '_' || isalpha((unsigned char)c))) continue;
            size_t j = i;
            while (j < q && (body[j] == '_' || isalnum((unsigned char)body[j]))) j++;
            const std::string name = body.substr(i, j - i);
            i = j - 1;
            if (j + 1 >= q || body[j] != '[' || body[j + 1] < '2' || body[j + 1] > '5') continue;
            if (j + 2 < q && isdigit((unsigned char)body[j + 2])) continue;  // a literal >= 10 is not fixed below kMaxTp
            if (body.find(name + "[g]") != std::string::npos) {
                fprintf(stderr, "FAIL kernel %s: __shared__ %s[%c] is indexed [g] inside a g < p.ngpu loop - rank-"
                                "indexed shared fixed below kMaxTp (k_qsa_comb2_ll's pr[4] pattern): size it to "
                                "kXchgRanks\n", kname.c_str(), name.c_str(), body[j + 1]);
                fails++;
            }
        }
        r = q == std::string::npos ? body.size() : q;
    }
}

int main() {
#ifdef QE_SRC_DIR
    const std::string root = QE_SRC_DIR;
#else
    const std::string root = "src";
#endif
    // every kernel file of the engine (2.5.0 layout: src/models/qfn/kernels/<role>.cuh)
    const char* files[] = {"/models/qfn/kernels/attention_dn.cuh", "/models/qfn/kernels/attention_indexer.cuh",
                           "/models/qfn/kernels/attention_qsa.cuh", "/models/qfn/kernels/attention_qsa_dec.cuh",
                           "/models/qfn/kernels/attention_qsa_prefill.cuh", "/models/qfn/kernels/attention_rope.cuh",
                           "/models/qfn/kernels/drafter_lookup.cuh", "/models/qfn/kernels/drafter_verify.cuh",
                           "/models/qfn/kernels/exchange.cuh", "/models/qfn/kernels/exchange_h16.cuh",
                           "/models/qfn/kernels/hc.cuh", "/models/qfn/kernels/hc_prefill.cuh",
                           "/models/qfn/kernels/kv_stream.cuh", "/models/qfn/kernels/moe.cuh",
                           "/models/qfn/kernels/moe_prefill.cuh", "/models/qfn/kernels/moe_prefill_quant.cuh",
                           "/models/qfn/kernels/prefill_gemm.cuh", "/models/qfn/kernels/prefill_quant.cuh",
                           "/models/qfn/kernels/router.cuh", "/models/qfn/prefill_batch.cuh",
                           "/models/qfn/step_layer.cuh"};
    for (const char* f : files) {
        const std::string src = slurp(root + f);
        if (src.empty()) continue;
        std::vector<size_t> starts;
        for (size_t p = 0; (p = findn(src, "__global__", p)) != std::string::npos; p += 5) starts.push_back(p);
        for (size_t k = 0; k < starts.size(); k++) {
            const size_t beg = starts[k], end = k + 1 < starts.size() ? starts[k + 1] : src.size();
            size_t sp = src.find_first_not_of(" \t\n", beg + 10);
            size_t se = sp == std::string::npos ? beg : sp;
            while (se < src.size() && src[se] != '(' && src[se] != '\n' && se - sp < 120) se++;
            std::string kname = src.substr(sp, se - sp);
            size_t id = kname.find_last_of(" \t");
            if (id != std::string::npos) kname = kname.substr(id + 1);
            sweep_body(src, beg, end, kname);
        }
        // marker (only the file that owns the kernel): the fixed kernel keeps its rank-sized first dimension and
        // never regresses to a literal (2.5.0: kXchgRanks, issue #157; the kMaxTp spelling is equally fine)
        if (std::string(f).find("exchange.cuh") == std::string::npos || std::string(f).find("exchange_h16") != std::string::npos) continue;
        const size_t kb = src.find("k_qsa_comb2_ll(");
        if (kb == std::string::npos) { fprintf(stderr, "FAIL k_qsa_comb2_ll is gone from %s\n", f); fails++; continue; }
        size_t ke = src.find("__global__", kb);
        const std::string kbody = src.substr(kb, (ke == std::string::npos ? src.size() : ke) - kb);
        if (kbody.find("pr[kXchgRanks][") == std::string::npos && kbody.find("pr[kMaxTp][") == std::string::npos) {
            fprintf(stderr, "FAIL k_qsa_comb2_ll: pr is not sized by a rank constant - with ngpu >= 5 the combine "
                            "loops write pr[4]/pr[5] past a literal pr[4] (illegal memory access in the first draft "
                            "qsa; 2.5.0 sizes it by kXchgRanks)\n");
            fails++;
        }
        if (kbody.find("pr[4][") != std::string::npos) {
            fprintf(stderr, "FAIL k_qsa_comb2_ll: a literal pr[4] declaration is back\n");
            fails++;
        }
    }
    if (fails) { fprintf(stderr, "QFN-RANK-SHARED: FAIL (%d checks failed)\n", fails); return 1; }
    fprintf(stderr, "QFN-RANK-SHARED: ok\n");
    return 0;
}
