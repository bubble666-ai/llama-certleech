/*
 * Phase 35B Direct-Logits Exact Per-Document NLL Evaluator for standalone llama-certleech.
 * Zero HTTP server, zero tokenizer drift, exact double-precision log-sum-exp over raw float32 logits,
 * strict per-document KV cache reset (`llama_memory_clear`), and PLE pinned to CPU RAM.
 *
 * Input JSONL line format: {"id": "doc_0", "tokens": [123, 456, ...]}
 * Output JSONL line format: {"id": "doc_0", "n_pred_tokens": N, "sum_nll": ..., "nll": ...}
 */
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static bool parse_doc_line(const std::string & line, std::string & id_out, std::vector<llama_token> & toks_out) {
    id_out.clear();
    toks_out.clear();
    auto p_id = line.find("\"id\"");
    if (p_id == std::string::npos) return false;
    auto q1 = line.find('"', line.find(':', p_id) + 1);
    auto q2 = line.find('"', q1 + 1);
    if (q1 == std::string::npos || q2 == std::string::npos) return false;
    id_out = line.substr(q1 + 1, q2 - q1 - 1);

    auto p_tk = line.find("\"tokens\"");
    if (p_tk == std::string::npos) return false;
    auto b1 = line.find('[', p_tk);
    auto b2 = line.find(']', b1);
    if (b1 == std::string::npos || b2 == std::string::npos) return false;

    const char * s = line.c_str() + b1 + 1;
    const char * end = line.c_str() + b2;
    while (s < end) {
        while (s < end && (*s == ' ' || *s == ',' || *s == '\t')) ++s;
        if (s >= end) break;
        char * nxt = nullptr;
        long v = std::strtol(s, &nxt, 10);
        if (nxt == s) break;
        toks_out.push_back((llama_token)v);
        s = nxt;
    }
    return !toks_out.empty();
}

static long read_vmhwm_kib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) return kb;
        }
    }
    return -1;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <model.gguf> <docs_tokens.jsonl> <out_nll.jsonl> [--ot-token-embd] [--n-ctx 4096]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * in_path    = argv[2];
    const char * out_path   = argv[3];
    bool ot_token_embd = false;
    int n_ctx = 4096;
    for (int i = 4; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ot-token-embd") == 0) ot_token_embd = true;
        else if (std::strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;

    std::vector<llama_model_tensor_buft_override> overrides;
    overrides.push_back({"per_layer_token_embd", ggml_backend_cpu_buffer_type()});
    if (ot_token_embd) {
        overrides.push_back({"token_embd\\.weight", ggml_backend_cpu_buffer_type()});
    }
    overrides.push_back({nullptr, nullptr});
    mparams.tensor_buft_overrides = overrides.data();

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "ERROR: Failed to load model %s\n", model_path);
        return 2;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = (uint32_t)n_ctx;
    cparams.n_batch   = 512;
    cparams.n_ubatch  = 512;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.embeddings = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "ERROR: Failed to init context\n");
        llama_model_free(model);
        return 3;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "[EVAL_NLL] Loaded model | n_vocab=%d | n_ctx=%d | ot_token_embd=%d\n",
            n_vocab, n_ctx, (int)ot_token_embd);

    std::ifstream fin(in_path);
    std::ofstream fout(out_path);
    if (!fin || !fout) {
        fprintf(stderr, "ERROR: Failed to open input/output files\n");
        return 4;
    }

    const int chunk_sz = 512;
    llama_batch batch = llama_batch_init(chunk_sz, 0, 1);

    std::string line;
    int n_docs = 0;
    long long grand_pred = 0;
    double grand_sum_nll = 0.0;

    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::string doc_id;
        std::vector<llama_token> toks;
        if (!parse_doc_line(line, doc_id, toks) || toks.size() < 2) continue;
        if ((int)toks.size() > n_ctx) {
            fprintf(stderr, "ERROR: doc %s length %zu > n_ctx %d\n", doc_id.c_str(), toks.size(), n_ctx);
            return 5;
        }

        // Strict per-document KV / recurrent state reset!
        llama_memory_clear(llama_get_memory(ctx), true);

        const int L = (int)toks.size();
        const int n_pred = L - 1;
        double doc_sum_nll = 0.0;

        for (int pos0 = 0; pos0 < n_pred; pos0 += chunk_sz) {
            int cur_n = std::min(chunk_sz, n_pred - pos0);
            batch.n_tokens = cur_n;
            for (int j = 0; j < cur_n; ++j) {
                batch.token[j]     = toks[pos0 + j];
                batch.pos[j]       = pos0 + j;
                batch.n_seq_id[j]  = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j]    = 1;  // request logits for EVERY position
            }
            int rc = llama_decode(ctx, batch);
            if (rc != 0) {
                fprintf(stderr, "ERROR: llama_decode failed rc=%d on doc %s pos0=%d\n", rc, doc_id.c_str(), pos0);
                return 6;
            }
            for (int j = 0; j < cur_n; ++j) {
                const float * logits = llama_get_logits_ith(ctx, j);
                if (!logits) {
                    fprintf(stderr, "ERROR: null logits at doc %s j=%d\n", doc_id.c_str(), j);
                    return 7;
                }
                const int target = (int)toks[pos0 + j + 1];
                if (target < 0 || target >= n_vocab) {
                    fprintf(stderr, "ERROR: target token %d out of range [0, %d)\n", target, n_vocab);
                    return 8;
                }
                double max_l = -1e300;
                for (int v = 0; v < n_vocab; ++v) {
                    if ((double)logits[v] > max_l) max_l = (double)logits[v];
                }
                double sum_exp = 0.0;
                for (int v = 0; v < n_vocab; ++v) {
                    sum_exp += std::exp((double)logits[v] - max_l);
                }
                double nll_j = -((double)logits[target] - max_l - std::log(sum_exp));
                doc_sum_nll += nll_j;
            }
        }

        double doc_nll = doc_sum_nll / (double)n_pred;
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "{\"id\": \"%s\", \"n_pred_tokens\": %d, \"sum_nll\": %.10f, \"nll\": %.10f}\n",
                      doc_id.c_str(), n_pred, doc_sum_nll, doc_nll);
        fout << buf;
        fout.flush();

        n_docs++;
        grand_pred += n_pred;
        grand_sum_nll += doc_sum_nll;
        if (n_docs % 16 == 0) {
            fprintf(stderr, "[EVAL_NLL] %d docs done | running weighted_nll=%.6f (PPL=%.4f)\n",
                    n_docs, grand_sum_nll / (double)grand_pred, std::exp(grand_sum_nll / (double)grand_pred));
        }
    }

    long vmhwm_kb = read_vmhwm_kib();
    double wnll = grand_pred > 0 ? (grand_sum_nll / (double)grand_pred) : 0.0;
    fprintf(stderr, "[EVAL_NLL DONE] docs=%d pred_tokens=%lld weighted_nll=%.6f ppl=%.4f VmHWM_MiB=%.1f\n",
            n_docs, grand_pred, wnll, std::exp(wnll), vmhwm_kb / 1024.0);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
