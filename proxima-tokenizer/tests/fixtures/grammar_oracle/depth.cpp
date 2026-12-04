// Constrained greedy decode through llama.cpp b11671's own grammar code; reports the stack depth the output needed.
#include "llama.h"
#include "llama-grammar.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: depth model.gguf grammar.gbnf n_predict prompt\n"); return 2; }
    std::ifstream in(argv[2]); std::stringstream ss; ss << in.rdbuf();
    const std::string grammar_text = ss.str();
    const int n_predict = atoi(argv[3]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = 2048;
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_chat_message msg = {"user", argv[4]};
    std::vector<char> buf(8192);
    const char * tmpl = llama_model_chat_template(model, nullptr);
    int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), buf.size());
    std::string prompt(buf.data(), n);
    std::vector<llama_token> toks(prompt.size() + 16);
    int nt = llama_tokenize(vocab, prompt.c_str(), prompt.size(), toks.data(), toks.size(), true, true);
    toks.resize(nt);
    llama_grammar * grammar = llama_grammar_init_impl(vocab, grammar_text.c_str(), "root", false, nullptr, 0, nullptr, 0);
    if (!grammar) { fprintf(stderr, "grammar rejected\n"); return 1; }
    size_t max_stack = 0, max_of_min = 0; int steps = 0; std::string out;
    llama_batch batch = llama_batch_get_one(toks.data(), toks.size());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (; steps < n_predict; ++steps) {
        if (llama_decode(ctx, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
        float * logits = llama_get_logits_ith(ctx, -1);
        std::vector<llama_token_data> cand(n_vocab);
        for (int t = 0; t < n_vocab; ++t) cand[t] = {t, logits[t], 0.0f};
        llama_token_data_array arr = {cand.data(), cand.size(), -1, false};
        llama_grammar_apply_impl(*grammar, &arr);
        llama_token best = -1; float bl = -1e30f;
        for (size_t i = 0; i < arr.size; ++i) if (arr.data[i].logit > bl) { bl = arr.data[i].logit; best = arr.data[i].id; }
        if (best < 0 || bl == -INFINITY) break;
        if (llama_vocab_is_eog(vocab, best)) { out += "<eog>"; break; }
        llama_grammar_accept_impl(*grammar, best);
        char piece[256]; int pn = llama_token_to_piece(vocab, best, piece, sizeof piece, 0, true);
        out.append(piece, pn > 0 ? pn : 0);
        size_t mx = 0, mn = (size_t)-1;
        for (const auto & st : grammar->stacks) { mx = std::max(mx, st.size()); mn = std::min(mn, st.size()); }
        if (!grammar->stacks.empty()) { max_stack = std::max(max_stack, mx); max_of_min = std::max(max_of_min, mn); }
        batch = llama_batch_get_one(&best, 1);
    }
    printf("steps=%d max_stack=%zu max_of_min_stack=%zu\nOUTPUT:%s\n", steps, max_stack, max_of_min, out.c_str());
    return 0;
}
