#include "llama-grammar.h"
#include <cstdio>
#include <string>
// usage: harness <grammar-text>; prints rule count or REJECT
int main(int argc, char ** argv) {
    llama_grammar_parser parser;
    bool ok = parser.parse(argv[1]);
    printf("%s rules=%zu\n", ok ? "ACCEPT" : "REJECT", parser.rules.size());
    if (ok) parser.print(stdout);
    return 0;
}
