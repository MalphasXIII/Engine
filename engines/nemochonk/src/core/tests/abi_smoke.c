#include "eng_core.h"
#include <string.h>

struct output { size_t bytes; char data[32]; };
static int32_t emit(void* user, int32_t kind, const char* text, size_t count) {
    struct output* out = (struct output*)user;
    if (kind != ENG_TEXT_CONTENT || count > sizeof(out->data) - out->bytes) return 1;
    memcpy(out->data + out->bytes, text, count);
    out->bytes += count;
    return 0;
}
static int32_t cancel_load(void* user, uint64_t done, uint64_t total) {
    (void)user; (void)done; (void)total;
    return 1;
}
int main(void) {
    char error[64] = {0};
    eng_options options = {0};
    eng_engine* engine = NULL;
    eng_message message = {0};
    eng_request request = {0};
    eng_finish finish = {0};
    eng_metrics metrics = {0};
    struct output out = {0};
    options.struct_size = (uint32_t)sizeof(options);
    options.default_mode = ENG_MODE_EXACT;
    options.model.data = "fixture";
    options.model.size = 7;
    if (eng_abi_version() != ENG_ABI_VERSION) return 1;
    if (eng_create(&options, cancel_load, NULL, &engine, error, sizeof(error)) != ENG_E_CANCELLED || engine) return 2;
    if (eng_create(&options, NULL, NULL, &engine, error, sizeof(error)) != ENG_OK || !engine) return 3;
    message.role = ENG_ROLE_USER;
    message.content.data = "test";
    message.content.size = 4;
    request.struct_size = (uint32_t)sizeof(request);
    request.messages = &message;
    request.message_count = 1;
    request.top_p = 1.0f;
    request.max_tokens = 10;
    finish.struct_size = (uint32_t)sizeof(finish);
    if (eng_generate(engine, &request, emit, &out, &finish, error, sizeof(error)) != ENG_OK) return 4;
    if (out.bytes != 4 || memcmp(out.data, "\xc3\xa9\xc3\xa9", 4) != 0 || finish.completion_tokens != 2) return 5;
    message.content.data = "too long";
    message.content.size = 8;
    if (eng_generate(engine, &request, emit, &out, &finish, error, sizeof(error)) != ENG_E_CONTEXT ||
        finish.prompt_tokens != 16 || finish.context_max != 16) return 6;
    message.content.data = "\xff";
    message.content.size = 1;
    if (eng_generate(engine, &request, emit, &out, &finish, error, 2) != ENG_E_INVALID || error[1] != '\0') return 7;
    metrics.struct_size = (uint32_t)sizeof(metrics);
    if (eng_get_metrics(engine, &metrics) != ENG_OK || metrics.ram_total != 1234) return 8;
    if (eng_model_id(engine, error, sizeof(error)) != 10) return 9;
    eng_destroy(engine);
    return 0;
}
