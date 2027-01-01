/* Optional exports of a core DLL, beside eng_core.h (version 1, unchanged). The host looks them up by name.
   Used only when eng_probe(engine, "tools") answers {"format":"nemochonk"}: the host then writes the whole
   prompt itself, for every conversation, and reads the tool calls. */
#ifndef ENG_SEGMENTS_H
#define ENG_SEGMENTS_H
#include "eng_core.h"
#ifdef __cplusplus
extern "C" {
#endif

enum { ENG_TEXT_CONTROL = 2 }; /* beside ENG_TEXT_REASONING = 0 and ENG_TEXT_CONTENT = 1 */

/* control 1: `text` is the exact spelling of one special token, else ENG_E_INVALID.
   control 0: ordinary text, in which no special token is ever recognised. */
typedef struct {
    eng_str text;
    uint32_t control;
    uint32_t reserved; /* 0 */
} eng_segment;

/* Same as eng_generate, but the prompt is `segments`, in order, start token included, nothing added.
   request->messages is NULL, message_count 0 and reasoning_effort 0.
   Output: text between [THINK] and [/THINK] as REASONING, the rest as CONTENT. [TOOL_CALLS] and [ARGS]
   written by the model come alone, as CONTROL. Other special tokens stay hidden. */
ENG_API int32_t eng_generate_segments(eng_engine* engine, const eng_request* request, const eng_segment* segments,
                                      size_t segment_count, eng_text_fn text, void* user, eng_finish* finish,
                                      char* error, size_t error_size);

/* See docs/contracts/MOTEURS.md. */
ENG_API size_t eng_probe(eng_engine* engine, const char* name, char* buffer, size_t size);

#ifdef __cplusplus
}
#endif
#endif
