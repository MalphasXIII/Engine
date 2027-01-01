#ifndef ENG_CORE_H
#define ENG_CORE_H
#include <stddef.h>
#include <stdint.h>

#if defined(ENG_CORE_BUILD)
#define ENG_API __declspec(dllexport)
#else
#define ENG_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* All strings are UTF-8 with an explicit length and may contain any byte except NUL.
   struct_size is set by the caller to sizeof the structure. */
#define ENG_ABI_VERSION 1u
#define ENG_U64_UNKNOWN UINT64_MAX     /* not measured; an unknown double is NaN */

typedef struct eng_engine eng_engine;
typedef struct { const char* data; size_t size; } eng_str;

enum { ENG_MODE_DEFAULT = 0, ENG_MODE_EXACT = 1, ENG_MODE_PERFORMANCE = 2, ENG_MODE_APPROX = 3 };
enum { ENG_STATE_LOADING = 0, ENG_STATE_IDLE = 1, ENG_STATE_PREFILL = 2, ENG_STATE_DECODE = 3, ENG_STATE_ERROR = 4 };
enum { ENG_ROLE_SYSTEM = 0, ENG_ROLE_USER = 1, ENG_ROLE_ASSISTANT = 2 };
enum { ENG_TEXT_REASONING = 0, ENG_TEXT_CONTENT = 1 };
enum { ENG_FINISH_STOP = 0, ENG_FINISH_LENGTH = 1, ENG_FINISH_CANCELLED = 2 };
enum {
    ENG_OK = 0, ENG_E_INVALID = 1, ENG_E_NOT_READY = 2, ENG_E_CONTEXT = 3, ENG_E_FILE = 4,
    ENG_E_MEMORY = 5, ENG_E_GPU = 6, ENG_E_CANCELLED = 7, ENG_E_INTERNAL = 8
};

typedef struct {
    uint32_t struct_size;
    int32_t default_mode;              /* ENG_MODE_*, not DEFAULT */
    eng_str model;                     /* first shard */
    eng_str engram;                    /* may be empty */
    eng_str draft;                     /* DSpark file, may be empty */
    const eng_str* search_dirs;        /* where the other shards may be */
    size_t search_dir_count;
    uint64_t vram_limit_bytes;         /* 0 = automatic */
    uint64_t ram_limit_bytes;          /* 0 = automatic */
    uint32_t context_max;              /* 0 = automatic */
    uint32_t cpu_threads;              /* 0 = automatic */
    float max_skipped_weight;          /* approximate mode, 0..1 */
    uint32_t speculation;              /* 0 = off, 1 = on */
} eng_options;

typedef struct {
    int32_t role;
    uint32_t has_reasoning;
    eng_str content;
    eng_str reasoning;
} eng_message;

typedef struct {
    uint32_t struct_size;
    int32_t mode;
    const eng_message* messages;
    size_t message_count;
    float temperature;
    float top_p;
    uint32_t max_tokens;               /* 0 = engine limit */
    uint32_t reasoning_effort;         /* 0 = thinking off, else 1..100 */
    uint32_t has_seed;
    uint32_t reserved;                 /* 0 */
    uint64_t seed;
} eng_request;

typedef struct {
    uint32_t struct_size;
    int32_t reason;                    /* ENG_FINISH_* */
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    uint32_t context_max;              /* also set with ENG_E_CONTEXT; prompt_tokens too */
} eng_finish;

typedef struct {
    uint32_t struct_size;
    int32_t state;
    int32_t mode;
    uint32_t context_tokens;
    uint32_t context_max;
    uint32_t reserved;
    double ttft_ms, prefill_tps, decode_tps, average_tps;
    double ssd_read_bytes_per_s, cache_hit_rate, speculative_accept_rate, skipped_weight;
    double cpu_percent, gpu_percent;
    uint64_t vram_used, vram_total, ram_used, ram_total;
    uint64_t experts_vram, experts_ram, experts_loaded_from_ssd;
} eng_metrics;

/* Whole UTF-8 characters only. Called on the thread of eng_generate. Return 0 to go on, else stop. */
typedef int32_t (*eng_text_fn)(void* user, int32_t kind, const char* text, size_t size);
/* Loading progress, on the thread of eng_create. Return 0 to go on, else cancel. */
typedef int32_t (*eng_progress_fn)(void* user, uint64_t done_bytes, uint64_t total_bytes);

ENG_API uint32_t eng_abi_version(void);

/* Blocking, may take a minute. On failure *out is NULL. `error` receives a NUL-terminated message,
   cut to error_size; it may be NULL when error_size is 0. */
ENG_API int32_t eng_create(const eng_options* options, eng_progress_fn progress, void* user,
                           eng_engine** out, char* error, size_t error_size);
/* No other call may be running. NULL is allowed. */
ENG_API void eng_destroy(eng_engine* engine);

/* Blocking. One generation at a time: ENG_E_INVALID otherwise. */
ENG_API int32_t eng_generate(eng_engine* engine, const eng_request* request, eng_text_fn text, void* user,
                             eng_finish* finish, char* error, size_t error_size);
/* From any thread; stops the running generation, does nothing otherwise. */
ENG_API void eng_cancel(eng_engine* engine);
/* From any thread, also during a generation. Cheap. */
ENG_API int32_t eng_get_metrics(eng_engine* engine, eng_metrics* out);
/* Returns the length without NUL; copies at most size - 1 bytes and a NUL. */
ENG_API size_t eng_model_id(eng_engine* engine, char* buffer, size_t size);

#ifdef __cplusplus
}
#endif
#endif
