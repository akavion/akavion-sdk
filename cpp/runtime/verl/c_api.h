// Bounded byte ABI; caller owns both buffers. The function retains no pointer.
#ifndef AKAVION_VERL_C_API_H
#define AKAVION_VERL_C_API_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
// 0: decision written (including refusal); 1: invalid pointer/size argument;
// 2: output too small (required length, excluding NUL, returned); 3: contained
// native failure. Non-null pointers must designate the stated live buffers.
// Buffers must not overlap; output_length must not alias either buffer.
int akavion_verl_admit_v1(const char* input, size_t input_length, char* output,
                          size_t output_capacity, size_t* output_length)
#ifdef __cplusplus
    noexcept
#endif
    ;
#ifdef __cplusplus
}
#endif
#endif
