# llama.cpp crashed on numbers in JSON: the PS5's locale

**Seen:** the server ended with `GGML_ASSERT(endptr == token_buffer.data() + token_buffer.size()) failed` in
`vendor/nlohmann/json.hpp`.

**Cause:** on the PS5, `localeconv()->decimal_point` is an empty text instead of `"."`. The JSON reader puts that
character into the number, so `0.5` contains a zero byte, and `strtod` stops before the end.

**Fix:** [0006-empty-locale-decimal.patch](../ps5/app/patches/llama.cpp/0006-empty-locale-decimal.patch) uses `.` if the
text is missing or empty. JSON always writes a point, so nothing else changes.

**Checked:** `ps5/app/tests/test_json_numeric_locale.py` (part of `ps5/app/tests/run.sh`) imitates the PS5's locale: the
original file aborts at the same line, the patched one reads fractions and exponents, and a normal locale still works.
The request that crashed the console was not recorded.
