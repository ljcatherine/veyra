# Third-party work in Veyra

Veyra as a whole is under the GNU General Public License, version 3 or later ([LICENSE](LICENSE)). It contains and builds
on the work below, which keeps its own copyright and licence.

## In this repository

| What | Where | Licence | Origin |
| --- | --- | --- | --- |
| Quarkstar (q36), commit 994b292 | `engine/src/q36*`, `engine/vulkan/`, `engine/tests/`; the changes are in the git history | MIT, [engine/LICENSE.quarkstar](engine/LICENSE.quarkstar) | https://github.com/Ninnix/q36 |
| PS5LM Plus, commit 6729b4a | the origin of `ps5/app/` | GPL-3.0-or-later | https://github.com/abhi245y/PS5LM-Plus, from Mert Cobanov's https://github.com/cobanov/PS5LM |
| NexusAI | the origin of `ps5/app/control.*`, `ps5/toolchain/`, `benchmarks/`, `integrations/` | GPL-3.0-or-later | https://github.com/ljcatherine/NexusAI |
| linenoise | `engine/src/linenoise.*` | BSD-2-Clause, in the files | Salvatore Sanfilippo, Pieter Noordhuis |
| rax | `engine/src/rax*` | BSD-2-Clause, in the files | Salvatore Sanfilippo |
| iris image readers | `engine/src/third_party/iris/` | MIT, in the folder | Salvatore Sanfilippo |

Patches in `ps5/app/patches/llama.cpp/` that begin with "PS5LM:" were written for PS5LM or PS5LM Plus.

## Fetched by the PS5 build, at pinned commits

`ps5/toolchain/build.sh` and `ps5/app/build.sh` hold the exact commits. A built title contains parts of all but the last two.

| What | Licence | Source |
| --- | --- | --- |
| llama.cpp and ggml | MIT | https://github.com/ggml-org/llama.cpp |
| Mesa (RADV), as PS5_Mesa | mostly MIT; each file states its own | https://github.com/mihawk-99/PS5_Mesa |
| PS5_Vulkan, PS5_PayloadSDK | GPL-3.0 | https://github.com/mihawk-99 |
| ps5-opengl | GPL-3.0 | https://github.com/mihawk-99/ps5-opengl |
| ps5-homebrew-ui, with stb and the fonts Inter, Montserrat and DejaVu Sans Mono | GPL-3.0; the others in its `THIRD_PARTY_NOTICES.md` | https://github.com/abhi245y/ps5-homebrew-ui |
| Mbed TLS 4.1.2 (downloads) | GPL-2.0-or-later, or Apache-2.0 | https://github.com/Mbed-TLS/mbedtls |
| Mozilla's list of certificate authorities, as `certificates.pem` | MPL-2.0 | https://curl.se/docs/caextract.html |
| ps5-exporter (reads the sensors) | GPL-3.0 | https://github.com/Marice/ps5-exporter |
| ps5-payload-sdk (launcher and exporter) | GPL-3.0 | https://github.com/ps5-payload-dev/sdk |
| ps5-native-app-boilerplate | GPL-3.0 | https://github.com/leolobato/ps5-native-app-boilerplate |
| LLVM 21 | Apache-2.0 with LLVM exceptions | https://github.com/llvm/llvm-project |

## Not included

Models. Each has its own licence, and none is part of this repository or of a build.

PlayStation and PS5 are trademarks of Sony Interactive Entertainment. Claude is a trademark of Anthropic. Veyra is not
affiliated with either.
