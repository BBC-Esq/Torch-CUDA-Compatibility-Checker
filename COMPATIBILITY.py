r"""
****************************
GROUND TRUTH SOURCES
****************************
# This section lists, per library, the EXACT files and URL patterns used to extract
# compatibility data. When a new release comes out, fetch these files at the new tag
# and update accordingly. ALWAYS fetch raw files with curl/wget (no AI summarization)
# so the data goes straight from the source into the program.
#
# ---- PyTorch ----
#   Latest version (PyPI):
#     curl -s https://pypi.org/pypi/torch/json | jq -r .info.version
#   Per-release build matrix (CUDA archs, cuDNN pins, Python versions):
#     https://raw.githubusercontent.com/pytorch/pytorch/v{VER}/.github/scripts/generate_binary_build_matrix.py
#     Look for: CUDA_ARCHES, CUDA_STABLE, CUDA_ARCHES_FULL_VERSION,
#               PYTORCH_EXTRA_INSTALL_REQUIREMENTS (cuDNN pins inside),
#               FULL_PYTHON_VERSIONS
#     ALSO REQUIRED: the `elif os == "windows":` branch, which drops arches from the
#     Windows build. See P1/P2/P3 in the pitfalls section — three separate mistakes
#     have been made in this one file. Then HEAD-check the wheel index.
#   Per-wheel Windows/Linux/Python availability (authoritative over the build script):
#     https://download.pytorch.org/whl/{MONIKER}/torch/      (403 = wheel absent)
#     Path shapes differ on that host: torch wheels sit at /whl/{MONIKER}/{file},
#     torchvision/torchaudio have their own /whl/{MONIKER}/{pkg}/ listings, and triton
#     wheels sit at /whl/{file} with no moniker. Read the listing's href; never build it.
#   Triton pin for that torch release:
#     https://raw.githubusercontent.com/pytorch/pytorch/v{VER}/.ci/docker/triton_version.txt
#   Sympy: the loose spec a user actually resolves. Through torch 2.13.0 it lived in
#   setup.py (install_requires); at 2.14.0 it MOVED to pyproject.toml (L340 in v2.14.0)
#   and setup.py no longer mentions sympy at all. Read pyproject.toml first, fall back
#   to setup.py for older tags. requirements-ci.txt is the CI-pinned exact version
#   (sympy==1.13.3); the program stores the loose spec since it feeds a pip install.
#     https://raw.githubusercontent.com/pytorch/pytorch/v{VER}/pyproject.toml   (2.14.0+)
#     https://raw.githubusercontent.com/pytorch/pytorch/v{VER}/setup.py         (<= 2.13.0)
#     https://raw.githubusercontent.com/pytorch/pytorch/v{VER}/.ci/docker/requirements-ci.txt
#
# ---- Torchvision / Torchaudio ----
#   PyPI JSON:
#     https://pypi.org/pypi/torchvision/json
#     https://pypi.org/pypi/torchaudio/json
#   NOTE: torchaudio is in maintenance mode, and 2.11 is meant to be the last release needed.
#         It uses PyTorch's stable ABI and works with torch 2.11 and every later torch, so a
#         missing 2.12+ release does not mean "no torchaudio". Pair by moniker: 2.11.0 on
#         cu126/cu128/cu129/cu130 (cp310-cp314, no cp315), 2.11.1 on cu132/cu134 (py3-none),
#         none on cu135 yet. 2.10.0 and older pin their torch exactly.
#         https://github.com/pytorch/audio/blob/main/docs/source/installation.rst
#         Import-tested with torch 2.14.1 on cu126, cu130 and cu132, 2026-12-27.
#   NOTE: from torchvision 0.29.2 and torchaudio 2.11.1 the wheels are py3-none, not
#         cp-tagged. A per-Python filename (cp312-cp312) returns 403 and looks like absence.
#         Version-sort the index with packaging.version; a string sort puts 0.9.1 above 0.29.2.
#
# ---- CUDA metapackages ----
#   Per-version redistribution JSON:
#     https://developer.download.nvidia.com/compute/cuda/redist/redistrib_{X.Y.Z}.json
#   ENUMERATE the index — do not probe candidate URLs (see P17):
#     curl -s https://developer.download.nvidia.com/compute/cuda/redist/ \
#       | grep -o 'redistrib_[0-9]\+\.[0-9]\+\.[0-9]\+\.json' | sort -u
#     One request returns every release that exists. Diff that against
#     cuda_metapackages.keys() to find BOTH new releases and historical holes.
#   Components to extract (each has a .version field):
#     cuda_nvrtc, cuda_cudart, cuda_nvcc, cuda_cupti, libcublas, libcufft,
#     libcurand, libcusolver, libcusparse, cuda_nvtx, libnvjitlink
#   Those are the JSON keys. The program stores them under its own field names
#   (cuda_cudart is "cuda-runtime"); see the cuda_metapackages schema note for the mapping.
#   Not every release has all 11 — 11.8.0 has no libnvjitlink (nvJitLink is CUDA 12.0+).
#   Absent components are simply omitted from that version's dict and render as "-".
#
# ---- cuDNN ----
#   Support matrix (Linux/Windows, CUDA compat, driver minimums):
#     https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html
#     HTML-only. curl it and grep the raw markup for the literal values; the page is
#     partly JS-rendered but the table text is present in the served HTML.
#   Latest cuDNN release (PyPI metapackage):
#     https://pypi.org/pypi/nvidia-cudnn-cu12/json
#     https://pypi.org/pypi/nvidia-cudnn-cu13/json
#     MUST filter yanked files and prereleases — see P4 (9.25.0.15 is fully yanked).
#   CAVEAT: the support matrix describes NVIDIA's STANDALONE cuDNN product and still
#   lists the Windows driver as N/A for the CUDA 13.x build. It says nothing about what
#   a torch wheel ships, and NVIDIA's own releases contradict it for Windows: the
#   redistributable manifests list windows-x86_64 cuda13 builds from 9.12.0 (2025-08-07)
#     https://developer.download.nvidia.com/compute/cudnn/redist/redistrib_9.12.0.json
#   (9.11.x had no CUDA 13 build on any platform), nvidia-cudnn-cu13 publishes
#   win_amd64 wheels from 9.12.0.46, and through torch 2.15.0 every Windows cu130/cu132/
#   cu134 torch wheel bundles that build in torch/lib, byte-identical to NVIDIA's wheel
#   (verified 2026-10-05; it runs on an RTX 4090). FROM TORCH 2.16.0 IT DOES NOT: that
#   release declares nvidia-cudnn-cu13==<ver> with a platform_system == "Windows" marker
#   in its own metadata, and the Windows wheel holds no cudnn*.dll at all (measured
#   2026-12-20 on cu132, cu134 and cu135: 0.53 GiB and zero cuDNN DLLs each, against
#   2.01 GiB and ten for 2.15.0 cu134). What a torch wheel ships is settled ONLY by
#   opening the wheel (P21, P22), never by a support matrix.
#
# ---- Triton (Linux, upstream) ----
#   Repo: https://github.com/triton-lang/triton
#   PyPI versions:
#     https://pypi.org/pypi/triton/json
#   Per-torch pin: same file as PyTorch's triton_version.txt (above).
#   Linux Triton is just `pip install triton==X.Y.Z` — no `-windows.postN` suffix.
#
# ---- Triton (Windows, fork) ----
#   Repo: https://github.com/triton-lang/triton-windows (v3.6.0-windows.post26+)
#         https://github.com/woct0rdho/triton-windows (up to v3.6.0-windows.post25)
#   Compatibility table (torch ↔ triton, bundled CUDA tools):
#     https://raw.githubusercontent.com/triton-lang/triton-windows/readme/README.md
#   PyPI versions:
#     https://pypi.org/pypi/triton-windows/json
#   Bundled CUDA tool versions in each wheel:
#     cmake/nvidia-toolchain-version.json on the release/{X.Y}.x-windows branch
#
# ---- Flash Attention 2 (Linux) ----
#   Repo: https://github.com/Dao-AILab/flash-attention
#   CI build matrix (torch versions, python versions, CUDA version):
#     https://raw.githubusercontent.com/Dao-AILab/flash-attention/v{VER}/.github/workflows/publish.yml
#     Look in `build_wheels.strategy.matrix`: python-version, torch-version, cuda-version
#   Release assets — AUTHORITATIVE over the CI matrix (see P7). Enumerate real names:
#     curl -s https://api.github.com/repos/Dao-AILab/flash-attention/releases/tags/v{VER} \
#       | jq -r '.assets[].name'
#     Parse each as: flash_attn-{VER}+cu{CU}torch{T_MM}cxx11abi{ABI}-cp{PY}-cp{PY}-linux_{ARCH}.whl
#     Watch for P6 (filename version != tag) and P8 (newer release, less coverage).
#   New releases: list them all, since PyPI and the per-tag URL both miss one in progress:
#     curl -s "https://api.github.com/repos/Dao-AILab/flash-attention/releases?per_page=100" \
#       | jq -r '.[] | "\(.tag_name)\t\(.prerelease)\t\(.assets|length)\t\(.published_at)"'
#   PyPI:
#     https://pypi.org/pypi/flash-attn/json
#   NOTE: FA2 has no hard torch pin (setup.py: install_requires=["torch"]).
#         The CI matrix defines what was built/tested.
#   NOTE: FA2 resumed with v2.8.3.post2 (2026-10-13: CVE-2026-31253 and CVE-2026-62239 fixes
#         plus a backward-pass overflow fix), tracked since 2026-10-15: post1's cu12 grid
#         exactly, with no cu13 wheels. FA4 is OUT OF SCOPE (see VERSION SCOPE POLICY), so
#         filter fa4-* tags out when enumerating this repo's releases — both live here.
#
# ---- Flash Attention 2 (Windows) ----
#   Repo: https://github.com/kingbri1/flash-attention
#   Build workflow (workflow_dispatch — manually triggered):
#     https://raw.githubusercontent.com/kingbri1/flash-attention/main/.github/workflows/build-wheels.yml
#   Actual wheel availability comes from release assets, not the matrix:
#     https://github.com/kingbri1/flash-attention/releases
#
# ---- Transformers ----
#   PyPI: https://pypi.org/pypi/transformers/json
#   Source: src/transformers/dependency_versions_table.py at the release tag
#   See the Transformers section at the end of this file for the rule and the traps.
#
# ---- ONNX Runtime GPU ----
#   PyPI: https://pypi.org/pypi/onnxruntime-gpu/json   (wheel tags, requires_dist extras)
#   Requirements tables: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
#   See the ONNX Runtime GPU section at the end of this file for the rule and the traps.
#
# ---- Xformers ----
#   Repo: https://github.com/facebookresearch/xformers
#   Per-release torch version + CUDA build matrix:
#     https://raw.githubusercontent.com/facebookresearch/xformers/v{VER}/.github/workflows/wheels.yml
#     Look for: torch_version, CU_VERSIONS, os (ubuntu vs windows)
#   FA2 version range supported:
#     https://raw.githubusercontent.com/facebookresearch/xformers/v{VER}/xformers/ops/fmha/flash.py
#     Look for: FLASH_VER_MIN, FLASH_VER_LAST (a tuple literal through v0.0.31.post1,
#     parse_version("...") from v0.0.32 on; parse both forms)
#   Build toolkit CUDA versions (may differ from torch CUDA monikers):
#     https://raw.githubusercontent.com/facebookresearch/xformers/v{VER}/.github/actions/setup-build-cuda/action.yml
#   PyPI metadata (for torch pin in published wheel — may differ from pyproject.toml):
#     https://pypi.org/pypi/xformers/json
#   FROM v0.0.36 NONE OF THE REPO RECIPES ABOVE APPLY. xformers is one pure-Python
#   wheel and its kernels live in mslk, so the compatibility grid is mslk's wheel list:
#     https://download.pytorch.org/whl/{moniker}/mslk/      (403 = no mslk on that moniker)
#     https://github.com/meta-pytorch/MSLK#release-compatibility-table   (mslk -> torch)
#   See the MSLK block in the Xformers section before checking anything.
#
# ---- Bitsandbytes ----
#   Repo: https://github.com/bitsandbytes-foundation/bitsandbytes
#   CI build matrix (CUDA versions, Linux + Windows + ARM):
#     https://raw.githubusercontent.com/bitsandbytes-foundation/bitsandbytes/{VER}/.github/workflows/python-package.yml
#     Look in the `build-cuda` job (0.48.0 on; `build-shared-libs-cuda` at 0.47.0) for:
#     cuda_version matrix
#   Python support (wheels are py3 / version-agnostic):
#     https://raw.githubusercontent.com/bitsandbytes-foundation/bitsandbytes/{VER}/pyproject.toml
#     Look for: requires-python, classifiers (Programming Language :: Python :: ...)
#   PyPI:
#     https://pypi.org/pypi/bitsandbytes/json
#
# ---- General update procedure ----
#   1. For each library, hit the "latest version" endpoint (PyPI JSON or releases page).
#   2. If a newer version exists than what we have, fetch its tagged ground truth file.
#   3. Parse the values (curl + python/jq, NOT WebFetch).
#   4. Update test_compatibility.py (data structures) and this file.
#   5. Verify by re-fetching the same file and re-parsing.
#   6. Run the EMPIRICAL CHECKS in the next section. A build script says what CI
#      *intended* to build; only the wheel index proves what actually shipped.



*********************************************************
PITFALLS AND INSTITUTIONAL KNOWLEDGE  (READ BEFORE UPDATING)
*********************************************************
# Every item below is a mistake that was actually made on this project, by either the
# maintainer, an AI assistant, or an outside reviewer. They are subtle, they recur, and
# several of them produced WRONG compatibility data that shipped. Read this list before
# trusting any parse.
#
# The cardinal rule: THIS PROGRAM'S PURPOSE IS TO NOT LIE TO USERS. A false positive
# ("this combination works" when no wheel exists) is the worst possible defect. When a
# build script and the actual published wheels disagree, THE PUBLISHED WHEELS WIN.
#
#
# --- P1. A build matrix constant is NOT proof a wheel shipped. Verify empirically. ---
#   PyTorch's generate_binary_build_matrix.py lists CUDA_ARCHES, but individual arches
#   are excluded per-OS further down the file. Always confirm with a real HTTP request:
#
#     curl -s -o /dev/null -w "%{http_code}" -I \
#       "https://download.pytorch.org/whl/cu129/torch-2.13.0%2Bcu129-cp312-cp312-win_amd64.whl"
#
#   IMPORTANT: download.pytorch.org is S3-backed and returns **403** (not 404) for a
#   nonexistent wheel. Treat 403 as "does not exist". 200 means it shipped.
#   The index's own links point at download-r2.pytorch.org, which returns 404 instead.
#   Note the "%2B" — the "+" in the local version must be URL-encoded.
#   Two ways this check lies, both hit in 2026-09:
#   - A 403 means "absent" only if the filename was right. Linux wheels are tagged
#     manylinux_2_28_x86_64 on every row except torch 2.6.0+cu118/cu124, which are
#     linux_x86_64 only (see P11), and the wrong tag 403s on a wheel that exists
#     (2.13.0 cu129: linux_x86_64 = 403, manylinux_2_28_x86_64 = 200). Before
#     concluding absence, confirm the same filename pattern returns 200 on a moniker
#     that does ship, or list the index and read the real names.
#   - A moniker's INDEX PAGE can return 200 with no wheels for it. From 2026-09-17 until
#     torch 2.15.0 shipped (2026-10-28), download.pytorch.org/whl/cu134/torch/ served a
#     stale generic listing (98 legacy wheels, newest torch 2.0.1) with zero "%2Bcu134"
#     entries, while never-used monikers (cu133, cu199) returned 403. cu134 now holds
#     real wheels; cu128/cu129 are the live example (200, no 2.15.0 entry). The page
#     existing proves nothing: grep it for "%2Bcu{moniker}" AND the version.
#
#
# --- P2. The Windows arch-exclusion idiom CHANGED between releases. ---
#   This one bit two independent reviewers. Searching for only one idiom gives a false
#   "no exclusion found" and produces bogus windows=True data.
#     torch 2.9.1 - 2.11.0 use:  windows_cuda_arches = CUDA_ARCHES.copy()
#                                windows_cuda_arches.remove("12.9")
#     torch 2.12.1 - 2.13.0 use: windows_cuda_arches = list_without(CUDA_ARCHES, ["12.9"])
#     torch 2.14.0+      use:    CUDA_ARCHES_NO_WINDOWS: list[str] = []      (module level)
#                                arches += list_without(CUDA_ARCHES, CUDA_ARCHES_NO_WINDOWS)
#   The 2.14 form is the dangerous one: it moved the excluded versions OFF the exclusion
#   site and into a named module-level constant. A grep for the 2.12 literal
#   `list_without(CUDA_ARCHES, ["` returns nothing on 2.14 and reads as "no exclusion."
#   For 2.14 that conclusion is accidentally correct (the constant is empty, so all of
#   12.6/13.0/13.2 build for Windows) — but it is correct by luck. Add one version to
#   that constant and the same grep silently produces bogus windows=True data.
#   That happened at 2.15.0: CUDA_ARCHES_NO_WINDOWS = ["13.0"], the first non-empty
#   value in a stable release (13.0 shipped no stable wheel on either platform anyway).
#   ALWAYS resolve the CONSTANT'S VALUE, not just the shape of the exclusion call.
#   Grep for ALL THREE, plus any future variant, by searching the `elif os == "windows":`
#   branch directly rather than for a specific helper name:
#     grep -A 8 'elif os == "windows"' generate_binary_build_matrix.py
#   then grep the constant that branch names, e.g.:
#     grep -n 'CUDA_ARCHES_NO_WINDOWS' generate_binary_build_matrix.py
#   Then still do P1.
#
#   Known history of the cu129 Windows wheel (verified by HEAD request):
#     2.8.0  -> Windows cu129 EXISTS (200)
#     2.9.0  -> Windows cu129 EXISTS (200)   [see P7 - not even in that tag's matrix]
#     2.9.1  -> ABSENT (403)   first release to exclude 12.9 from Windows
#     2.10.0 -> ABSENT (403)
#     2.11.0 -> ABSENT (403)
#     2.12.0 -> n/a (12.9 not in CUDA_ARCHES at all)
#     2.12.1 -> ABSENT (403)
#     2.13.0 -> ABSENT (403)
#     2.14.0 -> n/a (12.9 not in CUDA_ARCHES at all)
#
#
# --- P3. cuDNN pins are per-CUDA-arch and live in a DIFFERENT dict. ---
#   Do not regex forward from a CUDA_ARCHES_FULL_VERSION key; you will capture the wrong
#   block and report one cuDNN version for every arch (this happened). The pins are inside
#   PYTORCH_EXTRA_INSTALL_REQUIREMENTS, keyed by arch, and DIFFER between arches:
#     torch 2.13.0:  12.6 -> nvidia-cudnn-cu12==9.10.2.21
#                    12.9 -> nvidia-cudnn-cu12==9.20.0.48   <-- different from 12.6
#                    13.0 -> nvidia-cudnn-cu13==9.20.0.48
#                    13.2 -> nvidia-cudnn-cu13==9.20.0.48
#   STRUCTURE CHANGE at torch 2.14.0: the dict no longer lists individual nvidia-*-cuXX
#   component packages. Each arch is now ONE cuda-toolkit[...]==X.Y.Z metapackage plus
#   cuda-bindings, nvidia-cusparselt, nvidia-nccl and nvidia-nvshmem. The
#   nvidia-cudnn-cuNN== pin SURVIVES unchanged, so this recipe still works - but nothing
#   else in that dict yields component versions any more.
#     torch 2.14.0:  12.6 -> nvidia-cudnn-cu12==9.10.2.21
#                    13.0 -> nvidia-cudnn-cu13==9.24.0.43
#                    13.2 -> nvidia-cudnn-cu13==9.24.0.43
#   Note the package NAME also changes (cu12 vs cu13). Parse each arch's block separately.
#   PLATFORM SCOPE: every entry in PYTORCH_EXTRA_INSTALL_REQUIREMENTS carries
#   "; platform_system == 'Linux'". The dict describes LINUX wheels only and must never
#   be used to derive a Windows claim. Through torch 2.15.0, Windows wheels bundle their
#   CUDA/cuDNN DLLs in torch/lib instead (P21), and the bundled cuDNN can differ from
#   these pins (P22). From torch 2.16.0 the wheel's metadata carries a second set of pins
#   marked platform_system == "Windows" and platform_machine == "AMD64"; read those for
#   Windows.
#
#
# --- P4. PyPI "latest" can be YANKED or a prerelease. Filter both. ---
#   info.version is not always safe. Two real cases:
#     - nvidia-cudnn-cu12/cu13 9.25.0.15 exists but EVERY file is yanked. When that was
#       the newest version the correct "latest usable" was 9.24.0.43; as of 2026-08-29
#       it is 9.25.1.1, which superseded the yanked build. The yank is permanent — a
#       yanked version never becomes valid again, so keep filtering it.
#     - xformers publishes many 0.0.35.devNNNN builds; flash-attention publishes
#       fa4-v4.0.0.betaNN prereleases. Neither is a stable release.
#   Filter with: skip if Version(v).is_prerelease, and skip if all(f["yanked"] for f in files).
#
#
# --- P5. Prose/README summary tables go stale. Prefer machine-readable ground truth. ---
#   The triton-windows README says "3.3 .. 3.7 -> CUDA 12.8", and this file once repeated
#   that. It is WRONG for 3.7.x. The authoritative source is
#   cmake/nvidia-toolchain-version.json on the release branch, which shows 3.7.x ships a
#   CUDA 13.1 runtime. When a repo offers both a hand-written table and a JSON/YAML file,
#   the JSON/YAML is ground truth and the table is a convenience that may lag.
#
#
# --- P6. An asset's FILENAME version may differ from its RELEASE TAG. ---
#   flash-attention v2.8.3.post1 ships 50 assets: 48 are named "flash_attn-2.8.3.post1+...",
#   but the two cu13 assets are named "flash_attn-2.8.3+cu13torch2.9...". Any URL builder
#   that interpolates the release version into the filename will 404 on those. This is why
#   flash_attention_linux entries support an optional "wheel_ver" override (see SCHEMA below).
#   ALWAYS enumerate real asset names; never assume the tag is in the filename:
#     curl -s https://api.github.com/repos/OWNER/REPO/releases/tags/TAG | jq -r '.assets[].name'
#
#
# --- P7. A tagged CI matrix and the published release assets can disagree. ---
#   Wheels get added after a CI run (manual upload, re-run, or a later branch build).
#   Known instances:
#     - flash-attention v2.8.3's publish.yml matrix stops at torch 2.8.0, yet the release
#       carries torch 2.9 and torch 2.10 wheels.
#     - torch 2.9.0's CUDA_ARCHES has no "12.9", yet torch-2.9.0+cu129 wheels exist for
#       BOTH Linux and Windows. RESOLVED — see P16 for the mechanism and the outcome.
#   Policy: use the CI matrix to understand intent; use the release assets / wheel index
#   to decide what the program claims is installable. When they disagree and the wheel
#   verifiably exists, the program SHOWS the combination and marks it with the
#   out_of_matrix flag (rendered as "†") rather than hiding it. Hiding a working
#   combination is a false negative, which is still the program being wrong.
#
#
# --- P16. The TAG and the RELEASE BRANCH are different files. Check both. ---
#   This is the mechanism behind the torch 2.9.0/cu129 puzzle, and it will recur.
#   A release branch keeps moving after its tag is cut, and wheels can be published
#   from the newer branch state under the older version number:
#     v2.9.0 (tag)        CUDA_ARCHES = ["12.6","12.8","13.0"]        <- no 12.9 at all
#     release/2.9 (branch) CUDA_ARCHES = ["12.6","12.8","12.9","13.0"] + cuDNN
#                          nvidia-cudnn-cu12==9.10.2.21, and a Windows 12.9 exclusion
#   Reconstructed timeline:
#     1. v2.9.0 tagged — 12.9 absent entirely
#     2. 12.9 added to release/2.9 for BOTH OSes -> 2.9.0+cu129 wheels published for
#        Linux AND Windows (all of cp310-cp314, incl. cp313t/cp314t)
#     3. The "Only build CUDA 12.9 for Linux" exclusion lands on release/2.9
#     4. v2.9.1 cut from that later state -> cu129 becomes Linux-only from 2.9.1 on
#   So the tag under-reports, and the CURRENT branch over-reports for the older tag
#   (it shows the Windows exclusion, which did not apply when 2.9.0's wheels were built).
#   Neither file alone is sufficient. The wheel index is the tiebreaker.
#     https://raw.githubusercontent.com/pytorch/pytorch/release/{X.Y}/.github/scripts/generate_binary_build_matrix.py
#   Use the branch to recover values the tag lacks (e.g. the cu129 cuDNN pin above),
#   then confirm each wheel with a HEAD request per P1.
#
#
# --- P8. A NEWER release can have LESS coverage than an older one. ---
#   flash-attention 2.8.3.post1 DROPPED the cu12torch2.9 and cu13torch2.10 wheels that
#   v2.8.3 has. "Latest" is not a superset. Diff the asset sets between adjacent releases
#   rather than assuming forward progress, and keep the older release in the data.
#
#
# --- P9. PEP 440: "==X.Y.Z" does NOT match "X.Y.Z.postN". ---
#   Every triton-windows release is a .postN (e.g. 3.7.1.post27); no bare version exists.
#   `pip install triton-windows==3.7.1` fails with "No matching distribution found".
#   The generated command must use prefix matching: triton-windows==3.7.1.*
#   Verify any spec you emit:
#     python -c "from packaging.specifiers import SpecifierSet; from packaging.version import Version; \
#       print(Version('3.7.1.post27') in SpecifierSet('==3.7.1.*'))"
#
#
# --- P10. Published wheel METADATA can differ from the repo's pyproject.toml. ---
#   xformers v0.0.34's pyproject.toml says torch>=2.10, but the wheel published to PyPI
#   pins torch==2.10.0 exactly (the build process rewrites it). Only v0.0.35+ truly allows
#   torch>=2.10. For dependency pins, trust the PyPI JSON's requires_dist over the repo.
#
#
# --- P11. Linux C++11 ABI: read it from the WHEEL, never from a version or a label. ---
#   torch: PyTorch's Linux wheels moved from linux_x86_64 (old ABI) to manylinux_2_28
#   (new ABI) per CUDA variant INSIDE torch 2.6.0, not at 2.7: 2.6.0+cu118 and +cu124
#   are old ABI, 2.6.0+cu126 is already new ABI, and every wheel from 2.7 on is new ABI.
#   Check a torch wheel by its platform tag in the index listing, or by the
#   -D_GLIBCXX_USE_CXX11_ABI=0/1 define in torch/share/cmake/Torch/TorchConfig.cmake
#   inside the wheel (present through 2.7.0; absent from the 2.8.0 and 2.14.1 wheels).
#   FA2: the cxx11abiTRUE/FALSE in an FA2 wheel's NAME is not its compiled ABI. FA2's
#   publish.yml compiles against a torch from cu{maxv} (maxv = 126 for torch 2.6, 128
#   for 2.7, 129 for 2.8: all new ABI), FLASH_ATTENTION_FORCE_CXX11_ABI=FALSE forces
#   nothing (setup.py can only force TRUE), and the wheel is then named after the matrix
#   value. So from torch 2.6 on BOTH names are new-ABI builds; only the FALSE wheels for
#   torch 2.4/2.5, built against a cu124 torch, are really old ABI (2.5 measured).
#   Measured on the c10 symbol each extension imports, torchCheckFail(..., const
#   std::string&): ...jRKSs in an old-ABI build, ...jRKNSt7__cxx1112basic_string... in
#   a new-ABI one. Control: the torch 2.5 pair differs; every 2.6, 2.7 and 2.8 pair
#   (v2.8.2, v2.8.3, v2.8.3.post1) does not.
#   Consequence: every FA2 Linux wheel loads into a new-ABI torch, and none loads into
#   torch 2.6.0+cu118/cu124 (undefined symbol at import; `pip install flash-attn` there
#   fetches the same wheel through setup.py). The URL builder emits the TRUE name, which
#   is what FA2's own setup.py picks, for new-ABI torch, and a
#   FLASH_ATTENTION_FORCE_BUILD=TRUE source build for old-ABI torch.
#   History: until 2026-10 this note put the torch boundary at 2.7 and took the FA2
#   labels at face value. f6e328f then switched 2.6.0+cu126 to TRUE, believing its
#   FALSE wheel failed at import; it never did, because both names are new-ABI builds.
#   The combination that really failed was 2.6.0+cu124.
#
#
# --- P12. Some packages ship PER-CUDA builds on the PyTorch index, not just PyPI. ---
#   PyPI has only ONE CUDA variant of xformers. The per-CUDA builds live at
#   download.pytorch.org/whl/cuXXX/xformers/. A bare `pip install xformers==X` can install
#   a build compiled against a different CUDA than the row advertises, so generated
#   commands must pass --index-url for the row's moniker.
#
#
# --- P13. Version strings must be sorted as VERSIONS, never as strings. ---
#   Lexical sort puts "3.9" above "3.14" and "2.9.1" above "2.12.0". The UI uses a
#   version-aware sort helper. It must also tolerate non-numeric segments such as
#   "2.8.3.post1" - a plain int() cast on each dotted segment will raise ValueError and
#   crash the app at startup.
#
#
# --- P14. Python version support can be PLATFORM-SPECIFIC. ---
#   torch 2.13.0 builds cp315 (Python 3.15) wheels for Linux ONLY; Windows stops at cp314.
#   PyPI itself ships only cp310-cp314. So FULL_PYTHON_VERSIONS in the build matrix is a
#   superset of what any single platform gets. Verify per-index and per-platform:
#     curl -s https://download.pytorch.org/whl/cu130/torch/   # then filter by platform tag
#   Free-threaded builds (cp313t/cp314t/cp315t) also appear in FULL_PYTHON_VERSIONS as
#   "3.14t" etc. The program does NOT currently model free-threaded variants.
#
#
# --- P15. Never use an AI-summarizing fetch for ground truth. ---
#   Use curl + python/jq and read raw bytes. A summarization layer between NVIDIA's JSON
#   and the data file can silently alter version numbers. (For HTML-only sources like the
#   cuDNN support matrix, curl the page and grep the raw markup for the exact strings.)
#
#
# --- P17. ENUMERATE upstream versions and DIFF. Never probe forward from the newest. ---
#   For a long time CUDA versions were found by probing candidate URLs above the newest
#   known version. That structurally CANNOT find a hole below it, and it left five:
#   12.6.0, 12.6.1, 12.6.2, 12.9.0, 13.0.1 were all absent while 13.3.1 was present.
#   The user noticed 12.9.0 missing from the CUDA dropdown; nothing in the process would
#   ever have caught it. This file previously ENDORSED the bad method, which is why it
#   persisted — the guidance itself was the bug.
#   Correct method for every library: get the full upstream list in one shot, filter to
#   >= the floor in VERSION SCOPE POLICY, and set-difference against what is tracked.
#     PyPI:   curl -s https://pypi.org/pypi/{pkg}/json  -> .releases keys
#             (drop prereleases and fully-yanked versions — see P4)
#     GitHub: curl -s https://api.github.com/repos/{owner}/{repo}/releases?per_page=100
#     NVIDIA: enumerate the redist index (see the CUDA entry above)
#   Audited this way on 2026-08-29: torch, torchvision, torchaudio, triton, xformers,
#   bitsandbytes and flash-attn were all already COMPLETE from their floors; only CUDA
#   had holes. Re-run the diff every time rather than trusting that result.
#
#
# --- P18. A row can be present in the data yet UNREACHABLE in the UI. ---
#   torch_cuda and torch_python_triton must agree, because a torch_cuda row only ever
#   displays if its CUDA major.minor appears in that torch version's cuda_versions list.
#   Three cu118 rows (torch 2.6.0 / 2.7.0 / 2.7.1) sat in torch_cuda for months and never
#   rendered, because no cuda_versions list contained "11.8" — even though upstream
#   CUDA_ARCHES for all three DOES include 11.8 and the wheels exist (HTTP 200, Windows
#   and Linux, cuDNN pin nvidia-cudnn-cu11==9.1.0.70). Fifteen valid combinations were
#   invisible. Consistency check to run after ANY edit to either structure:
#     for each row in torch_cuda:
#         assert major_minor(row.cuda) in cuda_versions[row.torch]
#     for each cv in cuda_versions[torch]:
#         assert some torch_cuda row for that torch has major_minor == cv
#   Both directions matter: the first catches invisible rows, the second catches a
#   cuda_versions entry with no wheel behind it.
#
#
# --- P19. cuDNN package NAME tracks the CUDA major: cu11 / cu12 / cu13. ---
#   P3 covers per-arch pins differing within one release. Note there are THREE package
#   names, not two: torch 2.6.0/2.7.x cu118 pin nvidia-cudnn-cu11==9.1.0.70. A regex
#   looking only for nvidia-cudnn-cu12/cu13 silently misses the cu118 arch.
#
#
# --- P20. A CUDA version in a CI matrix is not proof of a RELEASED toolkit. ---
#   Grepping a workflow for cuda_version and adding whatever turns up will eventually
#   pull in a prerelease. bitsandbytes 0.50.1 added:
#       include:
#         - os: windows-11-vs2026-arm
#           cuda_version: "13.4.0"
#   13.4.0 has no redistrib JSON (404) and is not in the redistribution index, because
#   install-cuda-woa.ps1 fetches it from packages.nvidia.com/PRERELEASE/cuda/13.4.0/
#   for a Windows-on-ARM build. There is nothing to source component versions from.
#   Rules that follow from this:
#     - The redistribution index (P17) is the authority on which CUDA versions EXIST.
#       If a version is not enumerable there, it does not go in cuda_metapackages,
#       no matter what a CI file says.
#     - Read the matrix STRUCTURE, not just the values. A bare list is the tracked
#       matrix; an `include:` block bolts on extra one-off combinations that may
#       target a different OS/arch entirely.
#     - Check which runner/arch a value belongs to. This program's bitsandbytes CUDA
#       column tracks the Windows x64 matrix; the 13.4.0 entry is win_arm64 only.
#   Same discipline as P4 (filter prereleases on PyPI) applied to CUDA itself.
#   OUTCOME (2026-09-09): the discipline held. 13.4.0 STILL 404s and was never
#   released - the prerelease installer URL was all it ever was. What did ship is
#   13.4.1, which appeared in the redistribution index on 2026-09-09 and IS now
#   tracked in cuda_metapackages. Had 13.4.0 been added from the CI file back in
#   August, the program would have carried a version that does not exist to this
#   day, and the real release would have been a silent duplicate of a phantom.
#
#
# --- P21. A build matrix's dependency dict is PLATFORM-SCOPED. Open the wheel. ---
#   Windows torch wheels vendor CUDA and cuDNN into torch/lib/ and declare no nvidia-*
#   dependency that applies on Windows (2.7.1 onward declare none; the 2.6.0/2.7.0
#   Windows wheels list 13-14, every one marked platform_system == "Linux"). Linux
#   wheels declare them and bundle none. Reading the Linux dict (P3) for a Windows
#   claim produced 14 wrong "no cuDNN" rows, which the Windows view HID (132 of 206
#   rows shown until 2026-10-05), and 5 wrong cuDNN versions (P22).
#   Rule: any claim about what a wheel CONTAINS is settled by opening the wheel. The
#   ZIP central directory sits at the end of the file and download.pytorch.org honours
#   HTTP Range, so the manifest costs a few hundred KB, not the 1.7-3.3 GiB download:
#     - Python: wrap the URL in a seekable file object that issues Range requests and
#       pass it to zipfile.ZipFile. infolist() gives names, sizes and CRC-32s; read()
#       extracts one member and checks its CRC.
#     - Dependencies only (PEP 658): append ".metadata" to the wheel URL and read every
#       Requires-Dist WITH its environment marker, not just the package name.
#   Every Windows torch wheel through 2.15.0 bundles cuDNN, CUDA 13 included, from the
#   first cu130 Windows wheel (torch 2.9.0) on.
#   BOUNDARY AT TORCH 2.16.0: the Windows wheel bundles NO cuDNN or CUDA runtime DLLs and
#   declares them as Windows-marked dependencies instead (cuda-toolkit[...]==X,
#   cuda-pathfinder, nvidia-cudnn-cu13==X, nvidia-cusparselt-cu13==X). For 2.16.0+ rows the
#   Windows cuDNN is settled by that pin in the PEP 658 metadata, the same source that
#   settles Linux, so classes 2 and 3 use one method there. The CRC search (P22) still
#   applies, unchanged, to every row from 2.6.0 through 2.15.0. A class-2 sweep that opens
#   a 2.16.0 Windows wheel and finds no cuDNN DLLs has NOT found a defect.
#   uv TRAP: `uv pip compile --python-platform windows` (uv 0.9.18) does not evaluate
#   those markers as true and resolves torch with no nvidia-* package. Use a real
#   `uv pip install --dry-run` in a Windows venv to see the Windows dependency set.
#
#
# --- P22. The cuDNN version is PER-PLATFORM, and no script states the Windows value. ---
#   The Windows wheel's bundled cuDNN can differ from the Linux pin. Proven 2026-10-05 by
#   CRC-32 byte-identity of every torch/lib/cudnn*.dll against NVIDIA's nvidia-cudnn-cuNN
#   win_amd64 wheel, and by the DLL version resource read through the Windows API:
#     torch          wheel  Linux pin (cudnn)  Windows wheel ships (cudnn_windows)
#     2.9.0, 2.9.1   cu130  9.13.0.50          9.12.0.46
#     2.10.0         cu130  9.15.1.9           9.12.0.46
#     2.7.0, 2.7.1   cu126  9.5.1.17           9.7.1.26
#   The other 35 rows that have a Windows wheel match their Linux pin. 9.12.0.46 was the
#   first cuDNN with a Windows CUDA 13 build; from 2.11.0 the two platforms converge.
#   DECOYS - do NOT use as the Windows source:
#     - .ci/pytorch/windows/internal/cuda_install.bat sets CUDNN_FOLDER per CUDA version
#       but disagrees with the shipped wheels in most cu12x branches: at v2.7.1 cu126
#       says 9.5.0.50 and cu128 says 9.7.0.66 (both wheels ship 9.7.1.26); at v2.9.0
#       and v2.10.0 cu126 says 9.5.0.50 and cu128 says 9.7.0.66 (wheels ship 9.10.2.21).
#       It happens to match the cu130 wheels.
#     - CUDA_ARCHES_CUDNN_VERSION in the build matrix holds only the cuDNN MAJOR
#       ({"12.6": "9", "13.0": "9", "13.2": "9"} at v2.14.1) and nothing references it.
#   Store the Windows value in cudnn_windows only when it differs from the Linux pin, and
#   re-verify by sweeping EVERY row, not by spot-checking one.



*********************************************************
PROGRAM DATA SCHEMA NOTES  (test_compatibility.py)
*********************************************************
# Non-obvious fields, so a future maintainer does not have to reverse-engineer them.
#
# torch_cuda[] :
#   windows        True  = a Windows wheel exists (through torch 2.15.0 it bundles its own
#                  cuDNN; from 2.16.0 pip installs cuDNN beside it, P21).
#                  False = no Windows wheel; the REASON is in no_win_reason.
#   no_win_reason  "nowheel" = NO Windows wheel is built at all (cu129 from torch 2.9.1 on).
#                  The former "cudnn" reason ("wheel built, no Windows cuDNN") was removed
#                  2026-10-05: no Windows torch wheel has ever lacked cuDNN (P21).
#   cudnn          The cuDNN the LINUX wheel pins (nvidia-cudnn-cuNN==X, see P3).
#   cudnn_windows  OPTIONAL. The cuDNN the win_amd64 wheel uses, set ONLY when it differs
#                  from cudnn (P22). From torch 2.16.0 it is the Windows-marked pin in the
#                  wheel's metadata and equals the Linux pin, so the field is omitted.
#                  Through 2.15.0 it is bundled, and ground truth is the wheel itself: CRC-match
#                  torch/lib/cudnn*.dll against NVIDIA's nvidia-cudnn-cuNN win_amd64
#                  wheel for the candidate version. NOT the build matrix (Linux-only) and
#                  NOT cuda_install.bat. The cuDNN column shows it when the toggle is
#                  Windows; the tooltip names the other platform's value when they differ.
#   out_of_matrix  OPTIONAL, True = the wheel is confirmed installable but does NOT appear
#                  in that release's TAGGED build matrix (see P7/P16). Rendered as a "†"
#                  on the "CUDA (torch-tested)" cell, purple, with an explanatory tooltip,
#                  and listed in the legend. Currently set on exactly one row:
#                  torch 2.9.0 / cu129.
#                  DO NOT delete such a row because the tagged matrix omits it — that has
#                  already happened once. Re-verify with a HEAD request instead.
#                  The "†" is presentation only: the export's metapackage column filter
#                  and the install-command builder both strip it before matching.
#   ecosystem_no_win  OPTIONAL, True = torchvision and torchaudio have no Windows wheel on
#                  this row's moniker although torch does. Windows mode shows them as
#                  "N/A" and the Windows install command omits them. Set on 2.9.0/cu129.
#   ecosystem_missing  OPTIONAL list of companion packages ("torchvision", "torchaudio")
#                  that have no wheel on this row's moniker on EITHER platform although
#                  torch_ecosystem lists one for the torch version. Both platforms show
#                  "N/A" with a tooltip and the install command omits the package. Set on
#                  2.16.0/cu135 for torchaudio (owner, 2026-12-19: upstream is lagging;
#                  delete the field when the wheel appears, see "Torch 2.16.0 changes").
#   torchaudio     OPTIONAL. This moniker's torchaudio when it differs from torch_ecosystem.
#                  "2.11.1" on the cu132 rows of torch 2.12.0-2.14.1; their other monikers
#                  only have 2.11.0.
#
# torchaudio_no_python{} :  torchaudio version -> Pythons it has no wheel for. {"2.11.0":
#                  ["3.15"]}. The cell reads "N/A" and the install command omits it.
#
# win_cudnn_pip_from :  the first torch release whose Windows wheel installs cuDNN from pip
#                  instead of bundling it ("2.16.0"). Only the cuDNN cell's tooltip reads it.
#
# torch_python_triton[] :
#   cuda_versions      major.minor strings, matched against torch_cuda's full versions.
#   triton_compat      all triton minors known-compatible (README-level), vs "triton"
#                      which is the version torch pins (== through 2.13.0, ~= from
#                      2.14.0).
#   python_linux_only  Python versions present ONLY in Linux wheels (see P14). Filtered
#                      out when the platform toggle is set to Windows. "python" and this
#                      field were swept against every index's wheel tags on 2026-12-17:
#                      89/89 cells through torch 2.15.0, uniform across monikers (class 4);
#                      the 2.16.0 row's 6 cells were read from the index on 2026-12-20.
#   triton_no_python   OPTIONAL. Pythons the row's torch supports but its pinned triton
#                      does not: no triton (Linux) or triton-windows (Windows) wheel
#                      exists for them, though torch itself installs there. The Triton
#                      cell shows "N/A" with a tooltip, a selected Triton filter drops
#                      those rows, and the install commands omit the Triton block.
#                      Set to ["3.15"] on 2.14.1, 2.14.0 and 2.13.0 (2026-10-02). 2.15.0
#                      needs none: triton 3.9.0 and triton-windows 3.9.0.post30 ship
#                      cp311 and cp312-abi3 wheels.
#                      GROUND TRUTH differs by platform (see P14):
#                        Linux    torch's own wheel metadata via PEP 658 (append
#                                 .metadata to a wheel URL from the
#                                 download.pytorch.org/whl/{moniker}/torch/ listing):
#                                 2.13.0 triton==3.7.1 and 2.14.x triton~=3.8.0, each
#                                 with the marker python_version < "3.15"; 2.15.0
#                                 triton~=3.9.0 with < "3.16". 2.12.1 has no such
#                                 marker, and no 3.15 wheels.
#                        Windows  torch wheels declare no triton dependency at all, so
#                                 the evidence is triton-windows' own wheel tags:
#                                 cp310-cp314 in every 3.7.x and 3.8.x release.
#                      The 3.7.x/3.8.x pins have no 3.15 wheel on PyPI or for Windows,
#                      and no sdist (re-checked 2026-10-30). download.pytorch.org/whl/
#                      triton/ does carry cp315 wheels for 3.7.1 and 3.8.0, but the
#                      emitted Linux command installs triton from PyPI, so the list is
#                      right for the command the program emits. Class 5 (15 pins, 260
#                      PEP 658 metadata reads, both platforms) swept clean 2026-12-21.
#                      RE-CHECK TRIGGER: a new 3.7.x/3.8.x build with a 3.15 wheel on
#                      PyPI or for Windows, and every new torch release (re-read its
#                      marker). The triton line stays on PyPI by owner decision; see
#                      OUT OF SCOPE BY OWNER DECISION under VERSION SCOPE POLICY.
#   torchvision_no_python  OPTIONAL. Pythons torch supports but its torchvision has no
#                      wheel for; the cell reads "N/A" and the install command omits it.
#                      ["3.15"] on 2.13.0: torchvision 0.28.0 stops at cp314.
#
# xformers[] :
#   python_max   OPTIONAL. Newest Python with a wheel. The per-Python builds through
#                0.0.30 stop at cp312; 0.0.31+ ship one cp39-abi3 wheel instead.
#   no_win_cuda  OPTIONAL. torch CUDA versions whose moniker has no Windows wheel of this
#                release: 0.0.29.post2 has none on cu126.
#   mslk         OPTIONAL. True from 0.0.36: the row has no CUDA list of its own (cuda is
#                []). Where it shows is worked out from mslk[] by _mslk_builds().
#   fa2          Documentation only; no code reads it. Empty from 0.0.36 (no source).
#
# mslk[] :  one entry per mslk release, newest first. See the MSLK block under Xformers.
#   torch            The torch major.minor this mslk release is made for (upstream table).
#   python           Pythons with a Linux x86_64 wheel. Windows wheels are py3-none.
#   linux / windows  Monikers with a wheel for that platform.
#   no_linux_python  OPTIONAL. {moniker: [Pythons]} missing on one moniker only
#                    (1.0.0 has no cp314 wheel on cu126).
#   A torch row shows 0.0.36 when ANY entry has a wheel for its moniker, platform and
#   Python. It gets the fallback marker when none of those entries is made for its
#   torch, and the install line pins mslk only when one is.
#
# transformers[] :  one entry per 5.x minor (its last patch), newest first.
#   torch_min / python_min  The release's own minimums, as major.minor.
#   peft_min                Oldest peft it accepts at runtime. Tooltip and comment only.
#
# onnxruntime_gpu[] :  one entry per PyPI release, newest first.
#   cuda    The CUDA major.minor the release was built with: the floor a torch wheel's
#           CUDA must meet, within the same major ("12.0" means any CUDA 12).
#   python  Pythons with a wheel, the same on Linux x86_64 and Windows so far.
#
# flash_attention_linux[] :
#   cuda       CUDA MAJOR ("12"/"13") of the torch wheel this FA2 wheel pairs with.
#   wheel_ver  OPTIONAL. The version string as it appears in the ASSET FILENAME, when it
#              differs from the release version (see P6). Defaults to the "fa2" value.
#   assumed    OPTIONAL. True = built against this minor's other patch (asset names carry
#              only the minor): 2.7.0 rows use 2.7.1 builds, 2.9.0 rows use 2.9.1 builds.
#              Both patches export every torch symbol the wheels import (measured
#              2026-10-23). The cell's version sort ignores the "*".
#
# cuda_metapackages{} :
#   Keyed by CUDA version. Each value maps the program's own field names to component
#   versions. They are NOT the redistrib JSON keys, and cuda-runtime is a rename, not a
#   spelling change, so key any sweep on this mapping, never on the JSON names:
#     program field   redistrib JSON key        program field   redistrib JSON key
#     cuda-nvrtc      cuda_nvrtc                cufft           libcufft
#     cuda-runtime    cuda_cudart               curand          libcurand
#     cuda-nvcc       cuda_nvcc                 cusolver        libcusolver
#     cuda-cupti      cuda_cupti                cusparse        libcusparse
#     cublas          libcublas                 nvtx            cuda_nvtx
#                                               nvjitlink       libnvjitlink
#   Not every version carries all 11 components (11.8.0 has no nvjitlink). The "Any"
#   metapackage view therefore builds its row list from the UNION of all versions' keys,
#   NOT from the first entry — it previously used next(iter(...)) which would have
#   dropped the nvjitlink row entirely once 11.8.0 became the first key. Missing
#   components render as "-". Column order uses the version-aware sort, not string sort.



****************************
Torch and CUDA Compatibility
****************************

# Torch wheels and the CUDA/cuDNN versions they were tested with.
# NOTE: This shows which cuDNN version torch pins for each wheel — it does NOT mean
# that a particular CUDA version is only compatible with that specific cuDNN version.
# See the cuDNN & CUDA section below for actual CUDA/cuDNN/platform compatibility.
# The cuDNN column is the LINUX pin. Through torch 2.15.0 Windows wheels bundle their own
# cuDNN, which differs on the rows marked "Win:" below (P22). From torch 2.16.0 the Windows
# wheel pins the same version from pip.
+--------+---------+--------+------------+
| Torch  | Moniker | CUDA   | cuDNN      |
+--------+---------+--------+------------+
|        | cu135   | 13.5.0 | 9.28.1.4   | <-- new moniker; no torchaudio wheel on it yet
| 2.16.0 | cu134   | 13.4.3 | 9.28.1.4   | <-- 13.4.3 (2.15.0 used 13.4.1)
|        | cu132   | 13.2.2 | 9.28.1.4   | <-- Win: cuDNN pinned from pip, not bundled (P21)
+--------+---------+--------+------------+
| 2.15.0 | cu134   | 13.4.1 | 9.26.0.51  | <-- new moniker; cu126 dropped (no CUDA 12 build)
|        | cu132   | 13.2.2 | 9.26.0.51  |
+--------+---------+--------+------------+
|        | cu132   | 13.2.2 | 9.24.0.43  | <-- 13.2.2 (2.14.0 used 13.2.1)
| 2.14.1 | cu130   | 13.0.3 | 9.24.0.43  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu132   | 13.2.1 | 9.24.0.43  |
| 2.14.0 | cu130   | 13.0.3 | 9.24.0.43  |
|        | cu126   | 12.6.3 | 9.10.2.21  | <-- cu129 dropped: no wheel on any platform
+--------+---------+--------+------------+
|        | cu132   | 13.2.1 | 9.20.0.48  |
| 2.13.0 | cu130   | 13.0.3 | 9.20.0.48  |
|        | cu129   | 12.9.1 | 9.20.0.48  | <-- Linux-only: no Windows wheel built
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu132   | 13.2.1 | 9.20.0.48  |
| 2.12.1 | cu130   | 13.0.2 | 9.20.0.48  |
|        | cu129   | 12.9.1 | 9.20.0.48  | <-- Linux-only: no Windows wheel built
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu132   | 13.2.1 | 9.20.0.48  |
| 2.12.0 | cu130   | 13.0.2 | 9.20.0.48  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu130   | 13.0.2 | 9.19.0.56  |
| 2.11.0 | cu129   | 12.9.1 | 9.17.1.4   |
|        | cu128   | 12.8.1 | 9.19.0.56  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu130   | 13.0.0 | 9.15.1.9   | <-- Win: wheel bundles 9.12.0.46 (P22)
| 2.10.0 | cu129   | 12.9.1 | 9.10.2.21  |
|        | cu128   | 12.8.1 | 9.10.2.21  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu130   | 13.0.0 | 9.13.0.50  | <-- Win: wheel bundles 9.12.0.46 (P22)
| 2.9.1  | cu129   | 12.9.1 | 9.10.2.21  |
|        | cu128   | 12.8.1 | 9.10.2.21  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu130   | 13.0.0 | 9.13.0.50  | <-- Win: wheel bundles 9.12.0.46 (P22)
| 2.9.0  | cu129   | 12.9.1 | 9.10.2.21  | <-- † not in the v2.9.0 tagged matrix (P16)
|        | cu128   | 12.8.1 | 9.10.2.21  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu129   | 12.9.1 | 9.10.2.21  |
| 2.8.0  | cu128   | 12.8.1 | 9.10.2.21  |
|        | cu126   | 12.6.3 | 9.10.2.21  |
+--------+---------+--------+------------+
|        | cu128   | 12.8.0 | 9.7.1.26   |
| 2.7.1  | cu126   | 12.6.3 | 9.5.1.17   | <-- Win: wheel bundles 9.7.1.26 (P22)
|        | cu118   | 11.8.0 | 9.1.0.70   | <-- nvidia-cudnn-cu11 (P19)
+--------+---------+--------+------------+
|        | cu128   | 12.8.0 | 9.7.1.26   |
| 2.7.0  | cu126   | 12.6.3 | 9.5.1.17   | <-- Win: wheel bundles 9.7.1.26 (P22)
|        | cu118   | 11.8.0 | 9.1.0.70   | <-- nvidia-cudnn-cu11 (P19)
+--------+---------+--------+------------+
|        | cu126   | 12.6.3 | 9.5.1.17   |
| 2.6.0  | cu124   | 12.4.1 | 9.1.0.70   |
|        | cu118   | 11.8.0 | 9.1.0.70   | <-- nvidia-cudnn-cu11 (P19)
+--------+---------+--------+------------+
* Obtained from: https://github.com/pytorch/pytorch/blob/main/.github/scripts/generate_binary_build_matrix.py
  (check the tagged release, e.g. v2.11.0, for each torch version)
* The cu118 rows were unreachable in the UI until 2026-08-03 — see P18. All three have
  Windows AND Linux wheels (verified HTTP 200) and are NOT excluded from the Windows build.
* CUDA 11.8.0 is the scope floor. torch 2.6.0/2.7.x also build for older CUDA in some
  channels; anything below 11.8 is deliberately out of scope (see VERSION SCOPE POLICY).
* Re-verified: Windows availability for the 47 rows through torch 2.15.0 on 2026-12-17
  (class 1); the cuDNN column from each wheel's own metadata on 2026-12-23, 50/50 rows
  through torch 2.16.0 (class 3); the Windows wheels' bundled cuDNN on 2026-12-15, 42/42
  rows through torch 2.15.0 against 97 cuDNN wheels (class 2); the generated install
  commands on 2026-12-29 (class 9).
* The three torch 2.16.0 rows were measured when they were added, 2026-12-20: Windows and
  Linux wheels for every Python by HEAD, the CUDA and cuDNN pins for both platforms from
  the metadata, the Windows wheels opened (no cuDNN DLL in any of the three), and the
  install commands resolved on both platforms. Class 2's CRC search does not apply to them.

# GPU architecture notes (torch 2.11.0+):
#   - Volta (SM 7.0, e.g. V100) support was removed from cu128 and cu129 builds
#     starting with torch 2.11.0 due to the update to cuDNN 9.15.1+, which is
#     incompatible with Volta. Volta users should use cu126, which retains support.
#   - CUDA 13.0 (cu130) only supports Turing (SM 7.5) and newer on Linux x86_64.
#     Maxwell and Pascal GPUs are not supported under CUDA 13.0.
#   - PyPI default: starting with torch 2.11.0, `pip install torch` installs the
#     cu130 wheel by default (Linux x86_64 and aarch64). Users with CUDA 12.x-only
#     drivers must specify an index URL for cu126/cu128/cu129.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.11.0
#
# Torch 2.12.0 changes:
#   - cu128 and cu129 wheels were DROPPED. New wheel matrix is cu126, cu130, cu132.
#   - cu132 (CUDA 13.2.1) is new, on Linux and Windows (the Windows wheel bundles cuDNN, P21).
#   - PyPI default remains cu130 (CUDA_STABLE = "13.0" in the build matrix).
#   - Python 3.13 free-threaded (3.13t) and 3.14 free-threaded (3.14t) wheels added.
#   - No torchaudio 2.12.0 exists; torchaudio 2.11.x is used (see Torchvision / Torchaudio
#     under GROUND TRUTH SOURCES). torchvision still pairs (0.27.0 ↔ torch 2.12.0).
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.12.0
#
# Torch 2.12.1 changes (patch release; NOT a copy of the 2.12.0 row):
#   - cu129 RESTORED to the matrix, but Linux-only (no Windows wheel — see below).
#     Wheel matrix: cu126, cu129, cu130, cu132.
#   - Triton pin bumped 3.7.0 -> 3.7.1.
#   - Python 3.13 free-threaded (3.13t) dropped; list is 3.10-3.14 + 3.14t.
#   - torchvision 0.27.1 pins torch==2.12.1.
#
# Torch 2.16.0 changes (released 2026-12-17):
#   - Wheel matrix: cu132 (CUDA 13.2.2), cu134 (CUDA 13.4.3) and cu135 (CUDA 13.5.0), Linux
#     and Windows. cu135 is new. cu134 is 13.4.3 here and 13.4.1 on 2.15.0: the value comes
#     from each release's own cuda-toolkit pin, never from the moniker.
#   - WINDOWS WHEELS NO LONGER BUNDLE cuDNN OR THE CUDA RUNTIME (P21). The wheel is 0.53 GiB
#     (2.15.0: 2.01 GiB) and pip installs cuda-toolkit, nvidia-cudnn-cu13, cuda-pathfinder
#     and nvidia-cusparselt-cu13 beside it, all served by the moniker's own index. Do NOT
#     make 2.16.0 rows by copying 2.15.0 rows: the values coincide, the meaning does not.
#   - cuDNN 9.28.1.4 on all three monikers and both platforms; cudnn_windows is omitted.
#   - Python 3.11-3.15 on both platforms (+3.14t/3.15t); requires_python >=3.11.
#   - Triton pin 3.9.0 (unchanged), marker python_version < "3.16"; sympy>=1.13.3.
#   - torchvision 0.29.2 and torchaudio 2.11.1 (no newer release of either). The cu135
#     index serves torchvision from the cu134 path (the wheel is named +cu134), so follow
#     the href instead of rebuilding the URL from the moniker.
#   - WATCH EVERY RUN: torchaudio has NO wheel on cu135, on either platform (403 x4,
#     2026-12-20), so that row carries ecosystem_missing ["torchaudio"]. Owner, 2026-12-19:
#     upstream is lagging; add it when the wheel ships. The check is
#       curl -s https://download.pytorch.org/whl/cu135/torchaudio/ | grep -c 'torchaudio-2\.\(9\|10\|11\|12\)'
#     which prints 0 today. Above 0 means the gap closed: delete the field. The wheel may
#     arrive named +cu134, as torchvision did.
#   - No mslk targets torch 2.16 and none exists on cu135, so xformers 0.0.36 shows with
#     the fallback marker on cu132/cu134 and is hidden on cu135. No FA2 build exists.
#   - Some cu135 Linux wheels carry a build tag (torch-2.16.0+cu135-1-cp311-...). Parse
#     wheel filenames from the right.
#   - With --only-binary, a Python 3.15 resolve against the pytorch index fails on
#     markupsafe (no cp315 wheel there, only an sdist). That is the flag, not a missing
#     torch wheel; it is the same on 2.15.0.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.16.0
#
# Torch 2.15.0 changes:
#   - Wheel matrix: cu132 (CUDA 13.2.2) and cu134 (CUDA 13.4.1), Linux and Windows.
#     cu126 DROPPED, so no CUDA 12 build remains; cu134 is new.
#   - CUDA_ARCHES also lists 13.0, held on nightly (pytorch/test-infra#8989), so no stable
#     cu130 wheel exists. Do NOT add "13.0" to cuda_versions; P18 rejects it.
#   - CUDA_ARCHES_NO_WINDOWS = ["13.0"], the first non-empty value in a stable release (P2).
#   - CUDA_STABLE = "13.2", so the PyPI default is now cu132.
#   - Python 3.11-3.15 on both platforms (+3.14t/3.15t). 3.10 DROPPED: requires_python
#     >=3.11 and no cp310 wheel on either moniker.
#   - cuDNN 9.26.0.51 on both monikers, not the newest 9.27.0.42. The Windows wheels
#     bundle the same version (cudnn64_9.dll version resource; a CRC search agrees), so
#     cudnn_windows is omitted.
#   - Triton pin 3.9.0, marker python_version < "3.16"; sympy>=1.13.3.
#   - torchvision 0.29.2 (torch>=2.14.0) and torchaudio 2.11.1 (torch>=2.11), both
#     py3-none and published only on cu132/cu134. Do NOT bump 2.14.x to this torchvision:
#     it has no cu126 or cu130 wheel. torchaudio 2.11.1 is right on 2.14.x's cu132 rows only.
#   - No FA2 or xformers build exists for torch 2.15, and bitsandbytes reaches CUDA 13.4 only from 0.51.0.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0
#
# Torch 2.14.1 changes (a patch release that is NEARLY, but not exactly, a copy of 2.14.0):
#   - The ONLY build-matrix delta vs v2.14.0 is CUDA_ARCHES_FULL_VERSION["13.2"]: 13.2.1 ->
#     13.2.2, plus the matching cuda-toolkit==13.2.2 pin. The cu132 row's CUDA must be
#     13.2.2. Copying the 2.14.0 row would leave 13.2.1, and P18 cannot catch that: both
#     share major.minor 13.2. Only a tag-to-tag diff of the build matrix does.
#   - Otherwise identical to v2.14.0: CUDA_ARCHES 12.6/13.0/13.2, CUDA_STABLE 13.0,
#     CUDA_ARCHES_NO_WINDOWS = [], FULL_PYTHON_VERSIONS 3.10-3.15 (+3.14t/3.15t), cuDNN
#     9.10.2.21 (cu126) / 9.24.0.43 (cu130, cu132), triton 3.8.0, sympy>=1.13.3.
#   - Tag v2.14.1 and branch release/2.14 are byte-identical; no P16 drift.
#   - The index listings carry cp310-cp315 for win_amd64 AND manylinux on all three
#     monikers, so python_linux_only must NOT be set, same as 2.14.0. No 2.14.1 wheel
#     exists on cu128 or cu129, so the 2.14.0 release-note trap below still applies.
#   - torchvision 0.29.1 pins torch>=2.14.0, NOT ==2.14.1. Every earlier torchvision in
#     this file pinned its torch exactly, so read the pin rather than infer it. Checked on
#     PyPI and on the cu126/cu132 index wheels, which carry the same >= pin.
#   - No torchaudio release; 2.11.0 is used, 2.11.1 on cu132.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.14.1
#
# Torch 2.14.0 changes:
#   - Wheel matrix: cu126, cu130, cu132. cu129 DROPPED entirely, on every platform.
#   - cuDNN: cu130 and cu132 -> 9.24.0.43 (2.13.0 used 9.20.0.48); cu126 stays 9.10.2.21.
#   - Python 3.15 / 3.15t wheels now build for WINDOWS as well as Linux, so the
#     python_linux_only marker used on the 2.13.0 row must NOT be copied forward.
#     Verified by HEAD: 2.14.0 cp315 win_amd64 = 200 on all three monikers, 2.13.0 = 403.
#     PyPI itself still ships only cp310-cp314 + cp314t; cp315 exists solely on
#     download.pytorch.org. That asymmetry is pre-existing and out of the program's model.
#   - CUDA_ARCHES_NO_WINDOWS = [] (empty). Resolve the CONSTANT, not the call. See P2.
#   - Tag v2.14.0 and branch release/2.14 are byte-identical; no P16 drift this time.
#   - Triton pin 3.8.0; sympy>=1.13.3; torchvision 0.29.0 pins torch==2.14.0.
#   - PyPI default remains cu130 (CUDA_STABLE = "13.0").
#   - No torchaudio release; 2.11.0 is used, 2.11.1 on cu132.
#   - TRAP: the release notes say "upgrade the CUDA 12.8, 12.9 and 13.x wheels to cuDNN
#     9.24", but 2.14.0 ships NEITHER cu128 NOR cu129. That line describes work that
#     landed before those arches were dropped from the release. The build matrix wins;
#     writing a cu129 row from that sentence would be a false positive.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.14.0
#
# Torch 2.13.0 changes:
#   - Wheel matrix: cu126, cu129 (Linux-only), cu130, cu132.
#   - cu130 moved to CUDA 13.0.3 (2.12.x used 13.0.2).
#   - Python 3.15 / 3.15t wheels added, LINUX ONLY (Windows stops at cp314; PyPI
#     ships cp310-cp314 only). See P14.
#   - cu129's cuDNN pin is 9.20.0.48, differing from cu126's 9.10.2.21 in the same
#     release. See P3.
#   - Triton pin 3.7.1; sympy>=1.13.3; torchvision 0.28.0 pins torch==2.13.0.
#   - PyPI default remains cu130 (CUDA_STABLE = "13.0").
#   - No torchaudio release; 2.11.0 is used, 2.11.1 on cu132.
#   Source: https://github.com/pytorch/pytorch/releases/tag/v2.13.0
#
# THE cu129-ON-WINDOWS HISTORY (verified by HEAD request against the wheel index).
# This is a recurring source of wrong data — the build matrix lists 12.9 in
# CUDA_ARCHES, but the Windows build explicitly removes it. See P1/P2.
#   torch 2.8.0  -> Windows cu129 wheel EXISTS
#   torch 2.9.0  -> Windows cu129 wheel EXISTS, even though 12.9 is absent from that
#                   tag's CUDA_ARCHES entirely. The wheels came from the release/2.9
#                   branch after tagging — see P16. The program DOES list this row,
#                   flagged out_of_matrix ("†"). Verified: cp310/cp312/cp314 all HTTP 200.
#   torch 2.9.1  -> NO Windows cu129 wheel  (first release to exclude it)
#   torch 2.10.0 -> NO Windows cu129 wheel
#   torch 2.11.0 -> NO Windows cu129 wheel
#   torch 2.12.0 -> n/a (12.9 not in CUDA_ARCHES)
#   torch 2.12.1 -> NO Windows cu129 wheel
#   torch 2.13.0 -> NO Windows cu129 wheel
# The program marked 2.9.1/2.10.0/2.11.0 cu129 as Windows-supported until 2026-08-03;
# that was a false positive and has been corrected.



# "Metapackage" component versions per CUDA release version.
# Row-per-version (was column-per-version; transposed once the list grew past ~12).
# COMPLETE for every CUDA release from 11.8.0 onward (42 versions as of 2026-12-25).
# Every value was generated directly from the redistribution JSONs and re-verified
# (461 values, 0 mismatches, 2026-12-25; class 7). Regenerate rather than hand-edit —
# see the enumerate command in GROUND TRUTH SOURCES.
# There is no 12.7.x — NVIDIA never released it. 11.8.0 shows "-" for nvjitlink
# because nvJitLink did not exist until CUDA 12.0.
+--------+----------+----------+----------+----------+------------+------------+------------+------------+------------+----------+-----------+
| CUDA   | nvrtc    | runtime  | nvcc     | cupti    | cublas     | cufft      | curand     | cusolver   | cusparse   | nvtx     | nvjitlink |
+--------+----------+----------+----------+----------+------------+------------+------------+------------+------------+----------+-----------+
| 11.8.0 | 11.8.89  | 11.8.89  | 11.8.89  | 11.8.87  | 11.11.3.6  | 10.9.0.58  | 10.3.0.86  | 11.4.1.48  | 11.7.5.86  | 11.8.86  | -         |
| 12.0.0 | 12.0.76  | 12.0.107 | 12.0.76  | 12.0.90  | 12.0.1.189 | 11.0.0.21  | 10.3.1.50  | 11.4.2.57  | 12.0.0.76  | 12.0.76  | 12.0.76   |
| 12.0.1 | 12.0.140 | 12.0.146 | 12.0.140 | 12.0.146 | 12.0.2.224 | 11.0.1.95  | 10.3.1.124 | 11.4.3.1   | 12.0.1.140 | 12.0.140 | 12.0.140  |
| 12.1.0 | 12.1.55  | 12.1.55  | 12.1.66  | 12.1.62  | 12.1.0.26  | 11.0.2.4   | 10.3.2.56  | 11.4.4.55  | 12.0.2.55  | 12.1.66  | 12.1.55   |
| 12.1.1 | 12.1.105 | 12.1.105 | 12.1.105 | 12.1.105 | 12.1.3.1   | 11.0.2.54  | 10.3.2.106 | 11.4.5.107 | 12.1.0.106 | 12.1.105 | 12.1.105  |
| 12.2.0 | 12.2.91  | 12.2.53  | 12.2.91  | 12.2.60  | 12.2.1.16  | 11.0.8.15  | 10.3.3.53  | 11.5.0.53  | 12.1.1.53  | 12.2.53  | 12.2.91   |
| 12.2.1 | 12.2.128 | 12.2.128 | 12.2.128 | 12.2.131 | 12.2.4.5   | 11.0.8.91  | 10.3.3.129 | 11.5.1.129 | 12.1.2.129 | 12.2.128 | 12.2.128  |
| 12.2.2 | 12.2.140 | 12.2.140 | 12.2.140 | 12.2.142 | 12.2.5.6   | 11.0.8.103 | 10.3.3.141 | 11.5.2.141 | 12.1.2.141 | 12.2.140 | 12.2.140  |
| 12.3.0 | 12.3.52  | 12.3.52  | 12.3.52  | 12.3.52  | 12.3.2.9   | 11.0.11.19 | 10.3.4.52  | 11.5.3.52  | 12.1.3.153 | 12.3.52  | 12.3.52   |
| 12.3.1 | 12.3.103 | 12.3.101 | 12.3.103 | 12.3.101 | 12.3.4.1   | 11.0.12.1  | 10.3.4.101 | 11.5.4.101 | 12.2.0.103 | 12.3.101 | 12.3.101  |
| 12.3.2 | 12.3.107 | 12.3.101 | 12.3.107 | 12.3.101 | 12.3.4.1   | 11.0.12.1  | 10.3.4.107 | 11.5.4.101 | 12.2.0.103 | 12.3.101 | 12.3.101  |
| 12.4.0 | 12.4.99  | 12.4.99  | 12.4.99  | 12.4.99  | 12.4.2.65  | 11.2.0.44  | 10.3.5.119 | 11.6.0.99  | 12.3.0.142 | 12.4.99  | 12.4.99   |
| 12.4.1 | 12.4.127 | 12.4.127 | 12.4.131 | 12.4.127 | 12.4.5.8   | 11.2.1.3   | 10.3.5.147 | 11.6.1.9   | 12.3.1.170 | 12.4.127 | 12.4.127  |
| 12.5.0 | 12.5.40  | 12.5.39  | 12.5.40  | 12.5.39  | 12.5.2.13  | 11.2.3.18  | 10.3.6.39  | 11.6.2.40  | 12.4.1.24  | 12.5.39  | 12.5.40   |
| 12.5.1 | 12.5.82  | 12.5.82  | 12.5.82  | 12.5.82  | 12.5.3.2   | 11.2.3.61  | 10.3.6.82  | 11.6.3.83  | 12.5.1.3   | 12.5.82  | 12.5.82   |
| 12.6.0 | 12.6.20  | 12.6.37  | 12.6.20  | 12.6.37  | 12.6.0.22  | 11.2.6.28  | 10.3.7.37  | 11.6.4.38  | 12.5.2.23  | 12.6.37  | 12.6.20   |
| 12.6.1 | 12.6.68  | 12.6.68  | 12.6.68  | 12.6.68  | 12.6.1.4   | 11.2.6.59  | 10.3.7.68  | 11.6.4.69  | 12.5.3.3   | 12.6.68  | 12.6.68   |
| 12.6.2 | 12.6.77  | 12.6.77  | 12.6.77  | 12.6.80  | 12.6.3.3   | 11.3.0.4   | 10.3.7.77  | 11.7.1.2   | 12.5.4.2   | 12.6.77  | 12.6.77   |
| 12.6.3 | 12.6.85  | 12.6.77  | 12.6.85  | 12.6.80  | 12.6.4.1   | 11.3.0.4   | 10.3.7.77  | 11.7.1.2   | 12.5.4.2   | 12.6.77  | 12.6.85   |
| 12.8.0 | 12.8.61  | 12.8.57  | 12.8.61  | 12.8.57  | 12.8.3.14  | 11.3.3.41  | 10.3.9.55  | 11.7.2.55  | 12.5.7.53  | 12.8.55  | 12.8.61   |
| 12.8.1 | 12.8.93  | 12.8.90  | 12.8.93  | 12.8.90  | 12.8.4.1   | 11.3.3.83  | 10.3.9.90  | 11.7.3.90  | 12.5.8.93  | 12.8.90  | 12.8.93   |
| 12.8.2 | 12.8.93  | 12.8.90  | 12.8.93  | 12.8.90  | 12.8.5.5   | 11.3.3.83  | 10.3.9.90  | 11.7.3.90  | 12.5.8.93  | 12.8.90  | 12.8.93   |
| 12.9.0 | 12.9.41  | 12.9.37  | 12.9.41  | 12.9.19  | 12.9.0.13  | 11.4.0.6   | 10.3.10.19 | 11.7.4.40  | 12.5.9.5   | 12.9.19  | 12.9.41   |
| 12.9.1 | 12.9.86  | 12.9.79  | 12.9.86  | 12.9.79  | 12.9.1.4   | 11.4.1.4   | 10.3.10.19 | 11.7.5.82  | 12.5.10.65 | 12.9.79  | 12.9.86   |
| 12.9.2 | 12.9.86  | 12.9.79  | 12.9.86  | 12.9.79  | 12.9.2.10  | 11.4.1.4   | 10.3.10.19 | 11.7.5.82  | 12.5.10.65 | 12.9.79  | 12.9.86   |
| 13.0.0 | 13.0.48  | 13.0.48  | 13.0.48  | 13.0.48  | 13.0.0.19  | 12.0.0.15  | 10.4.0.35  | 12.0.3.29  | 12.6.2.49  | 13.0.39  | 13.0.39   |
| 13.0.1 | 13.0.88  | 13.0.88  | 13.0.88  | 13.0.85  | 13.0.2.14  | 12.0.0.61  | 10.4.0.35  | 12.0.4.66  | 12.6.3.3   | 13.0.85  | 13.0.88   |
| 13.0.2 | 13.0.88  | 13.0.96  | 13.0.88  | 13.0.85  | 13.1.0.3   | 12.0.0.61  | 10.4.0.35  | 12.0.4.66  | 12.6.3.3   | 13.0.85  | 13.0.88   |
| 13.0.3 | 13.0.88  | 13.0.96  | 13.0.88  | 13.0.85  | 13.1.1.3   | 12.0.0.61  | 10.4.0.35  | 12.0.4.66  | 12.6.3.3   | 13.0.85  | 13.0.88   |
| 13.1.0 | 13.1.80  | 13.1.80  | 13.1.80  | 13.1.75  | 13.2.0.9   | 12.1.0.31  | 10.4.1.34  | 12.0.7.41  | 12.7.2.19  | 13.1.68  | 13.1.80   |
| 13.1.1 | 13.1.115 | 13.1.80  | 13.1.115 | 13.1.115 | 13.2.1.1   | 12.1.0.78  | 10.4.1.81  | 12.0.9.81  | 12.7.3.1   | 13.1.115 | 13.1.115  |
| 13.1.2 | 13.1.115 | 13.1.80  | 13.1.115 | 13.1.115 | 13.2.2.2   | 12.1.0.78  | 10.4.1.81  | 12.0.9.81  | 12.7.3.1   | 13.1.115 | 13.1.115  |
| 13.2.0 | 13.2.51  | 13.2.51  | 13.2.51  | 13.2.23  | 13.3.0.5   | 12.2.0.37  | 10.4.2.51  | 12.1.0.51  | 12.7.9.17  | 13.2.20  | 13.2.51   |
| 13.2.1 | 13.2.78  | 13.2.75  | 13.2.78  | 13.2.75  | 13.4.0.1   | 12.2.0.46  | 10.4.2.55  | 12.2.0.1   | 12.7.10.1  | 13.2.75  | 13.2.78   |
| 13.2.2 | 13.2.86  | 13.2.86  | 13.2.86  | 13.2.86  | 13.4.1.3   | 12.2.0.57  | 10.4.2.66  | 12.2.0.11  | 12.7.10.12 | 13.2.86  | 13.2.86   |
| 13.3.0 | 13.3.33  | 13.3.29  | 13.3.33  | 13.3.35  | 13.5.1.27  | 12.3.0.29  | 10.4.3.29  | 12.2.2.18  | 12.8.1.7   | 13.3.29  | 13.3.33   |
| 13.3.1 | 13.3.33  | 13.3.29  | 13.3.73  | 13.3.75  | 13.6.0.2   | 12.3.0.29  | 10.4.3.29  | 12.2.6.9   | 12.8.2.51  | 13.3.29  | 13.3.33   |
| 13.4.1 | 13.4.59  | 13.4.49  | 13.4.59  | 13.4.58  | 13.7.0.27  | 12.4.0.34  | 10.4.4.49  | 12.3.2.15  | 12.8.6.49  | 13.4.49  | 13.4.52   |
| 13.4.2 | 13.4.92  | 13.4.92  | 13.4.92  | 13.4.92  | 13.8.0.4   | 12.4.0.43  | 10.4.4.72  | 12.3.4.7   | 12.8.6.72  | 13.4.92  | 13.4.92   |
| 13.4.3 | 13.4.92  | 13.4.92  | 13.4.92  | 13.4.92  | 13.8.0.4   | 12.4.0.43  | 10.4.4.72  | 12.3.5.3   | 12.8.6.72  | 13.4.92  | 13.4.92   |
| 13.5.0 | 13.5.37  | 13.5.37  | 13.5.37  | 13.5.25  | 13.10.0.20 | 12.5.0.14  | 10.4.5.25  | 12.4.1.2   | 12.9.4.2   | 13.5.25  | 13.5.37   |
| 13.5.1 | 13.5.79  | 13.5.76  | 13.5.79  | 13.5.76  | 13.11.0.59 | 12.5.0.65  | 10.4.5.76  | 12.4.2.4   | 12.9.8.2   | 13.5.76  | 13.5.79   |
+--------+----------+----------+----------+----------+------------+------------+------------+------------+------------+----------+-----------+
* Obtained from: https://developer.download.nvidia.com/compute/cuda/redist/redistrib_{X.Y.Z}.json
* Human-readable cross-check: https://docs.nvidia.com/cuda/archive/{X.Y.Z}/cuda-toolkit-release-notes/index.html
  NOTE: the docs archive LAGS the redist index by days on a fresh release (13.4.1
  was 404 there on its release day, while 13.3.1 was 200). A 404 here is NOT
  evidence against a release the redistribution index lists. The redist JSON is the
  authority; this link is a convenience.
* Column names map to JSON keys as: nvrtc=cuda_nvrtc, runtime=cuda_cudart, nvcc=cuda_nvcc,
  cupti=cuda_cupti, cublas=libcublas, cufft=libcufft, curand=libcurand,
  cusolver=libcusolver, cusparse=libcusparse, nvtx=cuda_nvtx, nvjitlink=libnvjitlink
* Patch releases often differ in only ONE component (13.0.2 -> 13.0.3 changes only
  cublas 13.1.0.3 -> 13.1.1.3; 12.8.1 -> 12.8.2 changes only cublas 12.8.4.1 -> 12.8.5.5;
  13.4.2 -> 13.4.3 changes only cusolver 12.3.4.7 -> 12.3.5.3).
  Do not assume a new patch version is a no-op, and do not assume it changed everything.
* Torch wheel refs (the subset that strictly must be present): 11.8.0, 12.4.1, 12.6.3,
  12.8.0, 12.8.1, 12.9.1, 13.0.0, 13.0.2, 13.0.3, 13.2.1, 13.2.2. Everything else is
  tracked because the table is intentionally COMPLETE from the floor onward.



*********************************************************
VERSION SCOPE POLICY  (what belongs in the program at all)
*********************************************************
# Set by the maintainer on 2026-08-03. Apply this when deciding whether a version
# you just discovered should be added.
#
# CUDA:  include EVERY release from 11.8.0 onward. 11.8.0 is the floor because it is
#        the oldest CUDA referenced anywhere in the program (torch 2.6.0/2.7.x cu118).
#        Do NOT add anything older than 11.8.0, even if a tracked torch version
#        supports it. If a torch release supports a pre-11.8 CUDA (e.g. 11.7), that
#        combination is deliberately OUT OF SCOPE and must not appear.
#
# ALL OTHER LIBRARIES: include every release from the oldest version currently
#        tracked, onward. Do not go back further than the existing floor; do not
#        leave holes above it. Current floors:
#            torch          2.6.0
#            torchvision    0.21.0
#            torchaudio     2.6.0   (maintenance; no release after 2.11.1)
#            triton         3.2.0
#            xformers       0.0.29.post2
#            mslk           1.0.0   (xformers' kernel package from 0.0.36; added
#                                    2026-11-20 by owner decision, no column of its own)
#            transformers   5.0.0   (5.x only, one row per minor; added 2026-11-22 by
#                                    owner decision)
#            onnxruntime-gpu 1.19.0 (first PyPI default built for CUDA 12 + cuDNN 9;
#                                    added 2026-11-22 by owner decision)
#            bitsandbytes   0.47.0
#            flash-attn     2.8.2   (both Linux and Windows tables)
#
# OUT OF SCOPE BY OWNER DECISION. These exist upstream but are deliberately NOT tracked.
# Do not report them as findings and do not propose adding them:
#   flash-attn-3   FlashAttention 3. On PyPI, and on PyTorch's cu126/cu128/cu129/cu130
#                  indexes (Windows wheels on cu126-cu129). Excluded 2026-10-05: the owner
#                  does not use it.
#   flash-attn-4   FlashAttention 4. Published as fa4-v4.0.0.betaNN GitHub prereleases on a
#                  weekly cadence, and as the flash-attn-4 PyPI project. Excluded 2026-11-06:
#                  nothing in the program displays FA4, so monitoring it produced no
#                  user-visible value. Do NOT check it and do NOT report it. FA2 is
#                  unaffected. FA2 and FA4 share one GitHub releases endpoint, so filter
#                  fa4-* tags out when enumerating FA2.
#   PyTorch triton The triton builds on download.pytorch.org/whl/triton/ (3.7.1/3.8.0
#                  differ from PyPI's files and add cp315). The Triton column and triton
#                  line use only PyPI's triton and triton-windows. Settled 2026-10-30: do
#                  not add --index-url to the triton line to reach cp315 for torch
#                  2.13/2.14, whose own metadata leaves triton out on Python 3.15.
#   NEW LIBRARIES (owner, 2026-11-22, replacing "the current scope is enough"): a library
#   may be added when the owner uses it, its builds depend on torch, CUDA, Python or
#   platform, and that can be checked from the source. The owner decides each one. A
#   package that a tracked library starts requiring is in scope (mslk, 2026-11-20).
#   Do not propose new platforms or hardware targets.
#
# The failure mode this policy exists to prevent: for a long time versions were added
# only when a scan happened to surface them, which silently left holes ABOVE the floor
# (CUDA 12.6.0/12.6.1/12.6.2, 12.9.0, 13.0.1 were all missing while 13.3.1 was present).
# Completeness is now checkable mechanically — see P17.



*********************************************************
DEFERRED — EXISTS UPSTREAM, DELIBERATELY NOT TRACKED YET
*********************************************************
# VERSION SCOPE POLICY says what belongs in the program. This register is its
# complement: releases that DO exist upstream, are in scope by version floor, and are
# still deliberately absent. Without it every audit re-discovers these and re-reports
# them as findings, and a reader who learns to skim findings will eventually skim a
# real one.
#
# Each entry carries a RE-CHECK TRIGGER: the specific condition that turns it from
# deferred into actionable. Delete the entry once its trigger fires and it is added.
#
# CURRENTLY EMPTY. The last entry, the flash-attention FA4 betas, was moved to OUT OF
# SCOPE BY OWNER DECISION on 2026-11-06 — nothing in the program displays FA4, so the
# weekly beta check produced a fresh non-finding every run and never anything else.
# An empty register here is a REAL STATE, not a missing section: it means every release
# that exists upstream and is in scope by version floor is also tracked. Keep the
# section. An audit reads all three scope registers by name and should find this one
# empty rather than absent, and the next genuinely-deferred release goes here.


************
cuDNN & CUDA
************
# Nvidia promises the CUDA 12.x build of any given cuDNN 9.x release is
# forward-compatible with all CUDA 12.x toolkits. No equivalent promise
# is published for CUDA 13.x.
+-------------------+---------------------------+----------------------+
| cuDNN Package     | CUDA Toolkit              | Windows Support      |
+-------------------+---------------------------+----------------------+
| 9.x for CUDA 13.x | 13.0-13.5 [4]             | Matrix says N/A [1]  |
| 9.x for CUDA 12.x | 12.0-12.6, 12.8, 12.9 [2] | Driver >= 527.41     |
|   + Blackwell GPU | 12.8, 12.9                | Driver >= 570.65 [3] |
+-------------------+---------------------------+----------------------+
[1] NVIDIA's support matrix lists the Windows driver as N/A for the CUDA 13.x
    build, yet NVIDIA publishes Windows CUDA 13 builds: windows-x86_64 cuda13 in
    the redistrib manifests and win_amd64 nvidia-cudnn-cu13 wheels, both from
    9.12.0 (2025-08-07; 9.11.x had no CUDA 13 build on any platform). Every
    Windows cu130/cu132 torch wheel bundles that build in torch/lib, and it runs
    (verified 2026-10-05, RTX 4090, driver 616.92). The matrix describes the
    standalone product only; it is not evidence about torch wheels (P21).
[2] CUDA 12.7 was never released by Nvidia, hence the gap.
[3] Blackwell (cc 10.0, 12.0) requires CUDA >= 12.8, Linux driver
    >= 570.26, Windows driver >= 570.65.
[4] Rubin (cc 10.7) is supported from cuDNN 9.26.0 and requires CUDA >= 13.4
    and Linux driver >= 615.71.09. CUDA 13.x build only; the matrix lists no
    Windows driver for it (see [1]).

* GPU floor: cuDNN 9.11+ requires Turing (cc 7.5). Volta, Pascal, and
  Maxwell were removed in 9.11.0 (Jul 2025); 9.10.2 is the last 9.x
  that supports them. For older hardware, use cuDNN 8.9.x.
* Linux driver minimums: >= 525.60.13 (CUDA 12.x build),
  >= 615.71.09 (CUDA 13.x build, as of cuDNN 9.26.0; it was >= 580.65.06
  through 9.25.1). NVIDIA gives ONE value for the whole 13.0-13.5 row, so it
  does not say whether a 580-series driver still works for 13.0-13.3.
* Recommended for tuning heuristics: cuDNN 9.29.0 + CUDA 13.5 (Linux).
  (Verbatim from the support matrix: "For best performance, the recommended
  configuration is cuDNN 9.29.0 with CUDA 13.5. This is the configuration used
  for tuning heuristics.")
* The 13.x row now reaches 13.5: the toolkit list is "13.5 13.4.1 13.4 13.3 13.2 13.1
  13.0" and "Supports static linking?" is 13.5 alone (measured 2026-11-20 on 9.28.1;
  the 9.28.0 page was revised in place to match, having listed 13.4.1 on 2026-11-06).
  Driver minimums and footnote [4] are unchanged from 9.26.0. Flattened to text, the
  static-linking entry reads like a repeated toolkit: parse the table <td> by <td>.
  Rows are <tr class="...">, so a regex on a literal <tr> matches nothing.
* Windows-only quirks: side-by-side install dropped in 9.10.0 (must
  manually delete prior C:\Program Files\NVIDIA\CUDNN\v9.x tree before
  upgrading); lib path moved from lib\ to lib\x64\ in 9.x; no static
  archives, no JIT meta-package, no ARM64 on Windows.
* The Windows driver column reads N/A for the CUDA 13.x build. That is NVIDIA's
  claim about the standalone product. NVIDIA nonetheless publishes Windows CUDA 13
  builds (redistrib manifests, nvidia-cudnn-cu13 win_amd64 wheels), and PyTorch's
  Windows cu130/cu132/cu134 wheels bundle them through torch 2.15.0 and install them
  from pip from torch 2.16.0. See GROUND TRUTH SOURCES and P21.

* taken from https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html
  Every release is also archived at a versioned URL:
    https://docs.nvidia.com/deeplearning/cudnn/backend/v{X.Y.Z}/reference/support-matrix.html
  X.Y.Z is the THREE-part docs version (v9.25.1), NOT the four-part PyPI version
  (9.25.1.1). A PyPI version in that slot 404s, which does not mean the archive is
  missing. When updating this section, diff "latest" cell by cell against the
  PREVIOUS release's archived page, not against what this file says. That proves
  which values changed in the new release and separates a real change from an old
  value that was misread. Parse the table <td> by <td>: flattened to text, the
  static-linking and compute-capability columns read like extra CUDA toolkit versions.
* current cuDNN release as of last check: 9.29.0.40 (2026-12-02, cu12 and cu13, not yanked)
  NOTE: 9.25.0.15 exists on PyPI but every file is YANKED — not a valid "latest".
  9.25.1.1 was the fixed republish of that yanked build. torch 2.14.0 and 2.14.1
  both pin 9.24.0.43 for cu130/cu132 and 9.10.2.21 for cu126. torch 2.15.0 pins
  9.26.0.51 on cu132/cu134, older than the newest release. torch 2.16.0 pins 9.28.1.4
  on cu132/cu134/cu135, on Linux and on Windows.
  9.26.1.1 (2026-10-07) is a back-patch of 9.26 published after 9.27.0.42; nothing pins it.


*****************************
WINDOWS-SPECIFIC LIMITATIONS
*****************************

# The only Windows limitation is a missing wheel:
#   "No Win wheel" - PyTorch does not build a Windows wheel for this arch at all. The
#                    download simply does not exist (HTTP 403 on the index).
# Through torch 2.15.0 every Windows wheel that exists bundles its own cuDNN in torch/lib,
# CUDA 13 included. From torch 2.16.0 pip installs cuDNN beside the wheel (P21).
# The cu130/cu132 rows read "No cuDNN" until 2026-10-05. That was WRONG (P21).
+--------+--------+-----------------------------------------------+
| Torch  | Wheel  | Windows Status                                |
+--------+--------+-----------------------------------------------+
| 2.16.0 | cu132  | Full support (cuDNN installed by pip)         |
| 2.16.0 | cu134  | Full support (cuDNN installed by pip)         |
| 2.16.0 | cu135  | Full support (cuDNN installed by pip)         |
| 2.15.0 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.15.0 | cu134  | Full support (cuDNN bundled in the wheel)     |
| 2.14.1 | cu126  | Full support                                  |
| 2.14.1 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.14.1 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.14.0 | cu126  | Full support                                  |
| 2.14.0 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.14.0 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.13.0 | cu126  | Full support                                  |
| 2.13.0 | cu129  | No Win wheel (12.9 excluded from Win build)   |
| 2.13.0 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.13.0 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.12.1 | cu126  | Full support                                  |
| 2.12.1 | cu129  | No Win wheel (12.9 excluded from Win build)   |
| 2.12.1 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.12.1 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.12.0 | cu126  | Full support                                  |
| 2.12.0 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.12.0 | cu132  | Full support (cuDNN bundled in the wheel)     |
| 2.11.0 | cu126  | Full support                                  |
| 2.11.0 | cu128  | Full support                                  |
| 2.11.0 | cu129  | No Win wheel (12.9 excluded from Win build)   |
| 2.11.0 | cu130  | Full support (cuDNN bundled in the wheel)     |
| 2.10.0 | cu126  | Full support                                  |
| 2.10.0 | cu128  | Full support                                  |
| 2.10.0 | cu129  | No Win wheel (12.9 excluded from Win build)   |
| 2.10.0 | cu130  | Full support (bundles cuDNN 9.12.0.46, P22)   |
| 2.9.1  | cu126  | Full support                                  |
| 2.9.1  | cu128  | Full support                                  |
| 2.9.1  | cu129  | No Win wheel (12.9 excluded from Win build)   |
| 2.9.1  | cu130  | Full support (bundles cuDNN 9.12.0.46, P22)   |
| 2.9.0  | cu126  | Full support                                  |
| 2.9.0  | cu128  | Full support                                  |
| 2.9.0  | cu129  | Full support † (wheel exists; not in the tag) |
| 2.9.0  | cu130  | Full support (bundles cuDNN 9.12.0.46, P22)   |
+--------+--------+-----------------------------------------------+
* The cuDNN a Windows wheel bundles matches the Linux pin in the Torch and CUDA table,
  EXCEPT on the rows that name a version: torch 2.9.0, 2.9.1 and 2.10.0 cu130 bundle
  9.12.0.46 (Linux pins 9.13.0.50 / 9.13.0.50 / 9.15.1.9). Outside this table, torch
  2.7.0 and 2.7.1 cu126 differ too: they bundle 9.7.1.26 (Linux pin 9.5.1.17). P22.
* The three cu129 rows for 2.9.1 / 2.10.0 / 2.11.0 read "Full support" until
  2026-08-03. That was WRONG — no Windows cu129 wheel has existed since torch 2.9.1.
  See the cu129-on-Windows history table in the Torch and CUDA section, and P1/P2.
* torch 2.8.0 cu129 DOES have a Windows wheel; the exclusion begins at 2.9.1.
* torch 2.9.0 cu129 also has a Windows wheel, but it is NOT in the v2.9.0 tagged
  matrix (P16), so it carries the "†" out_of_matrix marker. It was previously omitted
  from the program for exactly that reason — a false negative, now corrected.


****************************
Triton, Torch, and Python
****************************

# REPOSITORIES:
#   Original:  https://github.com/woct0rdho/triton-windows  (all releases up to v3.6.0-windows.post25)
#   Official:  https://github.com/triton-lang/triton-windows (v3.6.0-windows.post26 onwards)
#
# BRANCH STRUCTURE (same in both repos):
#   "release/X.Yx"          = upstream triton code (no Windows patches)
#   "release/X.Yx-windows"  = Windows-specific patches; releases are cut from here
#   "main-windows"          = development branch for Windows patches
#   "readme"                = standalone branch containing only the README
#
# RELEASE NAMING: vX.Y.Z-windows.postNN
#   The "postNN" number increments globally across ALL triton minor versions, not per-version.
#
# PYPI vs GITHUB:
#   Not all PyPI releases have a corresponding GitHub tag or release entry. For example,
#   3.2.0.post21 and 3.4.0.post21 exist on PyPI but have no GitHub tag. The maintainer
#   builds wheels from a release branch and uploads to PyPI without always creating a
#   GitHub release. PyPI is authoritative for what versions exist and can be pip installed.
#
# TORCH COMPATIBILITY:
#   Torch ↔ triton compatibility is determined at the MINOR version level (3.2, 3.3, etc.),
#   not at the post level. All post versions within a minor series (e.g., 3.2.0.post11
#   through 3.2.0.post21) share the same torch compatibility. Post versions differ only
#   in bug fixes and improvements (path handling, compiler detection, etc.).
#
# GROUND TRUTH FILES (in ground-truth/ folder):
#   README.md (from "readme" branch)  → torch ↔ triton version compatibility
#   nvidia-toolchain-version.json     → CUDA tool versions bundled inside each triton wheel
#   These two sources provide different (non-conflicting) information:
#   - The README defines which torch version works with which triton version.
#   - The JSON defines which CUDA tools are shipped inside the wheel.
#   The JSON lives on the release branch (e.g. release/3.2.x-windows) and applies to ALL
#   post versions built from that branch, including PyPI-only versions without GitHub tags.
#   TRAP: the README's own "nvidia-toolchain-version.json" link (under its ptxas table)
#   points at UPSTREAM triton-lang/triton @ main, not at a triton-windows release branch.
#   It returns 200 with the same key names but describes unreleased upstream state. On
#   2026-10-01 it read ptxas-blackwell 13.4.59 (the shipped 3.8.x wheels: 13.3.33) and had
#   no cupti-windows key and no windows-arm64 block. Following it would "correct" the 3.8.x
#   values below to wrong ones. Read triton-lang/triton-windows @ release/{X.Y}.x-windows
#   and ignore the README's link. The link is not new: it pointed at upstream main on
#   2026-05-27 already.
#   The triton-windows copies in ground-truth/ date from 2026-04-03. They record what
#   earlier claims were based on; they are NOT the baseline for spotting change. Compare
#   the live README against what THIS file claims instead. On 2026-09-29 an audit diffed
#   against the snapshot and reported the README's 2.12/2.13/2.14 rows, its Volta row and
#   the link above as new. All were live by 2026-09-09, and the notes below came from them.
#
# BUNDLED CUDA (from nvidia-toolchain-version.json on release/{X.Y}.x-windows):
#   3.2.x → CUDA 12.4 tools (ptxas 12.4.99, cudart 12.4.99)
#   3.3.x → CUDA 12.4 ptxas + 12.8 cudart (+ separate 12.8 ptxas for Blackwell)
#   3.4.x → CUDA 12.8 tools (ptxas 12.8.93, cudart 12.8.57)
#   3.5.x → CUDA 12.8 tools (identical to 3.4.x)
#   3.6.x → CUDA 12.8 tools (+ 12.9 ptxas for Blackwell)
#   3.7.x → MIXED 12.8 / 13.1 — NOT the same bundle as 3.3-3.6:
#             ptxas 12.8.93, cupti 12.8.90  (unchanged from 3.6.x)
#             ptxas-blackwell 13.1.80, cuobjdump 13.1.80, nvdisasm 13.1.80,
#             cudacrt 13.1.80, cudart 13.1.80
#   3.8.x → MIXED 12.8 / 12.9 / 13.3 — bumps ptxas and adds TWO NEW KEYS:
#             ptxas 12.9.86 (was 12.8.93), cupti 12.8.90 (unchanged from 3.7.x)
#             ptxas-blackwell 13.3.33 (was 13.1.80)
#             cuobjdump / nvdisasm / cudacrt / cudart 13.1.80 (unchanged)
#             cupti-windows 13.3.35, cupti-blackwell 13.3.35   <-- NEW KEYS in 3.8.x
#           The README summary table reads "3.8 | 12.9", true of the BASE ptxas only.
#           That JSON also carries a windows-arm64 block pulling CUDA 13.4 from
#           packages.nvidia.com/prerelease/ — prerelease, see P20, NOT a metapackage.
#   3.9.x → identical to 3.8.x except ptxas-blackwell 13.4.59 (was 13.3.33). The README
#           table reads "3.8 .. 3.9 | 12.9", the base ptxas only. Its windows-arm64
#           block pins CUDA 13.4 components instead of a prerelease installer.
#
#   CORRECTION (2026-08-03): this file previously said "3.7.x → CUDA 12.8 tools
#   (same bundle as 3.3-3.6)". That was WRONG. It came from the README's coarse
#   summary table, which still reads "3.3 .. 3.7 | 12.8" and has not been updated.
#   The JSON is ground truth; the README table lags. See P5.
#   Side-by-side for reference:
#     tool             3.6.x      3.7.x
#     ptxas            12.8.93    12.8.93
#     ptxas-blackwell  12.9.86    13.1.80
#     cuobjdump        12.8.55    13.1.80
#     nvdisasm         12.8.55    13.1.80
#     cudacrt          12.8.61    13.1.80
#     cudart           12.8.57    13.1.80
#     cupti            12.8.90    12.8.90

# Triton-windows releases and their torch compatibility.
# Obtained from: README.md on the "readme" branch of each repository (see above).
# The "Notes" column references specific post versions where a feature was introduced;
# these come from the README author (the maintainer) who knows which build added what.
+--------------------------+----------------+-------------------------------+
| Release                  | Compatible     | Notes                         |
+--------------------------+----------------+-------------------------------+
| v3.9.0-windows.post30    | torch>=2.15    | README maps torch 2.15 -> 3.9 |
| v3.8.0-windows.post29    | torch>=2.14    | README maps torch 2.14 -> 3.8 |
| v3.7.1-windows.post27    | torch>=2.12    | README maps torch 2.12 AND    |
| v3.7.0-windows.post26    | torch>=2.12    | 2.13 to triton 3.7            |
| v3.6.0-windows.postXX    | torch>=2.10    |                               |
| v3.5.x-windows.postXX    | torch>=2.9     | 3.5.0 adds fp8 on RTX 30xx    |
| v3.4.0-windows.post21    | torch>=2.8     |                               |
| v3.3.x-windows.postXX    | torch>=2.7     | 3.3.0 adds RTX 50xx support   |
| v3.2.0-windows.post21    | torch>=2.6     | fp8 on RTX 20xx               |
+--------------------------+----------------+-------------------------------+
* The "Compatible" column is a FLOOR marking where that series was introduced, NOT
  an open-ended range. The triton-windows README states each PyTorch minor version
  "is only guaranteed to work with a specific Triton minor version" and gives a
  strict 1:1 map: 2.6->3.2, 2.7->3.3, 2.8->3.4, 2.9->3.5, 2.10->3.6, 2.11->3.6,
  2.12->3.7, 2.13->3.7, 2.14->3.8, 2.15->3.9. Do NOT read "torch>=2.12" as "also
  works on 2.14"; the README's only >= claim is a caveat about forcing 3.2 on an old GPU.
* Turing (GTX 16xx/RTX 20xx) and Volta (V100) support was dropped in upstream
  Triton 3.3. If you must use Turing, stick with triton-windows 3.2.x.
  VERIFIED 2026-09-09 against primary sources, because a third-party wheel index
  (wildminder/AI-windows-whl) publishes a table claiming SM 7.5 is supported
  through 3.4.x. That table is wrong. Proof, in order of strength:
    1. triton-lang/triton PR #5066 'Deprecate MMAv1; fallback to FMA for
       computeCapability < 80', merge commit 7275ff72, merged 2024-11-05.
    2. Commit ancestry, not dates: compare v3.2.0...7275ff72 = DIVERGED
       (ahead_by 53) so it is NOT in 3.2.0; compare v3.3.0...7275ff72 =
       BEHIND (ahead_by 0) so it IS in 3.3.0. Tag DATES mislead here - v3.2.0
       was tagged 2025-01-22, after the 2024-11-05 merge, because the 3.2
       release branch was cut before the PR landed. Check ancestry, not dates.
    3. triton-windows README (readme branch) GPU table, which gives Volta its own
       row: 'Turing (sm75, GTX 16xx, RTX 20xx) | Yes in Triton 3.2', 'Volta (sm70,
       V100) | Yes in Triton 3.2', and 'Support for Volta and Turing was dropped
       since Triton 3.3'. All present in the live README on 2026-09-09; re-read
       2026-10-01, unchanged.
  NUANCE: 5066 removes the MMAv1 tensor-core path and falls back to FMA below
  SM 8.0. It is a capability removal the fork maintainer calls 'dropped', not a
  hard refusal to run.

# Torch hard-pins a specific triton version. This table comes from PyTorch's repo,
# not from triton-windows. The triton-windows README states that patch versions
# within a minor series are compatible (e.g. 3.5.0 and 3.5.1 both work with torch 2.9).
+-------+----------------------------+-------------+--------+
| Torch | CUDA                       | Triton Pin  | Sympy  |
+-------+----------------------------+-------------+--------+
| 2.16.0| cu132, cu134, cu135        | 3.9.0       | 1.13.3 |
| 2.15.0| cu132, cu134               | 3.9.0       | 1.13.3 |
| 2.14.1| cu126, cu130, cu132        | 3.8.0       | 1.13.3 |
| 2.14.0| cu126, cu130, cu132        | 3.8.0       | 1.13.3 |
| 2.13.0| cu126, cu129, cu130, cu132 | 3.7.1       | 1.13.3 |
| 2.12.1| cu126, cu129, cu130, cu132 | 3.7.1       | 1.13.3 |
| 2.12.0| cu126, cu130, cu132        | 3.7.0       | 1.13.3 |
| 2.11.0| cu126, cu128, cu129, cu130 | 3.6.0       | 1.13.3 |
| 2.10.0| cu126, cu128, cu129, cu130 | 3.6.0       | 1.13.3 |
| 2.9.1 | cu126, cu128, cu129, cu130 | 3.5.1       | 1.13.3 |
| 2.9.0 | cu126, cu128, cu129, cu130 | 3.5.0       | 1.13.3 |
| 2.8.0 | cu126, cu128, cu129        | 3.4.0       | 1.13.3 |
| 2.7.1 | cu118, cu126, cu128        | 3.3.1       | 1.13.3 |
| 2.7.0 | cu118, cu126, cu128        | 3.3.0       | 1.13.3 |
| 2.6.0 | cu118, cu124, cu126        | 3.2.0       | 1.13.1 |
+-------+----------------------------+-------------+--------+
* Triton pin from https://github.com/pytorch/pytorch/blob/main/.ci/docker/triton_version.txt
  (check the tagged release, e.g. v2.11.0, for each torch version)
* Sympy version from https://github.com/pytorch/pytorch/blob/main/.ci/docker/requirements-ci.txt
  (the program stores setup.py's spec, e.g. sympy>=1.13.3, since that is what a user
  installing torch actually resolves; requirements-ci.txt pins == for CI only)
* The CUDA column lists the wheel monikers built for that torch release on ANY platform.
  cu129 for 2.9.1+ is Linux-only — see the Windows-specific limitations section.
* Linux users install the upstream package: pip install triton==3.7.1
  Windows users install the fork with prefix matching, because every triton-windows
  release is a .postN: pip install "triton-windows==3.7.1.*"   (see P9)


*************************
Linux Flash Attention 2
*************************

# GROUND TRUTH: publish.yml from tagged releases in Dao-AILab/flash-attention
#   v2.8.3: https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/.github/workflows/publish.yml
#   v2.8.2: https://github.com/Dao-AILab/flash-attention/blob/v2.8.2/.github/workflows/publish.yml
# Ground truth files saved in: ground-truth/fa2_linux_publish_v2.8.3.yml, fa2_linux_publish_v2.8.2.yml
#
# FA2 has no hard torch version pin (setup.py says install_requires=["torch"]).
# The CI build matrix defines which torch versions are officially tested/built.
# cu12 builds use CUDA 12.9.1 (compiled once, compatible with all CUDA 12.x at runtime).
# v2.8.3 also ships cu13 wheels (torch 2.9/2.10, cp312) for use with CUDA 13.x torch.

# FA2 wheels are built for specific torch versions
+--------------+------------------------------------------------------+
| FA2 Version  | Compatibility (Linux)                                |
+--------------+------------------------------------------------------+
| v2.8.3.post2 | torch 2.4.0 + cuda 12.x + cp39-cp312                 |
| v2.8.3.post2 | torch 2.5.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3.post2 | torch 2.6.0 + cuda 12.6 only + cp39-cp313 (P11)      |
| v2.8.3.post2 | torch 2.7.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3.post2 | torch 2.8.0 + cuda 12.x + cp39-cp313                 |
+--------------+------------------------------------------------------+
| v2.8.3.post1 | torch 2.4.0 + cuda 12.x + cp39-cp312                 |
| v2.8.3.post1 | torch 2.5.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3.post1 | torch 2.6.0 + cuda 12.6 only + cp39-cp313 (P11)      |
| v2.8.3.post1 | torch 2.7.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3.post1 | torch 2.8.0 + cuda 12.x + cp39-cp313                 |
| v2.8.3.post1 | torch 2.9.1 + cuda 13.x + cp312 (x86_64, aarch64) *! |
+--------------+------------------------------------------------------+
| v2.8.3       | torch 2.4.0 + cuda 12.x + cp39-cp312                 |
| v2.8.3       | torch 2.5.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3       | torch 2.6.0 + cuda 12.6 only + cp39-cp313 (P11)      |
| v2.8.3       | torch 2.7.1 + cuda 12.x + cp39-cp313                 |
| v2.8.3       | torch 2.8.0 + cuda 12.x + cp39-cp313                 |
| v2.8.3       | torch 2.9.1 + cuda 12.x + cp312 (x86_64, aarch64) ** |
| v2.8.3       | torch 2.9.1 + cuda 13.x + cp312 (x86_64) **          |
| v2.8.3       | torch 2.10.0 + cuda 13.x + cp312 (x86_64,aarch64) ** |
+--------------+------------------------------------------------------+
| v2.8.2       | torch 2.4.0 + cuda 12.x + cp39-cp312                 |
| v2.8.2       | torch 2.5.1 + cuda 12.x + cp39-cp313                 |
| v2.8.2       | torch 2.6.0 + cuda 12.6 only + cp39-cp313 (P11)      |
| v2.8.2       | torch 2.7.1 + cuda 12.x + cp39-cp313                 |
+--------------+------------------------------------------------------+
Each wheel serves its whole torch minor; the program also lists the minor's other patch,
marked * (2.7.0, 2.9.0). See "assumed" in SCHEMA.
** torch 2.9.1/2.10.0 are NOT in the v2.8.3 publish.yml CI matrix (which only has up to
   2.8.0). These wheels were added to the GitHub release later (manually or via re-run),
   all after main's publish.yml began naming torch 2.9.1 (fbf24f6, 2025-11-13).
   The cu13 wheels (cp312) are for use with CUDA 13.x torch builds.
   This is the same out-of-matrix phenomenon as torch 2.9.0/cu129 (P7/P16), but it is
   NOT rendered with the "†" marker. The marker lives on torch_cuda rows, where the
   question is "does a wheel exist for this platform"; FA2 rows are already an explicit
   per-wheel enumeration built from the actual release assets, so every FA2 row is
   asset-verified by construction and a marker would be redundant. Do not "fix" this
   asymmetry by adding out_of_matrix to flash_attention_linux.

# 2.8.3.post1 — TWO TRAPS. Read before touching this data.
#
# TRAP 1 (coverage regression, see P8): post2 is now the LATEST version on PyPI, so
# `pip install flash-attn` resolves to it — but each post release has FEWER wheels.
# post1 DROPPED cu12torch2.9 and cu13torch2.10; post2 also dropped cu13torch2.9. Consequences:
#   - torch 2.10.0 users must use v2.8.3, NOT post1 or post2.
#   - torch 2.9.x + CUDA 12.x users must use v2.8.3, NOT post1 or post2.
#   - torch 2.9.x + CUDA 13.x works on v2.8.3 and post1, NOT post2.
# Asset counts: v2.8.3 = 53, v2.8.3.post1 = 50, v2.8.3.post2 = 48.
#
# TRAP 2 (filename version, see P6): within the post1 release the asset names are
# INCONSISTENT. The 48 cu12 assets are named "flash_attn-2.8.3.post1+cu12torch...",
# but the 2 cu13 assets are named "flash_attn-2.8.3+cu13torch2.9..." — i.e. the
# release version does NOT appear in those filenames. A URL builder that interpolates
# the FA2 version straight into the filename produces a 404 for exactly those wheels.
# This is why flash_attention_linux entries carry an optional "wheel_ver" field:
#   {"fa2": "2.8.3.post1", ..., "cuda": "13", "wheel_ver": "2.8.3"}
# post2 does not have this split: all 48 filenames carry "2.8.3.post2", so no wheel_ver.
#
# ABI note: post1 cu12 assets exist with BOTH cxx11abiTRUE and cxx11abiFALSE names; the
# cu13 assets are cxx11abiTRUE only. From torch 2.6 on both names are new-ABI builds
# (P11), so the builder always uses TRUE and gives old-ABI torch a source build.
#
# DECISION (2026-08-03): post1 IS tracked despite being a regression, because the
# program's first purpose is a comprehensive, honest compatibility map. Omitting the
# version that `pip install flash-attn` actually resolves to would (a) leave a user who
# already has post1 unable to find their combination, and (b) hide the very trap that
# makes this release dangerous — a torch 2.10 user reaching for "latest" gets nothing.


*************************
WINDOWS Flash Attention 2
*************************

# GROUND TRUTH: build-wheels.yml from kingbri1/flash-attention (main branch)
#   https://github.com/kingbri1/flash-attention/blob/main/.github/workflows/build-wheels.yml
# Ground truth file saved in: ground-truth/fa2_windows_build-wheels.yml
#
# NOTE: build-wheels.yml is a workflow_dispatch (manually triggered). The build matrix
# defines what WOULD be built, but actual release assets depend on which combinations
# were triggered. The table below reflects observed release assets, not the full matrix.
#
# The build-wheels.yml also builds Linux wheels (ubuntu-22.04), but those are separate
# from the official Dao-AILab Linux FA2 wheels built via publish.yml.
#
# LAST VERIFIED: December 19, 2026 (rows swept 2026-12-19, class 6) — still v2.8.3 (17 assets, published 2025-08-16);
# no newer kingbri1 release exists. Data below re-confirmed unchanged.
# Windows FA2 compatibility data may be outdated. The table below was last verified
# against release assets on the date above. Check kingbri1/flash-attention releases
# for the latest available wheels.

# FA2 wheels are built for specific torch versions
+--------------+------------------------------------------------------+
| FA2 Version  | Compatibility (Windows)                              |
+--------------+------------------------------------------------------+
| v2.8.3       | torch 2.9.1*+ cuda 12.8 + cp310-cp313                |
| v2.8.3       | torch 2.9.0 + cuda 12.8 + cp310-cp313                |
| v2.8.3       | torch 2.8.0 + cuda 12.8 + cp310-cp313                |
| v2.8.3       | torch 2.7.1*+ cuda 12.8 + cp310-cp313                |
| v2.8.3       | torch 2.7.0 + cuda 12.8 + cp310-cp313                |
| v2.8.3       | torch 2.6.0 + cuda 12.4 + cp311 only                 |
+--------------+------------------------------------------------------+
| v2.8.2       | torch 2.8.0 + cuda 12.8 + cp310-cp313                |
| v2.8.2       | torch 2.7.1*+ cuda 12.8 + cp310-cp313                |
| v2.8.2       | torch 2.7.0 + cuda 12.8 + cp310-cp313                |
| v2.8.2       | torch 2.6.0 + cuda 12.4 + cp310-cp313                |
+--------------+------------------------------------------------------+
* = Assumed compatible (patch version, not officially tested)
* https://github.com/kingbri1/flash-attention


**************
Xformers
**************

# GROUND TRUTH (per tagged release, e.g. v0.0.35):
#   Torch version:  the `for torch_version in [...]` loop in .github/workflows/wheels.yml
#                   (NOT CU_VERSIONS, which is the CUDA moniker list below)
#   FA2 range:      FLASH_VER_MIN / FLASH_VER_LAST in xformers/ops/fmha/flash.py, spelled two
#                   ways: a tuple literal, FLASH_VER_MIN = (2, 7, 1), through v0.0.31.post1,
#                   and FLASH_VER_MIN = parse_version("2.7.1") from v0.0.32 on. Parse both;
#                   a search for one form finds nothing on 5 of the 13 tracked tags.
#   CUDA monikers:  CU_VERSIONS list in .github/workflows/wheels.yml
# Ground truth files saved in: ground-truth/xformers_wheels_*.yml, xformers_flash_*.py, xformers_cuda_*.yml
#
# CUDA COLUMN: Shows which CU monikers have xformers wheels, expressed as the
# corresponding torch CUDA version for that moniker (for matching against torch_cuda).
# The actual build toolkit (from setup-build-cuda/action.yml) may differ; notably,
# cu126 builds use CUDA 12.8.1 toolkit from v0.0.31+ to avoid Flash3 segfault.
# Every moniker with a wheel is listed. cu118 has Linux wheels for 0.0.29.post2 through
# 0.0.31.post1 and none from 0.0.32 on; it has no win_amd64 wheel at or above the floor
# (hence no_win_cuda). Measured from the cu118 index listing 2026-12-11.
#
# Starting with v0.0.35, xformers declares torch>=2.10 (upward compatible).
# v0.0.34 pyproject.toml says torch>=2.10, but the published PyPI wheel metadata
# pins torch==2.10.0 (exact). Only v0.0.35+ truly allows torch>=2.10. See P10.
#
# As of 2026-08-29, v0.0.35 is still the latest STABLE release (only 0.0.35.devNNNN
# builds since — see P4). Because it declares torch>=2.10, it upward-covers torch
# 2.11 / 2.12.x / 2.13.0 with no data change needed. Caveat for users: no xformers
# wheel has actually been BUILT against 2.12.x or 2.13.0, so those combinations rely
# on the declared floor rather than a tested build.

# ---- MSLK: xformers 0.0.36 (2026-11-13) CHANGED WHAT HAS TO BE CHECKED ----
# From 0.0.36 xformers is ONE pure-Python wheel (py3-none-any) that requires mslk
# (meta-pytorch/MSLK), where every compiled kernel now lives. Consequences:
#   - An xformers wheel on an index proves nothing. The same wheel is uploaded to every
#     CUDA and ROCm index. The CUDA / Python / platform axes are mslk's.
#   - wheels.yml has no torch loop or CU_VERSIONS, and flash.py is a re-export shim with
#     no FLASH_VER_MIN/LAST. Empty results there are correct, not a parse failure.
#   - mslk on PyPI is a 0.0.0 placeholder. Real builds (1.0.0+, local version +cuXXX)
#     are only on download.pytorch.org/whl/{moniker}/mslk/.
#   - The install line uses --index-url, so pip needs an mslk wheel on the SAME moniker
#     for the platform and Python, or the install fails. The program hides 0.0.36 there.
#   - mslk declares no torch requirement, so pip takes the newest mslk on the index.
#     Each mslk targets one torch release (table below). On a mismatch xformers still
#     works on CUDA but in mslk's slower python-only mode, with a warning (release
#     notes). The program marks those rows and pins the matching mslk where one exists.
#   - The program's mslk[] list must equal the table below. Re-swept 2026-12-09, 30/30 cells. Verified 2026-11-20: every
#     row on both platforms against the live listings, 123 install commands resolved.
# mslk wheels, x86_64, measured from the index listings 2026-11-20:
+-------+--------+----------------------------------------+--------------+
| mslk  | Torch  | Linux monikers (Python)                | Windows      |
+-------+--------+----------------------------------------+--------------+
| 1.4.0 | 2.15.x | cu130, cu132, cu134 (3.11-3.15)        | cu132, cu134 |
| 1.3.0 | 2.13.x | cu130, cu132 (3.10-3.14)               | cu130, cu132 |
| 1.2.0 | 2.12.x | cu130, cu132 (3.10-3.14)               | none         |
| 1.1.1 | 2.11.x | cu126, cu128, cu130 (3.10-3.14)        | none         |
| 1.1.0 | 2.11.x | cu126, cu128, cu129, cu130 (3.10-3.14) | none         |
| 1.0.0 | 2.10.x | cu126, cu128, cu129, cu130 (3.10-3.14) | none         |
+-------+--------+----------------------------------------+--------------+
* No mslk targets torch 2.14.x or 2.16.x, and the cu135 index has no mslk at all (403,
  2026-12-20). Windows wheels are py3-none-win_amd64 (any Python);
  Linux wheels are per-Python, so a cp-cp regex drops every Windows wheel.
* Net effect per moniker (any mslk version): cu126/cu128/cu129 Linux 3.10-3.14, no
  Windows; cu130/cu132 Linux 3.10-3.15 and Windows; cu134 Linux 3.11-3.15 and Windows.
* RE-CHECK EVERY RUN: a new mslk wheel can open a moniker, platform or Python (Windows
  cu13x wheels appeared between 2026-11-17 and 11-19).

+------------------+--------+---------------+--------------------------------+
| Xformers Version | Torch  |      FA2      |             CUDA               |
+------------------+--------+---------------+--------------------------------+
| v0.0.36          | 2.10.0 | n/a           | follows mslk — see MSLK above  |
| v0.0.35          | 2.10.0 | 2.7.1 - 2.8.4 | 12.6.3, 12.8.1, 13.0.0         |
| v0.0.34          | 2.10.0 | 2.7.1 - 2.8.4 | 12.6.3, 12.8.1, 13.0.0         |
| v0.0.33.post2    | 2.9.1  | 2.7.1 - 2.8.4 | 12.6.3, 12.8.1, 13.0.0         |
| v0.0.33.post1    | 2.9.0  | 2.7.1 - 2.8.4 | 12.6.3, 12.8.1, 13.0.0         |
| v0.0.33          | 2.9.0  | 2.7.1 - 2.8.4 | 12.6.3, 12.8.1, 13.0.0         |
| v0.0.32.post2    | 2.8.0  | 2.7.1 - 2.8.2 | 12.6.3, 12.8.1, 12.9.1         |
| v0.0.32.post1    | 2.8.0  | 2.7.1 - 2.8.2 | 12.6.3, 12.8.1, 12.9.1         |
| v0.0.32          | 2.8.0  | 2.7.1 - 2.8.2 | 12.6.3, 12.8.1, 12.9.1  * BUG  |
| v0.0.31.post1    | 2.7.1  | 2.7.1 - 2.8.0 | 11.8.0, 12.6.3, 12.8.0         |
| v0.0.31          | 2.7.1  | 2.7.1 - 2.8.0 | 11.8.0, 12.6.3, 12.8.0         |
| v0.0.30          | 2.7.0  | 2.7.1 - 2.7.4 | 11.8.0, 12.6.3, 12.8.0         |
| v0.0.29.post3    | 2.6.0  | 2.7.1 - 2.7.2 | 11.8.0, 12.4.1, 12.6.3         |
| v0.0.29.post2    | 2.6.0  | 2.7.1 - 2.7.2 | 11.8.0, 12.4.1, 12.6.3         |
+------------------+--------+---------------+--------------------------------+
* Torch support: torch_version in wheels.yml build matrix (tagged release)
* FA2 support: FLASH_VER_MIN / FLASH_VER_LAST in xformers/ops/fmha/flash.py (tagged release)
* CUDA monikers: CU_VERSIONS in wheels.yml; versions shown are torch's CUDA for each moniker
* v0.0.32 has been DELETED from PyPI, not merely yanked (checked 2026-09-11):
  /pypi/xformers/0.0.32/json returns 404, and the version is absent from both the
  project JSON and the simple index. A yanked release still returns 200 with
  yanked: true (cuDNN 9.25.0.15 is a live example). Only 0.0.32.post1 and .post2
  remain, on PyPI and on the PyTorch wheel index alike. This note used to say "YANKED";
  whether 0.0.32 was yanked first and deleted later cannot be established, because the
  Wayback Machine has no capture of it. Either way its removal corroborates the "BUG"
  marker on that row. It is deliberately KEPT in the program: a user may already have it
  installed and needs to find out it is the bad one. No user impact: the install-command
  builder emits the first (newest) version in a cell, 0.0.32.post2, from the PyTorch
  index. A completeness audit per P17 will report 0.0.32 as "tracked but not upstream"
  — that is expected, not a defect.
* The xformers list is complete from the 0.0.29.post2 floor onward (audited 2026-08-29).
* xformers and bitsandbytes matrix values (torch, CUDA, FA2 range, Python) re-derived
  2026-12-11: 0 mismatches apart from the cu118 Linux cells, added that day (class 8).


**************
Bitsandbytes
**************

# GROUND TRUTH: python-package.yml from tagged releases in bitsandbytes-foundation/bitsandbytes
#   e.g. https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/.github/workflows/python-package.yml
# Ground truth files saved in: ground-truth/bnb_python-package_*.yml
#
# CUDA versions come from the cuda_version matrix in the build-cuda job (0.48.0 on). At
# 0.47.0 the job is build-shared-libs-cuda; the whole job layout was renamed at 0.48.0.
# The same matrix builds for Linux (ubuntu), Windows (windows-2025), and ARM.
#
# Python: Wheels are tagged py3 (Python-version agnostic). The supported Python
# range comes from requires-python in pyproject.toml, not the CI matrix.
# v0.51.0: requires-python >= 3.10 (classifiers: 3.10-3.14)
# v0.50.1: requires-python >= 3.10 (classifiers: 3.10-3.14)
# v0.50.0: requires-python >= 3.10 (classifiers: 3.10-3.14)
# v0.49.x: requires-python >= 3.10 (classifiers: 3.10-3.14)
# v0.48.x: requires-python >= 3.9  (classifiers: 3.9-3.13)
# v0.47.0: requires-python >= 3.9  (classifiers: 3.9-3.13)
#
# v0.50.0 SHRANK the CUDA matrix — another case of a newer release covering LESS
# (see P8). Versus v0.49.2:
#   DROPPED: 12.0.1, 12.2.2, 12.3.2, 12.5.1, 12.9.1
#   ADDED:   13.2.0
#   KEPT:    11.8.0, 12.1.1, 12.4.1, 12.6.3, 12.8.1, 13.0.2
# The 12.9.1 drop matters: a user on torch cu129 (2.9.1 / 2.10.0 / 2.11.0 / 2.12.1 /
# 2.13.0, all Linux) has NO matching bitsandbytes 0.50.x or 0.51.0 build and must stay
# on 0.49.x. The gap introduced in 0.50.0 persists through 0.51.0.
# v0.50.x wheels: manylinux_2_24 x86_64/aarch64, win_amd64, win_arm64, macos arm64.
#
# v0.50.1 and v0.50.2 are pure republishes as far as this program is concerned: the
# cuda_version list is byte-identical across 0.50.0 / 0.50.1 / 0.50.2, and pyproject.toml
# is byte-identical across all three (sha256 d88a6f7fd14f5226438a2cab4b48ace737b998fc5444
# bcbb972e6586ec8ce676 for 0.50.1 and 0.50.2). Each row is a straight copy of the 0.50.0
# row. Three consecutive releases with an unchanged build matrix is the normal pattern
# here, not a parsing error — re-verify with a diff rather than assuming a copy is wrong.
#
# v0.51.0 (2026-12-11) ENDS that run. Its matrix, read from the win_amd64 and manylinux
# x86_64 wheels (libbitsandbytes_cuda118/124/126/128/130/132/134/135) and from build-cuda:
#   DROPPED: 12.1.1      ADDED: 13.4.3, 13.5.0      MOVED: 13.0.2 -> 13.0.3, 13.2.0 -> 13.2.1
# Do not copy the 0.50.2 row forward. It is the first release with a build for torch
# 2.15.0 cu134 (shown as 0.51.0~, since torch's cu134 is CUDA 13.4.1).
#
# TRAP (0.50.1 and 0.50.2 ONLY) — do NOT add CUDA 13.4.0 to cuda_metapackages. In those
# two releases the build-cuda job carries an extra matrix entry that is NOT part of the tracked matrix:
#     include:
#       - os: windows-11-vs2026-arm
#         cuda_version: "13.4.0"
# That is a Windows-on-ARM (win_arm64) build for NVIDIA RTX/DGX Spark. Per
# .github/scripts/install-cuda-woa.ps1 it installs a PREVIEW toolkit from
# packages.nvidia.com/prerelease/cuda/13.4.0/... , not a released one. 13.4.0 is
# absent from the CUDA redistribution index (404), so there is no redistrib JSON to
# source component versions from. See P20.
# STILL TRUE as of 2026-09-09: 13.4.0 remains a 404. CUDA 13.4.1 DID release and
# is tracked, but that does not retroactively make 13.4.0 real - do not treat the
# existence of 13.4.1 as licence to add the 13.4.0 seen in this CI file.
# The program's bitsandbytes CUDA column tracks the Windows x64 matrix, which that
# entry does not change.
# At 0.51.0 the mechanism is gone: install-cuda-woa.ps1 is 404 at the tag, and the include:
# block names 13.4.3 and 13.5.0, which are in the base list and in the redistribution
# index. Those are real; 13.4.0 is still a 404 and must still never be added.

+------------------+-----------------------------------------------+----------------------+
| bitsandbytes     | CUDA versions (Windows wheels)                | Python (all rows)    |
+------------------+-----------------------------------------------+----------------------+
| v0.51.0          | 11.8.0, 12.4.1, 12.6.3, 12.8.1, 13.0.3,       | 3.10, 3.11, 3.12,    |
|                  | 13.2.1, 13.4.3, 13.5.0                        | 3.13, 3.14           |
|                  | (12.1.1 dropped; still NO 12.9.1)             | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.50.2          | 11.8.0, 12.1.1, 12.4.1, 12.6.3, 12.8.1,       | 3.10, 3.11, 3.12,    |
|                  | 13.0.2, 13.2.0                                | 3.13, 3.14           |
|                  | (identical to 0.50.1; still NO 12.9.1)        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.50.1          | 11.8.0, 12.1.1, 12.4.1, 12.6.3, 12.8.1,       | 3.10, 3.11, 3.12,    |
|                  | 13.0.2, 13.2.0                                | 3.13, 3.14           |
|                  | (identical to 0.50.0; still NO 12.9.1)        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.50.0          | 11.8.0, 12.1.1, 12.4.1, 12.6.3, 12.8.1,       | 3.10, 3.11, 3.12,    |
|                  | 13.0.2, 13.2.0                                | 3.13, 3.14           |
|                  | (NO 12.9.1 — dropped this release)            | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.49.2          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.10, 3.11, 3.12,    |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.13, 3.14           |
|                  | 13.0.2                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.49.1          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.10, 3.11, 3.12,    |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.13, 3.14           |
|                  | 13.0.2                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.49.0          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.10, 3.11, 3.12,    |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.13, 3.14           |
|                  | 13.0.2                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.48.2          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.9, 3.10, 3.11,     |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.12, 3.13           |
|                  | 13.0.1                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.48.1          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.9, 3.10, 3.11,     |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.12, 3.13           |
|                  | 13.0.1                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.48.0          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.9, 3.10, 3.11,     |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1,       | 3.12, 3.13           |
|                  | 13.0.1                                        | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+
| v0.47.0          | 11.8.0, 12.0.1, 12.1.1, 12.2.2, 12.3.2,       | 3.9, 3.10, 3.11,     |
|                  | 12.4.1, 12.5.1, 12.6.3, 12.8.1, 12.9.1        | 3.12, 3.13           |
|                  |                                               | (py3 wheel)          |
+------------------+-----------------------------------------------+----------------------+

******************
ONNX Runtime GPU
******************

# Added 2026-11-22 by owner decision. PyPI package onnxruntime-gpu, from the 1.19.0 floor.
#
# GROUND TRUTH, in the order to trust it:
#   1. PyPI wheel tags per release: which Pythons and platforms exist.
#        https://pypi.org/pypi/onnxruntime-gpu/json
#   2. Each release's own requires_dist "cuda"/"cudnn" extras (from 1.21.0): the CUDA major
#      it was built for. 1.21.0-1.26.0 name nvidia-*-cu12 ~=12.0; 1.27.0 names
#      nvidia-*-cu13 ~=13.0; 1.28.0 on name nvidia-cuda-runtime ~=13.0 (no -cu13 suffix)
#      and nvidia-cudnn-cu13 ~=9.0. Read the major ONLY from nvidia-cuda-nvrtc,
#      nvidia-cuda-runtime and nvidia-cudnn: nvidia-cufft ~=12.0 and nvidia-curand ~=10.0 are
#      those libraries' own versions and appear unchanged in CUDA 13 builds.
#        https://pypi.org/pypi/onnxruntime-gpu/{VER}/json
#   3. The wheel itself: the NEEDED entries of capi/libonnxruntime_providers_cuda.so in a
#      Linux wheel (libcudart.so.12 through 1.26.0, libcudart.so.13 from 1.27.0). Read by
#      HTTP Range; the first 4 MiB of the member is enough.
#   4. The requirements tables, for the minor-version floor only:
#        https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
#
# THE RULE THE PROGRAM APPLIES (get_ort_for_cuda_python). A release shows in a torch row when:
#   - its CUDA major equals the torch wheel's, and the torch wheel's CUDA major.minor is at
#     or above the CUDA it was built with; and
#   - it has a wheel for the row's Python (the lists are the same on both platforms so far).
# Source, verbatim from the requirements page: "ONNX Runtime built with CUDA 12.8 require
# CUDA 12.8 or newer; ONNX Runtime built with CUDA 13.0 require CUDA 13.0 or newer", and
# "The onnxruntime-gpu package is designed to work seamlessly with PyTorch, provided both
# are built against the same major version of CUDA and cuDNN." Every tracked torch row and
# every tracked release uses cuDNN 9, so cuDNN never decides a cell.
# So torch cu124/cu126 rows get 1.19.x-1.20.x only, cu128/cu129 rows get up to 1.26.0, and
# every CUDA 13 row gets 1.27.0 on. cu118 rows get none: CUDA 11 builds are not on PyPI.
#
+--------------+------------+-----------------+----------------------------+
| ONNX Runtime | Released   | Built with CUDA | Python (Linux and Windows) |
+--------------+------------+-----------------+----------------------------+
| v1.32.0      | 2026-11-13 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.31.1      | 2026-10-26 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.31.0      | 2026-10-09 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.30.0      | 2026-09-10 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.29.0      | 2026-08-17 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.28.0      | 2026-07-25 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.27.0      | 2026-06-18 | 13.0            | 3.11, 3.12, 3.13, 3.14     |
| v1.26.0      | 2026-05-08 | 12.8            | 3.11, 3.12, 3.13, 3.14     |
| v1.25.1      | 2026-04-27 | 12.8            | 3.11, 3.12, 3.13, 3.14     |
| v1.25.0      | 2026-04-22 | 12.8            | 3.11, 3.12, 3.13, 3.14     |
| v1.24.4      | 2026-03-17 | 12.8            | 3.11, 3.12, 3.13, 3.14     |
| v1.24.1      | 2026-02-05 | 12.8            | 3.11, 3.12, 3.13, 3.14     |
| v1.23.2      | 2025-10-22 | 12.8            | 3.10, 3.11, 3.12, 3.13     |
| v1.23.0      | 2025-09-25 | 12.8            | 3.10, 3.11, 3.12, 3.13     |
| v1.22.0      | 2025-05-09 | 12.8            | 3.10, 3.11, 3.12, 3.13     |
| v1.21.1      | 2025-04-18 | 12.8            | 3.10, 3.11, 3.12, 3.13     |
| v1.21.0      | 2025-03-07 | 12.8            | 3.10, 3.11, 3.12, 3.13     |
| v1.20.2      | 2025-03-07 | 12.x            | 3.10, 3.11, 3.12, 3.13     |
| v1.20.0      | 2024-11-01 | 12.x            | 3.10, 3.11, 3.12, 3.13     |
| v1.19.2      | 2024-09-04 | 12.x            | 3.8, 3.9, 3.10, 3.11, 3.12 |
| v1.19.0      | 2024-08-16 | 12.x            | 3.8, 3.9, 3.10, 3.11, 3.12 |
+--------------+------------+-----------------+----------------------------+
* "Built with CUDA": 12.x for 1.19-1.20 is the docs' wording (no stated minor floor), so the
  program treats those as any CUDA 12.
* The install line is `pip install onnxruntime-gpu=={newest}` from PyPI, with a comment to
  import torch first. onnxruntime.preload_dlls() exists from 1.21.0.
* Re-swept 2026-12-27 (class 10): 21 releases, 42 Python cells, the CUDA major of each from
  requires_dist and from the wheels of 1.26.0, 1.27.0, 1.28.0 and 1.32.0, 260 derived cells, 0 mismatches.
* Verified 2026-11-22: every row on both platforms against live PyPI (0 mismatches), 28
  distinct install commands resolved, 168 download wheels resolved, older cells unchanged.
#
# TRAPS:
#   - The docs tables LAG. On 2026-11-22 they stopped at 1.30.x while 1.31.0, 1.31.1 and
#     1.32.0 were on PyPI. A release missing from the docs is not a release without a rule;
#     read its requires_dist and its wheel.
#   - requires_python is not the wheel list. 1.24.1 declares >=3.10 but ships cp311-cp314.
#     Read the wheel tags.
#   - From 1.28.0 the provider library no longer lists libcudnn or libcufft in NEEDED, and a
#     scan past the first few MiB also finds stray "libcudart.so.12" strings in 13.x builds.
#     Read NEEDED from the start of the file, and take cuDNN from requires_dist.
#   - aarch64 wheels exist from 1.29.0 (manylinux_2_34_aarch64). A platform test for "linux"
#     counts them; match x86_64.
#   - 1.27.0 on also have separate CUDA 12 builds, but not on PyPI. They are out of scope,
#     like the CUDA 11 feed. The program tracks the PyPI package only.
#   - No release has a Python 3.15 wheel yet. Expect one; when it appears the Python lists
#     change and the 3.15 rows gain a cell.

**************
Transformers
**************

# Added 2026-11-22 by owner decision. PyPI package transformers, 5.x only, from 5.0.0.
# ONE ROW PER MINOR, holding that minor's LAST PATCH. torch and python have only ever changed
# at a .0 release (checked across all 50 stable 5.x releases, 2026-12-15). peft HAS changed at
# a patch (5.10.4 and 5.12.1 raised it to 0.19.0) and is NOT monotonic (5.11.0 and 5.12.0 need
# only 0.18.2). Holding the last patch is still right, but never infer a patch's requirements
# from its minor's .0 release. When a new patch of a minor appears, replace that row's version
# and re-read its peft floor.
#
# GROUND TRUTH. For torch and python the two sources below must agree. For peft, the ONLY
# authority is MIN_PEFT_VERSION (it is what the runtime check enforces); the dependency table
# reads lower on 5.6.0-5.12.0 and gave six wrong rows until 2026-12-03. Read all of it from
# the release's WHEEL on PyPI, which also covers the releases that have no git tag:
#   1. PyPI metadata per release: requires_python, and the "torch" extra in requires_dist.
#        https://pypi.org/pypi/transformers/{VER}/json
#   2. The release's own source: "torch", "python" and "peft" in
#        https://raw.githubusercontent.com/huggingface/transformers/v{VER}/src/transformers/dependency_versions_table.py
#      and the runtime gate in src/transformers/utils/import_utils.py (torch_version >= ...),
#      plus MIN_PEFT_VERSION in src/transformers/integrations/peft.py.
#
# THE RULE THE PROGRAM APPLIES (get_transformers_for_torch_python): a release shows when the
# row's torch major.minor is at or above torch_min and its Python is at or above python_min.
# The wheel is py3-none-any, so there is no platform or CUDA axis and no upper Python bound.
# peft_min is shown in the tooltip and the install comment only. It is enforced at runtime,
# not by pip, so no resolver catches it.
#
+--------------+------------+----------+-----------+---------+
| Transformers | Released   | torch >= | Python >= | peft >= |
+--------------+------------+----------+-----------+---------+
| v5.27.1      | 2026-12-11 | 2.6      | 3.11      | 0.22.0  |
| v5.26.0      | 2026-12-04 | 2.6      | 3.11      | 0.22.0  |
| v5.25.1      | 2026-12-02 | 2.6      | 3.11      | 0.22.0  |
| v5.24.1      | 2026-11-24 | 2.6      | 3.11      | 0.22.0  |
| v5.23.0      | 2026-11-13 | 2.6      | 3.11      | 0.20.0  |
| v5.22.2      | 2026-11-06 | 2.6      | 3.11      | 0.20.0  |
| v5.21.1      | 2026-10-29 | 2.6      | 3.11      | 0.20.0  |
| v5.20.2      | 2026-10-19 | 2.6      | 3.10      | 0.20.0  |
| v5.19.0      | 2026-10-06 | 2.5      | 3.10      | 0.20.0  |
| v5.18.0      | 2026-09-30 | 2.5      | 3.10      | 0.20.0  |
| v5.17.0      | 2026-09-09 | 2.5      | 3.10      | 0.19.1  |
| v5.16.1      | 2026-08-26 | 2.5      | 3.10      | 0.19.1  |
| v5.15.1      | 2026-08-19 | 2.5      | 3.10      | 0.19.1  |
| v5.14.1      | 2026-07-16 | 2.4      | 3.10      | 0.19.1  |
| v5.13.1      | 2026-07-11 | 2.4      | 3.10      | 0.19.1  |
| v5.12.1      | 2026-06-15 | 2.4      | 3.10      | 0.19.0  |
| v5.11.0      | 2026-06-10 | 2.4      | 3.10      | 0.18.2  |
| v5.10.4      | 2026-06-15 | 2.4      | 3.10      | 0.19.0  |
| v5.9.0       | 2026-05-20 | 2.4      | 3.10      | 0.18.2  |
| v5.8.1       | 2026-05-13 | 2.4      | 3.10      | 0.18.2  |
| v5.7.0       | 2026-04-28 | 2.4      | 3.10      | 0.18.2  |
| v5.6.2       | 2026-04-23 | 2.4      | 3.10      | 0.18.2  |
| v5.5.4       | 2026-04-13 | 2.4      | 3.10      | 0.18.0  |
| v5.4.0       | 2026-03-27 | 2.4      | 3.10      | 0.18.0  |
| v5.3.0       | 2026-03-04 | 2.4      | 3.10      | 0.18.0  |
| v5.2.0       | 2026-02-16 | 2.4      | 3.10      | 0.18.0  |
| v5.1.0       | 2026-02-05 | 2.4      | 3.10      | 0.18.0  |
| v5.0.0       | 2026-01-26 | 2.2      | 3.10      | 0.18.0  |
+--------------+------------+----------+-----------+---------+
* With the torch floor at 2.6.0, torch_min decides no cell today: every tracked torch meets
  2.6. Python decides them: 3.9 rows get nothing, 3.10 rows stop at 5.20.2, 3.11 and up get
  everything. The next torch_min bump will start removing releases from the oldest torch rows.
* 5.27.1 (2026-12-11) replaced 5.27.0 on 2026-12-15; its torch, Python and peft floors, read
  from its wheel, are identical. 50 stable 5.x releases, 28 minors.
* Verified 2026-12-31 from the wheels of all 50 stable 5.x releases: torch_min and python_min
  agree with PyPI metadata on every one; peft_min is MIN_PEFT_VERSION on all 28 rows (six
  rows were corrected 2026-12-03). Every cell and install line re-checked against live PyPI (class 11).
#
# TRAPS:
#   - Not every release has a git tag. 5.10.4 and 5.21.0 are on PyPI with no tag, so their
#     raw source URLs 404. Read the wheel. Do not fall back to the previous patch's source:
#     5.10.2 says peft 0.18.2 where 5.10.4 says 0.19.0. A 404 is not evidence of a fake release.
#   - requires_dist lists torch only under the "torch" extra. A parser that skips lines
#     carrying "extra ==" finds no torch requirement at all.
#   - 4.x is out of scope (floor 5.0.0), which is why Python 3.9 rows are empty.
"""