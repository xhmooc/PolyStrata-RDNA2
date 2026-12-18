# PolyStrata-RDNA2 — Windows / ROCm gfx1031 build guide

This repository is a fork of PolyStrata `0.2.20-poly.15` that merges the
[Strata-gfx1030](https://github.com/jstamagal/Strata-gfx1030) RDNA2 work
(engine `0.1.75.2`) plus a few RDNA2 defaults from
[NoTensorStrata](https://github.com/fgroo/NoTensorStrata).

The RDNA2-specific changes are gated to `gfx103x` (RX 6000 / RDNA2) and are
enabled automatically on those cards. RDNA3 / RDNA4 upstream paths remain in
the tree; they can be compiled with `-Architecture`, but this fork has only
been validated on RDNA2 (RX 6750 GRE 10 GB / gfx1031).

## Why a custom build is needed

Upstream `hip-compile` presets target `gfx1100;gfx1201`. A binary built that
way fails on RDNA2 cards with `copy2: device kernel image is invalid`.
Build with `gfx1031` (or your exact `gfx10xx` target).

## Prerequisites

- Windows 10/11 x64
- AMD RDNA2 GPU with a ROCm/HIP-capable driver
- Visual Studio Build Tools 2022 with the C++ toolset (MSVC `14.44+` tested)
  and Windows 10/11 SDK (`10.0.22621.0` tested)
- [AMD ROCm "TheRock"](https://github.com/ROCm/TheRock) Windows package
  (tested with ROCm 10 / clang in `<rocm>\lib\llvm\bin`)
- CMake `>= 4.4` (3.24 minimum) and Ninja on `PATH` (or pass `-Cmake`, `-Ninja`)
- Optional but required for the production KVMem stack: KVMem source
  (`git clone https://github.com/kvmem/kvmem`), point `-KvmemSourceDir` to its
  `kvmem` subdirectory

## Build

From the repository root:

```powershell
.\scripts\windows\build-rdna2.ps1 `
    -RocmPath    'C:\path\to\rocm' `
    -KvmemSourceDir 'C:\path\to\kvmem\kvmem' `
    -Architecture gfx1031 `
    -Jobs 6
```

What it does:

1. Sets `HIP_PATH`, `HIP_PLATFORM=amd`, `INCLUDE`, `LIB`, and `PATH` for
   ROCm clang + MSVC + Windows SDK + Ninja.
2. Configures `engine/` with the `hip-compile` preset, overriding
   `CMAKE_HIP_ARCHITECTURES` (default `gfx1031`) and the ROCm clang compilers.
3. Builds the `strata-poly` target.

Output: `engine\build\hip-compile\strata-poly.exe`

Useful switches:

- `-Clean` — delete the build directory before configuring (use when changing
  architecture or after switching toolchains)
- `-ConfigureOnly` — configure only, check the environment
- `-NoReconfigure` — skip configure and reuse the existing cache
- `-BuildDir <dir>` — configure/build in a separate directory
- `-Architecture 'gfx1100;gfx1201'` — build for other arches (not validated by
  this fork)
- `-MsvcRoot`, `-WindowsSdkRoot`, `-Cmake`, `-Ninja` — override auto-detection

If CMake picks a stale cache with different toolchain paths, run once with
`-Clean`.

## What was changed relative to upstream PolyStrata

- Engine merge: `jstamagal/Strata-gfx1030` (engine `0.1.75.2`) full RDNA2 set
  (new kernels `head_wide`, `route_plan`, `node_fuse`, `dense_i8`, `moe_q4`,
  `moe_mmq`; RDNA2 switches in `native_mmvq.cu`, `iq_kernels.cu`,
  `fused_gr.cu`, `prefill.cpp`, `verify.cpp`, etc.).
- `apply_arch_defaults()` wired into `engine/src/poly/main.cpp`; on gfx103x
  the RDNA2 switch group is enabled automatically. Disable with
  `STRATA_GFX103X_DEFAULTS=0` or `STRATA_GFX103X_EXPERIMENTAL=0`.
- NoTensorStrata reference bits: `gfx_arch_is_discrete_rdna2()`, RDNA KQ
  default policy (`STRATA_RDNA_KQ_GFX1030=0` to disable), and extra gfx103x
  defaults (`STRATA_FUSE_HITS`, `STRATA_HC_PERSIST`, `STRATA_ROUTE_WIN`,
  `STRATA_SMALL_UNR=3`, `STRATA_GDN_SPLIT`, `STRATA_CVEC_FUSE`).
- PolyStrata's `src/poly/*` (including Qwen4 / KVMem adapters), `poly_*.cmake`,
  and `STRATA_KVMEM_SOURCE_DIR` integration are preserved.

## Runtime notes

- KVMem frontend `v0.20.poly2` or `v0.20.poly1` is separate software; copy
  `strata-poly.exe` into its `workers\polystrata\` directory (back up the old
  one first).
- The engine is built for `gfx1031` only; do not reuse the upstream prebuilt
  Windows `gfx1100;gfx1201` binaries on RDNA2.
- Optional local KVMem patch for image-only requests (auto-fills the default
  query `请描述这张图片。`): `patches/kvmem/0001-image-only-default-query.patch`
  applies to `kvmem/app/kvmem-v0.20.poly2/backends/polystrata/serve/kvmem.py`.

## License

MIT. See `LICENSE` for upstream Strata and PolyStrata copyrights. RDNA2 fork
work is derived from `jstamagal/Strata-gfx1030`; NoTensorStrata is referenced
for a small set of default switches.
