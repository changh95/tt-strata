# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

def rules(ctx):
    # tt-strata Q-L U1-2 (tt-lab upstream 295d6b3): no floating-point contraction on the host. GNU modes let GCC fuse any multiply
    # and add, and -march=x86-64-v3 has FMA, so host arithmetic depended on the compiler. Fused ops only where the source calls
    # std::fma (requant's exponent choice, which keeps the .ttq bytes it always had).
    compile_opts = [
        '-O3', '-std=gnu++20', '-ffp-contract=off', '-I_out',
        '-Wall', '-Wextra', '-Wpedantic', '-Wconversion', '-Wshadow', '-Werror', '-Wno-unused-parameter',
    ]
    if ctx.host.arch == 'x86_64':
        compile_opts += ['-march=x86-64-v3']

    # tt-strata Q-L B3: the batch_mtp P2P+pull stress helper (TT_BM_FLAG_P2P_PULL_STRESS) is opt-in so the serving image keeps
    # its code room: `--env TT_BM_PULL_STRESS=1` builds it into the firmware and lets the host accept TT_Q38_P2P_PULL_STRESS.
    pull_stress_opts = ['-DTT_BM_WITH_PULL_STRESS=1'] if ctx.env.get('TT_BM_PULL_STRESS', '0') == '1' else []
    # tt-strata Q-L U2-0: per-core prefill flash counters (opt-in probe build: `--env TT_PF_FLASH_PROBE=1`; firmware and host).
    if ctx.env.get('TT_PF_FLASH_PROBE', '0') == '1':
        pull_stress_opts = pull_stress_opts + ['-DTT_PF_WITH_FLASH_PROBE=1']
    # tt-strata Q-D D2-a: the IQ decode bench (`--env TT_BM_IQDEC=1`): TT_BM_OP_IQDEC_TEST in the batch_mtp test image (which then
    # drops the other component-test ops) and `qwen38-bm-check --only iqdec` on the host. Serving images are unchanged.
    if ctx.env.get('TT_BM_IQDEC', '0') == '1':
        pull_stress_opts = pull_stress_opts + ['-DTT_BM_WITH_IQDEC_TEST=1']
    compile_opts += pull_stress_opts

    sfpi_path = ctx.env.get('SFPI_PATH', ctx.path.expanduser('~/sfpi-7.76.0'))
    sfpi_gxx = f'{sfpi_path}/compiler/bin/riscv-tt-elf-g++'
    sfpi_objcopy = f'{sfpi_path}/compiler/bin/riscv-tt-elf-objcopy'

    cpp_files = ['main.cpp', 'gguf.cpp', 'tokenizer.cpp', 'tensor.cpp', 'requant.cpp', 'qwen38_ref.cpp',
                 'qwen38_check.cpp', 'qwen38_check_p2.cpp', 'qwen38_check_p3.cpp', 'qwen38_dev.cpp',
                 'qwen38_dec_check.cpp', 'qwen38_dec_dev.cpp', 'qwen38_bm_check.cpp', 'qwen38_bm_dev.cpp',
                 'qwen38_pf_check.cpp', 'qwen38_pf_dev.cpp', 'qwen38_sample_check.cpp', 'qwen38_grammar_check.cpp',
                 'qwen38_t5_check.cpp', 'qwen38_vision.cpp', 'qwen38_serve.cpp', 'tt_backend.cpp', 'unicode.cpp',
                 'ds41_bm_check.cpp', 'ds41_run.cpp']
    # Host libraries that tests link and model repositories build on, outside the tt-lab binary.
    library_files = ['chat.cpp', 'json.cpp', 'sampling.cpp', 'serve.cpp', 'session.cpp']
    for file in library_files:
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        ctx.rule(o_file, f'src/{file}', cmd=['g++', *compile_opts, '-MMD', '-c', f'src/{file}', '-o', o_file],
                 depfile=o_file.replace('.o', '.d'))
    o_files = ['_out/json.o']
    for file in cpp_files:
        src_file = f'src/{file}'
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        d_file = o_file.replace('.o', '.d')
        inputs = [src_file]
        extra_opts = []
        if file == 'tt_backend.cpp':
            inputs += ['_out/brisc.inc', '_out/erisc_qb2.inc', '_out/brisc_mm.inc', '_out/trisc0_mm.inc',
                       '_out/trisc1_mm.inc', '_out/trisc2_mm.inc', '_out/brisc_hostread.inc']
            # tt-strata Q-L B0: the device-pull probe (src/hostread_bench.h) is built into the tt-lab binary only, not into
            # libstrata_lab.so's tt_backend.o below.
            extra_opts = ['-DTT_LAB_HOSTREAD_BENCH']
        if file == 'qwen38_check.cpp' or file == 'qwen38_dev.cpp':
            inputs += ['_out/brisc_qwen38.inc']
        if file == 'qwen38_dec_check.cpp':
            inputs += ['_out/brisc_qwen38_decode.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'qwen38_bm_check.cpp':
            # tt-strata Q-L A3: bench/component-test ops live in brisc_qwen38_batch_mtp_test.inc so the serving image has room.
            inputs += ['_out/brisc_qwen38_batch_mtp_test.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'ds41_run.cpp':
            inputs += ['_out/brisc_ds41_bm.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'ds41_bm_check.cpp':
            # tt-strata Q-D D3: the DeepSeek decode test image for `tt-lab ds41-bm-check`.
            inputs += ['_out/brisc_ds41_bm_test.inc', '_out/brisc_ds41_bm.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'qwen38_bm_dev.cpp':
            inputs += ['_out/brisc_qwen38_batch_mtp.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'qwen38_pf_check.cpp':
            inputs += ['_out/brisc_qwen38_prefill.inc', '_out/trisc0_pf.inc', '_out/trisc1_pf.inc', '_out/trisc2_pf.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'qwen38_sample_check.cpp' or file == 'qwen38_grammar_check.cpp':
            inputs += ['_out/brisc_qwen38_decode.inc']
            extra_opts = ['-ffp-contract=off']
        if file == 'qwen38_pf_dev.cpp' or file == 'qwen38_t5_check.cpp' or file == 'qwen38_serve.cpp':
            inputs += ['_out/brisc_qwen38_prefill.inc', '_out/trisc0_pf.inc', '_out/trisc1_pf.inc', '_out/trisc2_pf.inc',
                       '_out/brisc_qwen38_decode.inc', '_out/brisc_qwen38_batch_mtp.inc', '_out/brisc_switch_stub.inc']
            extra_opts = ['-ffp-contract=off']
        if file.startswith('qwen38_check'):
            extra_opts = ['-ffp-contract=off']
        cmd = ['g++', *compile_opts, *extra_opts, '-MMD', '-c', src_file, '-o', o_file]
        ctx.rule(o_file, inputs, cmd=cmd, depfile=d_file)
        o_files += [o_file]

    matvec_objects = []
    for isa in ('v3', 'v4'):
        obj = f'_out/tt_matvec_{isa}.o'
        ctx.rule(obj, 'src/tt_matvec.cpp',
                 cmd=['g++', *compile_opts, f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD',
                      '-c', 'src/tt_matvec.cpp', '-o', obj], depfile=obj.replace('.o', '.d'))
        matvec_objects.append(obj)
    o_files += matvec_objects

    # tt-strata Q-L B3 (H2): Strata's CPU expert kernels (upstream src/kernels/cpu with the native ggml-cpu rows and the vendored
    # third_party/strata-ggml, all unmodified) for the CPU expert lane, static and position-independent, built by Strata's own
    # CMake (tools/build_cpu_kernels.sh: cmake + ninja into _out/cpuk). Strata's headers are -isystem, so tt-lab's -Werror
    # warnings stay on for src/qwen38_cpu_lane_pool*.cpp only.
    cpuk_libs = ['_out/cpuk/libstrata_kernels_cpu.a', '_out/cpuk/ggml/src/libggml-cpu.a', '_out/cpuk/ggml/src/libggml-base.a']
    ctx.rule(['_out/cpuk.stamp', *cpuk_libs], 'tools/build_cpu_kernels.sh',
             cmd=['bash', 'tools/build_cpu_kernels.sh', '_out/cpuk.stamp'])
    lane_opts = ['-isystem', '../../../../include', '-isystem', '../../../../third_party/strata-ggml/ggml/include']
    ctx.rule('_out/ds41_iqtab.o', 'src/ds41_iqtab.cpp', cmd=['g++', *compile_opts, *lane_opts, '-isystem', '../../../../third_party/strata-ggml/ggml/src',
             '-MMD', '-c', 'src/ds41_iqtab.cpp', '-o', '_out/ds41_iqtab.o'], depfile='_out/ds41_iqtab.d')
    for file in ['qwen38_cpu_lane_pool.cpp', 'qwen38_cpu_lane_pool_test.cpp', 'ds41_lane.cpp']:
        o_file = f'_out/{file.replace(".cpp", ".o")}'
        ctx.rule(o_file, f'src/{file}', cmd=['g++', *compile_opts, *lane_opts, '-MMD', '-c', f'src/{file}', '-o', o_file],
                 depfile=o_file.replace('.o', '.d'))
    # tt-strata Q-D D5-2: the pooled DeepSeek lane against D3-4's one-call-an-expert path, bit for bit, and their times (host only)
    ctx.rule('_out/ds41_lane_test.o', 'src/ds41_lane_test.cpp',
             cmd=['g++', *compile_opts, *lane_opts, '-MMD', '-c', 'src/ds41_lane_test.cpp', '-o', '_out/ds41_lane_test.o'],
             depfile='_out/ds41_lane_test.d')
    ctx.rule('_out/test-ds41-lane', ['_out/ds41_lane_test.o', '_out/ds41_lane.o', *cpuk_libs],
             cmd=['g++', *compile_opts, '_out/ds41_lane_test.o', '_out/ds41_lane.o', *cpuk_libs, '-o', '_out/test-ds41-lane', '-lpthread', '-lm'])
    lane_test_objects = ['_out/qwen38_cpu_lane_pool_test.o', '_out/qwen38_cpu_lane_pool.o']
    ctx.rule('_out/test-cpu-lane-pool', [*lane_test_objects, *cpuk_libs],
             cmd=['g++', *compile_opts, *lane_test_objects, *cpuk_libs, '-o', '_out/test-cpu-lane-pool', '-lpthread', '-lm'])

    # tt-lab links the lane pool too: its `serve` builds the same engine (qwen38_engine.h registers the pool when the lane is on).
    target = '_out/tt-lab'
    tt_lab_inputs = [*o_files, '_out/qwen38_cpu_lane_pool.o', '_out/ds41_lane.o', '_out/ds41_iqtab.o']
    ctx.rule(target, [*tt_lab_inputs, *cpuk_libs],
             cmd=['g++', *compile_opts, *tt_lab_inputs, *cpuk_libs, '-o', target, '-ldl', '-lpthread', '-lm'])

    test_o_files = ['_out/tests.o', '_out/tensor.o', '_out/gguf.o', '_out/requant.o', '_out/qwen38_ref.o', '_out/json.o', '_out/sampling.o',
                    '_out/session.o', '_out/unicode.o']
    ctx.rule('_out/tests.o', 'src/tests.cpp',
             cmd=['g++', *compile_opts, '-MMD', '-c', 'src/tests.cpp', '-o', '_out/tests.o'],
             depfile='_out/tests.d')

    # Strata's engine shell (tt/engine/engine_lab.py, `--backend lab`): the C API in tt/lab/capi over UnifiedEngine, as a shared
    # library that exports only the strata_lab_* calls. Its objects are built again with -fPIC into _out/pic/ (tt-lab's own objects
    # stay as they are), each with the flags tt-lab's binary gives it; the C API with the serving firmware images and
    # -ffp-contract=off, as src/qwen38_serve.cpp has them.
    capi_dir = '../../capi'
    serve_incs = ['_out/brisc_qwen38_prefill.inc', '_out/trisc0_pf.inc', '_out/trisc1_pf.inc', '_out/trisc2_pf.inc',
                  '_out/brisc_qwen38_decode.inc', '_out/brisc_qwen38_batch_mtp.inc', '_out/brisc_switch_stub.inc']
    backend_incs = ['_out/brisc.inc', '_out/erisc_qb2.inc', '_out/brisc_mm.inc', '_out/trisc0_mm.inc',
                    '_out/trisc1_mm.inc', '_out/trisc2_mm.inc']
    pic_objects = []
    for file in ['tt_backend.cpp', 'json.cpp', 'unicode.cpp', 'requant.cpp', 'tensor.cpp', 'gguf.cpp', 'qwen38_ref.cpp']:
        o_file = f'_out/pic/{file.replace(".cpp", ".o")}'
        inputs = [f'src/{file}'] + (backend_incs if file == 'tt_backend.cpp' else [])
        ctx.rule(o_file, inputs, cmd=['g++', *compile_opts, '-fPIC', '-fvisibility=hidden', '-MMD', '-c', f'src/{file}',
                                      '-o', o_file], depfile=o_file.replace('.o', '.d'))
        pic_objects.append(o_file)
    for isa in ('v3', 'v4'):
        o_file = f'_out/pic/tt_matvec_{isa}.o'
        ctx.rule(o_file, 'src/tt_matvec.cpp',
                 cmd=['g++', *compile_opts, '-fPIC', '-fvisibility=hidden', f'-march=x86-64-{isa}', '-Wno-psabi', '-MMD', '-c',
                      'src/tt_matvec.cpp',
                      '-o', o_file], depfile=o_file.replace('.o', '.d'))
        pic_objects.append(o_file)
    # tt-strata Q-D D4a: the DeepSeek side (strata_lab_ds41.h: ds41_serve.h over ds41_engine.h, the brisc_ds41_bm image) is in
    # the same translation unit; its lane, codebooks and tt-lab's Sampler are linked in
    ds41_capi_deps = [f'{capi_dir}/strata_lab_ds41.h', '_out/brisc_ds41_bm.inc', 'src/ds41_serve.h', 'src/ds41_engine.h', 'src/ds41_lane.h',
                      'src/ds41_prefix_tier.h', 'src/sampling.h']
    ctx.rule('_out/pic/strata_lab.o', [f'{capi_dir}/strata_lab.cpp', f'{capi_dir}/strata_lab.h', *serve_incs, *ds41_capi_deps],
             cmd=['g++', *compile_opts, '-ffp-contract=off', '-fPIC', '-fvisibility=hidden', '-Isrc', f'-I{capi_dir}', '-MMD', '-c',
                  f'{capi_dir}/strata_lab.cpp', '-o', '_out/pic/strata_lab.o'], depfile='_out/pic/strata_lab.d')
    pic_objects.append('_out/pic/strata_lab.o')
    ctx.rule('_out/pic/qwen38_cpu_lane_pool.o', 'src/qwen38_cpu_lane_pool.cpp',
             cmd=['g++', *compile_opts, *lane_opts, '-fPIC', '-fvisibility=hidden', '-MMD', '-c', 'src/qwen38_cpu_lane_pool.cpp',
                  '-o', '_out/pic/qwen38_cpu_lane_pool.o'], depfile='_out/pic/qwen38_cpu_lane_pool.d')
    pic_objects.append('_out/pic/qwen38_cpu_lane_pool.o')
    ctx.rule('_out/pic/ds41_lane.o', 'src/ds41_lane.cpp',
             cmd=['g++', *compile_opts, *lane_opts, '-fPIC', '-fvisibility=hidden', '-MMD', '-c', 'src/ds41_lane.cpp',
                  '-o', '_out/pic/ds41_lane.o'], depfile='_out/pic/ds41_lane.d')
    ctx.rule('_out/pic/ds41_iqtab.o', 'src/ds41_iqtab.cpp',
             cmd=['g++', *compile_opts, *lane_opts, '-isystem', '../../../../third_party/strata-ggml/ggml/src', '-fPIC',
                  '-fvisibility=hidden', '-MMD', '-c', 'src/ds41_iqtab.cpp', '-o', '_out/pic/ds41_iqtab.o'], depfile='_out/pic/ds41_iqtab.d')
    ctx.rule('_out/pic/sampling.o', 'src/sampling.cpp',
             cmd=['g++', *compile_opts, '-fPIC', '-fvisibility=hidden', '-MMD', '-c', 'src/sampling.cpp', '-o', '_out/pic/sampling.o'],
             depfile='_out/pic/sampling.d')
    pic_objects += ['_out/pic/ds41_lane.o', '_out/pic/ds41_iqtab.o', '_out/pic/sampling.o']
    ctx.rule('_out/libstrata_lab.so', [*pic_objects, *cpuk_libs],
             cmd=['g++', *compile_opts, '-shared', '-fPIC', '-Wl,--no-undefined', '-Wl,-soname,libstrata_lab.so',
                  '-Wl,--exclude-libs,ALL', *pic_objects, *cpuk_libs, '-o', '_out/libstrata_lab.so', '-ldl', '-lpthread', '-lm'])

    target = '_out/test-core'
    ctx.rule(target, test_o_files, cmd=['g++', *compile_opts, *test_o_files, '-o', target])

    ctx.rule('_out/serve_test.o', 'tests/serve.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/serve.cpp', '-o', '_out/serve_test.o'],
             depfile='_out/serve_test.d')
    serve_objects = ['_out/serve_test.o', '_out/serve.o', '_out/chat.o', '_out/json.o', '_out/sampling.o',
                     '_out/tokenizer.o', '_out/unicode.o', '_out/gguf.o', '_out/tensor.o']
    ctx.rule('_out/test-serve', serve_objects, cmd=['g++', *compile_opts, *serve_objects, '-o', '_out/test-serve'])

    ctx.rule('_out/host_dispatch.o', 'tests/host_dispatch.cpp',
             cmd=['g++', *compile_opts, '-Isrc', '-MMD', '-c', 'tests/host_dispatch.cpp',
                  '-o', '_out/host_dispatch.o'], depfile='_out/host_dispatch.d')
    dispatch_objects = ['_out/host_dispatch.o', '_out/tensor.o', *matvec_objects]
    ctx.rule('_out/test-host-dispatch', dispatch_objects,
             cmd=['g++', *compile_opts, *dispatch_objects, '-o', '_out/test-host-dispatch'])

    sfpi_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=fast',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
    ]
    ctx.rule('_out/kernels_sfpu.inc', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '-o', '_out/kernels_sfpu.inc'])
    ctx.rule('_out/kernels_sfpu.effects', ['src/kernels.sfpu', 'tools/sfpu.py'],
             cmd=['python3', 'tools/sfpu.py', 'src/kernels.sfpu', '--effects', '-o', '_out/kernels_sfpu.effects'])
    ctx.rule('_out/brisc.elf', ['src/brisc_entry.S', 'src/brisc.cpp', 'src/brisc.ld', '_out/kernels_sfpu.inc'],
             cmd=[sfpi_gxx, *sfpi_opts, '-I_out', '-MMD', '-MF', '_out/brisc.d', '-nostdlib',
                  '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc.elf', 'src/brisc_entry.S', 'src/brisc.cpp'],
             depfile='_out/brisc.d')
    ctx.rule('_out/brisc.bin', '_out/brisc.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/brisc.elf', '_out/brisc.bin'])
    ctx.rule('_out/brisc.inc', '_out/brisc.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc.inc"])

    erisc_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin',
        '-march=rv32im_zicsr', '-mabi=ilp32',
    ]
    ctx.rule('_out/erisc_qb2.elf', ['src/erisc_entry.S', 'src/erisc_qb2.cpp', 'src/erisc.ld', 'src/erisc.h',
                                    'src/qb2_eth.h'],
             cmd=[sfpi_gxx, *erisc_opts, '-I_out', '-MMD', '-MF', '_out/erisc_qb2.d', '-nostdlib',
                  '-Wl,-T,src/erisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/erisc_qb2.elf', 'src/erisc_entry.S', 'src/erisc_qb2.cpp'],
             depfile='_out/erisc_qb2.d')
    ctx.rule('_out/erisc_qb2.bin', '_out/erisc_qb2.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/erisc_qb2.elf', '_out/erisc_qb2.bin'])
    ctx.rule('_out/erisc_qb2.inc', '_out/erisc_qb2.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/erisc_qb2.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/erisc_qb2.inc"])

    ctx.rule('_out/brisc_mm.elf', ['src/brisc_entry.S', 'src/brisc_mm.cpp', 'src/brisc.ld', 'src/mm_bench.h',
                                   'src/fw.h', 'src/ckernel_ops.h'],
             cmd=[sfpi_gxx, *sfpi_opts, '-I_out', '-MMD', '-MF', '_out/brisc_mm.d', '-nostdlib',
                  '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc_mm.elf', 'src/brisc_entry.S', 'src/brisc_mm.cpp'],
             depfile='_out/brisc_mm.d')
    ctx.rule('_out/brisc_mm.bin', '_out/brisc_mm.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/brisc_mm.elf', '_out/brisc_mm.bin'])
    ctx.rule('_out/brisc_mm.inc', '_out/brisc_mm.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_mm.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_mm.inc"])

    # tt-strata Q-L B0: the device-pull probe's BRISC firmware (bench-hostread).
    ctx.rule('_out/brisc_hostread.elf', ['src/brisc_entry.S', 'src/brisc_hostread.cpp', 'src/brisc.ld', 'src/hostread.h',
                                         'src/fw.h', 'src/ckernel_ops.h'],
             cmd=[sfpi_gxx, *sfpi_opts, '-I_out', '-MMD', '-MF', '_out/brisc_hostread.d', '-nostdlib',
                  '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc_hostread.elf', 'src/brisc_entry.S', 'src/brisc_hostread.cpp'],
             depfile='_out/brisc_hostread.d')
    ctx.rule('_out/brisc_hostread.bin', '_out/brisc_hostread.elf',
             cmd=[sfpi_objcopy, '-O', 'binary', '_out/brisc_hostread.elf', '_out/brisc_hostread.bin'])
    ctx.rule('_out/brisc_hostread.inc', '_out/brisc_hostread.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_hostread.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_hostread.inc"])

    q38_fw_opts = [
        '-O2', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
        '-Wstack-usage=4608',
        '-fno-exceptions', '-fno-rtti', '-fno-threadsafe-statics',
        '-ffreestanding', '-fno-builtin', '-ffp-contract=off',
        '-mcpu=tt-bh', '-march=rv32imf_zba_zbb_zicsr_zifencei', '-mabi=ilp32f',
    ] + pull_stress_opts
    ctx.rule('_out/brisc_qwen38.elf',
             ['src/brisc_entry.S', 'src/brisc_qwen38.cpp', 'src/brisc.ld', 'src/fw.h', 'src/ckernel_ops.h',
              'src/qb2_eth.h', 'src/qwen38_fw.h', 'src/qwen38_math.h', 'src/qwen38_brisc_noc.h',
              'src/qwen38_brisc_mvmul.h', 'src/qwen38_brisc_sfpu_ops.h', 'src/qwen38_brisc_gr_ple.h',
              'src/qwen38_brisc_gdn_sfpu.h', 'src/qwen38_brisc_gdn.h', 'src/qwen38_brisc_qsa_helpers.h',
              'src/qwen38_brisc_qsa_fpu.h', 'src/qwen38_brisc_qsa.h', 'src/qwen38_brisc_moe.h',
              'src/qwen38_brisc_head.h', 'src/qwen38_brisc_mtp.h'],
             cmd=[sfpi_gxx, *q38_fw_opts, '-I_out', '-MMD', '-MF', '_out/brisc_qwen38.d', '-nostdlib',
                  '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc_qwen38.elf', 'src/brisc_entry.S', 'src/brisc_qwen38.cpp'],
             depfile='_out/brisc_qwen38.d')
    ctx.rule('_out/brisc_qwen38.bin', '_out/brisc_qwen38.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_qwen38.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_objcopy} -O binary _out/brisc_qwen38.elf _out/brisc_qwen38.bin"])
    ctx.rule('_out/brisc_qwen38.inc', '_out/brisc_qwen38.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_qwen38.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_qwen38.inc"])

    ctx.rule('_out/brisc_switch_stub.elf',
             ['src/brisc_switch_stub.cpp', 'src/switch_stub.ld', 'src/fw.h', 'src/qwen38_switch_fw.h'],
             cmd=[sfpi_gxx, '-Os', '-std=gnu++20', '-Wall', '-Wextra', '-Werror', '-Wno-unused-parameter',
                  '-fno-exceptions', '-fno-rtti', '-ffreestanding', '-fno-builtin',
                  '-march=rv32im_zicsr', '-mabi=ilp32', '-I_out', '-MMD', '-MF', '_out/brisc_switch_stub.d',
                  '-nostdlib', '-Wl,-T,src/switch_stub.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc_switch_stub.elf', 'src/brisc_switch_stub.cpp'],
             depfile='_out/brisc_switch_stub.d')
    ctx.rule('_out/brisc_switch_stub.bin', '_out/brisc_switch_stub.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_switch_stub.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/brisc_switch_stub.elf | awk 'NR==2{{exit ($1+$2+$3 > 2048)}}' && {sfpi_objcopy} -O binary _out/brisc_switch_stub.elf _out/brisc_switch_stub.bin"])
    ctx.rule('_out/brisc_switch_stub.inc', '_out/brisc_switch_stub.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_switch_stub.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_switch_stub.inc"])

    ctx.rule('_out/brisc_qwen38_decode.elf',
             ['src/brisc_entry.S', 'src/brisc_qwen38_decode.cpp', 'src/brisc.ld', 'src/fw.h', 'src/ckernel_ops.h',
              'src/qwen38_fw.h', 'src/qwen38_expert_slots.h', 'src/qwen38_math.h', 'src/qwen38_dec_fw.h', 'src/qwen38_dec_noc.h',
              'src/qwen38_dec_mvmul.h', 'src/qwen38_dec_sfpu.h', 'src/qwen38_dec_gr.h', 'src/qwen38_dec_gdn.h',
              'src/qwen38_dec_qsa_sfpu.h', 'src/qwen38_dec_qsa_idx.h', 'src/qwen38_dec_qsa.h', 'src/qwen38_dec_qsa_step.h',
              'src/qwen38_dec_moe.h', 'src/qwen38_dec_ple_sfpu.h', 'src/qwen38_dec_head.h', 'src/qwen38_cache_fw.h',
              'src/qwen38_dec_cache.h', 'src/qwen38_switch_fw.h'],
             cmd=[sfpi_gxx, *q38_fw_opts, '-I_out', '-MMD', '-MF', '_out/brisc_qwen38_decode.d', '-nostdlib',
                  '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                  '-o', '_out/brisc_qwen38_decode.elf', 'src/brisc_entry.S', 'src/brisc_qwen38_decode.cpp'],
             depfile='_out/brisc_qwen38_decode.d')
    ctx.rule('_out/brisc_qwen38_decode.bin', '_out/brisc_qwen38_decode.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_qwen38_decode.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/brisc_qwen38_decode.elf | awk 'NR==2{{exit ($1+$2+$3 > 163840 || $3 > 2048)}}' && {sfpi_objcopy} -O binary _out/brisc_qwen38_decode.elf _out/brisc_qwen38_decode.bin"])
    ctx.rule('_out/brisc_qwen38_decode.inc', '_out/brisc_qwen38_decode.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_qwen38_decode.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_qwen38_decode.inc"])

    bm_fw_deps = ['src/brisc_entry.S', 'src/brisc_save_restore.S', 'src/brisc_qwen38_batch_mtp.cpp', 'src/brisc.ld',
                  'src/fw.h', 'src/ckernel_ops.h', 'src/qb2_eth.h', 'src/qwen38_fw.h', 'src/qwen38_expert_slots.h', 'src/qwen38_math.h',
                  'src/qwen38_bm_fw.h', 'src/qwen38_bm_noc.h', 'src/qwen38_bm_eth.h', 'src/qwen38_bm_mvmul.h',
                  'src/qwen38_bm_mvmul_run.h', 'src/qwen38_bm_sfpu.h', 'src/qwen38_bm_gr_sfpu.h',
                  'src/qwen38_bm_gr_mix.h', 'src/qwen38_bm_gr.h', 'src/qwen38_bm_qsa_sfpu.h',
                  'src/qwen38_bm_gdn_sfpu.h', 'src/qwen38_bm_gdn.h', 'src/qwen38_bm_qsa_idx.h',
                  'src/qwen38_bm_qsa_tail.h', 'src/qwen38_bm_qsa_attn.h', 'src/qwen38_bm_qsa_mm32.h',
                  'src/qwen38_bm_qsa_par_idx.h', 'src/qwen38_bm_qsa_par.h', 'src/qwen38_bm_qsa.h',
                  'src/qwen38_bm_moe_rtr.h', 'src/qwen38_bm_moe.h', 'src/qwen38_bm_ple.h',
                  'src/qwen38_bm_head_pen.h', 'src/qwen38_bm_head.h', 'src/qwen38_bm_mtp.h',
                  'src/qwen38_bm_mtp_ops.h', 'src/qwen38_cache_fw.h', 'src/qwen38_bm_cache.h', 'src/qwen38_switch_fw.h',
                  'src/ds41_iqdec.h', 'src/ds41_bm_iqdec.h']
    ctx.rule('_out/brisc_qwen38_batch_mtp.elf', bm_fw_deps,
             cmd=[sfpi_gxx, *q38_fw_opts, '-DQ38_MATH_OUTLINE=1', '-ffunction-sections', '-fdata-sections', '-fno-align-functions',
                  '-fno-align-loops', '-fno-align-jumps', '-msave-restore', '-I_out', '-MMD', '-MF',
                  '_out/brisc_qwen38_batch_mtp.d', '-nostdlib', '-Wl,--gc-sections', '-Wl,-T,src/brisc.ld',
                  '-Wl,--no-warn-rwx-segments', '-o', '_out/brisc_qwen38_batch_mtp.elf', 'src/brisc_entry.S',
                  'src/brisc_save_restore.S', 'src/brisc_qwen38_batch_mtp.cpp'],
             depfile='_out/brisc_qwen38_batch_mtp.d')
    ctx.rule('_out/brisc_qwen38_batch_mtp.bin', '_out/brisc_qwen38_batch_mtp.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_qwen38_batch_mtp.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/brisc_qwen38_batch_mtp.elf | awk 'NR==2{{exit ($1+$2+1024 > 163840 || $1+$2+$3 > 163840 || $3 > 2048)}}' && {sfpi_objcopy} -O binary _out/brisc_qwen38_batch_mtp.elf _out/brisc_qwen38_batch_mtp.bin"])
    ctx.rule('_out/brisc_qwen38_batch_mtp.inc', '_out/brisc_qwen38_batch_mtp.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_qwen38_batch_mtp.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_qwen38_batch_mtp.inc"])

    # tt-strata Q-L A3: batch-MTP image with bench/component-test ops (TT_BM_WITH_TEST_OPS=1), used by qwen38-bm-check,
    # qwen38-sample-check, and qwen38-grammar-check via qwen38_bm_check.cpp; serving images and qwen38-bm-run use the lean build above.
    ctx.rule('_out/brisc_qwen38_batch_mtp_test.elf', bm_fw_deps,
             cmd=[sfpi_gxx, *q38_fw_opts, '-DTT_BM_WITH_TEST_OPS=1', '-DQ38_MATH_OUTLINE=1', '-ffunction-sections', '-fdata-sections',
                  '-fno-align-functions', '-fno-align-loops', '-fno-align-jumps', '-msave-restore', '-I_out', '-MMD', '-MF',
                  '_out/brisc_qwen38_batch_mtp_test.d', '-nostdlib', '-Wl,--gc-sections', '-Wl,-T,src/brisc.ld',
                  '-Wl,--no-warn-rwx-segments', '-o', '_out/brisc_qwen38_batch_mtp_test.elf', 'src/brisc_entry.S',
                  'src/brisc_save_restore.S', 'src/brisc_qwen38_batch_mtp.cpp'],
             depfile='_out/brisc_qwen38_batch_mtp_test.d')
    ctx.rule('_out/brisc_qwen38_batch_mtp_test.bin', '_out/brisc_qwen38_batch_mtp_test.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_qwen38_batch_mtp_test.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/brisc_qwen38_batch_mtp_test.elf | awk 'NR==2{{exit ($1+$2+1024 > 163840 || $1+$2+$3 > 163840 || $3 > 2048)}}' && {sfpi_objcopy} -O binary _out/brisc_qwen38_batch_mtp_test.elf _out/brisc_qwen38_batch_mtp_test.bin"])
    ctx.rule('_out/brisc_qwen38_batch_mtp_test.inc', '_out/brisc_qwen38_batch_mtp_test.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_qwen38_batch_mtp_test.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_qwen38_batch_mtp_test.inc"])

    # tt-strata Q-D D3: the DeepSeek-V4.1-Flash decode image (brisc_ds41_bm.cpp on batch_mtp's generic firmware headers) and its
    # test image (TT_DS41_TEST=1: the component-test ops `tt-lab ds41-bm-check` drives). Same toolchain, caps and checks as batch_mtp.
    ds41_fw_deps = ['src/brisc_entry.S', 'src/brisc_save_restore.S', 'src/brisc_ds41_bm.cpp', 'src/brisc.ld', 'src/fw.h',
                    'src/ckernel_ops.h', 'src/qb2_eth.h', 'src/qwen38_fw.h', 'src/qwen38_expert_slots.h', 'src/qwen38_math.h',
                    'src/qwen38_bm_fw.h', 'src/qwen38_bm_noc.h', 'src/qwen38_bm_eth.h', 'src/qwen38_bm_mvmul.h',
                    'src/qwen38_bm_mvmul_run.h', 'src/qwen38_bm_sfpu.h', 'src/qwen38_switch_fw.h', 'src/ds41_fw.h', 'src/ds41_bm_fw.h',
                    'src/ds41_mhc_math.h', 'src/ds41_mhc.h', 'src/ds41_attn_math.h', 'src/ds41_attn.h',
                    'src/ds41_moe_math.h', 'src/ds41_moe.h', 'src/ds41_tail.h', 'src/ds41_desc.h', 'src/ds41_forward.h', 'src/ds41_verify.h',
                    'src/ds41_dspark_fw.h', 'src/ds41_pf.h', 'src/ds41_iqdec.h', 'src/ds41_sfpu_iq.h', 'src/ds41_prof.h']
    for name, defs in (('brisc_ds41_bm', []), ('brisc_ds41_bm_test', ['-DTT_DS41_TEST=1'])):
        ctx.rule(f'_out/{name}.elf', ds41_fw_deps,
                 cmd=[sfpi_gxx, *q38_fw_opts, *defs, '-DQ38_MATH_OUTLINE=1', '-ffunction-sections', '-fdata-sections',
                      '-fno-align-functions', '-fno-align-loops', '-fno-align-jumps', '-msave-restore', '-I_out', '-MMD', '-MF',
                      f'_out/{name}.d', '-nostdlib', '-Wl,--gc-sections', '-Wl,-T,src/brisc.ld', '-Wl,--no-warn-rwx-segments',
                      '-o', f'_out/{name}.elf', 'src/brisc_entry.S', 'src/brisc_save_restore.S', 'src/brisc_ds41_bm.cpp'],
                 depfile=f'_out/{name}.d')
        ctx.rule(f'_out/{name}.bin', f'_out/{name}.elf',
                 cmd=['/bin/sh', '-c',
                      f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/{name}.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/{name}.elf | awk 'NR==2{{exit ($1+$2+1024 > 163840 || $1+$2+$3 > 163840 || $3 > 2048)}}' && {sfpi_objcopy} -O binary _out/{name}.elf _out/{name}.bin"])
        ctx.rule(f'_out/{name}.inc', f'_out/{name}.bin',
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 _out/{name}.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/{name}.inc"])

    for ti, base in ((0, '0x8000'), (1, '0xC000'), (2, '0x10000')):
        elf = f'_out/trisc{ti}_mm.elf'
        bin_f = f'_out/trisc{ti}_mm.bin'
        inc = f'_out/trisc{ti}_mm.inc'
        dep = f'_out/trisc{ti}_mm.d'
        ctx.rule(elf, ['src/trisc_entry.S', 'src/trisc_mm.cpp', 'src/trisc.ld', 'src/mm_bench.h',
                       'src/fw.h', 'src/ckernel_ops.h'],
                 cmd=[sfpi_gxx, *sfpi_opts, f'-DTT_TRISC_INDEX={ti}', '-I_out', '-MMD', '-MF', dep, '-nostdlib',
                      f'-Wl,--defsym,trisc_base={base}', '-Wl,--defsym,trisc_bytes=0x4000',
                      '-Wl,-T,src/trisc.ld', '-Wl,--no-warn-rwx-segments',
                      '-o', elf, 'src/trisc_entry.S', 'src/trisc_mm.cpp'],
                 depfile=dep)
        ctx.rule(bin_f, elf, cmd=[sfpi_objcopy, '-O', 'binary', elf, bin_f])
        ctx.rule(inc, bin_f,
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 {bin_f} | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {inc}"])

    ctx.rule('_out/brisc_qwen38_prefill.elf',
             ['src/brisc_entry.S', 'src/brisc_save_restore.S', 'src/brisc_qwen38_prefill.cpp', 'src/brisc.ld',
              'src/fw.h', 'src/ckernel_ops.h',
              'src/mm_bench.h', 'src/qb2_eth.h', 'src/qwen38_fw.h', 'src/qwen38_expert_slots.h', 'src/qwen38_math.h', 'src/qwen38_pf_fw.h',
              'src/qwen38_pf_noc.h', 'src/qwen38_pf_mm.h', 'src/qwen38_pf_sfpu.h', 'src/qwen38_pf_vec.h',
              'src/qwen38_pf_moe_rtr.h', 'src/qwen38_pf_moe.h', 'src/qwen38_pf_gr_p1.h', 'src/qwen38_pf_gr_fused.h',
              'src/qwen38_pf_gr.h', 'src/qwen38_pf_gdn_wy.h', 'src/qwen38_pf_gdn_rec.h', 'src/qwen38_pf_gdn.h',
              'src/qwen38_pf_qsa_prep.h', 'src/qwen38_pf_qsa_idx.h', 'src/qwen38_pf_qsa_flash.h', 'src/qwen38_pf_qsa.h',
              'src/qwen38_pf_moe_full.h', 'src/qwen38_pf_ple.h', 'src/qwen38_pf_mtp.h', 'src/qwen38_switch_fw.h'],
             cmd=[sfpi_gxx, *q38_fw_opts, '-DTT_MM_Q27_LAYOUT=1', '-ffunction-sections', '-fdata-sections',
                  '-fno-align-functions', '-fno-align-loops', '-fno-align-jumps', '-msave-restore', '-I_out', '-MMD',
                  '-MF', '_out/brisc_qwen38_prefill.d', '-nostdlib', '-Wl,--gc-sections', '-Wl,-T,src/brisc.ld',
                  '-Wl,--no-warn-rwx-segments', '-o', '_out/brisc_qwen38_prefill.elf', 'src/brisc_entry.S',
                  'src/brisc_save_restore.S', 'src/brisc_qwen38_prefill.cpp'],
             depfile='_out/brisc_qwen38_prefill.d')
    ctx.rule('_out/brisc_qwen38_prefill.bin', '_out/brisc_qwen38_prefill.elf',
             cmd=['/bin/sh', '-c',
                  f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d _out/brisc_qwen38_prefill.elf | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_path}/compiler/bin/riscv-tt-elf-size _out/brisc_qwen38_prefill.elf | awk 'NR==2{{exit ($1+$2+$3 > 163840 || $3 > 2048)}}' && {sfpi_objcopy} -O binary _out/brisc_qwen38_prefill.elf _out/brisc_qwen38_prefill.bin"])
    ctx.rule('_out/brisc_qwen38_prefill.inc', '_out/brisc_qwen38_prefill.bin',
             cmd=['/bin/sh', '-c',
                  "od -An -v -t x1 _out/brisc_qwen38_prefill.bin | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > _out/brisc_qwen38_prefill.inc"])

    for ti, base in ((0, '0x170000'), (1, '0x174000'), (2, '0x178000')):
        elf = f'_out/trisc{ti}_pf.elf'
        bin_f = f'_out/trisc{ti}_pf.bin'
        inc = f'_out/trisc{ti}_pf.inc'
        dep = f'_out/trisc{ti}_pf.d'
        ctx.rule(elf, ['src/trisc_entry.S', 'src/trisc_mm.cpp', 'src/trisc.ld', 'src/mm_bench.h',
                       'src/fw.h', 'src/ckernel_ops.h', 'src/trisc_moe.h', 'src/trisc_qsa.h',
                       'src/trisc_gr.h', 'src/trisc_gdn.h'],
                 cmd=[sfpi_gxx, *sfpi_opts, '-Wstack-usage=2048', '-ffp-contract=off',
                      f'-DTT_TRISC_INDEX={ti}', '-DTT_MM_Q27_LAYOUT=1', '-I_out', '-MMD', '-MF',
                      dep, '-nostdlib', f'-Wl,--defsym,trisc_base={base}', '-Wl,--defsym,trisc_bytes=0x4000',
                      '-Wl,-T,src/trisc.ld', '-Wl,--no-warn-rwx-segments',
                      '-o', elf, 'src/trisc_entry.S', 'src/trisc_mm.cpp'],
                 depfile=dep)
        ctx.rule(bin_f, elf,
                 cmd=['/bin/sh', '-c',
                      f"! {sfpi_path}/compiler/bin/riscv-tt-elf-objdump -d {elf} | grep -qE 'fdiv|fsqrt|fcvt\\.w\\.s.*rtz' && {sfpi_objcopy} -O binary {elf} {bin_f}"])
        ctx.rule(inc, bin_f,
                 cmd=['/bin/sh', '-c', f"od -An -v -t x1 {bin_f} | sed 's/[0-9a-f][0-9a-f]/0x&,/g' > {inc}"])

    ctx.rule(':build', ['_out/tt-lab', '_out/test-core', '_out/test-serve', '_out/test-cpu-lane-pool', '_out/test-ds41-lane', '_out/kernels_sfpu.effects'])

    ctx.rule('_out/core-test.stamp', '_out/test-core',
             cmd=['/bin/sh', '-c', '_out/test-core && touch _out/core-test.stamp'], allow_output=True)
    ctx.rule('_out/sfpu-test.stamp', ['tools/sfpu.py', 'src/kernels.sfpu', 'src/ckernel_ops.h'],
             cmd=['/bin/sh', '-c', 'python3 tools/sfpu.py --self-test && touch _out/sfpu-test.stamp'],
             allow_output=True)
    ctx.rule('_out/ab-test.stamp', 'tools/ab.py',
             cmd=['/bin/sh', '-c', 'python3 tools/ab.py --self-test && touch _out/ab-test.stamp'],
             allow_output=True)
    ctx.rule('_out/collectives-test.stamp', ['tools/collectives.py', 'src/constants.h', 'src/tt_backend.cpp'],
             cmd=['/bin/sh', '-c', 'python3 tools/collectives.py --self-test && touch _out/collectives-test.stamp'],
             allow_output=True)
    ctx.rule('_out/host-dispatch-test.stamp', '_out/test-host-dispatch',
             cmd=['/bin/sh', '-c', '_out/test-host-dispatch && touch _out/host-dispatch-test.stamp'],
             allow_output=True)
    ctx.rule('_out/serve-test.stamp', '_out/test-serve',
             cmd=['/bin/sh', '-c', '_out/test-serve && touch _out/serve-test.stamp'], allow_output=True)
    ctx.rule('_out/cpu-lane-pool-test.stamp', '_out/test-cpu-lane-pool',
             cmd=['/bin/sh', '-c', '_out/test-cpu-lane-pool && touch _out/cpu-lane-pool-test.stamp'], allow_output=True)
    ctx.rule(':test', ['_out/core-test.stamp', '_out/cpu-lane-pool-test.stamp', '_out/sfpu-test.stamp', '_out/ab-test.stamp',
                       '_out/collectives-test.stamp', '_out/host-dispatch-test.stamp', '_out/serve-test.stamp'])
