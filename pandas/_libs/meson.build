_algos_take_helper = custom_target(
    'algos_take_helper_pxi',
    output: 'algos_take_helper.pxi',
    input: 'algos_take_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_algos_common_helper = custom_target(
    'algos_common_helper_pxi',
    output: 'algos_common_helper.pxi',
    input: 'algos_common_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_khash_primitive_helper = custom_target(
    'khash_primitive_helper_pxi',
    output: 'khash_for_primitive_helper.pxi',
    input: 'khash_for_primitive_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_hashtable_class_helper = custom_target(
    'hashtable_class_helper_pxi',
    output: 'hashtable_class_helper.pxi',
    input: 'hashtable_class_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_hashtable_func_helper = custom_target(
    'hashtable_func_helper_pxi',
    output: 'hashtable_func_helper.pxi',
    input: 'hashtable_func_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_index_class_helper = custom_target(
    'index_class_helper_pxi',
    output: 'index_class_helper.pxi',
    input: 'index_class_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_sparse_op_helper = custom_target(
    'sparse_op_helper_pxi',
    output: 'sparse_op_helper.pxi',
    input: 'sparse_op_helper.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_intervaltree_helper = custom_target(
    'intervaltree_helper_pxi',
    output: 'intervaltree.pxi',
    input: 'intervaltree.pxi.in',
    command: [py, tempita, '@INPUT@', '-o', '@OUTDIR@'],
)
_khash_primitive_helper_dep = declare_dependency(
    sources: _khash_primitive_helper,
)

m_dep = cc.find_library('m', required: false)
fast_float = subproject('fast_float')
fast_float_dep = fast_float.get_variable('fast_float_dep')
xsimd = subproject('xsimd')
xsimd_dep = xsimd.get_variable('xsimd_dep')

simd = import('unstable-simd')

moments_simd = simd.check(
    'moments_simd',
    # avx512: 'src/moments_avx512cd.cpp', # https://github.com/mesonbuild/meson/issues/2085
    avx2: 'src/moments_avx2.cpp',
    sse2: 'src/moments_sse2.cpp',
    # neon: 'src/moments_neon.cpp', # https://github.com/mesonbuild/meson/issues/8156
    include_directories: inc_pd,
    dependencies: [xsimd_dep],
    compiler: cxx,
)
simd_libs = moments_simd[0]
simd_config = moments_simd[1]

# Custom check to see if current c++ compiler nativelly supports compiling for NEON.
have_neon = cxx.compiles(
    '''
#include <xsimd/xsimd.hpp>
static_assert(xsimd::neon64::supported(), "xsimd neon64 not supported");
int main() { return 0; }
''',
    dependencies: xsimd_dep,
    name: 'xsimd supports neon64',
)

if have_neon
    libmoments_neon = static_library(
        'moments_simd_neon',
        'src/moments_neon.cpp',
        include_directories: inc_pd,
        dependencies: [xsimd_dep],
    )
    simd_libs += [libmoments_neon]
    simd_config.set('HAVE_NEON', 1, description: 'Compiler supports neon.')
endif

avx512cd_flag = cxx.get_id() == 'msvc' ? '/arch:AVX512' : '-mavx512cd'
have_avx512cd = cxx.has_argument(avx512cd_flag)

if have_avx512cd
    libmoments_avx512cd = static_library(
        'moments_simd_avx512cd',
        'src/moments_avx512cd.cpp',
        include_directories: inc_pd,
        dependencies: [xsimd_dep],
        cpp_args: [avx512cd_flag],
    )
    simd_libs += [libmoments_avx512cd]
    simd_config.set(
        'HAVE_AVX512CD',
        1,
        description: 'Compiler supports avx512cd.',
    )
endif

# Generate file with simd capabilities for moments
configure_file(
    output: 'moments_simdconfig.h',
    configuration: simd_config,
)
moments_simd_dep = declare_dependency(
    link_with: simd_libs,
    include_directories: include_directories('.'),
    sources: ['src/moments.cpp'],
    dependencies: [xsimd_dep],
)

subdir('tslibs')

libs_sources = {
    # Dict of extension name -> dict of {sources, include_dirs, and deps}
    # numpy include dir is implicitly included
    'algos': {
        'sources': [
            'algos.pyx',
            _algos_common_helper,
            _algos_take_helper,
        ],
        'deps': [_khash_primitive_helper_dep, m_dep, moments_simd_dep],
    },
    'arrays': {'sources': ['arrays.pyx']},
    'groupby': {'sources': ['groupby.pyx'], 'deps': [m_dep]},
    'hashing': {'sources': ['hashing.pyx']},
    'hashtable': {
        'sources': [
            'hashtable.pyx',
            _hashtable_class_helper,
            _hashtable_func_helper,
        ],
        'deps': _khash_primitive_helper_dep,
    },
    'index': {
        'sources': ['index.pyx', _index_class_helper],
        'deps': _khash_primitive_helper_dep,
    },
    'indexing': {'sources': ['indexing.pyx']},
    'internals': {'sources': ['internals.pyx']},
    'interval': {
        'sources': ['interval.pyx', _intervaltree_helper],
        'deps': _khash_primitive_helper_dep,
    },
    'join': {
        'sources': ['join.pyx', _khash_primitive_helper],
        'deps': _khash_primitive_helper_dep,
    },
    'lib': {
        'sources': [
            'lib.pyx',
            'src/parser/tokenizer.c',
            'src/parser/fast_float_strtod.cpp',
        ],
        'deps': [fast_float_dep],
    },
    'missing': {'sources': ['missing.pyx']},
    'pandas_datetime': {
        'sources': [
            'src/vendored/numpy/datetime/np_datetime.c',
            'src/vendored/numpy/datetime/np_datetime_strings.c',
            'src/datetime/date_conversions.c',
            'src/datetime/pd_datetime.c',
        ],
    },
    'pandas_parser': {
        'sources': [
            'src/parser/tokenizer.c',
            'src/parser/fast_float_strtod.cpp',
            'src/parser/io.c',
            'src/parser/pd_parser.c',
        ],
        'deps': [fast_float_dep],
    },
    'parsers': {
        'sources': [
            'parsers.pyx',
            'src/parser/tokenizer.c',
            'src/parser/fast_float_strtod.cpp',
            'src/parser/io.c',
        ],
        'deps': [fast_float_dep, _khash_primitive_helper_dep],
    },
    '_ujson': {
        'sources': [
            'src/vendored/ujson/python/ujson.c',
            'src/vendored/ujson/python/objToJSON.c',
            'src/vendored/ujson/python/JSONtoObj.c',
            'src/vendored/ujson/lib/ultrajsonenc.c',
            'src/vendored/ujson/lib/ultrajsondec.c',
        ],
        'deps': [m_dep],
    },
    'ops': {'sources': ['ops.pyx']},
    'ops_dispatch': {'sources': ['ops_dispatch.pyx']},
    'properties': {'sources': ['properties.pyx']},
    'reshape': {'sources': ['reshape.pyx']},
    'sas': {'sources': ['sas.pyx']},
    'byteswap': {'sources': ['byteswap.pyx']},
    'sparse': {'sources': ['sparse.pyx', _sparse_op_helper], 'deps': [m_dep]},
    'tslib': {'sources': ['tslib.pyx']},
    'testing': {'sources': ['testing.pyx']},
    'writers': {'sources': ['writers.pyx']},
}

cython_args = [
    '--include-dir',
    meson.current_build_dir(),
    '-X always_allow_keywords=true',
]
if get_option('buildtype') == 'debug'
    cython_args += ['--gdb']
endif

# Use shared utility code to reduce wheel sizes
# copied from https://github.com/scikit-learn/scikit-learn/pull/31151/files
if cy.version().version_compare('>=3.1.0')
    cython_args += ['--shared=pandas._libs._cyutility']
endif

foreach ext_name, ext_dict : libs_sources
    py.extension_module(
        ext_name,
        ext_dict.get('sources'),
        cython_args: cython_args,
        include_directories: [inc_np, inc_pd],
        dependencies: ext_dict.get('deps', []),
        subdir: 'pandas/_libs',
        install: true,
    )
endforeach

# Basically just __init__.py and the .pyi files
sources_to_install = [
    '__init__.py',
    'algos.pyi',
    'arrays.pyi',
    'byteswap.pyi',
    'groupby.pyi',
    'hashing.pyi',
    'hashtable.pyi',
    'index.pyi',
    'indexing.pyi',
    'internals.pyi',
    'interval.pyi',
    'join.pyi',
    '_ujson.pyi',
    'lib.pyi',
    'missing.pyi',
    'ops.pyi',
    'ops_dispatch.pyi',
    'parsers.pyi',
    'properties.pyi',
    'reshape.pyi',
    'sas.pyi',
    'sparse.pyi',
    'testing.pyi',
    'tslib.pyi',
    'writers.pyi',
]

foreach source : sources_to_install
    py.install_sources(source, subdir: 'pandas/_libs')
endforeach

subdir('window')
