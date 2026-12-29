#!/usr/bin/env python3
"""
LibRaw Enhanced - Setup script with Metal support

Objective-C++サポートとApple Siliconフレームワーク統合を含む
クロスプラットフォーム対応ビルドスクリプト
"""

import os
import sys
import platform
import subprocess
import warnings
from pathlib import Path
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext
from distutils.unixccompiler import UnixCCompiler


def get_package_version():
    version_ns = {}
    version_file = Path(__file__).resolve().parent / "libraw_enhanced" / "_version.py"
    exec(version_file.read_text(encoding="utf-8"), version_ns)
    return version_ns["__version__"]


def is_apple_platform():
    """Apple プラットフォームの検出"""
    return platform.system() == "Darwin"

def is_apple_silicon():
    """Apple Silicon の検出"""
    return platform.system() == "Darwin" and platform.machine() == "arm64"

def get_libomp_paths():
    """OpenMP（llvm-openmp）。pixi / conda 環境を優先し、無ければ Homebrew。"""
    conda = os.environ.get("CONDA_PREFIX") or os.environ.get("PREFIX", "").strip()
    if conda:
        include_path = os.path.join(conda, "include")
        lib_path = os.path.join(conda, "lib")
        omp_h = os.path.join(include_path, "omp.h")
        if os.path.isfile(omp_h) and os.path.isdir(lib_path):
            print(f"Found libomp from conda/pixi: {conda}")
            return include_path, lib_path
    try:
        brew_prefix = subprocess.check_output(
            ["brew", "--prefix", "libomp"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        include_path = os.path.join(brew_prefix, "include")
        lib_path = os.path.join(brew_prefix, "lib")
        if os.path.exists(include_path) and os.path.exists(lib_path):
            print(f"Found libomp via Homebrew: {brew_prefix}")
            return include_path, lib_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    warnings.warn("libomp not found (pixi の llvm-openmp か brew install libomp)。OpenMP が無効になる場合があります。")
    return None, None

def _default_libraw_install_prefix():
    """Project-local .pixi/libraw-install."""
    return Path(__file__).resolve().parent / ".pixi" / "libraw-install"


def _libraw_install_prefix_candidates():
    """Local LibRaw prefixes, newest layout first, legacy layout last."""
    root = Path(__file__).resolve().parent
    candidates = []
    env_p = os.environ.get("LIBRAW_LOCAL_PREFIX", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.extend([
        root / ".pixi" / "libraw-install",
        root.parent / ".pixi" / "libraw-install",
        root / "third_party" / "libraw-install",
    ])
    return [Path(prefix).expanduser().resolve() for prefix in candidates]


def _libraw_dylib_path(lib_dir):
    """Return the concrete LibRaw dylib selected for this build."""
    lib_dir = Path(lib_dir)
    dylib = lib_dir / "libraw.dylib"
    if dylib.exists():
        return dylib
    versioned = sorted(lib_dir.glob("libraw.*.dylib"))
    return versioned[-1] if versioned else None


def _extension_package_dir():
    """Directory where the extension module lives in an editable checkout."""
    return Path(__file__).resolve().parent / "libraw_enhanced"


def _loader_relative_rpath(lib_dir):
    """Return an @loader_path-relative rpath for a local library directory."""
    try:
        rel = os.path.relpath(Path(lib_dir).resolve(), _extension_package_dir())
    except ValueError:
        return None
    rel = rel.replace(os.sep, "/")
    if rel == ".":
        return "@loader_path"
    return f"@loader_path/{rel}"


def _libraw_dylib_install_name(dylib):
    """Return the install name embedded in the local LibRaw dylib, if any."""
    dylib = Path(dylib)
    if not dylib.exists() or not is_apple_platform():
        return None
    try:
        output = subprocess.check_output(["otool", "-D", str(dylib)], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[1] if len(lines) > 1 else None


def _macho_rpaths(path):
    """Return LC_RPATH entries from a Mach-O binary."""
    if not is_apple_platform():
        return []
    try:
        output = subprocess.check_output(["otool", "-l", str(path)], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    rpaths = []
    in_rpath = False
    for line in output.splitlines():
        stripped = line.strip()
        if stripped == "cmd LC_RPATH":
            in_rpath = True
            continue
        if in_rpath and stripped.startswith("path "):
            rpaths.append(stripped.split(" (offset", 1)[0].removeprefix("path "))
            in_rpath = False
    return rpaths


def find_libraw():
    """LibRaw はローカル prefix のみ（システム・Homebrew は使わない）。"""
    for prefix in _libraw_install_prefix_candidates():
        inc = prefix / "include"
        lib = prefix / "lib"
        pc = lib / "pkgconfig" / "libraw.pc"
        has_pc = pc.is_file()
        has_headers = (inc / "libraw" / "libraw.h").is_file()
        dylib = _libraw_dylib_path(lib)
        shared_or_static = (
            dylib
            or (lib / "libraw.so").is_file()
            or (lib / "libraw.a").is_file()
        )
        if (has_pc or has_headers) and shared_or_static:
            print(f"Found LibRaw (project-local): {prefix}")
            if is_apple_platform() and dylib:
                return [str(inc)], [str(lib)], [], [str(dylib)]
            return [str(inc)], [str(lib)], ["raw"], []

    raise RuntimeError(
        "LibRaw が見つかりません（/usr/local や Homebrew は参照しません）。\n"
        "  pixi run build-libraw\n"
        "  pixi run install-libraw-enhanced\n"
        "を実行して .pixi/libraw-install を作成し、"
        "pixi shell（activation で LIBRAW_LOCAL_PREFIX が載る）でビルドしてください。"
    )


def get_apple_frameworks():
    """Apple固有フレームワークの取得"""
    if not is_apple_platform():
        return [], []
    
    frameworks = []
    framework_dirs = []
    
    # 必須フレームワーク
    required_frameworks = ['Foundation']
    
    # Metal関連フレームワーク（Apple Siliconで利用可能）
    metal_frameworks = ['Metal', 'MetalPerformanceShaders', 'Accelerate', 'QuartzCore']
    
    # フレームワークの存在確認
    for framework in required_frameworks + metal_frameworks:
        framework_path = f"/System/Library/Frameworks/{framework}.framework"
        if os.path.exists(framework_path):
            frameworks.append(framework)
            if framework in metal_frameworks:
                print(f"Found Metal framework: {framework}")
        else:
            if framework in required_frameworks:
                warnings.warn(f"Required framework not found: {framework}")
            else:
                print(f"Optional framework not available: {framework}")
    
    return frameworks, framework_dirs


class CustomBuildExt(build_ext):
    """カスタムビルド拡張クラス（Objective-C++サポート付き）"""
    
    def initialize_options(self):
        """初期化オプション - Objective-C++サポートを追加"""
        
        # .mm ファイルサポートを追加
        if hasattr(UnixCCompiler, 'src_extensions') and '.mm' not in UnixCCompiler.src_extensions:
            UnixCCompiler.src_extensions.append('.mm')
        
        if hasattr(UnixCCompiler, 'language_map'):
            UnixCCompiler.language_map['.mm'] = 'objc'
        
        # 親クラスの初期化
        super().initialize_options()
        
        # Apple プラットフォームでObjective-C++コンパイラのパッチ適用
        if is_apple_platform():
            unpatched_compile = UnixCCompiler._compile
            
            def patched_compile(compiler_self, obj, src, ext, cc_args, extra_postargs, pp_opts):
                """Objective-C++ファイル用のコンパイルフラグを追加"""
                if ext == ".cpp":
                    patched_postargs = extra_postargs + ["-std=c++17"]
                    if os.path.basename(src) in ("highlight_v10l.cpp", "highlight_v10l_ops.cpp", "highlight_v10l_stage1.cpp", "highlight_v10l_pipeline.cpp", "highlight_v10l_bindings.cpp", "sun_glow.cpp", "output_tonemap.cpp"):
                        # Python 参照とのビット一致のため FMA 融合・fast-math を切る（後ろの引数が勝つ）。bindings も対象：LTO で -Ofast の関数に
                        # カーネルが inline されると、その関数の unsafe-fp-math で和が組み替わる（np_sum で確認）
                        patched_postargs += ["-O2", "-fno-fast-math", "-ffp-contract=off"]
                elif ext == ".mm":
                    # V10L と AMaZE の Metal 版（highlight_v10l_metal.mm・amaze_metal.mm）も CPU 版とビット一致させるので同じ扱い（FMA 融合・fast-math 無し）
                    v10l_fp = ["-O2", "-fno-fast-math", "-ffp-contract=off"] if os.path.basename(src) in ("highlight_v10l_metal.mm", "amaze_metal.mm") else []
                    patched_postargs = extra_postargs + v10l_fp + [
                        "-x", "objective-c++",  # Objective-C++として強制
                        "-fobjc-arc",          # ARC有効
                        "-fobjc-weak",         # weak参照サポート
                        "-std=c++17",          # C++17標準
                        "-D__OBJC__=1",        # __OBJC__マクロ定義
                    ]
                else:
                    patched_postargs = extra_postargs
                    
                unpatched_compile(compiler_self, obj, src, ext, cc_args, patched_postargs, pp_opts)
            
            UnixCCompiler._compile = patched_compile
    
    def build_extensions(self):
        """拡張モジュールのビルド"""
        
        # Apple プラットフォーム用の最適化
        if is_apple_platform():
            for ext in self.extensions:
                # Apple Silicon最適化フラグ
                if is_apple_silicon():
                    # Universal Binaryやめてapple silicon専用に
                    ext.extra_compile_args = [arg for arg in ext.extra_compile_args if not (arg == '-arch' or arg == 'x86_64')]
                    ext.extra_compile_args.extend([
                        '-arch', 'arm64',      # Apple Silicon専用
                        '-mcpu=apple-a14',     # Apple Silicon最適化
                        '-O3',                 # 最高レベル最適化
                        '-DAPPLE_SILICON_OPTIMIZED',
                        '-D__ARM_NEON=1',      # NEON明示的有効化
                        '-D__ARM_FEATURE_FMA=1',  # FMA (Fused Multiply-Add) サポート
                        # 削除: '-D__ARM_FP=0xE' - Metal環境では不要・有害
                        # 削除: '-ffp-contract=fast' - NEON最適化を阻害する可能性
                        '-fvectorize',         # ベクトル化強制
                        '-mllvm', '-force-vector-width=4',  # NEON幅指定
                        # OpenMP は create_extension / get_libomp_paths で設定（brew 文字列は使わない）

                    ])
                
                # Metal定義
                ext.define_macros.append(('__arm64__', '1'))
                
                # Apple プラットフォーム固有のフラグ
                ext.extra_compile_args.extend([
                    '-std=c++17',
                    '-DAPPLE_PLATFORM',
                ])
                
                print("Applied Apple platform optimizations with Objective-C++ support")
        
        super().build_extensions()
    
    def get_ext_filename(self, ext_name):
        """拡張モジュールファイル名の取得"""
        filename = super().get_ext_filename(ext_name)
        
        # Apple Silicon Universalバイナリ対応
        if is_apple_platform() and is_apple_silicon():
            # ファイル名にarm64マーカーを追加（必要に応じて）
            pass
        
        return filename
    
    def compiler_type_is_mmcompiler(self, filename):
        """Objective-C++ (.mm) ファイルの判定"""
        return filename.endswith('.mm')
    
    def build_extension(self, ext):
        """個別拡張モジュールのビルド"""
        super().build_extension(ext)
        self._fix_macos_libraw_reference(ext)
        self._fix_macos_rpaths(ext)

    def _fix_macos_libraw_reference(self, ext):
        if not is_apple_platform():
            return
        ext_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        lib_dirs = getattr(ext, "library_dirs", [])
        libraw_dylib = next(
            (_libraw_dylib_path(path) for path in lib_dirs
             if _libraw_dylib_path(path)),
            None,
        )
        if libraw_dylib is None:
            return

        old_name = _libraw_dylib_install_name(libraw_dylib)
        if not old_name:
            return
        new_name = f"@rpath/{Path(old_name).name}"
        if old_name and old_name != new_name:
            subprocess.run(
                ["install_name_tool", "-change", old_name, new_name,
                 str(ext_path)],
                check=True,
            )

    def _fix_macos_rpaths(self, ext):
        if not is_apple_platform():
            return
        ext_path = Path(self.get_ext_fullpath(ext.name)).resolve()
        desired = list(dict.fromkeys(getattr(ext, "_local_rpaths", [])))
        existing = _macho_rpaths(ext_path)

        # Conda/pixi Python injects absolute build-environment rpaths. Those are
        # useful locally but must not be embedded in a distributable extension.
        for rpath in existing:
            if rpath.startswith("/"):
                subprocess.run(
                    ["install_name_tool", "-delete_rpath", rpath, str(ext_path)],
                    check=True,
                )

        existing = _macho_rpaths(ext_path)
        for rpath in desired:
            if rpath and rpath not in existing:
                subprocess.run(
                    ["install_name_tool", "-add_rpath", rpath, str(ext_path)],
                    check=True,
                )


def create_extension():
    package_version = get_package_version()
    """拡張モジュールの作成"""
    
    # LibRaw検出
    libraw_includes, libraw_lib_dirs, libraw_libs, libraw_extra_objects = find_libraw()
    
    # Apple フレームワーク検出
    apple_frameworks, apple_framework_dirs = get_apple_frameworks()
    
    # libompのパス取得
    libomp_include, libomp_lib = get_libomp_paths()
    
    # ソースファイル
    sources = [
        'core/python_bindings.cpp',
        'core/libraw_wrapper.cpp',
        'core/camera_matrices.cpp',
        'core/highlight_v10l.cpp',         # V10L stage A kernels (needs -ffp-contract=off, see patched_compile)
        'core/highlight_v10l_ops.cpp',     # V10L stage B1: cv2-equivalent ops (same flags)
        'core/highlight_v10l_stage1.cpp',  # V10L stage B1: stage 1 + post kernels (same flags)
        'core/highlight_v10l_pipeline.cpp', # V10L stage B2: pipeline entry (same flags)
        'core/highlight_v10l_bindings.cpp',
        'core/sun_glow.cpp',               # sun glow after the V10L recovery (same flags)
        'core/lateral_ca_estimator.cpp',   # LCA2 lateral CA estimator (portable C++, vDSP/vForce on Apple)
        'core/output_tonemap.cpp',         # highlight shoulder for 8/16-bit output (no fast-math, see patched_compile)
    ]
    
    # Apple プラットフォームでのみMetal統合ファイルを追加
    if is_apple_platform():
        sources.append('core/accelerator.cpp')    # Unified GPU/CPU accelerator interface
        sources.append('core/cpu_accelerator.cpp')      # CPU Accelerate framework
        sources.append('core/gpu_accelerator.mm')       # True GPU Metal acceleration (Objective-C++)
        sources.append('core/highlight_v10l_metal.mm')  # V10L stage 1 pyramid on Metal (bit-identical to CPU; -ffp-contract=off, see patched_compile)
        sources.append('core/amaze_metal.mm')          # AMaZE demosaic on Metal (bit-identical to CPU; same flags)
        print("Added Metal acceleration support: CPU + GPU unified with Metal shaders")
    else:
        print("Skipping Metal accelerator on non-Apple platform")
    
    # インクルードディレクトリ (libraw_includes MUST be before bundled external/LibRaw-master to avoid ABI memory corruption!)
    include_dirs = [
        'core',
        *libraw_includes,
        'external/LibRaw-master',        # LibRaw internal headers (fallback)
        'external/LibRaw-master/internal', # LibRaw internal defs (fallback)
    ]
    
    # libompのインクルードパスを追加
    if libomp_include:
        include_dirs.append(libomp_include)
    
    # ライブラリディレクトリ
    library_dirs = libraw_lib_dirs + apple_framework_dirs
    
    # libompのライブラリパスを追加
    if libomp_lib:
        library_dirs.append(libomp_lib)
    
    # ライブラリ
    libraries = libraw_libs.copy()
    
    # コンパイルフラグ
    extra_compile_args = [
        '-std=c++17',
        '-O3',
        f'-DVERSION_INFO="{package_version}"',
    ]
    
    # リンクフラグ
    extra_link_args = []
    local_rpaths = [
        "@loader_path/../third_party/libraw-install/lib",
        "@loader_path",
        "@loader_path/../lib",
    ]
    
    # Apple固有設定
    if is_apple_platform():
        # フレームワークリンク
        for framework in apple_frameworks:
            extra_link_args.extend(['-framework', framework])
        
        # OpenMPサポートを追加
        if libomp_include and libomp_lib:
            extra_compile_args.extend(['-Xpreprocessor', '-fopenmp'])
            extra_link_args.extend(['-lomp'])
        # ローカルビルド LibRaw / libomp を実行時に解決
        extra_link_args.extend([
            "-Wl,-rpath,@loader_path/../third_party/libraw-install/lib"
        ])
        for _ld in libraw_lib_dirs + ([libomp_lib] if libomp_lib else []):
            if _ld:
                rpath = _loader_relative_rpath(_ld)
                if rpath:
                    local_rpaths.append(rpath)
                    extra_link_args.extend(["-Wl,-rpath," + rpath])
        
        # デバッグ情報（デバッグビルド時）- O3は維持
        if os.environ.get('DEBUG'):
            extra_compile_args.extend(['-g'])
            # O3は性能維持のため削除しない
        else:
            # Release mode での追加最適化
            extra_compile_args.extend([
                '-Ofast',           # O3より積極的な最適化
                '-flto',            # Link Time Optimization
                '-fno-math-errno',  # 数学関数の高速化
            ])
    else:
        # Linux 等: ローカル LibRaw / libomp を rpath で解決
        if libomp_include and libomp_lib:
            extra_compile_args.extend(["-fopenmp"])
            extra_link_args.extend(["-fopenmp"])
        for _ld in libraw_lib_dirs + ([libomp_lib] if libomp_lib else []):
            if _ld:
                rpath = _loader_relative_rpath(_ld)
                if rpath:
                    local_rpaths.append(rpath)
                    extra_link_args.extend(["-Wl,-rpath," + rpath])
    
    # 警告レベル
    if sys.platform != 'win32':
        extra_compile_args.extend([
            '-Wall',
            '-Wextra',
            '-Wno-unused-parameter',
            '-Wno-missing-field-initializers'
        ])
    
    # プリプロセッサ定義
    define_macros = [
        ('VERSION_INFO', f'"{package_version}"'),
    ]
    
    if is_apple_platform():
        define_macros.append(('APPLE_PLATFORM', '1'))
        define_macros.append(('__arm64__', '1'))
        define_macros.append(('GPU_METAL_ENABLED', '1'))  # GPU Metal実装を有効化
        if is_apple_silicon():
            define_macros.append(('__arm64__', '1'))
    
    # pybind11拡張の作成
    ext = Pybind11Extension(
        "libraw_enhanced._core",
        sources=sources,
        include_dirs=include_dirs,
        libraries=libraries,
        library_dirs=library_dirs,
        extra_objects=libraw_extra_objects,
        define_macros=define_macros,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        language='c++',
        cxx_std=17,
    )
    ext._local_rpaths = local_rpaths
    
    return ext

if __name__ == "__main__":
    print("=" * 60)
    print("LibRaw Enhanced Build Configuration")
    print("=" * 60)
    print(f"Platform: {platform.system()}")
    print(f"Machine: {platform.machine()}")
    print(f"Python: {sys.version}")
    print(f"Apple Platform: {is_apple_platform()}")
    print(f"Apple Silicon: {is_apple_silicon()}")
    print("=" * 60)


# セットアップ実行
try:
    ext_module = create_extension()
except Exception as e:
    print(f"Error creating extension: {e}")
    sys.exit(1)

setup(
    ext_modules=[ext_module],
    cmdclass={'build_ext': CustomBuildExt},
    zip_safe=False,
)
