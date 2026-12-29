"""
LibRaw Enhanced - High-Level API Implementation
rawpy互換のユーザーフレンドリーなAPIを提供
"""

import os
import warnings
import numpy as np
from typing import Optional, Union, Tuple, Any, Dict
from pathlib import Path

try:
    from ._version import __version__
    from ._core import (
        LibRawWrapper,
        ImageInfo,
    )
    _CORE_AVAILABLE = True
except ImportError as e:
    _CORE_AVAILABLE = False
    from ._version import __version__
    warnings.warn(f"Core module not available: {e}")
    
    # Create dummy classes for type annotations when core not available
    class LibRawWrapper: pass
    class ImageInfo: pass

from .constants import (
    FBDDNoiseReduction,
    HighlightMode,
    ColorSpace,
    DemosaicAlgorithm,
    get_default_params,
)

# The highlight_mode >= 4 warning is issued once per process.
_warned_highlight_mode = False


class RawImage:
    """
    RAW画像を扱うためのメインクラス
    
    rawpyのRawPyオブジェクトとの互換性を提供しながら、
    LibRaw Enhancedの拡張機能にもアクセス可能。
    
    使用例:
        with libraw_enhanced.imread('image.CR2') as raw:
            rgb = raw.postprocess(use_camera_wb=True)
    """
    
    def __init__(self, filepath: Optional[str] = None):
        self._last_timing_info = None  # 最後の処理の計測情報
        """
        RawImageオブジェクトを初期化
        
        Args:
            filepath: RAWファイルのパス（オプション）
        """
        if not _CORE_AVAILABLE:
            raise RuntimeError("LibRaw Enhanced core module not available")
            
        self._wrapper = LibRawWrapper()
        self._filepath = None
        self._is_loaded = False
        self._image_info = None
        self._raw_data = None
        self._color_matrix: Optional[np.ndarray] = None
        self._color_matrix_prophoto: Optional[np.ndarray] = None
        self._highlight_mask: Optional[np.ndarray] = None
        self._lateral_ca_field: Optional[Dict[str, Any]] = None
        self._chroma_reference_level: Optional[float] = None
        self._signal_metadata: Optional[Dict[str, Any]] = None
        self._unrepaired_patches: Optional[Dict[str, Any]] = None
        self._pre_sun_glow: Optional[Dict[str, Any]] = None
        self._last_params = get_default_params()
        
        if filepath is not None:

            self.load_file(filepath)

    def _clear_cached_state(self):
        self._filepath = None
        self._is_loaded = False
        self._image_info = None
        self._raw_data = None
        self._color_matrix = None
        self._color_matrix_prophoto = None
        self._highlight_mask = None
        self._lateral_ca_field = None
        self._chroma_reference_level = None
        self._signal_metadata = None
        self._unrepaired_patches = None
        self._pre_sun_glow = None
    
    def load_file(self, filepath: str):
        """
        RAWファイルを読み込み（rawpy互換：自動でunpackも実行）
        
        Args:
            filepath: RAWファイルのパス
            
        Raises:
            FileNotFoundError: ファイルが存在しない場合
            RuntimeError: ファイル読み込みに失敗した場合
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"RAW file not found: {filepath}")
        
        self._clear_cached_state()

        # ファイル読み込み
        load_result = self._wrapper.load_file(filepath)
        if load_result != 0:
            raise RuntimeError(f"Failed to load RAW file: {load_result}")
        
        # rawpy互換：自動でunpackを実行
        unpack_result = self._wrapper.unpack()
        if unpack_result != 0:
            self._wrapper.close()
            self._clear_cached_state()
            raise RuntimeError(f"Failed to unpack RAW data: {unpack_result}")
        
        self._filepath = str(Path(filepath).resolve())
        self._is_loaded = True
        self._image_info = None  # 次回アクセス時に更新
        self._raw_data = None   # 次回アクセス時に更新
    
    def load_buffer(self, buffer: Union[bytes, bytearray, memoryview, np.ndarray]):
        """
        メモリバッファからRAWデータを読み込み
        
        Args:
            buffer: RAWデータのバッファ（bytes またはnumpy配列）
            
        Raises:
            RuntimeError: データ読み込みに失敗した場合
        """
        if isinstance(buffer, np.ndarray):
            if not buffer.flags.c_contiguous:
                buffer = np.ascontiguousarray(buffer)
            buffer = memoryview(buffer).cast("B")
        else:
            try:
                buffer = memoryview(buffer)
            except TypeError as exc:
                raise TypeError(
                    "buffer must be bytes, bytearray, memoryview, or numpy.ndarray"
                ) from exc
            if not buffer.contiguous:
                buffer = memoryview(buffer.tobytes())
            if buffer.format != "B" or buffer.ndim != 1:
                buffer = buffer.cast("B")

        self._clear_cached_state()

        load_result = self._wrapper.load_buffer(buffer)
        if load_result != 0:
            raise RuntimeError(f"Failed to load RAW buffer: {load_result}")

        unpack_result = self._wrapper.unpack()
        if unpack_result != 0:
            self._wrapper.close()
            self._clear_cached_state()
            raise RuntimeError(f"Failed to unpack RAW data: {unpack_result}")

        self._filepath = "<buffer>"
        self._is_loaded = True
        self._image_info = None
        self._raw_data = None
    
    def postprocess(self,
                   # Basic processing parameters (rawpy compatible)
                   use_camera_wb: bool = True,
                   half_size: bool = False,
                   four_color_rgb: bool = False,
                   output_bps: int = 16,
                   user_flip: Optional[int] = None,
                   
                   # Demosaicing parameters
                   demosaic_algorithm: DemosaicAlgorithm = DemosaicAlgorithm.VNG,
                   dcb_iterations: int = 0,
                   dcb_enhance: bool = False,
                   green_matching: bool = False,
                   
                   # Noise reduction parameters
                   fbdd_noise_reduction: FBDDNoiseReduction = FBDDNoiseReduction.Off,
                   noise_thr: Optional[float] = None,
                   median_filter_passes: int = 0,
                   
                   # White balance parameters
                   use_auto_wb: bool = False,
                   user_wb: Optional[Tuple[float, float, float, float]] = None,
                   
                   # Color space and output parameters
                   output_color: ColorSpace = ColorSpace.sRGB,
                   
                   # Brightness and exposure parameters
                   bright: float = 1.0,
                   no_auto_bright: bool = False,
                   auto_bright_thr: Optional[float] = None,
                   adjust_maximum_thr: float = 0.75,
                   
                   # Highlight processing
                   highlight_mode: HighlightMode = HighlightMode.Clip,
                   
                   # Exposure correction parameters (rawpy compatible)
                   exp_shift: float = 1.0,
                   exp_preserve_highlights: float = 0.0,
                   
                   # Gamma and scaling
                   gamma: Tuple[float, float] = (0.0, 0.0), # (2.222, 4.5),
                   no_auto_scale: bool = False,
                   
                   # Color correction parameters (rawpy compatible)
                   chromatic_aberration: Optional[Tuple[float, float]] = None,
                   
                   # User adjustments
                   user_black: Optional[int] = None,
                   user_sat: Optional[int] = None,
                   
                   # File-based corrections (rawpy compatible)
                   bad_pixels_path: Optional[str] = None,
                   
                   # LibRaw Enhanced extensions
                   use_gpu_acceleration: Optional[bool] = False,
                   preprocess: bool = False,

                   # Defringe (chromatic aberration fringe removal)
                   defringe: bool = False,
                   defringe_radius: float = 10.0,
                   defringe_strength: float = 10.0,
                   defringe_green: bool = False,
                   defringe_green_strength: float = 0.3,

                   # Lateral CA correction (post-demosaic, LCA2)
                   lateral_ca_correction: bool = False,
                   return_highlight_mask: bool = False,

                   # Axial CA cleanup via cross-channel guided filter
                   axial_ca_correction: bool = False,
                   axial_ca_radius: int = 6,
                   axial_ca_epsilon: float = 1e-4,
                   axial_ca_strength: float = 0.3,

                   # 末尾に追加（位置引数で呼ぶ既存コードをずらさないため）
                   lateral_ca_highlight_mask: bool = False,
                   output_tonemap: bool = True,
                   *,
                   # Known defect sites, (N, 2) of (row, col) in the raw_image frame
                   hot_pixels: Optional[np.ndarray] = None,
                   sun_glow: bool = True) -> np.ndarray:
        """
        Develop a RAW image using rawpy-compatible parameters plus
        LibRaw Enhanced corrections.
        
        Args:
            # Basic processing parameters
            use_camera_wb: Use camera white balance settings
            half_size: Output half-size image for speed. A Bayer mosaic is
                reduced block by block (each 2x2 -> one RGB pixel, no
                interpolation); X-Trans is demosaiced at full size and then
                averaged 2x2. Ignored with preprocess=True.
            four_color_rgb: Use separate interpolation for two green components
            output_bps: Output bit depth. 8/16 return integer arrays clipped
                to display range; 32 returns float32 and preserves HDR values.
            user_flip: Output rotation as LibRaw/rawpy flip codes: 0=none,
                3=180, 5=90 CCW, 6=90 CW (90/180/270 also accepted), -1=use the
                orientation stored in the file. Default (None) does not rotate.
            
            # Demosaicing parameters
            demosaic_algorithm: Demosaicing algorithm (VNG, AHD, etc.)
            dcb_iterations: DCB interpolation iterations
            dcb_enhance: DCB color enhancement
            green_matching: Equalise the two green sites of a Bayer sensor
                before demosaic (skipped for X-Trans and in half_size mode)
            
            # Noise reduction parameters  
            fbdd_noise_reduction: FBDD noise reduction level
            noise_thr: Wavelet denoising threshold
            median_filter_passes: Median filter passes
            
            # White balance parameters
            use_auto_wb: Use automatic white balance
            user_wb: Custom white balance multipliers (R,G,B,G); None uses
                the camera/auto/daylight white balance chosen by the other options
            
            # Color and output parameters
            output_color: Output color space (sRGB, Adobe RGB, etc.)
            
            # Brightness and exposure parameters
            bright: Linear brightness multiplier (applied before gamma)
            no_auto_bright: Accepted for rawpy compatibility; no automatic
                brightness is ever applied
            auto_bright_thr: Accepted but unused (see no_auto_bright)
            adjust_maximum_thr: Maximum adjustment threshold
            
            # Highlight processing
            highlight_mode: Clip (0) clips saturated values at the white level
                after white balance, like LibRaw; Unclip (1) keeps superwhite
                values; Blend (2) is not implemented and raises LibRawError;
                Rebuild (3) reconstructs highlights. 4 and above (rawpy's
                stronger Rebuild levels) behave like 3 and warn once.
            output_tonemap: Highlight shoulder for 8/16-bit output of Rebuild,
                applied in linear light before gamma: values up to 0.6 are
                unchanged, a flat white becomes 0.95 and nothing exceeds 1.
                output_bps=32 is never changed. False disables it (integer
                output then clips at 1).
            sun_glow: Keyword only. Brighten a clipped sun by up to 3 EV and add
                its glare, after the recovery of highlight_mode >= Rebuild. Photos
                without a sun are unchanged; a warm lamp may count as one. The
                replaced pixels are available as `pre_sun_glow`.
            
            # Exposure correction
            exp_shift: Exposure shift in linear scale (0.25-8.0), applied like
                bright before gamma
            exp_preserve_highlights: Highlight preservation (0.0-1.0); accepted
                but not implemented
            
            # Gamma and scaling
            gamma: Gamma curve (power, slope) tuple
            no_auto_scale: Disable automatic scaling
            
            # Color correction (rawpy compatible; legacy RAW-space radial scaling)
            chromatic_aberration: Tuple of (red_scale, blue_scale) applied as
                a radial scale to the R and B CFA planes before demosaic.
                Defaults to (1.0, 1.0) → no correction.  Prefer
                `lateral_ca_correction=True` (post-demosaic LCA2 correction)
                for new code; this legacy path is kept only for backwards
                compatibility with callers that hand-tuned values.  The
                previous auto-estimation mode has been retired (it produced
                radial artifacts on real-world images).
            
            # Lateral CA correction
            lateral_ca_correction: Correct lateral (transverse) chromatic
                aberration (LCA2). The R/B shifts relative to G are measured
                per 128 px cell on the log-gradient magnitude, fitted with a
                radial model (per-channel a1*r + a3*r^3 plus a translation and
                a range-limited local residual grid) and applied by bilinear
                resampling; G is untouched. The shifts are estimated right
                after highlight reconstruction. Clipped pixels are
                excluded (the highlight mask for highlight_mode >= Rebuild,
                the saturation level below that). When the fit is poor
                ("failed") or the correction would gain less than 0.05 px
                ("skipped"), the image is left bit-identical to the
                uncorrected one. Status and diagnostics are in
                `lateral_ca_field` (keys `status`, `reason`, ...).
            return_highlight_mask: Expose the pre-recovery soft mask as
                `highlight_mask` after the call, including when recovery is
                disabled. Pixel output is unchanged.
            lateral_ca_highlight_mask: Build the highlight mask independently
                of `highlight_mode` and use it to exclude clipped pixels from
                the lateral CA estimate (the same mask `return_highlight_mask`
                returns). Off (default): the estimate uses the mask only for
                highlight_mode >= Rebuild, else the saturation level.

            # User adjustments
            user_black: Custom black level (-1=auto)
            user_sat: Custom saturation level (-1=auto)
            
            # File-based corrections
            bad_pixels_path: Path to bad pixels file
            hot_pixels: Keyword only. (N, 2) of (row, col) in the full raw_image
                frame (margins included). A listed site is repaired only when it
                stands out in this photo. None or empty changes nothing.
            
            # LibRaw Enhanced extensions
            use_gpu_acceleration: Use the Metal pipeline when available.
            preprocess: If true, stops processing before demosaicing and returns the raw/modified bayer data.

            # Defringe parameters
            defringe: If True, apply linear RGB chromatic aberration fringe removal before output gamma.
            defringe_radius: Gaussian blur radius for fringe detection (default 10.0).
            defringe_strength: Correction strength and detection sensitivity (default 10.0).
            defringe_green: Also correct green fringes. Disabled by default because
                weak green dominance can be real texture, not a fringe.

            # Axial CA parameters
            axial_ca_correction: Guided-filter axial CA cleanup. Off by default.

        Returns:

            numpy.ndarray: Processed RGB image array (height, width, channels)
            
        Raises:
            RuntimeError: If no RAW file loaded or processing fails
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        
        # Build processing parameters from all rawpy-compatible parameters
        from .constants import DemosaicAlgorithm
        
        global _warned_highlight_mode
        if int(highlight_mode) > 3 and not _warned_highlight_mode:
            _warned_highlight_mode = True
            warnings.warn("highlight_mode 4 and above behaves like 3 (Rebuild)",
                          UserWarning, stacklevel=2)

        # Forward extension flags to the C++ processing layer.
        gpu_acceleration = use_gpu_acceleration
        
        # Build the parameter dict consumed by the pybind/C++ wrapper.
        params = {
            # Basic processing parameters
            'use_camera_wb': use_camera_wb,
            'half_size': half_size,
            'four_color_rgb': four_color_rgb,
            'output_bps': output_bps,
            'user_flip': user_flip if user_flip is not None else 0,
            
            # Demosaicing parameters
            'demosaic_algorithm': int(demosaic_algorithm),
            'dcb_iterations': dcb_iterations,
            'dcb_enhance': dcb_enhance,
            'green_matching': green_matching,
            
            # Noise reduction parameters
            'fbdd_noise_reduction': int(fbdd_noise_reduction),
            'noise_thr': float(noise_thr) if noise_thr is not None else 0.0,
            'median_filter_passes': median_filter_passes,
            
            # White balance parameters
            'use_auto_wb': use_auto_wb,
            'user_wb': list(user_wb) if user_wb is not None else [0.0, 0.0, 0.0, 0.0],
            
            # Color space and output parameters
            'output_color_space': int(output_color),
            
            # Brightness and exposure parameters
            'bright': float(bright),
            'no_auto_bright': no_auto_bright,
            'auto_bright_thr': float(auto_bright_thr) if auto_bright_thr is not None else 0.01,
            'adjust_maximum_thr': float(adjust_maximum_thr),
            
            # Highlight processing
            'highlight_mode': int(highlight_mode),
            'sun_glow': bool(sun_glow),
            'output_tonemap': bool(output_tonemap),
            
            # Exposure correction parameters
            'exp_shift': float(exp_shift) if exp_shift is not None else 1.0,
            'exp_preserve_highlights': float(exp_preserve_highlights),
            
            # Gamma and scaling
            'gamma_power': float(gamma[0]),
            'gamma_slope': float(gamma[1]),
            'no_auto_scale': no_auto_scale,
            
            # Color correction parameters
            'chromatic_aberration_red': float(chromatic_aberration[0]) if chromatic_aberration else 1.0,
            'chromatic_aberration_blue': float(chromatic_aberration[1]) if chromatic_aberration else 1.0,
            
            # User adjustments
            'user_black': user_black if user_black is not None else -1,
            'user_sat': user_sat if user_sat is not None else -1,
            
            # File-based corrections
            'bad_pixels_path': bad_pixels_path if bad_pixels_path is not None else '',
            
            # LibRaw Enhanced extensions
            'use_gpu_acceleration': gpu_acceleration,
            'preprocess': preprocess,

            # Defringe
            'defringe': defringe,
            'defringe_radius': float(defringe_radius),
            'defringe_strength': float(defringe_strength),
            'defringe_green': bool(defringe_green),
            'defringe_green_strength': float(defringe_green_strength),

            # Lateral CA correction (post-demosaic, LCA2)
            'lateral_ca_correction': bool(lateral_ca_correction),
            'return_highlight_mask': bool(return_highlight_mask),
            'lateral_ca_highlight_mask': bool(lateral_ca_highlight_mask),

            # Axial CA cleanup via cross-channel guided filter
            'axial_ca_correction': bool(axial_ca_correction),
            'axial_ca_radius': int(axial_ca_radius),
            'axial_ca_epsilon': float(axial_ca_epsilon),
            'axial_ca_strength': float(axial_ca_strength),
        }
                
        # Convert parameter dict to the format expected by C++

        float_params = {}
        int_params = {}
        bool_params = {}
        string_params = {}
        
        # Categorize parameters by type
        for key, value in params.items():
            if isinstance(value, bool):
                bool_params[key] = value
            elif isinstance(value, int):
                int_params[key] = value
            elif isinstance(value, float):
                float_params[key] = value
            elif isinstance(value, str):
                string_params[key] = value
            elif isinstance(value, list) and len(value) == 4:
                # Handle user_wb array
                if key == 'user_wb':
                    for i, val in enumerate(value):
                        float_params[f'user_wb_{i}'] = float(val)
        
        # Execute processing with categorized parameters
        self._signal_metadata = None
        self._unrepaired_patches = None
        self._pre_sun_glow = None
        result_image = self._wrapper.process_with_dict(
            float_params, int_params, bool_params, string_params,
            [] if hot_pixels is None else
            np.asarray(hot_pixels, np.int32).reshape(-1, 2).tolist()
        )
        self._last_params = params.copy()
        self._color_matrix_prophoto = None
        self._highlight_mask = None
        self._lateral_ca_field = None
        self._chroma_reference_level = None
        self._signal_metadata = None
        self._unrepaired_patches = None
        self._pre_sun_glow = None
        
        # Save timing information for profiling

        if hasattr(result_image, 'timing_info'):
            self._last_timing_info = result_image.timing_info
            
        # Save camera color transformation matrix if available
        if hasattr(result_image, 'color_matrix'):
            self._color_matrix = np.array(result_image.color_matrix, dtype=np.float32)
        if hasattr(result_image, 'color_matrix_prophoto'):
            self._color_matrix_prophoto = np.array(
                result_image.color_matrix_prophoto, dtype=np.float32)
        if hasattr(result_image, 'highlight_mask'):
            self._highlight_mask = result_image.highlight_mask
        if hasattr(result_image, 'lateral_ca_field'):
            self._lateral_ca_field = result_image.lateral_ca_field
        if hasattr(result_image, 'chroma_reference_level'):
            self._chroma_reference_level = result_image.chroma_reference_level
        if hasattr(result_image, 'signal_metadata') and result_image.signal_metadata is not None:
            self._signal_metadata = dict(result_image.signal_metadata)
        self._unrepaired_patches = getattr(result_image, 'unrepaired_patches', None)
        self._pre_sun_glow = getattr(result_image, 'pre_sun_glow', None)
        
        # Convert to NumPy array and return
        # (defringe is applied inside the C++ pipeline before quantization)
        return result_image.to_numpy()
    
    def unpack(self):

        """
        RAWデータの展開処理
        
        通常は自動的に実行されるため、明示的に呼び出す必要はありません。
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        
        unpack_result = self._wrapper.unpack()
        if unpack_result != 0:
            raise RuntimeError(f"Failed to unpack RAW data: {unpack_result}")
    
    def get_timing_info(self):
        """
        最後の処理の詳細計測情報を取得
        
        Returns:
            ProcessingTimes: 処理時間の詳細情報 (利用可能な場合)
            None: 計測情報が利用できない場合
        """
        return self._last_timing_info
    
    def get_threshold(self) -> float:
        """
        threshold = maximum / data_maximum の値を返す。

        RAWファイルの処理後にハイライトリカバリに使うデフォルトの閾値として利用できる。

        Returns:
            float: threshold 値（data_maximum が 0 の場合は 1.0）

        Raises:
            RuntimeError: RAW ファイルが読み込まれていない場合
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        return self._wrapper.get_threshold()

    def highlight_stage_saturation_level(self, highlight_mode: int = 3) -> float:
        """
        センサーの飽和値 max(1, 1/threshold)。デコードが軸上色収差・デフリンジに使う
        固定の基準と同じ定義で、画像の中身には依らない。postprocess() の後に呼ぶこと
        (threshold が決まるため)。`highlight_mode` は互換のために残した引数で、使わない。

        Raises:
            RuntimeError: RAW ファイルが読み込まれていない場合
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        return self._wrapper.highlight_stage_saturation_level()

    def get_output_geometry(self, half_size: bool = False) -> Dict[str, Any]:
        """
        センサー固有変換（例: Fuji honeycomb rotate）を含めた
        想定出力サイズを返す。

        Args:
            half_size: half-size 出力前提で計算するか

        Returns:
            dict: width/height と補助フラグ
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        return self._wrapper.get_output_geometry(bool(half_size))

    def defringe(self,
                 image: np.ndarray,
                 radius: float = 10.0,
                 strength: float = 10.0,
                 defringe_green: bool = False,
                 *,
                 edge_threshold: float = 0.1,
                 chroma_threshold: float = 0.15,
                 green_strength: float = 0.3,
                 reference_level: float = 0.0,
                 edge_reference: float = 0.0,
                 color_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        色収差フリンジ除去（linear RGB guide-green chroma-ratio suppression）。

        linear RGB 上で G チャンネルを構造ガイドとして使い、局所的な
        log(R/G), log(B/G) の異常を抑制します。gamma や出力色空間に依存
        しにくいよう、pipeline 内では output color-space conversion と
        gamma correction の前に実行されます。

        Algorithm:
          1. G からエッジガイドを作り、log(R/G), log(B/G) を計算
          2. log-ratio を Gaussian blur して周辺の自然な色比を推定
          3. 明るい高コントラスト境界上の、細い紫異常を検出
          4. 紫フリンジは R/B を、輪郭の両側の色を結ぶ線分上の最も近い色へ寄せる
             (線分の近くの画素 = 本物の色の縁は動かさない。0.14.1 以降。以前は G を上限とする
             ぼかした色比へ寄せていた)

        Args:
            image: 入力画像 (H, W, 3) float32 linear RGB, 値域は 0.0〜1.0 以上でも可
            radius: Gaussian blur 半径（ピクセル）。デフォルト 10.0
            strength: 補正強度と検出感度。デフォルト 10.0
            defringe_green: 緑フリンジも補正するか。自然な緑ハイライト保護のためデフォルト False。
            reference_level: > 0 のとき、画像全体の G の最大値の代わりに使う固定の基準
                (画素値と同じ単位)。明るさの正規化に使い、画面全体の明るさのスイッチ
                (scene_highlight_gate) も開いたままにする。<= 0 (既定) は画像から求める
            edge_reference: > 0 のとき、画像全体の輪郭 (sqrt(G / reference_level) の Sobel) の
                最大値の代わりに使う固定の基準。<= 0 (既定) は画像から求める
            color_matrix: 3x3 または 3x4 の行列。指定すると結果に掛ける (クリップしない。
                4 列目は足す)。float32 の out @ M[:, :3].T + M[:, 3] との差は 1 ulp 以内

        Returns:
            numpy.ndarray: フリンジ除去後の新しい (H, W, 3) float32 配列

        Raises:
            RuntimeError: RAW ファイルが読み込まれていない場合
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        arr = np.ascontiguousarray(image, dtype=np.float32)
        return self._wrapper.defringe(arr, radius, strength, defringe_green,
                                      edge_threshold, chroma_threshold, green_strength,
                                      float(reference_level), float(edge_reference), color_matrix)

    def ca_axial_cleanup(self,
                         image: np.ndarray,
                         radius: int = 6,
                         epsilon: float = 1e-4,
                         strength: float = 0.3,
                         reference_level: float = 0.0) -> np.ndarray:
        """
        軸上色収差の除去 (チャンネル間ガイデッドフィルタ)。新しい numpy 配列を返す。
        デコード中の axial_ca_correction と同じ処理 (同じ GPU / CPU の振り分け) を単体で掛ける。

        Args:
            image: 入力画像 (H, W, 3) float32 linear RGB。HDR 値も可。
            radius: フィルタ半径（ピクセル）。デフォルト 6
            epsilon: 正則化項。デフォルト 1e-4
            strength: 補正の強さ。デフォルト 0.3
            reference_level: > 0 のとき、画像全体の G の最大値の代わりに使う固定の基準
                (画素値と同じ単位)。<= 0 (既定) は画像の最大値を使う

        Returns:
            numpy.ndarray: 処理後の新しい (H, W, 3) float32 配列

        Raises:
            RuntimeError: RAW ファイルが読み込まれていない場合
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded. Call load_file() first.")
        arr = np.ascontiguousarray(image, dtype=np.float32)
        return self._wrapper.ca_axial_cleanup(arr, int(radius), float(epsilon), float(strength),
                                           float(reference_level))

    def close(self):
        """リソースの解放"""
        if self._wrapper:
            self._wrapper.close()
        self._clear_cached_state()
    
    # コンテキストマネージャサポート
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    # プロパティ（rawpy互換）
    @property
    def raw_image(self) -> np.ndarray:
        """
        展開されたRAW画像データを取得
        
        Returns:
            numpy.ndarray: RAW画像データ配列
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        
        # キャッシュされたRAWデータがあれば返す
        if self._raw_data is not None:
            return self._raw_data
        
        # LibRawWrapperから直接numpy配列として取得
        try:
            raw_array = self._wrapper.get_raw_image_as_numpy()
            self._raw_data = raw_array
            return raw_array
        except Exception as e:
            # フォールバック：基本情報のみ返す
            info = self.sizes
            print(f"⚠️ RAW data access failed: {e}, returning zeros")
            return np.zeros((info.raw_height, info.raw_width), dtype=np.uint16)
    
    @property
    def sizes(self) -> ImageInfo:
        """
        画像サイズ情報を取得
        
        Returns:
            ImageInfo: 画像メタデータ情報
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        
        if self._image_info is None:
            self._image_info = self._wrapper.get_image_info()
        
        return self._image_info
    
    @property
    def is_xtrans(self) -> bool:
        """
        画像がX-Transセンサーか判定
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        return self.sizes.is_xtrans
        
    @property
    def is_bayer(self) -> bool:
        """
        画像がBayer配列か判定 (X-Transでない場合はBayerとみなす)
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        return not self.sizes.is_xtrans
    
    @property
    def color_desc(self) -> bytes:
        """
        RAW画像のBayer配列の色配置パターン記述子を取得します。
        例: b'RGBG'
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        # pybind11経由で抽出された文字列(str)を利用してbytesに変換（上位互換のため）
        return self.sizes.color_desc.encode('ascii')
        
    def get_bayer_pattern_offset(self, img_pre: Optional[np.ndarray] = None) -> Tuple[int, int]:
        """
        DemosaicNet等で必要となる固定レイアウト(GRBG)にアラインメントするための
        (offset_y, offset_x) を計算して返します。
        
        Bayer配列画像に対して機能します。X-Trans画像の場合は (0, 0) を返します。
        内部で前処理画像(preprocess=True)の赤チャンネルの位相を判定します。
        
        Args:
            img_pre (numpy.ndarray, optional): 既に `postprocess(preprocess=True)` で
                取得済みの画像があれば渡すことで再計算を防げます。
                
        Returns:
            Tuple[int, int]: numpy.roll(img, shift=(offset_y, offset_x), axis=(0, 1)) に使用するシフト量
        """
        if self.is_xtrans:
            return (0, 0)
            
        try:
            # 前処理画像が渡されていなければ取得する
            if img_pre is None:
                img_pre = self.postprocess(preprocess=True, no_auto_scale=True, use_camera_wb=False)
            
            # preprocess=True出力は (H, W, 3) のスパースBayerデータ
            # 各位置はRGBいずれか1チャンネルのみ非ゼロ
            # Rチャンネルの2x2グリッド上での非ゼロ位置を特定する
            r_ch = img_pre[..., 0].astype(np.float64)
            
            # 2x2位相ごとのR値の合計を計算する
            # (0,0): 偶数行・偶数列, (0,1): 偶数行・奇数列
            # (1,0): 奇数行・偶数列, (1,1): 奇数行・奇数列
            sums = {
                (0, 0): r_ch[0::2, 0::2].sum(),  # RGGB layout
                (0, 1): r_ch[0::2, 1::2].sum(),  # GRBG layout
                (1, 0): r_ch[1::2, 0::2].sum(),  # GBRG layout
                (1, 1): r_ch[1::2, 1::2].sum(),  # BGGR layout
            }
            
            # 最も赤チャンネルの値の合計が大きい位相をRの2D空間位置とみなす
            # NOTE: color_desc文字列はLibRaw内部の順序であり、2D空間レイアウトと一致しない場合がある
            # このため実際のピクセルデータから位相を検出する
            ry, rx = max(sums, key=sums.get)
            
            # アラインメント要件: DemosaicNetは R が (0, 1) の位置にあることを期待 (GRBG)
            # DemosaicNet bayer_mosaic: mask[0, 0::2, 1::2] = 1  # Red at (even row, odd col)
            # 必要なシフト量 = DemosaicNet期待位置 - 現在位置 (mod 2)
            dy = (0 - ry) % 2
            dx = (1 - rx) % 2
            
            return (dy, dx)
            
        except Exception as e:
            # Fallback for unexpected errors
            import warnings
            warnings.warn(f"Failed to calculate bayer offset: {e}")
            return (0, 0)

    def color(self) -> Dict[str, Any]:
        """
        色情報を取得（rawpy互換性のため）
        
        Returns:
            dict: 色情報の辞書
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        
        info = self.sizes
        return {
            'cam_mul': list(info.cam_mul),
            'pre_mul': list(info.pre_mul),
            'rgb_cam': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # 簡略化
        }
    
    @property
    def color_matrix(self) -> Optional[np.ndarray]:
        """
        Color transformation matrix (3x4) used to convert camera color space to output color space.
        Available only after `postprocess()` is called.
        
        Returns:
            numpy.ndarray: 3x4 layout matrix, or None if `postprocess()` has not been called.
        """
        return self._color_matrix

    @property
    def color_matrix_prophoto(self) -> Optional[np.ndarray]:
        """
        Camera RGB -> ProPhoto RGB matrix (3x4, row-major; the 4th column is an
        additive offset). Exactly the matrix applied when output_color is
        ProPhotoRGB. Available only after `postprocess()`.
        """
        return self._color_matrix_prophoto

    @property
    def sensor_metadata(self) -> Dict[str, Any]:
        """LibRaw interpreted sensor metadata after unpack, before postprocess.

        This is independent of signal_metadata and does not run GPU or image
        processing. Some fields contain LibRaw defaults, not original tags.
        """
        if not self._is_loaded:
            raise RuntimeError("RAW file must be loaded and unpacked first")
        return dict(self._wrapper.get_sensor_metadata())

    @property
    def signal_metadata(self) -> Optional[Dict[str, Any]]:
        """Exact WB, normalisation and black levels from the last decode.

        None before a supported decode and for sparse preprocess output.
        Black levels are None if subtraction
        happened outside the instrumented path. Spatial black tables are
        flagged, not represented by the four per-channel offsets. This is
        signal metadata, not a replacement for a sensor clipping mask.
        """
        return None if self._signal_metadata is None else dict(self._signal_metadata)

    @property
    def highlight_mask(self) -> Optional[np.ndarray]:
        """
        Highlight soft mask (H, W) float32 of the last `postprocess()` call, or
        None. Only available when `return_highlight_mask=True` and
        highlight_mode >= Rebuild (and not for rotated Fuji SuperCCD output).
        """
        return self._highlight_mask

    @property
    def unrepaired_patches(self) -> Optional[Dict[str, Any]]:
        """The last decode's frame without the hot pixel repair, around each repaired pixel.

        None when nothing was repaired (and for half_size / preprocess). Keys:
        `rgb` (N, 49, 49, 3) camera RGB after demosaic and lateral CA, without
        V10L; `origins` (row, col) of each patch and `pixels` (row, col) of
        each repaired pixel. Coordinates and patches are those of the image
        before `user_flip` rotation (visible frame, without margins).
        """
        return self._unrepaired_patches

    @property
    def pre_sun_glow(self) -> Optional[Dict[str, Any]]:
        """The pixels that `sun_glow` replaced in the last decode, as they were before.

        None when no sun was brightened (and for half_size). Keys: `rgb`
        (h, w, 3) camera RGB after lateral CA (approximate in the outermost few
        pixels), `origin` (row, col) of its top-left pixel in the image before
        `user_flip` rotation. Lets a caller
        take statistics (auto exposure) of the plain image without decoding twice.
        """
        return self._pre_sun_glow

    @property
    def chroma_reference_level(self) -> Optional[float]:
        """
        Fixed reference level the last `postprocess()` used for the in-decode axial CA
        cleanup and defringe (sensor saturation level, never derived from the
        image), or None when neither stage ran.
        """
        return self._chroma_reference_level

    @property
    def lateral_ca_field(self) -> Optional[Dict[str, Any]]:
        """
        Lateral CA shift field of the last `postprocess()` call, or None when
        lateral CA was not run. Dict with width, height (image size), map_w, map_h, clamp_shift and the
        (map_h, map_w) float32 arrays dx_r, dy_r, dx_b, dy_b (pixels; node
        (i, j) sits at ((i+0.5) W/map_w, (j+0.5) H/map_h); R(p + d) ~ G(p)).

        It also carries the LCA2 estimate's status and diagnostics:
        `status` ("ok" / "skipped" / "failed"), `reason`, `n_cells`,
        `coef_r`/`coef_b` (a1, a3 in px), `shift_r`/`shift_b` (tx, ty in px),
        `edge_shift`, `robust_residual`, `tangential_residual`, `edge_max`,
        `scale`, `before`/`after`/`reduction` (outer-cell misalignment, R/B),
        `grid_r`/`grid_b` (local residual grid, (gh, gw, 2)) and `cells`
        (the per-cell measurements: x, y, dx_r, dy_r, w_r, dx_b, dy_b, w_b).
        With "skipped" / "failed" the shift arrays are a zero 2x2 field and
        the image is left untouched.
        """
        return self._lateral_ca_field
        
    @property
    def params(self) -> Dict[str, Any]:
        """

        現在の処理パラメータを取得（rawpy互換性のため）
        
        Returns:
            dict: パラメータの辞書
        """
        params = self._last_params.copy()
        if 'output_color_space' in params:
            params['output_color'] = params['output_color_space']
        return params
    
    # LibRaw Enhanced拡張プロパティ
    @property
    def camera_info(self) -> Dict[str, str]:
        """
        カメラ情報を取得
        
        Returns:
            dict: カメラメーカー、モデル等の情報
        """
        if not self._is_loaded:
            raise RuntimeError("No RAW file loaded")
        
        return {
            'make': self._wrapper.get_camera_make(),
            'model': self._wrapper.get_camera_model(),
            'filepath': self._filepath,
        }
    
    @property
    def optimization_info(self) -> Dict[str, bool]:
        """
        最適化機能の利用可能性を取得
        
        Returns:
            dict: 最適化機能の利用可能性
        """
        from . import is_available, is_apple_silicon
        
        return {
            'accelerate_available': True,  # Accelerate framework is always available on macOS
            'apple_silicon': is_apple_silicon(),
            'available': is_available(),
        }
    
    def __repr__(self):
        if self._is_loaded:
            try:
                camera = f"{self._wrapper.get_camera_make()} {self._wrapper.get_camera_model()}"
                return f"<RawImage: {camera}, {self._filepath}>"
            except:
                return f"<RawImage: {self._filepath}>"
        else:
            return "<RawImage: not loaded>"


def read_sensor_metadata(filepath: str) -> Dict[str, Any]:
    """Read sensor metadata after RAW unpack without image or GPU processing."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"RAW file not found: {filepath}")
    from ._core import read_sensor_metadata_file
    return dict(read_sensor_metadata_file(str(filepath)))


def read_sensor_observation(filepath: str, *, region: Tuple[int, int, int, int]) -> Dict[str, Any]:
    """Copy a uint16 CFA region as (raw-top, raw-left, height, width)."""
    if (not isinstance(region, (tuple, list)) or len(region) != 4 or
            any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in region) or
            region[0] < 0 or region[1] < 0 or region[2] <= 0 or region[3] <= 0):
        raise ValueError("region requires integer raw top, left, positive height, width")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"RAW file not found: {filepath}")
    from ._core import read_sensor_observation_file
    return dict(read_sensor_observation_file(str(filepath), region))


def imread(filepath: str) -> RawImage:
    """
    RAWファイルを読み込み、RawImageオブジェクトを作成
    
    rawpy.imread()と互換性のあるファクトリ関数
    
    Args:
        filepath: RAWファイルのパス
        
    Returns:
        RawImage: 読み込まれたRAW画像オブジェクト
        
    Raises:
        FileNotFoundError: ファイルが存在しない場合
        RuntimeError: ファイル読み込みに失敗した場合
        
    Usage:
        # 基本的な使用方法
        with libraw_enhanced.imread('image.CR2') as raw:
            rgb = raw.postprocess()
        
        # rawpyからの移行例
        import libraw_enhanced as lre  # 元々は import rawpy
        
        with lre.imread('image.CR2') as raw:  # rawpy.imread と同じ
            rgb = raw.postprocess(use_camera_wb=True)  # rawpy と同じパラメータ
    """
    raw_image = RawImage()
    raw_image.load_file(filepath)
    return raw_image


def imread_buffer(buffer: Union[bytes, np.ndarray]) -> RawImage:
    """
    メモリバッファからRAWデータを読み込み
    
    Args:
        buffer: RAWデータのバッファ
        
    Returns:
        RawImage: 読み込まれたRAW画像オブジェクト
        
    Usage:
        with open('image.CR2', 'rb') as f:
            buffer = f.read()
        
        with libraw_enhanced.imread_buffer(buffer) as raw:
            rgb = raw.postprocess()
    """
    raw_image = RawImage()
    raw_image.load_buffer(buffer)
    return raw_image
