from typing import List, Optional

import numpy as np
from scipy.ndimage import median_filter

from core.models import EtchGroove, EtchingLayerResult


def analyze_cathode_etching(
    layer_key: str,
    layer_label: str,
    s_um: np.ndarray,
    t_cathode_um: np.ndarray,
    valid_mask: np.ndarray,
    altered_t_um: Optional[np.ndarray] = None,
    t0_spec_um: Optional[float] = None,
    min_groove_width_um: float = 5.0,
) -> EtchingLayerResult:
    """Shoulder-interpolated baseline T0(s) cathode etching quantification + LOD (M8)."""
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 5:
        return EtchingLayerResult(
            layer_key=layer_key,
            layer_label=layer_label,
            t0_mean_um=0.0,
            sigma_intact_um=0.0,
            lod_um=0.0,
            lod_pct=0.0,
            intact_mean_um=0.0,
            intact_std_um=0.0,
            intact_width_um=0.0,
        )

    s_v = s_um[valid_idx]
    t_v = t_cathode_um[valid_idx]
    ds_um = float(np.median(np.diff(s_v))) if len(s_v) > 1 else 1.0

    # Gentle median filter (~3 um) to suppress 1-px grain noise
    k_med = max(3, int(round(3.0 / max(ds_um, 0.1))) | 1)
    t_smooth = median_filter(t_v, size=min(k_med, len(t_v) | 1))

    # Iterative downward-outlier clipping to isolate intact (non-etched) shoulders
    intact_mask = np.ones(len(t_v), dtype=bool)
    for _ in range(4):
        if intact_mask.sum() < 5:
            break
        s_in = s_v[intact_mask]
        t_in = t_smooth[intact_mask]
        # Linear trend across intact points handles coating slope/tilt (M8)
        slope, intercept = np.polyfit(s_in, t_in, 1)
        trend = slope * s_v + intercept
        resid_in = t_in - (slope * s_in + intercept)
        # Robust sigma via MAD
        mad = float(np.median(np.abs(resid_in - np.median(resid_in))))
        sigma_rob = max(1.4826 * mad, 0.25)
        new_intact = (trend - t_smooth) <= (2.5 * sigma_rob)
        if np.array_equal(new_intact, intact_mask):
            break
        if new_intact.sum() >= max(5, int(0.10 * len(t_v))):
            intact_mask = new_intact
        else:
            break

    # Compute intact roughness sigma_intact and LOD = 2 * sigma_intact
    if intact_mask.sum() >= 5:
        s_in = s_v[intact_mask]
        t_in = t_v[intact_mask]
        slope, intercept = np.polyfit(s_in, t_in, 1)
        resid_in = t_in - (slope * s_in + intercept)
        sigma_intact = float(np.std(resid_in))
        t0_v = np.interp(s_v, s_in, t_smooth[intact_mask])
    elif t0_spec_um is not None and t0_spec_um > 0:
        sigma_intact = float(np.std(t_v))
        t0_v = np.full_like(t_v, float(t0_spec_um))
    else:
        sigma_intact = float(np.std(t_v))
        t0_v = np.full_like(t_v, float(np.percentile(t_smooth, 90)))

    t0_mean = float(np.mean(t0_v))
    lod_um = 2.0 * sigma_intact
    lod_pct = (lod_um / (t0_mean + 1e-6)) * 100.0

    depth_v = np.maximum(0.0, t0_v - t_v)
    above_lod = (t0_v - t_smooth) > max(lod_um, 0.5)

    # Segment contiguous grooves exceeding LOD
    grooves: List[EtchGroove] = []
    in_groove_mask = np.zeros(len(t_v), dtype=bool)
    padded = np.concatenate(([False], above_lod, [False]))
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    total_valid_width = float(len(t_v) * ds_um)
    g_idx = 0
    for st, en in zip(starts, ends):
        w_um = float((en - st) * ds_um)
        if w_um < min_groove_width_um:
            continue
        g_idx += 1
        in_groove_mask[st:en] = True
        g_depth = depth_v[st:en]
        g_t0 = t0_v[st:en]
        g_rem = t_v[st:en]
        max_d = float(np.max(g_depth))
        max_r = float(max_d / (float(np.mean(g_t0)) + 1e-6) * 100.0)
        # Bottom mean: points with depth >= 50% of max depth
        bot_mask = g_depth >= (0.5 * max_d)
        bot_mean_d = float(np.mean(g_depth[bot_mask])) if bot_mask.any() else float(np.mean(g_depth))
        bot_mean_r = float(bot_mean_d / (float(np.mean(g_t0)) + 1e-6) * 100.0)

        alt_mean = None
        eff_d = None
        eff_r = None
        if altered_t_um is not None:
            g_alt = altered_t_um[valid_idx[st:en]]
            if float(np.max(g_alt)) > 0:
                alt_mean = round(float(np.mean(g_alt)), 2)
                eff_d_val = float(np.mean(np.maximum(0.0, g_t0 - np.maximum(0.0, g_rem - g_alt))))
                eff_d = round(eff_d_val, 2)
                eff_r = round(eff_d_val / (float(np.mean(g_t0)) + 1e-6) * 100.0, 2)

        grooves.append(
            EtchGroove(
                layer_key=layer_key,
                layer_label=layer_label,
                groove_index=g_idx,
                start_um=round(float(s_v[st]), 2),
                end_um=round(float(s_v[en - 1]), 2),
                width_um=round(w_um, 2),
                width_ratio_pct=round(w_um / (total_valid_width + 1e-6) * 100.0, 2),
                t0_baseline_um=round(float(np.mean(g_t0)), 2),
                max_depth_um=round(max_d, 2),
                max_rate_pct=round(max_r, 2),
                bottom_mean_depth_um=round(bot_mean_d, 2),
                bottom_mean_rate_pct=round(bot_mean_r, 2),
                min_remaining_um=round(float(np.min(g_rem)), 2),
                lod_um=round(lod_um, 2),
                above_lod=max_d > lod_um,
                altered_mean_um=alt_mean,
                eff_depth_um=eff_d,
                eff_rate_pct=eff_r,
            )
        )

    non_groove = ~in_groove_mask
    intact_mean = float(np.mean(t_v[non_groove])) if non_groove.any() else t0_mean
    intact_std = float(np.std(t_v[non_groove])) if non_groove.any() else sigma_intact
    intact_w = float(non_groove.sum() * ds_um)

    etched_mean = round(float(np.mean(t_v[in_groove_mask])), 2) if in_groove_mask.any() else None
    etched_std = round(float(np.std(t_v[in_groove_mask])), 2) if in_groove_mask.any() else None
    etched_w = round(float(in_groove_mask.sum() * ds_um), 2)

    return EtchingLayerResult(
        layer_key=layer_key,
        layer_label=layer_label,
        t0_mean_um=round(t0_mean, 2),
        sigma_intact_um=round(sigma_intact, 2),
        lod_um=round(lod_um, 2),
        lod_pct=round(lod_pct, 2),
        intact_mean_um=round(intact_mean, 2),
        intact_std_um=round(intact_std, 2),
        intact_width_um=round(intact_w, 2),
        etched_mean_um=etched_mean,
        etched_std_um=etched_std,
        etched_width_um=etched_w,
        grooves=grooves,
        s_um=[round(float(v), 2) for v in s_v],
        t_profile_um=[round(float(v), 2) for v in t_v],
        t0_profile_um=[round(float(v), 2) for v in t0_v],
        depth_profile_um=[round(float(v), 2) for v in depth_v],
    )
