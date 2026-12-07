"""Dynamic equilibrium from the his-file sediment budget between two cross-sections.

Dynamic equilibrium: the net sediment export at the seaward section equals the net import
plus the river supply, i.e. net export (seaward section) = river supply (landward section),
so there is no net storage in between.

Source: the his file, NOT the map file. D-Flow FM stores per observation cross-section the
CUMULATIVE bed-load transport (cross_section_bedload_sediment_transport, kg, hourly). It is
accumulated on the flow links that update the bed and already includes MorFac, so a flux
over any interval is the difference of two stored numbers (no map-based reconstruction).
Sign: positive = in the positive section direction, which here is seaward (the river
discharge through km45 is +Q).
"""

import numpy as np

from functions.his_output import read_his_sections

SED_VAR = "cross_section_bedload_sediment_transport"   # cumulative [kg], x MorFac
Q_VAR = "cross_section_discharge"                      # [m3/s]


def tidal_cycle_budget(his_path, sea_km, river_km, morfac, cdryb, extra_kms=()):
    """
    Sediment budget per tidal cycle. A cycle runs from one ebb onset (upward zero crossing
    of the discharge at sea_km, linearly interpolated between the hourly outputs) to the
    next; the cumulative transports are interpolated to those moments and differenced.
    Returns a dict with the morphological years of the cycle centres ('morph_yr'), the
    cycle length [h] ('period_h') and per section km the transport in m3 of bed per
    PHYSICAL tidal cycle (MorFac removed): river supply = [river_km], net export = [sea_km].
    """
    kms = (sea_km, river_km, *extra_kms)
    t, cum = read_his_sections(his_path, kms, SED_VAR)
    _, q = read_his_sections(his_path, [sea_km], Q_VAR)
    th = (t - t[0]) / np.timedelta64(1, "h")
    q_sea = q[sea_km]
    up = np.where((q_sea[:-1] < 0) & (q_sea[1:] >= 0))[0]
    tc = th[up] - q_sea[up] * (th[up + 1] - th[up]) / (q_sea[up + 1] - q_sea[up])
    out = {km: np.diff(np.interp(tc, th, cum[km])) / (morfac * cdryb) for km in kms}
    out["morph_yr"] = 0.5 * (tc[1:] + tc[:-1]) / 24 * morfac / 365.25
    out["period_h"] = np.diff(tc)
    return out


def running_mean(a, n):
    """Centred running mean over n samples (NaN where the window is incomplete)."""
    out = np.full(len(a), np.nan)
    out[n // 2: n // 2 + len(a) - n + 1] = np.convolve(a, np.ones(n) / n, mode="valid")
    return out


def equilibrium_time(morph_yr, ratio, tol):
    """
    First time after which |ratio - 1| < tol holds until the end of the record
    (ratio = net export / river supply); None if the last valid value is outside.
    """
    valid = np.where(np.isfinite(ratio))[0]
    outside = valid[np.abs(ratio[valid] - 1) >= tol]
    if outside.size == 0:
        return morph_yr[valid[0]]
    if outside[-1] < valid[-1]:
        return morph_yr[outside[-1] + 1]
    return None
