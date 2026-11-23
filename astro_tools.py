"""
ASTRO TOOLS — the two deterministic tools, pure functions (no LLM, no network), unit-tested in tests/.

  astro_calc(operation, ...)                      astronomy maths with astropy (Planck 2018 cosmology)
  sky_visibility(ra_deg, dec_deg, location, date) is the object above the horizon? when is it best seen?

Why tools and not the LLM? "Each sample is a draw, not a computation" (session 6): a model can slip
a digit in 4739 x 812. A function cannot. Every result also states the formula it used.
"""

import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.cosmology import Planck18
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False  # never download Earth-rotation tables at runtime (works offline)
iers.conf.auto_max_age = None
iers.conf.iers_degraded_accuracy = (
    "warn"  # dates beyond the bundled table: UT1-UTC=0, arcsec-level error (fine for "can I see it")
)
warnings.filterwarnings("ignore", module="astropy")  # keep the tool output clean


# ===========================================================================
# 1. astro_calc — deterministic astronomy maths (astropy, Planck 2018 cosmology)
# ===========================================================================
DISTANCE_UNITS = {
    "ly": u.lyr,
    "lyr": u.lyr,
    "light-year": u.lyr,
    "light-years": u.lyr,
    "light year": u.lyr,
    "light years": u.lyr,
    "pc": u.pc,
    "parsec": u.pc,
    "parsecs": u.pc,
    "kpc": u.kpc,
    "mpc": u.Mpc,
    "km": u.km,
    "au": u.AU,
}
ANGLE_UNITS = {"arcsec": u.arcsec, "arcmin": u.arcmin, "deg": u.deg, "degree": u.deg, "degrees": u.deg}


def check_redshift(z: float):
    """Below z = 0.001 the object is in or next to our Galaxy: its redshift comes from its own motion,
    not from the expansion of the Universe -> a cosmological distance would be meaningless."""
    if z < 0.001:
        raise ValueError(
            f"z = {z} is too small (or negative): the object is nearby and its redshift comes "
            "from its own motion, not cosmic expansion. Use a measured distance "
            "(documents or simbad_lookup) with light_travel_time instead."
        )


def astro_calc(
    operation: str,
    value: float | None = None,
    unit: str | None = None,
    to_unit: str | None = None,
    distance: float | None = None,
    distance_unit: str | None = None,
    date1: str | None = None,
    date2: str | None = None,
) -> str:
    """One deterministic calculation. Returns the result AND the formula used."""
    if operation == "redshift_to_distance":  # z -> distances (Planck18 cosmology)
        z = float(value)
        check_redshift(z)
        return (
            f"z = {z}: luminosity distance = {Planck18.luminosity_distance(z).to(u.Mlyr):.1f}, "
            f"comoving distance = {Planck18.comoving_distance(z).to(u.Mlyr):.1f} (Planck 2018 cosmology)"
        )

    if operation == "lookback_time":  # z -> how long ago the light left
        z = float(value)
        check_redshift(z)
        return f"z = {z}: lookback time = {Planck18.lookback_time(z).to(u.Gyr):.3f} (the light left the object that long ago)"

    if operation == "light_travel_time":  # nearby objects: distance -> years
        d = (float(value) * DISTANCE_UNITS[unit.lower()]).to(u.lyr)
        return f"light travel time = {d.value:,.0f} years (light covers 1 light-year per year)"

    if operation == "angular_to_physical_size":  # small-angle formula: size = distance * angle
        angle = (float(value) * ANGLE_UNITS[unit.lower()]).to(u.rad).value
        d = float(distance) * DISTANCE_UNITS[distance_unit.lower()]
        return f"physical size = distance x angle(rad) = {(d * angle).to(u.lyr):,.2f}"

    if operation == "convert":  # e.g. 7000 ly -> pc
        q = float(value) * u.Unit(DISTANCE_UNITS.get(unit.lower(), unit))
        return f"{value} {unit} = {q.to(u.Unit(DISTANCE_UNITS.get(to_unit.lower(), to_unit))):,.4g}"

    if operation == "time_between":  # two dates YYYY-MM-DD -> days and years
        days = (datetime.fromisoformat(date2) - datetime.fromisoformat(date1)).days
        return f"{days} days = {days / 365.25:.2f} years between {date1} and {date2}"

    raise ValueError(f"unknown operation '{operation}'")


# ===========================================================================
# 2. sky_visibility — is the object above the horizon, from where, when?
# ===========================================================================
CITIES = {  # name: (latitude, longitude, timezone) — add yours
    "paris": (48.8566, 2.3522, "Europe/Paris"),
    "london": (51.5072, -0.1276, "Europe/London"),
    "new york": (40.7128, -74.0060, "America/New_York"),
    "sydney": (-33.8688, 151.2093, "Australia/Sydney"),
    "santiago": (-33.4489, -70.6693, "America/Santiago"),
    "tokyo": (35.6762, 139.6503, "Asia/Tokyo"),
    "cape town": (-33.9249, 18.4241, "Africa/Johannesburg"),
    "reykjavik": (64.1466, -21.9426, "Atlantic/Reykjavik"),
    "mauna kea": (19.8207, -155.4681, "Pacific/Honolulu"),
    "la palma": (28.7606, -17.8816, "Atlantic/Canary"),
}


def sky_visibility(ra_deg: float, dec_deg: float, location: str, date: str, time: str = "22:00") -> str:
    """Altitude of the object at the given local time, and its best moment during that night."""
    city = location.lower().strip()
    if city not in CITIES:
        raise ValueError(f"unknown location '{location}'. Known places: {', '.join(sorted(CITIES))}")
    lat, lon, tz = CITIES[city]
    place = EarthLocation(lat=lat * u.deg, lon=lon * u.deg)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg)

    local = datetime.fromisoformat(f"{date}T{time}").replace(tzinfo=ZoneInfo(tz))
    t0 = Time(local)
    alt_now = target.transform_to(AltAz(obstime=t0, location=place)).alt.deg

    # Sample the next 24 h every 10 minutes: when is the object up AND the sky dark (Sun below -18 deg)?
    times = t0 + np.arange(0, 24 * 60, 10) * u.min
    frames = AltAz(obstime=times, location=place)
    alt = target.transform_to(frames).alt.deg
    sun_alt = get_sun(times).transform_to(frames).alt.deg
    dark_and_up = (alt > 15) & (sun_alt < -18)

    lines = [
        f"At {location.title()} on {date} {time} (local time): altitude {alt_now:.1f} deg -> "
        + ("ABOVE the horizon." if alt_now > 0 else "BELOW the horizon.")
    ]
    if alt.max() <= 0:
        lines.append("The object never rises at this place: it is too far south/north for this latitude.")
    elif dark_and_up.any():
        best = int(np.argmax(np.where(dark_and_up, alt, -90)))
        best_local = times[best].to_datetime(timezone=ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"Best moment in the next 24 h with a dark sky: {best_local} local time, "
            f"altitude {alt[best]:.1f} deg. Observable in dark sky for about "
            f"{dark_and_up.sum() * 10 / 60:.1f} h."
        )
    else:
        lines.append("It rises, but never at a useful height (>15 deg) while the sky is dark in the next 24 h.")
    return " ".join(lines)
