"""
ASTRO TOOLS — the two deterministic tools, pure functions (no LLM, no network), unit-tested in tests/.

  astro_calc(operation, ...)                      astronomy maths with astropy (Planck 2018 cosmology)
  sky_visibility(ra_deg, dec_deg, location, date) is the object above the horizon? when is it best seen?

Why tools and not the LLM? an LLM samples text, it does not compute: a model can slip
a digit in 4739 x 812. A function cannot. Every result also states the formula it used.

Where it sits: tools.py wraps these two functions as agent tools (JSON schema + validation).
The agent fills the arguments, often with values found by another tool first (chaining), e.g.
simbad_lookup("M 30") gives ra_deg/dec_deg -> sky_visibility(ra_deg, dec_deg, "paris", "2026-09-15").
Input: numbers and strings. Output: ONE sentence (a string), because the agent reads text.
On bad input the functions raise an error (ValueError, KeyError...); tools.py turns it into an error
message for the agent. Tests: `uv run pytest` (tests/, no API key needed).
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

# IERS = the service that measures the Earth's rotation, which is slightly irregular. astropy uses its tables to
# turn a clock time into the exact orientation of the Earth (needed for altitude / azimuth). By default astropy
# downloads the latest table from the internet: offline (or during an evaluation) that would hang or fail.
iers.conf.auto_download = False  # never download Earth-rotation tables at runtime (works offline)
iers.conf.auto_max_age = None  # do not complain that the table is old (default: refresh after 30 days)
# The default "error" would REFUSE dates after the end of the bundled table; "warn" computes them anyway.
iers.conf.iers_degraded_accuracy = (
    "warn"  # dates beyond the bundled table: UT1-UTC=0, arcsec-level error (fine for "can I see it")
)
warnings.filterwarnings("ignore", module="astropy")  # keep the tool output clean


# ===========================================================================
# 1. astro_calc — deterministic astronomy maths (astropy, Planck 2018 cosmology)
# ===========================================================================
# The LLM writes units in many ways ("ly", "light-years", "Mpc"...). We lower-case them and map them to
# astropy units. "mpc" -> u.Mpc (megaparsec) on purpose: for astropy, "mpc" written as is means milliparsec!
DISTANCE_UNITS = {
    "ly": u.lyr,
    "lyr": u.lyr,
    "light-year": u.lyr,
    "light-years": u.lyr,
    "light year": u.lyr,
    "light years": u.lyr,
    "pc": u.pc,  # parsec = 3.26 light-years
    "parsec": u.pc,
    "parsecs": u.pc,
    "kpc": u.kpc,  # kiloparsec = 1,000 pc
    "mpc": u.Mpc,  # megaparsec = 1,000,000 pc
    "km": u.km,
    "au": u.AU,  # astronomical unit = Earth-Sun distance, about 150 million km
}
# 1 deg = 60 arcmin = 3600 arcsec
ANGLE_UNITS = {"arcsec": u.arcsec, "arcmin": u.arcmin, "deg": u.deg, "degree": u.deg, "degrees": u.deg}


def check_redshift(z: float):
    """Below z = 0.001 the object is in or next to our Galaxy: its redshift comes from its own motion,
    not from the expansion of the Universe -> a cosmological distance would be meaningless.

    Why 0.001: z = 0.001 means a speed of about c x z = 300 km/s, the size of the normal "own motion"
    of nearby galaxies. Below that, expansion does not dominate the redshift.
    Input: the redshift z. Output: nothing if z is fine; raises ValueError otherwise (the message tells the
    agent what to do instead, so it can recover).
    """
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
    """One deterministic calculation. Returns the result AND the formula used.

    operation (which other arguments it needs):
      redshift_to_distance      value = z                         -> luminosity and comoving distance
      lookback_time             value = z                         -> how long ago the light left
      light_travel_time         value, unit (a distance)          -> years
      angular_to_physical_size  value, unit (an angle) + distance, distance_unit -> real size
      convert                   value, unit, to_unit              -> the value in the new unit
      time_between              date1, date2 (YYYY-MM-DD)         -> days and years
    Output: one sentence, e.g. "z = 1.0: lookback time = 7.936 Gyr (the light left the object that long ago)".
    Errors: unknown operation -> ValueError; unknown unit -> KeyError or ValueError (tools.py reports it).
    Units: astropy numbers carry their unit (7000 * u.lyr), and .to() converts them safely.
    """
    # Planck18 = the cosmology measured by the Planck satellite in 2018 (Hubble constant H0 = 67.66 km/s/Mpc,
    # a flat Universe with ~31% matter). To turn a redshift into a distance or a time we need such a model.
    if operation == "redshift_to_distance":  # z -> distances (Planck18 cosmology)
        z = float(value)
        check_redshift(z)
        # In an expanding Universe there is more than one "distance":
        #   comoving distance   = the distance to the object TODAY (expansion included)
        #   luminosity distance = the one that explains how faint the object looks = (1 + z) x comoving distance
        # Example: z = 1 -> luminosity 22150.2 Mlyr, comoving 11075.1 Mlyr. Mlyr = million light-years.
        return (
            f"z = {z}: luminosity distance = {Planck18.luminosity_distance(z).to(u.Mlyr):.1f}, "
            f"comoving distance = {Planck18.comoving_distance(z).to(u.Mlyr):.1f} (Planck 2018 cosmology)"
        )

    if operation == "lookback_time":  # z -> how long ago the light left
        z = float(value)
        check_redshift(z)
        # Example: z = 1 -> 7.936 Gyr (billion years): we see the object as it was 7.9 billion years ago
        return f"z = {z}: lookback time = {Planck18.lookback_time(z).to(u.Gyr):.3f} (the light left the object that long ago)"

    if operation == "light_travel_time":  # nearby objects: distance -> years
        # value x unit = an astropy quantity (e.g. 2.1 kpc), then converted to light-years
        d = (float(value) * DISTANCE_UNITS[unit.lower()]).to(u.lyr)
        # a distance of N light-years = N years of travel for light. ":,.0f" = no decimals, comma thousands
        # Example: 7000 ly -> "7,000 years". (For far galaxies use lookback_time: space expands on the way.)
        return f"light travel time = {d.value:,.0f} years (light covers 1 light-year per year)"

    if operation == "angular_to_physical_size":  # small-angle formula: size = distance * angle
        # the formula needs the angle in RADIANS (1 arcmin = 0.000291 rad); valid for small angles only
        angle = (float(value) * ANGLE_UNITS[unit.lower()]).to(u.rad).value
        d = float(distance) * DISTANCE_UNITS[distance_unit.lower()]
        # Example: 1 arcmin at 7000 ly -> 7000 x 0.000291 = 2.04 light-years
        return f"physical size = distance x angle(rad) = {(d * angle).to(u.lyr):,.2f}"

    if operation == "convert":  # e.g. 7000 ly -> pc
        # Known alias -> our astropy unit; otherwise give the ORIGINAL string to astropy (u.Unit("Gpc") works).
        # The original, not the lower-cased one: astropy unit names are case-sensitive.
        q = float(value) * u.Unit(DISTANCE_UNITS.get(unit.lower(), unit))
        # ".4g" = 4 significant digits. Example: value=7000, unit="ly", to_unit="pc" -> "7000 ly = 2,146 pc"
        return f"{value} {unit} = {q.to(u.Unit(DISTANCE_UNITS.get(to_unit.lower(), to_unit))):,.4g}"

    if operation == "time_between":  # two dates YYYY-MM-DD -> days and years
        # subtracting two datetimes gives a timedelta; .days = the whole number of days
        days = (datetime.fromisoformat(date2) - datetime.fromisoformat(date1)).days
        # 365.25 = the average year length, counting one leap year in four
        return f"{days} days = {days / 365.25:.2f} years between {date1} and {date2}"

    # not one of the operations above: an error message the agent can read and correct
    raise ValueError(f"unknown operation '{operation}'")


# ===========================================================================
# 2. sky_visibility — is the object above the horizon, from where, when?
# ===========================================================================
# Latitude (+ north / - south), longitude (+ east / - west) in degrees, and the IANA time zone name.
# The time zone handles summer time for us (Paris = UTC+1 in winter, UTC+2 in summer).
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
    """Altitude of the object at the given local time, and its best moment during that night.

    Inputs: ra_deg, dec_deg = the object's sky coordinates in degrees (right ascension, declination;
            usually from simbad_lookup); location = a city of CITIES; date = "YYYY-MM-DD";
            time = local time "HH:MM" (default 22:00).
    Output: one or two sentences: the altitude at that time (above / below the horizon), then either
            the best dark-sky moment in the next 24 h, or why there is none.
    Altitude = the angle above the horizon: 0 deg = on the horizon, 90 deg = straight overhead, < 0 = hidden.
    """
    # 1. the observer: find the city (unknown city -> a clear error listing the known ones)
    city = location.lower().strip()
    if city not in CITIES:
        raise ValueError(f"unknown location '{location}'. Known places: {', '.join(sorted(CITIES))}")
    lat, lon, tz = CITIES[city]
    place = EarthLocation(lat=lat * u.deg, lon=lon * u.deg)  # a point on Earth (sea level by default)
    # the target: fixed coordinates on the sky (default frame ICRS = the standard RA/Dec system)
    target = SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg)

    # 2. the moment: "2026-09-15" + "22:00" in the city's time zone. replace(tzinfo=...) says "this is
    #    Paris time"; astropy's Time() then knows the exact instant (it works in UTC internally).
    local = datetime.fromisoformat(f"{date}T{time}").replace(tzinfo=ZoneInfo(tz))
    t0 = Time(local)
    # AltAz = the local sky of an observer at a place and time (altitude above the horizon, azimuth = compass
    # direction). transform_to() converts the fixed RA/Dec into "where in MY sky, right now".
    alt_now = target.transform_to(AltAz(obstime=t0, location=place)).alt.deg

    # Sample the next 24 h every 10 minutes: when is the object up AND the sky dark (Sun below -18 deg)?
    # np.arange(0, 1440, 10) = 0, 10, 20 ... 1430 minutes -> 144 instants, all computed at once (numpy arrays)
    times = t0 + np.arange(0, 24 * 60, 10) * u.min
    frames = AltAz(obstime=times, location=place)  # one local-sky frame per instant
    alt = target.transform_to(frames).alt.deg  # 144 altitudes of the object
    sun_alt = get_sun(times).transform_to(frames).alt.deg  # 144 altitudes of the Sun
    # Two conditions, element by element (& = "and" on arrays):
    #   alt > 15     : high enough to see well (near the horizon: thick air, buildings, trees)
    #   sun_alt < -18: "astronomical night", the Sun is so far below the horizon that the sky is fully dark
    dark_and_up = (alt > 15) & (sun_alt < -18)

    # first sentence: the answer for the exact time asked
    lines = [
        f"At {location.title()} on {date} {time} (local time): altitude {alt_now:.1f} deg -> "
        + ("ABOVE the horizon." if alt_now > 0 else "BELOW the horizon.")
    ]
    # second sentence: the best moment of the next 24 h (one full turn of the sky)
    if alt.max() <= 0:
        # never above the horizon in 24 h: e.g. a far-south object seen from Reykjavik
        lines.append("The object never rises at this place: it is too far south/north for this latitude.")
    elif dark_and_up.any():
        # np.where puts -90 where the conditions fail, so argmax picks the HIGHEST altitude among the good instants
        best = int(np.argmax(np.where(dark_and_up, alt, -90)))
        # back from UTC to the city's local time, as a readable string
        best_local = times[best].to_datetime(timezone=ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"Best moment in the next 24 h with a dark sky: {best_local} local time, "
            f"altitude {alt[best]:.1f} deg. Observable in dark sky for about "
            # number of good instants x 10 minutes, / 60 -> hours
            f"{dark_and_up.sum() * 10 / 60:.1f} h."
        )
    else:
        # it rises, but never high while dark (e.g. it is up only in daytime, or a summer night far north
        # where the Sun never goes down to -18 deg)
        lines.append("It rises, but never at a useful height (>15 deg) while the sky is dark in the next 24 h.")
    return " ".join(lines)
