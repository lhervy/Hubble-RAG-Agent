"""
Unit tests of the two deterministic tools (astro_tools.py). They need no API key and no internet.

Why unit tests here? astro_calc and sky_visibility are pure functions (same input -> same output, no LLM,
no network), so we can check them against physics we know by heart: 1 pc = 3.26 ly, Polaris never sets
from Paris, the far southern sky is invisible from Iceland... If someone breaks a formula, a test fails.
The CI (GitHub Actions) runs them on every push.

Each test is a function whose name starts with "test_": pytest finds and runs them all.
"assert X" fails the test if X is False; "pytest.raises(E)" fails the test if the error E is NOT raised.

Run:  uv run pytest -q
"""

import re

import pytest

from astro_tools import astro_calc, sky_visibility


def first_number(text: str) -> float:
    """Read the first number written after the first "=" of a tool output (or in the whole text if there is
    no "="). Example: "physical size = 2.91 lyr" -> 2.91.
    Callers often cut the text first, because the first "=" is not always the right one: in
    "z = 1.0: lookback time = 7.936 Gyr" the first "=" is followed by 1.0, the redshift, not the answer.
    Regex -?[\\d,]+\\.?\\d* = optional minus, digits/commas, optional decimals:
    "7,999.5" -> 7999.5 (the commas used as thousands separators are removed)."""
    return float(re.search(r"-?[\d,]+\.?\d*", text.split("=", 1)[-1]).group().replace(",", ""))


# --- astro_calc -----------------------------------------------------------------------
def test_light_travel_time_in_light_years_is_the_distance():
    # Eagle Nebula, 7000 ly away -> its light left 7000 years ago
    # (by definition, light travels 1 light-year in 1 year). Output is formatted with a comma: "7,000 years".
    assert "7,000 years" in astro_calc("light_travel_time", value=7000, unit="ly")


def test_light_travel_time_from_parsecs():
    # 1 pc = 3.2616 ly -> 3.26 years, rounded to a whole number of years: "3 years".
    # Checks the unit conversion pc -> ly inside the tool.
    assert "3 years" in astro_calc("light_travel_time", value=1, unit="pc")


def test_lookback_time_of_redshift_1_is_about_8_gyr():
    # With the Planck 2018 cosmology, the light of an object at redshift z = 1 left it about 7.9 billion
    # years ago (the Universe is ~13.8 Gyr old). We read the number after "lookback time".
    out = astro_calc("lookback_time", value=1.0)
    assert 7.8 < first_number(out.split("lookback time")[1]) < 8.1


def test_redshift_to_distance_increases_with_z():
    # Hubble's law: a larger redshift means a more distant object. We do not test an exact value,
    # only the physics: distance(z = 0.1) > distance(z = 0.01) > 0.
    near = astro_calc("redshift_to_distance", value=0.01)
    far = astro_calc("redshift_to_distance", value=0.1)

    def distance(text: str) -> float:
        # the number right after "luminosity distance = " (in millions of light years)
        return float(re.search(r"luminosity distance = ([\d.]+)", text).group(1))

    assert distance(far) > distance(near) > 0


def test_negative_or_tiny_redshift_is_refused_with_an_explanation():
    # Below z = 0.001 the redshift comes from the object's own motion, not from cosmic expansion:
    # a cosmological distance would be nonsense, so the tool refuses AND explains what to do instead.
    # match="..." also checks the error message (the agent reads it to correct itself).
    with pytest.raises(ValueError, match="too small"):
        astro_calc("redshift_to_distance", value=-0.001)
    with pytest.raises(ValueError, match="measured distance"):
        astro_calc("lookback_time", value=0.00006)  # Eagle Nebula: z comes from its own motion


def test_angular_to_physical_size_small_angle_formula():
    # Small-angle formula: size = distance x angle (angle in radians).
    # 1 arcmin at 10,000 ly -> 10000 * (1/60 * pi/180) = 2.909 ly
    out = astro_calc("angular_to_physical_size", value=1, unit="arcmin", distance=10000, distance_unit="ly")
    assert abs(first_number(out.split("=")[-1]) - 2.909) < 0.01  # the result is after the LAST "="


def test_convert_parsec_to_light_years():
    # 1 parsec = 3.2616 light years, shown with 4 significant digits: "3.262"
    assert "3.262" in astro_calc("convert", value=1, unit="pc", to_unit="ly")


def test_time_between_two_dates():
    # Hubble launch -> 35th anniversary
    # 35 years x 365 days + 9 leap days (Feb 29 of 1992, 1996, ..., 2024) = 12775 + 9 = 12784 days
    assert "12784 days" in astro_calc("time_between", date1="1990-04-24", date2="2025-04-24")


def test_unknown_operation_and_invalid_unit():
    # Bad inputs must raise a Python error; in the agent, dispatch() turns it into an "Error: ..." message.
    with pytest.raises(ValueError):
        astro_calc("teleport", value=1)
    with pytest.raises(KeyError):  # an unknown unit: the agent receives the error
        astro_calc("light_travel_time", value=1, unit="bananas")


# --- sky_visibility -------------------------------------------------------------------
# (RA, Dec) in degrees, as simbad_lookup returns them
M30 = (325.09217, -23.17986)  # globular cluster, declination -23 deg (from SIMBAD)
POLARIS = (37.95456, 89.26411)  # the Pole Star, less than 1 deg from the celestial north pole


def test_circumpolar_star_is_always_up_from_paris():
    # From latitude +48.9 deg, every star with Dec > 90 - 48.9 = 41.1 deg never sets ("circumpolar").
    # Polaris (Dec +89.3) stays at an altitude close to the latitude (~49 deg) all night, all year.
    out = sky_visibility(*POLARIS, location="Paris", date="2026-11-27", time="22:00")
    assert "ABOVE the horizon" in out


def test_far_south_object_never_rises_from_reykjavik():
    # Small Magellanic Cloud region, dec -72 deg: below the horizon all day at latitude +64 deg
    # Highest possible altitude = 90 - |64.1 - (-72.8)| = 90 - 136.9 = -46.9 deg < 0 -> "never rises".
    out = sky_visibility(13.2, -72.8, location="Reykjavik", date="2026-11-27")
    assert "never rises" in out


def test_m30_from_paris_in_autumn_evening():
    # A "smoke test": the full astropy computation runs on a real case (the README demo question)
    # and returns a sentence with an altitude. It does not check the value of the altitude.
    out = sky_visibility(*M30, location="Paris", date="2026-09-15", time="22:00")
    assert "altitude" in out


def test_unknown_location_is_explained():
    # The error message must list the known places, so the agent can retry with a valid one.
    with pytest.raises(ValueError, match="Known places"):
        sky_visibility(*M30, location="Atlantis", date="2026-11-27")


def test_invalid_date_is_refused():
    # Month 13, day 45: datetime.fromisoformat raises ValueError instead of computing a wrong answer.
    with pytest.raises(ValueError):
        sky_visibility(*M30, location="Paris", date="2026-13-45")
