"""
Unit tests of the two deterministic tools. They need no API key and no internet.
Run:  pytest -q
"""

import re

import pytest

from astro_tools import astro_calc, sky_visibility


def first_number(text: str) -> float:
    return float(re.search(r"-?[\d,]+\.?\d*", text.split("=", 1)[-1]).group().replace(",", ""))


# --- astro_calc -----------------------------------------------------------------------
def test_light_travel_time_in_light_years_is_the_distance():
    # Eagle Nebula, 7000 ly away -> its light left 7000 years ago
    assert "7,000 years" in astro_calc("light_travel_time", value=7000, unit="ly")


def test_light_travel_time_from_parsecs():
    # 1 pc = 3.2616 ly
    assert "3 years" in astro_calc("light_travel_time", value=1, unit="pc")


def test_lookback_time_of_redshift_1_is_about_8_gyr():
    out = astro_calc("lookback_time", value=1.0)
    assert 7.8 < first_number(out.split("lookback time")[1]) < 8.1


def test_redshift_to_distance_increases_with_z():
    near = astro_calc("redshift_to_distance", value=0.01)
    far = astro_calc("redshift_to_distance", value=0.1)

    def distance(text: str) -> float:
        return float(re.search(r"luminosity distance = ([\d.]+)", text).group(1))

    assert distance(far) > distance(near) > 0


def test_negative_or_tiny_redshift_is_refused_with_an_explanation():
    with pytest.raises(ValueError, match="too small"):
        astro_calc("redshift_to_distance", value=-0.001)
    with pytest.raises(ValueError, match="measured distance"):
        astro_calc("lookback_time", value=0.00006)  # Eagle Nebula: z comes from its own motion


def test_angular_to_physical_size_small_angle_formula():
    # 1 arcmin at 10,000 ly -> 10000 * (1/60 * pi/180) = 2.909 ly
    out = astro_calc("angular_to_physical_size", value=1, unit="arcmin", distance=10000, distance_unit="ly")
    assert abs(first_number(out.split("=")[-1]) - 2.909) < 0.01


def test_convert_parsec_to_light_years():
    assert "3.262" in astro_calc("convert", value=1, unit="pc", to_unit="ly")


def test_time_between_two_dates():
    # Hubble launch -> 35th anniversary
    assert "12784 days" in astro_calc("time_between", date1="1990-04-24", date2="2025-04-24")


def test_unknown_operation_and_invalid_unit():
    with pytest.raises(ValueError):
        astro_calc("teleport", value=1)
    with pytest.raises(KeyError):  # an unknown unit: the agent receives the error
        astro_calc("light_travel_time", value=1, unit="bananas")


# --- sky_visibility -------------------------------------------------------------------
M30 = (325.09217, -23.17986)  # globular cluster, declination -23 deg (from SIMBAD)
POLARIS = (37.95456, 89.26411)


def test_circumpolar_star_is_always_up_from_paris():
    out = sky_visibility(*POLARIS, location="Paris", date="2026-11-27", time="22:00")
    assert "ABOVE the horizon" in out


def test_far_south_object_never_rises_from_reykjavik():
    # Small Magellanic Cloud region, dec -72 deg: below the horizon all day at latitude +64 deg
    out = sky_visibility(13.2, -72.8, location="Reykjavik", date="2026-11-27")
    assert "never rises" in out


def test_m30_from_paris_in_autumn_evening():
    out = sky_visibility(*M30, location="Paris", date="2026-09-15", time="22:00")
    assert "altitude" in out


def test_unknown_location_is_explained():
    with pytest.raises(ValueError, match="Known places"):
        sky_visibility(*M30, location="Atlantis", date="2026-11-27")


def test_invalid_date_is_refused():
    with pytest.raises(ValueError):
        sky_visibility(*M30, location="Paris", date="2026-13-45")
