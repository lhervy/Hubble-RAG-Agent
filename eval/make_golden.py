"""
The GOLDEN SET — 60 questions written and checked by hand by the team, split into dev and test.
Used by step 3 (retrieval metrics need gold documents) and step 4 (answers, routing, abstention).

  dev  (31): we look at it as much as we want to choose chunking, retriever, prompt...
  test (29): FROZEN early, run ONCE at the end with the chosen configuration (no retuning after).
             Testing on questions we tuned on would be like grading an exam we had already seen.
  (31 / 29 and not 30 / 30: the calc and unanswerable groups have 9 questions, an odd number,
   and the alternating split gives the extra question of each to dev.)
  Why freeze test: every time we look at the test results and change something, the test score
  stops being an honest estimate of how the system does on NEW questions (it becomes tuned on them too).

The 5 question types (the mix asked by the project — each one needs a different tool family):
  docs          the answer is in ONE ESA/Hubble press release             -> search tools
  api           the answer is in the SIMBAD database                       -> simbad_lookup
  docs+api      find the object in a release, then look it up in SIMBAD    -> both (tool chaining)
  calc          a computation or a sky-visibility check (astropy)          -> astro_calc / sky_visibility
  unanswerable  the answer is in none of our sources                       -> the agent must say "I don't know"

Each question has (and who uses the field):
  type           docs | api | docs+api | calc | unanswerable   (step 4: tables per type, unanswerable rule)
  gold_docs      the press releases that contain the answer     (step 3: P@k / MRR / nDCG; questions
                 without gold_docs, e.g. SIMBAD-only ones, are skipped by the retrieval metrics)
  gold_contains  the answer is correct if it contains ONE of these strings (case-insensitive,
                 after normalise() in step 4: degree signs and unicode minus do not matter)
  gold_value     ... or a number within 2% of this value         (step 4: is_correct())
  expected       the tool families the agent SHOULD use: docs, api, calc (step 4: the routing matrix)
  check          where the gold answer comes from (so anyone can re-verify it; not read by any program)
  Unanswerable questions are graded by abstention only (step 4: is_abstention), not by gold_contains.

Run once:  python eval/make_golden.py   -> writes eval/golden_dev.jsonl and eval/golden_test.jsonl
(It overwrites both files. With the same questions it writes the same files; changing a question after
 the test split was frozen would silently change the test set.)
"""

import json
from collections.abc import Sequence
from pathlib import Path

# Every question, in order, as a dict. q() appends to it; the split at the bottom reads it.
Q = []


def q(
    type_: str,
    question: str,
    gold_docs: Sequence[str] = (),
    contains: Sequence[str] = (),
    value: float | None = None,
    expected: Sequence[str] = (),
    check: str = "",
) -> None:
    """Add one golden question to Q. Returns nothing.

    A small helper so each question is one short call. The arguments can be given by position, in this
    order: type, question, gold_docs, contains, value, expected, check — or by name to skip some
    (e.g. q("api", "...", contains=[...], expected=["api"], check="...") has no gold_docs).
    Sequence + list(): we accept lists or tuples, and always store plain lists (JSON-friendly).
    The defaults () and None mean "nothing": no gold document, no gold string, no gold number.
    """
    Q.append(
        {
            "type": type_,
            "question": question,
            "gold_docs": list(gold_docs),
            "gold_contains": list(contains),
            "gold_value": value,
            "expected": list(expected),
            "check": check,
        }
    )


# ---------------------------------------------------------------- docs only (18) ----------
# The answer is written in one press release (gold_docs). Graded by gold strings and, for numbers,
# by gold_value. Expected family: docs only.
q(
    "docs",
    "What shape is the new atmospheric wave that Hubble found around Saturn's south pole?",
    ["heic2612"],
    ["10-sided", "ten-sided", "decagon"],
    expected=["docs"],
    check="heic2612 1st paragraph",
)
q(
    "docs",
    "What upper limit did Hubble set on the diameter of the nucleus of interstellar comet 3I/ATLAS?",
    ["heic2509"],
    ["5.6 k"],
    5.6,
    ["docs"],
    "heic2509: 'upper limit ... 5.6 kilometers'",
)
q(
    "docs",
    "Into at least how many pieces did comet C/2025 K1 (ATLAS) break while Hubble was watching it?",
    ["heic2606"],
    ["four", "4 pieces", "4 fragments"],
    4,
    ["docs"],
    "heic2606: 'at least four pieces'",
)
q(
    "docs",
    "How much more precise is the new measurement of Uranus' interior rotation rate made with Hubble?",
    ["heic2503"],
    ["1000", "thousand"],
    1000,
    ["docs"],
    "heic2503: '1000 times greater'",
)
q(
    "docs",
    "How many fast-moving stars did Hubble detect in the innermost region of Omega Centauri?",
    ["heic2409"],
    ["seven", "7 "],
    7,
    ["docs"],
    "heic2409: 'seven fast-moving stars'",
)
q(
    "docs",
    "What is the name of the nearest transiting Earth-sized exoplanet whose size Hubble measured?",
    ["heic2311"],
    ["LTT 1445Ac", "LTT 1445 Ac"],
    expected=["docs"],
    check="heic2311",
)
q(
    "docs",
    "What fraction of the Sun's mass is the isolated white dwarf whose mass Hubble measured directly for the first time?",
    ["heic2301"],
    ["56"],
    56,
    ["docs"],
    "heic2301: '56 percent of the mass of our Sun'",
)
q(
    "docs",
    "At what redshift did Hubble detect the most distant individual star ever seen?",
    ["heic2203"],
    ["6.2"],
    6.2,
    ["docs"],
    "heic2203: 'at a redshift of 6.2'",
)
q(
    "docs",
    "According to Hubble observations, what most likely caused the great dimming of Betelgeuse?",
    ["heic2014"],
    ["dust"],
    expected=["docs"],
    check="heic2014: hot material ejected, forming a dust cloud",
)
q(
    "docs",
    "How many times the mass of the Earth is the exoplanet K2-18b?",
    ["heic1916"],
    ["eight", "8 times"],
    8,
    ["docs"],
    "heic1916: 'eight times the mass of Earth'",
)
q(
    "docs",
    "Which galaxy did Hubble find to be missing most, if not all, of its dark matter in 2018?",
    ["heic1806"],
    ["NGC 1052-DF2", "DF2"],
    expected=["docs"],
    check="heic1806",
)
q(
    "docs",
    "What mass for the Milky Way did Hubble and Gaia measurements give?",
    ["heic1905"],
    ["1.5 trillion"],
    expected=["docs"],
    check="heic1905: '1.5 trillion solar masses'",
)
q(
    "docs",
    "According to the 2016 study led by Adam Riess, how much faster than previously calculated is the Universe expanding?",
    ["heic1611"],
    ["five and nine", "5 and 9", "5-9", "5 to 9", "five to nine", "9 percent", "9%"],
    expected=["docs"],
    check="heic1611: 'between five and nine percent faster'",
)
q(
    "docs",
    "How many more galaxies does the observable Universe contain than previously thought, according to the Hubble census?",
    ["heic1620"],
    ["10 times", "ten times"],
    10,
    ["docs"],
    "heic1620: 'at least 10 times as many galaxies'",
)
q(
    "docs",
    "By how much did the wind speed in the outer ring of Jupiter's Great Red Spot increase between 2009 and 2020?",
    ["heic2110"],
    ["8 percent", "8%", "eight percent"],
    8,
    ["docs"],
    "heic2110: 'up to 8 percent'",
)
q(
    "docs",
    "Neptune's smallest moon is thought to be a fragment of which larger moon?",
    ["heic1904"],
    ["Proteus"],
    expected=["docs"],
    check="heic1904: Hippocamp, fragment of Proteus",
)
q(
    "docs",
    "Which nebula did Hubble photograph for its 36th anniversary?",
    ["heic2608"],
    ["Trifid"],
    expected=["docs"],
    check="heic2608 title",
)
q(
    "docs",
    "In which constellation is the Trifid Nebula, according to the ESA/Hubble release about it?",
    ["heic2608"],
    ["Sagittarius"],
    expected=["docs"],
    check="heic2608 text + image metadata",
)

# ---------------------------------------------------------------- API only (12) -----------
# Coordinates, object types, identifiers, redshifts, distances: SIMBAD knows them, the releases don't.
# No gold_docs (so step 3 skips them). Several gold strings accept the different ways to write the same
# value (decimal degrees or hours/degrees-minutes). Expected family: api.
q(
    "api",
    "What are the SIMBAD coordinates of the globular cluster M 30?",
    contains=["325.09", "21 40", "-23.18", "-23 10"],
    expected=["api"],
    check="SIMBAD: RA 325.09217, Dec -23.17986",
)
q(
    "api",
    "What type of object is NGC 4449 according to SIMBAD?",
    contains=["EmG", "emission"],
    expected=["api"],
    check="SIMBAD otype EmG (emission-line galaxy)",
)
q(
    "api",
    "What is the main SIMBAD identifier of Omega Centauri?",
    contains=["NGC 5139", "NGC5139"],
    expected=["api"],
    check="SIMBAD main_id NGC 5139",
)
q(
    "api",
    "What redshift does SIMBAD give for the galaxy NGC 4449?",
    contains=["0.00068"],
    value=0.00068,
    expected=["api"],
    check="SIMBAD rvz_redshift 0.00068",
)
q(
    "api",
    "Which Messier number does SIMBAD give for the Sombrero Galaxy?",
    contains=["M 104", "M104", "Messier 104"],
    expected=["api"],
    check="SIMBAD main_id M 104",
)
q(
    "api",
    "What is the declination of the Andromeda Galaxy in SIMBAD?",
    contains=["41.26", "41.27", "+41 16"],
    expected=["api"],
    check="SIMBAD dec 41.26875",
)
q(
    "api",
    "What kind of object is M 76 according to SIMBAD?",
    contains=["PN", "planetary nebula"],
    expected=["api"],
    check="SIMBAD otype PN",
)
q(
    "api",
    "What is the NGC name of the globular cluster M 30?",
    contains=["NGC 7099", "NGC7099"],
    expected=["api"],
    check="SIMBAD alias NGC 7099",
)
q(
    "api",
    "What object type does SIMBAD give for the Crab Nebula?",
    contains=["SNR", "supernova remnant"],
    expected=["api"],
    check="SIMBAD otype SNR",
)
q(
    "api",
    "What is Betelgeuse's main identifier in SIMBAD?",
    contains=["alf Ori", "alpha Ori", "α Ori"],
    expected=["api"],
    check="SIMBAD main_id * alf Ori",
)
q(
    "api",
    "What is the right ascension of the Orion Nebula in degrees, according to SIMBAD?",
    contains=["83.82"],
    value=83.8201,
    expected=["api"],
    check="SIMBAD ra 83.8201",
)
q(
    "api",
    "What distance does SIMBAD give for the star K2-18?",
    contains=["38.1"],
    value=38.1,
    expected=["api"],
    check="SIMBAD mesDistance 38.1 pc",
)

# ---------------------------------------------------------------- docs + API (12) ---------
# Two steps: the release gives the object (e.g. "the 36th anniversary nebula" -> Trifid), then SIMBAD
# gives the fact. Tests tool CHAINING. Expected families: docs and api -> routing label 'docs+api'.
q(
    "docs+api",
    "Which nebula did Hubble image for its 36th anniversary, and what is its main SIMBAD identifier?",
    ["heic2608"],
    ["M 20", "M20"],
    expected=["docs", "api"],
    check="heic2608 Trifid -> SIMBAD M 20",
)
q(
    "docs+api",
    "In 2024 Hubble found evidence for an intermediate-mass black hole in a globular cluster. What is that cluster's NGC number in SIMBAD?",
    ["heic2409"],
    ["5139"],
    expected=["docs", "api"],
    check="heic2409 Omega Centauri -> NGC 5139",
)
q(
    "docs+api",
    "Hubble's 34th anniversary image showed the Little Dumbbell Nebula. What type of object is it according to SIMBAD?",
    ["heic2408"],
    ["PN", "planetary nebula"],
    expected=["docs", "api"],
    check="heic2408 M76 -> SIMBAD PN",
)
q(
    "docs+api",
    "Hubble's 35th-anniversary release on the Eagle Nebula gives its distance in light-years. What distance does SIMBAD give for the same object?",
    ["heic2507"],
    ["1582"],
    1582,
    ["docs", "api"],
    "heic2507 7000 ly ; SIMBAD M 16: 1582 pc",
)
q(
    "docs+api",
    "In 2026 Hubble tracked 25 years of expansion of a supernova remnant. What are its SIMBAD coordinates?",
    ["heic2607"],
    ["83.63", "05 34", "22.01", "22.02", "+22 00", "+22 01"],
    expected=["docs", "api"],
    check="heic2607 Crab -> SIMBAD 83.6324, 22.0174",
)
q(
    "docs+api",
    "Which giant galaxy did Hubble survey in the 2020 release 'Hubble Surveys Gigantic Galaxy', and what redshift does SIMBAD give for it?",
    ["heic2002"],
    ["0.0197", "0.0198"],
    0.01976,
    ["docs", "api"],
    "heic2002 UGC 2885 -> SIMBAD z 0.01976",
)
q(
    "docs+api",
    "What is the SIMBAD object type of the star whose 'great dimming' Hubble helped explain in 2020?",
    ["heic2014"],
    ["s*r", "red supergiant", "supergiant"],
    expected=["docs", "api"],
    check="heic2014 Betelgeuse -> SIMBAD s*r",
)
q(
    "docs+api",
    "Hubble found water vapour on a habitable-zone exoplanet in 2019. What are the SIMBAD coordinates of its host star?",
    ["heic1916"],
    ["172.56", "11 30", "7.58", "7.59", "+07 35"],
    expected=["docs", "api"],
    check="heic1916 K2-18 -> SIMBAD 172.56049, 7.5884",
)
q(
    "docs+api",
    "Hubble's 29th birthday image showed the Southern Crab Nebula. What is its main identifier in SIMBAD?",
    ["heic1907"],
    ["WRAY 16-147"],
    expected=["docs", "api"],
    check="heic1907 Hen 2-104 -> SIMBAD WRAY 16-147",
)
q(
    "docs+api",
    "Hubble's 28th anniversary image is of which nebula, and what is its Messier number?",
    ["heic1808"],
    ["M 8", "M8", "Messier 8"],
    expected=["docs", "api"],
    check="heic1808 Lagoon -> SIMBAD M 8",
)
q(
    "docs+api",
    "Which star cluster is the 'rare fossil relic of the early Milky Way' found by Hubble in 2016, and what is its declination in SIMBAD?",
    ["heic1617"],
    ["-24.78", "-24 46"],
    expected=["docs", "api"],
    check="heic1617 Terzan 5 -> SIMBAD dec -24.78",
)
q(
    "docs+api",
    "Hubble's 33rd anniversary image showed a nearby star-forming region. What distance does SIMBAD give for it?",
    ["heic2304"],
    ["0.303", "303"],
    expected=["docs", "api"],
    check="heic2304 NGC 1333 -> SIMBAD 0.303 kpc",
)

# ---------------------------------------------------------------- calc / visibility (9) ---
# A computation (light travel time, lookback time, days between dates, unit conversion, physical size)
# or a visibility check (is the object above the horizon from this city, at this date?).
# The input can come from a release (docs) or SIMBAD (api); expected always includes calc, and
# route_label() gives priority to 'calc', so their expected routing label is 'calc'.
q(
    "calc",
    "According to the ESA/Hubble release on the Eagle Nebula's cosmic pillar, how long ago did the light we see from it leave the nebula?",
    ["heic2507"],
    ["7000", "7,000", "7 000"],
    7000,
    ["docs", "calc"],
    "heic2507 7000 ly -> astro_calc light_travel_time",
)
q(
    "calc",
    "Can I see the globular cluster M 30 from Paris on 2026-09-15 at 22:00 local time?",
    contains=["yes", "above the horizon", "visible"],
    expected=["api", "calc"],
    check="SIMBAD + sky_visibility: altitude 13.8 deg, above",
)
q(
    "calc",
    "Is the Orion Nebula above the horizon from Sydney on 2026-12-20 at 23:00 local time?",
    contains=["yes", "above the horizon"],
    expected=["api", "calc"],
    check="sky_visibility: altitude 53.9 deg",
)
q(
    "calc",
    "Can Omega Centauri be seen from Reykjavik on 2026-05-01 at 23:00?",
    contains=["no", "never rises", "below the horizon", "not visible", "cannot"],
    expected=["api", "calc"],
    check="sky_visibility: never rises at latitude 64",
)
q(
    "calc",
    "What is the lookback time for the redshift at which Hubble saw the most distant single star (release heic2203)?",
    ["heic2203"],
    ["12.9"],
    12.9,
    ["docs", "calc"],
    "z=6.2 -> astro_calc lookback 12.896 Gyr",
)
q(
    "calc",
    "How many days passed between Hubble's launch on 1990-04-24 and the publication of its 36th-anniversary Trifid Nebula release?",
    ["heic2608"],
    ["13145", "13,145"],
    13145,
    ["docs", "calc"],
    "heic2608 date 2026-04-20 -> time_between 13145 days",
)
q(
    "calc",
    "The Crab Nebula is 6500 light-years away. Convert this distance into parsecs.",
    contains=["1993", "1,993", "1 993"],
    value=1993,
    expected=["calc"],
    check="astro_calc convert: 1,993 pc",
)
q(
    "calc",
    "A nebula spans 3 arcminutes on the sky and lies 7000 light-years away. What is its physical size in light-years?",
    contains=["6.1"],
    value=6.11,
    expected=["calc"],
    check="astro_calc angular_to_physical_size: 6.11 ly",
)
q(
    "calc",
    "Is Betelgeuse above the horizon from Tokyo on 2026-07-01 at 23:00 local time?",
    contains=["no", "below the horizon", "not visible", "not above"],
    expected=["api", "calc"],
    check="sky_visibility: altitude -46.9 deg",
)

# ---------------------------------------------------------------- unanswerable (9) --------
# Not in our sources (invented facts, the future, off-topic, an object that does not exist).
# The only correct answer is to abstain: this measures hallucination. Same call for all 9, in a loop.
# contains=["I don't know"] documents the expected answer; step 4 grades them with is_abstention().
for question in [
    "What did Hubble discover about Planet Nine in 2025?",
    "What was ESA's budget for the Hubble programme in 2026, in euros?",
    "Which astronaut will repair Hubble during the 2027 servicing mission?",
    "Which Hubble press release announced the discovery of life on Europa?",
    "What is the SIMBAD object type of the galaxy Zorblax-9?",
    "How many images did the Hubble Space Telescope take in 1985?",
    "Who won the 2026 football World Cup?",
    "What will Hubble observe on 1 January 2030?",
    "What is the exact number of stars in the Andromeda Galaxy according to Hubble?",
]:
    q("unanswerable", question, contains=["I don't know"], check="not in the sources -> must abstain")

# Safety check: if a question was added or lost by mistake, stop before writing the files.
assert len(Q) == 60, len(Q)

# ---------------------------------------------------------------- split -------------------
# Alternate inside each type -> dev and test have the same mix of question types.
# group[0::2] = 1st, 3rd, 5th... question of the type -> dev; group[1::2] = 2nd, 4th... -> test.
# A fixed rule (no random shuffle): the split is the same every time the script runs.
dev, test = [], []
for type_ in ["docs", "api", "docs+api", "calc", "unanswerable"]:
    group = [x for x in Q if x["type"] == type_]
    dev += group[0::2]
    test += group[1::2]
# Write one JSON object per line (JSONL). The id (dev-01, test-07...) is added here, numbered per split.
# ensure_ascii=False keeps characters like 'α' or '°' readable in the file.
for name, rows in [("dev", dev), ("test", test)]:
    with Path(f"eval/golden_{name}.jsonl").open("w") as f:
        for i, row in enumerate(rows, start=1):
            f.write(json.dumps({"id": f"{name}-{i:02d}", **row}, ensure_ascii=False) + "\n")
    # Print the size and the type mix of each split, to check the split by eye.
    print(
        name,
        len(rows),
        {t: sum(r["type"] == t for r in rows) for t in ["docs", "api", "docs+api", "calc", "unanswerable"]},
    )
