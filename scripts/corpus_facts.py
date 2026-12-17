"""Facts behind the evaluation corpus for Norvane Instruments, a fictional sensor maker.

A fictional company is deliberate: a model cannot answer from what it memorised in training, so
a correct answer is evidence of retrieval. Documents and ground truth are rendered from these
same tables and therefore cannot drift apart.
"""

from __future__ import annotations

from typing import NamedTuple


class Product(NamedTuple):
    code: str
    name: str
    measures: str
    battery_months: int
    accuracy: str
    ip_rating: str
    weight_g: int
    price_eur: int
    warranty_years: int
    calibration_months: int
    radio: str
    released: str
    engineer: str
    site: str
    min_temp: int
    max_temp: int
    mount_height: str


PRODUCTS = [
    Product(
        "AQ-310",
        "Air Quality Monitor",
        "fine particulate matter and ozone",
        18,
        "plus or minus 4 micrograms per cubic metre",
        "IP65",
        640,
        489,
        3,
        12,
        "LoRaWAN",
        "14 March 2022",
        "Ilse Verbruggen",
        "Tarnholm",
        -20,
        50,
        "between 2.5 and 4 metres",
    ),
    Product(
        "AQ-350",
        "Air Quality Monitor Pro",
        "fine particulate matter, ozone and nitrogen dioxide",
        14,
        "plus or minus 2 micrograms per cubic metre",
        "IP66",
        720,
        795,
        4,
        9,
        "LoRaWAN",
        "6 June 2023",
        "Ilse Verbruggen",
        "Tarnholm",
        -30,
        55,
        "between 2.5 and 4 metres",
    ),
    Product(
        "SM-120",
        "Soil Moisture Probe",
        "volumetric water content and soil temperature",
        36,
        "plus or minus 3 percent",
        "IP68",
        310,
        162,
        2,
        24,
        "NB-IoT",
        "21 September 2020",
        "Rafael Okonjo",
        "Port Ellery",
        -10,
        60,
        "below ground at 10 to 40 centimetres",
    ),
    Product(
        "SM-140",
        "Deep Soil Profiler",
        "moisture at six depths down to 120 centimetres",
        30,
        "plus or minus 1.5 percent",
        "IP68",
        1480,
        540,
        3,
        18,
        "NB-IoT",
        "3 April 2024",
        "Rafael Okonjo",
        "Port Ellery",
        -15,
        60,
        "below ground at up to 120 centimetres",
    ),
    Product(
        "WL-200",
        "Water Level Gauge",
        "river and reservoir level by radar",
        48,
        "plus or minus 2 millimetres",
        "IP67",
        1950,
        1240,
        5,
        24,
        "LTE-M",
        "17 January 2021",
        "Maren Solheim",
        "Kestrel Bay",
        -40,
        65,
        "between 1 and 15 metres above the water",
    ),
    Product(
        "WL-220",
        "Tidal Level Gauge",
        "tidal level and wave height by radar",
        40,
        "plus or minus 5 millimetres",
        "IP68",
        2300,
        1675,
        5,
        18,
        "LTE-M",
        "29 August 2023",
        "Maren Solheim",
        "Kestrel Bay",
        -25,
        60,
        "between 3 and 20 metres above the water",
    ),
    Product(
        "WQ-410",
        "Water Quality Sonde",
        "dissolved oxygen, pH and turbidity",
        9,
        "plus or minus 0.1 milligrams per litre of dissolved oxygen",
        "IP68",
        1720,
        2180,
        2,
        3,
        "LTE-M",
        "11 May 2022",
        "Tobias Achterberg",
        "Kestrel Bay",
        -2,
        45,
        "submerged at up to 30 metres",
    ),
    Product(
        "NM-510",
        "Urban Noise Meter",
        "A-weighted sound level and frequency bands",
        12,
        "plus or minus 1.1 decibels",
        "IP55",
        560,
        398,
        3,
        12,
        "LoRaWAN",
        "8 February 2021",
        "Yusra Haddad",
        "Tarnholm",
        -15,
        50,
        "at 4 metres",
    ),
    Product(
        "VB-610",
        "Vibration Logger",
        "structural vibration on three axes",
        24,
        "plus or minus 0.02 millimetres per second",
        "IP67",
        890,
        925,
        4,
        12,
        "LTE-M",
        "19 October 2022",
        "Yusra Haddad",
        "Dunmere",
        -25,
        70,
        "bolted directly to the structure",
    ),
    Product(
        "TH-105",
        "Temperature and Humidity Tag",
        "air temperature and relative humidity",
        60,
        "plus or minus 0.3 degrees Celsius",
        "IP54",
        85,
        49,
        2,
        36,
        "Bluetooth LE",
        "2 November 2019",
        "Petra Lindqvist",
        "Dunmere",
        -30,
        70,
        "at any height out of direct sunlight",
    ),
    Product(
        "TH-115",
        "Cold Chain Tag",
        "temperature in refrigerated transport",
        42,
        "plus or minus 0.2 degrees Celsius",
        "IP67",
        92,
        68,
        2,
        12,
        "Bluetooth LE",
        "25 July 2023",
        "Petra Lindqvist",
        "Dunmere",
        -80,
        60,
        "inside the cargo space",
    ),
    Product(
        "WX-700",
        "Compact Weather Station",
        "wind, rainfall, pressure, temperature and humidity",
        20,
        "plus or minus 0.3 metres per second for wind",
        "IP66",
        2650,
        1390,
        4,
        12,
        "LTE-M",
        "30 March 2023",
        "Anselm Brandt",
        "Tarnholm",
        -40,
        60,
        "at 10 metres for reference wind",
    ),
    Product(
        "GW-900",
        "Field Gateway",
        "nothing itself but relays up to 250 sensors",
        0,
        "not applicable",
        "IP66",
        3100,
        1150,
        5,
        0,
        "LoRaWAN and LTE",
        "12 December 2021",
        "Anselm Brandt",
        "Port Ellery",
        -35,
        60,
        "at 6 metres or higher",
    ),
    Product(
        "GW-950",
        "Gateway Max",
        "nothing itself but relays up to 1,000 sensors",
        0,
        "not applicable",
        "IP67",
        3900,
        1980,
        5,
        0,
        "LoRaWAN and 5G",
        "22 February 2024",
        "Anselm Brandt",
        "Port Ellery",
        -35,
        65,
        "at 6 metres or higher",
    ),
]


class Incident(NamedTuple):
    code: str
    title: str
    date: str
    product: str
    duration: str
    customers: int
    cause: str
    fix: str
    owner: str
    severity: int
    credit_eur: int
    detected_by: str


INCIDENTS = [
    Incident(
        "INC-2021-07",
        "Gateway certificate expiry",
        "9 July 2021",
        "cloud ingestion service",
        "6 hours and 20 minutes",
        212,
        "an expired intermediate TLS certificate that was missing from the renewal inventory",
        "adding every certificate to automated renewal with a 30 day alert",
        "Priya Raman",
        1,
        48000,
        "a customer support ticket",
    ),
    Incident(
        "INC-2021-11",
        "Duplicate billing events",
        "18 November 2021",
        "billing pipeline",
        "2 days",
        37,
        "a retry loop without idempotency keys",
        "requiring an idempotency key on each billing event",
        "Colm Fitzgerald",
        2,
        9400,
        "the finance reconciliation report",
    ),
    Incident(
        "INC-2022-03",
        "AQ-310 ozone drift",
        "23 March 2022",
        "AQ-310",
        "11 days",
        64,
        "a coating defect in ozone cells from supplier batch 22-B",
        "replacing 1,130 ozone cells and adding a burn-in test",
        "Ilse Verbruggen",
        2,
        71500,
        "a field calibration check",
    ),
    Incident(
        "INC-2022-08",
        "Regional message backlog",
        "4 August 2022",
        "message broker",
        "3 hours and 5 minutes",
        148,
        "a disk that filled because log retention was set to 90 days rather than 9",
        "adding disk alerts at 70 percent and correcting the retention period",
        "Priya Raman",
        2,
        12600,
        "an automated latency alert",
    ),
    Incident(
        "INC-2022-12",
        "WL-200 frost failures",
        "13 December 2022",
        "WL-200",
        "5 days",
        19,
        "condensation freezing inside the antenna housing below minus 28 degrees Celsius",
        "fitting a breathable membrane to the antenna housing",
        "Maren Solheim",
        2,
        33800,
        "a customer support ticket",
    ),
    Incident(
        "INC-2023-02",
        "Firmware 4.2 boot loop",
        "15 February 2023",
        "NM-510",
        "27 hours",
        83,
        "a watchdog timer shorter than the flash erase time",
        "withdrawing firmware 4.2 and releasing firmware 4.2.1",
        "Yusra Haddad",
        1,
        26900,
        "the staged rollout dashboard",
    ),
    Incident(
        "INC-2023-05",
        "Dashboard data exposure",
        "2 May 2023",
        "customer dashboard",
        "41 minutes",
        5,
        "a cache key that omitted the tenant identifier",
        "including the tenant identifier in every cache key",
        "Colm Fitzgerald",
        1,
        0,
        "an internal security test",
    ),
    Incident(
        "INC-2023-09",
        "WQ-410 membrane fouling",
        "20 September 2023",
        "WQ-410",
        "16 days",
        28,
        "algae growth on the oxygen membrane during unusually warm weather",
        "supplying a copper anti-fouling guard free of charge",
        "Tobias Achterberg",
        3,
        18200,
        "a field calibration check",
    ),
    Incident(
        "INC-2024-01",
        "Time zone reporting error",
        "8 January 2024",
        "reporting service",
        "4 days",
        91,
        "daylight saving offsets applied twice for southern hemisphere sites",
        "storing all timestamps in UTC and converting only on display",
        "Lena Moreau",
        3,
        0,
        "a customer support ticket",
    ),
    Incident(
        "INC-2024-04",
        "SM-140 depth mislabelling",
        "16 April 2024",
        "SM-140",
        "9 days",
        12,
        "a reversed connector that swapped the 20 and 100 centimetre sensors",
        "keying the connector so that it fits only one way",
        "Rafael Okonjo",
        2,
        15700,
        "an agronomy partner",
    ),
    Incident(
        "INC-2024-06",
        "Failed database failover",
        "27 June 2024",
        "telemetry database",
        "1 hour and 48 minutes",
        176,
        "a replica that had silently stopped replicating 13 days earlier",
        "alerting on replication lag and rehearsing failover every month",
        "Priya Raman",
        1,
        39300,
        "an automated latency alert",
    ),
    Incident(
        "INC-2024-10",
        "GW-950 overheating",
        "3 October 2024",
        "GW-950",
        "8 days",
        22,
        "a thermal pad omitted at one assembly station",
        "adding a camera inspection step and replacing 310 units",
        "Anselm Brandt",
        2,
        54600,
        "the staged rollout dashboard",
    ),
]


class Site(NamedTuple):
    name: str
    role: str
    opened: int
    staff: int
    area_m2: int
    manager: str
    capacity: str
    energy: str
    visitor_rule: str
    specialty: str


SITES = [
    Site(
        "Tarnholm",
        "headquarters and air sensor assembly",
        2009,
        412,
        18500,
        "Henrik Dalgaard",
        "9,200 units per month",
        "a rooftop solar array that supplies 34 percent of demand",
        "two working days",
        "the acoustic test chamber",
    ),
    Site(
        "Port Ellery",
        "gateway and soil probe assembly",
        2014,
        268,
        12300,
        "Chiara Montefalco",
        "14,500 units per month",
        "a wind power contract that covers 80 percent of demand",
        "one working day",
        "the soil calibration tanks",
    ),
    Site(
        "Kestrel Bay",
        "water instrument assembly and the tidal test basin",
        2016,
        151,
        9700,
        "Duncan Abernethy",
        "1,900 units per month",
        "a tidal turbine that supplies 22 percent of demand",
        "five working days",
        "the tidal test basin",
    ),
    Site(
        "Dunmere",
        "tag and vibration logger assembly",
        2018,
        197,
        8100,
        "Noor van Dijk",
        "41,000 units per month",
        "district heating and a 1.2 megawatt solar farm",
        "two working days",
        "the cold chamber",
    ),
    Site(
        "Aldwick",
        "software engineering and customer support",
        2012,
        324,
        6400,
        "Samuel Oyelaran",
        "no production",
        "a certified renewable tariff",
        "one working day",
        "the round-the-clock operations centre",
    ),
    Site(
        "Sorrento Hill",
        "research laboratory",
        2020,
        58,
        3600,
        "Beatriz Camargo",
        "prototypes only",
        "ground source heat pumps",
        "ten working days",
        "the gas reference laboratory",
    ),
]


class Study(NamedTuple):
    code: str
    title: str
    partner: str
    product: str
    period: str
    units: int
    result: str
    limitation: str
    lead: str
    location: str
    availability: str


STUDIES = [
    Study(
        "FS-01",
        "Street Level Ozone in Marrowgate",
        "Marrowgate City Council",
        "AQ-350",
        "May to October 2023",
        46,
        "a 12 percent lower ozone average on streets with mature trees",
        "two of the five districts had no reference station",
        "Beatriz Camargo",
        "Marrowgate",
        "98.1 percent",
    ),
    Study(
        "FS-02",
        "Irrigation Savings on Almond Farms",
        "the Vellano Growers Cooperative",
        "SM-140",
        "April to September 2024",
        120,
        "a 23 percent reduction in irrigation water with no measurable loss of yield",
        "only one growing season was observed",
        "Rafael Okonjo",
        "the Vellano valley",
        "96.4 percent",
    ),
    Study(
        "FS-03",
        "Early Warning on the River Ostrel",
        "the Ostrel Flood Authority",
        "WL-200",
        "November 2022 to April 2023",
        31,
        "flood warnings issued 74 minutes earlier on average than the previous system",
        "no flood above the ten year level occurred during the trial",
        "Maren Solheim",
        "the Ostrel catchment",
        "99.2 percent",
    ),
    Study(
        "FS-04",
        "Night Noise near Calder Airport",
        "the Calder Residents Forum",
        "NM-510",
        "January to June 2022",
        54,
        "night flights exceeding 65 decibels on 37 nights",
        "wind noise forced the exclusion of 11 days",
        "Yusra Haddad",
        "Calder",
        "94.7 percent",
    ),
    Study(
        "FS-05",
        "Bridge Monitoring at Hallam Crossing",
        "the Hallam Roads Agency",
        "VB-610",
        "March 2023 to February 2024",
        18,
        "a loose expansion joint located 5 weeks before the scheduled inspection",
        "the traffic counter failed in August so loads were estimated",
        "Yusra Haddad",
        "Hallam Crossing",
        "97.5 percent",
    ),
    Study(
        "FS-06",
        "Vaccine Transport in the Northern Isles",
        "the Northern Isles Health Board",
        "TH-115",
        "September to December 2023",
        640,
        "temperature excursions falling from 4.8 percent to 1.1 percent of shipments",
        "tags were not recovered from 29 shipments",
        "Petra Lindqvist",
        "the Northern Isles",
        "99.6 percent",
    ),
]


class Quarter(NamedTuple):
    code: str
    label: str
    revenue_m: str
    margin: str
    orders: str
    best_seller: str
    churn: str
    hires: int
    rnd_m: str
    risk: str


QUARTERS = [
    Quarter(
        "QBR-2023-Q3",
        "third quarter of 2023",
        "31.4",
        "41.2",
        "118,000",
        "TH-115",
        "1.9",
        23,
        "4.6",
        "a single supplier for radar modules",
    ),
    Quarter(
        "QBR-2023-Q4",
        "fourth quarter of 2023",
        "36.8",
        "42.7",
        "142,500",
        "AQ-350",
        "1.6",
        14,
        "5.1",
        "rising costs for lithium cells",
    ),
    Quarter(
        "QBR-2024-Q1",
        "first quarter of 2024",
        "29.9",
        "40.3",
        "109,200",
        "WX-700",
        "2.3",
        31,
        "5.8",
        "a delayed certification for the GW-950 in Canada",
    ),
    Quarter(
        "QBR-2024-Q2",
        "second quarter of 2024",
        "34.1",
        "43.5",
        "131,700",
        "SM-140",
        "1.4",
        19,
        "6.2",
        "customer concern about the failed database failover",
    ),
]
