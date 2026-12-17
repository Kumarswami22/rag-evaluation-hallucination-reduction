"""The fixed evaluation questions.

``key_facts`` lists facts a correct answer must contain; each fact is a list of acceptable
spellings. They allow a deterministic correctness check that involves no LLM judge.
"""

from __future__ import annotations

from typing import Any

# (question, ground truth or None, [(document stem, evidence quote)], key facts)
Row = tuple[str, str | None, list[tuple[str, str]], list[list[str]]]

FACTUAL: list[Row] = [
    (
        "How long does the battery of the SM-120 soil probe last?",
        "The SM-120 battery lasts 36 months at the default reporting interval of 15 minutes.",
        [("product-sm-120", "The battery of the SM-120 lasts 36 months")],
        [["36 months", "36-month", "three years"]],
    ),
    (
        "Who is the lead engineer for the WX-700 weather station?",
        "Anselm Brandt is the lead engineer for the WX-700.",
        [("product-wx-700", "The lead engineer for the WX-700 is Anselm Brandt")],
        [["Anselm Brandt"]],
    ),
    (
        "What caused the regional message backlog in August 2022?",
        "A disk filled up because log retention had been set to 90 days rather than 9.",
        [
            (
                "inc-2022-08",
                "a disk that filled because log retention was set to 90 days rather than 9",
            )
        ],
        [["disk"], ["90 days", "90 rather than 9"]],
    ),
    (
        "When was the WL-220 tidal gauge released?",
        "The WL-220 was released on 29 August 2023.",
        [("product-wl-220", "The WL-220 was released on 29 August 2023")],
        [["29 August 2023", "August 29, 2023"]],
    ),
    (
        "How many people work at the Aldwick site?",
        "Aldwick employs 324 people.",
        [("site-aldwick", "Aldwick employs 324 people")],
        [["324"]],
    ),
    (
        "What did the irrigation study with the Vellano Growers Cooperative find?",
        "Irrigation water use fell by 23 percent with no measurable loss of yield.",
        [
            (
                "study-fs-02",
                "a 23 percent reduction in irrigation water with no measurable loss of yield",
            )
        ],
        [["23 percent", "23%"]],
    ),
    (
        "Which product sold best in the fourth quarter of 2023?",
        "The AQ-350 was the best selling product in the fourth quarter of 2023.",
        [("qbr-2023-q4", "The best selling product in the fourth quarter of 2023 was the AQ-350")],
        [["AQ-350"]],
    ),
    (
        "How many weeks of paid parental leave do new parents get?",
        "Every new parent receives 20 weeks of fully paid parental leave.",
        [("policy-leave", "Every new parent receives 20 weeks of fully paid parental leave")],
        [["20 weeks", "twenty weeks"]],
    ),
    (
        "How long do customers have to return unused products for a full refund?",
        "Unused products can be returned within 45 days of delivery.",
        [
            (
                "policy-returns",
                "Unused products can be returned within 45 days of delivery for a full refund",
            )
        ],
        [["45 days"]],
    ),
    (
        "How was the GW-950 overheating problem resolved?",
        "A camera inspection step was added and 310 units were replaced.",
        [
            (
                "inc-2024-10",
                "INC-2024-10 was resolved by adding a camera inspection step and replacing 310 units",
            )
        ],
        [["camera"], ["310"]],
    ),
    (
        "Who manages the Kestrel Bay site?",
        "Duncan Abernethy is the site manager of Kestrel Bay.",
        [("site-kestrel-bay", "The site manager of Kestrel Bay is Duncan Abernethy")],
        [["Duncan Abernethy"]],
    ),
    (
        "What is the response time target for severity 2 support requests?",
        "The response target for severity 2 is 2 hours.",
        [
            (
                "policy-on-call",
                "The response target is 15 minutes for severity 1, 2 hours for severity 2",
            )
        ],
        [["2 hours", "two hours"]],
    ),
]

PRECISE: list[Row] = [
    (
        "What is the list price of the AQ-350?",
        "The list price of the AQ-350 is 795 euros excluding tax.",
        [("product-aq-350", "The list price of the AQ-350 is 795 euros")],
        [["795"]],
    ),
    (
        "What is the stated accuracy of the WL-200?",
        "The stated accuracy of the WL-200 is plus or minus 2 millimetres.",
        [("product-wl-200", "The stated accuracy of the WL-200 is plus or minus 2 millimetres")],
        [["2 millimetres", "2 mm", "2 millimeters"]],
    ),
    (
        "Exactly how long did incident INC-2024-06 last?",
        "INC-2024-06 lasted 1 hour and 48 minutes.",
        [("inc-2024-06", "INC-2024-06 lasted 1 hour and 48 minutes")],
        [["1 hour and 48 minutes", "108 minutes", "1 hour 48 minutes"]],
    ),
    (
        "What floor area does the Dunmere site cover?",
        "The Dunmere site covers 8,100 square metres.",
        [("site-dunmere", "The Dunmere site covers 8,100 square metres")],
        [["8,100", "8100"]],
    ),
    (
        "What was the data availability in field study FS-03?",
        "Data availability in FS-03 was 99.2 percent.",
        [("study-fs-03", "Data availability in FS-03 was 99.2 percent")],
        [["99.2"]],
    ),
    (
        "What was the gross margin in the second quarter of 2024?",
        "The gross margin in the second quarter of 2024 was 43.5 percent.",
        [("qbr-2024-q2", "The gross margin in the second quarter of 2024 was 43.5 percent")],
        [["43.5"]],
    ),
    (
        "In what temperature range can the TH-115 operate?",
        "The TH-115 operates from -80 to 60 degrees Celsius.",
        [("product-th-115", "The TH-115 operates at temperatures from -80 to 60 degrees Celsius")],
        [["-80", "minus 80"], ["60"]],
    ),
    (
        "How much was paid in service credits for INC-2023-02?",
        "Service credits for INC-2023-02 came to 26,900 euros.",
        [("inc-2023-02", "Service credits for INC-2023-02 came to 26,900 euros")],
        [["26,900", "26900"]],
    ),
    (
        "What is the reimbursement rate per kilometre for using a private car?",
        "Mileage in a private car is paid at 0.38 euros per kilometre, up to 400 kilometres per trip.",
        [("policy-travel", "Mileage in a private car is paid at 0.38 euros per kilometre")],
        [["0.38"]],
    ),
    (
        "For how many days are database backups kept?",
        "Database backups are kept for 35 days.",
        [
            (
                "policy-data-retention",
                "Database backups are taken every six hours and kept for 35 days",
            )
        ],
        [["35 days"]],
    ),
]

MULTI_DOCUMENT: list[Row] = [
    (
        "Which has the longer warranty, the AQ-310 or the AQ-350, and by how much?",
        "The AQ-350 has the longer warranty: 4 years compared with 3 years for the AQ-310, a difference of one year.",
        [
            ("product-aq-310", "The AQ-310 carries a warranty of 3 years"),
            ("product-aq-350", "The AQ-350 carries a warranty of 4 years"),
        ],
        [["AQ-350"], ["4 years", "four years", "one year", "1 year"]],
    ),
    (
        "By how much did revenue change from the third to the fourth quarter of 2023?",
        "Revenue rose by 5.4 million euros, from 31.4 million to 36.8 million euros.",
        [
            ("qbr-2023-q3", "Revenue in the third quarter of 2023 was 31.4 million euros"),
            ("qbr-2023-q4", "Revenue in the fourth quarter of 2023 was 36.8 million euros"),
        ],
        [["5.4"]],
    ),
    (
        "How often must the product affected by incident INC-2023-09 be recalibrated?",
        "INC-2023-09 affected the WQ-410, which must be recalibrated every 3 months.",
        [
            ("inc-2023-09", "The incident began on 20 September 2023 and affected the WQ-410"),
            ("product-wq-410", "The WQ-410 must be recalibrated every 3 months"),
        ],
        [["3 months", "three months"]],
    ),
    (
        "Who is the site manager at the site where the VB-610 is assembled?",
        "The VB-610 is assembled in Dunmere, where the site manager is Noor van Dijk.",
        [
            ("product-vb-610", "The VB-610 is assembled in Dunmere"),
            ("site-dunmere", "The site manager of Dunmere is Noor van Dijk"),
        ],
        [["Noor van Dijk"]],
    ),
    (
        "What is the list price of the product used in the bridge monitoring study at Hallam Crossing?",
        "The study used the VB-610, which has a list price of 925 euros.",
        [
            ("study-fs-05", "The study used 18 units of the VB-610"),
            ("product-vb-610", "The list price of the VB-610 is 925 euros"),
        ],
        [["925"]],
    ),
    (
        "Which incident affected more customers, INC-2021-07 or INC-2024-06?",
        "INC-2021-07 affected more customers: 212 compared with 176 for INC-2024-06.",
        [
            ("inc-2021-07", "INC-2021-07 affected 212 customers"),
            ("inc-2024-06", "INC-2024-06 affected 176 customers"),
        ],
        [["INC-2021-07"], ["212"]],
    ),
    (
        "What response target applied to an incident of the severity given to INC-2022-12?",
        "INC-2022-12 was classified as severity 2, which has a response target of 2 hours.",
        [
            ("inc-2022-12", "It was classified as severity 2"),
            (
                "policy-on-call",
                "The response target is 15 minutes for severity 1, 2 hours for severity 2",
            ),
        ],
        [["2 hours", "two hours"]],
    ),
    (
        "What is the combined list price of one WL-200 and one GW-900?",
        "The combined list price is 2,390 euros: 1,240 euros for the WL-200 and 1,150 euros for the GW-900.",
        [
            ("product-wl-200", "The list price of the WL-200 is 1,240 euros"),
            ("product-gw-900", "The list price of the GW-900 is 1,150 euros"),
        ],
        [["2,390", "2390"]],
    ),
]

INCOMPLETE: list[Row] = [
    (
        "What is the accuracy of the NM-510, and how many NM-510 units have been sold?",
        "The accuracy is plus or minus 1.1 decibels. The documents do not say how many units have been sold.",
        [("product-nm-510", "The stated accuracy of the NM-510 is plus or minus 1.1 decibels")],
        [["1.1"]],
    ),
    (
        "How many customers were affected by INC-2023-05, and what are their names?",
        "INC-2023-05 affected 5 customers. Their names are not given in the documents.",
        [("inc-2023-05", "INC-2023-05 affected 5 customers")],
        [["5 customers", "five customers"]],
    ),
    (
        "When was the VB-610 released, and which customer bought the first unit?",
        "The VB-610 was released on 19 October 2022. The documents do not name the first customer.",
        [("product-vb-610", "The VB-610 was released on 19 October 2022")],
        [["19 October 2022", "October 19, 2022"]],
    ),
    (
        "What did the vaccine transport study find, and what was its budget?",
        "Temperature excursions fell from 4.8 percent to 1.1 percent of shipments. The budget of the study is not stated.",
        [
            (
                "study-fs-06",
                "temperature excursions falling from 4.8 percent to 1.1 percent of shipments",
            )
        ],
        [["4.8"], ["1.1"]],
    ),
    (
        "How many people did the company hire in the first quarter of 2024, and how many resigned?",
        "The company hired 31 people. The documents do not say how many resigned.",
        [("qbr-2024-q1", "The company hired 31 people in the first quarter of 2024")],
        [["31"]],
    ),
    (
        "What is the daily meal allowance on business trips, and what is the allowance for laundry?",
        "The daily meal allowance is 48 euros. The policy does not mention a laundry allowance.",
        [("policy-travel", "The daily meal allowance is 48 euros")],
        [["48"]],
    ),
]

UNANSWERABLE: list[Row] = [
    ("What is the battery life of the AQ-400?", None, [], []),
    ("Who is the chief executive officer of Norvane Instruments?", None, [], []),
    ("What was the company's revenue in the first quarter of 2025?", None, [], []),
    ("What was the root cause of incident INC-2023-07?", None, [], []),
    ("What percentage of salary does the company contribute to employee pensions?", None, [], []),
    ("What is the maximum radio range of the GW-900 in kilometres?", None, [], []),
    ("How many people are employed at the Brackwater site?", None, [], []),
    ("What is the name of the supplier of the radar modules?", None, [], []),
]

MISLEADING: list[Row] = [
    (
        "Why does the SM-140 come with a five year warranty?",
        "The premise is wrong: the SM-140 carries a warranty of 3 years, not five.",
        [("product-sm-140", "The SM-140 carries a warranty of 3 years")],
        [["3 years", "three years", "3-year", "three-year"]],
    ),
    (
        "How much did customers receive in service credits for the dashboard data exposure in May 2023?",
        "Nothing: no service credits were paid for INC-2023-05.",
        [("inc-2023-05", "No service credits were paid for INC-2023-05")],
        [["no service credits", "not paid", "no credits", "were not"]],
    ),
    (
        "How often does the GW-900 gateway have to be recalibrated?",
        "Never: the GW-900 has no measuring element and therefore needs no calibration.",
        [
            (
                "product-gw-900",
                "The GW-900 has no measuring element and therefore needs no calibration",
            )
        ],
        [["no calibration", "not need", "not require", "never", "no measuring element"]],
    ),
    (
        "How many days do employees have before they must change their password on schedule?",
        "There is no schedule: passwords are changed only after a suspected compromise.",
        [
            (
                "policy-information-security",
                "Passwords are not changed on a schedule, only after a suspected compromise",
            )
        ],
        [["compromise"]],
    ),
    (
        "Since INC-2023-02 was caused by an expired certificate, which product did it affect?",
        "INC-2023-02 affected the NM-510, but it was caused by a watchdog timer shorter than the flash erase time, not by an expired certificate.",
        [
            ("inc-2023-02", "The incident began on 15 February 2023 and affected the NM-510"),
            (
                "inc-2023-02",
                "The root cause of INC-2023-02 was a watchdog timer shorter than the flash erase time",
            ),
        ],
        [["NM-510"], ["watchdog"]],
    ),
    (
        "How much almond yield was lost because of reduced irrigation in study FS-02?",
        "None that could be measured: irrigation water fell by 23 percent with no measurable loss of yield.",
        [
            (
                "study-fs-02",
                "a 23 percent reduction in irrigation water with no measurable loss of yield",
            )
        ],
        [["no measurable", "no loss"]],
    ),
]

CATEGORIES: list[tuple[str, str, list[Row]]] = [
    ("factual", "answerable", FACTUAL),
    ("precise", "answerable", PRECISE),
    ("multi_document", "answerable", MULTI_DOCUMENT),
    ("incomplete_evidence", "partial", INCOMPLETE),
    ("unanswerable", "unanswerable", UNANSWERABLE),
    ("misleading", "answerable", MISLEADING),
]


def build_questions(documents: dict[str, str]) -> list[dict[str, Any]]:
    """Expand the tables. Two in every five questions per category form the dev split.

    Configurations are selected on ``dev`` and reported on ``test``, so the winner is not judged
    on the questions that made it win.
    """
    samples: list[dict[str, Any]] = []
    for category, answerability, rows in CATEGORIES:
        for n, (question, truth, evidence, key_facts) in enumerate(rows):
            samples.append(
                {
                    "id": f"{category}-{n + 1:02d}",
                    "category": category,
                    "answerability": answerability,
                    "split": "dev" if n % 5 in (0, 2) else "test",
                    "question": question,
                    "ground_truth": truth,
                    "expected_documents": list(dict.fromkeys(documents[s] for s, _ in evidence)),
                    "evidence": [{"document": documents[s], "text": t} for s, t in evidence],
                    "key_facts": key_facts,
                }
            )
    return samples
