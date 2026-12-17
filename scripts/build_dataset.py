"""Build the evaluation corpus (50 documents) and the fixed question set.

Deterministic: running it twice gives the same text and questions. The build fails if any
evidence quote cannot be found in the parsed text of the document it is attributed to.

Usage: python -m scripts.build_dataset
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

from docx import Document as new_docx
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.core.config import PROJECT_ROOT
from app.core.text import normalize_for_match
from app.ingestion.parsers import parse_document
from scripts.corpus_background import (
    incident_background,
    policy_background,
    product_background,
    quarter_background,
    site_background,
    study_background,
)
from scripts.corpus_facts import INCIDENTS, PRODUCTS, QUARTERS, SITES, STUDIES
from scripts.corpus_policies import POLICIES, Section
from scripts.corpus_questions import build_questions

DOCUMENTS_DIR = PROJECT_ROOT / "datasets" / "documents"
DATASET_PATH = PROJECT_ROOT / "datasets" / "evaluation" / "qa_dataset.json"


def product_sections(p: Any) -> list[Section]:
    gateway = p.code.startswith("GW")
    power = (
        f"The {p.code} is powered over Ethernet and draws 13 watts in normal use. An internal backup cell keeps it running for 4 hours after a power cut, which is long enough to report the outage and to store incoming messages until power returns."
        if gateway
        else f"The battery of the {p.code} lasts {p.battery_months} months at the default reporting interval of 15 minutes. Shorter intervals reduce battery life considerably: reporting every minute uses roughly five times as much energy. The battery is a replaceable lithium pack, and the device sends a low battery warning when about 10 percent of the charge remains."
    )
    calibration = (
        f"The {p.code} has no measuring element and therefore needs no calibration. Its clock is synchronised from the network every hour, and the radio is tested automatically once a day."
        if gateway
        else f"The {p.code} must be recalibrated every {p.calibration_months} months. Calibration can be done on site with the field kit or at a Norvane service centre. Each calibration produces a certificate that records the reference instrument, the ambient conditions and the correction that was applied. Readings taken after the due date are still stored but are marked as out of calibration."
    )
    return [
        (
            "Overview",
            f"The {p.code} {p.name} measures {p.measures}. It was designed for long unattended deployments where a site visit is expensive. The {p.code} was released on {p.released}. The lead engineer for the {p.code} is {p.engineer}. The {p.code} is assembled in {p.site}, and every unit is tested for a full day before it leaves the factory.",
        ),
        (
            "Performance",
            f"The stated accuracy of the {p.code} is {p.accuracy}. Accuracy figures apply across the whole operating range and include the effect of ageing between services. The {p.code} operates at temperatures from {p.min_temp} to {p.max_temp} degrees Celsius. Outside that range the device keeps running where it can, but the readings are flagged as unreliable and should not be used for reporting.",
        ),
        ("Power", power),
        (
            "Connectivity",
            f"The {p.code} communicates over {p.radio}. Messages are encrypted on the device and decrypted only in the cloud platform. If the network is unavailable the device stores up to 30 days of readings and sends them when the connection returns, oldest first. Configuration changes are queued in the platform and applied the next time the device connects.",
        ),
        (
            "Installation",
            f"The {p.code} should be installed {p.mount_height}. Use the supplied bracket and tighten the bolts by hand before using a torque wrench. Keep the device away from exhaust vents, large metal surfaces and dense foliage, because all of these disturb either the reading or the radio signal. Record the position with the mobile application, take a photograph, and wait for the green light that confirms the first successful message. A typical installation takes one person about 25 minutes.",
        ),
        ("Calibration", calibration),
        (
            "Enclosure",
            f"The enclosure of the {p.code} is rated {p.ip_rating}. The device weighs {p.weight_g} grams without its bracket. The housing is made of recycled polycarbonate with stainless steel fittings, and the seals should be inspected whenever the housing is opened. Do not use solvents to clean the housing, as they make the material brittle over time.",
        ),
        (
            "Maintenance",
            "Inspect the device at least once a year. Remove dust, insects and plant growth with a soft brush and clean water. Check that the bracket is tight and that the cable glands are dry. Firmware updates are delivered over the air in stages, first to 1 percent of devices, then to 10 percent and finally to all of them. An update can be postponed by up to 60 days in the platform, after which it is applied automatically.",
        ),
        (
            "Price and warranty",
            f"The list price of the {p.code} is {p.price_eur:,} euros excluding tax. Volume discounts start at 25 units. The {p.code} carries a warranty of {p.warranty_years} years from the date of delivery. The warranty covers defects in materials and workmanship, and it does not cover consumable parts, incorrect installation or damage caused by opening the housing.",
        ),
        (
            "Safety and disposal",
            "Disconnect the device before opening it. Lithium batteries must not be crushed, heated or thrown away with household waste. Return the complete device to Norvane for recycling at the end of its life. The device contains no substances restricted under current environmental rules. Keep the packaging, since it is approved for shipping the battery.",
        ),
    ]


def incident_sections(i: Any) -> list[Section]:
    credit = (
        f"Service credits for {i.code} came to {i.credit_eur:,} euros."
        if i.credit_eur
        else f"No service credits were paid for {i.code}."
    )
    return [
        (
            "Summary",
            f"This review describes incident {i.code}, {i.title}. The incident began on {i.date} and affected the {i.product}. It was classified as severity {i.severity}. The review follows the standard format so that incidents can be compared, and it looks for weaknesses in systems and processes rather than for someone to blame.",
        ),
        (
            "Impact",
            f"{i.code} lasted {i.duration}. {i.code} affected {i.customers} customers. Customers noticed missing or misleading information and several contacted support to ask whether their own equipment was at fault. The support team prepared a standard answer within the first hours and published updates on the status page. {credit}",
        ),
        (
            "Detection",
            f"{i.code} was first detected through {i.detected_by}. The team considered whether it could have been noticed sooner. Existing monitoring looked at the overall volume of messages, which stayed within normal limits for some time and so did not raise an alarm. The question of earlier detection is addressed in the actions below.",
        ),
        (
            "Root cause",
            f"The root cause of {i.code} was {i.cause}. The weakness had existed for some time before it caused visible problems. Earlier reviews had examined neighbouring parts of the system but had not asked the specific question that would have exposed it. Nobody acted carelessly, and the same mistake could have been made by any team working with the information that was available.",
        ),
        (
            "Response",
            "The operations centre in Aldwick opened a call and assigned an incident lead. The lead kept a written timeline, which forms the basis of this review. Two possible explanations were ruled out before the real one was found. The team compared healthy and unhealthy cases side by side, formed a hypothesis and confirmed it in a test environment before changing anything in production. Customers were told when the service was stable and again when the review was finished.",
        ),
        (
            "Resolution",
            f"{i.code} was resolved by {i.fix}. The change was verified for two weeks before the incident was formally closed. A temporary workaround used during the incident was removed afterwards so that it would not become permanent.",
        ),
        (
            "What went well",
            "Communication between engineering and support was quick and factual. The decision log made it easy to hand over between shifts. Customers said that they valued direct explanations, even when the news was unwelcome. The rollback procedure was followed as documented and needed no improvisation.",
        ),
        (
            "What could be better",
            "The first update to customers took longer than the target. The runbook listed a contact who had changed roles. Some measurements needed for the analysis were available only to two people. The team agreed that knowledge held by so few people is a risk in its own right and added it to the risk register.",
        ),
        (
            "Actions",
            f"The owner of the follow-up actions for {i.code} is {i.owner}. Progress is reported at the monthly reliability meeting until every action is closed. Actions include updating the runbook, adding a targeted alert, and sharing a short summary with all engineering teams. A follow-up check after three months confirms that the changes are still in place and working.",
        ),
    ]


def site_sections(s: Any) -> list[Section]:
    return [
        (
            "Profile",
            f"The {s.name} site serves as {s.role}. The {s.name} site opened in {s.opened}. {s.name} employs {s.staff} people. The site manager of {s.name} is {s.manager}. This profile is updated every year and is intended for new employees, visitors and auditors.",
        ),
        (
            "Buildings",
            f"The {s.name} site covers {s.area_m2:,} square metres. It includes offices, meeting rooms, a canteen and secure storage. The best known facility is {s.specialty}, which other sites can reserve through the shared calendar. Reservations are confirmed within two days, and urgent customer work takes priority over internal projects.",
        ),
        (
            "Output",
            f"The capacity of {s.name} is {s.capacity}. Work is planned in weekly cycles. Each cycle begins with a short meeting in which teams review orders, staffing and material shortages. Quality checks take place at three points, and any product that fails is repaired or recycled instead of being sold at a discount.",
        ),
        (
            "Energy and environment",
            f"Energy at {s.name} comes partly from {s.energy}. Waste is separated into eleven streams. Rainwater is collected for cleaning and for the gardens. The site reports its energy and water use each quarter and takes part in the company programme to cut emissions from its own operations in half by 2030.",
        ),
        (
            "Visitors",
            f"Visitors to {s.name} must be registered at least {s.visitor_rule} in advance. Everyone receives a badge at reception and is accompanied in production and laboratory areas. Photography needs permission from the site manager. Safety shoes and glasses are available for loan, and long hair must be tied back near moving machinery.",
        ),
        (
            "Getting there",
            "The site can be reached by public transport, and a shuttle bus runs from the nearest railway station every 20 minutes at the start and end of the working day. Covered bicycle parking with charging points is located next to the main entrance. Parking for cars is limited and should be reserved by visitors who need a space close to the building.",
        ),
        (
            "Safety",
            "An evacuation drill is held twice a year. First aid rooms are found on every floor, and at least one trained first aider is present during each shift. Accidents and near misses are reported on the same day. The number of days since the last accident is displayed at the entrance, along with the name of the safety representative.",
        ),
        (
            "Community",
            "The site hosts an open day every spring and offers placements to students from local schools and colleges. Employees can use volunteering days to support nearby organisations. Neighbours receive advance notice of any work that is likely to be noisy, and a telephone number is available for questions at any time.",
        ),
    ]


def study_sections(s: Any) -> list[Section]:
    return [
        (
            "Abstract",
            f"Field study {s.code}, {s.title}, was carried out with {s.partner} in the period {s.period}. The study used {s.units} units of the {s.product}. The study lead was {s.lead}. This report describes the method, the main result and the limits of what can be concluded.",
        ),
        (
            "Background",
            f"The partner approached Norvane because existing measurements around {s.location} were sparse and were often available only weeks later. Decisions had to be made on incomplete information. The study asked whether a denser network of low cost instruments could give a more useful picture without creating more work than the partner could sustain.",
        ),
        (
            "Method",
            "Positions were chosen in two steps. First the area was divided into zones of similar character, and then positions were drawn at random inside each zone. Instruments were compared with a reference for two weeks before and after the study. Readings were sent every 15 minutes. Gaps of less than one hour were interpolated, and longer gaps were left empty and reported as missing.",
        ),
        (
            "Data quality",
            f"Data availability in {s.code} was {s.availability}. Suspicious readings were reviewed by two people who did not know which zone they came from. Fewer than one reading in two hundred was rejected. The comparison before and after the study showed no drift large enough to change any of the conclusions.",
        ),
        (
            "Result",
            f"The main result of {s.code} was {s.result}. The result was consistent across most zones, and it did not depend on any single instrument. The analysis was repeated with a different statistical method by a colleague who was not part of the project, and it led to the same conclusion.",
        ),
        (
            "Limitations",
            f"A limitation of {s.code} is that {s.limitation}. The findings should therefore not be applied to other places without checking local conditions. The study was not designed to explain why the effect occurs, only to establish whether it is present and roughly how large it is.",
        ),
        (
            "Discussion",
            "Staff at the partner organisation said that timely information changed their daily routine more than the precision of any single value. They also pointed out that alarms must be rare to be taken seriously. Thresholds were adjusted twice during the first month for that reason. Training took half a day per person and was repeated for new staff.",
        ),
        (
            "Next steps",
            "The partner plans to keep part of the network in operation. The anonymised data set is available to researchers on request. A follow-up is being considered, with more positions and a longer period, provided that funding can be found. Lessons about installation have been passed on to the product team.",
        ),
    ]


def quarter_sections(q: Any) -> list[Section]:
    return [
        (
            "Headline figures",
            f"Revenue in the {q.label} was {q.revenue_m} million euros. The gross margin in the {q.label} was {q.margin} percent. Units shipped in the {q.label} came to {q.orders}. These figures are unaudited and may change slightly in the annual accounts.",
        ),
        (
            "Products",
            f"The best selling product in the {q.label} was the {q.best_seller}. Demand came mostly from public authorities, followed by agriculture and transport. Replacement orders made up about a third of the total, which shows that customers stay with the platform once they have installed it.",
        ),
        (
            "Customers",
            f"Customer churn in the {q.label} was {q.churn} percent. The customer team spoke to every organisation that left. The usual reasons were the end of a funded project or a merger, and only a few customers moved to a competitor. Satisfaction surveys showed that response times matter more to customers than new features.",
        ),
        (
            "People",
            f"The company hired {q.hires} people in the {q.label}. Most new colleagues joined engineering and support. Internal moves filled another group of vacancies. Managers were asked to plan leave early so that deliveries would not suffer during holiday periods.",
        ),
        (
            "Research and development",
            f"Research and development spending in the {q.label} was {q.rnd_m} million euros. The largest share went to new sensing elements, and the rest went to the platform and to certification. Projects are reviewed every six weeks, and those that no longer have a clear purpose are stopped.",
        ),
        (
            "Risks",
            f"The main risk identified in the {q.label} was {q.risk}. The executive committee discussed several responses and assigned an owner. Other risks on the register were stable. Currency movements had a limited effect because most costs and revenues are in the same currency.",
        ),
        (
            "Outlook",
            "The order book is healthy, although large public tenders make the timing of revenue hard to predict. Management expects investment to continue at a similar level. No change to the product strategy is planned. The next review will look more closely at delivery times and at the balance between direct sales and distributors.",
        ),
    ]


def render(title: str, sections: list[Section], fmt: str) -> bytes:
    if fmt == "md":
        body = "\n\n".join(f"## {h}\n\n{b}" for h, b in sections)
        return f"# {title}\n\n{body}\n".encode()
    if fmt == "txt":
        body = "\n\n".join(f"{h}\n\n{b}" for h, b in sections)
        return f"{title}\n\n{body}\n".encode()
    buffer = io.BytesIO()
    if fmt == "docx":
        document = new_docx()
        document.core_properties.title = title
        document.core_properties.author = "Norvane Instruments"
        document.add_heading(title, 0)
        for heading, text in sections:
            document.add_heading(heading, 1)
            document.add_paragraph(text)
        document.save(buffer)
    elif fmt == "pdf":
        styles = getSampleStyleSheet()
        story: list[Any] = [Paragraph(title, styles["Title"])]
        for heading, text in sections:
            story += [
                Paragraph(heading, styles["Heading2"]),
                Paragraph(text, styles["BodyText"]),
                Spacer(1, 8),
            ]
        SimpleDocTemplate(
            buffer, pagesize=A4, title=title, author="Norvane Instruments", invariant=1
        ).build(story)
    else:
        raise ValueError(f"Unknown format {fmt}")
    return buffer.getvalue()


def interleave(core: list[Section], background: list[Section]) -> list[Section]:
    """Spread background among the core sections so facts appear at varying depths."""
    step = len(core) / (len(background) + 1)
    merged: list[Section] = []
    placed = 0
    for n, section in enumerate(core, start=1):
        merged.append(section)
        while placed < len(background) and n >= step * (placed + 1):
            merged.append(background[placed])
            placed += 1
    return merged + background[placed:]


def corpus() -> dict[str, tuple[str, list[Section], str]]:
    """File name -> (title, sections, format)."""
    files: dict[str, tuple[str, list[Section], str]] = {}

    def put(stem: str, title: str, sections: list[Section], fmt: str) -> None:
        files[f"{stem}.{fmt}"] = (title, sections, fmt)

    for n, p in enumerate(PRODUCTS):
        fmt = ("md", "pdf", "docx")[n % 3]
        put(
            f"product-{p.code.lower()}",
            f"{p.code} {p.name} Datasheet",
            interleave(product_sections(p), product_background(p.code)),
            fmt,
        )
    for n, i in enumerate(INCIDENTS):
        fmt = ("txt", "md", "pdf")[n % 3]
        put(
            i.code.lower(),
            f"Incident Review {i.code}: {i.title}",
            interleave(incident_sections(i), incident_background(i.code)),
            fmt,
        )
    for s in SITES:
        stem = f"site-{s.name.lower().replace(' ', '-')}"
        put(
            stem,
            f"Site Profile: {s.name}",
            interleave(site_sections(s), site_background(s.name)),
            "txt",
        )
    for st in STUDIES:
        put(
            f"study-{st.code.lower()}",
            f"Field Study {st.code}: {st.title}",
            interleave(study_sections(st), study_background(st.code)),
            "pdf",
        )
    for q in QUARTERS:
        title = f"Quarterly Business Review, {q.label.capitalize()}"
        put(
            q.code.lower(),
            title,
            interleave(quarter_sections(q), quarter_background(q.label)),
            "docx",
        )
    for stem, fmt, title, sections in POLICIES:
        put(stem, title, interleave(sections, policy_background(title)), fmt)
    return files


def main() -> int:
    files = corpus()
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    parsed: dict[str, str] = {}
    for name, (title, sections, fmt) in files.items():
        data = render(title, sections, fmt)
        (DOCUMENTS_DIR / name).write_bytes(data)
        pages = parse_document(name, data).pages
        parsed[name] = normalize_for_match(" ".join(p.text for p in pages))

    questions = build_questions({Path(name).stem: name for name in files})
    errors = [
        f"{q['id']}: evidence not in {e['document']}: {e['text']!r}"
        for q in questions
        for e in q["evidence"]
        if normalize_for_match(e["text"]) not in parsed[e["document"]]
    ]
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = {"name": "norvane-qa", "version": "1.0", "samples": questions}
    content = json.dumps(dataset, indent=2, ensure_ascii=False) + "\n"
    DATASET_PATH.write_text(content, encoding="utf-8", newline="\n")
    words = sum(len(t.split()) for t in parsed.values())
    print(
        f"{len(files)} documents ({words:,} words), {len(questions)} questions, evidence verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
