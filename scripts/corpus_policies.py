"""Eight hand-written policy documents: (file stem, format, title, sections)."""

from __future__ import annotations

Section = tuple[str, str]

POLICIES: list[tuple[str, str, str, list[Section]]] = [
    (
        "policy-travel",
        "docx",
        "Travel and Expenses Policy",
        [
            (
                "Purpose",
                "This policy explains what Norvane Instruments pays for when employees travel on company business, and how to claim it. It applies to employees and to contractors whose agreement refers to it. Field engineers on rotation follow the separate rotation schedule for accommodation but use this policy for everything else.",
            ),
            (
                "Booking",
                "Trips are booked through the travel desk so that the company knows where people are in an emergency. Trips costing more than 1,500 euros need written approval from a department head before booking. Rail is the default for any journey that takes less than five hours by train. Economy class is standard for flights. Premium economy is allowed when a single flight is longer than seven hours.",
            ),
            (
                "Accommodation and meals",
                "The hotel limit is 165 euros per night including breakfast, or 210 euros per night in capital cities. The daily meal allowance is 48 euros. Meals provided by a host or included in a conference fee are deducted from the allowance at 14 euros each. Alcohol is not reimbursed except at a client dinner approved in advance.",
            ),
            (
                "Claims",
                "Expense claims must be submitted within 30 days of the end of the trip. Receipts are required for any item above 20 euros. Approved claims are paid with the next monthly payroll. Claims submitted late need an explanation and the signature of the finance controller. Mileage in a private car is paid at 0.38 euros per kilometre, up to 400 kilometres per trip.",
            ),
            (
                "Safety while travelling",
                "Employees travelling alone to a field site share their itinerary with a named colleague and check in at the end of each working day. If a check-in is missed by more than two hours, the colleague calls the operations centre in Aldwick, which follows the lone worker procedure. Travel to regions with an official warning requires approval from the safety officer.",
            ),
            (
                "Questions",
                "The travel desk answers questions about bookings. The finance team answers questions about claims. Exceptions to this policy are recorded and reviewed each January to decide whether the limits are still realistic.",
            ),
        ],
    ),
    (
        "policy-remote-work",
        "md",
        "Remote and Flexible Work Policy",
        [
            (
                "Purpose",
                "Norvane Instruments supports flexible work where the role allows it. Assembly, laboratory and test roles need to be on site for most tasks, while engineering, support and administrative roles can often be done elsewhere. This policy sets expectations so that flexibility is fair and teams still work well together.",
            ),
            (
                "Eligibility",
                "Employees may work remotely for up to three days per week once their probation of four months is complete. Managers may agree to a different pattern for a limited period, for example while someone is recovering from illness. Agreements are written down and reviewed every six months.",
            ),
            (
                "Working abroad",
                "Employees may work from another country for at most 20 working days in a calendar year. Requests are made at least 15 working days in advance because tax and social security checks take time. Working from a country outside the European Economic Area also requires approval from the information security team.",
            ),
            (
                "Equipment",
                "The company provides a laptop, a headset and a monitor. A one-time home office allowance of 350 euros covers a chair or a desk. Equipment remains company property and is returned when employment ends. Employees report damage or loss within one working day.",
            ),
            (
                "Availability",
                "Core hours are from 10:00 to 15:00 in the time zone of the home site. Outside core hours people choose their own schedule, provided that the total weekly hours are met. Nobody is expected to answer messages between 19:00 and 07:00 unless they are on the on-call rota.",
            ),
            (
                "Health and safety",
                "Employees complete a home workstation assessment every year. The assessment covers lighting, seating, screen height and electrical safety. The health and safety team offers a video consultation when the assessment shows a problem that cannot be fixed with the allowance.",
            ),
        ],
    ),
    (
        "policy-information-security",
        "pdf",
        "Information Security Policy",
        [
            (
                "Purpose",
                "This policy protects customer measurements, product designs and personal data. It applies to everyone with a Norvane account. It is owned by the information security team in Aldwick and approved by the executive committee each March.",
            ),
            (
                "Accounts and passwords",
                "Passwords must contain at least 14 characters and are checked against lists of leaked passwords. Passwords are not changed on a schedule, only after a suspected compromise. Multi-factor authentication is mandatory for every account, and hardware keys are required for administrators. Accounts are disabled on the last working day of the employee.",
            ),
            (
                "Data classification",
                "Information is classified as public, internal, confidential or restricted. Restricted data includes encryption keys, unreleased product designs and health information. Restricted data may never be stored on removable media or sent by email. Confidential data may be shared with a partner under a signed non-disclosure agreement.",
            ),
            (
                "Incident reporting",
                "Suspected security incidents must be reported to the operations centre within 60 minutes of discovery. Reporting in good faith is never punished, even when the reporter caused the incident. The security team decides whether a regulator or customer must be informed. Where personal data is involved, the data protection officer joins the response.",
            ),
            (
                "Devices and software",
                "Laptops are encrypted and lock after five minutes without activity. Critical security updates are installed within 72 hours of release, and other updates within 30 days. Software that is not in the approved catalogue needs a review that usually takes one week. Personal devices may be used for email only after enrolment in device management.",
            ),
            (
                "Training and audit",
                "New employees complete security training within their first ten working days, and everyone repeats it annually. Simulated phishing messages are sent every quarter. An external firm performs a penetration test twice a year. Findings rated critical are fixed within 14 days.",
            ),
        ],
    ),
    (
        "policy-leave",
        "docx",
        "Leave and Absence Policy",
        [
            (
                "Purpose",
                "Time away from work is necessary for health, family and rest. This policy describes the types of leave available at Norvane Instruments and how to request them. Where national law gives a more generous entitlement, the law applies.",
            ),
            (
                "Annual leave",
                "Full-time employees receive 27 days of annual leave per year in addition to public holidays. An extra day is added after every five years of service, up to a maximum of four extra days. Up to five unused days can be carried into the next year and must be taken by the end of March. Requests for more than ten consecutive days are made at least six weeks in advance.",
            ),
            (
                "Sick leave",
                "Employees tell their manager before the start of the working day when they are unable to work. A medical certificate is required from the fourth consecutive day of absence. Full pay continues for the first 12 weeks of illness in any 12 month period. A return to work conversation is held after any absence longer than two weeks.",
            ),
            (
                "Parental leave",
                "Every new parent receives 20 weeks of fully paid parental leave, regardless of gender and including adoption. The leave can be split into at most three blocks and must be taken within 18 months of the birth or adoption. Employees give notice ten weeks before the first block where possible.",
            ),
            (
                "Other leave",
                "Employees receive five days of paid leave after the death of a close family member, and up to three paid days per year for volunteering with a registered charity. Unpaid sabbaticals of one to six months are available after four years of service and require approval from a department head.",
            ),
            (
                "Recording absence",
                "All leave is recorded in the people system. Managers check balances each October so that nobody reaches the end of the year with a large number of unused days. Records are kept for three years and then deleted.",
            ),
        ],
    ),
    (
        "policy-returns",
        "md",
        "Customer Returns and Repairs Policy",
        [
            (
                "Purpose",
                "This policy explains how customers return products and what they can expect from Norvane Instruments. It applies to products bought directly from the company. Products bought from a distributor are returned to that distributor first, although the warranty itself is the same.",
            ),
            (
                "Returns of unused products",
                "Unused products can be returned within 45 days of delivery for a full refund. The customer pays for shipping unless the product was supplied in error. A restocking fee of 12 percent applies to orders of more than 50 units. Custom calibrated products cannot be returned unless they are faulty.",
            ),
            (
                "Warranty repairs",
                "Products that fail during the warranty period are repaired or replaced free of charge. The target turnaround for warranty repairs is 10 working days from arrival at the repair centre in Dunmere. A loan unit is offered when the repair is expected to take longer than 15 working days. Damage caused by lightning, vandalism or unauthorised opening of the housing is not covered.",
            ),
            (
                "Repairs outside warranty",
                "Repairs outside warranty start with a diagnostic fee of 60 euros, which is deducted from the repair price if the customer goes ahead. Repaired units carry a new warranty of six months on the replaced parts. Spare parts are stocked for seven years after a product is withdrawn from sale.",
            ),
            (
                "How to start a return",
                "Customers request a return number from the support portal before sending anything. Parcels without a return number are held for 20 days and then sent back at the cost of the sender. Batteries must be removed and packed separately, following the instructions on the portal, because they are classified as dangerous goods.",
            ),
            (
                "Recycling",
                "Norvane accepts its own products for recycling at the end of their life at no cost. In most cases the electronics, the metal bracket and the battery are separated and sent to certified recyclers. A certificate of recycling is available on request.",
            ),
        ],
    ),
    (
        "policy-on-call",
        "txt",
        "Support and On-Call Policy",
        [
            (
                "Purpose",
                "Customers depend on measurements at all hours. This policy defines how quickly Norvane Instruments responds to support requests and how the engineers who respond are scheduled and compensated. It covers the cloud platform and connected products.",
            ),
            (
                "Severity levels",
                "Severity 1 means that measurements are being lost or that data has been exposed. Severity 2 means that a major function is impaired for several customers. Severity 3 covers everything else that affects normal use. The operations centre sets the initial severity and may change it as more is learned.",
            ),
            (
                "Response times",
                "The response target is 15 minutes for severity 1, 2 hours for severity 2 and one working day for severity 3. Severity 1 updates are posted on the status page every 45 minutes until service is restored. A senior engineer joins every severity 1 incident that is not mitigated within one hour.",
            ),
            (
                "Rota",
                "Each on-call shift lasts seven days and starts on Tuesday at 10:00. Nobody is on call for more than one week in four. A secondary engineer is always available. Swaps are agreed between engineers and recorded in the rota at least 24 hours ahead.",
            ),
            (
                "Compensation",
                "Engineers receive 280 euros for each week on call, plus paid time for every call-out with a minimum of one hour. Anyone called out between 23:00 and 06:00 starts work later the next day so that they have 11 hours of rest. Frequent call-outs are treated as a fault in the system and not as a normal part of the job.",
            ),
            (
                "Reviews after incidents",
                "Every severity 1 and severity 2 incident has a written review within ten working days. The review looks for causes in systems and processes rather than blaming people. Actions are assigned to a named owner and tracked until they are complete.",
            ),
        ],
    ),
    (
        "policy-procurement",
        "pdf",
        "Procurement and Supplier Policy",
        [
            (
                "Purpose",
                "This policy makes purchasing fair, traceable and economical. It applies to goods and services of every kind except employment contracts. The procurement team in Tarnholm maintains the list of approved suppliers and supports other teams with negotiations.",
            ),
            (
                "Approval limits",
                "Team leads may approve purchases of up to 2,500 euros. Department heads may approve purchases of up to 40,000 euros, and anything above that requires the chief financial officer. Splitting an order to stay below a limit is a breach of this policy. A purchase order number is needed before the supplier begins work.",
            ),
            (
                "Quotations",
                "Purchases above 10,000 euros need three written quotations. When only one supplier can meet the requirement, the requester writes a justification that the procurement team keeps for six years. The lowest price does not win automatically, since quality, delivery and environmental performance are also scored.",
            ),
            (
                "Supplier standards",
                "New suppliers of components pass an audit before the first order and again every two years. Suppliers of critical parts must hold at least eight weeks of buffer stock. Each supplier signs the code of conduct, which covers labour rights, conflict minerals and environmental rules.",
            ),
            (
                "Payment",
                "The standard payment term is 30 days from receipt of a correct invoice. Small suppliers with fewer than 20 employees are paid within 14 days. Advance payments above 5,000 euros require a bank guarantee. Invoices without a purchase order number are returned to the supplier.",
            ),
            (
                "Gifts",
                "Employees may accept gifts worth up to 40 euros from a supplier. Anything above that is declined or handed to the procurement team, which donates it to charity. Invitations to events are accepted only when there is a clear business reason and the manager agrees.",
            ),
        ],
    ),
    (
        "policy-data-retention",
        "txt",
        "Data Retention Policy",
        [
            (
                "Purpose",
                "Keeping data longer than necessary costs money and increases risk. This policy states how long each type of data is kept at Norvane Instruments and how it is deleted. It is owned by the data protection officer, Lena Moreau.",
            ),
            (
                "Measurement data",
                "Raw sensor measurements are kept for 25 months and hourly averages are kept for ten years. Customers can export their measurements at any time. When a contract ends, the measurements of that customer are deleted after 90 days unless the customer asks for earlier deletion.",
            ),
            (
                "Logs and backups",
                "Application logs are kept for 9 days on the message broker and for 180 days in the central archive. Database backups are taken every six hours and kept for 35 days. A restore test is carried out each quarter to prove that the backups can actually be used.",
            ),
            (
                "Business records",
                "Invoices and contracts are kept for ten years because the law requires it. Records of job applicants are deleted six months after the position is filled. Video from site entrances is deleted after 21 days unless it is needed for an investigation.",
            ),
            (
                "Deletion",
                "Deletion is automatic wherever possible. Physical media are shredded by a certified company that provides a certificate. Requests from individuals to delete personal data are answered within 30 days. Data under a legal hold is excluded from deletion until the hold is lifted in writing.",
            ),
            (
                "Responsibilities",
                "Each system has a named owner who checks once a year that the retention settings match this policy. The data protection officer reports the results to the executive committee. Differences are corrected within 60 days.",
            ),
        ],
    ),
]
