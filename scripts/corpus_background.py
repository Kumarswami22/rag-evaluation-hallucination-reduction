"""Background sections shared by documents of one type.

Real enterprise documents share a lot of boilerplate. Including it makes documents long enough
(roughly 1,500 tokens) for every chunk size in the experiment grid to behave differently, and
gives retrieval plausible near-duplicates to reject.
"""

from __future__ import annotations

Section = tuple[str, str]


def product_background(code: str) -> list[Section]:
    return [
        (
            "Typical applications",
            f"Customers use the {code} in permanent networks and in short campaigns. City authorities place devices along busy roads and near schools, farmers place them across large holdings, and infrastructure operators use them where a person cannot safely go every week. In each case the aim is the same: to replace occasional manual readings with a continuous record that can be trusted. Projects that start with a small pilot usually grow within a year, and devices from the pilot can be moved into the larger network without being replaced.",
        ),
        (
            "Data and alarms",
            "Readings appear in the platform within a minute of being received. Each reading carries a quality flag, the firmware version and the identifier of the device, so that it can be traced later. Users can define alarms on a single value, on a rate of change or on missing data. Alarms are sent by email, by text message or to another system through the programming interface. An alarm that has been acknowledged stays visible until the value returns to normal, which prevents problems from being forgotten at the end of a shift.",
        ),
        (
            "Planning a network",
            "Begin with the decision that the data should support, and work backwards to the number of devices. A dense network with moderate accuracy often reveals more than a single very precise instrument. Visit every position before ordering, check the signal with the mobile application and ask the owner of the structure for permission. Plan for replacements: a reserve of one device in twenty keeps the network complete while faulty units are being repaired. Write down why each position was chosen, because the people who maintain the network later will need to know.",
        ),
        (
            "Troubleshooting",
            "If no message arrives after installation, check the antenna first and then the position, since most problems are caused by one or the other. A red light that blinks twice means that the network has rejected the device, usually because it has not been registered. A red light that stays on means an internal fault, and the device should be returned. Implausible readings are often explained by dirt, by a nearby source of heat or by a bracket that has come loose. Support staff can read the internal log remotely when the owner gives permission.",
        ),
        (
            "Integration",
            "All readings can be exported as files or retrieved through the programming interface. The interface is documented publicly and older versions remain available for two years after a new one appears. Customers who run their own analysis can receive readings as a stream. Existing dashboards from other manufacturers can be connected with a small adapter, examples of which are provided free of charge. Access is controlled with keys that can be limited to a single project and withdrawn at any time.",
        ),
        (
            "Documentation and support",
            f"The full manual for the {code} is available in nine languages. Short videos show installation, cleaning and replacement of parts. The support team answers questions by telephone and through the portal, and it keeps a record of each case so that customers do not have to explain a problem twice. Training sessions are held online every month and can be arranged on site for larger projects. Suggestions from customers are collected and discussed when the next version is planned.",
        ),
    ]


def incident_background(code: str) -> list[Section]:
    return [
        (
            "Scope of this review",
            f"The review of {code} covers the period from the first abnormal signal until the last corrective change was confirmed. It is based on system logs, messages exchanged during the response, and interviews with the people involved. It does not cover commercial discussions with individual customers, which are handled by account managers. Technical details that could help an attacker have been left out of this version and are kept in a restricted annex.",
        ),
        (
            "Contributing factors",
            "Several conditions made the problem more likely or made it worse. Documentation had not kept pace with changes made during the previous year. Ownership of one component was unclear after a reorganisation. Tests covered the usual cases well but not the rare combination that occurred here. None of these factors would have been enough alone, and removing any one of them might have prevented the incident or shortened it considerably.",
        ),
        (
            "Communication",
            "A single person was responsible for messages to customers throughout the response. Drafts were checked by an engineer for accuracy and by support for clarity. Customers with a dedicated contact were called directly. Internal updates were posted in one channel so that nobody had to search for the current status. Afterwards, customers were invited to comment on how they had been informed, and their remarks have been included in the list of improvements.",
        ),
        (
            "Risk of recurrence",
            "The team assessed whether the same thing could happen again or could happen elsewhere. Similar components were checked, and those that shared the weakness were corrected in the same way. The remaining risk is considered low. It is not zero, because the platform continues to change and new combinations will appear. The assessment will be repeated if a related component is replaced or if a similar signal is seen.",
        ),
        (
            "Lessons for other teams",
            "Three lessons apply beyond this case. First, a system that reports no errors is not necessarily healthy, so checks should confirm that the expected result is actually produced. Second, anything that expires, fills up or drifts needs an owner and a reminder. Third, writing down what was ruled out is as useful as writing down what was found, because it saves the next person from repeating the same work. These lessons were presented at the engineering forum and have been added to the onboarding material.",
        ),
        (
            "Classification and records",
            "This document is classified as internal. It may be shared with affected customers on request after review by the support manager. The timeline, the logs and the interview notes are stored with the incident record. Corrections to the document are made openly, with a note of what was changed and why. Anyone who believes that something important is missing should contact the operations centre in Aldwick.",
        ),
    ]


def site_background(name: str) -> list[Section]:
    return [
        (
            "History",
            f"The land on which {name} stands was used for light industry before the company arrived. The main building was renovated rather than replaced, which kept most of the original structure and reduced the use of new materials. Later extensions were planned together with the people who work there. Photographs from each stage are displayed in the corridor next to the canteen, and former employees are invited back for the anniversary every fifth year.",
        ),
        (
            "Working patterns",
            "Most teams work during the day. Where there are shifts, the plan is published four weeks in advance and swaps are arranged between colleagues. New employees spend their first week with a mentor and visit every department. Meetings are not scheduled on Friday afternoons, which people use for focused work, for training or for finishing the week early when their hours allow it.",
        ),
        (
            "Facilities",
            "The canteen serves a hot meal, soup and salads, and at least half of the menu is vegetarian. A quiet room is available for rest, prayer or nursing. Showers and lockers are provided for people who cycle or run to work. Meeting rooms are booked through the calendar and are released automatically if nobody arrives within ten minutes. Lost property is kept at reception for two months and then given to a local charity.",
        ),
        (
            "Deliveries",
            "Deliveries are accepted on weekdays at the rear entrance. Drivers report to the gate, where they receive a map and a time slot. Pallets must be labelled with the order number. Goods that need cooling are announced in advance so that space can be prepared. Empty packaging is returned with the next collection wherever possible, and suppliers are encouraged to use containers that can be reused.",
        ),
        (
            "Quality and certification",
            "The site is audited every year by an external body and several times a year by colleagues from other locations. Findings are treated as opportunities to improve and are discussed openly. Measuring equipment is labelled with the date of its next check. Procedures are short, illustrated and written by the people who use them. When a procedure turns out to be impractical it is changed, not ignored.",
        ),
        (
            "Emergency information",
            "Escape routes are marked with green signs and are kept clear at all times. The assembly point is at the far end of the car park. Fire extinguishers are placed near every exit and beside equipment that becomes hot. In an emergency, call the internal number shown on each telephone, state the place and the kind of help needed, and stay on the line. Visitors remain with their host until the responsible person has counted everyone.",
        ),
        (
            "Contact",
            f"General questions about {name} can be sent to reception, which forwards them to the right team. Journalists should contact the communications team instead. Applications for work or placements are made through the careers page and not by post. Neighbours who wish to report noise, light or traffic problems receive a reply within three working days.",
        ),
    ]


def study_background(code: str) -> list[Section]:
    return [
        (
            "Instruments and installation",
            "All instruments came from normal production and were not specially selected. They were installed by two people over a period of one to three weeks. Each position was photographed and described so that it could be found again. Brackets were chosen to suit the structure, and no permanent changes were made to buildings or to the landscape. Local residents and landowners were informed by letter before the work began and were given a telephone number for questions.",
        ),
        (
            "Statistical analysis",
            "The analysis plan was written before the data were examined. Averages were compared between zones and over time, and uncertainty was estimated by resampling whole days instead of single readings, since readings taken close together are not independent. Differences smaller than the uncertainty of the instruments are not reported as findings. The code used for the analysis is stored with the data, and it can be run again from start to finish with one command.",
        ),
        (
            "Cooperation with the partner",
            "A steering group with three people from each side met once a month. The partner chose the priorities, and Norvane was responsible for the instruments and for the data. Disagreements were recorded and resolved in the next meeting. Staff from the partner organisation took part in the installation, which gave them the confidence to handle small repairs on their own later. Both sides consider this one of the main reasons why the network stayed in good condition.",
        ),
        (
            "Ethics and privacy",
            f"Study {code} did not collect personal data. Positions on private property were used only with written consent and are not shown on public maps. The partner was free to publish the results regardless of the outcome. Norvane provided the instruments and the technical support, and it had no right to change or delay the conclusions. No member of the study team receives a bonus that depends on the result.",
        ),
        (
            "Comparison with earlier work",
            "Earlier studies by other groups used fewer positions and shorter periods. Their findings point in the same direction, but the size of the effect varies a great deal between them. Differences in method explain part of this variation, and local conditions probably explain the rest. The present study adds a longer record and an independent check of the data, which earlier work often lacked.",
        ),
        (
            "Practical recommendations",
            "Organisations planning something similar should agree on the purpose first, then reserve enough time for choosing positions, and finally train at least three people so that holidays do not interrupt the work. Reports should be short and should arrive on the same day of the week. It is better to begin with a few alarms and to add more later than to begin with many and to have them ignored. A named person should be responsible for the network after the study has finished.",
        ),
    ]


def quarter_background(label: str) -> list[Section]:
    return [
        (
            "Purpose of the review",
            f"This review summarises the {label} for managers and team leads. It explains what happened, what was expected and what will be done next. It is prepared by the finance team with contributions from every department. Detailed tables are available in the finance system, and questions can be raised at the open meeting that follows publication. The review is classified as confidential and should not be forwarded outside the company.",
        ),
        (
            "Operations",
            "Production kept pace with demand for most of the period. Lead times were stable for standard products and slightly longer for customised ones. A small number of late deliveries was caused by transport and not by manufacturing. Stock levels were adjusted after a review of slow moving parts. Teams at all production sites continued to reduce the number of manual steps, and several of the ideas came directly from people working on the assembly lines.",
        ),
        (
            "Customer support",
            "The number of support requests grew more slowly than the number of connected devices. Most questions concerned installation, followed by reports and billing. New articles in the help centre answered many of the common ones. The support team tested a shorter form for reporting faults, which customers completed more often and more accurately. Complaints were answered by a named person who stayed responsible until the matter was closed.",
        ),
        (
            "Sustainability",
            "The company continued to collect used devices and to recover materials from them. More packaging is now made from recycled fibre. Business travel was lower than planned because more meetings took place online. An external reviewer checked the method used to calculate emissions and suggested small improvements, which have been accepted. Suppliers were asked for information about their own emissions, and about two thirds of them replied.",
        ),
        (
            "Projects",
            "Work on the platform concentrated on reliability and on simpler reports. A project to replace an old billing component reached its halfway point. A new tool for planning field visits was introduced at two sites and will be extended if the results are good. One project was stopped early because the expected benefit no longer justified the effort, and the people involved moved to other work without delay.",
        ),
        (
            "Cash and investment",
            "Cash flow was in line with the plan. Customers paid slightly faster than in the same period of the previous year. Investment went mainly into test equipment and into the renewal of machines that had reached the end of their useful life. No new loans were taken out. The finance team tested several unfavourable scenarios, and in each of them the company was able to meet its obligations for at least a year without extra funding.",
        ),
        (
            "Governance",
            "The executive committee met every two weeks. Decisions and their reasons are recorded and can be read by all managers. Internal audit completed two reviews, and both led to small changes in how approvals are documented. Training on fair competition and on gifts was repeated for everyone who deals with customers or suppliers. No serious breach of company rules was reported.",
        ),
    ]


def policy_background(title: str) -> list[Section]:
    return [
        (
            "Definitions",
            f"In the {title}, the word employee means anyone with an employment contract, whether permanent or temporary. Contractor means a person who works for the company under another kind of agreement. Manager means the person who approves the time sheet of an employee. Site means any building used by the company, including rented space. Working day means Monday to Friday, apart from public holidays at the place where the person normally works.",
        ),
        (
            "Roles",
            "Managers make sure that their teams know this policy and have what they need in order to follow it. The policy owner keeps the text up to date, answers questions and reports on how well it works. The people team helps when a situation affects employment terms. Employees are expected to read the policy when they join, to ask when something is unclear and to say so when a rule does not work in practice.",
        ),
        (
            "Exceptions",
            "No policy can foresee every situation. An exception may be granted when following the rule would be unreasonable and when the purpose of the rule can be met in another way. Requests are made in writing and state the reason and the period. The policy owner decides together with the manager and keeps a record. Repeated requests for the same exception are treated as a sign that the rule itself should be changed.",
        ),
        (
            "Breaches",
            "Most mistakes are made in good faith and are resolved with a conversation. Deliberate or repeated breaches can lead to disciplinary measures, which follow the procedure agreed with employee representatives. People who report a concern honestly are protected against any disadvantage, even when the concern turns out to be mistaken. Reports can be made to a manager, to the people team or anonymously through the external reporting line.",
        ),
        (
            "Relationship to other rules",
            "This policy applies together with national law, collective agreements and the code of conduct. Where they differ, the rule that gives employees better protection takes precedence. Local instructions may add detail but may not contradict this policy. Translations are provided for convenience, and the English text is decisive if a translation is unclear.",
        ),
        (
            "Review and changes",
            "The policy is reviewed once a year and whenever the law or the organisation changes in a relevant way. Proposed changes are published for comment for two weeks. Important changes are explained in the newsletter and in team meetings. Earlier versions are archived so that it is always possible to see which rule applied at a given time. Suggestions are welcome throughout the year and can be sent to the policy owner.",
        ),
        (
            "Records",
            "Forms and decisions that belong to this policy are stored in the document system and not in personal folders or mailboxes. Access is limited to the people who need it for their work. Statistics about how the policy is used contain no names. Employees may ask at any time which records about them exist, and they may ask for mistakes to be corrected.",
        ),
    ]
