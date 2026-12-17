# TH-105 Temperature and Humidity Tag Datasheet

## Overview

The TH-105 Temperature and Humidity Tag measures air temperature and relative humidity. It was designed for long unattended deployments where a site visit is expensive. The TH-105 was released on 2 November 2019. The lead engineer for the TH-105 is Petra Lindqvist. The TH-105 is assembled in Dunmere, and every unit is tested for a full day before it leaves the factory.

## Performance

The stated accuracy of the TH-105 is plus or minus 0.3 degrees Celsius. Accuracy figures apply across the whole operating range and include the effect of ageing between services. The TH-105 operates at temperatures from -30 to 70 degrees Celsius. Outside that range the device keeps running where it can, but the readings are flagged as unreliable and should not be used for reporting.

## Typical applications

Customers use the TH-105 in permanent networks and in short campaigns. City authorities place devices along busy roads and near schools, farmers place them across large holdings, and infrastructure operators use them where a person cannot safely go every week. In each case the aim is the same: to replace occasional manual readings with a continuous record that can be trusted. Projects that start with a small pilot usually grow within a year, and devices from the pilot can be moved into the larger network without being replaced.

## Power

The battery of the TH-105 lasts 60 months at the default reporting interval of 15 minutes. Shorter intervals reduce battery life considerably: reporting every minute uses roughly five times as much energy. The battery is a replaceable lithium pack, and the device sends a low battery warning when about 10 percent of the charge remains.

## Data and alarms

Readings appear in the platform within a minute of being received. Each reading carries a quality flag, the firmware version and the identifier of the device, so that it can be traced later. Users can define alarms on a single value, on a rate of change or on missing data. Alarms are sent by email, by text message or to another system through the programming interface. An alarm that has been acknowledged stays visible until the value returns to normal, which prevents problems from being forgotten at the end of a shift.

## Connectivity

The TH-105 communicates over Bluetooth LE. Messages are encrypted on the device and decrypted only in the cloud platform. If the network is unavailable the device stores up to 30 days of readings and sends them when the connection returns, oldest first. Configuration changes are queued in the platform and applied the next time the device connects.

## Installation

The TH-105 should be installed at any height out of direct sunlight. Use the supplied bracket and tighten the bolts by hand before using a torque wrench. Keep the device away from exhaust vents, large metal surfaces and dense foliage, because all of these disturb either the reading or the radio signal. Record the position with the mobile application, take a photograph, and wait for the green light that confirms the first successful message. A typical installation takes one person about 25 minutes.

## Planning a network

Begin with the decision that the data should support, and work backwards to the number of devices. A dense network with moderate accuracy often reveals more than a single very precise instrument. Visit every position before ordering, check the signal with the mobile application and ask the owner of the structure for permission. Plan for replacements: a reserve of one device in twenty keeps the network complete while faulty units are being repaired. Write down why each position was chosen, because the people who maintain the network later will need to know.

## Calibration

The TH-105 must be recalibrated every 36 months. Calibration can be done on site with the field kit or at a Norvane service centre. Each calibration produces a certificate that records the reference instrument, the ambient conditions and the correction that was applied. Readings taken after the due date are still stored but are marked as out of calibration.

## Troubleshooting

If no message arrives after installation, check the antenna first and then the position, since most problems are caused by one or the other. A red light that blinks twice means that the network has rejected the device, usually because it has not been registered. A red light that stays on means an internal fault, and the device should be returned. Implausible readings are often explained by dirt, by a nearby source of heat or by a bracket that has come loose. Support staff can read the internal log remotely when the owner gives permission.

## Enclosure

The enclosure of the TH-105 is rated IP54. The device weighs 85 grams without its bracket. The housing is made of recycled polycarbonate with stainless steel fittings, and the seals should be inspected whenever the housing is opened. Do not use solvents to clean the housing, as they make the material brittle over time.

## Maintenance

Inspect the device at least once a year. Remove dust, insects and plant growth with a soft brush and clean water. Check that the bracket is tight and that the cable glands are dry. Firmware updates are delivered over the air in stages, first to 1 percent of devices, then to 10 percent and finally to all of them. An update can be postponed by up to 60 days in the platform, after which it is applied automatically.

## Integration

All readings can be exported as files or retrieved through the programming interface. The interface is documented publicly and older versions remain available for two years after a new one appears. Customers who run their own analysis can receive readings as a stream. Existing dashboards from other manufacturers can be connected with a small adapter, examples of which are provided free of charge. Access is controlled with keys that can be limited to a single project and withdrawn at any time.

## Price and warranty

The list price of the TH-105 is 49 euros excluding tax. Volume discounts start at 25 units. The TH-105 carries a warranty of 2 years from the date of delivery. The warranty covers defects in materials and workmanship, and it does not cover consumable parts, incorrect installation or damage caused by opening the housing.

## Documentation and support

The full manual for the TH-105 is available in nine languages. Short videos show installation, cleaning and replacement of parts. The support team answers questions by telephone and through the portal, and it keeps a record of each case so that customers do not have to explain a problem twice. Training sessions are held online every month and can be arranged on site for larger projects. Suggestions from customers are collected and discussed when the next version is planned.

## Safety and disposal

Disconnect the device before opening it. Lithium batteries must not be crushed, heated or thrown away with household waste. Return the complete device to Norvane for recycling at the end of its life. The device contains no substances restricted under current environmental rules. Keep the packaging, since it is approved for shipping the battery.
