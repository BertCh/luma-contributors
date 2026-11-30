# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate independent geometric direction checks with the published PSA+ coefficients.

Blanco, Milidonis and Bonanos (2020), Updating the PSA sun position algorithm,
https://doi.org/10.1016/j.solener.2020.10.084, equations 1–14 and Table 1.
The local hour angle is local sidereal angle minus right ascension, as in
Blanco et al. (2001). Includes the PSA+ topocentric parallax correction.
"""

import json
import math
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path


def solar_vector(latitude_degrees, longitude_degrees, instant):
    latitude = math.radians(latitude_degrees)
    longitude = math.radians(longitude_degrees)
    utc = datetime.fromisoformat(instant).astimezone(timezone.utc)
    j2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    days = (utc - j2000).total_seconds() / 86400
    decimal_hour = (utc - utc.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() / 3600

    node = 2.267127827 - 0.0009300339267 * days
    mean_longitude = 4.895036035 + 0.01720279602 * days
    anomaly = 6.239468336 + 0.01720200135 * days
    ecliptic = (mean_longitude + 0.03338320972 * math.sin(anomaly)
                + 0.0003497596876 * math.sin(2 * anomaly)
                - 0.0001544353226 - 0.000008689729360 * math.sin(node))
    tilt = 0.4090904909 - 0.000000006213605399 * days + 0.00004418094944 * math.cos(node)
    right_ascension = math.atan2(math.cos(tilt) * math.sin(ecliptic), math.cos(ecliptic))
    declination = math.asin(math.sin(tilt) * math.sin(ecliptic))
    sidereal_hours = 6.697096103 + 0.06570984737 * days + decimal_hour
    hour_angle = math.radians(15 * sidereal_hours) + longitude - right_ascension

    azimuth = math.atan2(-math.sin(hour_angle),
                         math.cos(latitude) * math.tan(declination) - math.sin(latitude) * math.cos(hour_angle))
    zenith = math.acos(math.cos(latitude) * math.cos(declination) * math.cos(hour_angle)
                       + math.sin(latitude) * math.sin(declination))
    zenith += 6371.01 / 149597870.7 * math.sin(zenith)
    return [math.sin(zenith) * math.sin(azimuth),
            math.sin(zenith) * math.cos(azimuth),
            math.cos(zenith)]


def main():
    locations = [(0, 0), (47.05, 8.48), (-33.86, 151.21), (68.7, -52.9), (-88, 179.99)]
    instants = [
        '2020-01-05T03:27:15+00:00', '2021-02-14T15:04:00+00:00',
        '2022-03-28T22:52:10+00:00', '2023-07-06T04:11:00+00:00',
        '2024-03-20T12:00:00+00:00', '2025-11-02T17:34:00+00:00',
        '2026-06-21T05:19:00+00:00', '2027-09-17T01:35:43+00:00',
        '2028-02-29T19:26:00+00:00', '2029-04-02T10:41:05+00:00',
        '2031-05-15T16:32:00+00:00', '2033-07-08T00:17:20+00:00',
        '2035-09-22T22:33:05+00:00', '2037-10-26T03:23:00+00:00',
        '2039-01-15T13:20:55+00:00', '2041-03-29T06:58:00+00:00',
        '2043-08-14T02:48:00+00:00', '2045-05-01T19:01:02+00:00',
        '2047-11-09T08:46:14+00:00', '2049-12-21T15:58:12+00:00',
    ]
    rows = [
        dict(latitudeDegrees=latitude, longitudeDegrees=longitude, instant=instant,
             direction=solar_vector(latitude, longitude, instant))
        for (latitude, longitude), instant in zip(cycle(locations), instants)
    ]
    target = Path(__file__).with_name('gpu-splat-solar-exposure-sun-oracle.json')
    target.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
