# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Replay a STAC fixture or capture a live two-page oracle with pystac-client 0.9.1."""

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pystac_client import ItemSearch
from pystac_client.stac_api_io import StacApiIO
from requests import Request


def select_items(search_url, query, io, max_items=None):
    search = ItemSearch(url=search_url, method="GET", stac_io=io, max_items=max_items, **query)
    return [
        {
            "id": item.id,
            "collection": item.collection_id,
            "red": item.assets["red"].get_absolute_href(),
            "nir": item.assets["nir"].get_absolute_href(),
        }
        for item in search.items()
    ]


def replay_fixture(recording, search_url):
    second_url = recording["pages"][0]["links"][0]["href"]
    pages_seen = []

    class ReplayIO(StacApiIO):
        def request(self, href, method=None, headers=None, parameters=None):
            if (method or "GET") != "GET":
                raise ValueError(f"Unexpected replay method: {method}")
            if href == second_url:
                page_index = 1
            elif href == search_url:
                page_index = 0
                expected = parse_qs(urlsplit(second_url).query)
                expected.pop("next")
                normalized = {name: [str(value)] for name, value in (parameters or {}).items()}
                if normalized != expected:
                    raise ValueError(f"Unexpected replay query: {normalized}")
            else:
                raise ValueError(f"Unexpected replay URL: {href}")
            pages_seen.append(page_index)
            return json.dumps(recording["pages"][page_index])

    selected = select_items(search_url, recording["query"], ReplayIO())
    if pages_seen != [0, 1] or selected != recording["expectedSelection"]:
        raise ValueError(f"Selection did not match fixture: pages={pages_seen}, items={selected}")
    return selected


def capture_live(search_url, query):
    exchanges = []

    def get_request_url(href, method, headers, parameters):
        if (method or "GET") != "GET":
            raise ValueError(f"Unexpected search method: {method}")
        return Request("GET", href, headers=headers, params=parameters).prepare().url

    class CaptureIO(StacApiIO):
        def request(self, href, method=None, headers=None, parameters=None):
            url = get_request_url(href, method, headers, parameters)
            parsed_url = urlsplit(url)
            if parsed_url._replace(query="").geturl() != search_url:
                raise ValueError(f"Unexpected provider search URL: {url}")
            body = super().request(href, method=method, headers=headers, parameters=parameters)
            exchanges.append({"method": "GET", "url": url, "responseBody": body})
            return body

    live_selection = select_items(search_url, query, CaptureIO(timeout=10), max_items=2)
    if len(exchanges) != 2 or len(live_selection) != 2:
        raise ValueError(f"Expected two live pages and items; got {len(exchanges)}, {len(live_selection)}")

    replay_requests = iter(exchanges)

    class CaptureReplayIO(StacApiIO):
        def request(self, href, method=None, headers=None, parameters=None):
            exchange = next(replay_requests, None)
            url = get_request_url(href, method, headers, parameters)
            if not exchange or exchange["url"] != url:
                raise ValueError(f"Unexpected replay URL: {url}")
            return exchange["responseBody"]

    selected = select_items(search_url, query, CaptureReplayIO(), max_items=2)
    if next(replay_requests, None) or selected != live_selection:
        raise ValueError("Live and replayed pystac-client selections differ")
    return {"query": query, "exchanges": exchanges, "expectedSelection": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="Save the live search capture to a new file")
    arguments = parser.parse_args()
    recording = json.loads(
        Path(__file__).with_name("sentinel-stac-recording.json").read_text(encoding="utf-8")
    )
    search_url = next(link["href"] for link in recording["root"]["links"] if link["rel"] == "search")
    if arguments.capture:
        captured = capture_live(search_url, recording["query"])
        with arguments.capture.open("x", encoding="utf-8") as output:
            json.dump(captured, output, indent=2)
            output.write("\n")
    else:
        print(json.dumps(replay_fixture(recording, search_url), indent=2))


if __name__ == "__main__":
    main()
