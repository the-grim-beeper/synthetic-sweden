"""
SCB API Client - Fetches demographic data from Statistics Sweden

The SCB PxWeb API provides access to Sweden's official statistics.
Base URL: https://api.scb.se/OV0104/v1/doris/en/ssd/

Key tables for synthetic population:
- BE/BE0101/BE0101A/BefolkningNy - Population by region, marital status, age, sex
- HE/HE0110/HE0110A/ - Income statistics
- UF/UF0506/ - Educational attainment
- AM/AM0207/ - Labour market statistics (RAMS)

Rate limits: 10 requests per 10 seconds, max 100,000 values per query
"""

import requests
import time
import json
from typing import Optional, Dict, List, Any
from dataclasses import dataclass
import pandas as pd


@dataclass
class SCBTable:
    """Metadata about an SCB table"""
    path: str
    title: str
    variables: List[Dict]


class SCBClient:
    """Client for Statistics Sweden's PxWeb API"""

    BASE_URL = "https://api.scb.se/OV0104/v1/doris/en/ssd"

    def __init__(self, rate_limit_delay: float = 1.1):
        self.rate_limit_delay = rate_limit_delay
        self.last_request_time = 0
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })

    def _rate_limit(self):
        """Ensure we don't exceed rate limits"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()

    def browse(self, path: str = "") -> List[Dict]:
        self._rate_limit()
        url = f"{self.BASE_URL}/{path}" if path else self.BASE_URL
        response = self.session.get(url)
        response.raise_for_status()
        return response.json()

    def get_table_metadata(self, table_path: str) -> SCBTable:
        self._rate_limit()
        url = f"{self.BASE_URL}/{table_path}"
        response = self.session.get(url)
        response.raise_for_status()
        data = response.json()
        return SCBTable(
            path=table_path,
            title=data.get('title', ''),
            variables=data.get('variables', [])
        )

    def query_table(
        self,
        table_path: str,
        selections: Dict[str, List[str]],
        response_format: str = "json"
    ) -> pd.DataFrame:
        self._rate_limit()

        query = {
            "query": [
                {
                    "code": code,
                    "selection": {
                        "filter": "item" if values != ["*"] else "all",
                        "values": values
                    }
                }
                for code, values in selections.items()
            ],
            "response": {"format": response_format}
        }

        url = f"{self.BASE_URL}/{table_path}"
        response = self.session.post(url, json=query)
        response.raise_for_status()

        if response_format == "json":
            return self._parse_json_response(response.json())
        elif response_format in ("json-stat", "json-stat2"):
            return self._parse_jsonstat_response(response.json())
        else:
            raise ValueError(f"Unsupported format for parsing: {response_format}")

    def _parse_json_response(self, data: Dict) -> pd.DataFrame:
        columns = [col['code'] for col in data['columns']]

        rows = []
        for item in data['data']:
            row = dict(zip(columns[:-1], item['key']))
            measure_cols = [c for c in data['columns'] if c.get('type') == 'c']
            for i, val in enumerate(item['values']):
                if i < len(measure_cols):
                    row[measure_cols[i]['code']] = val
                else:
                    row['value'] = val
            rows.append(row)

        return pd.DataFrame(rows)

    def _parse_jsonstat_response(self, data: Dict) -> pd.DataFrame:
        if 'id' in data and 'size' in data:
            return self._parse_jsonstat2(data)
        elif 'dataset' in data:
            return self._parse_jsonstat2(data['dataset'])
        else:
            raise ValueError("Unknown JSON-stat format")

    def _parse_jsonstat2(self, dataset: Dict) -> pd.DataFrame:
        import itertools

        dims = dataset['id']
        sizes = dataset['size']
        values = dataset['value']

        dim_labels = {}
        for dim in dims:
            dim_data = dataset['dimension'][dim]
            categories = dim_data['category']
            index = categories['index']
            labels = categories['label']
            if isinstance(index, dict):
                sorted_codes = sorted(index.keys(), key=lambda x: index[x])
                dim_labels[dim] = [labels[code] for code in sorted_codes]
            else:
                dim_labels[dim] = list(labels.values())

        all_combos = list(itertools.product(*[dim_labels[d] for d in dims]))

        df = pd.DataFrame(all_combos, columns=dims)
        df['value'] = values

        return df


POPULATION_TABLE = "BE/BE0101/BE0101A/BefolkningNy"
INCOME_TABLE = "HE/HE0110/HE0110A/SamijsKon"
EDUCATION_TABLE = "UF/UF0506/Utbildning"
EMPLOYMENT_TABLE = "AM/AM0207/AM0207Z/DagsijsKonArb07N"


def get_population_by_age_sex_region(
    client: SCBClient,
    regions: Optional[List[str]] = None,
    year: str = "2024"
) -> pd.DataFrame:
    if regions is None:
        regions = ["00"]

    selections = {
        "Region": regions,
        "Civilstand": ["OG", "G", "ÄNKL", "SK"],
        "Alder": ["*"],
        "Kon": ["1", "2"],
        "ContentsCode": ["BE0101N1"],
        "Tid": [year]
    }

    return client.query_table(POPULATION_TABLE, selections)
