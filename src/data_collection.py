import time
import requests
import pandas as pd

from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SCHEMES_DATA_PATH,
    NAV_DATA_PATH
)


MFAPI_BASE_URL = "https://api.mfapi.in/mf"
AMFI_NAV_URL = "https://www.amfiindia.com/spages/NAVAll.txt"


# Configure API session
def create_session():

    session = requests.Session()

    retries = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )

    adapter = HTTPAdapter(max_retries=retries)

    session.mount("https://", adapter)

    return session


# Fetch mutual fund scheme list
def fetch_scheme_list(session=None):

    if session is None:
        session = create_session()

    response = session.get(MFAPI_BASE_URL, timeout=30)
    response.raise_for_status()

    schemes = pd.DataFrame(response.json())

    schemes = schemes.rename(columns={
        "schemeCode": "scheme_code",
        "schemeName": "scheme_name"
    })

    schemes["scheme_code"] = schemes["scheme_code"].astype(int)

    return schemes


# Fetch historical NAV for a scheme
def fetch_scheme_nav(scheme_code, session=None):

    if session is None:
        session = create_session()

    url = f"{MFAPI_BASE_URL}/{scheme_code}"

    response = session.get(url, timeout=30)
    response.raise_for_status()

    result = response.json()

    if not result.get("data"):
        return pd.DataFrame()

    nav_data = pd.DataFrame(result["data"])

    nav_data["scheme_code"] = int(scheme_code)

    nav_data = nav_data.rename(columns={
        "date": "date",
        "nav": "nav"
    })

    nav_data["date"] = pd.to_datetime(
        nav_data["date"],
        format="%d-%m-%Y",
        errors="coerce"
    )

    nav_data["nav"] = pd.to_numeric(
        nav_data["nav"],
        errors="coerce"
    )

    nav_data = nav_data.dropna(
        subset=["date", "nav"]
    )

    return nav_data[
        ["scheme_code", "date", "nav"]
    ]


# Fetch historical NAV for all schemes
def fetch_all_nav(schemes, session=None):

    if session is None:
        session = create_session()

    nav_records = []

    failed_schemes = []

    for i, scheme_code in enumerate(schemes["scheme_code"], 1):

        try:
            nav_data = fetch_scheme_nav(
                scheme_code,
                session
            )

            if not nav_data.empty:
                nav_records.append(nav_data)

        except requests.RequestException:
            failed_schemes.append(scheme_code)

        if i % 100 == 0:
            print(f"Processed {i}/{len(schemes)} schemes")

        time.sleep(0.1)

    if not nav_records:
        raise RuntimeError("No historical NAV data was collected.")

    nav = pd.concat(nav_records, ignore_index=True)

    nav = nav.sort_values(
        ["scheme_code", "date"]
    ).reset_index(drop=True)

    if failed_schemes:
        print("Failed schemes:", len(failed_schemes))

    return nav


# Download latest AMFI NAV data
def fetch_amfi_nav(session=None):

    if session is None:
        session = create_session()

    response = session.get(AMFI_NAV_URL, timeout=60)
    response.raise_for_status()

    return response.text


# Save collected datasets
def save_datasets(schemes, nav, amfi_data=None):

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    schemes.to_csv(
        SCHEMES_DATA_PATH,
        index=False
    )

    nav.to_csv(
        NAV_DATA_PATH,
        index=False
    )

    if amfi_data is not None:
        amfi_path = RAW_DATA_DIR / "amfi_nav.txt"

        amfi_path.write_text(
            amfi_data,
            encoding="utf-8"
        )

    print("Datasets saved successfully.")
    print("Schemes:", schemes.shape)
    print("NAV:", nav.shape)


# Run complete data collection
def collect_data():

    session = create_session()

    print("Fetching mutual fund schemes...")

    schemes = fetch_scheme_list(session)

    print("Total schemes:", len(schemes))

    print("Fetching historical NAV data...")

    nav = fetch_all_nav(schemes, session)

    print("Fetching AMFI NAV data...")

    amfi_data = fetch_amfi_nav(session)

    save_datasets(
        schemes,
        nav,
        amfi_data
    )

    return schemes, nav


if __name__ == "__main__":
    collect_data()
