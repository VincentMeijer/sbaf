#!/usr/bin/env python
"""Download IASI L1C data from EUMETSAT.

Requires EUMETSAT credentials stored in ~/.eumdac/credentials.json
with 'key' and 'secret' fields. Register at https://eoportal.eumetsat.int/.

Install download dependencies: pip install "sbaf[download]"
"""

import os
import datetime as dt
import shutil
import json
import eumdac
import click

CREDENTIAL_PATH = os.path.expanduser("~/.eumdac/credentials.json")


def load_credentials():
    """Load EUMETSAT (key, secret) credentials from CREDENTIAL_PATH."""
    try:
        with open(CREDENTIAL_PATH) as f:
            creds = json.load(f)
        return creds['key'], creds['secret']
    except FileNotFoundError:
        raise click.ClickException(
            f"No credentials found at {CREDENTIAL_PATH}. Register at "
            "https://eoportal.eumetsat.int/ and store your key/secret there."
        )


COLLECTION_ID = "EO:EUM:DAT:METOP:IASIL1C-ALL"


def download_product(product, download_dir):
    """Download a single product unless it is already present.

    Parameters
    ----------
    product : eumdac product
        Product to download.
    download_dir : str
        Directory to save the product to, ending with a separator.

    Returns
    -------
    bool
        True if the product is present after the call (downloaded now or
        earlier), False if the download failed.
    """
    save_dir = download_dir + str(product)

    # Check if already downloaded
    if os.path.isdir(save_dir):
        if os.listdir(save_dir):
            print(f"Already downloaded {product}")
            return True
        print(f"Already found empty directory for {product}, proceeding with download")

    if os.path.exists(save_dir + ".zip"):
        print(f"Already downloaded {product} (not yet unzipped)")
        return True

    print(f"Started downloading {product}")
    part_path = None
    try:
        with product.open() as fsrc:
            # Write to a temporary name and rename when complete, so a
            # .zip file in download_dir is always a finished download
            final_path = download_dir + fsrc.name
            part_path = final_path + ".part"
            with open(part_path, mode='wb') as fdst:
                shutil.copyfileobj(fsrc, fdst)
        os.replace(part_path, final_path)
        print(f"Finished downloading {product}")
        return True
    except Exception as e:
        if part_path is not None and os.path.exists(part_path):
            os.remove(part_path)
        print(f"Failed download of {product} due to {e}")
        return False


@click.command()
@click.argument('download_dir', type=click.Path())
@click.option('--dates', '-d', multiple=True, default=['2024-03-27', '2024-06-27', '2024-09-27', '2024-12-27'],
              help='Dates to download (YYYY-MM-DD format). Defaults to 4 seasonal days in 2024.')
@click.option('--product-list', type=click.Path(exists=True), default=None,
              help='File with one IASI product ID per line (e.g. data/iasi_products.txt). '
                   'Downloads exactly these granules instead of searching by date, '
                   'for reproducing published SBAF datasets.')
def main(download_dir, dates, product_list):
    """Download IASI L1C data to the specified directory."""

    # Ensure download directory exists and ends with /
    download_dir = os.path.join(download_dir, '')
    os.makedirs(download_dir, exist_ok=True)

    credentials = load_credentials()
    token = eumdac.AccessToken(credentials)
    datastore = eumdac.DataStore(token)

    failed = []
    if product_list is not None:
        with open(product_list) as f:
            product_ids = [line.strip() for line in f if line.strip()]
        print(f"Downloading {len(product_ids)} products from {product_list}")
        for product_id in product_ids:
            product = datastore.get_product(COLLECTION_ID, product_id)
            if not download_product(product, download_dir):
                failed.append(product_id)
    else:
        selected_collection = datastore.get_collection(COLLECTION_ID)

        days = [dt.datetime.strptime(d, '%Y-%m-%d') for d in dates]

        for d in days:
            products = selected_collection.search(dtstart=d, dtend=d + dt.timedelta(hours=23, minutes=59))
            for product in products:
                if not download_product(product, download_dir):
                    failed.append(str(product))

    if failed:
        raise click.ClickException(
            f"{len(failed)} product(s) failed to download: " + ", ".join(failed)
        )

if __name__ == "__main__":
    main()
