#!/usr/bin/env python
"""Download the MTG FCI L1C chunks used for the ash RGB comparison.

Downloads the exact FCI L1C FDHSI chunk files listed in
``data/fci_files.txt`` (repeat cycle 0043 of 2025-07-11, chunks 29-41:
the northern part of the full disc covering Europe) from the EUMETSAT
Data Store. Together with ``make_ash_comparison.py`` this reproduces the
ash RGB comparison figure.

Requires EUMETSAT credentials in ~/.eumdac/credentials.json (either
``{"key": ..., "secret": ...}`` or ``{"consumer_key": ...,
"consumer_secret": ...}``). Register at https://eoportal.eumetsat.int/.

Install download dependencies: uv sync --extra download
"""

import datetime as dt
import json
import os
import re
import shutil

import click
import eumdac

CREDENTIAL_PATH = os.path.expanduser("~/.eumdac/credentials.json")
COLLECTION_ID = "EO:EUM:DAT:0662"  # FCI Level 1c High Spatial Resolution... FDHSI
DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "data", "fci_files.txt")


def load_credentials():
    """Load EUMETSAT (key, secret) credentials from CREDENTIAL_PATH."""
    try:
        with open(CREDENTIAL_PATH) as f:
            creds = json.load(f)
    except FileNotFoundError:
        raise click.ClickException(
            f"No credentials found at {CREDENTIAL_PATH}. Register at "
            "https://eoportal.eumetsat.int/ and store your key/secret there.")
    key = creds.get("key", creds.get("consumer_key"))
    secret = creds.get("secret", creds.get("consumer_secret"))
    if not key or not secret:
        raise click.ClickException(
            f"{CREDENTIAL_PATH} must contain key/secret "
            "(or consumer_key/consumer_secret) fields.")
    return key, secret


def sensing_window(filenames):
    """Return (start, end) datetimes spanning the files' sensing times.

    Parameters
    ----------
    filenames : list of str
        FCI L1C chunk filenames, which contain the sensing start and end
        times as the two timestamps after ``_IDPFI_OPE_``.

    Returns
    -------
    start, end : datetime.datetime
        Earliest sensing start and latest sensing end.
    """
    starts, ends = [], []
    for fn in filenames:
        m = re.search(r"_IDPFI_OPE_(\d{14})_(\d{14})_", fn)
        if m is None:
            raise click.ClickException(f"Cannot parse sensing time from {fn}")
        starts.append(dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S"))
        ends.append(dt.datetime.strptime(m.group(2), "%Y%m%d%H%M%S"))
    return min(starts), max(ends)


def download_entry(product, entry, dest):
    """Atomically download one product entry to `dest`.

    The data are written to a temporary ``.part`` file in the same
    directory and moved to `dest` with :func:`os.replace` only after the
    transfer completes, so an interrupted download never leaves a
    truncated file at `dest`. The temporary file is removed on failure.

    Parameters
    ----------
    product : eumdac.product.Product
        Data Store product containing the entry.
    entry : str
        Name of the entry within the product.
    dest : str
        Final destination path.
    """
    tmp = dest + ".part"
    try:
        with product.open(entry=entry) as fsrc, open(tmp, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
        raise


@click.command()
@click.argument('download_dir', type=click.Path())
@click.option('--manifest', type=click.Path(exists=True), default=DEFAULT_MANIFEST,
              help='File listing the FCI chunk filenames to download.')
@click.option('--dry-run', is_flag=True,
              help='Only report which products/entries match; download nothing.')
def main(download_dir, manifest, dry_run):
    """Download the FCI L1C chunks listed in the manifest to DOWNLOAD_DIR."""
    with open(manifest) as f:
        wanted = [line.strip() for line in f if line.strip()]
    print(f"{len(wanted)} files in manifest")

    os.makedirs(download_dir, exist_ok=True)

    token = eumdac.AccessToken(load_credentials())
    datastore = eumdac.DataStore(token)
    collection = datastore.get_collection(COLLECTION_ID)

    start, end = sensing_window(wanted)
    products = list(collection.search(dtstart=start, dtend=end))
    print(f"{len(products)} Data Store products overlap "
          f"{start:%Y-%m-%d %H:%M:%S} - {end:%H:%M:%S}")

    remaining = set(wanted)
    for product in products:
        entries = [e for e in product.entries if os.path.basename(e) in remaining]
        if not entries:
            continue
        print(f"{product}: {len(entries)} matching entries")
        for entry in sorted(entries):
            basename = os.path.basename(entry)
            remaining.discard(basename)
            dest = os.path.join(download_dir, basename)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                print(f"  already present: {basename}")
                continue
            if dry_run:
                print(f"  would download: {basename}")
                continue
            print(f"  downloading: {basename}")
            download_entry(product, entry, dest)

    if remaining:
        raise click.ClickException(
            f"{len(remaining)} manifest files not found in the Data Store: "
            + ", ".join(sorted(remaining)))
    print("Dry run complete." if dry_run else
          f"All {len(wanted)} files available in {download_dir}")


if __name__ == "__main__":
    main()
