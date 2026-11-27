#!/usr/bin/env python
"""Unzip downloaded IASI data files.

Extracts and removes the .zip files in a directory. download_iasi.py only
gives a file its .zip name once the download is complete, so the default
is to unzip everything. Use --min-age to skip recently modified files when
another tool may still be writing them.
"""

import zipfile
import os
import glob
import datetime as dt
import click


@click.command()
@click.argument('download_dir', type=click.Path(exists=True))
@click.option('--min-age', type=float, default=0,
              help='Only unzip files not modified in the past N seconds.')
def main(download_dir, min_age):
    """Unzip all IASI .zip files in DOWNLOAD_DIR."""
    for file in glob.glob(os.path.join(download_dir, "*.zip")):
        if os.path.exists(file):
            # Skip files modified in the past min_age seconds, which may
            # still be being written
            time_since_last_edit = abs((os.path.getmtime(file)
                        - dt.datetime.now().timestamp()))
            if time_since_last_edit >= min_age:

                try:
                    with zipfile.ZipFile(file, 'r') as zip_ref:
                        zip_ref.extractall(path=f"{file.replace('.zip','')}/")
                    os.remove(file)
                    print(f"{file} has been unzipped and deleted")
                except Exception as e:
                    print(time_since_last_edit)
                    print(f"Failed for {file} with {e}")

            else:
                print(f"{file} is still downloading")
        else:
            print(f"{file} does not exist")


if __name__ == "__main__":
    main()
