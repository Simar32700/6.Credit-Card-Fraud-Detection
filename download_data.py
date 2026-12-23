"""Download the original public Kaggle archive without account credentials."""
from pathlib import Path
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
URL = 'https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud'

def extract(archive):
    destination = ROOT / 'data/raw/creditcard.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members = [n for n in z.namelist() if Path(n).name == 'creditcard.csv']
        if len(members) != 1:
            raise ValueError('Expected exactly one creditcard.csv in Kaggle archive')
        destination.write_bytes(z.read(members[0]))
    metadata = {'source': 'https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud',
                'download_url': URL, 'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    (ROOT / 'data/source.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Downloaded {destination}')

if __name__ == '__main__':
    with urllib.request.urlopen(URL, timeout=180) as response:
        extract(io.BytesIO(response.read()))
