# SDK üzerinden veri setine görsel yükle.
# Duplikat görseller otomatik algılanır.
#
#   python 06_upload_to_dataset.py images/*.jpg
#   python 06_upload_to_dataset.py --new "sahne-verisi" images/*.jpg   # önce özel bir veri seti açar

import sys
from pathlib import Path

from evren_sdk import EvrenClient

client = EvrenClient(api_key="evren_xxxxx")

args = sys.argv[1:]
if args[:1] == ["--new"]:
    ds = client.create_dataset(args[1])  # varsayılan: private, VISION
    DS, files = ds["id"], args[2:]
    print(f"veri seti oluşturuldu: {ds.get('slug', args[1])} ({DS})")
else:
    DS, files = "019ce417-...", args  # var olan veri seti UUID

for img in files or ["sahne.jpg"]:
    resp = client.upload_to_dataset(DS, img)
    if resp.get("duplicate"):
        print(f"  {Path(img).name}: zaten var")
    else:
        print(f"  {Path(img).name}: yüklendi")
