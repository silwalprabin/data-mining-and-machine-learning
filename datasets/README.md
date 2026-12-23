# Datasets

[Course home](../README.md) · [Dataset catalogue](../docs/dataset-catalog.md)

You rarely need to open these files yourself. Load a dataset by name:

```python
from dmml.datasets import catalogue_table, describe, load

catalogue_table()              # a table of everything
describe("hotel_bookings")     # source, licence and target
data = load("hotel_bookings")
```

| Folder | What is inside |
|---|---|
| `synthetic/` | Ten datasets that we generated for teaching. **They are not real, and they say nothing true about Nepal.** |
| `sample/` | A small part of a real public dataset: electricity in Nepal, from Our World in Data |
| `cache/` | Larger real datasets, downloaded the first time you use them. This folder appears on your computer and is not on GitHub. |

## Download by hand

If your network blocks a download, the error message shows the address and the file name. Save the file in `datasets/cache` with that name and run the cell again.

## Make the synthetic files again

The code is in [`src/dmml/synthetic.py`](../src/dmml/synthetic.py). It uses fixed seeds, so you get the same files:

```bash
python tools/build_datasets.py
```

Reading the generator is a good exercise: it shows the true rule behind the data, which you never see in real life. **Do not read it before you finish the notebook.**

Sources, licences, limits and the weeks that use each dataset are in the [dataset catalogue](../docs/dataset-catalog.md).
