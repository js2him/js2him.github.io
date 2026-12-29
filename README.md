# Jason Shim

Personal website: https://js2him.github.io

| File | What it does |
|---|---|
| `index.html` | The whole site, including its charts and data |
| `analysis.py` | Stock market valuation and stock–bond studies, using Robert Shiller's data via [DataHub](https://github.com/datasets/s-and-p-500) |
| `chips.py` | Chipmaker inventory and margin study |
| `chip_data.py` | Quarterly figures for that study, from SEC filings |

To rerun the analysis and refresh the site's numbers:

```
pip install numpy pandas
python analysis.py --site index.html
python chips.py --site index.html
```
