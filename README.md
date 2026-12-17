## Price-check: sports card price predictor
 
A Discord-style web app that estimates what a sports card will sell for on eBay.
It uses a model trained on two years of real PC Sports Cards eBay sales (CS 383 final project).
 
**To use the project, you run `app.py`.** It is the entry point: it loads the trained model
and opens the price-check app in your browser.
 
---
 
## Quick start
 
Open a terminal in this `pricecheck` folder and run:
 
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
 
Your browser opens at `http://localhost:8501`. Type a card title (for example
`Shohei Ohtani 2018 Topps Chrome #150 Refractor PSA 10`), pick the sale format and grade, and the app
replies with a predicted price.
 
To stop the app, press `Ctrl + C` in the terminal.
 
> **Why `python -m streamlit` and not just `streamlit`?**
> On Windows (especially Python from the Microsoft Store), the `streamlit` command often isn't on
> your PATH, so you get *"The term 'streamlit' is not recognized"*. `python -m streamlit` always
> works. If `python` isn't recognized either, use `py` instead.
>
> `app.py` is a Streamlit app, so `python app.py` on its own won't open it. Always start it with
> `streamlit run`.
 
---
 
## What needs to be in this folder
 
```
pricecheck/
├── app.py                    <- RUN THIS: the app
├── card_features.py          <- turns a card title into model features (same code as the notebook)
├── card_price_model.joblib   <- the trained model (see below)
├── requirements.txt          <- packages to install
└── .streamlit/config.toml    <- dark Discord-style theme
```
 
### The model file (`card_price_model.joblib`)
 
`app.py` needs this file next to it. If it's missing, the app still opens but shows a message
saying it can't find the model.
 
To make it:
 
1. Open `pc_sales_full.ipynb` and choose **Restart & Run All**. It loads the data, cleans it,
   trains the model, and its **"Save the model"** cell writes `card_price_model.joblib`.
2. Copy that file into this `pricecheck` folder (skip this if the notebook already saved it here).
3. Run `app.py` as shown in Quick start.
 
The notebook needs a `GITHUB_TOKEN` environment variable to download the sales data from the private
repo. The app itself doesn't need it.
 
---
 
## Requirements
 
- Python 3.10 or newer
- The packages in `requirements.txt`: streamlit, scikit-learn, pandas, numpy, joblib
 
**Important:** the scikit-learn version used by the app must match the one that saved the model.
To check, run this in the notebook:
 
```python
import sklearn; print(sklearn.__version__)
```
 
If the version isn't the one pinned in `requirements.txt` (`scikit-learn==1.8.*`), change that line
to match (for example `scikit-learn==1.9.*`) before installing. If the versions don't match, the
model may fail to load or give wrong predictions.
 
---
 
## Troubleshooting
 
| Problem | Fix |
|---|---|
| `streamlit is not recognized` | Use `python -m streamlit run app.py` |
| `python is not recognized` | Use `py -m pip ...` and `py -m streamlit run app.py` |
| App says it can't find the model | Put `card_price_model.joblib` in this folder (see above) |
| `ModuleNotFoundError` | Run `python -m pip install -r requirements.txt` again |
| Error or warning when loading the model | Match the scikit-learn version to the notebook's |
| Predictions don't match the notebook | Keep `card_features.py` in sync with the notebook's title regexes |
 
---
 
## How it works
 
1. `card_features.py` reads the title and builds the same features the notebook used: card year,
   autograph, parallel/refractor, numbered (/99), rookie, lot, damaged, and the player's name.
   The grade and sale format come from the app's inputs.
2. The model is a Ridge regression trained on `log(price)`, and the app shows its estimate in dollars.
3. `app.py` shows the estimate as a PriceBot chat reply. The sidebar shows the model's typical miss
   from 5-fold cross-validation and how many sales it was trained on.
 
The model predicts the typical sale price for cards like the one entered. It's an estimate based on
past sales, not a guarantee.
 
