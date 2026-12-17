"""card_model.py: shared by the notebook AND the Streamlit app.

Put this file next to the notebook and next to app.py. The saved model needs it to load,
because the PlayerMultiplier class lives here.

What's in here
- the title regexes (same as the notebook) plus a few new ones: set name, print run, TCG flag
- add_card_features(df): adds the new columns to a DataFrame that has `title`, `card_year`,
  `is_graded`, `grade_num`, and the flags
- PlayerMultiplier: the "player history" feature. It learns how many times more a player's
  cards sell for than the SAME KIND of card (same year, set, condition, auto/parallel/print run)
  with some other name on it.
- make_features(...): one row for the app, built the same way
"""
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold


def word(p):
    # whole words only: no letter right before or after ("PSA10" matches, "MPSA" doesn't)
    return re.compile(rf"(?<![A-Z])(?:{p})(?![A-Z])")


# ---------------- title regexes (same as the notebook) ----------------
GRADER_RE = word(r"PSA|BGS|BVG|BECKETT|SGC|CGC|CSG|HGA|TAG|ISA|GMA|KSA|AGS")
GRADE_RE  = re.compile(r"(?<![A-Z])(?:PSA|BGS|BVG|BECKETT|SGC|CGC|CSG|HGA|TAG|ISA|GMA|KSA|AGS)\s?"
                       r"(?:GEM\s?(?:MINT|MT)\s?|MINT\s?|NM-MT\s?)?(\d{1,2}(?:\.5)?)(?!\d)")
AUTO_RE   = word(r"AUTO|AUTOS|AUTOGRAPH|AUTOGRAPHED|SIGNED")
PAR_RE    = word(r"REFRACTOR|XFRACTOR|X-FRACTOR|PARALLEL|VARIATION|SAPPHIRE|MOJO|WAVE|SHIMMER|SILVER|GOLD|HOLO|SPARKLE|CRACKED ICE|PRIZM")
ROOKIE_RE = word(r"RC|ROOKIE|1ST BOWMAN")
LOT_RE    = word(r"LOT|LOTS|BUNDLE")
DAMAGE_RE = word(r"DAMAGE|DAMAGED|CREASE|CREASED|CREASES|DING|DINGS|SCRATCH|SCRATCHES|STAIN|STAINED|WRINKLE|TEAR|TORN|POOR|FAIR|AS IS|MISCUT|LP|MP|HP|DMG|PLAYED")
NUM_RE    = re.compile(r"(?:^|\s)\d{0,4}/\s?\d{1,4}\b|ONE OF ONE")
YEAR_RE   = re.compile(r"(?<!\d)(19[5-9]\d|20[0-2]\d)(?!\d)")

# ---------------- new regexes ----------------
PRINT_RE = re.compile(r"(?:^|\s)\d{0,4}/\s?(\d{1,4})\b")          # "/50", "235/499", "1/1" -> 50, 499, 1
TCG_RE   = word(r"POKEMON|ONE PIECE|YU-GI-OH|YUGIOH|MAGIC THE GATHERING|MTG|DRAGON BALL|LORCANA|MHA|GARBAGE PAIL")
# checked in this order, first hit wins (so "BOWMAN CHROME" beats "BOWMAN", "TOPPS CHROME" beats "TOPPS")
SETS = [
    ("BOWMAN CHROME", r"BOWMAN CHROME|BOWMAN'S BEST|BOWMAN STERLING"), ("BOWMAN DRAFT", r"BOWMAN DRAFT"),
    ("BOWMAN", r"BOWMAN"), ("TOPPS CHROME", r"TOPPS CHROME|CHROME UPDATE|CHROME BLACK|SAPPHIRE"),
    ("TOPPS FINEST", r"FINEST"), ("TOPPS HERITAGE", r"HERITAGE"), ("STADIUM CLUB", r"STADIUM CLUB"),
    ("TOPPS NOW", r"TOPPS NOW"), ("TOPPS UPDATE", r"TOPPS UPDATE"), ("TOPPS", r"TOPPS"),
    ("NATIONAL TREASURES", r"NATIONAL TREASURES"), ("FLAWLESS", r"FLAWLESS"), ("IMMACULATE", r"IMMACULATE"),
    ("PRIZM", r"PRIZM"), ("OPTIC", r"OPTIC"), ("SELECT", r"SELECT"), ("MOSAIC", r"MOSAIC"),
    ("CONTENDERS", r"CONTENDERS"), ("SPECTRA", r"SPECTRA"), ("PHOENIX", r"PHOENIX"), ("CHRONICLES", r"CHRONICLES"),
    ("DONRUSS", r"DONRUSS"), ("HOOPS", r"HOOPS"), ("UPPER DECK", r"UPPER DECK|SP AUTHENTIC|SPX|EXQUISITE"),
    ("FLEER", r"FLEER"), ("SCORE", r"SCORE"), ("LEAF", r"LEAF"), ("PANINI", r"PANINI"),
    ("POKEMON", r"POKEMON"), ("ONE PIECE", r"ONE PIECE"),
]
SETS_RE = [(name, word(p)) for name, p in SETS]

ERA_BINS   = [0, 1979, 1989, 1999, 2009, 2019, 3000]
ERA_LABELS = ["pre-1980", "1980s", "1990s", "2000s", "2010s", "2020s"]
RUN_BINS   = [0, 10, 50, 150, 499, 1e9]
RUN_LABELS = ["/1-10", "/11-50", "/51-150", "/151-499", "/500+"]

# condition "stack": each column turns on when the card reaches that level, so each Ridge
# coefficient = the EXTRA boost for moving up one more step (thermometer / cumulative encoding)
COND_COLS = ["g_ge_6_5", "g_ge_8_5", "g_ge_9_5", "g_eq_10"]
COND_STEPS = [("graded (any grade)", "is_graded"), ("6.5 or better", "g_ge_6_5"), ("8.5 or better", "g_ge_8_5"),
              ("9.5 or better", "g_ge_9_5"), ("gem mint 10", "g_eq_10")]

# what "the same kind of card" means, from most exact to loosest; the first level with
# enough OTHER players' sales is used as the comparison
PEER_LEVELS = [
    ["card_year", "set_name", "cond_tier", "is_auto", "is_parallel", "run_bucket", "is_rookie"],
    ["card_year", "set_name", "cond_tier", "is_auto"],
    ["era", "set_name", "cond_tier", "is_auto", "is_parallel"],
    ["era", "cond_tier", "is_auto"],
    ["cond_tier"],
]
PEER_COLS = ["player", "card_year", "era", "set_name", "cond_tier", "is_auto", "is_parallel", "run_bucket", "is_rookie"]


def find_set(t):
    for name, rx in SETS_RE:
        if rx.search(t):
            return name
    return "OTHER"


def add_card_features(df):
    """Adds set_name, print_run, run_bucket, is_tcg, era, cond_tier and the condition-stack columns."""
    df = df.copy()
    T = df["title"].fillna("").str.upper()
    df["set_name"]  = T.map(find_set)
    df["print_run"] = T.map(lambda t: float(m.group(1)) if (m := PRINT_RE.search(t)) else np.nan)
    df["run_bucket"] = pd.cut(df["print_run"], RUN_BINS, labels=RUN_LABELS).astype(str).replace("nan", "none")
    df["is_tcg"] = T.str.contains(TCG_RE).astype(int)
    df["era"] = pd.cut(df["card_year"].fillna(2020), ERA_BINS, labels=ERA_LABELS).astype(str)
    g = df["grade_num"].where(df["is_graded"] == 1)
    df["g_ge_6_5"] = (g >= 6.5).astype(int)
    df["g_ge_8_5"] = (g >= 8.5).astype(int)
    df["g_ge_9_5"] = (g >= 9.5).astype(int)
    df["g_eq_10"]  = (g >= 10).astype(int)
    tier = np.select([df["is_graded"] == 0, g.isna(), g < 6.5, g < 8.5, g < 9.5, g < 10],
                     ["raw", "graded ?", "1-6", "6.5-8", "8.5-9", "9.5"], default="10")
    df["cond_tier"] = np.where((df["is_graded"] == 0) & (df.get("is_damaged", 0) == 1), "raw damaged", tier)
    return df


class PlayerMultiplier(BaseEstimator, TransformerMixin):
    """Player history -> one number per sale: log(how many times more this player's cards sell for).

    For every training sale:  gap = log price - average log price of the SAME KIND of card
                                     sold under OTHER players' names (see PEER_LEVELS)
    A player's multiplier = exp(average gap), shrunk toward x1.0 when the player has few sales.
    Only players whose cards sell for at least `min_price` (median) with at least `min_sales`
    sales are tracked by name; everyone else is pooled into ONE "any other name" group with its own value.

    y must be log1p(price), which is what TransformedTargetRegressor passes in.
    fit_transform cross-fits (like TargetEncoder): a sale's own price never feeds its own value.
    """

    def __init__(self, min_price=15.0, min_sales=10, min_peers=10, shrink=10, cv=5, random_state=42):
        self.min_price = min_price
        self.min_sales = min_sales
        self.min_peers = min_peers
        self.shrink = shrink
        self.cv = cv
        self.random_state = random_state

    # ---- core: learn the table from some rows ----
    def _learn(self, X, y):
        d = X[PEER_COLS].astype(str).replace("nan", "?")   # strings: NaN years etc. become their own group
        d["y"] = np.asarray(y, dtype=float)
        peer = pd.Series(np.nan, index=d.index)
        for keys in PEER_LEVELS:
            todo = peer.isna()
            if not todo.any():
                break
            g = d.groupby(keys, dropna=False)["y"].agg(["sum", "count"])
            gp = d.groupby(keys + ["player"], dropna=False)["y"].agg(["sum", "count"])
            # leave-this-player-out average of the group = (group total - player's part) / (n - player's n)
            sub = d.loc[todo, keys + ["player"]]
            G = g.reindex(pd.MultiIndex.from_frame(sub[keys]) if len(keys) > 1 else sub[keys[0]])
            P = gp.reindex(pd.MultiIndex.from_frame(sub[keys + ["player"]]))
            n_other = G["count"].to_numpy() - P["count"].to_numpy()
            mean_other = (G["sum"].to_numpy() - P["sum"].to_numpy()) / np.where(n_other > 0, n_other, np.nan)
            ok = n_other >= self.min_peers
            peer.loc[sub.index[ok]] = mean_other[ok]
        peer = peer.fillna(d["y"].mean())
        d["gap"] = d["y"] - peer
        t = d.groupby("player").agg(sales=("y", "size"), gap_sum=("gap", "sum"),
                                     median_price=("y", lambda s: float(np.expm1(s.median()))))
        t["log_mult"] = t["gap_sum"] / (t["sales"] + self.shrink)        # shrink small samples toward 0 (= x1.0)
        t["multiplier"] = np.exp(t["log_mult"])
        t["tracked"] = (t["sales"] >= self.min_sales) & (t["median_price"] >= self.min_price) & (t.index != "?")
        # everyone NOT tracked shares one pooled value ("any other name")
        rest = t.loc[~t["tracked"]]
        t.attrs["other_log_mult"] = float(rest["gap_sum"].sum() / (rest["sales"].sum() + self.shrink))
        return t

    def _lookup(self, X, table):
        lm = table.loc[table["tracked"], "log_mult"]
        return X["player"].astype(str).map(lm).fillna(table.attrs["other_log_mult"]).to_numpy().reshape(-1, 1)

    def fit(self, X, y):
        t = self._learn(X, y)
        self.other_log_mult_ = t.attrs["other_log_mult"]
        self.table_ = t.sort_values("multiplier", ascending=False)
        self.table_.attrs["other_log_mult"] = self.other_log_mult_
        return self

    def transform(self, X):
        return self._lookup(X, self.table_)

    def fit_transform(self, X, y):
        self.fit(X, y)
        out = np.zeros((len(X), 1))
        y = np.asarray(y, dtype=float)
        for tr, te in KFold(self.cv, shuffle=True, random_state=self.random_state).split(X):
            out[te] = self._lookup(X.iloc[te], self._learn(X.iloc[tr], y[tr]))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["log_player_mult"])


def player_table(fitted_model):
    """Pull the tracked-player table out of a fitted TransformedTargetRegressor(Pipeline(prep, m))."""
    prep = fitted_model.regressor_.named_steps["prep"]
    pm = prep.named_transformers_["pmult"]
    return pm.table_[pm.table_["tracked"]].drop(columns=["gap_sum", "tracked"])


# ---------------- one row for the app ----------------
def first_year(t):
    for y in YEAR_RE.findall(t):
        if 1950 <= int(y) <= 2026:
            return int(y)
    return np.nan


def find_player(t):
    m = re.match(r"^(.+?)\s+(?:19|20)\d{2}(?:-\d{2})?\b", t)
    name = m.group(1) if m else ""
    name = re.sub(r"[^A-Z' ]", " ", name).strip()
    if not name:
        m = re.match(r"^(?:19|20)\d{2}(?:-\d{2})?\s+\S+\s+#?\S+\s+([A-Z'.\-]+\s+[A-Z'.\-]+)", t)
        name = re.sub(r"[^A-Z' ]", " ", m.group(1)) if m else ""
    name = " ".join(name.split()[:3])
    return name if len(name) >= 4 else np.nan


def make_features(title, sold_format, is_graded, grade=None, player=None):
    """One-row DataFrame with every column the model uses. The app's toggle/slider override the title;
    `player` overrides the name found in the title (used for 'same card, other player')."""
    t = (title or "").upper()
    t_par = re.sub(r"\bMBA (?:BRONZE|SILVER|GOLD)\b", "", t)
    row = {
        "title": t,
        "card_year":   first_year(t),
        "grade_num":   float(grade) if (is_graded and grade is not None) else np.nan,
        "is_graded":   int(bool(is_graded)),
        "is_auto":     int(bool(AUTO_RE.search(t))),
        "is_parallel": int(bool(PAR_RE.search(t_par))),
        "is_numbered": int(bool(NUM_RE.search(t))),
        "is_rookie":   int(bool(ROOKIE_RE.search(t))),
        "is_lot":      int(bool(LOT_RE.search(t))),
        "is_damaged":  int(bool(DAMAGE_RE.search(t))),
        "sold_format": sold_format,
        "player":      player if player is not None else find_player(t),
    }
    return add_card_features(pd.DataFrame([row]))
