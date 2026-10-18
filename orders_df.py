import base64, json
import pandas as pd
import requests

cfg = json.load(open("ebay_config.json"))
refresh = json.load(open("ebay_tokens.json"))["refresh_token"]
SINCE = "2026-10-16"

# Fresh access token
creds = base64.b64encode(f"{cfg['client_id']}:{cfg['client_secret']}".encode()).decode()
r = requests.post("https://api.ebay.com/identity/v1/oauth2/token",
    headers={"Authorization": f"Basic {creds}", "Content-Type": "application/x-www-form-urlencoded"},
    data={"grant_type": "refresh_token", "refresh_token": refresh,
          "scope": "https://api.ebay.com/oauth/api_scope https://api.ebay.com/oauth/api_scope/sell.fulfillment.readonly"})
r.raise_for_status()
token = r.json()["access_token"]

# Pull orders
rows, offset = [], 0
while True:
    r = requests.get("https://api.ebay.com/sell/fulfillment/v1/order",
        headers={"Authorization": f"Bearer {token}"},
        params={"filter": f"creationdate:[{SINCE}T00:00:00.000Z..]", "limit": 200, "offset": offset})
    r.raise_for_status()
    orders = r.json().get("orders", [])
    for o in orders:
        a = o.get("fulfillmentStartInstructions", [{}])[0].get("shippingStep", {}).get("shipTo", {}).get("contactAddress", {})
        for li in o.get("lineItems", []):
            rows.append({"order_date": o.get("creationDate"), "title": li.get("title"),
                         "price": li.get("lineItemCost", {}).get("value"),
                         "state": a.get("stateOrProvince"), "zip3": (a.get("postalCode") or "")[:3],
                         "country": a.get("countryCode")})
    if len(orders) < 200:
        break
    offset += 200

df = pd.DataFrame(rows)
df["order_date"] = pd.to_datetime(df["order_date"])
df["price"] = pd.to_numeric(df["price"])
print(df.head(5))