import os
from dotenv import load_dotenv
from cryptography.hazmat.primitives import serialization
import asyncio
import datetime
from decimal import Decimal
from matplotlib import pyplot as plt
import time, uuid
from math import ceil
import requests


from clients import KalshiHttpClient, KalshiWebSocketClient, Environment

# Load environment variables
load_dotenv()
env_name = os.getenv("KALSHI_ENV", "demo")
env = Environment[env_name.upper()]
KEYID = os.getenv("KALSHI_KEY_ID")
if not KEYID:
    raise ValueError("Missing KALSHI_KEY_ID (set it in your environment or .env).")
KEYFILE = os.getenv("KALSHI_KEY_FILE", "key")

try:
    with open(KEYFILE, "rb") as key_file:
        private_key = serialization.load_pem_private_key(
            key_file.read(),
            password=None  # Provide the password if your key is encrypted
        )
except FileNotFoundError:
    raise FileNotFoundError(f"Private key file not found at {KEYFILE}")
except Exception as e:
    raise Exception(f"Error loading private key: {str(e)}")

# Initialize the HTTP client
client = KalshiHttpClient(
    key_id=KEYID,
    private_key=private_key,
    environment=env
)

# Get account balance
balance = client.get_balance()
print("Balance:", balance)

ticker_base = "KXHIGHDEN-"
ticker_today = ticker_base + datetime.date.today().strftime("%y%b%d").upper()
# e.g. "KXHIGHDEN-25oct23" for 2025 oct 23rd = year month day


series = client.get("/trade-api/v2/series/KXHIGHDEN")
#print(series) not really needed

market = client.get("/trade-api/v2/markets", {"series_ticker": "KXHIGHDEN", "event_ticker": ticker_today, "limit": 100})["markets"]
for m in market:
    print(m["title"])

marketChoice = market[-2]
print(marketChoice)

t = client.get_trades(ticker=marketChoice["ticker"], limit=1000)
cursor = t["cursor"]
allTrades = t["trades"]

while len(cursor) > 0:
    t = client.get_trades(ticker=marketChoice["ticker"], limit=1000, cursor=cursor)
    cursor = t["cursor"]
    allTrades += t["trades"]
    print(cursor)

allTrades = allTrades[::-1]
print(allTrades[-1])
print(allTrades[-2])
print(allTrades[-3])


yesPrice = [int(Decimal(t["yes_price_dollars"])*10000) for t in allTrades]
times = [datetime.datetime.fromisoformat(t["created_time"]) for t in allTrades]
noPrice = [int(Decimal(t["no_price_dollars"])*10000) for t in allTrades]

plt.step(times, yesPrice, where="post", label="yes", color="tab:blue")
plt.step(times, noPrice, where="post", label="no", color="tab:orange")
plt.legend()
plt.title("Denver High Temp Market Trades")
plt.ylabel("Price")
plt.xlabel("Time")
plt.show()

book = client.get(f"/trade-api/v2/markets/{marketChoice['ticker']}/orderbook", {"depth":1})
print()
print(book)
print()

def FeeCalc(C,P,taker=True):
    return ceil(((700 if taker else 175) * C * P * (100-P))/1000000)

print(FeeCalc(1,62))

def placeOrder():
    count = 1

    payload = {
        "ticker": marketChoice["ticker"],
        "side": "no",
        "action": "buy",
        "count": count,
        "client_order_id": uuid.uuid4().hex,
        "type": "limit",
        #"yes_price": 50,
        "no_price": allTrades[-1]["no_price"],
        #"yes_price_dollars": "0.5600",
        #"no_price_dollars": "0.5600",
        "expiration_ts": int(time.time()) + 30,
        "time_in_force": "good_till_canceled",
        #"buy_max_cost": allTrades[-1]["no_price"] * count + FeeCalc(count,allTrades[-1]["no_price"]),
        "post_only": False,
        #"reduce_only": True,
        "self_trade_prevention_type": "taker_at_cross",
        #"order_group_id": "testG1",
        "cancel_order_on_pause": True
    }

    try:
        order = client.post("/trade-api/v2/portfolio/orders", payload)
        print(order)
    except requests.HTTPError as e:
        r = e.response
        print("STATUS:", r.status_code)
        print("BODY:", r.text)   # <-- this usually says exactly what's wrong
        raise

    balance = client.get_balance()
    print("Balance:", balance)
    print()
    print(order)
    print()
    balance = client.get_balance()
    print("Balance:", balance)

def placeOrderStrat():
    expire = int(time.time())
    cycles = 0
    firstbid = client.get(f"/trade-api/v2/markets/{marketChoice["ticker"]}/orderbook", {"depth":1})["orderbook"]["no"][0][0]
    while 1:
        time.sleep(expire-int(time.time())+1)
        if cycles > 0 and client.get("/trade-api/v2/portfolio/orders",{"ticker": marketChoice["ticker"]})["orders"][0]['status'] == 'executed':
            balance = client.get_balance()
            print("Balance:", balance)
            print()
            print(order)
            print()
            balance = client.get_balance()
            print("Balance:", balance)
            return
        else:
            bid = client.get(f"/trade-api/v2/markets/{marketChoice["ticker"]}/orderbook", {"depth":1})["orderbook"]["no"][0][0]
            if bid == firstbid:
                bid += cycles
            else:
                firstbid = bid
            count = 1
            expire = int(time.time()) + 5

            payload = {
                "ticker": marketChoice["ticker"],
                "side": "no",
                "action": "buy",
                "count": count,
                "client_order_id": uuid.uuid4().hex,
                "type": "limit",
                #"yes_price": 50,
                "no_price": bid,
                #"yes_price_dollars": "0.5600",
                #"no_price_dollars": "0.5600",
                "expiration_ts": expire,
                "time_in_force": "good_till_canceled",
                #"buy_max_cost": allTrades[-1]["no_price"] * count + FeeCalc(count,allTrades[-1]["no_price"]),
                "post_only": False,
                #"reduce_only": True,
                "self_trade_prevention_type": "taker_at_cross",
                #"order_group_id": "testG1",
                "cancel_order_on_pause": True
            }

            try:
                order = client.post("/trade-api/v2/portfolio/orders", payload)
                print(order)
            except requests.HTTPError as e:
                r = e.response
                print("STATUS:", r.status_code)
                print("BODY:", r.text)   # <-- this usually says exactly what's wrong
                raise
            cycles += 1

        

orders = client.get("/trade-api/v2/portfolio/orders")["orders"]
for o in orders:
    print(o)

#placeOrder()
placeOrderStrat()

# # Initialize the WebSocket client
# ws_client = KalshiWebSocketClient(
#     key_id=KEYID,
#     private_key=private_key,
#     environment=env
# )

# # Connect via WebSocket
# asyncio.run(ws_client.connect())

# taker fee (immediate match) 
# fees = round up(0.07 x C x P x (1-P)) 
# maker fee (left to sit)
# fees = round up(0.0175 x C x P x (1-P)) 

#P = the price of a contract in dollars (50 cents is 0.5) 
#C = the number of contracts being traded 
#round up = rounds to the next cent 
