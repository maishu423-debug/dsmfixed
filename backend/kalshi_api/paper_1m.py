"""
1-MINUTE track: paper account. Same rules, fees and settlement as paper.py, but its own money and history:

  * PaperAccount(name="1min") with its own PaperPosition / PaperTrade rows (the 5-minute account is "default");
  * bot cycles in AutoTradeRun1m (the 5-minute bot uses AutoTradeRun);
  * trade history on the "1min Trades" tab of the Google Sheet.

Fee, serialization and order-parsing helpers are imported from paper.py so the two accounts can never drift.
"""
from decimal import Decimal, ROUND_DOWN

from django.db import transaction
from django.utils import timezone

from .models import AutoTradeRun1m, OneMinuteBotConfig, PaperAccount, PaperPosition, PaperTrade
from .paper import (STARTING_CASH_CENTS, PaperTradeError, decimal_to_float, money_to_cents, serialize_position,
                    serialize_run, serialize_trade)

try:
    # Charge exactly what the 5-minute account charges: the Kalshi taker fee when paper.py has it, else nothing.
    from .paper import taker_fee_cents
except ImportError:
    def taker_fee_cents(contracts, price_cents):
        return 0

ACCOUNT_NAME = "1min"


def get_account():
    return PaperAccount.objects.get_or_create(name=ACCOUNT_NAME, defaults={"cash_cents": STARTING_CASH_CENTS})[0]


def get_config():
    cfg = OneMinuteBotConfig.objects.first()
    return cfg or OneMinuteBotConfig.objects.create()


def set_alerts_enabled(enabled):
    cfg = get_config()
    cfg.alerts_enabled = bool(enabled)
    cfg.save(update_fields=["alerts_enabled", "updated_at"])


def get_state():
    account = get_account()
    positions = list(PaperPosition.objects.filter(account=account, contracts__gt=0)
                     .order_by("settled_at", "market_ticker", "side"))
    trades = PaperTrade.objects.filter(account=account).order_by("-created_at")[:200]
    buys = list(PaperTrade.objects.filter(account=account, action="buy"))
    runs = AutoTradeRun1m.objects.order_by("-ran_at")[:30]

    open_positions = [p for p in positions if p.settled_at is None]
    realized = [p.realized_pl_cents or 0 for p in positions if p.settled_at is not None]
    yes_buys = [t for t in buys if t.side == "yes"]
    no_buys = [t for t in buys if t.side == "no"]
    return {
        "account": {
            "cash_cents": account.cash_cents,
            "starting_cash_cents": STARTING_CASH_CENTS,
            "auto_enabled": account.auto_enabled,
            "invested_cents": sum(money_to_cents(p.contracts * p.avg_price_cents) for p in open_positions),
            "spent_cents": sum(-t.cash_delta_cents for t in buys),
            "realized_pl_cents": sum(realized),
            "total_profit_cents": sum(v for v in realized if v > 0),
            "total_loss_cents": sum(v for v in realized if v < 0),
            "wins": sum(1 for v in realized if v > 0),
            "losses": sum(1 for v in realized if v < 0),
            "yes_trades": len(yes_buys),
            "no_trades": len(no_buys),
            "yes_contracts": decimal_to_float(sum((t.contracts for t in yes_buys), Decimal("0"))),
            "no_contracts": decimal_to_float(sum((t.contracts for t in no_buys), Decimal("0"))),
        },
        "positions": [serialize_position(p) for p in positions],
        "trades": [serialize_trade(t) for t in trades],
        "runs": [serialize_run(r) for r in runs],
    }


@transaction.atomic
def place_order(order):
    """paper.place_order for the 1-minute account (buy or sell, Kalshi taker fee in the cost basis)."""
    account = PaperAccount.objects.select_for_update().get(pk=get_account().pk)
    price = Decimal(order["price_cents"])
    if order.get("contracts") is not None:
        contracts = Decimal(order["contracts"])
    else:
        contracts = (Decimal(order["dollars_cents"]) / price).quantize(Decimal("0.0001"), rounding=ROUND_DOWN)
    if contracts <= 0:
        raise PaperTradeError("Trade amount is too small for this price.")

    cash_amount = money_to_cents(contracts * price)
    fee = taker_fee_cents(contracts, order["price_cents"])
    position, _ = PaperPosition.objects.select_for_update().get_or_create(
        account=account, market_ticker=order["market_ticker"], side=order["side"],
        defaults={"market_label": order["market_label"], "contracts": Decimal("0"), "avg_price_cents": Decimal("0")},
    )
    position.market_label = order["market_label"]
    realized_pl = None
    if order["action"] == "buy":
        if position.settled_at is not None:
            raise PaperTradeError("Market already settled.")
        if cash_amount + fee > account.cash_cents:
            raise PaperTradeError("Insufficient paper cash.")
        old_value = position.contracts * position.avg_price_cents
        new_contracts = position.contracts + contracts
        position.avg_price_cents = (old_value + contracts * price + fee) / new_contracts
        position.contracts = new_contracts
        account.cash_cents -= cash_amount + fee
        cash_delta = -(cash_amount + fee)
    else:
        if position.contracts <= 0 or position.settled_at is not None:
            raise PaperTradeError("No position to sell.")
        if contracts > position.contracts:
            contracts = position.contracts
            cash_amount = money_to_cents(contracts * price)
            fee = taker_fee_cents(contracts, order["price_cents"])
        realized_pl = money_to_cents((price - position.avg_price_cents) * contracts) - fee
        position.contracts -= contracts
        if position.contracts <= 0:
            position.avg_price_cents = Decimal("0")
        account.cash_cents += cash_amount - fee
        cash_delta = cash_amount - fee

    account.save(update_fields=["cash_cents", "updated_at"])
    position.save(update_fields=["market_label", "contracts", "avg_price_cents", "updated_at"])
    trade = PaperTrade.objects.create(
        account=account, market_ticker=order["market_ticker"], market_label=order["market_label"],
        action=order["action"], side=order["side"], price_cents=order["price_cents"], contracts=contracts,
        cash_delta_cents=cash_delta, realized_pl_cents=realized_pl if order["action"] == "sell" else None,
    )
    try:
        from .sheets_history_1m import append_trade
        append_trade(market_ticker=trade.market_ticker, market_label=trade.market_label, action=trade.action,
                     side=trade.side, price_cents=trade.price_cents, contracts=decimal_to_float(trade.contracts),
                     cash_delta_cents=trade.cash_delta_cents, realized_pl_cents=trade.realized_pl_cents,
                     status="open" if trade.action == "buy" else "closed", model_prob=order.get("model_prob"),
                     kalshi_prob=order.get("kalshi_prob"), balance_after_cents=account.cash_cents)
    except Exception as exc:
        print(f"[paper-1m] failed to record trade history ({exc})")
    return {"trade": serialize_trade(trade), "state": get_state()}


def settle_positions():
    """paper.settle_positions for the 1-minute account. Returns the number of positions settled."""
    from .client import KalshiClientError, fetch_json

    account = get_account()
    open_positions = list(PaperPosition.objects.filter(account=account, contracts__gt=0, settled_at__isnull=True))
    results = {}
    for ticker in {p.market_ticker for p in open_positions}:
        try:
            market = fetch_json(f"/markets/{ticker}").get("market", {})
        except KalshiClientError as exc:
            print(f"[paper-1m] settlement lookup failed for {ticker} ({exc})")
            continue
        if market.get("status") in ("determined", "finalized", "settled") and market.get("result") in ("yes", "no"):
            results[ticker] = market["result"]

    settled, for_sheet = 0, []
    for position in open_positions:
        result = results.get(position.market_ticker)
        if result is None:
            continue
        with transaction.atomic():
            locked_account = PaperAccount.objects.select_for_update().get(pk=account.pk)
            locked = PaperPosition.objects.select_for_update().get(pk=position.pk)
            if locked.settled_at is not None:
                continue
            payout = money_to_cents(locked.contracts * 100) if locked.side == result else 0
            cost = money_to_cents(locked.contracts * locked.avg_price_cents)
            locked.settled_at = timezone.now()
            locked.payout_cents = payout
            locked.realized_pl_cents = payout - cost
            locked.save(update_fields=["settled_at", "payout_cents", "realized_pl_cents", "updated_at"])
            locked_account.cash_cents += payout
            locked_account.save(update_fields=["cash_cents", "updated_at"])
            settled += 1
            for_sheet.append((locked.market_ticker, locked.side, locked.side == result))
    try:
        from .sheets_history_1m import settle_trades
        for ticker, side, won in for_sheet:
            settle_trades(ticker, side, won)
    except Exception as exc:
        print(f"[paper-1m] failed to record settlements ({exc})")
    return settled


def set_auto_enabled(enabled):
    account = get_account()
    account.auto_enabled = bool(enabled)
    account.save(update_fields=["auto_enabled", "updated_at"])
    return get_state()


@transaction.atomic
def reset_account():
    """Reset ONLY the 1-minute account and the 1-minute bot log."""
    account = get_account()
    PaperPosition.objects.filter(account=account).delete()
    PaperTrade.objects.filter(account=account).delete()
    AutoTradeRun1m.objects.all().delete()
    account.cash_cents = STARTING_CASH_CENTS
    account.save(update_fields=["cash_cents", "updated_at"])
    return get_state()
