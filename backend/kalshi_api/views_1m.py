"""
1-MINUTE track API, served under /api/kalshi/1m/... with the same paths and response shapes as the 5-minute
endpoints, so the frontend components work for both tracks by changing only the URL prefix.
"""
import json

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from . import autotrader_1m, forecast_1m, paper_1m
from .client import KalshiClientError, get_miami_temperature_payload
from .forecast import MODELS
from .price_tracker import record_price

_ALL_MODEL_NAMES = {m["name"] for m in MODELS}


def _enabled_models(raw):
    if not raw:
        return None
    names = {n.strip() for n in raw.split(",") if n.strip() in _ALL_MODEL_NAMES}
    return names or None


def _bot_state():
    return {**paper_1m.get_state(), "bot": autotrader_1m.get_status()}


@require_GET
def algorithm_state(request):
    from .algorithm_1m import get_full_state
    try:
        payload = get_miami_temperature_payload(include_orderbook=False)
    except KalshiClientError as exc:
        return JsonResponse({"error": str(exc)}, status=502)
    for m in payload["markets"]:
        record_price(m["ticker"], m.get("yes_bid_cents"), m.get("yes_ask_cents"))
    return JsonResponse(get_full_state(payload["markets"], _enabled_models(request.GET.get("enabled_models"))))


@csrf_exempt
@require_POST
def algorithm_refresh(_request):
    if not forecast_1m.enabled():
        return JsonResponse({"error": "1-minute track is disabled (SYNOPTIC_TOKEN not set)."}, status=503)
    forecast_1m.trigger_refresh()
    return JsonResponse({"message": "1-minute forecast refresh started."})


@require_GET
def forecast_history(request):
    from .sheets_history_1m import get_recent_forecasts
    return JsonResponse({"history": get_recent_forecasts(int(request.GET.get("limit", 100)))})


@require_GET
def trade_history(request):
    from .sheets_history_1m import get_recent_trades
    return JsonResponse({"history": get_recent_trades(int(request.GET.get("limit", 100)))})


@require_GET
def autotrader_state(_request):
    return JsonResponse(_bot_state())


def _body(request):
    try:
        return json.loads(request.body.decode()) if request.body else {}
    except json.JSONDecodeError:
        return {}


@csrf_exempt
@require_POST
def autotrader_toggle(request):
    paper_1m.set_auto_enabled(bool(_body(request).get("enabled")))
    return JsonResponse(_bot_state())


@csrf_exempt
@require_POST
def autotrader_alerts(request):
    paper_1m.set_alerts_enabled(bool(_body(request).get("enabled")))
    return JsonResponse(_bot_state())


@csrf_exempt
@require_POST
def autotrader_reset(_request):
    paper_1m.reset_account()
    return JsonResponse(_bot_state())


@csrf_exempt
@require_POST
def notify_test(_request):
    from .notifier import notify_all
    results = notify_all(f"{autotrader_1m.ALERT_TAG} Kalshi bot: test alert", "✅ 1-minute bot alerts are working.")
    if not results:
        return JsonResponse({"ok": False, "detail": "No alert channel is configured on the server."}, status=400)
    ok = any(r["ok"] for r in results)
    detail = "; ".join(f"{r['channel']}: {r['detail']}" for r in results)
    return JsonResponse({"ok": ok, "detail": detail, "results": results}, status=200 if ok else 400)
