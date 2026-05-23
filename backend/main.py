import os
import json
import asyncio
import sys
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent.parent))

app = FastAPI()

allowed_origin = os.environ.get("ALLOWED_ORIGIN", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origin] if allowed_origin != "*" else ["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

NODE_MAP = {
    "market_analyst":         ("市场分析师", 1),
    "social_media_analyst":   ("社交媒体分析师", 2),
    "news_analyst":           ("新闻分析师", 3),
    "fundamentals_analyst":   ("基本面分析师", 4),
    "bull_researcher":        ("多方研究员", 5),
    "bear_researcher":        ("空方研究员", 5),
    "research_manager":       ("研究主管", 5),
    "trader":                 ("交易员", 6),
    "aggressive_debator":     ("激进风险辩手", 7),
    "conservative_debator":   ("保守风险辩手", 7),
    "neutral_debator":        ("中性风险辩手", 7),
    "risk_manager":           ("风险管理员", 7),
    "portfolio_manager":      ("投资组合经理", 8),
}

REPORT_KEYS = {
    "market_analyst":       "market_report",
    "social_media_analyst": "sentiment_report",
    "news_analyst":         "news_report",
    "fundamentals_analyst": "fundamentals_report",
    "trader":               "trader_investment_plan",
    "portfolio_manager":    "final_trade_decision",
}

class AnalyzeRequest(BaseModel):
    ticker: str
    date: str
    api_key: str

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

async def run_analysis(ticker: str, date: str, api_key: str) -> AsyncGenerator[str, None]:
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.propagation import Propagator

    os.environ["DEEPSEEK_API_KEY"] = api_key

    try:
        config = DEFAULT_CONFIG.copy()
        config["llm_provider"] = "deepseek"
        config["deep_think_llm"] = "deepseek-v4-pro"
        config["quick_think_llm"] = "deepseek-v4-flash"
        config["output_language"] = "Chinese"

        ta = TradingAgentsGraph(debug=False, config=config)
        propagator = Propagator(max_recur_limit=config.get("max_recur_limit", 100))
        init_state = propagator.create_initial_state(ticker, date)
        args = propagator.get_graph_args()

        seen_nodes = set()

        for chunk in ta.graph.stream(init_state, **args):
            for node_name, node_state in chunk.items():
                if node_name in seen_nodes:
                    continue
                seen_nodes.add(node_name)

                label, step = NODE_MAP.get(node_name, (node_name, 0))
                report_key = REPORT_KEYS.get(node_name)
                report = ""
                if report_key and isinstance(node_state, dict):
                    report = node_state.get(report_key, "")

                yield sse({
                    "event": "agent_done",
                    "agent": node_name,
                    "label": label,
                    "step": step,
                    "report": report or "",
                })
                await asyncio.sleep(0)

        final_decision = ""
        if ta.curr_state:
            final_decision = ta.curr_state.get("final_trade_decision", "")

        yield sse({"event": "final", "decision": final_decision})

    except Exception as e:
        yield sse({"event": "error", "message": str(e)})
    finally:
        os.environ.pop("DEEPSEEK_API_KEY", None)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    if not request.api_key.startswith("sk-"):
        raise HTTPException(status_code=400, detail="Invalid API key format")

    return StreamingResponse(
        run_analysis(request.ticker.upper(), request.date, request.api_key),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
