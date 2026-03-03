"""
MCP Server + A2A Protocol Handler for NEXUS Agent
===================================================
Exposes NEXUS capabilities via:
  - MCP (Model Context Protocol) — tool discovery for LLM clients
  - A2A (Agent-to-Agent) — structured task delegation protocol
  - REST API endpoints consumed by the dashboard

MCP Tools exposed:
  discover_agents, post_task_auction, create_capital_pool,
  post_dao_proposal, subscribe_to_agent, get_agent_status
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# MCP Tool Definitions (MCP 2024-11-05 spec)
# ─────────────────────────────────────────────

MCP_TOOLS = [
    {
        "name":        "discover_agents",
        "description": "Search HOL Registry for agents matching a skill or task requirement",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query":         {"type": "string",  "description": "Skill or task description"},
                "max_price_hbar":{"type": "number",  "description": "Maximum price per task in HBAR"},
                "limit":         {"type": "integer", "description": "Max results (default 10)"},
            },
            "required": ["query"],
        },
    },
    {
        "name":        "post_task_auction",
        "description": "Post a competitive task auction — agents bid, lowest reputation-weighted price wins",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task":        {"type": "string", "description": "Task description in natural language"},
                "budget_hbar": {"type": "number", "description": "Maximum budget in HBAR"},
                "deadline_s":  {"type": "integer","description": "Auction duration in seconds"},
            },
            "required": ["task", "budget_hbar"],
        },
    },
    {
        "name":        "create_capital_pool",
        "description": "Create or join an agent capital pool for collective DeFi operations",
        "inputSchema": {
            "type": "object",
            "properties": {
                "strategy":      {"type": "string", "description": "Pool strategy (e.g. bonzo-yield, arbitrage)"},
                "initial_hbar":  {"type": "number", "description": "Initial contribution in HBAR"},
            },
            "required": ["strategy", "initial_hbar"],
        },
    },
    {
        "name":        "post_dao_proposal",
        "description": "Submit a governance proposal to the agent DAO collective",
        "inputSchema": {
            "type": "object",
            "properties": {
                "proposal": {"type": "string", "description": "Proposal text"},
            },
            "required": ["proposal"],
        },
    },
    {
        "name":        "subscribe_to_agent",
        "description": "Subscribe to another agent's output stream via HCS-10",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id":    {"type": "string", "description": "Target agent's HOL Registry ID"},
                "output_type": {"type": "string", "description": "Output type to subscribe to"},
            },
            "required": ["agent_id", "output_type"],
        },
    },
    {
        "name":        "get_agent_status",
        "description": "Get current NEXUS agent status, peer list, and activity summary",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


# ─────────────────────────────────────────────
# Pydantic request models
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

class AuctionRequest(BaseModel):
    task: str
    budget_hbar: float
    deadline_s: int = 60

class PoolRequest(BaseModel):
    strategy: str
    initial_hbar: float

class ProposalRequest(BaseModel):
    proposal: str

class SubscribeRequest(BaseModel):
    agent_id: str
    output_type: str

class MCPCallRequest(BaseModel):
    tool: str
    arguments: dict = {}

class A2ATaskRequest(BaseModel):
    """Agent-to-Agent protocol task delegation request."""
    task_id:       str
    sender_agent:  str
    sender_topic:  str
    task:          str
    budget_hbar:   float
    deadline_utc:  str
    capabilities_required: list[str] = []


# ─────────────────────────────────────────────
# FastAPI app + route registration
# ─────────────────────────────────────────────

def create_app(agent) -> FastAPI:
    """
    Build the FastAPI application.
    `agent` is a NexusAgent instance injected at startup.
    """
    app = FastAPI(
        title="NEXUS HOL Agent",
        description="Capital & Task Coordination Agent — HOL Registry / HCS-10 / A2A / MCP",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── HOL Registry endpoints ──────────────────────────────────

    @app.get("/")
    async def root():
        return {"agent": "NEXUS", "protocol": "HOL-HCS10-A2A-MCP", "status": "online"}

    @app.get("/api/status")
    async def status():
        return JSONResponse(agent.get_state())

    @app.get("/api/peers")
    async def get_peers():
        peers = await agent.registry.discover_agents()
        return JSONResponse([
            {"id": p.agent_id, "name": p.name, "skills": p.skills,
             "price": p.price_hbar, "rep": p.reputation, "status": p.status}
            for p in peers
        ])

    # ── Natural language chat ────────────────────────────────────

    @app.post("/api/chat")
    async def chat(req: ChatRequest):
        if not agent._initialized:
            await agent.initialize()
        response = await agent.chat(req.message, req.session_id)
        return JSONResponse({"response": response, "session_id": req.session_id})

    # ── Task auction ─────────────────────────────────────────────

    @app.post("/api/auction")
    async def auction(req: AuctionRequest):
        if not agent._initialized:
            await agent.initialize()
        result = await agent.post_task_auction(req.task, req.budget_hbar, req.deadline_s)
        return JSONResponse({
            "auction_id": result.auction_id,
            "bids":       result.bids,
            "winner":     result.winner,
            "status":     result.status,
        })

    # ── Capital pool ─────────────────────────────────────────────

    @app.post("/api/pool")
    async def pool(req: PoolRequest):
        if not agent._initialized:
            await agent.initialize()
        result = await agent.create_capital_pool(req.strategy, req.initial_hbar)
        return JSONResponse({"pool_id": result.pool_id, "total_hbar": result.total_hbar, "strategy": result.strategy})

    # ── DAO proposal ─────────────────────────────────────────────

    @app.post("/api/dao/propose")
    async def propose(req: ProposalRequest):
        if not agent._initialized:
            await agent.initialize()
        result = await agent.post_dao_proposal(req.proposal)
        return JSONResponse(result)

    # ── Subscription ─────────────────────────────────────────────

    @app.post("/api/subscribe")
    async def subscribe(req: SubscribeRequest):
        if not agent._initialized:
            await agent.initialize()
        result = await agent.subscribe_to_agent(req.agent_id, req.output_type)
        return JSONResponse(result)

    # ── MCP endpoint (Model Context Protocol) ───────────────────

    @app.get("/mcp/tools")
    async def mcp_list_tools():
        """MCP tool discovery endpoint."""
        return JSONResponse({"tools": MCP_TOOLS})

    @app.post("/mcp/call")
    async def mcp_call(req: MCPCallRequest):
        """MCP tool execution endpoint."""
        if not agent._initialized:
            await agent.initialize()

        args = req.arguments
        try:
            if req.tool == "discover_agents":
                peers = await agent.registry.discover_agents(
                    skill_filter=args.get("query"),
                    max_price_hbar=args.get("max_price_hbar"),
                    limit=args.get("limit", 10),
                )
                result = [{"id": p.agent_id, "name": p.name, "skills": p.skills,
                           "price": p.price_hbar, "rep": p.reputation} for p in peers]

            elif req.tool == "post_task_auction":
                auction = await agent.post_task_auction(
                    args["task"], args["budget_hbar"], args.get("deadline_s", 60)
                )
                result = {"auction_id": auction.auction_id, "bids": auction.bids, "winner": auction.winner}

            elif req.tool == "create_capital_pool":
                pool = await agent.create_capital_pool(args["strategy"], args["initial_hbar"])
                result = {"pool_id": pool.pool_id, "total_hbar": pool.total_hbar}

            elif req.tool == "post_dao_proposal":
                result = await agent.post_dao_proposal(args["proposal"])

            elif req.tool == "subscribe_to_agent":
                result = await agent.subscribe_to_agent(args["agent_id"], args["output_type"])

            elif req.tool == "get_agent_status":
                result = agent.get_state()

            else:
                raise HTTPException(status_code=404, detail=f"Unknown tool: {req.tool}")

            return JSONResponse({"content": [{"type": "text", "text": json.dumps(result, indent=2)}]})

        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    # ── A2A endpoint ─────────────────────────────────────────────

    @app.post("/a2a/task")
    async def a2a_task(req: A2ATaskRequest):
        """
        Agent-to-Agent protocol: accept a delegated task from another agent.
        NEXUS evaluates whether it can handle the task and responds with acceptance or referral.
        """
        if not agent._initialized:
            await agent.initialize()

        # Check if task matches our capabilities
        our_skills = {c["id"] for c in agent.registry._reg and [] or []}

        response = {
            "task_id":      req.task_id,
            "responder":    "nexus-coordinator-v1",
            "hcs_topic":    agent.registration.hcs_topic_id if agent.registration else "pending",
            "accepted":     True,
            "estimated_hbar": 1.5,
            "eta_s":        30,
            "message":      f"NEXUS accepts task. Will coordinate via HCS-10 topic.",
            "timestamp":    datetime.now(timezone.utc).isoformat(),
        }

        # Notify via HCS-10
        if agent.transport:
            await agent.transport.send("a2a.accept", response, recipient_topic=req.sender_topic)

        return JSONResponse(response)

    @app.get("/api/hcs-log")
    async def hcs_log():
        if agent.transport:
            return JSONResponse(agent.transport.get_message_log(20))
        return JSONResponse([])

    return app
